use std::collections::{HashMap, HashSet};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use opus2::{Channels, Decoder as OpusDecoder};
use serenity::all::{ChannelId, GuildId, UserId};
use serenity::http::Http;

use crate::app::GuildRuntime;

use super::decoder::{queue_decode_job, DecodeJob};
use super::frontend::{compute_rms, ProcessedSpeechChunk};
use super::pipeline::{
    should_dispatch_chunk, trim_finalize_tail, AsrEngine, Streams, UserAudioBuffer,
};

pub use super::decoder::{decode_queue_capacity, decode_queue_depth};

/// Interval at which silence advances for users who are not sending speech.
pub const TICK: Duration = Duration::from_millis(20);
/// Largest decoded Opus frame: 120 ms of 48 kHz stereo.
const MAX_OPUS_FRAME_SAMPLES: usize = 5_760 * 2;

#[derive(Clone, Copy)]
struct IngestParams {
    max_ingest_samples: usize,
    keep_context_samples: usize,
    silence_ticks_threshold: u32,
}

enum IngestOutcome {
    None,
    Rollover {
        start_ts: Instant,
        pcm: Vec<f32>,
        voiced_ticks: u32,
    },
    Endpoint {
        start_ts: Instant,
        pcm: Vec<f32>,
        voiced_ticks: u32,
        silent_ticks: u32,
    },
}

/// Per-call audio ingest: decodes each user's Opus packets, runs the speech
/// frontend, and dispatches finished utterances to the decode queue.
pub struct SessionAudio {
    http: Arc<Http>,
    text_channel: ChannelId,
    voice_channel: ChannelId,
    guild_id: GuildId,
    runtime: Arc<GuildRuntime>,
    streams: Arc<Streams>,
    enable_denoiser: bool,
    asr: Arc<AsrEngine>,
    live_transcript_debug: bool,
    silence_ticks_threshold: u32,
    rolling_ingest_max_ms: u64,
    rolling_ingest_context_ms: u64,
    decoders: HashMap<UserId, OpusDecoder>,
    speaking_since_tick: HashSet<UserId>,
}

pub struct SessionAudioConfig {
    pub http: Arc<Http>,
    pub text_channel: ChannelId,
    pub voice_channel: ChannelId,
    pub guild_id: GuildId,
    pub runtime: Arc<GuildRuntime>,
    pub streams: Arc<Streams>,
    pub enable_denoiser: bool,
    pub asr: Arc<AsrEngine>,
    pub live_transcript_debug: bool,
    pub silence_ticks_threshold: u32,
    pub rolling_ingest_max_ms: u64,
    pub rolling_ingest_context_ms: u64,
}

impl SessionAudio {
    pub fn new(config: SessionAudioConfig) -> Self {
        Self {
            http: config.http,
            text_channel: config.text_channel,
            voice_channel: config.voice_channel,
            guild_id: config.guild_id,
            runtime: config.runtime,
            streams: config.streams,
            enable_denoiser: config.enable_denoiser,
            asr: config.asr,
            live_transcript_debug: config.live_transcript_debug,
            silence_ticks_threshold: config.silence_ticks_threshold,
            rolling_ingest_max_ms: config.rolling_ingest_max_ms,
            rolling_ingest_context_ms: config.rolling_ingest_context_ms,
            decoders: HashMap::new(),
            speaking_since_tick: HashSet::new(),
        }
    }

    fn ingest_params(&self) -> IngestParams {
        IngestParams {
            max_ingest_samples: (self.rolling_ingest_max_ms as usize) * 16,
            keep_context_samples: (self.rolling_ingest_context_ms as usize) * 16,
            silence_ticks_threshold: self.silence_ticks_threshold,
        }
    }

    /// Handles one Opus packet from a user.
    pub fn push_opus(&mut self, user_id: UserId, packet: &[u8]) {
        self.runtime.packets_received.fetch_add(1, Ordering::Relaxed);
        let decoder = match self.decoders.entry(user_id) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                match OpusDecoder::new(48_000, Channels::Stereo) {
                    Ok(decoder) => entry.insert(decoder),
                    Err(error) => {
                        tracing::error!(guild = %self.guild_id, "failed to create Opus decoder: {error}");
                        return;
                    }
                }
            }
        };
        let mut pcm = vec![0i16; MAX_OPUS_FRAME_SAMPLES];
        let frames = match decoder.decode(packet, &mut pcm, false) {
            Ok(frames) => frames,
            Err(error) => {
                self.runtime.opus_decode_errors.fetch_add(1, Ordering::Relaxed);
                tracing::debug!(guild = %self.guild_id, user = %user_id, "Opus decode failed: {error}");
                return;
            }
        };
        pcm.truncate(frames * 2);
        self.push_pcm(user_id, &pcm);
    }

    fn push_pcm(&mut self, user_id: UserId, decoded: &[i16]) {
        let user_key = (self.guild_id, user_id);
        let ingest_params = self.ingest_params();
        let mut stream = self.streams.entry(user_key).or_default();
        let processed = stream
            .frontend
            .push_stereo_pcm(decoded, self.enable_denoiser);
        if processed.speech_active {
            self.speaking_since_tick.insert(user_id);
        }
        if processed.pcm_16k.is_empty() {
            return;
        }
        if stream.buffer.utterance_start.is_none() && !processed.speech_active {
            return;
        }

        if processed.speech_active
            && self
                .runtime
                .transcription_started_notified
                .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
        {
            let http = Arc::clone(&self.http);
            let text_channel = self.text_channel;
            let voice_channel = self.voice_channel;
            tokio::spawn(async move {
                let _ = text_channel
                    .say(
                        &http,
                        format!("Started transcribing in <#{}>.", voice_channel.get()),
                    )
                    .await;
            });
        }

        let noise_rms_ema = stream.frontend.noise_rms_ema();
        let rollover = append_processed_chunk(
            &mut stream.buffer,
            ProcessedSpeechChunk {
                pcm_16k: processed.pcm_16k,
                speech_active: processed.speech_active,
            },
            ingest_params,
            Instant::now(),
        );
        drop(stream);

        if let IngestOutcome::Rollover {
            start_ts,
            pcm,
            voiced_ticks,
        } = rollover
        {
            self.dispatch(user_id, "rollover", start_ts, pcm, voiced_ticks, noise_rms_ema);
        }
    }

    /// Advances silence for every tracked user who sent no speech since the
    /// previous tick, and dispatches utterances that reached an endpoint.
    pub fn tick(&mut self) {
        let ingest_params = self.ingest_params();
        let speaking = std::mem::take(&mut self.speaking_since_tick);
        let tracked_users: Vec<UserId> = self
            .streams
            .iter()
            .filter(|entry| entry.key().0 == self.guild_id)
            .map(|entry| entry.key().1)
            .collect();

        for user_id in tracked_users {
            if speaking.contains(&user_id) {
                continue;
            }
            let endpoint = self
                .streams
                .get_mut(&(self.guild_id, user_id))
                .and_then(|mut stream| {
                    match advance_silence(&mut stream.buffer, ingest_params, Instant::now()) {
                        IngestOutcome::Endpoint {
                            start_ts,
                            mut pcm,
                            voiced_ticks,
                            silent_ticks,
                        } => {
                            trim_finalize_tail(&mut pcm, silent_ticks);
                            Some((start_ts, pcm, voiced_ticks, stream.frontend.noise_rms_ema()))
                        }
                        _ => None,
                    }
                });
            if let Some((start_ts, pcm, voiced_ticks, noise_rms_ema)) = endpoint {
                self.dispatch(user_id, "silence", start_ts, pcm, voiced_ticks, noise_rms_ema);
            }
        }
    }

    fn dispatch(
        &self,
        user_id: UserId,
        stage: &'static str,
        start_ts: Instant,
        pcm: Vec<f32>,
        voiced_ticks: u32,
        noise_rms_ema: f32,
    ) {
        if let Err(rejection) = should_dispatch_chunk(&pcm, voiced_ticks, noise_rms_ema) {
            tracing::debug!(
                guild = %self.guild_id,
                user = %user_id,
                stage,
                reason = rejection.reason,
                voiced_ticks = rejection.voiced_ticks,
                rms = rejection.rms,
                floor = rejection.floor,
                "dispatch gate rejected utterance"
            );
            return;
        }
        self.runtime
            .transcription_inflight
            .fetch_add(1, Ordering::SeqCst);
        queue_decode_job(DecodeJob {
            guild_id: self.guild_id,
            user_id,
            start_ts,
            stage,
            pcm,
            enqueued_at: Instant::now(),
            runtime: Arc::clone(&self.runtime),
            asr: Arc::clone(&self.asr),
            live_transcript_debug: self.live_transcript_debug,
        });
    }
}

fn append_processed_chunk(
    buffer: &mut UserAudioBuffer,
    chunk: ProcessedSpeechChunk,
    params: IngestParams,
    now: Instant,
) -> IngestOutcome {
    if chunk.pcm_16k.is_empty() || (buffer.utterance_start.is_none() && !chunk.speech_active) {
        return IngestOutcome::None;
    }

    if buffer.utterance_start.is_none() {
        buffer.utterance_start = Some(now);
    }
    if chunk.speech_active {
        buffer.silent_ticks = 0;
        buffer.voiced_ticks = buffer.voiced_ticks.saturating_add(1);
    }
    buffer.pcm.extend(chunk.pcm_16k);

    if buffer.pcm.len() < params.max_ingest_samples {
        return IngestOutcome::None;
    }

    let max_keep_without_starving = params.max_ingest_samples.saturating_sub(1_600);
    let keep = params
        .keep_context_samples
        .min(max_keep_without_starving)
        .min(buffer.pcm.len());
    let split_at = choose_rollover_split_index(&buffer.pcm, keep, max_keep_without_starving);
    if split_at < 1_600 {
        return IngestOutcome::None;
    }

    let start_ts = buffer.utterance_start.take().unwrap_or(now);
    let source_len = buffer.pcm.len();
    let tail = buffer.pcm.split_off(split_at);
    let pcm = std::mem::replace(&mut buffer.pcm, tail);
    let carried_tail_ms = (buffer.pcm.len() as u64) / 16;
    let voiced_ticks = ((buffer.voiced_ticks as u64 * split_at as u64) / source_len as u64) as u32;
    buffer.voiced_ticks = buffer.voiced_ticks.saturating_sub(voiced_ticks);
    buffer.utterance_start = Some(
        now.checked_sub(Duration::from_millis(carried_tail_ms))
            .unwrap_or(now),
    );

    IngestOutcome::Rollover {
        start_ts,
        pcm,
        voiced_ticks,
    }
}

fn advance_silence(
    buffer: &mut UserAudioBuffer,
    params: IngestParams,
    now: Instant,
) -> IngestOutcome {
    buffer.silent_ticks = buffer.silent_ticks.saturating_add(1);
    if buffer.silent_ticks < params.silence_ticks_threshold || buffer.pcm.is_empty() {
        return IngestOutcome::None;
    }

    let start_ts = buffer.utterance_start.take().unwrap_or(now);
    let pcm = std::mem::take(&mut buffer.pcm);
    let voiced_ticks = std::mem::take(&mut buffer.voiced_ticks);
    let silent_ticks = std::mem::take(&mut buffer.silent_ticks);
    IngestOutcome::Endpoint {
        start_ts,
        pcm,
        voiced_ticks,
        silent_ticks,
    }
}

fn choose_rollover_split_index(
    pcm: &[f32],
    keep_samples: usize,
    max_keep_without_starving: usize,
) -> usize {
    let len = pcm.len();
    if len < 3_200 {
        return len.saturating_sub(keep_samples);
    }

    let min_split = len.saturating_sub(max_keep_without_starving).max(1_600);
    let max_split = len.saturating_sub(1_600);
    if min_split >= max_split {
        return max_split;
    }

    let nominal = len.saturating_sub(keep_samples).clamp(min_split, max_split);
    let search_radius = (keep_samples / 2).clamp(800, 8_000);
    let search_start = nominal.saturating_sub(search_radius).max(min_split);
    let search_end = nominal.saturating_add(search_radius).min(max_split);

    let frame = 800usize;
    let hop = 160usize;
    let mut best = nominal;
    let mut best_rms = f32::INFINITY;

    let mut idx = search_start;
    while idx <= search_end {
        let left = idx.saturating_sub(frame / 2);
        let right = (left + frame).min(len);
        let left = right.saturating_sub(frame);
        if right > left {
            let window = &pcm[left..right];
            let rms = compute_rms(window);
            if rms < best_rms {
                best_rms = rms;
                best = idx;
            }
        }

        let next = idx.saturating_add(hop);
        if next <= idx {
            break;
        }
        idx = next;
    }

    best.clamp(min_split, max_split)
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::{
        advance_silence, append_processed_chunk, choose_rollover_split_index, IngestOutcome,
        IngestParams, ProcessedSpeechChunk, UserAudioBuffer,
    };

    fn params() -> IngestParams {
        IngestParams {
            max_ingest_samples: 3_200,
            keep_context_samples: 1_600,
            silence_ticks_threshold: 3,
        }
    }

    fn chunk(samples: usize, speech_active: bool) -> ProcessedSpeechChunk {
        ProcessedSpeechChunk {
            pcm_16k: vec![0.1; samples],
            speech_active,
        }
    }

    #[test]
    fn rollover_short_buffer_uses_nominal_tail_keep() {
        let pcm = vec![0.1; 2_000];
        let split = choose_rollover_split_index(&pcm, 400, 1_000);
        assert_eq!(split, 1_600);
    }

    #[test]
    fn rollover_degenerate_bounds_returns_max_split() {
        let pcm = vec![0.1; 3_200];
        let split = choose_rollover_split_index(&pcm, 800, 1_000);
        assert_eq!(split, 1_600);
    }

    #[test]
    fn rollover_split_stays_inside_bounds() {
        let pcm = vec![0.1; 10_000];
        let keep = 3_000;
        let max_keep_without_starving = 5_000;
        let split = choose_rollover_split_index(&pcm, keep, max_keep_without_starving);

        let min_split = pcm
            .len()
            .saturating_sub(max_keep_without_starving)
            .max(1_600);
        let max_split = pcm.len().saturating_sub(1_600);
        assert!(split >= min_split && split <= max_split);
    }

    #[test]
    fn rollover_prefers_quieter_window_when_available() {
        let mut pcm = vec![1.0; 10_000];
        for sample in pcm.iter_mut().take(6_400).skip(5_600) {
            *sample = 0.0;
        }

        let split = choose_rollover_split_index(&pcm, 3_000, 5_000);
        assert!((5_400..=6_600).contains(&split));
    }

    #[test]
    fn append_preserves_intra_utterance_silence_after_speech_starts() {
        let mut buffer = UserAudioBuffer::default();
        let now = Instant::now();

        assert!(matches!(
            append_processed_chunk(&mut buffer, chunk(320, false), params(), now),
            IngestOutcome::None
        ));
        append_processed_chunk(&mut buffer, chunk(320, true), params(), now);
        append_processed_chunk(&mut buffer, chunk(320, false), params(), now);
        append_processed_chunk(&mut buffer, chunk(320, true), params(), now);

        assert_eq!(buffer.pcm.len(), 960);
        assert_eq!(buffer.voiced_ticks, 2);
    }

    #[test]
    fn rollover_reports_actual_carried_tail_duration_and_prorates_ticks() {
        let mut buffer = UserAudioBuffer {
            pcm: vec![0.1; 2_880],
            silent_ticks: 0,
            voiced_ticks: 9,
            utterance_start: Some(Instant::now()),
        };
        let now = Instant::now() + Duration::from_secs(1);
        let outcome = append_processed_chunk(&mut buffer, chunk(320, true), params(), now);

        let IngestOutcome::Rollover {
            pcm, voiced_ticks, ..
        } = outcome
        else {
            panic!("expected rollover");
        };
        assert_eq!(voiced_ticks + buffer.voiced_ticks, 10);
        assert_eq!(pcm.len() + buffer.pcm.len(), 3_200);
    }

    #[test]
    fn endpoint_fires_once_at_exact_silence_threshold() {
        let mut buffer = UserAudioBuffer {
            pcm: vec![0.1; 640],
            silent_ticks: 0,
            voiced_ticks: 2,
            utterance_start: Some(Instant::now()),
        };
        let now = Instant::now();

        assert!(matches!(
            advance_silence(&mut buffer, params(), now),
            IngestOutcome::None
        ));
        assert!(matches!(
            advance_silence(&mut buffer, params(), now),
            IngestOutcome::None
        ));
        assert!(matches!(
            advance_silence(&mut buffer, params(), now),
            IngestOutcome::Endpoint { .. }
        ));
        assert!(matches!(
            advance_silence(&mut buffer, params(), now),
            IngestOutcome::None
        ));
    }

    #[test]
    fn repeated_rollovers_conserve_all_pcm_samples() {
        let mut buffer = UserAudioBuffer::default();
        let mut emitted_samples = 0usize;
        let now = Instant::now();

        for tick in 0..300 {
            let outcome = append_processed_chunk(
                &mut buffer,
                chunk(320, true),
                params(),
                now + Duration::from_millis(tick * 20),
            );
            if let IngestOutcome::Rollover { pcm, .. } = outcome {
                emitted_samples += pcm.len();
            }
        }

        assert_eq!(emitted_samples + buffer.pcm.len(), 300 * 320);
    }

    #[test]
    fn rollover_split_is_panic_free_across_degenerate_bounds() {
        for len in [3_200, 10_000, 64_000, 192_000] {
            for keep in [0, 800, 24_000, len + 1] {
                for max_keep in [0, 1_600, 62_400] {
                    let pcm = vec![0.1; len];
                    let split = choose_rollover_split_index(&pcm, keep, max_keep);
                    assert!((1_600..=len - 1_600).contains(&split));
                    assert!(len - split >= 1_600);
                }
            }
        }
    }
}
