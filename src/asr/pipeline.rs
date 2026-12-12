use std::borrow::Cow;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Context as _;
use dashmap::DashMap;
use serenity::all::{GuildId, UserId};
use sherpa_onnx::{OfflineRecognizer, OfflineRecognizerConfig};

use crate::config::AsrRuntimeConfig;

use super::frontend::{compute_rms, IngestFrontend};
use super::models::{configure_model, resolve_model_dir, WHISPER_EN_TAIL_PADDING_FRAMES};

const VAD_HANGOVER_MS: u32 = 256;
const DISPATCH_GATE_MIN_VOICED_TICKS: u32 = 5;
const FINALIZE_TAIL_KEEP_MS: u32 = 200;

pub struct DispatchGateRejection {
    pub reason: &'static str,
    pub voiced_ticks: u32,
    pub rms: f32,
    pub floor: f32,
}

pub fn should_dispatch_chunk(
    pcm: &[f32],
    voiced_ticks: u32,
    noise_rms_ema: f32,
) -> Result<(), DispatchGateRejection> {
    let rms = compute_rms(pcm);
    let floor = (noise_rms_ema * 1.4).max(0.0025);

    if voiced_ticks < DISPATCH_GATE_MIN_VOICED_TICKS {
        return Err(DispatchGateRejection {
            reason: "insufficient_voiced_ticks",
            voiced_ticks,
            rms,
            floor,
        });
    }

    if rms < floor {
        return Err(DispatchGateRejection {
            reason: "below_noise_floor",
            voiced_ticks,
            rms,
            floor,
        });
    }

    Ok(())
}

pub fn trim_finalize_tail(pcm: &mut Vec<f32>, silence_ticks: u32) {
    if silence_ticks == 0 {
        return;
    }

    let estimated_tail_ms = silence_ticks
        .saturating_mul(20)
        .saturating_add(VAD_HANGOVER_MS);
    let trim_ms = estimated_tail_ms.saturating_sub(FINALIZE_TAIL_KEEP_MS);
    let trim_samples = trim_ms as usize * 16;
    let min_samples_to_keep: usize = 1_600;

    if trim_samples == 0 || pcm.len() <= min_samples_to_keep.saturating_add(trim_samples) {
        return;
    }

    pcm.truncate(pcm.len().saturating_sub(trim_samples));
}

pub struct AsrEngine {
    recognizer: Arc<OfflineRecognizer>,
    leading_silence_samples: usize,
    remove_tokens: Vec<String>,
}

impl AsrEngine {
    pub fn new(options: &AsrRuntimeConfig) -> anyhow::Result<Self> {
        let model_dir = &options.model_dir;
        let model_base = resolve_model_dir(model_dir)?;
        let mut cfg = OfflineRecognizerConfig::default();

        let selected_backend =
            configure_model(&mut cfg, &model_base, options.model_family.as_deref())?;

        cfg.model_config.num_threads = options.num_threads.clamp(1, 8);
        let leading_silence_samples = (options.leading_silence_ms as usize)
            .checked_mul(16)
            .context("ASR leading silence is too large")?;

        let recognizer = OfflineRecognizer::create(&cfg).ok_or_else(|| {
            anyhow::anyhow!(
                "sherpa-onnx failed to create a recognizer for the {} backend from {}",
                selected_backend,
                model_base.display()
            )
        })?;

        tracing::info!(
            "ASR backend selected: {} (model_dir={}, num_threads={})",
            selected_backend,
            model_base.display(),
            cfg.model_config.num_threads
        );

        if selected_backend.contains("whisper") {
            tracing::info!(
                tail_padding_frames = WHISPER_EN_TAIL_PADDING_FRAMES,
                "Whisper backend selected with English-optimized tail padding"
            );
        }

        if options.leading_silence_ms > 0 {
            tracing::info!(
                leading_silence_ms = options.leading_silence_ms,
                "ASR input padding enabled"
            );
        }

        Ok(Self {
            recognizer: Arc::new(recognizer),
            leading_silence_samples,
            remove_tokens: options.remove_tokens.clone(),
        })
    }

    pub fn transcribe_16k_mono(&self, samples: &[f32]) -> String {
        let samples = prepare_decode_samples(samples, self.leading_silence_samples);
        let stream = self.recognizer.create_stream();
        stream.accept_waveform(16_000, &samples);
        self.recognizer.decode(&stream);
        let text = stream.get_result().map(|r| r.text).unwrap_or_default();
        clean_decode_text(text, &self.remove_tokens)
    }
}

fn prepare_decode_samples(samples: &[f32], leading_silence_samples: usize) -> Cow<'_, [f32]> {
    if leading_silence_samples > 0 {
        // Input context does not change endpoint detection or transcript timing.
        let mut padded = vec![0.0; leading_silence_samples];
        padded.extend_from_slice(samples);
        Cow::Owned(padded)
    } else {
        Cow::Borrowed(samples)
    }
}

fn clean_decode_text(mut text: String, remove_tokens: &[String]) -> String {
    for token in remove_tokens {
        text = text.replace(token, "");
    }
    text.trim().to_string()
}

#[derive(Default)]
pub struct UserAudioBuffer {
    pub pcm: Vec<f32>,
    pub silent_ticks: u32,
    pub voiced_ticks: u32,
    pub utterance_start: Option<Instant>,
}

#[derive(Default)]
pub struct UserStreamState {
    pub frontend: IngestFrontend,
    pub buffer: UserAudioBuffer,
}

pub async fn transcribe_mono_pcm(
    asr: Arc<AsrEngine>,
    pcm_mono: Vec<f32>,
) -> anyhow::Result<Option<String>> {
    let sample_count = pcm_mono.len();
    if sample_count < 1600 {
        return Ok(None);
    }

    let decode_started = Instant::now();
    let text = tokio::task::spawn_blocking(move || asr.transcribe_16k_mono(&pcm_mono))
        .await
        .context("ASR decode task failed")?;
    let decode_ms = decode_started.elapsed().as_millis() as u64;

    tracing::debug!(samples = sample_count, decode_ms, "asr decode completed");

    let text = text.trim().to_string();
    if text.is_empty() {
        return Ok(None);
    }

    let audio_secs = (sample_count as f32 / 16_000.0).max(0.001);
    if let Some(reason) = decode_rejection_reason(&text, audio_secs) {
        tracing::warn!(reason, samples = sample_count, "rejected decoded utterance");
        return Ok(None);
    }

    Ok(Some(text))
}

fn decode_rejection_reason(text: &str, audio_secs: f32) -> Option<&'static str> {
    let chars_per_second = text.chars().count() as f32 / audio_secs;
    if chars_per_second > 25.0 {
        return Some("implausible_char_rate");
    }

    None
}

pub type Streams = DashMap<(GuildId, UserId), UserStreamState>;

#[cfg(test)]
mod tests {
    use super::{
        clean_decode_text, decode_rejection_reason, prepare_decode_samples, should_dispatch_chunk,
        trim_finalize_tail, AsrEngine,
    };

    #[test]
    fn input_padding_preserves_audio_and_zero_padding_borrows() {
        let samples = [0.5, -0.25, 0.125];
        let padded = prepare_decode_samples(&samples, 4_000);
        assert_eq!(padded.len(), 4_003);
        assert!(padded[..4_000].iter().all(|sample| *sample == 0.0));
        assert_eq!(&padded[4_000..], &samples);
        let unpadded = prepare_decode_samples(&samples, 0);
        assert!(matches!(unpadded, std::borrow::Cow::Borrowed(_)));
        assert_eq!(&*unpadded, &samples);
    }

    #[test]
    fn cleanup_removes_only_configured_tokens() {
        let tokens = vec!["<unk>".to_string(), "<noise>".to_string()];
        assert_eq!(
            clean_decode_text(" <unk>Hello <noise>world. ".to_string(), &tokens),
            "Hello world."
        );
        assert_eq!(
            clean_decode_text(" <unk>Hello ".to_string(), &[]),
            "<unk>Hello"
        );
    }

    #[test]
    #[ignore = "requires ASR_TEST_MODEL_DIR and ASR_TEST_PCM_PATH (16 kHz mono f32le)"]
    fn trial_local_asr_model() {
        let model_dir = std::env::var("ASR_TEST_MODEL_DIR").expect("ASR_TEST_MODEL_DIR");
        let pcm_path = std::env::var("ASR_TEST_PCM_PATH").expect("ASR_TEST_PCM_PATH");
        let bytes = std::fs::read(pcm_path).expect("read PCM audio");
        assert_eq!(bytes.len() % 4, 0, "expected f32le samples");
        let samples: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        assert!(samples.len() >= 1_600);
        let started = std::time::Instant::now();
        let leading_silence_ms = std::env::var("ASR_TEST_LEADING_SILENCE_MS")
            .map(|value| value.parse::<u32>().expect("valid padding milliseconds"))
            .unwrap_or(0);
        let engine = AsrEngine::new(&crate::config::AsrRuntimeConfig {
            model_dir: model_dir.clone(),
            num_threads: 3,
            model_family: std::env::var("ASR_TEST_MODEL_FAMILY").ok(),
            leading_silence_ms,
            remove_tokens: vec!["<unk>".to_string()],
        })
        .expect("load actual model");
        println!(
            "model={model_dir}, load_ms={}",
            started.elapsed().as_millis()
        );
        let mut timings = Vec::new();
        let mut transcript = String::new();
        for iteration in 0..6 {
            let started = std::time::Instant::now();
            transcript = engine.transcribe_16k_mono(&samples);
            let elapsed = started.elapsed().as_millis();
            assert!(!transcript.is_empty(), "expected speech in trial audio");
            assert!(!transcript.contains("<unk>"));
            if iteration > 0 {
                timings.push(elapsed);
            }
        }
        timings.sort();
        println!(
            "audio_ms={}, median_decode_ms={}, transcript={transcript}",
            samples.len() / 16,
            timings[2]
        );
    }

    #[test]
    fn dispatch_gate_rejects_insufficient_voiced_ticks() {
        let pcm = vec![0.01; 3_200];
        let rejection = should_dispatch_chunk(&pcm, 3, 0.001).unwrap_err();
        assert_eq!(rejection.reason, "insufficient_voiced_ticks");
    }

    #[test]
    fn dispatch_gate_rejects_below_noise_floor() {
        let pcm = vec![0.001; 3_200];
        let rejection = should_dispatch_chunk(&pcm, 12, 0.01).unwrap_err();
        assert_eq!(rejection.reason, "below_noise_floor");
    }

    #[test]
    fn dispatch_gate_accepts_voiced_and_loud_enough_audio() {
        let pcm = vec![0.02; 3_200];
        assert!(should_dispatch_chunk(&pcm, 12, 0.002).is_ok());
    }

    #[test]
    fn dispatch_gate_accepts_exact_voiced_tick_threshold() {
        let pcm = vec![0.02; 3_200];
        assert!(should_dispatch_chunk(&pcm, 5, 0.002).is_ok());
    }

    #[test]
    fn dispatch_gate_enforces_absolute_noise_floor() {
        let pcm = vec![0.001; 3_200];
        let rejection = should_dispatch_chunk(&pcm, 12, 0.0).unwrap_err();
        assert_eq!(rejection.reason, "below_noise_floor");
        assert_eq!(rejection.floor, 0.0025);
    }

    #[test]
    fn dispatch_gate_empty_input_fails_without_panicking() {
        let rejection = should_dispatch_chunk(&[], 0, 0.0).unwrap_err();
        assert_eq!(rejection.reason, "insufficient_voiced_ticks");
    }

    #[test]
    fn trim_finalize_tail_noop_when_silence_ticks_zero() {
        let mut pcm = vec![0.5; 10_000];
        let before = pcm.len();
        trim_finalize_tail(&mut pcm, 0);
        assert_eq!(pcm.len(), before);
    }

    #[test]
    fn trim_finalize_tail_removes_expected_tail() {
        let mut pcm = vec![0.5; 12_000];
        trim_finalize_tail(&mut pcm, 20);
        assert_eq!(pcm.len(), 4_704);
    }

    #[test]
    fn trim_finalize_tail_keeps_short_utterance_intact() {
        let mut pcm = vec![0.5; 2_000];
        trim_finalize_tail(&mut pcm, 1_000);
        assert_eq!(pcm.len(), 2_000);
    }

    #[test]
    fn decode_rejection_keeps_legitimate_speech() {
        assert_eq!(decode_rejection_reason("yeah", 1.0), None);
        assert_eq!(decode_rejection_reason("Thanks for watching.", 1.0), None);
        assert_eq!(decode_rejection_reason("this sounds normal", 2.0), None);
    }

    #[test]
    fn decode_rejection_blocks_implausible_character_rate() {
        let text = "a".repeat(100);
        assert_eq!(
            decode_rejection_reason(&text, 2.0),
            Some("implausible_char_rate")
        );
    }

    #[test]
    fn decode_rejection_allows_exact_character_rate_threshold() {
        let text = "a".repeat(50);
        assert_eq!(decode_rejection_reason(&text, 2.0), None);
    }
}
