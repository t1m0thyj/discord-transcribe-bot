use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Context as _;
use chrono::Utc;
use serenity::all::{Channel, ChannelId, ChannelType, GuildId, MessageId};
use serenity::prelude::Context;
use tokio::fs;
use tokio::sync::{mpsc, RwLock};

use super::journal::transcript_writer_loop;
use super::{AppState, CallSession, GuildRuntime, Utterance};

mod finalize;

pub use finalize::{finalize_call_for_guild, maybe_finalize_on_empty_voice_channel};
use crate::asr::{SessionAudio, SessionAudioConfig, TICK};
use crate::voice::VoiceEvent;

const TRANSCRIPT_ATTACHMENT_MAX_BYTES: u64 = 10 * 1024 * 1024;

pub(super) async fn start_call_session(
    ctx: &Context,
    state: &Arc<AppState>,
    guild_id: GuildId,
    voice_channel: ChannelId,
    text_channel: ChannelId,
) -> anyhow::Result<()> {
    let session_start_lock = state
        .session_start_locks
        .entry(guild_id)
        .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
        .clone();
    let _session_start_guard = session_start_lock.lock().await;

    if state.active_calls.contains_key(&guild_id) {
        anyhow::bail!("an active call session already exists for this guild");
    }

    let voice_events = state
        .voice
        .join(ctx.shard.clone(), guild_id, voice_channel)
        .await
        .context("failed to join voice channel")?;

    let (utterance_tx, utterance_rx) = mpsc::channel::<Utterance>(1024);
    let runtime = Arc::new(GuildRuntime::new(utterance_tx.clone()));

    let session_started_at = Utc::now();
    let local_dir = PathBuf::from("transcripts");
    fs::create_dir_all(&local_dir)
        .await
        .context("failed to create local transcript directory")?;
    let transcript_jsonl_path = local_dir.join(format!(
        "transcript-{}-{}.jsonl",
        guild_id.get(),
        session_started_at.format("%Y%m%d-%H%M%S")
    ));
    fs::File::create(&transcript_jsonl_path)
        .await
        .with_context(|| {
            format!(
                "failed to create transcript journal file {}",
                transcript_jsonl_path.display()
            )
        })?;

    state.guild_runtimes.insert(guild_id, Arc::clone(&runtime));

    let session = Arc::new(RwLock::new(CallSession {
        voice_channel,
        text_channel,
        transcript: Vec::new(),
        transcript_jsonl_path: transcript_jsonl_path.clone(),
        started_at: session_started_at,
        started_mono: Instant::now(),
    }));
    state.active_calls.insert(guild_id, session.clone());

    let writer_runtime = Arc::clone(&runtime);
    tokio::spawn(async move {
        if let Err(error) =
            transcript_writer_loop(session, utterance_rx, writer_runtime, transcript_jsonl_path)
                .await
        {
            tracing::error!("transcript writer stopped: {error:#}");
        }
    });

    let audio = SessionAudio::new(SessionAudioConfig {
        http: Arc::clone(&ctx.http),
        text_channel,
        voice_channel,
        guild_id,
        runtime: Arc::clone(&runtime),
        streams: Arc::clone(&state.streams),
        enable_denoiser: state.enable_denoiser,
        asr: Arc::clone(&state.asr),
        live_transcript_debug: state.live_transcript_debug,
        silence_ticks_threshold: state.endpoint_silence_ticks,
        rolling_ingest_max_ms: state.rolling_ingest_max_ms,
        rolling_ingest_context_ms: state.rolling_ingest_context_ms,
    });
    tokio::spawn(run_session_audio(
        ctx.clone(),
        Arc::clone(state),
        guild_id,
        runtime,
        voice_events,
        audio,
    ));

    Ok(())
}

/// Feeds voice packets and 20 ms silence ticks into the session's audio ingest
/// until the call ends. A voice connection that closes on its own (bot kicked,
/// channel deleted) finalizes the call.
async fn run_session_audio(
    ctx: Context,
    state: Arc<AppState>,
    guild_id: GuildId,
    runtime: Arc<GuildRuntime>,
    mut events: mpsc::UnboundedReceiver<VoiceEvent>,
    mut audio: SessionAudio,
) {
    let mut tick = tokio::time::interval(TICK);
    loop {
        let current = state.active_calls.contains_key(&guild_id)
            && state
                .guild_runtimes
                .get(&guild_id)
                .is_some_and(|entry| Arc::ptr_eq(entry.value(), &runtime));
        if !current {
            return;
        }
        tokio::select! {
            event = events.recv() => match event {
                Some(VoiceEvent::Audio { user_id, opus }) => audio.push_opus(user_id, &opus),
                Some(VoiceEvent::Status(status)) => {
                    let closed = status == "destroyed";
                    *runtime.voice_status.lock().expect("voice status mutex poisoned") = status;
                    if closed {
                        tokio::spawn(async move {
                            if let Err(error) =
                                finalize::finalize_call_for_voice_closed(&ctx, &state, guild_id, &runtime).await
                            {
                                tracing::error!(guild = %guild_id, "failed to finalize call after voice closed: {error:#}");
                            }
                        });
                        return;
                    }
                }
                None => return,
            },
            _ = tick.tick() => audio.tick(),
        }
    }
}

pub(crate) async fn maybe_load_thread_context(
    ctx: &Context,
    state: &Arc<AppState>,
    channel_id: ChannelId,
) -> anyhow::Result<()> {
    if state.transcript_threads.contains_key(&channel_id) {
        return Ok(());
    }

    let channel = channel_id.to_channel(&ctx.http).await?;
    let (parent_id, starter_message_id) = match channel {
        Channel::Guild(gc)
            if matches!(
                gc.kind,
                ChannelType::PublicThread | ChannelType::PrivateThread | ChannelType::NewsThread
            ) =>
        {
            let Some(parent_id) = gc.parent_id else {
                return Ok(());
            };
            (parent_id, MessageId::new(gc.id.get()))
        }
        _ => return Ok(()),
    };

    let starter = parent_id.message(&ctx.http, starter_message_id).await?;
    let Some(attachment) = starter
        .attachments
        .iter()
        .find(|a| a.filename.starts_with("transcript-") && a.filename.ends_with(".md"))
    else {
        return Ok(());
    };

    if attachment.size as u64 > TRANSCRIPT_ATTACHMENT_MAX_BYTES {
        tracing::warn!(
            thread = %channel_id,
            bytes = attachment.size,
            "skipping transcript attachment load: attachment exceeds size cap"
        );
        return Ok(());
    }

    let transcript_text = reqwest::get(&attachment.url).await?.text().await?;
    super::upsert_thread_context(state, channel_id, transcript_text);

    tracing::info!(thread = %channel_id, "loaded transcript context from attachment");
    Ok(())
}
