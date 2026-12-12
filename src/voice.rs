//! Discord voice through the `voice-sidecar` executable (@discordjs/voice,
//! compiled with Bun).
//!
//! The bot keeps the main gateway connection. The sidecar owns the voice
//! connection: voice gateway, UDP, transport decryption, and DAVE end-to-end
//! decryption. This module relays the gateway messages the sidecar needs and
//! returns per-user Opus packets for each joined guild.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Context as _};
use base64::Engine as _;
use dashmap::DashMap;
use serde::Deserialize;
use serde_json::json;
use serenity::all::{ChannelId, GuildId, ShardMessenger, UserId, VoiceServerUpdateEvent, VoiceState};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{ChildStdin, Command};
use tokio::sync::{mpsc, Mutex};
use tokio_tungstenite::tungstenite::Message;

const SIDECAR_NAME: &str = if cfg!(windows) {
    "voice-sidecar.exe"
} else {
    "voice-sidecar"
};
const JOIN_TIMEOUT: Duration = Duration::from_secs(20);

/// Events for one joined guild.
pub enum VoiceEvent {
    /// One Opus packet (20 ms, 48 kHz stereo) from a user, already decrypted.
    Audio { user_id: UserId, opus: Vec<u8> },
    /// A @discordjs/voice connection status: signalling, connecting, ready,
    /// disconnected, or destroyed.
    Status(String),
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum SidecarMessage {
    Gateway {
        guild: String,
        payload: serde_json::Value,
    },
    Status {
        guild: String,
        status: String,
    },
    Audio {
        guild: String,
        user: String,
        opus: String,
    },
}

struct Inner {
    stdin: Mutex<ChildStdin>,
    shards: DashMap<GuildId, ShardMessenger>,
    sinks: DashMap<GuildId, mpsc::UnboundedSender<VoiceEvent>>,
}

#[derive(Clone)]
pub struct Voice {
    inner: Arc<Inner>,
}

impl Voice {
    /// Starts the sidecar. It stops when the bot exits; if the sidecar stops
    /// first, the bot exits too.
    pub async fn start() -> anyhow::Result<Self> {
        let path = sidecar_path()?;
        let mut child = Command::new(&path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| format!("failed to start {}", path.display()))?;
        let stdin = child.stdin.take().context("voice sidecar stdin unavailable")?;
        let stdout = child.stdout.take().context("voice sidecar stdout unavailable")?;

        let voice = Self {
            inner: Arc::new(Inner {
                stdin: Mutex::new(stdin),
                shards: DashMap::new(),
                sinks: DashMap::new(),
            }),
        };

        let inner = Arc::clone(&voice.inner);
        tokio::spawn(async move {
            let mut lines = BufReader::new(stdout).lines();
            loop {
                match lines.next_line().await {
                    Ok(Some(line)) => inner.dispatch(&line),
                    Ok(None) => break,
                    Err(error) => {
                        tracing::error!("failed to read from voice sidecar: {error}");
                        break;
                    }
                }
            }
            let status = child.wait().await;
            tracing::error!(?status, "voice sidecar exited; stopping");
            std::process::exit(1);
        });

        Ok(voice)
    }

    /// Joins a voice channel and waits until the connection is ready to receive.
    pub async fn join(
        &self,
        shard: ShardMessenger,
        guild_id: GuildId,
        channel_id: ChannelId,
    ) -> anyhow::Result<mpsc::UnboundedReceiver<VoiceEvent>> {
        let (tx, mut rx) = mpsc::unbounded_channel();
        self.inner.shards.insert(guild_id, shard);
        self.inner.sinks.insert(guild_id, tx);
        self.send(json!({
            "op": "join",
            "guild": guild_id.to_string(),
            "channel": channel_id.to_string(),
        }))
        .await?;

        let ready = tokio::time::timeout(JOIN_TIMEOUT, async {
            while let Some(event) = rx.recv().await {
                if let VoiceEvent::Status(status) = event {
                    match status.as_str() {
                        "ready" => return Ok(()),
                        "destroyed" => bail!("the voice connection closed while joining"),
                        _ => {}
                    }
                }
            }
            bail!("the voice sidecar stopped while joining")
        })
        .await
        .unwrap_or_else(|_| bail!("timed out connecting to voice"));

        match ready {
            Ok(()) => Ok(rx),
            Err(error) => {
                self.leave(guild_id).await;
                Err(error)
            }
        }
    }

    /// Leaves the guild's voice channel. Pending events for the guild are dropped.
    pub async fn leave(&self, guild_id: GuildId) {
        self.inner.sinks.remove(&guild_id);
        if let Err(error) = self
            .send(json!({ "op": "leave", "guild": guild_id.to_string() }))
            .await
        {
            tracing::warn!(guild = %guild_id, "failed to send leave to voice sidecar: {error:#}");
        }
    }

    /// Forwards the bot's own VOICE_STATE_UPDATE to the sidecar.
    pub async fn voice_state_update(&self, state: &VoiceState) {
        let Some(guild_id) = state.guild_id else {
            return;
        };
        let message = json!({
            "op": "voice_state",
            "guild": guild_id.to_string(),
            "data": {
                "guild_id": guild_id.to_string(),
                "channel_id": state.channel_id.map(|id| id.to_string()),
                "user_id": state.user_id.to_string(),
                "session_id": state.session_id,
                "self_deaf": state.self_deaf,
                "self_mute": state.self_mute,
            },
        });
        if let Err(error) = self.send(message).await {
            tracing::warn!(guild = %guild_id, "failed to forward voice state: {error:#}");
        }
    }

    /// Forwards VOICE_SERVER_UPDATE to the sidecar.
    pub async fn voice_server_update(&self, event: &VoiceServerUpdateEvent) {
        let Some(guild_id) = event.guild_id else {
            return;
        };
        let message = json!({
            "op": "voice_server",
            "guild": guild_id.to_string(),
            "data": {
                "guild_id": guild_id.to_string(),
                "token": event.token,
                "endpoint": event.endpoint,
            },
        });
        if let Err(error) = self.send(message).await {
            tracing::warn!(guild = %guild_id, "failed to forward voice server: {error:#}");
        }
    }

    async fn send(&self, message: serde_json::Value) -> anyhow::Result<()> {
        let mut line = message.to_string();
        line.push('\n');
        let mut stdin = self.inner.stdin.lock().await;
        stdin
            .write_all(line.as_bytes())
            .await
            .context("failed to write to voice sidecar")?;
        stdin.flush().await.context("failed to flush voice sidecar input")
    }
}

impl Inner {
    fn dispatch(&self, line: &str) {
        let message = match serde_json::from_str::<SidecarMessage>(line) {
            Ok(message) => message,
            Err(error) => {
                tracing::warn!("unexpected voice sidecar output ({error}): {line}");
                return;
            }
        };
        match message {
            SidecarMessage::Gateway { guild, payload } => {
                let Some(guild_id) = parse_id(&guild).map(GuildId::new) else {
                    return;
                };
                match self.shards.get(&guild_id) {
                    Some(shard) => shard.websocket_message(Message::Text(payload.to_string())),
                    None => tracing::warn!(guild = %guild_id, "no gateway shard for voice payload"),
                }
            }
            SidecarMessage::Status { guild, status } => {
                let Some(guild_id) = parse_id(&guild).map(GuildId::new) else {
                    return;
                };
                tracing::info!(guild = %guild_id, %status, "voice connection status");
                self.deliver(guild_id, VoiceEvent::Status(status));
            }
            SidecarMessage::Audio { guild, user, opus } => {
                let (Some(guild_id), Some(user_id)) = (parse_id(&guild), parse_id(&user)) else {
                    return;
                };
                let Ok(opus) = base64::engine::general_purpose::STANDARD.decode(opus) else {
                    tracing::warn!("voice sidecar sent invalid base64 audio");
                    return;
                };
                self.deliver(
                    GuildId::new(guild_id),
                    VoiceEvent::Audio {
                        user_id: UserId::new(user_id),
                        opus,
                    },
                );
            }
        }
    }

    fn deliver(&self, guild_id: GuildId, event: VoiceEvent) {
        if let Some(sink) = self.sinks.get(&guild_id) {
            let _ = sink.send(event);
        }
    }
}

fn parse_id(value: &str) -> Option<u64> {
    value.parse().ok().filter(|id| *id != 0)
}

/// Finds the sidecar executable: next to the bot binary (release installs), or
/// in `voice-sidecar/` under the working directory (source checkouts, after
/// `bun run build` there).
pub fn sidecar_path() -> anyhow::Result<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(dir) = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf))
    {
        candidates.push(dir.join(SIDECAR_NAME));
    }
    candidates.push(Path::new("voice-sidecar").join(SIDECAR_NAME));
    candidates
        .iter()
        .find(|path| path.is_file())
        .cloned()
        .with_context(|| {
            format!(
                "voice sidecar not found (looked for {}); from a source checkout, run `bun install && bun run build` in voice-sidecar",
                candidates
                    .iter()
                    .map(|path| path.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_sidecar_messages() {
        let audio: SidecarMessage =
            serde_json::from_str(r#"{"op":"audio","guild":"1","user":"2","opus":"AAE="}"#).unwrap();
        assert!(matches!(audio, SidecarMessage::Audio { .. }));
        let status: SidecarMessage =
            serde_json::from_str(r#"{"op":"status","guild":"1","status":"ready"}"#).unwrap();
        assert!(matches!(status, SidecarMessage::Status { ref status, .. } if status == "ready"));
    }
}
