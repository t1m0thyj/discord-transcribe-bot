//! Discord voice through djs-voice.
//!
//! Serenity owns the main gateway connection; djs-voice owns each voice
//! connection (voice gateway v8 with buffered resume, UDP, transport and DAVE
//! end-to-end decryption). This module relays the gateway messages djs-voice
//! needs and adapts its IDs to serenity's.

use std::error::Error;
use std::sync::{Arc, OnceLock};

use anyhow::Context as _;
use dashmap::DashMap;
use djs_model::gateway::payload::{UpdateVoiceState, VoiceServerUpdate, VoiceStateUpdate};
use djs_model::gateway::DispatchEvent;
use djs_voice::{JoinOptions, VoiceGateway, VoiceManager};
use serde_json::json;
use serenity::all::{ChannelId, GuildId, ShardMessenger, UserId, VoiceServerUpdateEvent, VoiceState};
use tokio_tungstenite::tungstenite::Message;

pub use djs_voice::{Call, CallEvent, DisconnectReason, ReceiveOptions, VoiceData};

/// Sends djs-voice's Opcode 4 requests through serenity's shards.
#[derive(Clone, Default)]
struct Shards(Arc<DashMap<u32, ShardMessenger>>);

impl VoiceGateway for Shards {
    fn send(
        &self,
        shard_id: u32,
        command: &UpdateVoiceState,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        let shard = self
            .0
            .get(&shard_id)
            .ok_or_else(|| format!("gateway shard {shard_id} is not connected"))?;
        let payload = json!({ "op": 4, "d": command }).to_string();
        shard.websocket_message(Message::Text(payload));
        Ok(())
    }
}

#[derive(Default)]
pub struct Voice {
    shards: Shards,
    manager: OnceLock<VoiceManager>,
}

impl Voice {
    /// Registers a connected shard; creates the voice manager on the first call.
    pub fn shard_ready(
        &self,
        shard_id: u32,
        shard_count: u32,
        bot_user_id: UserId,
        shard: ShardMessenger,
    ) {
        self.shards.0.insert(shard_id, shard);
        self.manager.get_or_init(|| {
            VoiceManager::new(
                djs_model::id::UserId::new(bot_user_id.get()),
                shard_count,
                self.shards.clone(),
            )
        });
    }

    fn manager(&self) -> anyhow::Result<&VoiceManager> {
        self.manager
            .get()
            .context("not connected to the Discord gateway yet")
    }

    /// Joins a voice channel, undeafened so the bot receives audio, and returns
    /// once the call is connected.
    pub async fn join(&self, guild_id: GuildId, channel_id: ChannelId) -> anyhow::Result<Call> {
        let options = JoinOptions::new().self_deaf(false).self_mute(true);
        let call = self
            .manager()?
            .join_with(
                djs_model::id::GuildId::new(guild_id.get()),
                djs_model::id::ChannelId::new(channel_id.get()),
                options,
            )
            .await?;
        Ok(call)
    }

    /// Leaves the guild's voice channel, if the bot is in one.
    pub async fn leave(&self, guild_id: GuildId) {
        let Some(call) = self
            .manager
            .get()
            .and_then(|manager| manager.get(djs_model::id::GuildId::new(guild_id.get())))
        else {
            return;
        };
        if let Err(error) = call.leave().await {
            tracing::warn!(guild = %guild_id, "failed to send voice leave to the gateway: {error}");
        }
    }

    /// Forwards a VOICE_STATE_UPDATE; djs-voice uses only the bot's own.
    pub fn voice_state_update(&self, state: &VoiceState) {
        let (Some(manager), Some(guild_id)) = (self.manager.get(), state.guild_id) else {
            return;
        };
        let data = json!({
            "guild_id": guild_id.to_string(),
            "channel_id": state.channel_id.map(|id| id.to_string()),
            "user_id": state.user_id.to_string(),
            "session_id": state.session_id,
            "deaf": state.deaf,
            "mute": state.mute,
            "self_deaf": state.self_deaf,
            "self_mute": state.self_mute,
            "self_video": state.self_video,
            "suppress": state.suppress,
            "request_to_speak_timestamp": null,
        });
        match serde_json::from_value::<VoiceStateUpdate>(data) {
            Ok(update) => manager.process(&DispatchEvent::VoiceStateUpdate(Box::new(update))),
            Err(error) => tracing::warn!(guild = %guild_id, "unusable voice state update: {error}"),
        }
    }

    /// Forwards a VOICE_SERVER_UPDATE.
    pub fn voice_server_update(&self, event: &VoiceServerUpdateEvent) {
        let (Some(manager), Some(guild_id)) = (self.manager.get(), event.guild_id) else {
            return;
        };
        let data = json!({
            "guild_id": guild_id.to_string(),
            "token": event.token,
            "endpoint": event.endpoint,
        });
        match serde_json::from_value::<VoiceServerUpdate>(data) {
            Ok(update) => manager.process(&DispatchEvent::VoiceServerUpdate(Box::new(update))),
            Err(error) => tracing::warn!(guild = %guild_id, "unusable voice server update: {error}"),
        }
    }
}

/// Converts a djs-voice user ID to serenity's.
pub fn user_id(user_id: djs_model::id::UserId) -> UserId {
    UserId::new(user_id.get())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gateway_payloads_deserialize_into_djs_model() {
        let state: VoiceStateUpdate = serde_json::from_value(json!({
            "guild_id": "1",
            "channel_id": "2",
            "user_id": "3",
            "session_id": "session",
            "deaf": false,
            "mute": false,
            "self_deaf": false,
            "self_mute": true,
            "self_video": false,
            "suppress": false,
            "request_to_speak_timestamp": null,
        }))
        .unwrap();
        assert_eq!(state.0.session_id, "session");

        let server: VoiceServerUpdate = serde_json::from_value(json!({
            "guild_id": "1",
            "token": "token",
            "endpoint": "example.discord.media:443",
        }))
        .unwrap();
        assert_eq!(server.guild_id.get(), 1);
    }
}
