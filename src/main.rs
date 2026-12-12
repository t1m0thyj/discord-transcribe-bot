mod ai;
mod app;
mod asr;
mod cli;
mod config;
mod voice;

use std::path::Path;
use std::sync::Arc;

use anyhow::Context as _;
use serenity::all::{GatewayIntents, Interaction};
use serenity::async_trait;
use serenity::prelude::*;

use app::AppState;
use config::AppConfig;

struct Handler {
    state: Arc<AppState>,
}

#[async_trait]
impl EventHandler for Handler {
    async fn interaction_create(&self, ctx: Context, interaction: Interaction) {
        match interaction {
            Interaction::Command(command) => {
                app::handle_slash_command(&ctx, &self.state, command).await;
            }
            Interaction::Autocomplete(command) => {
                app::handle_autocomplete(&ctx, &self.state, command).await;
            }
            _ => {}
        }
    }

    async fn message(&self, ctx: Context, msg: serenity::all::Message) {
        app::handle_message(&ctx, &self.state, msg).await;
    }

    async fn ready(&self, ctx: Context, ready: serenity::all::Ready) {
        tracing::info!("Connected as {}", ready.user.name);
        let shard_count = ready.shard.map_or(1, |shard| shard.total);
        self.state
            .voice
            .shard_ready(ctx.shard_id.0, shard_count, ready.user.id, ctx.shard.clone());
        if let Err(e) = app::register_commands(&ctx).await {
            tracing::error!("failed to register slash commands: {e:#}");
        }
    }

    async fn voice_server_update(&self, _ctx: Context, event: serenity::all::VoiceServerUpdateEvent) {
        self.state.voice.voice_server_update(&event);
    }

    async fn voice_state_update(
        &self,
        ctx: Context,
        old: Option<serenity::all::VoiceState>,
        new: serenity::all::VoiceState,
    ) {
        if new.user_id == ctx.cache.current_user().id {
            self.state.voice.voice_state_update(&new);
        }

        if let Some(guild_id) = new.guild_id {
            app::maybe_autojoin_on_voice_state(
                &ctx,
                &self.state,
                guild_id,
                old.clone(),
                new.clone(),
            )
            .await;

            if let Err(e) =
                app::maybe_finalize_on_empty_voice_channel(&ctx, &self.state, guild_id, old, new)
                    .await
            {
                tracing::warn!("voice-state finalize check failed: {e:#}");
            }
        }
    }
}

fn main() -> anyhow::Result<()> {
    init_rustls_crypto_provider();

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("failed to build tokio runtime")?;

    runtime.block_on(run())
}

fn init_rustls_crypto_provider() {
    // Required when reqwest uses rustls-no-provider.
    // Ignore "already installed" in case dependencies initialize first.
    let _ = rustls::crypto::ring::default_provider().install_default();
}

async fn run() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
                tracing_subscriber::EnvFilter::new(
                    "warn,transcribe_bot=info",
                )
            }),
        )
        .init();

    match cli::command_from_env()? {
        cli::Command::Init => {
            cli::initialize_current_directory()?;
            return Ok(());
        }
        cli::Command::Doctor => {
            cli::run_doctor().await?;
            return Ok(());
        }
        cli::Command::Download { repo_id } => {
            cli::download_model(&repo_id)?;
            return Ok(());
        }
        cli::Command::Help => return Ok(()),
        cli::Command::Run => {}
    }

    if should_initialize_automatically() {
        cli::initialize_current_directory()?;
        anyhow::bail!(
            "configuration was created; configure .env and config.toml, then run transcribe-bot again"
        );
    }

    let cfg = AppConfig::from_env()?;

    let state = Arc::new(AppState::new(cfg.clone()).context("initializing app state")?);

    let intents = GatewayIntents::GUILDS
        | GatewayIntents::GUILD_MESSAGES
        | GatewayIntents::MESSAGE_CONTENT
        | GatewayIntents::GUILD_VOICE_STATES;

    let mut client = serenity::Client::builder(&cfg.discord_token, intents)
        .event_handler(Handler { state })
        .await?;

    client.start().await?;
    Ok(())
}

fn should_initialize_automatically() -> bool {
    let config_path = &config::resolve_config_path();
    config_path == Path::new("config.toml") && !config_path.exists()
}
