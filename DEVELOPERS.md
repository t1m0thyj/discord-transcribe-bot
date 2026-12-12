# Developer Guide

This guide covers local development and maintenance. User-facing setup and commands are in the [usage guide](USAGE.md).

## Local Verification

Install the current stable Rust toolchain. On Windows, use the Visual Studio Build Tools C++ workload before building native dependencies.

Run these checks before submitting a change:

```bash
cargo fmt --check
cargo test --locked
```

The unit tests cover configuration, audio segmentation, DSP helpers, decode-queue behavior, model-layout detection, transcript persistence, export formatting, and AI response parsing. They do not require a Discord connection, an ASR model, or AI credentials.

For an optional local ASR smoke test, set `ASR_TEST_MODEL_DIR` to a downloaded model directory and `ASR_TEST_PCM_PATH` to a 16 kHz mono audio file containing little-endian float32 samples (raw PCM, without a WAV header), then run:

```bash
cargo test --locked trial_local_asr_model -- --ignored --nocapture
```

It loads the real Rust ASR engine with three threads and `<unk>` token removal, checks that the clip produces nonempty text without those tokens, and prints model load time, the median of five decodes after one warmup, and the transcript. Set `ASR_TEST_LEADING_SILENCE_MS` to the model's recommended padding (250 for Bark Plus; defaults to 0) and optionally `ASR_TEST_MODEL_FAMILY` to its family hint (`nemo_transducer` for Bark Plus). Use the same audio file when comparing models; timings are a local smoke test, not an accuracy benchmark.

## Debug logging

Set `[debug].log_live_transcript = true` in `config.toml` to log finalized utterances. Enable debug logs when running the bot:

```bash
RUST_LOG=debug cargo run
```

In PowerShell, use:

```powershell
$env:RUST_LOG = "debug"
cargo run
```

The terminal includes `live transcription` lines after successful ASR decode and before journal persistence.

## Configuration And Generated Files

- `.env` holds `DISCORD_TOKEN`, an optional API-key variable selected explicitly by `[ai].api_key_env`, and optional `APP_CONFIG_PATH`.
- `config.toml` contains model, AI-provider, audio, transcription, summary, and Discord settings. `transcribe-bot init` embeds and writes the current templates without overwriting local files.
- `models/`, `transcripts/`, `.env`, and `config.toml` are local runtime artifacts and are ignored by Git.
- The bot writes a per-call JSONL journal to `transcripts/`; it removes old journals according to `[transcription].retention_days` after a call finalizes.
- `transcribe-bot doctor` performs preflight validation without connecting to Discord. It checks the resolved configuration and ASR model layout, then queries the selected AI API's model list with transient retries. It does not send a generation request that would consume tokens.

## Transcript format

Transcript exports are chronological Markdown files with YAML front matter:

```text
---
title: "Transcript 2026-07-25 20:15:04 UTC"
type: meeting
date: 2026-07-25T20:15:04Z
duration: "48m 12s"
source: discord
status: complete
attendees:
   - Alice
   - Bob
---

## Transcript

[Alice 0:03] Are we ready to deploy?
[Bob 0:08] I will run the final tests tonight.
```

Each utterance includes its speaker and elapsed call time. The append-only JSONL journal in `transcripts/` is the durable source used to produce this export. The journal is an internal recovery format; integrations should consume the exported Markdown attachment.

## Reference Documents

- [Architecture](ARCHITECTURE.md): runtime flow, state ownership, reliability boundaries, and source map.
- [Usage](USAGE.md): Discord setup, commands, autojoin, transcripts, and health checks.
