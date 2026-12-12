# Architecture

This document describes the implemented runtime, its durability boundaries, and the code that owns each stage. For installation and commands, see the [README](README.md) and [usage guide](USAGE.md).

## System Boundaries

- One active call session per guild.
- Speech recognition runs locally through one configured sherpa-onnx model.
- The transcript is utterance-final: no partial text or later revisions are emitted.
- Finalized utterances are journaled incrementally to disk before export.
- An OpenAI-compatible API is used only for optional Q&A and summaries, not speech recognition.

## Detailed Runtime Flow

```mermaid
flowchart TD
	Join["/join or autojoin"] --> Start["Create CallSession and JSONL journal"]
	Start --> Attach["Join voice with djs-voice"]

	Voice["djs-voice: decoded 48 kHz stereo PCM per speaker"] --> Ingest["Per-user ingest frontend"]
	Tick["20 ms tick"] --> Silence["Advance silence for users not speaking"]
	Silence --> Segment

	Ingest --> Downmix["Stereo downmix and high-pass filter"]
	Downmix --> Denoise["Optional denoiser and bypass hysteresis"]
	Denoise --> Resample["48 kHz to 16 kHz resample"]
	Resample --> Vad["VAD, preroll, and hangover"]
	Vad --> Segment{"Endpoint or rolling limit?"}
	Segment -- "No" --> Buffer["Keep per-user PCM buffer"]
	Buffer --> Ingest
	Segment -- "Yes" --> Gate["RMS and voiced-tick dispatch gate"]
	Gate -- "Rejected" --> Drop["Record no transcript line"]
	Gate -- "Accepted" --> Queue["Global FIFO decode queue, capacity 8"]
	Queue -- "Full" --> Shed["Drop oldest queued chunk and count shed"]
	Queue --> Worker["Single async decode worker"]
	Worker --> Blocking["spawn_blocking ASR decode"]
	Blocking --> Text{"Usable text?"}
	Text -- "No or error" --> Metrics["Log and update health counters"]
	Text -- "Yes" --> Commit["Send finalized Utterance to per-guild writer"]
	Commit --> Memory["Append active CallSession transcript"]
	Memory --> Journal["Append and flush JSONL journal"]

	Commands["/log and /ask"] --> Memory
	Commands --> AI["Configured OpenAI-compatible API"]
	Leave["/leave or channel becomes empty"] --> Flush["Settle capture and flush per-user buffers"]
	Flush --> Drain["Bounded decode and commit drain"]
	Drain --> Load["Reload persisted JSONL journal"]
	Load --> Export["Build Markdown transcript and upload to Discord"]
	Export --> Thread["Create transcript thread and cache context"]
	Thread --> AI
```

The queue is global across guilds, bounded to eight chunks, and intentionally sheds the oldest queued item when full. This caps memory and latency growth at the cost of missing audio under sustained overload.

## Voice Connection

Discord voice uses djs-voice. Serenity keeps the bot's single Discord gateway connection; `src/voice.rs` relays the bot's voice state and voice server updates to djs-voice and sends its voice-state requests through serenity's shards. djs-voice handles the voice gateway (v8, with buffered resume), UDP, transport decryption, DAVE end-to-end decryption (including rejoining the MLS group after an invalid commit or welcome), and Opus decoding. The session subscribes to each user's decoded audio the first time they speak.

## Audio And Transcription

- Per-user ingest frontend combines DSP/VAD state + rolling buffer.
- Pipeline stages: downmix, high-pass, optional denoise, 48k->16k resample, VAD, endpointing.
- Rolling ingest bounds long speech segments and dispatches chunks through a bounded decode queue.
- Rollover chooses a split near the context boundary using a min-RMS search window to avoid cutting through louder speech.
- Dispatch gating rejects chunks without enough voiced activity or above the implausible text-rate threshold.

## Transcript Durability And Ordering

- Transcript commits are append-only and persisted incrementally to JSONL.
- The writer maintains the active in-memory transcript, then flushes each JSONL record.
- Export reloads the persisted JSONL journal rather than trusting only in-memory state.
- Finalization settles capture, flushes buffered speech, and waits for decode and commits with bounded timeouts.
- A timeout can produce a partial export; it is preferred over a permanently blocked shutdown.

## State Ownership

- `CallSession`: active transcript, Discord channel IDs, timestamps, and JSONL path.
- `GuildRuntime`: utterance sender, voice connection status, packet counters, and decode state.
- `UserStreamState`: per-user DSP/VAD state and rolling PCM buffer.
- `ThreadContext`: cached exported transcript and bounded Q&A turn history.

## Failure Handling And Observability

- If a speaker talks through three bursts of over a second each while none of their audio can be decrypted (usually out-of-sync DAVE keys), the bot leaves and rejoins the call, at most twice per call, and logs a warning. Speaking events come from packet arrival, before decryption, so silence never triggers this.
- Voice reconnection is handled by djs-voice. If the voice connection closes for good (the bot is kicked or the channel is deleted), the call is finalized.
- Resample failures, ASR errors, journal failures, and queue shedding are logged; voice and decode counters are reflected in `/status`.
- A poisoned decode-queue mutex is recovered rather than crashing the worker.
- Journal write failures are logged; later queued records continue to be processed, but the failed utterance is not durable.

## Configuration Model

Secrets and file selection are environment-driven:

- `DISCORD_TOKEN` is required.
- `[ai].api_key_env` optionally selects an environment variable containing the API bearer token. No authentication header is sent when it is omitted.
- `APP_CONFIG_PATH` optionally selects a TOML file; it defaults to `config.toml`.

All other runtime settings live in `config.toml`: AI provider/model and timeout, ASR model directory and threads, denoiser, endpointing and rolling-buffer limits, journal retention, autojoin suffix, debug logging, and summary behavior. See [config.example.toml](config.example.toml) for defaults.

Before normal startup, the CLI handles `init`, `doctor`, and help requests. `init` creates missing default templates without overwriting existing files; a normal launch with no default `config.toml` runs the same initialization and exits. `doctor` validates the resolved configuration and ASR model, then queries the AI API's model list with transient retries and without sending a generation request.

## Module Map

- `src/main.rs`: process startup, Discord intents, and event routing.
- `src/cli.rs`: startup command parsing, template initialization, and local preflight checks.
- `src/config.rs`: `.env`, TOML, and runtime configuration resolution.
- `src/ai/`: AI client facade and prompt construction (`mod.rs`), OpenAI-compatible HTTP transport (`openai.rs`), and SSE parsing (`stream.rs`).
- `src/voice.rs`: djs-voice manager and gateway relay.
- `src/asr/audio.rs`: per-user ingest, segmentation, and decode dispatch.
- `src/asr/frontend.rs`: downmix, high-pass, denoise bypass, resampling, VAD, and preroll.
- `src/asr/pipeline.rs`: recognizer setup, dispatch gate, tail trim, and stream-state types.
- `src/asr/models.rs`: model-layout detection and sherpa-onnx recognizer wiring.
- `src/asr/decoder.rs`: global bounded decode queue and worker.
- `src/app/`: command handling, sessions, journal, autojoin, export, and thread context.

## Intentional Limits

- No partial or revised captions are shown during speech.
- The decode dispatcher has one worker and a global bounded queue; overload sheds chunks rather than growing without bound.
- Thread Q&A history is in memory and intentionally bounded.
- Active runtime state is not restored after a process restart; persisted transcripts remain available for export and thread-context reload.
