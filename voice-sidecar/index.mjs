// Voice sidecar for transcribe-bot.
//
// The Rust bot owns the Discord gateway connection. This process owns only the
// voice connection (voice gateway, UDP, transport and DAVE decryption), using
// @discordjs/voice. The two talk over stdio with newline-delimited JSON:
//
//   bot -> sidecar (stdin)
//     {"op":"join","guild":"<id>","channel":"<id>"}
//     {"op":"leave","guild":"<id>"}
//     {"op":"voice_state","guild":"<id>","data":{...VOICE_STATE_UPDATE for the bot user}}
//     {"op":"voice_server","guild":"<id>","data":{...VOICE_SERVER_UPDATE}}
//
//   sidecar -> bot (stdout)
//     {"op":"gateway","guild":"<id>","payload":{...}}   main-gateway payload to send (op 4)
//     {"op":"status","guild":"<id>","status":"<VoiceConnectionStatus>"}
//     {"op":"audio","guild":"<id>","user":"<id>","opus":"<base64 Opus packet>"}
//
// stdout carries only protocol messages; diagnostics go to stderr.

import { createInterface } from 'node:readline';
import {
  EndBehaviorType,
  VoiceConnectionStatus,
  entersState,
  getVoiceConnection,
  joinVoiceChannel,
} from '@discordjs/voice';

const adapters = new Map();

function send(message) {
  process.stdout.write(`${JSON.stringify(message)}\n`);
}

function join(guild, channel) {
  getVoiceConnection(guild)?.destroy();

  const connection = joinVoiceChannel({
    guildId: guild,
    channelId: channel,
    selfDeaf: false,
    selfMute: true,
    adapterCreator: (methods) => {
      adapters.set(guild, methods);
      return {
        sendPayload(payload) {
          send({ op: 'gateway', guild, payload });
          return true;
        },
        destroy() {
          if (adapters.get(guild) === methods) adapters.delete(guild);
        },
      };
    },
  });

  connection.on('stateChange', (oldState, newState) => {
    if (oldState.status !== newState.status) {
      send({ op: 'status', guild, status: newState.status });
    }
  });

  // Documented @discordjs/voice pattern: a Disconnected connection that does not
  // start reconnecting on its own (kicked, channel deleted) is finished.
  connection.on(VoiceConnectionStatus.Disconnected, async () => {
    try {
      await Promise.race([
        entersState(connection, VoiceConnectionStatus.Signalling, 5_000),
        entersState(connection, VoiceConnectionStatus.Connecting, 5_000),
      ]);
    } catch {
      if (connection.state.status !== VoiceConnectionStatus.Destroyed) connection.destroy();
    }
  });

  connection.on('error', (error) => {
    console.error(`[voice-sidecar] guild ${guild}: ${error?.stack ?? error}`);
  });

  const { receiver } = connection;
  receiver.speaking.on('start', (user) => {
    if (receiver.subscriptions.has(user)) return;
    const stream = receiver.subscribe(user, { end: { behavior: EndBehaviorType.Manual } });
    stream.on('data', (packet) => {
      send({ op: 'audio', guild, user, opus: packet.toString('base64') });
    });
    stream.on('error', (error) => {
      console.error(`[voice-sidecar] guild ${guild} user ${user}: ${error?.stack ?? error}`);
    });
  });
}

function leave(guild) {
  const connection = getVoiceConnection(guild);
  if (connection && connection.state.status !== VoiceConnectionStatus.Destroyed) {
    connection.destroy();
  } else {
    send({ op: 'status', guild, status: VoiceConnectionStatus.Destroyed });
  }
}

function handle(message) {
  switch (message.op) {
    case 'join':
      join(message.guild, message.channel);
      break;
    case 'leave':
      leave(message.guild);
      break;
    case 'voice_state':
      adapters.get(message.guild)?.onVoiceStateUpdate(message.data);
      break;
    case 'voice_server':
      adapters.get(message.guild)?.onVoiceServerUpdate(message.data);
      break;
    default:
      console.error(`[voice-sidecar] unknown op: ${message.op}`);
  }
}

const input = createInterface({ input: process.stdin });
input.on('line', (line) => {
  if (!line.trim()) return;
  try {
    handle(JSON.parse(line));
  } catch (error) {
    console.error(`[voice-sidecar] failed to handle message: ${error?.stack ?? error}`);
  }
});
// The bot exited; nothing left to serve.
input.on('close', () => process.exit(0));
