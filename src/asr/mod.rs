mod audio;
mod decoder;
mod frontend;
mod models;
mod pipeline;

pub(crate) use models::{resolve_model_dir, validate_model_layout};

pub use audio::{decode_queue_capacity, decode_queue_depth, SessionAudio, SessionAudioConfig, TICK};
pub use pipeline::{
    should_dispatch_chunk, transcribe_mono_pcm, trim_finalize_tail, AsrEngine, Streams,
};
