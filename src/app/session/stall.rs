//! Detects a speaker whose audio cannot be decrypted.
//!
//! djs-voice reports speaking from raw packet arrival, before decryption, and
//! drops packets it cannot decrypt. A speaker who keeps talking while their
//! audio stream delivers nothing therefore points to a broken receive path
//! (usually out-of-sync DAVE keys) rather than silence.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use serenity::all::UserId;

/// Bursts shorter than this are ignored (a cough, a click, a key press).
const MIN_BURST: Duration = Duration::from_secs(1);
/// Consecutive long bursts without audio that count as a stall.
pub const SILENT_BURSTS_FOR_STALL: u32 = 3;

struct Burst {
    started: Instant,
    audio_packets: u32,
}

#[derive(Default)]
pub struct StallDetector {
    bursts: HashMap<UserId, Burst>,
    silent_runs: HashMap<UserId, u32>,
}

impl StallDetector {
    pub fn speaking_started(&mut self, user_id: UserId, now: Instant) {
        self.bursts.insert(
            user_id,
            Burst {
                started: now,
                audio_packets: 0,
            },
        );
    }

    pub fn audio(&mut self, user_id: UserId) {
        if let Some(burst) = self.bursts.get_mut(&user_id) {
            burst.audio_packets += 1;
        }
    }

    /// Ends the user's burst. Returns the number of consecutive silent bursts
    /// when it reaches [`SILENT_BURSTS_FOR_STALL`].
    pub fn speaking_stopped(&mut self, user_id: UserId, now: Instant) -> Option<u32> {
        let burst = self.bursts.remove(&user_id)?;
        if now.saturating_duration_since(burst.started) < MIN_BURST {
            return None;
        }
        if burst.audio_packets > 0 {
            self.silent_runs.remove(&user_id);
            return None;
        }
        let runs = self.silent_runs.entry(user_id).or_default();
        *runs += 1;
        (*runs >= SILENT_BURSTS_FOR_STALL).then_some(*runs)
    }

    /// Forgets all state, after the call is rejoined.
    pub fn reset(&mut self) {
        self.bursts.clear();
        self.silent_runs.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const USER: UserId = UserId::new(7);

    fn burst(detector: &mut StallDetector, start: Instant, length: Duration, packets: u32) -> Option<u32> {
        detector.speaking_started(USER, start);
        for _ in 0..packets {
            detector.audio(USER);
        }
        detector.speaking_stopped(USER, start + length)
    }

    #[test]
    fn three_long_silent_bursts_are_a_stall() {
        let mut detector = StallDetector::default();
        let now = Instant::now();
        assert_eq!(burst(&mut detector, now, Duration::from_secs(2), 0), None);
        assert_eq!(burst(&mut detector, now, Duration::from_secs(2), 0), None);
        assert_eq!(burst(&mut detector, now, Duration::from_secs(2), 0), Some(3));
    }

    #[test]
    fn audio_resets_the_run() {
        let mut detector = StallDetector::default();
        let now = Instant::now();
        burst(&mut detector, now, Duration::from_secs(2), 0);
        burst(&mut detector, now, Duration::from_secs(2), 0);
        assert_eq!(burst(&mut detector, now, Duration::from_secs(2), 50), None);
        assert_eq!(burst(&mut detector, now, Duration::from_secs(2), 0), None);
    }

    #[test]
    fn short_bursts_are_ignored() {
        let mut detector = StallDetector::default();
        let now = Instant::now();
        for _ in 0..5 {
            assert_eq!(burst(&mut detector, now, Duration::from_millis(400), 0), None);
        }
    }

    #[test]
    fn reset_forgets_previous_silent_bursts() {
        let mut detector = StallDetector::default();
        let now = Instant::now();
        burst(&mut detector, now, Duration::from_secs(2), 0);
        burst(&mut detector, now, Duration::from_secs(2), 0);
        detector.reset();
        assert_eq!(burst(&mut detector, now, Duration::from_secs(2), 0), None);
    }

    #[test]
    fn stop_without_start_is_ignored() {
        let mut detector = StallDetector::default();
        assert_eq!(detector.speaking_stopped(USER, Instant::now()), None);
    }
}
