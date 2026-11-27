//! The `audio voices` line: what our decoders, the DSP and the coprocessor
//! queue lose, counted so that one session tells whether a sound the title
//! played went silent in our code or never reached it (in-game phone calls
//! were the first such report).
//!
//! Counts run from the start. A thread of ours prints the line once a
//! minute while anything moves, and at once (at most every 5 s) when a count
//! that must stay 0 moves; the first voices of each such class are named on
//! a warning line of their own. Nothing here changes what the title hears.
//! `VICTORY_AUDIO_COUNTS=0` turns all of it off.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::Duration;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Count {
    XmaVoices,
    /// A frame of the voice did not decode.
    XmaBad,
    /// Frames decoded, every sample 0.
    XmaSilent,
    /// The input ran out before one frame.
    XmaEmpty,
    /// The input ran out, the title gave the voice more, and none of it was
    /// decoded (`VICTORY_XMA_REFILL` off): silent from there.
    XmaCutShort,
    /// Voices that went on after their input ran out (`VICTORY_XMA_REFILL=1`).
    XmaResumed,
    OpusStreams,
    OpusPackets,
    /// A packet the decoder refused, one for a stream not active, or one
    /// without bytes.
    OpusBad,
    /// An activation we refused.
    OpusRefused,
    /// Packets decoded, every sample 0.
    OpusSilent,
    /// An activation we refused.
    DspRefused,
    /// Blocks with sound in them that the DSP returns as silence (its
    /// transforms are not computed: reverb returns are dry by design).
    DspConvolutionSound,
    DspTransformSound,
    /// Coprocessor commands acknowledged but not carried out.
    CommandsNotCarriedOut,
    /// Coprocessor messages lost to a full queue.
    MessagesDropped,
    /// Files the title opened through Media Foundation (the host decodes
    /// them: video with its sound track).
    MediaOpened,
    /// Files Media Foundation could not open.
    MediaFailed,
}

const COUNTS: usize = 18;

impl Count {
    const ALL: [Count; COUNTS] = [
        Count::XmaVoices,
        Count::XmaBad,
        Count::XmaSilent,
        Count::XmaEmpty,
        Count::XmaCutShort,
        Count::XmaResumed,
        Count::OpusStreams,
        Count::OpusPackets,
        Count::OpusBad,
        Count::OpusRefused,
        Count::OpusSilent,
        Count::DspRefused,
        Count::DspConvolutionSound,
        Count::DspTransformSound,
        Count::CommandsNotCarriedOut,
        Count::MessagesDropped,
        Count::MediaOpened,
        Count::MediaFailed,
    ];

    /// Counts that stay 0 in a session where our code loses no voice.
    fn must_be_zero(self) -> bool {
        !matches!(
            self,
            Count::XmaVoices
                | Count::XmaResumed
                | Count::OpusStreams
                | Count::OpusPackets
                | Count::DspConvolutionSound
                | Count::DspTransformSound
                | Count::MediaOpened
        )
    }

    fn name(self) -> &'static str {
        match self {
            Count::XmaVoices => "xma voices",
            Count::XmaBad => "xma bad",
            Count::XmaSilent => "xma silent",
            Count::XmaEmpty => "xma empty",
            Count::XmaCutShort => "xma cut short",
            Count::XmaResumed => "xma resumed (VICTORY_XMA_REFILL)",
            Count::OpusStreams => "opus streams",
            Count::OpusPackets => "opus packets",
            Count::OpusBad => "opus bad",
            Count::OpusRefused => "opus refused",
            Count::OpusSilent => "opus silent",
            Count::DspRefused => "dsp refused",
            Count::DspConvolutionSound => "dsp convolution blocks with sound returned silent",
            Count::DspTransformSound => "dsp transform blocks with sound returned silent",
            Count::CommandsNotCarriedOut => "coprocessor commands not carried out",
            Count::MessagesDropped => "coprocessor messages dropped",
            Count::MediaOpened => "media files opened",
            Count::MediaFailed => "media files that did not open",
        }
    }
}

static TOTALS: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
static NAMED: [AtomicU32; COUNTS] = [const { AtomicU32::new(0) }; COUNTS];
/// Voices of one class named on a warning line of their own.
const NAMED_PER_CLASS: u32 = 8;

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("VICTORY_AUDIO_COUNTS").as_deref(), Ok("0")))
}

pub(crate) fn add(count: Count, n: u64) {
    if on() {
        TOTALS[count as usize].fetch_add(n, Relaxed);
        start();
    }
}

/// Counts one voice lost to a must-be-0 class and names the first few.
pub(crate) fn lost(count: Count, detail: impl FnOnce() -> String) {
    if !on() {
        return;
    }
    TOTALS[count as usize].fetch_add(1, Relaxed);
    if NAMED[count as usize].fetch_add(1, Relaxed) < NAMED_PER_CLASS {
        tracing::warn!("audio voice lost ({}): {}", count.name(), detail());
    }
    start();
}

#[cfg(test)]
pub(crate) fn total(count: Count) -> u64 {
    TOTALS[count as usize].load(Relaxed)
}

/// The line for the totals `now`, with what moved since `last` in brackets.
fn line(now: &[u64; COUNTS], last: &[u64; COUNTS]) -> String {
    let part = |zero: bool| {
        Count::ALL
            .iter()
            .filter(|c| c.must_be_zero() == zero)
            .map(|&c| {
                let (n, moved) = (now[c as usize], now[c as usize] - last[c as usize]);
                match moved {
                    0 => format!("{} {n}", c.name()),
                    _ => format!("{} {n} (+{moved})", c.name()),
                }
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    format!(
        "audio voices (VICTORY_AUDIO_COUNTS), since the start: {}; MUST BE 0: {}",
        part(false),
        part(true)
    )
}

fn start() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("victory audio counts".into())
            .spawn(|| {
                let mut last = [0u64; COUNTS];
                let mut since = 0u32;
                loop {
                    std::thread::sleep(Duration::from_secs(5));
                    since += 1;
                    let now: [u64; COUNTS] = std::array::from_fn(|i| TOTALS[i].load(Relaxed));
                    let alarm = Count::ALL
                        .iter()
                        .any(|&c| c.must_be_zero() && now[c as usize] != last[c as usize]);
                    if alarm || (since >= 12 && now != last) {
                        tracing::info!("{}", line(&now, &last));
                        (last, since) = (now, 0);
                    }
                }
            });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_names_every_count_and_what_moved() {
        let mut now = [0u64; COUNTS];
        let mut last = [0u64; COUNTS];
        now[Count::XmaVoices as usize] = 7;
        last[Count::XmaVoices as usize] = 5;
        now[Count::OpusBad as usize] = 2;
        let line = line(&now, &last);
        let (counted, zero) = line.split_once("MUST BE 0: ").unwrap();
        assert!(
            counted.contains("xma voices 7 (+2), xma resumed (VICTORY_XMA_REFILL) 0, opus streams 0,"),
            "{line}"
        );
        assert!(counted.ends_with("media files opened 0; "), "{line}");
        assert!(
            zero.starts_with("xma bad 0, xma silent 0, xma empty 0, xma cut short 0, opus bad 2 (+2),"),
            "{line}"
        );
        assert!(zero.ends_with("coprocessor messages dropped 0, media files that did not open 0"), "{line}");
        for count in Count::ALL {
            assert_eq!(line.matches(count.name()).count(), 1, "{line}");
        }
    }
}
