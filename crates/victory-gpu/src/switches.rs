//! Speed switches that can be turned off (or on) by an environment
//! variable, each its own, for A/B runs. Ported from fxceless/victory-port
//! (GPL-3.0): `VICTORY_SCRATCH_POOL`, `VICTORY_LIST_POOL`,
//! `VICTORY_ONE_WAIT`, `VICTORY_LATE_WAIT`, `VICTORY_FRAME_CATCHUP`.
//!
//! Diagnostics: `<NAME>_ALTERNATE=<seconds>` turns a switch on and off by
//! turns (on first), logging each turn with the submissions and frames
//! since the last, for an A/B within one run (`PORTPort\alt_ab.py
//! --marker "<NAME>_ALTERNATE: switch"`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub(crate) struct Switch {
    name: &'static str,
    default_on: bool,
    on: OnceLock<bool>,
    #[cfg(feature = "diagnostics")]
    alternate: OnceLock<Option<(std::time::Instant, u64)>>,
    #[cfg(feature = "diagnostics")]
    turn: AtomicU64,
    #[cfg(feature = "diagnostics")]
    counted: [AtomicU64; 2],
}

/// Submissions started, for the turn lines.
pub(crate) static SUBMISSIONS: AtomicU64 = AtomicU64::new(0);
/// Frames presented, for the turn lines.
pub(crate) static FRAMES: AtomicU64 = AtomicU64::new(0);

impl Switch {
    pub(crate) const fn new(name: &'static str, default_on: bool) -> Self {
        Switch {
            name,
            default_on,
            on: OnceLock::new(),
            #[cfg(feature = "diagnostics")]
            alternate: OnceLock::new(),
            #[cfg(feature = "diagnostics")]
            turn: AtomicU64::new(u64::MAX),
            #[cfg(feature = "diagnostics")]
            counted: [AtomicU64::new(0), AtomicU64::new(0)],
        }
    }

    /// The switch's value from `<NAME>` (`0` off, anything else on; unset:
    /// the default), or its turn when it alternates.
    pub(crate) fn on(&self) -> bool {
        #[cfg(feature = "diagnostics")]
        if let Some(on) = self.turn() {
            return on;
        }
        *self.on.get_or_init(|| match std::env::var_os(self.name) {
            None => self.default_on,
            Some(v) => v != "0",
        })
    }

    #[cfg(feature = "diagnostics")]
    fn alternate_every(&self) -> Option<(std::time::Instant, u64)> {
        *self.alternate.get_or_init(|| {
            let s: u64 = std::env::var(format!("{}_ALTERNATE", self.name))
                .ok()?
                .trim()
                .parse()
                .ok()?;
            (s > 0).then(|| (std::time::Instant::now(), s))
        })
    }

    #[cfg(feature = "diagnostics")]
    fn turn(&self) -> Option<bool> {
        let (since, every) = self.alternate_every()?;
        let turn = since.elapsed().as_secs() / every;
        let was = self.turn.swap(turn, Relaxed);
        if was != turn {
            let submissions = SUBMISSIONS.load(Relaxed);
            let frames = FRAMES.load(Relaxed);
            let s = submissions - self.counted[0].swap(submissions, Relaxed);
            let f = frames - self.counted[1].swap(frames, Relaxed);
            tracing::info!(
                "{}_ALTERNATE: switch {} (the last turn: {s} submissions, {f} frames)",
                self.name,
                if turn % 2 == 0 { "on" } else { "off" },
            );
        }
        Some(turn % 2 == 0)
    }
}

/// Lists share their scratch upload chunks through a pool (on by default).
pub(crate) static SCRATCH_POOL: Switch = Switch::new("VICTORY_SCRATCH_POOL", true);
/// Host lists that have run are reset and used again (on by default, as
/// the fork did before the switch).
pub(crate) static LIST_POOL: Switch = Switch::new("VICTORY_LIST_POOL", true);
/// A submission's lists go to the queue in one call with one wait, not
/// list by list (off by default until measured).
pub(crate) static ONE_WAIT: Switch = Switch::new("VICTORY_ONE_WAIT", false);
/// Submissions are sent ahead of the wait for the card (`crate::host::late`;
/// off by default until measured).
pub(crate) static LATE_WAIT: Switch = Switch::new("VICTORY_LATE_WAIT", false);

/// A frame wait for a tick that already passed ends at once
/// (`crate::frame::wait`; off by default until measured).
pub(crate) static FRAME_CATCHUP: Switch = Switch::new("VICTORY_FRAME_CATCHUP", false);

/// Counts since the last frame-rate line, by the indices below.
pub(crate) static MADE: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
/// Host lists made new.
pub(crate) const LISTS_MADE: usize = 0;
/// Host lists taken from the pool.
pub(crate) const LISTS_REUSED: usize = 1;
/// Scratch chunks made new, and their bytes.
pub(crate) const CHUNKS_MADE: usize = 2;
pub(crate) const CHUNK_BYTES: usize = 3;
/// Scratch chunks taken from the pool.
pub(crate) const CHUNKS_REUSED: usize = 4;
/// Host textures made, and the microseconds that took.
pub(crate) const TEXTURES_MADE: usize = 5;
pub(crate) const TEXTURE_US: usize = 6;
/// Of those, made outside a submission (on the title's threads).
pub(crate) const TEXTURES_OUTSIDE: usize = 7;
/// Frame waits, and the microseconds they slept.
pub(crate) const PACE_WAITS: usize = 8;
pub(crate) const PACE_US: usize = 9;

thread_local! {
    static SUBMITTING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether this thread is inside a submission (`Host::execute`).
pub(crate) fn submitting() -> bool {
    SUBMITTING.with(std::cell::Cell::get)
}

/// Marks this thread as inside a submission until dropped.
pub(crate) struct Submitting(bool);

impl Submitting {
    pub(crate) fn begin() -> Self {
        Submitting(SUBMITTING.with(|s| s.replace(true)))
    }
}

impl Drop for Submitting {
    fn drop(&mut self) {
        let was = self.0;
        SUBMITTING.with(|s| s.set(was));
    }
}

pub(crate) fn count(i: usize, n: u64) {
    MADE[i].fetch_add(n, Relaxed);
}

/// The counts since the last call, per frame, as a log line.
pub(crate) fn made_line(frames: f64) -> String {
    let [lm, lr, cm, cb, cr, tm, tu, to, pw, pu] =
        std::array::from_fn::<_, 10, _>(|i| MADE[i].swap(0, Relaxed) as f64 / frames);
    format!(
        "made per frame: {lm:.1} host lists ({lr:.1} reused), {cm:.1} scratch chunks {:.1} MB ({cr:.1} reused), \
         {tm:.1} host textures in {:.1} ms ({to:.1} outside submissions); {pw:.1} frame waits slept {:.1} ms",
        cb / 1e6,
        tu / 1e3,
        pu / 1e3
    )
}
