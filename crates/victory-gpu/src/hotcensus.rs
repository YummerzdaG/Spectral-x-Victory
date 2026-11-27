//! `VICTORY_HOT_CENSUS=1` (diagnostics; off by default): a census of the write faults on guarded view memory
//! (`crate::watch`), by block, said with the frame-rate lines ([`line`]). Counts only: no guard, no note of the
//! journal, no copy and no answer changes.
//!
//! What it is for (`PORTPort/face/DESIGN_hot_blocks.md`): a block the title writes every frame costs a fault on a
//! title thread and two `VirtualProtect` a frame to learn what is known. Left writable and reported written at
//! every asking it would cost neither, and never be stale; but everything that reads it would take it again at
//! every asking, written or not. Whether that pays depends on how many blocks are written every frame and how
//! often they are read, which this counts: the faults by how many of the last 16 frames the block faulted in, the
//! calls that make blocks read-only again by why the block was open, and, for each of a few rules run beside the
//! guards ([`RULES`]), what the rule would have saved and what it would have had the readers take.
//!
//! One lock of its own ([`CENSUS`]), taken after the guards' (the fault handler, the re-arming) or alone (the
//! readers, and only when a block a rule holds lies in their range: [`HELD`] says so with no lock). Not for a
//! timed run.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::watch::{Bits, PAGE};

/// The guards' unit.
const BLOCK: usize = PAGE;

/// The rules run beside the guards: a block is held open after this many frames in a row with a fault, and
/// looked at again (guarded for a frame) after this many frames held.
pub(crate) const RULES: [(u16, u64); 4] = [(2, 16), (4, 16), (8, 16), (4, 64)];
const R: usize = RULES.len();

/// Who asks about view memory: a host copy's refresh, a texture's check, the pass over the view heap, the look
/// under flights.
pub(crate) const COPY: usize = 0;
pub(crate) const TEXTURE: usize = 1;
pub(crate) const HEAP: usize = 2;
pub(crate) const UNDER: usize = 3;
const KINDS: usize = 4;

/// Whether the census is kept. Read first where the write fault's handler is registered (`crate::watch`'s
/// `install`): reading the environment allocates, and the handler asks this.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_HOT_CENSUS").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "the write faults on guarded view memory are counted by block, and rules that would leave a block \
                 written every frame open are run beside the guards (VICTORY_HOT_CENSUS=1: counts only, nothing changes; \
                 not for a timed run)"
            );
        }
        on
    })
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`on`], for its thread only.
    pub(crate) static TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// What a rule makes of a block.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
enum Held {
    /// Guarded as ever.
    #[default]
    Cold,
    /// Held open since the frame beside it.
    Open,
    /// Guarded for a look since the frame beside it: a fault in that frame or the next holds it open again.
    Probe,
}

/// What the census keeps of a block ever made read-only.
#[derive(Clone, Copy, Default)]
struct Block {
    /// The frame of its last fault, plus one (0: none yet).
    last: u64,
    /// Bit k: it faulted in the frame k before that one.
    mask: u16,
    /// Frames in a row with a fault, the last of them `last`.
    run: u16,
    /// Faults in that frame.
    in_frame: u16,
    /// Faults since the last line.
    window: u32,
    /// When it was last made read-only and when it last faulted ([`Census::now`]; 0: never).
    armed_at: u64,
    fault_at: u64,
    /// Why it is open, if it is: 0 new or remapped, 1 a fault, 2 a write the runtime told of or another view's.
    cause: u8,
    /// By rule: what the rule makes of it, and since which frame.
    held: [(Held, u64); R],
}

/// A rule's counts since the last line.
#[derive(Clone, Copy)]
struct Rule {
    /// Blocks held open, summed over the frames.
    held_frames: u64,
    /// Faults on blocks it held open.
    saved_faults: u64,
    /// Calls that made runs holding such blocks read-only; the calls the rest of those runs would take; the
    /// blocks left alone.
    calls_old: u64,
    calls_new: u64,
    blocks_left: u64,
    /// By reader: askings whose range held such a block, and the bytes the reader would take for it.
    asked: [(u64, u64); KINDS],
    /// For host copies: those bytes if a copy took a held block once a submission.
    once: u64,
    /// By reader: the bytes it took of such blocks.
    took: [u64; KINDS],
    /// Blocks that went open, went cold after a look, and looks begun.
    opened: u64,
    cooled: u64,
    probes: u64,
}

impl Rule {
    const ZERO: Rule = Rule {
        held_frames: 0,
        saved_faults: 0,
        calls_old: 0,
        calls_new: 0,
        blocks_left: 0,
        asked: [(0, 0); KINDS],
        once: 0,
        took: [0; KINDS],
        opened: 0,
        cooled: 0,
        probes: 0,
    };
}

/// The counts since the last line.
struct Counts {
    /// Frames gone by.
    frames: u64,
    /// Faults; a block's first of a frame; blocks with a second one in the frame; faults on blocks guarded
    /// together with other views of their pages; faults on blocks the census never saw made read-only.
    faults: u64,
    blocks: u64,
    twice: u64,
    many: u64,
    unseen: u64,
    /// By in how many of the last 16 frames the block faulted ([`bucket`]): faults, blocks' first of a frame, and
    /// the faults on blocks of more than one view.
    by_frames: [(u64, u64, u64); 5],
    /// Faults by who asks about the block: each reader alone, several, nobody.
    by_reader: [u64; KINDS + 2],
    /// Faults by the time since the block was made read-only, and blocks made read-only again after a fault by
    /// the time since that fault ([`span`]): what a block left open for a few milliseconds after a write would
    /// save (after avatarmanz 7bc7c074's and Belobug's `VICTORY_GUARD_REST`, 3 ms there).
    since_armed: [u64; 5],
    since_fault: [u64; 5],
    /// Calls that made a run of blocks read-only, by why its blocks were open: 0 all new or remapped, 1 all
    /// after a fault, 2 all after a write told of or another view's, 3 mixed; their blocks by each block's own
    /// reason; their nanoseconds; calls that made another view of guarded pages read-only.
    calls: [u64; 4],
    armed: [u64; 3],
    ns: u64,
    alias_calls: u64,
    rule: [Rule; R],
}

impl Counts {
    const ZERO: Counts = Counts {
        frames: 0,
        faults: 0,
        blocks: 0,
        twice: 0,
        many: 0,
        unseen: 0,
        by_frames: [(0, 0, 0); 5],
        by_reader: [0; KINDS + 2],
        since_armed: [0; 5],
        since_fault: [0; 5],
        calls: [0; 4],
        armed: [0; 3],
        ns: 0,
        alias_calls: 0,
        rule: [Rule::ZERO; R],
    };
}

/// Where a block that faulted in `frames` of the last 16 frames is counted: 1, 2-3, 4-7, 8-15, 16.
fn bucket(frames: u32) -> usize {
    match frames {
        0 | 1 => 0,
        2 | 3 => 1,
        4..=7 => 2,
        8..=15 => 3,
        _ => 4,
    }
}

/// Where a time of `us` microseconds is counted: under 1 ms, 1-3, 3-10, 10-50, longer.
fn span(us: u64) -> usize {
    match us {
        0..1_000 => 0,
        1_000..3_000 => 1,
        3_000..10_000 => 2,
        10_000..50_000 => 3,
        _ => 4,
    }
}

/// The census. `bits`: the blocks a rule holds open are also kept in [`HELD`] (the one of the process; a test's
/// own census keeps none).
struct Census {
    bits: bool,
    /// The time of what is being counted, in microseconds since the census began, never 0 ([`now`]; a test's
    /// own).
    now: u64,
    blocks: BTreeMap<usize, Block>,
    /// By rule: the blocks it holds open or has on probe.
    lit: [BTreeSet<usize>; R],
    /// The frame the rules stand at.
    frame: u64,
    /// (copy, block) → the submission in which the copy last refreshed over the block while a rule held it.
    seen: BTreeMap<(u64, usize), u64>,
    /// The blocks with a fault since the last line.
    touched: Vec<usize>,
    n: Counts,
}

/// By rule: a bit for every block the rule holds open now, for a reader to see with no lock that its range holds
/// none.
static HELD: [Bits; R] = [const { Bits::new() }; R];

/// By reader: a bit for every block the reader has asked about, for a fault to say whose the block is.
static ASKED: [Bits; KINDS] = [const { Bits::new() }; KINDS];

static CENSUS: Mutex<Census> = Mutex::new(Census::new(true));

/// The frame the readers last saw ([`tick`]).
static FRAME_SEEN: AtomicU64 = AtomicU64::new(0);

/// Standing askings of submissions so far ([`submission`]).
static SUBMISSION: AtomicU64 = AtomicU64::new(0);

/// By rule, since the start: blocks that a fault on a block the rule held open opened as other views of its
/// pages. With the block really left open that write would not fault and those views would stay clean: must be
/// 0 (a block of more than one view is never held).
static ALIAS: [AtomicU64; R] = [const { AtomicU64::new(0) }; R];

fn census() -> std::sync::MutexGuard<'static, Census> {
    CENSUS.lock().unwrap_or_else(|e| e.into_inner())
}

impl Census {
    const fn new(bits: bool) -> Census {
        Census {
            bits,
            now: 1,
            blocks: BTreeMap::new(),
            lit: [const { BTreeSet::new() }; R],
            frame: 0,
            seen: BTreeMap::new(),
            touched: Vec::new(),
            n: Counts::ZERO,
        }
    }

    /// Rule `r` makes `to` of `block` from frame `frame` on.
    fn set(&mut self, r: usize, block: usize, to: Held, frame: u64) {
        let Some(b) = self.blocks.get_mut(&block) else {
            return;
        };
        let was = b.held[r].0;
        b.held[r] = (to, frame);
        if to == Held::Cold {
            self.lit[r].remove(&block);
        } else {
            self.lit[r].insert(block);
        }
        if self.bits && (was == Held::Open) != (to == Held::Open) {
            if to == Held::Open {
                HELD[r].set(block);
            } else {
                HELD[r].clear(block);
            }
        }
    }

    /// The blocks of `[first, last)` rule `r` holds open.
    fn open_in(&self, r: usize, first: usize, last: usize) -> Vec<usize> {
        self.lit[r]
            .range(first..last)
            .copied()
            .filter(|block| self.blocks.get(block).is_some_and(|b| b.held[r].0 == Held::Open))
            .collect()
    }

    /// Brings the rules up to frame `frame`: a block held open for its rule's frames goes on probe, and one on
    /// probe with no fault in that frame or the next goes cold.
    fn tick(&mut self, frame: u64) {
        if frame <= self.frame {
            return;
        }
        let gone = frame - self.frame;
        self.n.frames += gone;
        for r in 0..R {
            let every = RULES[r].1;
            let mut open = 0;
            let mut changes = Vec::new();
            for &block in &self.lit[r] {
                match self.blocks.get(&block).map(|b| b.held[r]) {
                    Some((Held::Open, since)) => {
                        open += 1;
                        if frame >= since + every {
                            changes.push((block, Held::Probe));
                        }
                    }
                    Some((Held::Probe, since)) if frame > since + 1 => changes.push((block, Held::Cold)),
                    _ => {}
                }
            }
            self.n.rule[r].held_frames += open * gone;
            for (block, to) in changes {
                if to == Held::Probe {
                    self.n.rule[r].probes += 1;
                } else {
                    self.n.rule[r].cooled += 1;
                    if let Some(b) = self.blocks.get_mut(&block) {
                        b.run = 0;
                    }
                }
                self.set(r, block, to, frame);
            }
        }
        self.frame = frame;
    }

    /// A write to `block` faulted in frame `frame` and its guard was opened. `many`: the block was guarded
    /// together with other views of its pages; `others`: blocks of those views the fault opened; `readers`:
    /// who has asked about the block (bit [`COPY`] and so on).
    fn fault(&mut self, block: usize, frame: u64, many: bool, others: u64, readers: u8) {
        self.tick(frame);
        self.n.faults += 1;
        let Some(b) = self.blocks.get_mut(&block) else {
            self.n.unseen += 1;
            return;
        };
        let first = b.last != frame + 1;
        if first {
            let gap = if b.last == 0 { u64::MAX } else { (frame + 1).saturating_sub(b.last) };
            b.mask = if gap >= 16 { 1 } else { (b.mask << gap) | 1 };
            b.run = if gap == 1 { b.run.saturating_add(1) } else { 1 };
            b.last = frame + 1;
            b.in_frame = 1;
            self.n.blocks += 1;
        } else {
            b.in_frame = b.in_frame.saturating_add(1);
            if b.in_frame == 2 {
                self.n.twice += 1;
            }
        }
        b.cause = 1;
        if b.armed_at != 0 {
            self.n.since_armed[span(self.now.saturating_sub(b.armed_at))] += 1;
        }
        b.fault_at = self.now;
        if b.window == 0 {
            self.touched.push(block);
        }
        b.window = b.window.saturating_add(1);
        if many {
            // Never held, and a run that counts begins anew when it is the one view of its pages again.
            b.run = 0;
            self.n.many += 1;
        }
        let at = &mut self.n.by_frames[bucket(b.mask.count_ones())];
        at.0 += 1;
        at.1 += u64::from(first);
        at.2 += u64::from(many);
        self.n.by_reader[match readers.count_ones() {
            0 => KINDS + 1,
            1 => readers.trailing_zeros() as usize,
            _ => KINDS,
        }] += 1;
        let (run, held) = (b.run, b.held);
        for r in 0..R {
            match held[r].0 {
                Held::Open if many || others != 0 => {
                    ALIAS[r].fetch_add(others, Relaxed);
                    self.set(r, block, Held::Cold, frame);
                }
                Held::Open => self.n.rule[r].saved_faults += 1,
                Held::Probe if many => self.set(r, block, Held::Cold, frame),
                // Written while looked at: held open again at once.
                Held::Probe => self.set(r, block, Held::Open, frame),
                Held::Cold if !many && run >= RULES[r].0 => {
                    self.n.rule[r].opened += 1;
                    self.set(r, block, Held::Open, frame);
                }
                Held::Cold => {}
            }
        }
    }

    /// The blocks `[from, to)` were made read-only (and clean) in `calls` calls that took `ns` nanoseconds, in
    /// frame `frame`.
    fn rearmed(&mut self, from: usize, to: usize, calls: u64, ns: u64, frame: u64) {
        self.tick(frame);
        let mut reasons = 0u8;
        for block in from..to {
            let b = self.blocks.entry(block).or_default();
            reasons |= 1 << b.cause;
            self.n.armed[usize::from(b.cause)] += 1;
            if b.cause == 1 && b.fault_at != 0 {
                self.n.since_fault[span(self.now.saturating_sub(b.fault_at))] += 1;
            }
            b.armed_at = self.now;
            // Open again without a fault of its own, unless one says so ([`Census::fault`]) or it is told
            // remapped ([`Census::remapped`]).
            b.cause = 2;
        }
        self.n.calls[match reasons {
            1 => 0,
            2 => 1,
            4 => 2,
            _ => 3,
        }] += calls;
        self.n.ns += ns;
        for r in 0..R {
            let open = self.open_in(r, from, to);
            if open.is_empty() {
                continue;
            }
            // The runs of blocks between the ones left alone: a call each.
            let (mut runs, mut at) = (0, from);
            for &block in &open {
                runs += u64::from(block > at);
                at = block + 1;
            }
            runs += u64::from(at < to);
            let rule = &mut self.n.rule[r];
            rule.calls_old += calls;
            // (More than one call: the run spanned views and was made read-only a block at a time.)
            rule.calls_new += if calls == 1 { runs } else { calls.saturating_sub(open.len() as u64) };
            rule.blocks_left += open.len() as u64;
        }
    }

    /// `block` was made read-only as another view of guarded pages: no rule holds it from here on, and it is
    /// known to the census.
    fn alias_guarded(&mut self, block: usize, frame: u64) {
        self.n.alias_calls += 1;
        let b = self.blocks.entry(block).or_default();
        b.run = 0;
        let held = b.held;
        for r in 0..R {
            if held[r].0 != Held::Cold {
                self.set(r, block, Held::Cold, frame);
            }
        }
    }

    /// The runtime mapped or unmapped the blocks `[first, last)`: what they show is new, no rule holds them, and
    /// they are open because they are new.
    fn remapped(&mut self, first: usize, last: usize, frame: u64) {
        let known: Vec<(usize, bool)> = self
            .blocks
            .range_mut(first..last)
            .map(|(&block, b)| {
                b.cause = 0;
                b.run = 0;
                (block, b.held.iter().any(|held| held.0 != Held::Cold))
            })
            .collect();
        for (block, lit) in known {
            if lit {
                for r in 0..R {
                    self.set(r, block, Held::Cold, frame);
                }
            }
        }
    }

    /// Reader `kind` asks about `[from, to)` in submission `submission`: for each rule, what it would have to
    /// take because of the blocks the rule holds open there (the bytes of the range in those blocks; all of the
    /// range with `whole`, as a texture is hashed whole). `copy`: the host copy that asks, for [`COPY`].
    fn asked(&mut self, kind: usize, from: usize, to: usize, whole: bool, copy: u64, submission: u64) {
        let (first, last) = (from / BLOCK, to.div_ceil(BLOCK));
        let within = |block: usize| ((block + 1) * BLOCK).min(to) - (block * BLOCK).max(from);
        let mut fresh: BTreeSet<usize> = BTreeSet::new();
        let mut all: BTreeSet<usize> = BTreeSet::new();
        for r in 0..R {
            let open = self.open_in(r, first, last);
            if open.is_empty() {
                continue;
            }
            let bytes = if whole { to - from } else { open.iter().map(|&block| within(block)).sum() };
            let rule = &mut self.n.rule[r];
            rule.asked[kind].0 += 1;
            rule.asked[kind].1 += bytes as u64;
            if kind == COPY {
                for &block in &open {
                    // The copy's first refresh over the block in this submission (the same for every rule).
                    if !all.contains(&block) {
                        all.insert(block);
                        if self.seen.get(&(copy, block)) != Some(&submission) {
                            fresh.insert(block);
                        }
                    }
                    if fresh.contains(&block) {
                        rule.once += within(block) as u64;
                    }
                }
            }
        }
        for block in all {
            self.seen.insert((copy, block), submission);
        }
    }

    /// The blocks with a fault since the last line, taken: each with its faults since then and in how many of the
    /// last 16 frames (up to the frame the rules stand at) it had one.
    fn take_touched(&mut self) -> Vec<(usize, u32, u32)> {
        let frame = self.frame;
        std::mem::take(&mut self.touched)
            .into_iter()
            .filter_map(|block| {
                let b = self.blocks.get_mut(&block)?;
                let gap = (frame + 1).saturating_sub(b.last);
                let frames = if gap >= 16 { 0 } else { (b.mask << gap).count_ones() };
                Some((block, std::mem::take(&mut b.window), frames))
            })
            .collect()
    }

    /// Reader `kind` took `[from, to)` (all of it for the blocks a rule holds open there, with `whole`).
    fn took(&mut self, kind: usize, from: usize, to: usize, whole: bool) {
        let (first, last) = (from / BLOCK, to.div_ceil(BLOCK));
        for r in 0..R {
            let open = self.open_in(r, first, last);
            if open.is_empty() {
                continue;
            }
            let bytes: usize =
                if whole { to - from } else { open.iter().map(|&block| ((block + 1) * BLOCK).min(to) - (block * BLOCK).max(from)).sum() };
            self.n.rule[r].took[kind] += bytes as u64;
        }
    }
}

/// The blocks of the bytes `[from, to)`; `None` for an empty range.
fn blocks_of(from: usize, to: usize) -> Option<(usize, usize)> {
    (from < to).then(|| (from / BLOCK, to.div_ceil(BLOCK)))
}

/// Microseconds since the census began, never 0.
fn now() -> u64 {
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64 + 1
}

/// The readers' look at the frame counter: the rules are brought up to a frame the first time anything sees it.
fn tick() {
    let frame = crate::frame::current();
    if FRAME_SEEN.swap(frame, Relaxed) != frame {
        census().tick(frame);
    }
}

/// From the write fault's handler, with the guards' lock held: a write to `block` faulted and its guard was
/// opened ([`Census::fault`]).
pub(crate) fn fault(block: usize, many: bool, others: u64) {
    let readers = (0..KINDS).fold(0u8, |bits, kind| bits | u8::from(ASKED[kind].get(block)) << kind);
    let mut c = census();
    c.now = now();
    c.fault(block, crate::frame::current(), many, others, readers);
}

/// With the guards' lock held: the blocks `[from, to)` were made read-only in `calls` calls that took `ns`
/// nanoseconds ([`Census::rearmed`]).
pub(crate) fn rearmed(from: usize, to: usize, calls: u64, ns: u64) {
    let mut c = census();
    c.now = now();
    c.rearmed(from, to, calls, ns, crate::frame::current());
}

/// With the guards' lock held: `block` was made read-only as another view of guarded pages.
pub(crate) fn alias_guarded(block: usize) {
    census().alias_guarded(block, crate::frame::current());
}

/// With the guards' lock held: the runtime mapped or unmapped the blocks `[first, last)`.
pub(crate) fn remapped(first: usize, last: usize) {
    census().remapped(first, last, crate::frame::current());
}

/// A submission's standing asking begins (`crate::watch::ask_once`).
pub(crate) fn submission() {
    if on() {
        SUBMISSION.fetch_add(1, Relaxed);
    }
}

/// Reader `kind` asks about title memory `[from, to)` ([`Census::asked`]). The blocks count as the reader's from
/// here on ([`ASKED`]).
pub(crate) fn asked(kind: usize, from: usize, to: usize, whole: bool, copy: u64) {
    if !on() {
        return;
    }
    let Some((first, last)) = blocks_of(from, to) else {
        return;
    };
    ASKED[kind].set_range(first, last);
    tick();
    if HELD.iter().any(|held| held.any(first, last)) {
        census().asked(kind, from, to, whole, copy, SUBMISSION.load(Relaxed));
    }
}

/// Reader `kind` took title memory `[from, to)` ([`Census::took`]).
pub(crate) fn took(kind: usize, from: usize, to: usize, whole: bool) {
    if !on() {
        return;
    }
    let Some((first, last)) = blocks_of(from, to) else {
        return;
    };
    if HELD.iter().any(|held| held.any(first, last)) {
        census().took(kind, from, to, whole);
    }
}

/// With the frame-rate lines: the census per frame over `frames`, and a line for each rule.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let (n, known, held_now, mut touched) = {
        let mut c = census();
        c.tick(crate::frame::current());
        // (A copy's note of a block is of use for the submission it was made in.)
        let submission = SUBMISSION.load(Relaxed);
        c.seen.retain(|_, at| *at + 1 >= submission);
        let held_now: [usize; R] = std::array::from_fn(|r| c.open_in(r, 0, usize::MAX).len());
        let touched = c.take_touched();
        (std::mem::replace(&mut c.n, Counts::ZERO), c.blocks.len(), held_now, touched)
    };
    let per = |v: u64| v as f64 / frames;
    let mb = |v: u64| v as f64 / (1 << 20) as f64 / frames;
    let by = |i: usize| (per(n.by_frames[i].0), per(n.by_frames[i].1), per(n.by_frames[i].2));
    let calls: u64 = n.calls.iter().sum();
    tracing::info!(
        "the guards' census per frame (VICTORY_HOT_CENSUS=1, {frames:.0} frames): {:.0} write faults on {:.0} blocks ({:.0} of \
         them more than once in the frame), {:.0} on blocks of more than one view, {:.0} on blocks never seen made \
         read-only; by in how many of the last 16 frames the block had a fault, faults (blocks): 1: {:.0} ({:.0}) | 2-3: \
         {:.0} ({:.0}) | 4-7: {:.0} ({:.0}) | 8-15: {:.0} ({:.0}) | 16: {:.0} ({:.0}); of those on blocks of more than one \
         view: 1: {:.0} | 2-3: {:.0} | 4-7: {:.0} | 8-15: {:.0} | 16: {:.0}; by who asks about the block: host copies {:.0}, \
         textures {:.0}, the view heap {:.0}, the look under flights {:.0}, several {:.0}, nobody {:.0}; made read-only \
         again: {:.0} calls for {:.0} blocks in {:.2} ms ({:.1} us a call): runs opened by faults alone {:.0}, by writes told \
         of or other views' {:.0}, new or remapped {:.0}, mixed {:.0}; blocks after a fault {:.0}, after a write told of or \
         another view's {:.0}, new or remapped {:.0}; {:.0} more calls for other views; {known} blocks known",
        per(n.faults),
        per(n.blocks),
        per(n.twice),
        per(n.many),
        per(n.unseen),
        by(0).0,
        by(0).1,
        by(1).0,
        by(1).1,
        by(2).0,
        by(2).1,
        by(3).0,
        by(3).1,
        by(4).0,
        by(4).1,
        by(0).2,
        by(1).2,
        by(2).2,
        by(3).2,
        by(4).2,
        per(n.by_reader[COPY]),
        per(n.by_reader[TEXTURE]),
        per(n.by_reader[HEAP]),
        per(n.by_reader[UNDER]),
        per(n.by_reader[KINDS]),
        per(n.by_reader[KINDS + 1]),
        per(calls),
        per(n.armed.iter().sum()),
        n.ns as f64 / 1e6 / frames,
        if calls > 0 { n.ns as f64 / 1e3 / calls as f64 } else { 0.0 },
        per(n.calls[1]),
        per(n.calls[2]),
        per(n.calls[0]),
        per(n.calls[3]),
        per(n.armed[1]),
        per(n.armed[2]),
        per(n.armed[0]),
        per(n.alias_calls),
    );
    let (armed, fault) = (n.since_armed.map(per), n.since_fault.map(per));
    tracing::info!(
        "  the guards' census, the times: faults by the time since their block was made read-only: under 1 ms {:.0}, 1-3 ms \
         {:.0}, 3-10 ms {:.0}, 10-50 ms {:.0}, longer {:.0}; blocks made read-only again after a fault, by the time since \
         that fault: under 1 ms {:.0}, 1-3 ms {:.0}, 3-10 ms {:.0}, 10-50 ms {:.0}, longer {:.0} (a block left open for a \
         few milliseconds after a write would be spared the first of each)",
        armed[0],
        armed[1],
        armed[2],
        armed[3],
        armed[4],
        fault[0],
        fault[1],
        fault[2],
        fault[3],
        fault[4],
    );
    // The blocks with most faults: where they are (to be held against the copy census's rows), and whose.
    touched.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let every = touched.iter().filter(|t| t.2 == 16).count();
    let most: Vec<String> = touched
        .iter()
        .take(24)
        .map(|&(block, faults, of16)| format!("{:#x}: {:.2}, {of16}, {}", block * BLOCK, per(u64::from(faults)), readers_of(block)))
        .collect();
    tracing::info!(
        "  the guards' census, the blocks: {} had a fault in these frames, {every} of them one in each of the last 16; the 24 \
         with most (address: faults a frame, frames of the last 16 with one, who asks: c a host copy, t a texture, h the \
         view heap, u the look under flights): {}",
        touched.len(),
        most.join(" | ")
    );
    for (r, rule) in n.rule.iter().enumerate() {
        let (asked, took) = (rule.asked, rule.took);
        tracing::info!(
            "  the guards' census, open after {} frames in a row and looked at again every {}: {:.1} blocks held open ({} \
             now); {:.0} faults saved, calls to make read-only {:.0} -> {:.0} ({:.0} blocks left alone); host copies: {:.0} \
             refreshes over them, {:.2} MB to bring in at every refresh ({:.2} MB if once a submission) where {:.2} MB is \
             brought in today ({:.0} pages not written); textures: {:.0} checks, {:.2} MB to hash where {:.2} MB today; the \
             view heap: {:.1} pages handed over where {:.1} today; under flights: {:.0} looks, {:.2} MB to compare where \
             {:.2} MB today; went open {:.1}, cold again {:.1}, probes {:.1}; other views' blocks a held block's fault \
             opened, since the start: {} (must be 0)",
            RULES[r].0,
            RULES[r].1,
            if n.frames > 0 { rule.held_frames as f64 / n.frames as f64 } else { 0.0 },
            held_now[r],
            per(rule.saved_faults),
            per(rule.calls_old),
            per(rule.calls_new),
            per(rule.blocks_left),
            per(asked[COPY].0),
            mb(asked[COPY].1),
            mb(rule.once),
            mb(took[COPY]),
            per(asked[COPY].1.saturating_sub(took[COPY]) / PAGE as u64),
            per(asked[TEXTURE].0),
            mb(asked[TEXTURE].1),
            mb(took[TEXTURE]),
            per(asked[HEAP].1 / PAGE as u64),
            per(took[HEAP] / PAGE as u64),
            per(asked[UNDER].0),
            mb(asked[UNDER].1),
            mb(took[UNDER]),
            per(rule.opened),
            per(rule.cooled),
            per(rule.probes),
            ALIAS[r].load(Relaxed),
        );
    }
}

/// The readers that have asked about `block`, by their first letters (c a host copy, t a texture, h the view heap,
/// u the look under flights; - nobody).
fn readers_of(block: usize) -> String {
    let names: String = (0..KINDS).filter(|&kind| ASKED[kind].get(block)).map(|kind| ['c', 't', 'h', 'u'][kind]).collect();
    if names.is_empty() { "-".into() } else { names }
}

/// For `crate::watch`'s test: the frames of the last 16 in which `block` faulted (bit 0 the last one), its
/// faults in the last of them and why it is open, as the process's census has them.
#[cfg(test)]
pub(crate) fn known(block: usize) -> Option<(u16, u16, u8)> {
    census().blocks.get(&block).map(|b| (b.mask, b.in_frame, b.cause))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A census of a test's own, with block 100 (and those beside it) made read-only once in frame 0.
    fn made() -> Census {
        let mut c = Census::new(false);
        c.rearmed(98, 104, 1, 0, 0);
        c.n = Counts::ZERO;
        c
    }

    fn held(c: &Census, block: usize) -> [Held; R] {
        c.blocks[&block].held.map(|held| held.0)
    }

    /// A block with a fault in every frame is held open by each rule once its run is long enough; the faults
    /// from then on, and the calls that made it read-only again, are the ones the rule saves.
    #[test]
    fn a_block_written_every_frame_is_held_open_after_its_run() {
        let mut c = made();
        for frame in 1..=10 {
            c.fault(100, frame, false, 0, 1 << COPY);
            c.rearmed(100, 101, 1, 1000, frame);
        }
        assert_eq!(held(&c, 100), [Held::Open; R]);
        // Open from frame 2, 4, 8 and 4: the faults of the frames after are saved.
        assert_eq!(c.n.rule.map(|rule| rule.saved_faults), [8, 6, 2, 6]);
        // The re-arming of the frame it went open in is saved too.
        assert_eq!(c.n.rule.map(|rule| (rule.calls_old, rule.calls_new, rule.blocks_left)), [(9, 0, 9), (7, 0, 7), (3, 0, 3), (7, 0, 7)]);
        assert_eq!(c.n.rule.map(|rule| rule.opened), [1; R]);
        assert_eq!((c.n.faults, c.n.blocks, c.n.twice, c.n.unseen), (10, 10, 0, 0));
        assert_eq!(c.n.calls, [0, 10, 0, 0], "every run was open after a fault");
        assert_eq!(c.n.armed, [0, 10, 0]);
        assert_eq!(c.n.ns, 10_000);
        assert_eq!(c.n.by_reader[COPY], 10);
        // By the frames of the last 16 with a fault, at each fault: 1, 2, 3, 4...10.
        assert_eq!(c.n.by_frames.map(|at| at.0), [1, 2, 4, 3, 0]);
    }

    /// The blocks with a fault since the last line are given once, with their faults and their frames of the
    /// last 16 as of the frame the rules stand at.
    #[test]
    fn the_blocks_that_faulted_are_given_to_the_line_once() {
        let mut c = made();
        for frame in 1..=20 {
            c.fault(100, frame, false, 0, 0);
        }
        c.fault(102, 3, false, 0, 0);
        c.fault(102, 3, false, 0, 0);
        c.fault(55, 4, false, 0, 0);
        assert_eq!(c.n.unseen, 1, "block 55 was never made read-only");
        c.tick(21);
        // Block 100: frames 6..=20 of the sixteen that end with frame 21; block 102: its one frame is too old.
        assert_eq!(c.take_touched(), vec![(100, 20, 15), (102, 2, 0)]);
        assert_eq!(c.take_touched(), vec![]);
        c.fault(102, 21, false, 0, 0);
        assert_eq!(c.take_touched(), vec![(102, 1, 1)]);
    }

    /// A fault is counted by the time since its block was made read-only, and a block made read-only again
    /// after a fault by the time since that fault.
    #[test]
    fn faults_and_re_armings_are_counted_by_the_time_between_them() {
        let mut c = made();
        // (Made read-only at time 1, by `made`.)
        c.now = 501;
        c.fault(100, 1, false, 0, 0);
        c.now = 2_501;
        c.rearmed(100, 101, 1, 0, 1);
        c.now = 2_601;
        c.fault(100, 1, false, 0, 0);
        c.now = 62_601;
        c.rearmed(100, 102, 1, 0, 1);
        c.now = 70_601;
        c.fault(101, 1, false, 0, 0);
        // Faults 0.5 ms, 0.1 ms and 8 ms after their block was made read-only.
        assert_eq!(c.n.since_armed, [2, 0, 1, 0, 0]);
        // Block 100 made read-only 2 ms and 60 ms after its fault; block 101 was not open after a fault.
        assert_eq!(c.n.since_fault, [0, 1, 0, 0, 1]);
        assert_eq!([999, 1_000, 2_999, 3_000, 9_999, 10_000, 49_999, 50_000].map(span), [0, 1, 1, 2, 2, 3, 3, 4]);
    }

    /// Faults in every other frame are no run: nothing is held, whatever the count of frames says.
    #[test]
    fn a_block_written_every_other_frame_is_not_held() {
        let mut c = made();
        for frame in (1..=31).step_by(2) {
            c.fault(100, frame, false, 0, 0);
        }
        assert_eq!(held(&c, 100), [Held::Cold; R]);
        assert_eq!(c.blocks[&100].mask, 0b0101_0101_0101_0101);
        assert_eq!(c.n.by_frames[3].0, 9, "eight of the last 16 frames, from the eighth fault on");
        assert_eq!(c.n.by_reader[KINDS + 1], 16, "nobody asked about it");
    }

    /// A second fault in a frame (the block was made read-only again and written again) counts once for the
    /// block's frames and once for "more than once in the frame".
    #[test]
    fn faults_in_one_frame_are_one_frame_of_the_block() {
        let mut c = made();
        for _ in 0..3 {
            c.fault(100, 5, false, 0, 0);
        }
        assert_eq!((c.n.faults, c.n.blocks, c.n.twice), (3, 1, 1));
        assert_eq!((c.blocks[&100].mask, c.blocks[&100].run, c.blocks[&100].in_frame), (1, 1, 3));
        c.fault(100, 6, false, 0, 0);
        // Held by the rule of two frames from here: a further fault of the frame is saved.
        c.fault(100, 6, false, 0, 0);
        assert_eq!(c.n.rule[0].saved_faults, 1);
        assert_eq!((c.n.blocks, c.n.twice), (2, 2));
    }

    /// A block held open is looked at again after its rule's frames: guarded for that frame and the next. A
    /// fault then holds it open again at once; none, and it is cold with its run to make anew.
    #[test]
    fn a_held_block_is_looked_at_again_and_goes_cold_when_not_written() {
        let mut c = made();
        c.fault(100, 1, false, 0, 0);
        c.fault(100, 2, false, 0, 0);
        assert_eq!(held(&c, 100)[0], Held::Open);
        c.tick(17);
        assert_eq!(held(&c, 100)[0], Held::Open, "held since frame 2: sixteen frames are not over");
        c.tick(18);
        assert_eq!(held(&c, 100)[0], Held::Probe);
        assert_eq!(c.n.rule[0].probes, 1);
        // Guarded now: what makes it read-only is not saved, nor is the fault that says it is still written.
        c.rearmed(100, 101, 1, 0, 18);
        assert_eq!(c.n.rule[0].calls_old, 0);
        c.fault(100, 19, false, 0, 0);
        assert_eq!(held(&c, 100)[0], Held::Open, "written in the frame after the look began");
        assert_eq!(c.n.rule[0].saved_faults, 0);
        assert_eq!(c.blocks[&100].held[0].1, 19);
        // The next look, sixteen frames on, finds nothing written.
        c.tick(35);
        assert_eq!(held(&c, 100)[0], Held::Probe);
        c.tick(36);
        assert_eq!(held(&c, 100)[0], Held::Probe);
        c.tick(37);
        assert_eq!(held(&c, 100)[0], Held::Cold);
        assert_eq!((c.n.rule[0].probes, c.n.rule[0].cooled), (2, 1));
        assert!(c.lit[0].is_empty());
        // One fault does not hold it again: the run is made anew.
        c.fault(100, 40, false, 0, 0);
        assert_eq!(held(&c, 100)[0], Held::Cold);
        c.fault(100, 41, false, 0, 0);
        assert_eq!(held(&c, 100)[0], Held::Open);
        // Blocks held, summed over the frames: frames 2..18 and 19..35, and none since frame 41 began.
        assert_eq!(c.n.rule[0].held_frames, 16 + 16);
    }

    /// A block guarded together with other views of its pages is never held, one made read-only as another
    /// view's alias stops being held, and so does one the runtime tells remapped.
    #[test]
    fn a_block_of_more_than_one_view_is_never_held() {
        let mut c = made();
        for frame in 1..=9 {
            c.fault(100, frame, true, 1, 0);
        }
        assert_eq!(held(&c, 100), [Held::Cold; R]);
        assert_eq!(c.n.many, 9);
        assert_eq!(c.n.by_frames.map(|at| at.2).iter().sum::<u64>(), 9);
        // The one view of its pages from here: a run of its own.
        c.fault(100, 10, false, 0, 0);
        c.fault(100, 11, false, 0, 0);
        assert_eq!(held(&c, 100)[0], Held::Open);
        c.alias_guarded(100, 11);
        assert_eq!(held(&c, 100)[0], Held::Cold);
        assert_eq!(c.n.alias_calls, 1);
        c.fault(100, 12, false, 0, 0);
        c.fault(100, 13, false, 0, 0);
        assert_eq!(held(&c, 100)[0], Held::Open);
        c.remapped(99, 102, 13);
        assert_eq!(held(&c, 100)[0], Held::Cold);
        assert_eq!(c.blocks[&100].cause, 0);
        // A held block whose fault opened another view's block (the rule's premise broken) is counted apart
        // and held no longer.
        c.fault(101, 20, false, 0, 0);
        c.fault(101, 21, false, 0, 0);
        assert_eq!(held(&c, 101)[0], Held::Open);
        let before = ALIAS[0].load(Relaxed);
        c.fault(101, 22, false, 2, 0);
        assert_eq!(ALIAS[0].load(Relaxed) - before, 2);
        assert_eq!(held(&c, 101)[0], Held::Cold);
    }

    /// The calls that make a run of blocks read-only, with the blocks a rule holds open left alone: the runs
    /// between them take a call each.
    #[test]
    fn a_run_made_read_only_is_cut_at_the_blocks_left_alone() {
        let mut c = made();
        for block in [100, 102] {
            c.fault(block, 1, false, 0, 0);
            c.fault(block, 2, false, 0, 0);
        }
        c.n = Counts::ZERO;
        // 98 99 [100] 101 [102] 103: three runs where there was one.
        c.rearmed(98, 104, 1, 0, 2);
        assert_eq!((c.n.rule[0].calls_old, c.n.rule[0].calls_new, c.n.rule[0].blocks_left), (1, 3, 2));
        assert_eq!(c.n.rule[1].calls_old, 0, "the rule of four frames holds neither");
        // [100] 101 [102]: one.
        c.rearmed(100, 103, 1, 0, 2);
        assert_eq!((c.n.rule[0].calls_old, c.n.rule[0].calls_new), (2, 4));
        // [100]: none.
        c.rearmed(100, 101, 1, 0, 2);
        assert_eq!((c.n.rule[0].calls_old, c.n.rule[0].calls_new), (3, 4));
        // The run's blocks by why they were open: the first run mixed (two after a fault, four made before).
        assert_eq!(c.n.calls, [0, 0, 2, 1]);
        assert_eq!(c.n.armed, [0, 2, 8]);
    }

    /// What the readers would take of blocks held open, against what they take: a host copy's refresh the bytes
    /// of its range in such blocks at every refresh, or once a submission; a texture all of itself.
    #[test]
    fn what_readers_would_take_is_counted_by_rule() {
        let mut c = made();
        c.fault(100, 1, false, 0, 0);
        c.fault(100, 2, false, 0, 0);
        let (from, to) = (99 * BLOCK + 4096, 100 * BLOCK + 8192);
        c.asked(COPY, from, to, false, 7, 1);
        c.asked(COPY, from, to, false, 7, 1);
        c.asked(COPY, from, to, false, 8, 1);
        c.asked(COPY, from, to, false, 7, 2);
        c.took(COPY, from, to, false);
        let rule = c.n.rule[0];
        assert_eq!(rule.asked[COPY], (4, 4 * 8192));
        assert_eq!(rule.once, 3 * 8192, "copy 7 twice in submission 1");
        assert_eq!(rule.took[COPY], 8192);
        assert_eq!(c.n.rule[1].asked[COPY], (0, 0), "not held by the rule of four frames");
        c.asked(TEXTURE, 98 * BLOCK, 101 * BLOCK, true, 0, 2);
        c.took(TEXTURE, 98 * BLOCK, 101 * BLOCK, true);
        c.asked(TEXTURE, 98 * BLOCK, 100 * BLOCK, true, 0, 2);
        assert_eq!(c.n.rule[0].asked[TEXTURE], (1, 3 * BLOCK as u64));
        assert_eq!(c.n.rule[0].took[TEXTURE], 3 * BLOCK as u64);
        c.asked(UNDER, 100 * BLOCK, 101 * BLOCK, false, 0, 2);
        c.asked(HEAP, 100 * BLOCK, 102 * BLOCK, false, 0, 2);
        assert_eq!((c.n.rule[0].asked[UNDER].1, c.n.rule[0].asked[HEAP].1), (BLOCK as u64, BLOCK as u64));
    }

    /// The process's census and its bitmaps, through the hooks: a reader's range counts for a rule only while
    /// the rule holds a block of it open, and a fault knows whose the block is.
    #[test]
    fn the_hooks_keep_the_bitmaps_in_step() {
        TEST.set(Some(true));
        // (Blocks no title memory has: far up the address space.)
        let block = (0x7ff0_0000_0000usize / BLOCK) + 77;
        let frame = crate::frame::current();
        rearmed(block, block + 1, 1, 0);
        asked(HEAP, block * BLOCK, (block + 1) * BLOCK, false, 0);
        assert!(ASKED[HEAP].get(block) && !ASKED[COPY].get(block));
        assert!(!HELD[0].any(block, block + 1));
        {
            let mut c = census();
            c.fault(block, frame, false, 0, 0);
            // (The frame counter stands still in a test: the run of two frames is made by hand.)
            c.blocks.get_mut(&block).unwrap().run = 2;
        }
        fault(block, false, 0);
        assert!(HELD[0].get(block), "held by the rule of two frames");
        assert!(!HELD[1].get(block));
        assert_eq!(known(block).map(|k| k.2), Some(1));
        let before = census().n.rule[0].asked[COPY];
        asked(COPY, block * BLOCK + 16, block * BLOCK + 48, false, 3);
        took(COPY, block * BLOCK + 16, block * BLOCK + 48, false);
        let c = census();
        assert_eq!(c.n.rule[0].asked[COPY], (before.0 + 1, before.1 + 32));
        assert!(c.n.rule[0].took[COPY] >= 32);
        drop(c);
        remapped(block, block + 1);
        assert!(!HELD[0].any(block, block + 1));
        TEST.set(None);
    }
}
