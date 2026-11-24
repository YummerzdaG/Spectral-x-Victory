//! Host copies of big title buffers in the card's own memory
//! (`VICTORY_CARD_BUFFERS=1`). Ported from fxceless/victory-port
//! (GPL-3.0), its `shadow.rs` "cards".
//!
//! Every host copy is a buffer in the PC's memory that the card reads and
//! writes over the bus, so that our code can fill it and compare it. The
//! title's shaders read almost all their buffer data from a few big title
//! buffers (the world's 174 MB heap among them), and each submission that
//! declares shader writes to them takes a CPU snapshot of the declared
//! ranges before it runs and compares them page by page after it ran.
//!
//! With the switch, a title buffer of [`card_limits`]' size or more has two
//! sides. Shaders see `Shadow::buffer`, in the card's memory. The CPU's side
//! (`Card::staging`, what `Shadow::data` maps) takes title memory as
//! before, and the ranges that changed in it are copied to the card's side
//! before each submission (`Host::card_before`). What shaders wrote is found
//! on the card: each 64 KiB piece of the copy has a 128-bit hash kept on
//! the card, made when the piece was last sent up; after the submission's
//! lists a compute pass of ours hashes each declared range's pieces again
//! and flags those whose hash changed, and only the flagged pieces are
//! fetched and merged into title memory, byte by byte as
//! [`Shadow::copy_back`] does (`Host::card_back`, [`Shadow::card_merge`]).
//! No snapshot is taken and nothing is compared on the CPU for such a copy.
//!
//! What it assumes is what the snapshots assume: shaders write a copy only
//! in ranges declared as written. A write outside them is seen by later
//! shaders, as before, and goes back to the title the next time a declared
//! range holds its piece (before: never).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::Shadow;
use crate::host::host;

/// The compare's unit: 64 KiB of title memory, cut at multiples of 64 KiB
/// of title addresses (as write-watch pages are).
pub(crate) const PIECE: usize = 64 << 10;

/// What a copy in the card's memory has beside the buffer shaders see.
pub(crate) struct Card {
    /// The CPU's side, in the PC's memory: what `Shadow::data` maps. Title
    /// memory is copied into it as into any copy, and what changed in it
    /// goes to the card's side before the next submission.
    pub(super) staging: ID3D12Resource,
    /// 16 bytes per piece, on the card: the hash of the card side's bytes
    /// when the piece was last sent up. Made when shader writes are first
    /// declared for the copy (then every piece is hashed).
    hashes: Mutex<Option<ID3D12Resource>>,
    /// Offsets of the copy whose bytes changed on the CPU's side and have
    /// not gone to the card's side yet.
    dirty: Mutex<Vec<(usize, usize)>>,
    /// The buffers' bytes (the title buffer's, rounded up to 64 KiB).
    pub(super) size: u64,
}

impl Card {
    pub(super) fn new(staging: ID3D12Resource, size: u64) -> Card {
        Card {
            staging,
            hashes: Mutex::default(),
            dirty: Mutex::default(),
            size,
        }
    }
}

/// Whether the host copies of big title buffers are in the card's memory
/// (`VICTORY_CARD_BUFFERS=1`; off by default). Read when a copy is made, so
/// it takes a fresh start.
pub(crate) fn cards() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_CARD_BUFFERS").is_some_and(|v| v == "1");
        if on {
            let (least, most) = card_limits();
            tracing::info!(
                least_mb = least >> 20,
                most_mb = most >> 20,
                "big title buffers' host copies go to the card's memory (VICTORY_CARD_BUFFERS=1)"
            );
        }
        on
    })
}

/// The smallest title buffer whose copy goes to the card's memory, and the
/// most bytes of such copies, both in bytes: `VICTORY_CARD_BUFFERS_MIN_MB`
/// (16) and `VICTORY_CARD_BUFFERS_MB` (512).
pub(crate) fn card_limits() -> (u64, u64) {
    static LIMITS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *LIMITS.get_or_init(|| {
        let mb = |name: &str, default: u64| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(default)
                << 20
        };
        (
            mb("VICTORY_CARD_BUFFERS_MIN_MB", 16).max(1 << 20),
            mb("VICTORY_CARD_BUFFERS_MB", 512),
        )
    })
}

/// Bytes alive of copies' card sides, and of their hashes.
static CARD_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The copies in the card's memory.
static CARDED: Mutex<Vec<Weak<Shadow>>> = Mutex::new(Vec::new());

/// Since the last frame line: bytes copied to card sides and the ranges
/// they were; pieces compared on the card, pieces fetched and their bytes;
/// the fetches (each one more wait for the card) and their microseconds.
pub(crate) static CARD_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// [`CARD_STATS`], taken; then the copies in the card's memory, their bytes
/// and their hashes' bytes.
pub(crate) fn card_stats() -> [u64; 10] {
    let mut out = [0u64; 10];
    for (i, stat) in CARD_STATS.iter().enumerate() {
        out[i] = stat.swap(0, Ordering::Relaxed);
    }
    out[7] = CARDED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter(|w| w.strong_count() > 0)
        .count() as u64;
    out[8] = CARD_BYTES[0].load(Ordering::Relaxed);
    out[9] = CARD_BYTES[1].load(Ordering::Relaxed);
    out
}

/// The bytes of the hashes kept on the card for a copy of `size` bytes: 16
/// for each 64 KiB piece (a copy that does not start on a piece boundary
/// has one piece more).
pub(crate) fn card_hash_bytes(size: u64) -> u64 {
    (size / PIECE as u64 + 2) * 16
}

/// A buffer of `size` bytes in the card's memory for a title buffer's copy,
/// if the copy is to be there: [`cards`] is on, the size is within
/// [`card_limits`] and below 1 GiB (the compare counts in 32 bits), and the
/// host has the compare (`Host::card_ready`).
pub(super) fn card_for(size: u64) -> Option<ID3D12Resource> {
    if !cards() {
        return None;
    }
    let (least, most) = card_limits();
    if size < least || size >= 1 << 30 {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    if CARD_BYTES[0].fetch_add(size, Ordering::Relaxed) + size > most {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let buffer = host.default_buffer(size);
    if buffer.is_none() {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// Notes a copy made with a card side (for [`card_dirty`]).
pub(super) fn carded(shadow: &Arc<Shadow>) {
    CARDED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(Arc::downgrade(shadow));
}

/// Copies, each with offset ranges in it.
pub(crate) type CopyRanges = Vec<(Arc<Shadow>, Vec<(usize, usize)>)>;

/// The copies in the card's memory whose CPU side changed since they were
/// last asked: each with the changed offsets, in order and joined where they
/// touch. The ranges are taken: the caller copies them to the card's side
/// (`Host::card_before`).
pub(crate) fn card_dirty() -> CopyRanges {
    let mut out = Vec::new();
    let mut carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
    carded.retain(|weak| {
        let Some(shadow) = weak.upgrade() else {
            return false;
        };
        let ranges = shadow
            .card
            .as_ref()
            .map(|c| std::mem::take(&mut *c.dirty.lock().unwrap_or_else(|e| e.into_inner())))
            .unwrap_or_default();
        if !ranges.is_empty() {
            out.push((shadow, joined(ranges)));
        }
        true
    });
    out
}

/// Ranges in order, those that overlap or touch as one.
pub(crate) fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (from, to) in ranges {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    out
}

/// Runs of pieces, those that overlap or touch as one, in order: every
/// piece of `runs` is in the result once and no other piece is (a piece
/// hashed twice in one pass would race with itself).
pub(crate) fn joined_piece_runs(mut runs: Vec<CardSpan>) -> Vec<CardSpan> {
    runs.sort_unstable_by_key(|r| r.first);
    let mut out: Vec<CardSpan> = Vec::with_capacity(runs.len());
    for run in runs {
        match out.last_mut() {
            Some(last) if run.first <= last.first + last.pieces => {
                last.pieces = last.pieces.max(run.first + run.pieces - last.first);
                last.to = last.to.max(run.to);
            }
            _ => out.push(run),
        }
    }
    out
}

/// A range of a copy in the card's memory as the hash on the card takes
/// it: its offsets in the copy, its first 64 KiB piece (pieces are cut at
/// multiples of 64 KiB of title memory; piece 0 holds offset 0), how many
/// pieces hold it, and where the copy starts in piece 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardSpan {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) first: u32,
    pub(crate) pieces: u32,
    pub(crate) skew: u32,
}

/// The pieces that hold offsets `[from, to)` (`from < to`) of a copy of
/// title memory from `start` on.
fn pieces_of(start: usize, from: usize, to: usize) -> std::ops::Range<usize> {
    let first = start / PIECE;
    (start + from) / PIECE - first..(start + to - 1) / PIECE - first + 1
}

/// The offsets that piece `piece` holds of a copy of `len` bytes of memory
/// from `start` on.
fn piece_at(start: usize, len: usize, piece: usize) -> (usize, usize) {
    let first = start / PIECE;
    let lo = ((first + piece) * PIECE).saturating_sub(start);
    let hi = ((first + piece + 1) * PIECE - start).min(len);
    (lo, hi)
}

/// [`CardSpan`] for offsets `[from, to)` (`from < to`) of a copy of title
/// memory from `start` on.
fn card_span_of(start: usize, from: usize, to: usize) -> CardSpan {
    let pieces = pieces_of(start, from, to);
    CardSpan {
        from: from as u32,
        to: to as u32,
        first: pieces.start as u32,
        pieces: pieces.len() as u32,
        skew: (start % PIECE) as u32,
    }
}

/// The offsets of piece `i` of `span` that lie in the span, for a copy of
/// `len` bytes of title memory from `start` on: what is fetched and merged
/// of a piece the compare flagged.
fn card_piece_of(start: usize, len: usize, span: &CardSpan, i: u32) -> (usize, usize) {
    let (lo, hi) = piece_at(start, len, (span.first + i) as usize);
    (lo.max(span.from as usize), hi.min(span.to as usize))
}

/// The bytes shaders wrote into `gpu` (the card side's bytes now) are those
/// that differ from `held` (the CPU's side, which is what the card side held
/// when the submission started): they go into `title`, whose other bytes
/// stay the title's; `held` takes the result. Whether `title` changed.
pub(crate) fn merge_card(title: &mut [u8], gpu: &[u8], held: &mut [u8]) -> bool {
    let mut changed = 0u8;
    for ((t, g), h) in title.iter_mut().zip(gpu).zip(held.iter_mut()) {
        let merged = if *g != *h { *g } else { *t };
        changed |= *t ^ merged;
        *t = merged;
        *h = merged;
    }
    changed != 0
}

impl Shadow {
    /// Whether shaders read and write this copy in the card's own memory
    /// ([`cards`]).
    pub(crate) fn carded(&self) -> bool {
        self.card.is_some()
    }

    /// The CPU side's bytes at offsets `[from, to)` changed: they go to the
    /// card's side before the next submission.
    pub(super) fn card_changed(&self, from: usize, to: usize) {
        let Some(card) = &self.card else {
            return;
        };
        if from >= to {
            return;
        }
        let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        match dirty.last_mut() {
            Some(last) if from <= last.1 && to >= last.0 => {
                *last = (last.0.min(from), last.1.max(to))
            }
            _ => dirty.push((from, to)),
        }
    }

    /// Of a copy in the card's memory: the CPU's side (PC memory), the hashes
    /// if made yet, and the buffers' size.
    pub(crate) fn card_sides(&self) -> Option<(&ID3D12Resource, Option<ID3D12Resource>, u64)> {
        let card = self.card.as_ref()?;
        let hashes = card
            .hashes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        Some((&card.staging, hashes, card.size))
    }

    /// Shader writes are declared for a copy in the card's memory: makes its
    /// hashes with `make` (bytes to buffer) if it has none. Whether they were
    /// made now: the caller hashes every piece before the submission's lists
    /// run. Without them (no memory) every piece of a declared range is
    /// fetched.
    pub(crate) fn card_make_hashes(
        &self,
        make: impl FnOnce(u64) -> Option<ID3D12Resource>,
    ) -> bool {
        let Some(card) = &self.card else {
            return false;
        };
        let mut hashes = card.hashes.lock().unwrap_or_else(|e| e.into_inner());
        if hashes.is_some() {
            return false;
        }
        *hashes = make(card_hash_bytes(card.size));
        if hashes.is_some() {
            CARD_BYTES[1].fetch_add(card_hash_bytes(card.size), Ordering::Relaxed);
        }
        hashes.is_some()
    }

    /// The declared range `[address, end)` (title addresses) as the hash on
    /// the card takes it; `None` if none of it lies in the copy.
    pub(crate) fn card_span(&self, address: usize, end: usize) -> Option<CardSpan> {
        let (from, to) = self.inside(address, end.saturating_sub(address));
        (from < to).then(|| card_span_of(self.start as usize, from, to))
    }

    /// The pieces that hold offsets `[from, to)` of the copy (cut to it).
    pub(crate) fn card_run(&self, from: usize, to: usize) -> CardSpan {
        let to = to.min(self.len as usize);
        card_span_of(self.start as usize, from.min(to.saturating_sub(1)), to)
    }

    /// The offsets of piece `i` of `span` that lie in the span.
    pub(crate) fn card_piece(&self, span: &CardSpan, i: u32) -> (usize, usize) {
        card_piece_of(self.start as usize, self.len as usize, span, i)
    }

    /// After a submission, for a copy in the card's memory: `gpu` is what the
    /// card's side holds at offset `at` on, a piece the compare flagged. The
    /// bytes shaders wrote (those that differ from the CPU's side) go into
    /// title memory, whose other bytes stay the title's; the CPU's side takes
    /// the result, which goes up (and is hashed again) before the next
    /// submission. `title` is scratch memory. Returns the bytes written to
    /// title memory and whether the CPU's side now equals title memory there.
    pub(crate) fn card_merge(
        &self,
        at: usize,
        gpu: &[u8],
        title: &mut Vec<u8>,
        woken: &mut crate::fence::Woken,
    ) -> (usize, bool) {
        let start = self.start as usize;
        let n = gpu.len();
        if self.card.is_none() || n == 0 || at + n > self.len as usize {
            return (0, false);
        }
        // SAFETY: inside the mapping (checked above); only the submitting
        // thread writes it, and the card is not running our lists now.
        let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
        title.clear();
        title.resize(n, 0);
        let mut written = 0;
        let synced = if crate::host::read_into((start + at) as *const u8, title) {
            if merge_card(title, gpu, held) {
                crate::watch::writing(start + at, n);
                woken.add(crate::fence::write_and_collect(start + at, n, || {
                    crate::host::write_mapped((start + at) as *mut u8, title.as_ptr(), n);
                }));
                written = n;
            }
            true
        } else {
            // Title memory is not mapped there: the copy keeps what the card
            // wrote, as before.
            held.copy_from_slice(gpu);
            false
        };
        // The card's side and its hash take the result.
        self.card_changed(at, at + n);
        (written, synced)
    }
}

#[cfg(test)]
impl Shadow {
    /// A copy of title memory `[start, start + len)` in the card's memory,
    /// whatever [`cards`] says, if the host has a device and the compare.
    pub(crate) fn carded_for_test(start: usize, len: usize) -> Option<Arc<Shadow>> {
        let host = host()?;
        if !host.card_ready() {
            return None;
        }
        let size = (len as u64).next_multiple_of(PIECE as u64);
        let (staging, data) = host.shared_buffer(size)?;
        let buffer = host.default_buffer(size)?;
        CARD_BYTES[0].fetch_add(size, Ordering::Relaxed);
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(buffer, data, gpu, start as u64, len as u64);
        shadow.card = Some(Card::new(staging, size));
        let shadow = Arc::new(shadow);
        carded(&shadow);
        Some(shadow)
    }

    /// Whether no submission's shaders are writing the copy.
    pub(crate) fn nothing_pending(&self) -> bool {
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty()
    }
}

impl Drop for Card {
    fn drop(&mut self) {
        CARD_BYTES[0].fetch_sub(self.size, Ordering::Relaxed);
        if self
            .hashes
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
        {
            CARD_BYTES[1].fetch_sub(card_hash_bytes(self.size), Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CardSpan, PIECE, card_piece_of, card_span_of, joined, joined_piece_runs, merge_card,
        piece_at, pieces_of,
    };

    /// Joined runs hold every piece of the runs given, once, and no other.
    #[test]
    fn piece_runs_join_without_losing_or_adding_pieces() {
        let run = |first: u32, pieces: u32| CardSpan {
            from: first * 65536,
            to: (first + pieces) * 65536,
            first,
            pieces,
            skew: 7,
        };
        let runs = vec![
            run(40, 1),
            run(3, 2),
            run(4, 1),
            run(5, 3),
            run(40, 1),
            run(9, 1),
            run(41, 2),
            run(100, 1),
        ];
        let mut wanted: Vec<u32> = runs
            .iter()
            .flat_map(|r| r.first..r.first + r.pieces)
            .collect();
        wanted.sort_unstable();
        wanted.dedup();
        let joined = joined_piece_runs(runs);
        let got: Vec<u32> = joined
            .iter()
            .flat_map(|r| r.first..r.first + r.pieces)
            .collect();
        assert_eq!(got, wanted);
        assert_eq!(
            joined
                .iter()
                .map(|r| (r.first, r.pieces))
                .collect::<Vec<_>>(),
            [(3, 5), (9, 1), (40, 3), (100, 1)]
        );
        assert!(joined.iter().all(|r| r.skew == 7));
        assert!(joined_piece_runs(Vec::new()).is_empty());
    }

    /// The offsets the compare's shader takes for a piece (`CARD_COMPARE` in
    /// host/card.rs), before it widens them to 16 bytes.
    fn shader_piece(span: &CardSpan, i: u32) -> (u32, u32) {
        let piece = span.first + i;
        let lo = piece * 65536;
        let lo = lo.saturating_sub(span.skew);
        let hi = (piece + 1) * 65536 - span.skew;
        (lo.max(span.from), hi.min(span.to))
    }

    /// The pieces of a span cover it without gaps, and the shader's
    /// arithmetic names the same bytes as ours.
    #[test]
    fn the_shader_and_the_merge_cut_the_same_pieces() {
        for start in [
            0usize,
            4096,
            PIECE - 16,
            PIECE,
            3 * PIECE + 0x1f00,
            0xd_b790_df00,
        ] {
            let len = 5 * PIECE + 4096;
            for (from, to) in [
                (0, len),
                (0, 1),
                (16, PIECE),
                (PIECE - 4, PIECE + 4),
                (2 * PIECE, len),
                (12345, 4 * PIECE + 7),
            ] {
                let span = card_span_of(start, from, to);
                let mut at = from;
                for i in 0..span.pieces {
                    let (lo, hi) = card_piece_of(start, len, &span, i);
                    assert_eq!(lo, at, "{start:#x} {from} {to} piece {i}");
                    assert!(hi > lo && hi - lo <= PIECE);
                    assert_eq!(
                        shader_piece(&span, i),
                        (lo as u32, hi as u32),
                        "{start:#x} {from} {to} piece {i}"
                    );
                    at = hi;
                }
                assert_eq!(at, to, "{start:#x} {from} {to}");
            }
        }
    }

    /// The pieces cover a copy without gaps, each cut at a multiple of 64 KiB
    /// of title memory.
    #[test]
    fn pieces_cover_the_copy_at_title_piece_lines() {
        for start in [0usize, 100, PIECE - 1, PIECE, 7 * PIECE + 4096] {
            let len = 3 * PIECE + 5;
            let all = pieces_of(start, 0, len);
            let mut at = 0;
            for piece in all {
                let (lo, hi) = piece_at(start, len, piece);
                assert_eq!(lo, at);
                assert!((start + hi).is_multiple_of(PIECE) || hi == len);
                at = hi;
            }
            assert_eq!(at, len);
        }
    }

    /// Changed ranges are joined where they overlap or touch, and only there.
    #[test]
    fn ranges_join_where_they_touch() {
        assert_eq!(
            joined(vec![(8, 12), (0, 4), (4, 6), (10, 20), (30, 31)]),
            [(0, 6), (8, 20), (30, 31)]
        );
        assert!(joined(Vec::new()).is_empty());
    }

    /// The merge moves exactly the bytes the card changed into title memory;
    /// the title's own writes elsewhere stay, and the CPU side takes the
    /// result.
    #[test]
    fn the_merge_stores_only_what_the_card_changed() {
        let held0: Vec<u8> = (0..64).collect();
        let mut gpu = held0.clone();
        let mut title = held0.clone();
        for at in [3, 4, 40] {
            gpu[at] = 0xa0;
        }
        // The title wrote other bytes meanwhile.
        title[10] = 0x77;
        title[50] = 0x78;
        let mut held = held0.clone();
        assert!(merge_card(&mut title, &gpu, &mut held));
        for at in 0..64 {
            let want = match at {
                3 | 4 | 40 => 0xa0,
                10 => 0x77,
                50 => 0x78,
                _ => held0[at],
            };
            assert_eq!(title[at], want, "byte {at}");
        }
        assert_eq!(held, title);
        // Nothing to store when the card wrote what the title has.
        let mut again = held.clone();
        let mut title2 = title.clone();
        assert!(!merge_card(&mut title2, &title, &mut again));
    }
}
