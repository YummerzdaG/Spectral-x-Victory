//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: write
//! watching, or read-only guards on physical-page views), all of it where
//! neither works. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! shortcut: only the ranges draws are known to read are brought up to
//! date (vertex and index buffer views, constant buffers in tables, root
//! descriptors, buffer views in tables); buffers read through directly
//! indexed heaps keep what their first use copied.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{HostList, host};
use crate::watch::PAGE;

mod card;
pub(crate) use card::*;

#[cfg(test)]
mod submission_tests;

/// A title buffer's host copy.
pub(crate) struct Shadow {
    pub(crate) buffer: ID3D12Resource,
    /// The host resource state the buffer is currently in (starts COMMON = 0).
    pub(crate) state: std::sync::atomic::AtomicU32,
    data: *mut u8,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// Per page of title memory from `start`'s on: the write-watch asking
    /// after which it was last copied (0: never).
    copied: Mutex<Vec<u64>>,
    /// Whether the memory is write-watched: unknown, yes, no.
    watched: AtomicU8,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy.
    pending: Mutex<Vec<(usize, usize)>>,
    /// The copy's bytes before the submission ran, by title page, covering
    /// the ranges its shaders write: what the GPU wrote differs.
    before: Mutex<Before>,
    /// With [`cards`], for a big title buffer: `buffer` is in the card's
    /// own memory, and this is the rest of the copy (`data` maps its CPU
    /// side).
    card: Option<Card>,
}

/// A copy's bytes before a submission ran.
#[derive(Default)]
struct Before {
    /// By title page.
    pages: BTreeMap<usize, Snap>,
    /// The ranges taken (offsets in the copy, merged where they meet): a
    /// range declared again (the world's are, dozens of times) is inside
    /// one and needs no walk over its pages.
    spans: Vec<(usize, usize)>,
}

/// A title page's bytes in the copy before the submission ran: `[lo, hi)`
/// of `bytes` (offsets in the page; a page's buffer is a page long).
struct Snap {
    lo: usize,
    hi: usize,
    bytes: Box<[u8]>,
}

/// Page buffers kept for reuse (already touched, so no page faults). A
/// snapshot as one buffer grown to the submission's bounding range took a
/// fresh buffer whenever the few kept were in use or too small, and copied
/// all of the old one into it at each growth.
static PAGES: Mutex<Vec<Box<[u8]>>> = Mutex::new(Vec::new());
/// At most this many page buffers kept (256 MiB).
const KEPT: usize = 4096;

/// A page buffer, from the pool if it has one.
fn page_buffer() -> Box<[u8]> {
    let kept = PAGES.lock().unwrap_or_else(|e| e.into_inner()).pop();
    kept.unwrap_or_else(|| vec![0; PAGE].into_boxed_slice())
}

/// Returns page buffers to the pool.
fn give_back(buffers: impl IntoIterator<Item = Box<[u8]>>) {
    let mut pool = PAGES.lock().unwrap_or_else(|e| e.into_inner());
    for b in buffers {
        if pool.len() >= KEPT {
            break;
        }
        pool.push(b);
    }
}

const NOT_WATCHED: u8 = 2;

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

impl Shadow {
    /// The host GPU address of a title address inside the buffer.
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + (address - self.start)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset.
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        let len = len.min(self.start + self.len - address);
        list.defer_refresh(self, address as usize, len as usize);
    }

    fn new(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64) -> Shadow {
        let pages = (start + len).div_ceil(PAGE as u64) - start / PAGE as u64;
        Shadow {
            buffer,
            state: std::sync::atomic::AtomicU32::new(0),
            data,
            gpu,
            start,
            len,
            copied: Mutex::new(vec![0; pages as usize]),
            watched: AtomicU8::new(0),
            pending: Mutex::default(),
            before: Mutex::default(),
            card: None,
        }
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: what shaders wrote is found by keeping the range's bytes
    /// before the submission (a copy per declared range and submission);
    /// a GPU-side dirty mask would save that if big ranges make it slow.
    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        let len = len.min(self.left(address));
        list.defer_gpu_write(self, address as usize, len as usize);
    }

    /// At submission, after the range's refresh: a submitted list's shaders
    /// write this range. Its bytes are kept to tell later what the GPU wrote:
    /// per title page and submission, each page's part grown to cover every
    /// range the submission declares in it (the world declares overlapping
    /// views of its 174 MB heap dozens of times), parts newly covered taken
    /// from the copy as it is now, in reused page buffers.
    pub(crate) fn writing(&self, address: usize, len: usize) {
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((address, address + len));
        // In the card's memory: no snapshot. What shaders wrote is found on
        // the card (`Host::card_back`).
        if self.card.is_some() {
            return;
        }
        let (from, to) = self.inside(address, len);
        let start = self.start as usize;
        // In-page offsets `[a, b)` of `page`, from the copy.
        // SAFETY: inside the mapping (the caller passes offsets in the buffer).
        let host = |page: usize, a: usize, b: usize| unsafe {
            std::slice::from_raw_parts(self.data.add(page * PAGE + a - start), b - a)
        };
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let before = &mut *before;
        if from >= to || before.spans.iter().any(|&(a, b)| a <= from && to <= b) {
            return;
        }
        let (mut a, mut b) = (from, to);
        before.spans.retain(|&(x, y)| {
            let meets = x <= b && a <= y;
            if meets {
                (a, b) = (a.min(x), b.max(y));
            }
            !meets
        });
        before.spans.push((a, b));
        let mut at = from;
        while at < to {
            let (page, lo) = ((start + at) / PAGE, (start + at) % PAGE);
            let hi = lo + (PAGE - lo).min(to - at);
            let snap = before.pages.entry(page).or_insert_with(|| Snap {
                lo,
                hi: lo,
                bytes: page_buffer(),
            });
            if lo < snap.lo {
                snap.bytes[lo..snap.lo].copy_from_slice(host(page, lo, snap.lo));
                snap.lo = lo;
            }
            if hi > snap.hi {
                let from = snap.hi.max(snap.lo);
                snap.bytes[from..hi].copy_from_slice(host(page, from, hi));
                snap.hi = hi;
            }
            at += hi - lo;
        }
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (a fence list read as -1, title+0x4e9b54a). Returns the bytes
    /// written. `title` provides `PAGE` bytes of scratch space; the title
    /// memory written back joins `woken` (#1023: memory waits it satisfies).
    pub(crate) fn copy_back(
        &self,
        address: usize,
        len: usize,
        title: &mut [u8],
        woken: &mut crate::fence::Woken,
    ) -> usize {
        let mut snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let mut written = 0;
        let (from, to) = self.inside(address, len);
        let start = self.start as usize;
        // In the card's memory the merge was done (`Host::card_back`): only
        // the range's end is noted below.
        if from < to && self.card.is_none() {
            // By title page: the copy compared with its bytes before the
            // submission, title memory read only where the GPU wrote.
            let mut synced = Vec::new();
            let mut at = from;
            while at < to {
                let (page, lo) = ((start + at) / PAGE, (start + at) % PAGE);
                let n = (PAGE - lo).min(to - at);
                let Some(snap) = snapshot
                    .pages
                    .get(&page)
                    .filter(|s| s.lo <= lo && lo + n <= s.hi)
                else {
                    at += n;
                    continue;
                };
                // SAFETY: inside the mapping; only the submitting thread
                // writes it.
                let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                let old = &snap.bytes[lo..lo + n];
                let title = &mut title[..n];
                if host != old && crate::host::read_into((start + at) as *const u8, title) {
                    if merge_copy_back(title, host, old) {
                        crate::watch::writing(start + at, n);
                        woken.add(crate::fence::write_and_collect(start + at, n, || {
                            crate::host::write_mapped((start + at) as *mut u8, title.as_ptr(), n);
                        }));
                        written += n;
                    }
                    synced.push((start + at) / PAGE);
                }
                at += n;
            }
            self.note_synced(from, to, synced);
        }
        // Every submitted step that declared the range is done with it (one
        // submission runs at a time), and the snapshot with the last range.
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        pending.retain(|&r| r != (address, address + len));
        if pending.is_empty() {
            let taken = std::mem::take(&mut *snapshot);
            give_back(taken.pages.into_values().map(|s| s.bytes));
        }
        written
    }

    /// Title pages `synced` of offsets `[from, to)` were made equal to title
    /// memory in the copy: they are current in it, so our own write is not
    /// taken for the title's; others keep what they had (a title write there
    /// shows at the next refresh).
    pub(crate) fn note_synced(&self, from: usize, to: usize, synced: Vec<usize>) {
        let start = self.start as usize;
        let (first, last) = ((start + from).div_ceil(PAGE), (start + to) / PAGE);
        if first < last
            && !synced.is_empty()
            && self.watched.load(Ordering::Relaxed) != NOT_WATCHED
            && let Some((now, _)) = crate::watch::writes(first * PAGE, last * PAGE, true)
        {
            let base = start / PAGE;
            let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            for page in synced.into_iter().filter(|p| (first..last).contains(p)) {
                copied[page - base] = now;
            }
        }
    }

    /// The title page that holds offset `at` of the copy.
    pub(crate) fn page_of(&self, at: usize) -> usize {
        (self.start as usize + at) / PAGE
    }

    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return 0;
        }
        let mut busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .copied()
            .filter(|&(a, e)| a < to && e > from)
            .collect();
        if !busy.is_empty() {
            // Around ranges shaders are writing: the gaps, each as below
            // (in the world most submissions have such ranges; copying the
            // gaps whole cost ~1 s per frame).
            busy.sort_unstable();
            let (mut at, mut bytes) = (from, 0);
            for (a, e) in busy {
                if a > at {
                    bytes += self.update_free(at, a);
                }
                at = at.max(e);
            }
            if at < to {
                bytes += self.update_free(at, to);
            }
            return bytes;
        }
        self.update_free(from, to)
    }

    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where no
    /// shader writes.
    fn update_free(&self, from: usize, to: usize) -> usize {
        if self.watched.load(Ordering::Relaxed) != NOT_WATCHED {
            if let Some((now, written)) = crate::watch::writes(from, to, true) {
                self.watched.store(1, Ordering::Relaxed);
                let copied = self.copy_stale(from, to, now, &written);
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                }
                return copied;
            }
            self.watched.store(NOT_WATCHED, Ordering::Relaxed);
        }
        self.copy(from, to);
        to - from
    }

    /// Copies the pages of `[from, to)` written after their last copy
    /// (`written`: last writes by page, in page order; `now`: this
    /// asking), whole pages within the buffer.
    fn copy_stale(&self, from: usize, to: usize, now: u64, written: &[(usize, u64)]) -> usize {
        // A page only partly in the range would stay stale for the rest and
        // be copied again by every later range in it (directly indexed SRVs
        // ask for many small ranges per page, each submission). Where no
        // shader of a submission may be writing the rest of an edge page,
        // the range takes in the whole page, within the buffer.
        let (from, to) = self.whole_edge_pages(from, to);
        let base = self.start as usize / PAGE;
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let mut writes = written.iter().peekable();
        let (mut bytes, mut run) = (0, None);
        let last = (to - 1) / PAGE;
        for page in from / PAGE..=last {
            let write = match writes.peek() {
                Some(&&(p, w)) if p == page => {
                    writes.next();
                    w
                }
                _ => 0,
            };
            let at = &mut copied[page - base];
            if *at == 0 || write > *at {
                // A page only partly in the range is copied in part: it
                // stays stale for the rest.
                let (start, end) = (self.start as usize, (self.start + self.len) as usize);
                if (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to {
                    *at = now;
                }
                run.get_or_insert(page);
            } else if let Some(first) = run.take() {
                bytes += self.copy((first * PAGE).max(from), (page * PAGE).min(to));
            }
        }
        // Cut to the range: next to it shaders may be writing the copy.
        if let Some(first) = run {
            bytes += self.copy((first * PAGE).max(from), ((last + 1) * PAGE).min(to));
        }
        bytes
    }

    /// `[from, to)` widened to its first and last pages' bounds (cut to the
    /// buffer), each edge only where no pending range lies in what it adds.
    fn whole_edge_pages(&self, from: usize, to: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let lo = (from / PAGE * PAGE).max(start);
        let hi = (to.div_ceil(PAGE) * PAGE).min(end);
        if lo == from && hi == to {
            return (from, to);
        }
        let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        let free = |a: usize, e: usize| a >= e || pending.iter().all(|&(p, q)| q <= a || p >= e);
        (
            if free(lo, from) { lo } else { from },
            if free(to, hi) { hi } else { to },
        )
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy.
    fn copy(&self, from: usize, to: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let at = unsafe { self.data.add(from - start) };
        crate::host::copy_mapped(at, from as *const u8, to - from, false);
        // The card's side takes them before the next submission.
        self.card_changed(from - start, to - start);
        to - from
    }
}

/// Apply the GPU's bytes where they differ from the snapshot, retaining
/// the title's bytes elsewhere. Report whether title memory needs a write.
fn merge_copy_back(title: &mut [u8], host: &mut [u8], before: &[u8]) -> bool {
    let mut changed = 0u8;
    // Store both scratch slices uniformly so LLVM can vectorize the merge.
    for ((t, h), old) in title.iter_mut().zip(host.iter_mut()).zip(before) {
        let merged = if *h != *old { *h } else { *t };
        changed |= *t ^ merged;
        *t = merged;
        *h = merged;
    }
    changed != 0
}

struct Entry {
    end: u64,
    shadow: Option<Arc<Shadow>>,
}

/// Title buffers by (start address, resource), with their copy once made.
static BUFFERS: Mutex<BTreeMap<(u64, usize), Entry>> = Mutex::new(BTreeMap::new());

fn buffers() -> std::sync::MutexGuard<'static, BTreeMap<(u64, usize), Entry>> {
    BUFFERS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The longest title buffer registered so far (it stays after the buffer is
/// released): a buffer starting further below an address than this cannot
/// hold it. Changed under `BUFFERS`' lock.
static MAX_SPAN: AtomicU64 = AtomicU64::new(0);

/// A title buffer exists at `start` (`len` bytes).
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    let mut map = buffers();
    MAX_SPAN.fetch_max(len, Ordering::Relaxed);
    map.insert(
        (start, resource),
        Entry {
            end: start.saturating_add(len),
            shadow: None,
        },
    );
}

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    buffers().remove(&(start, resource));
}

/// The innermost entry holding `[address, end)`: the one starting closest
/// below `address` that reaches `end`, among those starting at most `span`
/// (the longest entry's length) below `end`. Big buffers hold many smaller
/// ones (a heap's placed buffers), so the one holding an address past
/// those can be any number of entries back.
fn enclosing(map: &BTreeMap<(u64, usize), Entry>, span: u64, address: u64, end: u64) -> Option<(u64, usize)> {
    let lowest = end.saturating_sub(span);
    if lowest > address {
        return None;
    }
    map.range((lowest, 0)..=(address, usize::MAX))
        .rev()
        .find(|(_, e)| e.end >= end)
        .map(|(k, _)| *k)
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use.
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    let mut map = buffers();
    let key = enclosing(&map, MAX_SPAN.load(Ordering::Relaxed), address, end);
    let Some(key) = key else {
        drop(map);
        return loose(address, end);
    };
    let entry = map.get_mut(&key)?;
    if entry.shadow.is_none() {
        let len = entry.end - key.0;
        // Rounded up so that views ending in the buffer's last 256 bytes fit.
        // Shaders write some buffers (unordered access), so not upload memory.
        let size = len.next_multiple_of(1 << 16);
        let (buffer, data) = host()?.shared_buffer(size)?;
        crate::host::name(&buffer, || format!("title buffer {:#x}+{len:#x}", key.0));
        // A big one, with `cards`: shaders get a buffer in the card's own
        // memory, and the one just made is the CPU's side.
        let (buffer, card) = match card_for(size) {
            Some(on_card) => {
                crate::host::name(&on_card, || format!("title buffer {:#x}+{len:#x} on the card", key.0));
                tracing::info!(
                    start = format_args!("{:#x}", key.0),
                    len,
                    "a buffer's host copy is in the card's memory"
                );
                (on_card, Some(Card::new(buffer, size)))
            }
            None => (buffer, None),
        };
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        if len >= 16 << 20 {
            tracing::info!(
                start = format_args!("{:#x}", key.0),
                len,
                "large buffer copied to the host"
            );
        } else {
            tracing::debug!(
                start = format_args!("{:#x}", key.0),
                len,
                "buffer copied to the host"
            );
        }
        let mut shadow = Shadow::new(buffer, data, gpu, key.0, len);
        shadow.card = card;
        let shadow = Arc::new(shadow);
        if shadow.card.is_some() {
            card::carded(&shadow);
        }
        entry.shadow = Some(shadow);
    }
    entry.shadow.clone()
}

/// Titles also use memory outside any buffer object as GPU memory (the title's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// shortcut: copies of windows are never freed; key them to the title's
/// allocations if memory use grows.
const WINDOW: u64 = 4 << 20;

/// Copies of title memory outside buffers, by (start, length).
static LOOSE: Mutex<BTreeMap<(u64, u64), Arc<Shadow>>> = Mutex::new(BTreeMap::new());

pub(crate) fn evict_loose(at: usize, len: usize) {
    let at = at as u64;
    let len = len as u64;
    let mut map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    map.retain(|&(start, size), _| {
        let end = start.saturating_add(size);
        !(start < at + len && at < end)
    });
}

/// The longest window in `LOOSE`. Changed under its lock.
static LOOSE_SPAN: AtomicU64 = AtomicU64::new(0);

/// Below this nothing is ever mapped (the null page and its guard area).
const LOWEST_MAPPED: u64 = 0x10000;

/// The window copy holding `[address, end)` among `windows` (by start and
/// length, none longer than `span`), the innermost if several do.
fn enclosing_window<V>(windows: &BTreeMap<(u64, u64), V>, span: u64, address: u64, end: u64) -> Option<&V> {
    let lowest = end.saturating_sub(span);
    if lowest > address {
        return None;
    }
    windows
        .range((lowest, 0)..=(address, u64::MAX))
        .rev()
        .find(|&(&(s, l), _)| s.saturating_add(l) >= end)
        .map(|(_, v)| v)
}

/// The window copy for `[address, end)` outside buffers: one already made
/// that holds it (a range spanning two windows has one of its own, which
/// later ranges in it share), else a new one. None for memory that is not
/// committed (a stale or null address): 4 MiB of zeros would not help.
fn loose(address: u64, end: u64) -> Option<Arc<Shadow>> {
    if address < LOWEST_MAPPED {
        return None;
    }
    let start = address & !(WINDOW - 1);
    let len = end.checked_next_multiple_of(WINDOW)? - start;
    let mut map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(shadow) = enclosing_window(&map, LOOSE_SPAN.load(Ordering::Relaxed), address, end) {
        return Some(shadow.clone());
    }
    if !crate::texture::committed(address as *const u8, 1) {
        return None;
    }

    const MAX_LOOSE: usize = 128;
    const TARGET_LOOSE: usize = 96;
    if map.len() >= MAX_LOOSE {
        let keys: Vec<(u64, u64)> = map
            .iter()
            .filter(|(_, s)| Arc::strong_count(s) <= 1)
            .map(|(&k, _)| k)
            .collect();
        let count_to_remove = map.len().saturating_sub(TARGET_LOOSE);
        for k in keys.into_iter().take(count_to_remove) {
            map.remove(&k);
        }
    }

    let (buffer, data) = host()?.shared_buffer(len)?;
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}"));
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::debug!(
        start = format_args!("{start:#x}"),
        len,
        "loose memory copied to the host"
    );
    let shadow = Arc::new(Shadow::new(buffer, data, gpu, start, len));
    LOOSE_SPAN.fetch_max(len, Ordering::Relaxed);
    map.insert((start, len), shadow.clone());
    Some(shadow)
}

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let mut all: Vec<(u64, u64, u64)> = buffers()
        .values()
        .filter_map(|e| e.shadow.as_deref().map(|s| (s.gpu, s.start, s.len)))
        .collect();
    all.extend(
        LOOSE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|s| (s.gpu, s.start, s.len)),
    );
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    #[test]
    fn copy_back_merge_prefers_gpu_changes_and_retains_title_edits() {
        let values = [0, 1, 0x7f, 0x80, 0xff];
        let (mut title, mut host, mut before, mut expected) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for old in values {
            for gpu in values {
                for cpu in values {
                    title.push(cpu);
                    host.push(gpu);
                    before.push(old);
                    expected.push(if gpu == old { cpu } else { gpu });
                }
            }
        }
        assert!(merge_copy_back(&mut title, &mut host, &before));
        assert_eq!(title, expected);
        assert_eq!(host, expected);
    }

    #[test]
    fn copy_back_merge_skips_title_write_when_it_already_has_the_merged_bytes() {
        let before = [0, 10, 20];
        let mut title = [1, 11, 20];
        let mut host = [0, 11, 20];
        assert!(!merge_copy_back(&mut title, &mut host, &before));
        assert_eq!(title, [1, 11, 20]);
        assert_eq!(host, title);
    }

    /// A write-watched title allocation of two pages, registered as a
    /// buffer, with its copy.
    struct Watched {
        base: usize,
        shadow: Arc<Shadow>,
    }

    impl Watched {
        fn new() -> Option<Watched> {
            const MEM_WRITE_WATCH: u32 = 0x20_0000;
            crate::host::host()?;
            // SAFETY: a new committed, write-watched allocation the test owns.
            let at = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    2 * PAGE,
                    MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                    PAGE_READWRITE,
                )
            };
            assert!(!at.is_null());
            let base = at as usize;
            register(base, base as u64, 2 * PAGE as u64);
            let shadow = find(base as u64, 2 * PAGE as u64).unwrap();
            Some(Watched { base, shadow })
        }
    }

    impl Drop for Watched {
        fn drop(&mut self) {
            unregister(self.base, self.base as u64);
            // SAFETY: allocated with VirtualAlloc in `new`.
            unsafe { VirtualFree(self.base as *mut _, 0, MEM_RELEASE) };
        }
    }

    /// Small ranges in one page (as directly indexed SRVs ask for them): the
    /// first copies the page, the others nothing until the title writes it.
    #[test]
    fn small_ranges_in_one_page_copy_it_once() {
        let Some(t) = Watched::new() else {
            return;
        };
        let page = t.base + PAGE;
        // SAFETY: inside the test's allocation.
        unsafe { (page as *mut u32).write(1) };
        assert_eq!(t.shadow.update(page + 16, 16), PAGE);
        // The kernel's first read of a freshly written page can set its
        // write-watch bit once more (seen on Windows 11 26200): settle it.
        t.shadow.update(page + 16, 16);
        for offset in (256..PAGE).step_by(4096) {
            assert_eq!(t.shadow.update(page + offset, 16), 0);
        }
        // SAFETY: inside the test's allocation.
        unsafe { ((page + 8192) as *mut u32).write(500) };
        assert_eq!(t.shadow.update(page + 16, 16), PAGE);
        // SAFETY: the copy's mapping covers the allocation.
        let copied = unsafe { t.shadow.data.add(PAGE + 8192).cast::<u32>().read() };
        assert_eq!(copied, 500);
    }

    /// Where shaders of a submission may be writing the rest of the page,
    /// the range is copied as asked and the copy there is left alone.
    #[test]
    fn edge_pages_stay_cut_next_to_pending_writes() {
        let Some(t) = Watched::new() else {
            return;
        };
        let page = t.base + PAGE;
        t.shadow.writing(page + 1024, 64);
        // SAFETY: inside the copy's mapping and the test's allocation.
        unsafe {
            t.shadow.data.add(PAGE + 1024).cast::<u32>().write(7);
            ((page + 1024) as *mut u32).write(13);
        }
        assert_eq!(t.shadow.update(page + 16, 16), 32);
        // SAFETY: inside the copy's mapping.
        let kept = unsafe { t.shadow.data.add(PAGE + 1024).cast::<u32>().read() };
        assert_eq!(kept, 7);
    }

    /// A copy of title memory `[at, at + len)` holding the same bytes, if
    /// there is a host device.
    fn shadow_of(at: usize, len: usize) -> Option<Shadow> {
        let (buffer, data) = host()?.shared_buffer((len as u64).next_multiple_of(PAGE as u64))?;
        // SAFETY: the mapping holds `len` bytes; the title memory is ours.
        unsafe { std::ptr::copy_nonoverlapping(at as *const u8, data, len) };
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        Some(Shadow::new(buffer, data, gpu, at as u64, len as u64))
    }

    /// Two overlapping ranges shaders write, declared with a refresh in
    /// between: only the bytes the GPU changed go back, the title's own
    /// writes meanwhile stay, and the page buffers return to the pool.
    #[test]
    fn copy_back_takes_only_what_the_gpu_wrote() {
        let mut memory = vec![1u8; 4 * PAGE];
        // Off a page boundary, over three title pages.
        let base = (memory.as_mut_ptr() as usize).next_multiple_of(PAGE) + 100;
        let len = 2 * PAGE + 500;
        let Some(shadow) = shadow_of(base, len) else {
            return;
        };
        // SAFETY: offsets inside the title range and the copy.
        let title = |at: usize| unsafe { (base as *mut u8).add(at) };
        // SAFETY: as above.
        let host = |at: usize| unsafe { shadow.data.add(at) };
        // SAFETY: (all writes below) bytes of the title range and the copy,
        // which nothing else uses.
        unsafe {
            shadow.writing(base + 10, PAGE + 10);
            // A refresh next to the first range, in its last page.
            title(PAGE + 100).write(7);
            host(PAGE + 100).write(7);
            shadow.writing(base + PAGE + 50, PAGE + 50);
            // The GPU writes in both ranges; the title writes meanwhile.
            host(20).write(0xaa);
            host(PAGE + 200).write(0xbb);
            title(30).write(0xcc);
        }
        assert!(shadow.copy_back(base + 10, PAGE + 10, &mut vec![0; PAGE], &mut crate::fence::Woken::default()) > 0);
        assert!(shadow.copy_back(base + PAGE + 50, PAGE + 50, &mut vec![0; PAGE], &mut crate::fence::Woken::default()) > 0);
        // SAFETY: as above.
        unsafe {
            assert_eq!(title(20).read(), 0xaa);
            assert_eq!(title(PAGE + 200).read(), 0xbb);
            assert_eq!(title(30).read(), 0xcc, "the title's own write stays");
            assert_eq!(host(30).read(), 0xcc, "and the copy takes it");
            assert_eq!(title(PAGE + 100).read(), 7);
            assert_eq!(title(40).read(), 1);
        }
        assert!(shadow.before.lock().unwrap().pages.is_empty());
        assert!(PAGES.lock().unwrap().len() >= 3);
        drop(memory);
    }

    /// A range declared again, or inside one declared, takes nothing new.
    #[test]
    fn declaring_a_range_again_keeps_its_snapshot() {
        let memory = vec![3u8; 3 * PAGE];
        let base = memory.as_ptr() as usize;
        let Some(shadow) = shadow_of(base, 3 * PAGE) else {
            return;
        };
        shadow.writing(base, 2 * PAGE);
        // SAFETY: a byte of the copy, which nothing else uses: a GPU write
        // between two dispatches declaring the range.
        unsafe { shadow.data.add(5).write(9) };
        shadow.writing(base, 2 * PAGE);
        shadow.writing(base + 4, 100);
        {
            let before = shadow.before.lock().unwrap();
            assert_eq!(before.spans, [(0, 2 * PAGE)]);
            let at = base + 5;
            assert_eq!(before.pages[&(at / PAGE)].bytes[at % PAGE], 3);
        }
        shadow.copy_back(base, 2 * PAGE, &mut vec![0; PAGE], &mut crate::fence::Woken::default());
        shadow.copy_back(base + 4, 100, &mut vec![0; PAGE], &mut crate::fence::Woken::default());
        // SAFETY: title memory of ours.
        assert_eq!(unsafe { (base as *const u8).add(5).read() }, 9);
        assert!(shadow.before.lock().unwrap().pages.is_empty());
        drop(memory);
    }

    const MIB: u64 = 1 << 20;

    fn entry(start: u64, len: u64) -> Entry {
        Entry {
            end: start + len,
            shadow: None,
        }
    }

    /// A 256 MiB parent with `children` 64 KiB buffers placed in its first
    /// part, as a heap's placed buffers.
    fn heap(base: u64, children: u64) -> BTreeMap<(u64, usize), Entry> {
        let mut map = BTreeMap::new();
        map.insert((base, 1), entry(base, 256 * MIB));
        for i in 0..children {
            map.insert((base + i * 0x10000, 100 + i as usize), entry(base + i * 0x10000, 0x10000));
        }
        map
    }

    #[test]
    fn a_parent_is_found_past_many_children() {
        let base = 0x10_0000_0000;
        let map = heap(base, 200);
        let span = 256 * MIB;
        // Past all 200 children (and the 64 entries looked at before).
        let at = base + 200 * 0x10000 + 0x100;
        assert_eq!(enclosing(&map, span, at, at + 16), Some((base, 1)));
        let first_64 = map.range(..=(at, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= at + 16);
        assert!(first_64.is_none(), "the parent is more than 64 entries back");
        // Near the parent's end.
        let at = base + 256 * MIB - 16;
        assert_eq!(enclosing(&map, span, at, at + 16), Some((base, 1)));
        // Inside a child: the child, the innermost.
        let at = base + 150 * 0x10000 + 8;
        assert_eq!(enclosing(&map, span, at, at + 8), Some((base + 150 * 0x10000, 250)));
        // Across two children: only the parent holds it.
        let at = base + 151 * 0x10000 - 8;
        assert_eq!(enclosing(&map, span, at, at + 16), Some((base, 1)));
        // Past the parent, and before it.
        let at = base + 256 * MIB;
        assert_eq!(enclosing(&map, span, at, at + 1), None);
        assert_eq!(enclosing(&map, span, base - 16, base + 16), None);
        // Longer than any buffer: none, without looking.
        assert_eq!(enclosing(&map, span, base, base + span + 1), None);
        assert_eq!(enclosing(&map, 0, base, base + 1), None);
    }

    #[test]
    fn registered_buffers_widen_the_search() {
        // High above anything a test maps; resource numbers no live
        // resource has.
        let base = 0x7f00_0000_0000;
        let len = 512 * MIB;
        register(1, base, len);
        for i in 0..100u64 {
            register(2 + i as usize, base + i * 0x1000, 0x1000);
        }
        assert!(MAX_SPAN.load(Ordering::Relaxed) >= len);
        let at = base + len - 64;
        let found = enclosing(&buffers(), MAX_SPAN.load(Ordering::Relaxed), at, at + 64);
        for i in 0..100u64 {
            unregister(2 + i as usize, base + i * 0x1000);
        }
        unregister(1, base);
        assert_eq!(found, Some((base, 1)));
        assert!(buffers().range((base, 0)..=(base + len, usize::MAX)).next().is_none());
    }

    #[test]
    fn loose_windows_are_reused_for_ranges_inside_them() {
        let w = WINDOW;
        let base = 0x20_0000_0000;
        let mut windows = BTreeMap::new();
        windows.insert((base, w), "first");
        // A range across the next two windows got one of its own.
        windows.insert((base + w, 2 * w), "spanning");
        let span = 2 * w;
        let find = |address: u64, len: u64| enclosing_window(&windows, span, address, address + len).copied();
        assert_eq!(find(base, 1), Some("first"));
        assert_eq!(find(base + w - 16, 16), Some("first"));
        // Inside the spanning window, also in its second half.
        assert_eq!(find(base + w + 8, 64), Some("spanning"));
        assert_eq!(find(base + 2 * w + 8, 64), Some("spanning"));
        assert_eq!(find(base + 3 * w - 8, 8), Some("spanning"));
        // Across the first window's end: none holds it whole.
        assert_eq!(find(base + w - 8, 16), None);
        // Past every window, before them, longer than any.
        assert_eq!(find(base + 3 * w, 1), None);
        assert_eq!(find(base - 8, 4), None);
        assert_eq!(find(base, 3 * w), None);
    }

    #[test]
    fn loose_memory_must_be_committed() {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        // The null page and its guard area.
        assert!(loose(0, 16).is_none());
        assert!(loose(0x1000, 0x1010).is_none());
        assert!(loose(LOWEST_MAPPED - 1, LOWEST_MAPPED + 1).is_none());
        // Reserved, not committed.
        // SAFETY: a fresh reservation, released below.
        let p = unsafe { VirtualAlloc(std::ptr::null(), WINDOW as usize, MEM_RESERVE, PAGE_READWRITE) } as u64;
        assert_ne!(p, 0);
        assert!(loose(p + 64, p + 128).is_none());
        // SAFETY: our reservation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
        // Too close to the top to round up to a window.
        assert!(loose(u64::MAX - 8, u64::MAX).is_none());
    }
}

#[cfg(all(test, feature = "diagnostics"))]
mod memory_wait_tests {
    use super::*;
    use crate::fence::{MemoryWait, Operand, Predicate, Woken};
    use crate::timeline::{Op, Timeline};
    use std::sync::atomic::AtomicU64;

    #[test]
    fn copy_back_keeps_a_transient_match_until_after_submission() {
        let (buffer, data) = host()
            .expect("D3D12")
            .shared_buffer(8)
            .expect("test buffer");
        let title = AtomicU64::new(0);
        let at = title.as_ptr() as usize;
        let shadow = Shadow::new(buffer, data, 0, at as u64, 8);
        let queue = Arc::new(Timeline::default());
        let (tx, rx) = std::sync::mpsc::channel();
        queue.submit_batch([
            Op::Memory(MemoryWait::new(Predicate {
                address: at,
                operand: Operand::Qword,
                comparison: 3,
                reference: 1,
            })),
            Op::Run(Box::new(move || tx.send(()).unwrap())),
        ]);
        let mut woken = Woken::default();
        // SAFETY: this test exclusively owns the mapped host buffer.
        unsafe { data.cast::<u64>().write(0) };
        for value in [1, 2] {
            shadow.writing(at, 8);
            // SAFETY: simulate the completed shader store into our host buffer.
            unsafe { data.cast::<u64>().write(value) };
            assert_eq!(shadow.copy_back(at, 8, &mut vec![0; PAGE], &mut woken), 8);
        }
        assert_eq!(title.load(Ordering::Acquire), 2);
        assert!(rx.try_recv().is_err());
        woken.run();
        rx.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
    }
}
