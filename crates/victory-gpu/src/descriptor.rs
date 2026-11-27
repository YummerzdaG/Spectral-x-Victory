//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};

#[cfg(windows)]
pub(crate) mod host;

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Newer titles (the title) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    memory: Option<Memory>,
    /// Shader-visible view and sampler heaps get a host heap with the same
    /// descriptor order when a draw first uses them (decision 0007, step
    /// 3); slots written before wait in `pending`.
    #[cfg(windows)]
    host: std::sync::OnceLock<Option<host::HostHeap>>,
    #[cfg(windows)]
    pending: std::sync::Mutex<Vec<u32>>,
    /// Changed pages of a placed shader-visible heap. Some titles copy
    /// descriptor records into it as bytes, without a descriptor API call.
    #[cfg(windows)]
    written: Option<crate::watch::Tracked>,
}

pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: called from descriptor heap methods only.
    unsafe { &*this.cast::<Heap>() }
}

impl Heap {
    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// The host heap, made on first use from what the title wrote so far.
    /// Made late because a host view heap the size of the title's
    /// costs over 100 MB of commit, which its boot needs for its page pool.
    #[cfg(windows)]
    pub(crate) fn host(&self) -> Option<&host::HostHeap> {
        if let Some(h) = self.host.get() {
            return h.as_ref();
        }
        if self.desc.flags & SHADER_VISIBLE == 0 || !matches!(self.desc.kind, VIEWS_KIND | SAMPLERS)
        {
            return None;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // A recorder can take the fast path as soon as the OnceLock is
        // initialized. Publish only after replaying the queued writes.
        self.host
            .get_or_init(|| {
                let step = u64::from(increment(self.desc.kind)?);
                let h = host::HostHeap::new(self.samplers(), self.desc.count)?;
                for i in pending.drain(..) {
                    h.mirror(i, self.start + u64::from(i) * step, false);
                }
                Some(h)
            })
            .as_ref()
    }

    /// The handle of descriptor `index` of this heap.
    #[cfg(windows)]
    pub(crate) fn handle(&self, index: u32) -> Option<u64> {
        let step = u64::from(increment(self.desc.kind)?);
        (index < self.desc.count).then(|| self.start + u64::from(index) * step)
    }

    /// The descriptor index of `handle` in this heap, if it lies in it.
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = u64::from(increment(self.desc.kind)?);
        let at = handle.checked_sub(self.start)?;
        let index = at / step;
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }
}

const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
const SHADER_VISIBLE: u32 = 1;

/// Shader-visible heaps by address range, for mirroring descriptor writes:
/// start, end, heap.
///
/// Read by every lookup and by [`sync_heaps`], written only when a heap is
/// made or dropped. It was a mutex, and [`sync_heaps`] holds it for its
/// whole pass (15 ms a frame on the submitting thread): the profile of run
/// 225 has the title's six recording threads waiting 48.5 ms a frame in
/// [`shader_slot`] for it, each lookup itself a few nanoseconds. Readers no
/// longer wait for each other. Nothing a holder calls takes it again.
#[cfg(windows)]
static SHADER_HEAPS: std::sync::RwLock<Vec<(u64, u64, usize)>> = std::sync::RwLock::new(Vec::new());

/// One [`sync_heaps`] at a time, as when the list above was a mutex.
#[cfg(windows)]
static SYNCING: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The shader-visible heap holding `handle`, and the descriptor's index.
#[cfg(windows)]
fn shader_slot<'a>(handle: u64) -> Option<(&'a Heap, u32)> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let &(_, _, at) = heaps
        .iter()
        .find(|&&(start, end, _)| (start..end).contains(&handle))?;
    // SAFETY: registered heaps are live (removed when dropped).
    let heap = unsafe { &*(at as *const Heap) };
    Some((heap, heap.index(handle)?))
}

/// Makes the host descriptor for what the title wrote at `handle`, if it
/// is in a shader-visible heap.
#[cfg(windows)]
fn mirror(handle: u64) {
    let Some((heap, index)) = shader_slot(handle) else {
        return;
    };
    let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
    match heap.host.get() {
        None => pending.push(index),
        Some(host) => {
            drop(pending);
            if let Some(host) = host {
                host.mirror(index, handle, false);
            }
        }
    }
}

/// Mirrors records copied directly into placed shader-visible heaps. Calls
/// to `Create*View` are already mirrored by [`mirror`]; raw CPU copies leave
/// only write-watch pages to reveal which slots changed.
///
/// Upstream VIctory 86a5ed6 does the same and counts 1,300 to 14,400 such
/// slots a frame in the world of the title this fork works on, against a
/// few hundred views made by calls; without it those host slots stayed
/// null, or went on showing what they showed before.
/// `VICTORY_HEAP_SYNC=0`: not done, as before. [`SYNCED`] counts.
#[cfg(windows)]
pub(crate) fn sync_heaps() {
    use std::sync::atomic::Ordering::Relaxed;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC").is_none_or(|v| v != "0")) {
        return;
    }
    let started = std::time::Instant::now();
    let (mut pages, mut looked, mut mirrored) = (0u64, 0u64, 0u64);
    let mut page_bytes: Vec<u8> = Vec::new();
    let _one = SYNCING.lock().unwrap_or_else(|e| e.into_inner());
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(start, end, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(Some(host)), Some(written), Some(step)) =
            (heap.host.get(), &heap.written, increment(heap.desc.kind))
        else {
            continue;
        };
        let step = u64::from(step);
        // Capped host heaps have no counterparts for the title slots reserved
        // for per-draw tables; raw writes there must not be mirrored.
        let mirrored_count = heap.desc.count.min(host.count());
        // With `VICTORY_HEAP_SYNC_CUT`: only the pages that hold slots the
        // host heap has title slots for are taken and read ([`sync_cut`]).
        let looked_end = if sync_cut() {
            (start as usize).saturating_add(mirrored_count as usize * step as usize).min(end as usize)
        } else {
            end as usize
        };
        let asking = std::time::Instant::now();
        let ranges = written.take(start as usize, looked_end);
        SYNC_PARTS[0].fetch_add(asking.elapsed().as_micros() as u64, Relaxed);
        // With `VICTORY_HEAP_SYNC_RING` (`host::sync_ring`; the walk a page at a time only).
        let ring = if page_at_once() { self::host::sync_ring() } else { 0 };
        for (range_from, range_end) in ranges {
            let mut page = range_from & !(crate::watch::PAGE - 1);
            while page < range_end {
                let from = page.max(range_from);
                let to = (page + crate::watch::PAGE).min(range_end);
                page += crate::watch::PAGE;
                let slots = changed_slots(from, to, start as usize, step, mirrored_count);
                if ring != 0 {
                    // A page nothing of which would be looked at is not read: none of its slots has a host
                    // slot, or every block of them is the ring of per-draw tables, each slot of which is left
                    // to its draws whatever its record says. (`check` reads and walks them, and counts.)
                    if slots.is_empty() {
                        self::host::SYNC_RING[2].fetch_add(1, Relaxed);
                        if ring == 1 {
                            pages += 1;
                            continue;
                        }
                    } else if ring == 1 && host.ring_only(&slots, crate::frame::current()) {
                        self::host::SYNC_RING[0].fetch_add(1, Relaxed);
                        self::host::SYNC_RING[1].fetch_add(slots.end - slots.start, Relaxed);
                        pages += 1;
                        continue;
                    }
                }
                // The page's records are read through the kernel, into a
                // copy: a page the title unmaps meanwhile fails the read
                // where 2,048 reads in place would fault.
                page_bytes.resize(to - from, 0);
                let reading = std::time::Instant::now();
                let read = crate::host::read_into(from as *const u8, &mut page_bytes);
                SYNC_PARTS[1].fetch_add(reading.elapsed().as_micros() as u64, Relaxed);
                if read {
                    pages += 1;
                    // The page's records in one go, under one lock
                    // (`HostHeap::mirror_copied_page`); one by one below
                    // with `VICTORY_HEAP_SYNC_PAGE=0`.
                    let slots = if page_at_once() {
                        let (seen, made) = host.mirror_copied_page(slots, (start, step), from, &page_bytes);
                        looked += seen;
                        mirrored += made;
                        0..0
                    } else {
                        slots
                    };
                    for index in slots {
                        let handle = start + index * step;
                        // A record that straddles the range's ends is left
                        // to the range that holds its first byte.
                        let Some(at) = (handle as usize).checked_sub(from) else {
                            continue;
                        };
                        let Some(record) = page_bytes.get(at..at + step as usize) else {
                            continue;
                        };
                        looked += 1;
                        // Only a record that is not the one last seen there
                        // (`HostHeap::mirror_copied`).
                        if host.mirror_copied(index as u32, handle, record) {
                            mirrored += 1;
                        }
                    }
                }
            }
        }
    }
    drop(heaps);
    for (count, n) in SYNCED.iter().zip([pages, looked, mirrored, started.elapsed().as_micros() as u64]) {
        count.fetch_add(n, Relaxed);
    }
}

/// Whether a submission's pass over the title's view heaps ([`sync_heaps`])
/// and the making of the slots that waited for a texture's host copy
/// ([`make_waiting`]) run on a thread of their own while the submitting
/// thread prepares the submission (`VICTORY_SYNC_BESIDE=1`; off by default:
/// both on the submitting thread before preparing, as before). `alt`:
/// twenty seconds with, twenty without, in turn, each change said in the
/// log; decided once per submission.
///
/// Why: the pass is 9.0 to 11.1 ms a frame on the submitting thread in the
/// boat-save runs 311-316 (its by-part line; "making the host slots of the
/// changed records" 6.0 to 7.6 of it, 7,000 to 10,000 records a frame),
/// and that thread is the frame's wall (at work 68 of a 79 ms usual frame,
/// run 316). Preparing (40 to 60 ms) reads and writes title memory and host
/// copies, not the host heap's slots; the slots are read when the lists
/// run, after [`sync_end`].
///
/// What changes: the pass starts after the once-a-second sweep instead of
/// before it (the sweep lets go only of what no slot names, so nothing the
/// pass names is let go under it), and after the submission counts as
/// started (what its slot writes retire waits for this submission too). It
/// runs beside the submitting thread's steps, which may write title
/// memory (memory-to-memory copies); records such a step writes into a
/// view heap may be mirrored in this submission instead of the next.
#[cfg(windows)]
pub(crate) fn sync_beside() -> bool {
    /// 0 off, 1 on, 2 in turn.
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| match std::env::var("VICTORY_SYNC_BESIDE").as_deref() {
        Ok("1") => 1,
        Ok("alt") => 2,
        _ => 0,
    }) {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20) % 2 == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "the pass over the title's view heap runs beside the preparing from now (VICTORY_SYNC_BESIDE=alt): {}",
                    if on { "ON" } else { "off, on the submitting thread before it as usual" }
                );
            }
            on
        }
    }
}

/// [`sync_beside`]'s hand-over: 0 nothing asked, 1 asked, 2 running.
#[cfg(windows)]
static BESIDE: (std::sync::Mutex<u8>, std::sync::Condvar) = (std::sync::Mutex::new(0), std::sync::Condvar::new());

/// Since the line last took them: passes run beside, microseconds the
/// submitting thread waited for one at [`sync_end`], passes it found done.
#[cfg(windows)]
static BESIDE_COUNTS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Hands the pass and [`make_waiting`] to their thread (started once); the
/// submitting thread goes on preparing. Without the thread both run here.
#[cfg(windows)]
pub(crate) fn sync_begin() {
    static THREAD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let started = *THREAD.get_or_init(|| {
        std::thread::Builder::new()
            .name("victory-heap-sync".into())
            .spawn(|| {
                crate::framelog::keep_on_fast_cores("victory-heap-sync");
                loop {
                    {
                        let mut state = BESIDE.0.lock().unwrap_or_else(|e| e.into_inner());
                        while *state != 1 {
                            state = BESIDE.1.wait(state).unwrap_or_else(|e| e.into_inner());
                        }
                        *state = 2;
                    }
                    sync_heaps();
                    make_waiting();
                    *BESIDE.0.lock().unwrap_or_else(|e| e.into_inner()) = 0;
                    BESIDE.1.notify_all();
                }
            })
            .is_ok()
    });
    if !started {
        sync_heaps();
        make_waiting();
        return;
    }
    let mut state = BESIDE.0.lock().unwrap_or_else(|e| e.into_inner());
    // (One submission at a time holds the submission lock, and each ends
    // with [`sync_end`]: nothing is running here now.)
    while *state != 0 {
        state = BESIDE.1.wait(state).unwrap_or_else(|e| e.into_inner());
    }
    *state = 1;
    BESIDE_COUNTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    BESIDE.1.notify_all();
}

/// Waits until the pass handed over by [`sync_begin`] is done (at once if
/// none is out).
#[cfg(windows)]
pub(crate) fn sync_end() {
    use std::sync::atomic::Ordering::Relaxed;
    let waiting = std::time::Instant::now();
    let mut state = BESIDE.0.lock().unwrap_or_else(|e| e.into_inner());
    if *state == 0 {
        BESIDE_COUNTS[2].fetch_add(1, Relaxed);
        return;
    }
    while *state != 0 {
        state = BESIDE.1.wait(state).unwrap_or_else(|e| e.into_inner());
    }
    BESIDE_COUNTS[1].fetch_add(waiting.elapsed().as_micros() as u64, Relaxed);
}

/// Whether [`sync_heaps`] leaves alone the part of a title view heap the
/// host heap has no title slots for (`VICTORY_HEAP_SYNC_CUT=1`; off by
/// default; `alt`: twenty seconds with, twenty without, in turn, each
/// change said in the log).
///
/// On a host that caps view heaps at 1,000,000 the host heap holds the
/// title's slots below 737,855 and the title's heap has 1,245,184. The
/// records past the host's title slots were never mirrored
/// ([`changed_slots`] cuts them off), but their pages were asked about and
/// read all the same, and they are the busiest of the heap: the title
/// keeps its own per-draw tables there and rewrites them every frame
/// (measured in run 285 with an instrument since removed: about 100,000
/// records a frame that are not zeros, a third of them live view objects,
/// a fifth constant views; about half of the changed pages a frame). The
/// layer serves those tables from slots of its own when a draw names
/// them. With the switch the pass asks the write watch about, and reads,
/// the mirrored part only: the same records are mirrored.
#[cfg(windows)]
fn sync_cut() -> bool {
    /// 0 off, 1 on, 2 in turn.
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| match std::env::var("VICTORY_HEAP_SYNC_CUT").as_deref() {
        Ok("1") => 1,
        Ok("alt") => 2,
        _ => 0,
    }) {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20) % 2 == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "the pass over the title's view heap leaves the part the host has no title slots for alone from now                      (VICTORY_HEAP_SYNC_CUT=alt): {}",
                    if on { "ON" } else { "off, every changed page is read as usual" }
                );
            }
            on
        }
    }
}

/// Microseconds of [`sync_heaps`] by part, since its line last took them:
/// asking the write tracking which pages changed, reading the pages, the
/// walk over their records (`HostHeap::mirror_copied_page`), and making
/// the host slots of the records that changed. An instrument: the pass is
/// 8 to 13 ms a frame and cutting the pages read took nothing off it (run
/// 286).
pub(crate) static SYNC_PARTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Since the last frame line, of [`sync_heaps`]: changed pages of placed
/// shader-visible heaps looked at, slots on them, slots whose record was
/// not the one last seen (mirrored), and the microseconds it took.
#[cfg(windows)]
pub(crate) static SYNCED: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// With the frame line: what [`sync_heaps`] did per frame over `frames`.
/// Nothing while no heap page changed.
#[cfg(windows)]
pub(crate) fn sync_line(frames: f64) {
    let [pages, looked, mirrored, micros] = [0, 1, 2, 3].map(|i| SYNCED[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    if pages == 0 {
        return;
    }
    tracing::info!(
        "descriptor records the title copied into its heap as bytes (VICTORY_HEAP_SYNC=0: not looked for): per frame \
         {:.1} changed heap pages, {:.0} slots looked at, {:.1} whose record was new and was mirrored, {:.0} left to the \n         draws that read them through tables (VICTORY_HEAP_SYNC_TABLES=1 mirrors those too), {:.2} ms",
        pages as f64 / frames,
        looked as f64 / frames,
        mirrored as f64 / frames,
        host::COPIED_TABLED.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames,
        micros as f64 / 1000.0 / frames
    );
    let [beside, waited_us, found_done] = [0, 1, 2].map(|i| BESIDE_COUNTS[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    if beside > 0 {
        tracing::info!(
            "the pass over the title's view heap beside the preparing (VICTORY_SYNC_BESIDE), per frame: {:.1} passes, the submitting thread waited {:.2} ms for them, {:.1} found done",
            beside as f64 / frames,
            waited_us as f64 / 1e3 / frames,
            found_done as f64 / frames
        );
    }
    let parts = [0, 1, 2, 3].map(|i| SYNC_PARTS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e3 / frames);
    tracing::info!(
        "the pass over the title's view heap by part, ms per frame: asking which pages changed {:.2}, reading the pages {:.2},          the walk over their records {:.2}, making the host slots of the changed records {:.2}",
        parts[0],
        parts[1],
        parts[2],
        parts[3]
    );
    let ring = host::sync_ring();
    if ring != 0 {
        use std::sync::atomic::Ordering::Relaxed;
        let [whole, whole_slots, none, slots] = [0, 1, 2, 3].map(|i| host::SYNC_RING[i].swap(0, Relaxed) as f64 / frames);
        let (unread, left_out) = if ring == 1 { ("not read", "left out") } else { ("that it would not have read", "that it would have left out") };
        let checked = if ring == 2 {
            format!(
                "; records of such blocks that the walk mirrored, since the start: {} (must be 0), and {} more whose block stopped being the ring's while it was walked",
                host::SYNC_RING[4].load(Relaxed),
                host::SYNC_RING[5].load(Relaxed)
            )
        } else {
            String::new()
        };
        tracing::info!(
            "the view-heap pass and the ring of per-draw tables (VICTORY_HEAP_SYNC_RING={}), per frame: changed pages {unread}: {whole:.1} every block of which is the ring's ({whole_slots:.0} slots) and {none:.1} none of whose slots has a host slot; slots of the ring's blocks {left_out} on the pages walked: {slots:.0}{checked}",
            if ring == 1 { "1" } else { "check" }
        );
    }
    let noting = host::table_slots();
    if noting != 0 {
        use std::sync::atomic::Ordering::Relaxed;
        let [ran, dropped, ran_other, ran_view, dropped_other, dropped_view, unknown] =
            [0, 1, 2, 3, 4, 5, 6].map(|i| host::TABLE_SLOTS[i].swap(0, Relaxed) as f64 / frames);
        tracing::info!(
            "tables' slots (VICTORY_TABLE_SLOTS={}), per frame: {ran:.0} slots noted as entries of tables of draws that ran and {dropped:.0} of draws that were dropped ({unknown:.1} dropped draws whose programs' entries were not known yet); of the {:.0} records the view-heap pass {}, {} {:.0} in a slot noted for a draw that ran ({ran_view:.0} of them views) and {:.0} in one noted for a dropped draw ({dropped_view:.0} views)",
            if noting == 1 { "1" } else { "check" },
            mirrored as f64 / frames + if noting == 1 { ran_other + ran_view + dropped_other + dropped_view } else { 0.0 },
            if noting == 1 { "would have mirrored without the switch" } else { "mirrored" },
            if noting == 1 { "it left to their draws" } else { "the switch would leave to their draws" },
            ran_other + ran_view,
            dropped_other + dropped_view
        );
    }
    #[cfg(feature = "diagnostics")]
    {
        use std::sync::atomic::Ordering::Relaxed;
        let n = host::MIRRORED.each_ref().map(|a| a.swap(0, Relaxed) as f64 / frames);
        let us = host::MIRROR_US.each_ref().map(|a| a.swap(0, Relaxed) as f64 / 1e3 / frames);
        tracing::info!(
            "the view-heap pass's records made, per frame, by what making them did (count, ms): made already {:.0} {:.2}, \
             not a view of ours {:.0} {:.2}, the same view as made {:.0} {:.2}, the old view kept {:.0} {:.2}, \
             left for later (a null view made) {:.0} {:.2}, a view created {:.0} {:.2}, other {:.0} {:.2}; inside: \
             buffer notes and stale slots {:.2} ms, creating views {:.2} ms, keeping the slots' resources {:.2} ms",
            n[0], n[7], n[1], n[8], n[2], n[9], n[3], n[10], n[4], n[11], n[5], n[12], n[6], n[13], us[0], us[1], us[2]
        );
    }
}

/// Whether [`sync_heaps`] hands a changed page's records to the host heap
/// in one go (`host::HostHeap::mirror_copied_page`). On by default: the
/// same records are mirrored either way. `VICTORY_HEAP_SYNC_PAGE=0`: one
/// by one, as before.
#[cfg(windows)]
fn page_at_once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC_PAGE").is_none_or(|v| v != "0"))
}

/// Title descriptor slots in a changed byte range that have host counterparts.
/// `range_end` is exclusive.
#[cfg(windows)]
fn changed_slots(
    range_from: usize,
    range_end: usize,
    heap_start: usize,
    step: u64,
    mirrored_count: u32,
) -> std::ops::Range<u64> {
    let from = (range_from - heap_start) as u64;
    let to = (range_end - heap_start) as u64;
    let first = from / step;
    let last = to.div_ceil(step).min(u64::from(mirrored_count));
    first.min(last)..last
}

/// Gives back dynamic slots of the host heap behind the title heap at
/// `heap`, if that heap is still there, and `id` says it is the one that
/// took them ([crate::descriptor::host::HostHeap::id]): the title can release
/// the heap a list's slots came from, and a later heap can be made at the
/// same address before the list is reset (fx pull request #1324, CwWwWwW).
#[cfg(windows)]
pub(crate) fn release_dynamic(heap: usize, id: u64, first: u32, n: u32) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.release(id, first, n);
    }
}

#[cfg(windows)]
impl Drop for Heap {
    fn drop(&mut self) {
        let at = std::ptr::from_ref::<Heap>(self) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.retain(|&(_, _, h)| h != at);
        drop(heaps);
        // Its run of title-memory views goes with it: a heap made later at
        // the same address must not find this one's run (fork pull request
        // #589, AscilCH).
        if let Some(Some(host)) = self.host.get() {
            crate::memory::forget_heap(host);
        }
    }
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
fn increment(kind: u32) -> Option<u32> {
    [32, 16, 128, 128].get(kind as usize).copied()
}

/// Device method.
pub(crate) extern "system" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// What our render target views hold: the resource and the view
/// description, turned into a host view when a command uses them.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RtvRecord {
    tag: u32,
    described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}
const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    /// The view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC> {
        const TEXTURE_2D: u32 = 4;
        self.host_desc(TEXTURE_2D)
    }

    /// The depth view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn depth_desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC> {
        const TEXTURE_2D: u32 = 3;
        self.host_desc(TEXTURE_2D)
    }

    /// The description words as a host type, the format as the host has it.
    /// Without one, a typeless host copy gets a 2D view (`dimension`) in
    /// the title's format, which the host needs spelled out.
    #[cfg(windows)]
    fn host_desc<T>(&self, dimension: u32) -> Option<T> {
        assert!(size_of::<T>() <= size_of::<[u32; 6]>());
        let mut words = if self.described != 0 {
            self.desc
        } else {
            [
                crate::resource::view_format(self.resource)?,
                dimension,
                0,
                0,
                0,
                0,
            ]
        };
        // A target or depth view: of a target, in its stand-in format.
        words[0] = crate::resource::target_format(crate::resource::pc_format(words[0]));
        // SAFETY: both host view descriptions are 24 bytes in this layout.
        Some(unsafe { (&raw const words).cast::<T>().read_unaligned() })
    }
}

/// Device method: records the view at `handle` (descriptor memory).
pub(crate) extern "system" fn create_rtv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: the title passes a description or null.
    let described = unsafe { desc.as_ref() };
    let record = RtvRecord {
        tag: RTV_TAG,
        described: u32::from(described.is_some()),
        resource,
        desc: described.copied().unwrap_or_default(),
    };
    // SAFETY: the handle is a descriptor slot, at least 112 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
}

/// Device method: a depth view, recorded as render target views are.
pub(crate) extern "system" fn create_dsv(
    this: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    create_rtv(this, resource, desc, handle);
    if handle != 0 {
        // SAFETY: just written by `create_rtv`.
        unsafe { (handle as *mut u32).write_unaligned(DSV_TAG) };
    }
}
const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// A shader view or sampler as the title described it (descriptions in the
/// host's layout, kept as words), for the host to build its own from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// Shader resource: resource, description (none: the resource's own).
    Shader(usize, Option<[u32; 10]>),
    /// Unordered access: resource, counter resource, description.
    Unordered(usize, usize, Option<[u32; 10]>),
    Sampler([u32; 13]),
    /// The console's own sampler description: flags, filters per axis,
    /// addressing, LOD and anisotropy settings, border color, then
    /// console-only tuning words.
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: whether it is unordered
    /// access, the resource description, then the view's (the plain one
    /// followed by the memory address and console fields).
    Placed(bool, [u32; 14], [u32; 16]),
}

impl View {
    /// Whether the view reads buffer memory (constant buffers, buffer views
    /// of resources or of memory) or memory the title placed a texture in:
    /// such views get host slots only for draws.
    #[cfg(windows)]
    fn is_buffer(&self) -> bool {
        match self {
            View::Constant(..) | View::Placed(..) => true,
            View::Shader(r, _) | View::Unordered(r, _, _) => {
                crate::resource::buffer_bytes(*r as This).is_some()
            }
            View::Sampler(_) | View::ConsoleSampler(_) => false,
        }
    }
}

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
///
/// Views without a resource object have nothing that releases them, and a
/// title copies descriptors as bytes, so nothing says when the last
/// descriptor naming an entry is gone: such entries were kept for the run.
/// The title writes some 14,000 constant buffer views a frame,
/// each at the address its constants have that frame: 2,450,139 entries
/// after four minutes of play, 1,047 MB with the index, and 11,000 more
/// every second (run 65). So the two kinds that carry an address are not
/// entries any more: their records name them whole ([`constant_words`],
/// [`placed_words`]), and the table holds only what is bounded: views of
/// resource objects (freed with the resource), samplers (as many as there
/// are sampler states), and the shapes of placed views (their descriptions
/// without the address: as many as the title has kinds of textures and
/// buffers, however often it moves them).
/// `VICTORY_VIEW_INLINE=0`: every view is an entry, as before.
struct Views {
    /// Each entry's view and generation.
    list: Vec<(View, u32)>,
    index: std::collections::BTreeMap<View, u32>,
    /// Entries naming each resource.
    by_resource: std::collections::BTreeMap<usize, Vec<u32>>,
    free: Vec<u32>,
    /// The shapes of views of placed memory, and where each is.
    shapes: Vec<Shape>,
    shape_index: std::collections::BTreeMap<Shape, u32>,
}

/// Read far more often than written: every slot a draw reads through a
/// table is looked up here, on several recording threads at once in the
/// world. Readers share it; only a view not seen before (a new table entry
/// or shape) and a released resource take it alone.
static VIEWS: std::sync::RwLock<Views> = std::sync::RwLock::new(Views {
    list: Vec::new(),
    index: std::collections::BTreeMap::new(),
    by_resource: std::collections::BTreeMap::new(),
    free: Vec::new(),
    shapes: Vec::new(),
    shape_index: std::collections::BTreeMap::new(),
});
const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// A record is the tag and two words, `i` and `generation` (the host keeps
/// them as one 64-bit key per slot). The top two bits of `generation` say
/// what the other 62 bits are: 0, entry `i` of the table at that
/// generation; [`CONSTANT`], a constant buffer view, whole; [`PLACED`], a
/// view of placed memory: its address and the number of its shape.
const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits (and above 0).
const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
const CONSTANT: u32 = 1;
const PLACED: u32 = 2;
/// Bits of a constant buffer view's address in its record: any address a
/// program can have. The 15 bits above them are its size.
const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's address in its record: placed memory is title
/// memory, which lies below 1 TiB. The 22 bits above them number its shape.
const PLACED_ADDRESS_BITS: u32 = 40;
const SHAPES: usize = 1 << (62 - PLACED_ADDRESS_BITS);

/// A view of placed memory without its address: whether it is unordered
/// access, the resource description, and the view's words but the two that
/// hold the address (10 and 11).
type Shape = (bool, [u32; 14], [u32; 14]);

/// Whether constant buffer views and views of placed memory are named whole
/// in their records ([`Views`]). On by default; `VICTORY_VIEW_INLINE=0`
/// makes every view a table entry, as before.
fn inline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_INLINE").is_none_or(|v| v != "0"))
}

/// Views named whole in their records since the start: constant buffer
/// views, views of placed memory (for the memory line).
static NAMED_WHOLE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The two record words of the 62 bits `payload` of kind `kind`.
fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

/// The 62 bits two record words carry beside their kind.
fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & GENERATIONS) << 32 | u64::from(i)
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` if they cannot: an address past 47 bits, or a
/// size of 16 KiB or more that is no multiple of 256 or reaches 4 MiB (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes). Such a
/// view is a table entry.
fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(CONSTANT, code << CONSTANT_ADDRESS_BITS | address))
}

/// The constant buffer view [`constant_words`] named.
fn constant_of(i: u32, generation: u32) -> View {
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
    View::Constant(payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// A placed view's shape and its address.
fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    (
        (unordered, *resource, rest),
        u64::from(desc[10]) | u64::from(desc[11]) << 32,
    )
}

/// The record words that name the view of placed memory at `address` with
/// shape number `shape`.
fn placed_words(shape: u32, address: u64) -> [u32; 2] {
    kind_words(PLACED, u64::from(shape) << PLACED_ADDRESS_BITS | address)
}

impl Views {
    /// The number of `shape`, a new one if it is not there yet; `None` when
    /// the shapes are full (the view is then a table entry).
    fn shape(&mut self, shape: Shape) -> Option<u32> {
        if let Some(&at) = self.shape_index.get(&shape) {
            return Some(at);
        }
        if self.shapes.len() >= SHAPES {
            return None;
        }
        let at = self.shapes.len() as u32;
        self.shapes.push(shape);
        self.shape_index.insert(shape, at);
        Some(at)
    }

    /// The view of placed memory [`placed_words`] named.
    fn placed_of(&self, i: u32, generation: u32) -> Option<View> {
        let payload = payload(i, generation);
        let address = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
        let &(unordered, resource, rest) = self.shapes.get((payload >> PLACED_ADDRESS_BITS) as usize)?;
        let mut desc = [0u32; 16];
        desc[..10].copy_from_slice(&rest[..10]);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        desc[12..].copy_from_slice(&rest[10..]);
        Some(View::Placed(unordered, resource, desc))
    }

    /// The record words of `view` as a table entry, if it has one.
    fn entry_of(&self, view: &View) -> Option<[u32; 2]> {
        let &i = self.index.get(view)?;
        Some([i, self.list[i as usize].1])
    }

    /// The record words of `view` as a table entry: its entry (a new or a
    /// freed one if the view is not there yet) and that entry's generation.
    fn entry(&mut self, view: View) -> [u32; 2] {
        let i = match self.index.get(&view) {
            Some(&i) => i,
            None => {
                let i = match self.free.pop() {
                    Some(i) => {
                        self.list[i as usize].0 = view.clone();
                        i
                    }
                    None => {
                        self.list.push((view.clone(), 1));
                        self.list.len() as u32 - 1
                    }
                };
                for r in view.resources().into_iter().filter(|&r| r != 0) {
                    self.by_resource.entry(r).or_default().push(i);
                }
                self.index.insert(view, i);
                i
            }
        };
        [i, self.list[i as usize].1]
    }
}

/// The two words that name `view` in a record: the view itself where its
/// kind allows ([`Views`]), else its table entry.
fn words_for(view: View) -> [u32; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    if inline() {
        match &view {
            View::Constant(address, size) => {
                if let Some(words) = constant_words(*address, *size) {
                    NAMED_WHOLE[0].fetch_add(1, Relaxed);
                    return words;
                }
            }
            View::Placed(unordered, resource, desc) => {
                let (shape, address) = shape_of(*unordered, resource, desc);
                if address >> PLACED_ADDRESS_BITS == 0 {
                    // Nearly every placed view has a shape seen before.
                    let known = views_read().shape_index.get(&shape).copied();
                    let shape = known.or_else(|| views_write().shape(shape));
                    if let Some(shape) = shape {
                        NAMED_WHOLE[1].fetch_add(1, Relaxed);
                        return placed_words(shape, address);
                    }
                }
            }
            _ => {}
        }
    }
    // A view written before keeps its entry and generation.
    if let Some(words) = views_read().entry_of(&view) {
        return words;
    }
    views_write().entry(view)
}

fn views_read() -> std::sync::RwLockReadGuard<'static, Views> {
    VIEWS.read().unwrap_or_else(|e| e.into_inner())
}

fn views_write() -> std::sync::RwLockWriteGuard<'static, Views> {
    VIEWS.write().unwrap_or_else(|e| e.into_inner())
}

/// For the memory line: the distinct views kept ([`Views`]), those of them
/// free for reuse, and the bytes the table and its index hold for them (an
/// estimate: an entry of the table, and one of the index with its share of
/// a tree node; the shapes likewise); then the entries that are constant
/// buffer views and views of placed memory (those that did not fit a
/// record, or all of them with `VICTORY_VIEW_INLINE=0`), the shapes of
/// placed views kept, and the views named whole in their records since the
/// start: constant buffer views, views of placed memory.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn views_kept() -> [u64; 8] {
    use std::sync::atomic::Ordering::Relaxed;
    let views = views_read();
    let each = size_of::<(View, u32)>() as u64;
    let shape = size_of::<Shape>() as u64;
    let (mut constants, mut placed) = (0, 0);
    for (view, _) in &views.list {
        match view {
            View::Constant(..) => constants += 1,
            View::Placed(..) => placed += 1,
            _ => {}
        }
    }
    [
        views.list.len() as u64,
        views.free.len() as u64,
        views.list.capacity() as u64 * each
            + views.index.len() as u64 * each * 3 / 2
            + views.shapes.capacity() as u64 * shape
            + views.shape_index.len() as u64 * shape * 3 / 2,
        constants,
        placed,
        views.shapes.len() as u64,
        NAMED_WHOLE[0].load(Relaxed),
        NAMED_WHOLE[1].load(Relaxed),
    ]
}

impl View {
    /// The resource objects the view names.
    fn resources(&self) -> [usize; 2] {
        match *self {
            View::Shader(r, _) => [r, 0],
            View::Unordered(r, counter, _) => [r, counter],
            _ => [0, 0],
        }
    }

    /// The texture object the view is of, if that texture has no host copy
    /// yet (`crate::resource::host_waits`): a slot written with such a
    /// view is left null until the texture is first used.
    #[cfg(windows)]
    fn waiting_texture(&self) -> Option<usize> {
        match *self {
            View::Shader(r, _) | View::Unordered(r, _, _)
                if crate::resource::host_waits(r as This) =>
            {
                Some(r)
            }
            _ => None,
        }
    }
}

/// Title slots (their handles) written with a view of a texture object
/// that had no host copy then, by texture. A title texture gets its host
/// copy on first use (`resource.rs` `Hosted`), and the title
/// writes each texture's views into its view heap when it creates the
/// texture: making those host slots would make every host copy at once.
/// They are made when the texture is: translated shaders index the heap
/// directly, so a slot is not always made again by the draw that reads it.
#[cfg(windows)]
static WAITING: std::sync::Mutex<std::collections::BTreeMap<usize, Vec<u64>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Textures given their host copy since [`make_waiting`] last ran.
#[cfg(windows)]
static MADE_LATE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Title texture `resource` was given its host copy (called under that
/// texture's own lock: nothing else is locked here).
#[cfg(windows)]
pub(crate) fn texture_made(resource: usize) {
    MADE_LATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(resource);
}

/// The slot at `handle` was written with a view of texture `resource`,
/// which has no host copy: it waits for one.
#[cfg(windows)]
fn wait_for(resource: usize, handle: u64) {
    /// A texture with more slots waiting than this is in use for all we
    /// know (its views are being copied about): its host copy is made.
    const MOST: usize = 64;
    let many = {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        let slots = waiting.entry(resource).or_default();
        if !slots.contains(&handle) {
            slots.push(handle);
        }
        slots.len() > MOST
    };
    if many {
        // Makes it, and notes it made.
        let _ = crate::resource::host_copy(resource as This);
    } else if !crate::resource::host_waits(resource as This) {
        // Made by another thread since the slot was looked at: that making
        // may have been taken by `make_waiting` before this slot was noted.
        texture_made(resource);
    }
}

/// Makes the host slots that waited for a texture's host copy, for the
/// textures made since the last call. Called before a submission runs, by
/// the thread that submits: a slot is read when a list runs.
#[cfg(windows)]
pub(crate) fn make_waiting() {
    let made = std::mem::take(&mut *MADE_LATE.lock().unwrap_or_else(|e| e.into_inner()));
    for resource in made {
        let handles = WAITING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&resource);
        for handle in handles.into_iter().flatten() {
            // Only if the slot still holds a view of that texture: the
            // title may have written it since (and a view of another
            // texture without a host copy must go on waiting).
            // (Looked up first: the handle is read only while its heap is
            // there.)
            let Some((heap, index)) = shader_slot(handle) else {
                continue;
            };
            let same = match view(handle) {
                Some(View::Shader(r, _) | View::Unordered(r, _, _)) => r == resource,
                _ => false,
            };
            if same && let Some(Some(host)) = heap.host.get() {
                host.mirror(index, handle, true);
            }
        }
    }
}

fn record(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    let [i, generation] = words_for(view);
    // SAFETY: the handle is a descriptor slot, at least 16 bytes.
    unsafe { (handle as *mut [u32; 3]).write_unaligned([VIEW_TAG, i, generation]) };
    #[cfg(windows)]
    mirror(handle);
}

/// How often a released resource took views with it ([`forget`]): while the count is the same, a record that
/// named a view names it still (`crate::draw`'s memo of entries made ready, `VICTORY_READY_ONCE`).
static VIEWS_FORGOTTEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`VIEWS_FORGOTTEN`] now.
pub(crate) fn views_forgotten() -> u64 {
    VIEWS_FORGOTTEN.load(std::sync::atomic::Ordering::Acquire)
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    #[cfg(windows)]
    WAITING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&resource);
    let mut views = views_write();
    let Some(entries) = views.by_resource.remove(&resource) else {
        return;
    };
    // Counted before the entries go, under the lock: who remembers what a record named looks again.
    VIEWS_FORGOTTEN.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    for i in entries {
        let (view, generation) = views.list[i as usize].clone();
        // Entries freed through a view's other resource may hold another
        // view by now.
        if views.index.get(&view) != Some(&i) || !view.resources().contains(&resource) {
            continue;
        }
        views.index.remove(&view);
        // (Below the bits that say a record is no table entry.)
        views.list[i as usize].1 = ((generation + 1) & GENERATIONS).max(1);
        // The view's other resource (a counter) keeps a stale entry, which
        // `forget` of that resource skips.
        views.free.push(i);
        if crate::heap_pass::marked_set() {
            note_forgotten(i);
        }
    }
}

/// With `VICTORY_HEAP_PASS_MARKED` (`crate::heap_pass`): table entries
/// freed since the pass over the heap's buffer views last asked
/// ([`take_forgotten`]): records that name them read nothing now, though no
/// slot was written. Kept only once a pass has asked.
static FORGOTTEN: std::sync::Mutex<(bool, bool, Vec<u32>)> = std::sync::Mutex::new((false, false, Vec::new()));

/// More entries than this between two asks: the list is dropped, and the
/// next ask is told it does not know.
const FORGOTTEN_MOST: usize = 1 << 20;

fn note_forgotten(i: u32) {
    let mut forgotten = FORGOTTEN.lock().unwrap_or_else(|e| e.into_inner());
    let (asked, overflowed, list) = &mut *forgotten;
    if !*asked || *overflowed {
        return;
    }
    if list.len() >= FORGOTTEN_MOST {
        *overflowed = true;
        *list = Vec::new();
        return;
    }
    list.push(i);
}

/// The table entries freed since the last call (in any order, maybe
/// twice); `None` on the first call and when too many were to be kept.
pub(crate) fn take_forgotten() -> Option<Vec<u32>> {
    let mut forgotten = FORGOTTEN.lock().unwrap_or_else(|e| e.into_inner());
    let (asked, overflowed, list) = &mut *forgotten;
    let known = *asked && !*overflowed;
    *asked = true;
    *overflowed = false;
    let list = std::mem::take(list);
    known.then_some(list)
}

#[cfg(test)]
thread_local! {
    /// Tests: the title writing a descriptor slot while a draw reads it ([`write_slot_after_reading`]): the slot,
    /// the readings of it still to come before the write, and the record words written.
    static WRITE_AFTER: std::cell::Cell<Option<(u64, u32, [u32; 3])>> = const { std::cell::Cell::new(None) };
}

/// Tests: the title writes the record words `words` into the slot at `handle` right after the `reading`-th
/// reading of that slot from now on (1: the next one), once. Readings are those of this thread by this module's
/// readers ([`record_at`], [`view`], [`view_and_key`]), by the host heap's mirror
/// (`host::HostHeap::mirror`) and by the fingerprint of a table made afresh (`crate::draw::State::tables`).
#[cfg(test)]
pub(crate) fn write_slot_after_reading(handle: u64, reading: u32, words: [u32; 3]) {
    WRITE_AFTER.set(Some((handle, reading.max(1), words)));
}

/// Tests: whether the write [`write_slot_after_reading`] asked for is still to come (it is called off).
#[cfg(test)]
pub(crate) fn slot_write_pending() -> bool {
    WRITE_AFTER.take().is_some()
}

/// A reader of the slot at `handle` has just read it: in tests the title may write it now
/// ([`write_slot_after_reading`]). Nothing in the game's builds.
#[inline]
pub(crate) fn slot_read(handle: u64) {
    #[cfg(test)]
    if let Some((at, left, words)) = WRITE_AFTER.get()
        && at == handle
    {
        if left > 1 {
            WRITE_AFTER.set(Some((at, left - 1, words)));
        } else {
            WRITE_AFTER.set(None);
            // SAFETY: a descriptor slot of a test's own heap, at least 16 bytes.
            unsafe { (handle as *mut [u32; 3]).write_unaligned(words) };
        }
    }
    #[cfg(not(test))]
    let _ = handle;
}

/// The record at `handle` (a descriptor slot in title memory): its tag and
/// two words, read as they are.
pub(crate) fn record_at(handle: u64) -> [u32; 3] {
    // SAFETY: the handle is a descriptor slot in title memory, at least 16
    // bytes.
    let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    slot_read(handle);
    words
}

/// One reading of a descriptor slot: what says which record it holds (`None` if it is no record of ours) and the
/// view that record names (as [`view`]: `None` if none, or one of a resource the title released), from the same
/// three words. The view is looked up when it is first asked for, once: an entry's view does not change while
/// its generation lives, and a remembered entry found made ready never needs it.
///
/// The title writes slots while draws read them (ck39e counted 461,036 slots written between two looks in five
/// minutes). `crate::draw`'s memo of entries made ready (`VICTORY_READY_ONCE`) files what it made ready for a view
/// under the record that names it, so it takes both from one reading: read apart, the work for one view was
/// filed under the record the slot held a moment later (the game's check, ck39 and ck39e: "8, a step queued" on
/// buffer views at ring positions, "12" on the null view).
#[derive(Clone, Debug, Default)]
pub(crate) struct Slot {
    /// The three words as read.
    words: [u32; 3],
    /// The view they name, once asked for.
    view: std::cell::OnceCell<Option<View>>,
}

impl Slot {
    /// The slot at `handle`, read once.
    pub(crate) fn read(handle: u64) -> Slot {
        if handle == 0 {
            return Slot::default();
        }
        Slot::of(record_at(handle))
    }

    /// The slot whose three words were read as `words` ([`record_at`]).
    pub(crate) fn of(words: [u32; 3]) -> Slot {
        Slot {
            words,
            view: std::cell::OnceCell::new(),
        }
    }

    /// A view no record names here: made ready, never remembered.
    pub(crate) fn unnamed(view: View) -> Slot {
        Slot {
            words: [0; 3],
            view: std::cell::OnceCell::from(Some(view)),
        }
    }

    /// What says which record the slot held (the key a host slot is made from, `host::HostHeap::made_from`), if
    /// it is a record of ours.
    pub(crate) fn record(&self) -> Option<u64> {
        let [tag, i, generation] = self.words;
        (tag == VIEW_TAG).then_some(u64::from(generation) << 32 | u64::from(i))
    }

    /// The view that record names.
    pub(crate) fn view(&self) -> Option<&View> {
        self.view
            .get_or_init(|| {
                let [tag, i, generation] = self.words;
                if tag == VIEW_TAG { view_at(i, generation) } else { None }
            })
            .as_ref()
    }

    /// [`Slot::view`], taken out.
    pub(crate) fn into_view(self) -> Option<View> {
        self.view();
        self.view.into_inner().flatten()
    }
}

/// The view table entry a record names, if it names one (not a view named
/// whole in its record, not a record of no view).
pub(crate) fn record_entry(record: [u32; 3]) -> Option<u32> {
    let [tag, i, generation] = record;
    (tag == VIEW_TAG && generation >> KIND_SHIFT == 0).then_some(i)
}

/// The view the record words `i` and `generation` name: the one they hold
/// whole, or the view of entry `i` if `generation` is still its own.
fn view_at(i: u32, generation: u32) -> Option<View> {
    match generation >> KIND_SHIFT {
        0 => {
            let views = views_read();
            let (view, current) = views.list.get(i as usize)?;
            (*current == generation).then(|| view.clone())
        }
        CONSTANT => Some(constant_of(i, generation)),
        PLACED => views_read().placed_of(i, generation),
        _ => None,
    }
}

/// The view recorded at `handle`, if one is (and its resource is alive).
pub(crate) fn view(handle: u64) -> Option<View> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    slot_read(handle);
    if tag != VIEW_TAG {
        return None;
    }
    view_at(i, generation)
}

/// The view recorded at `handle`, and what says which record that is
/// (`host::HostHeap::publish`).
#[cfg(windows)]
pub(crate) fn view_and_key(handle: u64) -> Option<(View, u64)> {
    if handle == 0 {
        return None;
    }
    // SAFETY: as in `view`.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    slot_read(handle);
    if tag != VIEW_TAG {
        return None;
    }
    Some((view_at(i, generation)?, u64::from(generation) << 32 | u64::from(i)))
}

/// A description of `N` words, if the title passes one.
fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// Device method.
pub(crate) extern "system" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    if let Some([lo, hi, size, _]) = words(desc) {
        let address = u64::from(lo) | u64::from(hi) << 32;
        record(handle, View::Constant(address, size));
    }
}

/// Device method.
pub(crate) extern "system" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    record(handle, View::Shader(resource as usize, words(desc)));
}

/// Device method.
pub(crate) extern "system" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let view = View::Unordered(resource as usize, counter as usize, words(desc));
    record(handle, view);
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "system" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        record(handle, View::Placed(false, resource, desc));
    }
}

pub(crate) extern "system" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        record(handle, View::Placed(true, resource, desc));
    }
}

/// Device method.
pub(crate) extern "system" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "system" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "system" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    let step = u64::from(increment(kind).unwrap_or(0));
    let len = u64::from(count) * step;
    if dst != 0 && src != 0 {
        // SAFETY: both ranges are descriptor slots the title owns.
        unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len as usize) };
        #[cfg(windows)]
        for i in 0..u64::from(count) {
            mirror(dst + i * step);
        }
    }
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let Some(step) = increment(kind) else {
        return;
    };
    // Each range as (start, count); a null size array means one descriptor
    // per range.
    let ranges = |n: u32, starts: *const u64, sizes: *const u32| -> Vec<(u64, u32)> {
        (0..n as usize)
            .map(|i| {
                // SAFETY: the title passes `n` starts and sizes (or null sizes).
                unsafe {
                    (
                        *starts.add(i),
                        if sizes.is_null() { 1 } else { *sizes.add(i) },
                    )
                }
            })
            .collect()
    };
    if dst_starts.is_null() || src_starts.is_null() {
        return;
    }
    let src = ranges(src_ranges, src_starts, src_sizes);
    let mut dst = ranges(dst_ranges, dst_starts, dst_sizes).into_iter();
    let (mut to, mut room) = dst.next().unwrap_or((0, 0));
    for (mut from, mut left) in src {
        while left > 0 {
            while room == 0 {
                let Some(next) = dst.next() else { return };
                (to, room) = next;
            }
            let n = left.min(room);
            copy_simple(std::ptr::null(), n, to, from, kind);
            let bytes = u64::from(n) * u64::from(step);
            (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
        }
    }
}

/// The view recorded at `handle`, if one is.
pub(crate) fn rtv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, RTV_TAG)
}

/// The depth view recorded at `handle`, if one is.
pub(crate) fn dsv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, DSV_TAG)
}

fn tagged_record(handle: u64, tag: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == tag).then_some(record)
}

/// Device method.
pub(crate) extern "system" fn create_heap(
    _: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count.max(1)))
    else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title that passes the plain
    // description has its own stack or data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: a placement is recognised by its size matching the count,
    // since the plain and extended descriptions share the slot and the
    // interface version; find the flag that tells them apart if a title
    // trips over this.
    let placed = placement.address != 0 && placement.size == size;
    tracing::debug!(?desc, placed, "descriptor heap");
    let (start, memory) = if placed {
        (placement.address, None)
    } else {
        match Memory::zeroed(size, 64) {
            Ok(memory) => (memory.address(), Some(memory)),
            Err(hr) => return hr,
        }
    };
    let visible = desc.flags & SHADER_VISIBLE != 0 && matches!(desc.kind, VIEWS_KIND | SAMPLERS);
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        start,
        memory,
        #[cfg(windows)]
        host: std::sync::OnceLock::new(),
        #[cfg(windows)]
        pending: Default::default(),
        #[cfg(windows)]
        written: (placed && visible)
            .then(|| crate::watch::track(start as usize, size as usize, true))
            .flatten(),
    });
    #[cfg(windows)]
    if visible {
        let at = std::ptr::from_ref::<Heap>(&heap) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.push((start, start + size, at));
    }
    #[cfg(not(windows))]
    let _ = visible;
    object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}
/// The same address for the CPU and the GPU start.
extern "system" fn start(this: This) -> u64 {
    heap(this).start
}

/// IUnknown 3, object 4, device child 1, heap 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40
    f[9] = start as *const (); // 0x48 CPU
    f[10] = start as *const (); // 0x50 GPU
    Table(f)
};

/// Tests elsewhere in the crate: trials of a descriptor slot the title writes while a draw reads it, with
/// `VICTORY_READY_ONCE` (`crate::draw`). The game's check found an entry made ready for one view filed under
/// another's record: ck39 and ck39e, "8, a step queued" on placed buffer views at ring positions, and "12" on the
/// null view.
#[cfg(all(test, windows))]
pub(crate) mod write_trials {
    use super::*;
    use victory_shader::{ResourceType, UsedResource};

    /// Where the draw reads the slot: among the title's own slots of its table; in a table made afresh for the
    /// draw (it holds a constant view) and found again in the list; in one made anew (other constants).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Path {
        Own,
        Found,
        Made,
    }

    /// How a trial went.
    #[derive(Debug)]
    pub(crate) struct Trial {
        pub(crate) path: Path,
        /// `VICTORY_READY_ONCE`: 1, or 2 (`check`).
        pub(crate) mode: u8,
        /// After which reading of the slot in the second bind the title wrote it; 0: the bind read it fewer
        /// times, and the slot was written between the second bind and the third.
        pub(crate) reading: u32,
        /// Nothing the memo stands on beside the list changed over the last two binds.
        pub(crate) stable: bool,
        /// The check's differences over the last two binds, by kind (8 to 13).
        pub(crate) differed: [u64; 6],
        /// Why the last "12" of those said there was nothing to remember (3: no host copy and no buffer copy).
        pub(crate) why: u8,
        /// The counts (`crate::draw::ready_tallied`: asked, found made ready, ...) of the second bind, during
        /// which the title wrote the slot, and of the third.
        pub(crate) second: [u64; 8],
        pub(crate) last: [u64; 8],
        /// The list's refreshes at the end: title address, bytes.
        pub(crate) refreshes: Vec<(usize, usize)>,
    }

    /// Every trial, each in a list and a memo of its own: the slot `slot` of the title heap `h` holds the first
    /// view (`first` writes it as the title does), and the table bound in root parameter 1 begins at `table`
    /// (`constants(n)` writes constant view `n` there). The draw's program reads `slot` as `entry`, and in the
    /// fresh tables the constant view too. Binds until what the memo stands on is settled; for the third path
    /// writes the other constants; asks the title to write the record words `next` into the slot right after a
    /// reading of it (each of the first six in turn), binds, writes it then if the bind read it fewer times, and
    /// binds again.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run(
        h: This,
        table: u64,
        slot: u64,
        first: &dyn Fn(),
        next: [u32; 3],
        constants: &dyn Fn(usize),
        entry: UsedResource,
        compute: bool,
    ) -> Vec<Trial> {
        let device = crate::host::host().expect("a host GPU");
        let cbv = UsedResource {
            kind: ResourceType::Cbv,
            table_offset_dwords: 0,
            ..entry
        };
        let mut trials = Vec::new();
        for path in [Path::Own, Path::Found, Path::Made] {
            let entries: Vec<UsedResource> = if path == Path::Own { vec![entry] } else { vec![cbv, entry] };
            for mode in [1u8, 2] {
                for reading in 1..=6u32 {
                    first();
                    constants(0);
                    let list = device.new_list().expect("a host list");
                    crate::draw::TEST_READY_ONCE.set(Some(mode));
                    let mut state = crate::draw::State::default();
                    state.set_heaps(&[h]);
                    state.set_table(compute, 1, table);
                    let bind = |state: &mut crate::draw::State| {
                        state.tables(&list, &entries, &[], &[], compute, &[], &mut Vec::new());
                    };
                    // Settled: the host copies made, the first view made ready in the list.
                    let mut world = crate::draw::ready_world();
                    for _ in 0..8 {
                        bind(&mut state);
                        let now = crate::draw::ready_world();
                        if now == world {
                            break;
                        }
                        world = now;
                    }
                    if path == Path::Made {
                        constants(1);
                    }
                    let (world, differed) = (crate::draw::ready_world(), crate::draw::ready_differed());
                    crate::draw::ready_why_taken();
                    write_slot_after_reading(slot, reading, next);
                    let started = crate::draw::ready_tallied();
                    bind(&mut state);
                    let second = crate::draw::ready_tallied();
                    let fired = !slot_write_pending();
                    if !fired {
                        // SAFETY: a slot of the test's heap.
                        unsafe { (slot as *mut [u32; 3]).write_unaligned(next) };
                    }
                    let before = crate::draw::ready_tallied();
                    bind(&mut state);
                    let after = crate::draw::ready_tallied();
                    let now = crate::draw::ready_differed();
                    trials.push(Trial {
                        path,
                        mode,
                        reading: if fired { reading } else { 0 },
                        stable: crate::draw::ready_world() == world,
                        differed: std::array::from_fn(|i| now[i] - differed[i]),
                        why: crate::draw::ready_why_taken(),
                        second: std::array::from_fn(|i| second[i] - started[i]),
                        last: std::array::from_fn(|i| after[i] - before[i]),
                        refreshes: list.refreshes(),
                    });
                    crate::draw::TEST_READY_ONCE.set(None);
                    drop(state);
                }
            }
        }
        trials
    }
}

/// Tests elsewhere in the crate: a shader-visible view heap of `count` slots that allocates its own memory
/// (released through its method 0x10).
#[cfg(all(test, windows))]
pub(crate) fn test_view_heap(count: u32) -> This {
    #[repr(C)]
    struct Extended(HeapDesc, Placement);
    let extended = Extended(
        HeapDesc {
            kind: VIEWS_KIND,
            count,
            flags: SHADER_VISIBLE,
            nodes: 1,
        },
        Placement { address: 0, size: 0 },
    );
    let mut h: This = std::ptr::null();
    assert_eq!(create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], &mut h), crate::object::S_OK);
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{S_OK, slot};

    /// What newer titles pass; tests use it throughout, so that reading the
    /// placement stays inside the value.
    #[repr(C)]
    struct Extended(HeapDesc, Placement);

    fn create(desc: HeapDesc, placement: Placement, out: &mut This) -> HRESULT {
        let extended = Extended(desc, placement);
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
    }

    #[cfg(windows)]
    #[test]
    fn raw_heap_sync_stops_before_dynamic_host_slots() {
        let start = 0x1000usize;
        let step = 32;
        let capped = 5;
        assert_eq!(
            changed_slots(
                start + 3 * step + 4,
                start + 4 * step + 8,
                start,
                step as u64,
                capped
            ),
            3..5
        );
        assert_eq!(
            changed_slots(
                start + 6 * step,
                start + 9 * step,
                start,
                step as u64,
                capped
            ),
            5..5
        );
    }

    /// A released view heap takes its run of title-memory views with it
    /// (`memory::forget_heap`): a heap made later at the same address starts
    /// its own run. (Fork pull request #589's test, on our helpers.)
    #[cfg(windows)]
    #[test]
    fn a_released_view_heap_forgets_its_title_memory_run() {
        let Some(device) = crate::host::host() else {
            return; // no host GPU
        };
        let list = device.new_list().expect("a host list");
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, none, &mut h), S_OK);
        let host_heap = heap(h).host().expect("a host view heap");
        let key = std::ptr::from_ref(host_heap) as usize;
        assert!(crate::memory::ready(&list, host_heap, &[], &[], false).is_some());
        assert!(crate::memory::has_run(key), "the heap's run is kept while it lives");
        assert_eq!(object::release_boxed::<Heap>(h), 0);
        assert!(!crate::memory::has_run(key), "a released heap's run is forgotten");
    }

    /// A table made afresh for a draw holds the descriptors its shader
    /// moves halves through (`HostShader::half_views`), also past the range
    /// starts its used-resource entries give: with one entry for a range
    /// from dword 0 and a 16-bit float buffer view at dword 8, the table
    /// takes two dynamic slots, so the next allocation does not land on the
    /// view's. (The case avt0m4t48 found in review on #927.)
    #[cfg(windows)]
    #[test]
    fn a_fresh_table_holds_the_half_views_past_its_range_starts() {
        use victory_shader::{ResourceType, RootType, UsedResource};
        let Some(device) = crate::host::host() else {
            return; // no host GPU
        };
        let list = device.new_list().expect("a host list");
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 2,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, none, &mut h), S_OK);
        let title = heap(h);
        let host_heap = title.host().expect("a host view heap");
        let (first, second) = (title.handle(0).unwrap(), title.handle(1).unwrap());
        // An R16G16B16A16_FLOAT buffer view of memory in the second slot.
        let memory = [0u64; 64];
        let address = memory.as_ptr() as u64;
        let resource = [1, 0, 0, 0, 512, 0, 1, 0x1_0001, 0, 1, 0, 1, 0, 0];
        let mut words = [0u32; 16];
        words[..10].copy_from_slice(&[10, 1, 5768, 0, 0, 0, 64, 0, 0, 0]);
        words[10] = address as u32;
        words[11] = (address >> 32) as u32;
        create_placed_srv(std::ptr::null(), &resource, &words, second);
        assert!(view(second).as_ref().and_then(host::half_view).is_some());
        let mut state = crate::draw::State::default();
        state.set_heaps(&[h]);
        state.set_table(true, 1, first);
        let range = UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 8,
            dwords: 4,
            user_data: 4,
            slot: 1,
        };
        let made = state.tables(&list, &[range], &[], &[(1, 8)], true, &[], &mut Vec::new());
        let [(1, offset)] = made[..] else {
            panic!("one fresh table for root parameter 1, not {made:?}");
        };
        assert_ne!(offset, u32::MAX, "the table found no dynamic slots");
        let next = host_heap.dynamic(1).expect("a dynamic slot");
        host_heap.release(host_heap.id(), next, 1);
        drop(state);
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        assert_eq!(
            next,
            offset / 32 + 2,
            "the next allocation took the table's second slot"
        );
    }

    #[test]
    fn heaps_hold_count_descriptors_from_their_start() {
        let null = std::ptr::null();
        let desc = HeapDesc {
            kind: 0,
            count: 1000,
            flags: 1,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = null;
        assert_eq!(create(desc, none, &mut h), S_OK);
        let cpu = slot::<extern "system" fn(This) -> u64>(h, 0x48)(h);
        assert_eq!(cpu % 64, 0);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), cpu);
        assert_eq!(increment_size(null, 0), 32);
        // SAFETY: the heap holds 1000 descriptors of 32 bytes.
        unsafe { (cpu as *mut u8).add(999 * 32 + 31).write(1) };
        assert_eq!(increment_size(null, 9), 0);
        let bad = HeapDesc { kind: 9, ..desc };
        assert_eq!(create(bad, none, &mut h), E_INVALIDARG);
    }

    /// A descriptor copied into a placed heap as bytes is mirrored before
    /// the next submission, even though no descriptor method saw the copy.
    #[cfg(windows)]
    #[test]
    fn records_copied_as_bytes_are_made_at_the_next_sync() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address: memory as u64,
            size: 64 * 16,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if let Some(host) = heap(h).host() {
            let mut elsewhere = [0u64; 2];
            let source = elsewhere.as_mut_ptr() as u64;
            let sampler = [21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0];
            create_sampler(std::ptr::null(), &sampler, source);
            // SAFETY: the heap slot and source both hold 16 descriptor bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source as *const u8,
                    memory.cast::<u8>().add(5 * 16),
                    16,
                )
            };
            assert!(!host.made(5));
            sync_heaps();
            assert!(host.made(5));
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    /// With `VICTORY_HEAP_SYNC_RING=1` the pass does not read a changed page every block of which is the ring of
    /// per-draw tables, and what it makes of the heap's records is what it makes without the switch: a record
    /// copied into a slot of its own is made, one copied into the ring is left to its draws either way.
    #[cfg(windows)]
    #[test]
    fn a_changed_page_of_the_ring_is_not_read_and_the_rest_is_made_as_ever() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        // Two pages of 2,048 slots: the first of slots of their own, the second the ring.
        const SLOTS: u32 = 2 * (crate::watch::PAGE / 32) as u32;
        let _one = host::sync_ring_tests::LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let null = std::ptr::null();
        let mut record = [0u64; 4];
        create_srv(null, null, std::ptr::null(), record.as_mut_ptr() as u64);
        // What the pass makes of slot `own` and of slot `ringed`, and the pages it did not read, by the switch.
        let run = |mode: u8| -> Option<([bool; 2], u64)> {
            host::TEST_SYNC_RING.set(Some(mode));
            // SAFETY: fresh memory of the test's own, watched for writes.
            let memory = unsafe { VirtualAlloc(std::ptr::null(), 2 * crate::watch::PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) };
            assert!(!memory.is_null());
            let desc = HeapDesc { kind: VIEWS_KIND, count: SLOTS, flags: SHADER_VISIBLE, nodes: 1 };
            let placement = Placement { address: memory as u64, size: u64::from(SLOTS) * 32 };
            let mut h: This = std::ptr::null();
            assert_eq!(create(desc, placement, &mut h), S_OK);
            let out = heap(h).host().map(|host| {
                let (own, ringed) = (5u32, SLOTS / 2 + 100);
                // Tables made of late in three quarters of every block of the second page.
                for block in SLOTS / 2 / 64..SLOTS / 64 {
                    for i in 0..48 {
                        host.texture_slot_tabled(block * 64 + i, false);
                    }
                }
                for index in [own, ringed] {
                    // SAFETY: a slot of the heap's memory; the record is 32 bytes.
                    unsafe { std::ptr::copy_nonoverlapping(record.as_ptr().cast::<u8>(), memory.cast::<u8>().add(index as usize * 32), 32) };
                }
                let before = host::SYNC_RING[0].load(Relaxed);
                sync_heaps();
                ([host.made(own), host.made(ringed)], host::SYNC_RING[0].load(Relaxed) - before)
            });
            slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
            // SAFETY: this allocation belongs to the test.
            unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
            host::TEST_SYNC_RING.set(None);
            out
        };
        let (Some(without), Some(with), Some(check)) = (run(0), run(1), run(2)) else {
            return; // no host GPU
        };
        assert_eq!(without, ([true, false], 0));
        assert_eq!(with, ([true, false], 1), "the ring's page is not read; the same slots are made");
        assert_eq!(check, ([true, false], 1), "check reads it, and counts it as one the switch would not");
    }

    #[test]
    fn views_survive_copies() {
        let null = std::ptr::null();
        let mut heap = vec![0u64; 4 * 8]; // four 32-byte slots
        let at = |i: usize| heap.as_ptr() as u64 + 32 * i as u64;
        let (s0, s1, s2, s3) = (at(0), at(1), at(2), at(3));
        create_cbv(null, &[0x1000, 1, 256, 0], s0);
        assert_eq!(view(s0), Some(View::Constant(0x1_0000_1000, 256)));
        create_srv(null, null, std::ptr::null(), s1);
        assert_eq!(view(s1), Some(View::Shader(0, None)));
        // The same view twice is one entry.
        create_srv(null, null, std::ptr::null(), s2);
        // SAFETY: both slots are in `heap`.
        assert_eq!(unsafe { *(s1 as *const [u32; 3]) }, unsafe {
            *(s2 as *const [u32; 3])
        });
        // Two ranges of one into one range of two.
        let (dst, dst_n, src, src_n) = ([s2], [2u32], [s0, s1], [1u32, 1]);
        copy(
            null,
            1,
            dst.as_ptr(),
            dst_n.as_ptr(),
            2,
            src.as_ptr(),
            src_n.as_ptr(),
            0,
        );
        assert_eq!(view(s2), view(s0));
        assert_eq!(view(s3), view(s1));
        assert_eq!(view(at(0) + 8), None);
        heap[0] = 0;
    }

    /// Constant buffer views are named whole in their records: any address
    /// a program can have, any size below 16 KiB, multiples of 256 bytes
    /// up to 4 MiB; what does not fit says so.
    #[test]
    fn constant_views_fit_their_records() {
        let top = (1u64 << CONSTANT_ADDRESS_BITS) - 1;
        for address in [0u64, 0x100, 0x2602_0000, 0xd_6b60_0000, 0x7ffd_a34f_0000, top] {
            for size in [0u32, 1, 255, 256, 4000, (1 << 14) - 1, 1 << 14, 65536, (1 << 22) - 256] {
                let [i, generation] = constant_words(address, size).expect("fits");
                assert_eq!(generation >> KIND_SHIFT, CONSTANT);
                assert_eq!(view_at(i, generation), Some(View::Constant(address, size)), "{address:#x} {size}");
            }
        }
        assert_eq!(constant_words(top + 1, 256), None, "an address past 47 bits");
        assert_eq!(constant_words(0x1000, (1 << 14) + 1), None, "16 KiB or more, no multiple of 256");
        assert_eq!(constant_words(0x1000, 1 << 22), None, "4 MiB");
        // Different views never share their words.
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1000, 512));
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1100, 256));
        assert_ne!(constant_words(0x1000, 1 << 14), constant_words(0x1000, 64));
    }

    /// The leak of run 65: a title that writes constant buffer views and
    /// views of placed memory at ever new addresses adds nothing to the
    /// table; one shape stands for all the placed views alike.
    #[test]
    fn views_at_new_addresses_add_no_entries() {
        if !inline() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        // A resource description and a view no other test uses.
        let resource: [u32; 14] = std::array::from_fn(|k| 0x5ee0_0000 + k as u32);
        let mut desc: [u32; 16] = std::array::from_fn(|k| 0x7a70_0000 + k as u32);
        let mine = |v: &View| match v {
            View::Constant(address, _) => (0x6_0000_0000..0x6_1000_0000).contains(address),
            View::Placed(_, r, _) => *r == resource,
            _ => false,
        };
        let entries = || VIEWS.read().unwrap().list.iter().filter(|(v, _)| mine(v)).count();
        let shapes = || VIEWS.read().unwrap().shapes.iter().filter(|s| s.1 == resource).count();
        for n in 0..20_000u64 {
            let address = 0x6_0000_0000 + n * 0x100;
            create_cbv(null, &[address as u32, (address >> 32) as u32, 512, 0], at);
            assert_eq!(view(at), Some(View::Constant(address, 512)));
            let placed = 0xd_4940_0000 + n * 0x1_0000;
            (desc[10], desc[11]) = (placed as u32, (placed >> 32) as u32);
            create_placed_srv(null, &resource, &desc, at);
            assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        }
        assert_eq!(entries(), 0, "no table entries");
        assert_eq!(shapes(), 1, "one shape for 20,000 placed views");
        // The same shape, unordered: another shape.
        create_placed_uav(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(true, resource, desc)));
        assert_eq!(shapes(), 2);
        // Placed memory past 1 TiB (not title memory) is a table entry.
        (desc[10], desc[11]) = (0, 0x100);
        create_placed_srv(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        assert_eq!(entries(), 1);
        // A record's words are the same for the same view (the host knows
        // a slot's view by them), and differ with the address.
        // SAFETY: both handles are slots of 32 bytes above.
        let words = |handle: u64| unsafe { *(handle as *const [u32; 3]) };
        let other = [0u64; 4];
        create_cbv(null, &[0x40, 6, 512, 0], at);
        create_cbv(null, &[0x40, 6, 512, 0], other.as_ptr() as u64);
        assert_eq!(words(at), words(other.as_ptr() as u64));
        create_cbv(null, &[0x140, 6, 512, 0], other.as_ptr() as u64);
        assert_ne!(words(at), words(other.as_ptr() as u64));
    }

    /// A released resource's views go stale; the same view of a new
    /// resource at the same address is a new record.
    #[test]
    fn views_die_with_their_resource() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let (a, b) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32);
        let resource = 0x7777_0000usize as This;
        create_srv(null, resource, std::ptr::null(), a);
        assert_eq!(view(a), Some(View::Shader(0x7777_0000, None)));
        forget(0x7777_0000);
        assert_eq!(view(a), None, "stale after release");
        create_srv(null, resource, std::ptr::null(), b);
        assert_eq!(view(b), Some(View::Shader(0x7777_0000, None)));
        // SAFETY: both slots are in `slots`.
        let (old, new) = unsafe { (*(a as *const [u32; 3]), *(b as *const [u32; 3])) };
        assert_ne!(old, new, "a new generation");
    }

    /// The title places its shader-visible heap in its own memory
    /// and checks that the heap starts there.
    #[test]
    fn placed_heaps_start_at_the_title_memory() {
        let mut memory = vec![0u8; 64 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: 0,
            count: 64,
            flags: 1,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        assert_eq!(
            create(
                desc,
                Placement {
                    address,
                    size: 64 * 32
                },
                &mut h
            ),
            S_OK
        );
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), address);
        // A size that does not match the count is not a placement.
        assert_eq!(create(desc, Placement { address, size: 7 }, &mut h), S_OK);
        assert_ne!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
    }

    /// A view heap of four slots whose slot 1 holds a view of 256 bytes of `memory` as 32-bit values: the heap,
    /// its first slot's address (a table's start), and the entry of a program that reads the view through a
    /// table in root parameter 1.
    #[cfg(windows)]
    fn table_of_a_buffer_view(memory: &[u64; 64]) -> (This, u64, victory_shader::UsedResource) {
        use victory_shader::{ResourceType, RootType, UsedResource};
        let h = test_view_heap(4);
        let title = heap(h);
        let (first, second) = (title.handle(0).unwrap(), title.handle(1).unwrap());
        let address = memory.as_ptr() as u64;
        let resource = [1, 0, 0, 0, 512, 0, 1, 0x1_0001, 0, 1, 0, 1, 0, 0];
        let mut words = [0u32; 16];
        // R32_FLOAT, a buffer view of 64 elements.
        words[..10].copy_from_slice(&[41, 1, 5768, 0, 0, 0, 64, 0, 0, 0]);
        words[10] = address as u32;
        words[11] = (address >> 32) as u32;
        create_placed_srv(std::ptr::null(), &resource, &words, second);
        let entry = UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 8,
            lower_bound: 0,
            stride: 8,
            dwords: 4,
            user_data: 4,
            slot: 1,
        };
        (h, first, entry)
    }

    /// Binds until a bind finds what the memo stands on unchanged (the first one makes the buffer's host copy,
    /// which changes the buffer tables and empties the memo at the next).
    #[cfg(windows)]
    fn settled(mut bind: impl FnMut()) {
        let mut world = crate::draw::ready_world();
        for _ in 0..8 {
            bind();
            let now = crate::draw::ready_world();
            if now == world {
                return;
            }
            world = now;
        }
    }

    /// With `VICTORY_READY_ONCE`: an entry of the title's own slots is made ready once a list: the second draw
    /// finds the slot mirrored and the view made readable, until a title copy is recorded in the list, after
    /// which its refresh is queued again, once. (The counts are held only while nothing else in the process
    /// changed what the memo stands on meanwhile; the steps always.)
    #[cfg(windows)]
    #[test]
    fn an_entry_of_the_titles_own_slots_is_made_ready_once_a_list() {
        let Some(device) = crate::host::host() else {
            return; // no host GPU
        };
        let memory = [0u64; 64];
        let (h, first, entry) = table_of_a_buffer_view(&memory);
        let list = device.new_list().expect("a host list");
        crate::draw::TEST_READY_ONCE.set(Some(1));
        let mut state = crate::draw::State::default();
        state.set_heaps(&[h]);
        state.set_table(true, 1, first);
        let bind = |state: &mut crate::draw::State| {
            let world = crate::draw::ready_world();
            let before = crate::draw::ready_tallied();
            let made = state.tables(&list, &[entry], &[], &[], true, &[], &mut Vec::new());
            assert!(made.is_empty(), "no table is made afresh for a table without constants");
            let after = crate::draw::ready_tallied();
            let counts: [u64; 8] = std::array::from_fn(|i| after[i] - before[i]);
            (counts, crate::draw::ready_world() == world)
        };
        settled(|| {
            bind(&mut state);
        });
        let steps = list.steps();
        assert!(steps >= 1, "the buffer's refresh is queued");
        // The same draw again: the slot found mirrored, the entry found made ready.
        let (counts, stable) = bind(&mut state);
        assert_eq!(list.steps(), steps);
        if stable {
            assert_eq!(counts, [1, 1, 0, 0, 0, 1, 1, 0], "asked, found; the slot asked, found");
        }
        // A title copy recorded in the list: what was refreshed before it is refreshed again.
        let (from, mut to) = ([0u8; 16], [0u8; 16]);
        list.defer_copy(to.as_mut_ptr(), from.as_ptr(), 16);
        let (counts, stable) = bind(&mut state);
        assert_eq!(list.steps(), steps + 2, "the copy, and the refresh after it");
        if stable {
            assert_eq!(counts, [1, 0, 0, 1, 0, 1, 1, 0], "from before a change of the list; the slot stands");
        }
        let (counts, stable) = bind(&mut state);
        assert_eq!(list.steps(), steps + 2);
        if stable {
            assert_eq!(counts, [1, 1, 0, 0, 0, 1, 1, 0]);
        }
        // Without the switch nothing is asked of the memo, and the list drops the repeat itself.
        crate::draw::TEST_READY_ONCE.set(Some(0));
        let (counts, _) = bind(&mut state);
        assert_eq!(list.steps(), steps + 2);
        assert_eq!(counts, [0; 8]);
        crate::draw::TEST_READY_ONCE.set(None);
        drop(state);
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
    }

    /// `VICTORY_READY_ONCE=check` makes every entry ready whole and holds a remembered one against it: nothing
    /// is counted while the list's counts tell of every change, and a refresh the list forgot without telling
    /// (what the check is there to find) is counted as a step a remembered entry queued.
    #[cfg(windows)]
    #[test]
    fn the_check_finds_an_entry_remembered_as_ready_that_was_not() {
        let Some(device) = crate::host::host() else {
            return; // no host GPU
        };
        let memory = [0u64; 64];
        let (h, first, entry) = table_of_a_buffer_view(&memory);
        let list = device.new_list().expect("a host list");
        crate::draw::TEST_READY_ONCE.set(Some(2));
        let mut state = crate::draw::State::default();
        state.set_heaps(&[h]);
        state.set_table(true, 1, first);
        let bind = |state: &mut crate::draw::State| {
            let world = crate::draw::ready_world();
            let before = crate::draw::ready_tallied();
            state.tables(&list, &[entry], &[], &[], true, &[], &mut Vec::new());
            let after = crate::draw::ready_tallied();
            (after[1] - before[1], crate::draw::ready_world() == world)
        };
        settled(|| {
            bind(&mut state);
        });
        let steps = list.steps();
        let differed = crate::draw::ready_differed();
        let (found, stable) = bind(&mut state);
        assert_eq!(list.steps(), steps, "made ready whole again: the list drops the repeat");
        if stable {
            assert_eq!(found, 1);
        }
        assert_eq!(crate::draw::ready_differed(), differed, "the whole path changed nothing");
        list.forget_refreshed_quietly();
        let (found, stable) = bind(&mut state);
        assert_eq!(list.steps(), steps + 1, "the refresh is queued again");
        if stable {
            assert_eq!(found, 1, "the memo knew of no change");
            let now = crate::draw::ready_differed();
            assert_eq!(now[0], differed[0] + 1, "a remembered entry queued a step");
            assert_eq!(now[1..], differed[1..]);
        }
        crate::draw::TEST_READY_ONCE.set(None);
        drop(state);
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
    }

    /// The check's "8, a step queued" in the game (ck39 and ck39e, five times each, all placed buffer views at
    /// ring positions, two of one shape 9,728 bytes apart; re-reading the counts at every hit changed nothing):
    /// the title writes the slot a draw reads with the next ring position of a per-frame buffer view while the
    /// draw reads it. Here a placed view of 256 bytes and the same view 128 bytes on, in one host copy, the write
    /// right after each reading of the slot a bind makes, through the title's own slots and through tables made
    /// afresh ([`write_trials`]). Every list refreshes each position's range once, and the check finds nothing.
    /// With the key read apart from the view, the first position's work could be filed under the next one's
    /// record: with `1` the next range went without its refresh in the list, with `check` the remembered
    /// entry's whole path queued it.
    #[cfg(windows)]
    #[test]
    fn a_slot_written_with_the_next_ring_position_during_a_bind_has_that_range_refreshed() {
        use victory_shader::{ResourceType, RootType, UsedResource};
        if crate::host::host().is_none() {
            return; // no host GPU
        }
        // Both positions inside one 4 MiB window of title memory: one host copy.
        let memory = vec![0u64; 8192];
        let base = (memory.as_ptr() as u64).next_multiple_of(4096);
        let start = [base, base + 8192]
            .into_iter()
            .find(|&at| at >> 22 == (at + 1023) >> 22)
            .unwrap();
        let next_at = start + 128;
        let placed = |address: u64, handle: u64| {
            let resource = [1, 0, 0, 0, 512, 0, 1, 0x1_0001, 0, 1, 0, 1, 0, 0];
            let mut words = [0u32; 16];
            // R32_FLOAT, a buffer view of 64 elements.
            words[..10].copy_from_slice(&[41, 1, 5768, 0, 0, 0, 64, 0, 0, 0]);
            (words[10], words[11]) = (address as u32, (address >> 32) as u32);
            create_placed_srv(std::ptr::null(), &resource, &words, handle);
        };
        let h = test_view_heap(4);
        let title = heap(h);
        let slots: [u64; 4] = std::array::from_fn(|k| title.handle(k as u32).unwrap());
        // The next position's record, as the title would write it.
        placed(next_at, slots[2]);
        let next = record_at(slots[2]);
        let constants = [[0u8; 256]; 2];
        let constant = |n: usize| {
            let at = constants[n].as_ptr() as u64;
            create_cbv(std::ptr::null(), &[at as u32, (at >> 32) as u32, 64, 0], slots[0]);
        };
        let entry = UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 8,
            lower_bound: 0,
            stride: 8,
            dwords: 4,
            user_data: 4,
            slot: 1,
        };
        let trials = write_trials::run(h, slots[0], slots[1], &|| placed(start, slots[1]), next, &constant, entry, true);
        let wrong: Vec<String> = trials
            .iter()
            .filter_map(|t| {
                let times = |at: u64| t.refreshes.iter().filter(|r| r.0 as u64 == at).count();
                let ok = t.stable && t.differed == [0; 6] && times(start) == 1 && times(next_at) == 1;
                (!ok).then(|| {
                    format!(
                        "{:?} with {}, written after reading {}: the first range refreshed {} times, the next {}; \
                         differences {:?}; third bind {:?}; stable {}",
                        t.path,
                        t.mode,
                        t.reading,
                        times(start),
                        times(next_at),
                        t.differed,
                        t.last,
                        t.stable
                    )
                })
            })
            .collect();
        assert!(wrong.is_empty(), "{} of {} trials:\n{}", wrong.len(), trials.len(), wrong.join("\n"));
        assert!(
            trials.iter().any(|t| t.second[1] > 0),
            "entries were found made ready in the binds during which the title wrote the slot"
        );
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
    }

    /// With `VICTORY_READY_ONCE`: the entries of a table made afresh (one with a constant view) are made
    /// readable once a list too: the same table bound again is found in the list's memory and its entry is not
    /// looked up; the table with other constants is made anew, and only its constants' fill is queued.
    #[cfg(windows)]
    #[test]
    fn an_entry_of_tables_made_and_found_is_made_ready_once_a_list() {
        use victory_shader::{ResourceType, UsedResource};
        let Some(device) = crate::host::host() else {
            return; // no host GPU
        };
        let memory = [0u64; 64];
        let constants = [[0u8; 256]; 2];
        let (h, first, entry) = table_of_a_buffer_view(&memory);
        let constant = |n: usize| {
            let at = constants[n].as_ptr() as u64;
            create_cbv(std::ptr::null(), &[at as u32, (at >> 32) as u32, 64, 0], first);
        };
        constant(0);
        let entries = [
            UsedResource {
                kind: ResourceType::Cbv,
                table_offset_dwords: 0,
                ..entry
            },
            entry,
        ];
        let list = device.new_list().expect("a host list");
        crate::draw::TEST_READY_ONCE.set(Some(1));
        let mut state = crate::draw::State::default();
        state.set_heaps(&[h]);
        state.set_table(true, 1, first);
        let bind = |state: &mut crate::draw::State| {
            let world = crate::draw::ready_world();
            let before = crate::draw::ready_tallied();
            let made = state.tables(&list, &entries, &[], &[], true, &[], &mut Vec::new());
            assert!(
                matches!(made[..], [(1, offset)] if offset != u32::MAX),
                "one fresh table for root parameter 1, not {made:?}"
            );
            let after = crate::draw::ready_tallied();
            (after[0] - before[0], after[1] - before[1], crate::draw::ready_world() == world)
        };
        settled(|| {
            bind(&mut state);
        });
        let steps = list.steps();
        assert!(steps >= 2, "the constants' fill and the buffer's refresh");
        // The same table: found in the list's memory, its entry known.
        let (asked, found, stable) = bind(&mut state);
        assert_eq!(list.steps(), steps);
        if stable {
            assert_eq!((asked, found), (1, 1));
        }
        // Other constants: the table is made anew, the buffer view in it is known.
        constant(1);
        let (asked, found, stable) = bind(&mut state);
        assert_eq!(list.steps(), steps + 1, "the new constants' fill alone");
        if stable {
            assert_eq!((asked, found), (1, 1));
        }
        crate::draw::TEST_READY_ONCE.set(None);
        drop(state);
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
    }

    /// With `VICTORY_TABLE_NAMED_ONLY`: a new table gets only the slots its program can read (its entries and
    /// what its code's account names). A slot between them that no program reads is left as the dynamic slot
    /// was, and a constant view there is not filled. The table found again by a program that names more gets
    /// those slots then, and one whose account is not known gets the rest. With `check` every slot is made as
    /// without the switch, and the same is counted. No slot a program names is ever lacking.
    #[cfg(windows)]
    #[test]
    fn a_new_table_gets_only_the_slots_its_program_can_read() {
        use crate::table_reads::Reads;
        use victory_shader::{ResourceType, RootType, UsedResource};
        let Some(device) = crate::host::host() else {
            return; // no host GPU
        };
        let memory = [[0u64; 64]; 3];
        let constants = [[0u8; 256]; 2];
        let h = test_view_heap(8);
        let title = heap(h);
        let first = title.handle(0).unwrap();
        // The table: a constant view, a buffer view, a buffer view no entry names, a constant view no entry
        // names, a buffer view.
        let constant = |n: usize, k: u32| {
            let at = constants[n].as_ptr() as u64;
            create_cbv(std::ptr::null(), &[at as u32, (at >> 32) as u32, 64, 0], title.handle(k).unwrap());
        };
        let buffer = |n: usize, k: u32| {
            let address = memory[n].as_ptr() as u64;
            let resource = [1, 0, 0, 0, 512, 0, 1, 0x1_0001, 0, 1, 0, 1, 0, 0];
            let mut words = [0u32; 16];
            words[..10].copy_from_slice(&[41, 1, 5768, 0, 0, 0, 64, 0, 0, 0]);
            words[10] = address as u32;
            words[11] = (address >> 32) as u32;
            create_placed_srv(std::ptr::null(), &resource, &words, title.handle(k).unwrap());
        };
        constant(0, 0);
        buffer(0, 1);
        buffer(1, 2);
        constant(1, 3);
        buffer(2, 4);
        let entry = |kind, k: u32| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: k * 8,
            lower_bound: 0,
            stride: 8,
            dwords: 4,
            user_data: 4,
            slot: 1,
        };
        let entries = [entry(ResourceType::Cbv, 0), entry(ResourceType::Srv, 1), entry(ResourceType::Srv, 4)];
        let bind = |state: &mut crate::draw::State, list, reads: Option<Reads>| {
            crate::draw::test_table_reads(reads.map(std::sync::Arc::new));
            let before = crate::draw::named_tallied();
            let made = state.tables(list, &entries, &[], &[], true, &[], &mut Vec::new());
            crate::draw::test_table_reads(None);
            assert!(
                matches!(made[..], [(1, offset)] if offset != u32::MAX),
                "one fresh table for root parameter 1, not {made:?}"
            );
            let after = crate::draw::named_tallied();
            std::array::from_fn::<u64, 16, _>(|i| after[i] - before[i])
        };
        let state_for = || {
            let mut state = crate::draw::State::default();
            state.set_heaps(&[h]);
            state.set_table(true, 1, first);
            state
        };
        // What the program's code reads of the table: descriptors 0, 1 and 4, its entries'.
        let code = || Some(Reads::of(&[(1, 0), (1, 1), (1, 4)]));
        let lacked = crate::draw::named_lacked();

        // Without the switch: every slot, both constant views filled; nothing is counted.
        crate::table_reads::TEST_MODE.set(Some(0));
        let list = device.new_list().expect("a host list");
        let mut state = state_for();
        assert_eq!(bind(&mut state, &list, code()), [0; 16]);
        let whole = list.steps();
        assert!(whole >= 4, "two fills and two refreshes at least, not {whole}");
        drop(state);

        // With it: slots 2 and 3 are left, and the constant view of slot 3 is not filled.
        crate::table_reads::TEST_MODE.set(Some(1));
        let list = device.new_list().expect("a host list");
        let mut state = state_for();
        let counts = bind(&mut state, &list, code());
        assert_eq!(counts[..6], [1, 1, 0, 0, 5, 2], "one table, by what its program names; 5 slots, 2 left");
        assert_eq!(list.steps(), whole - 1, "one constant view less to fill");
        // The same program again: found, nothing to add.
        let counts = bind(&mut state, &list, code());
        assert_eq!((counts[0], counts[10], counts[11]), (0, 0, 0));
        assert_eq!(list.steps(), whole - 1);
        // A program whose code reads descriptor 2 too: that slot is made now (a view no entry names: made,
        // not made readable).
        let counts = bind(&mut state, &list, Some(Reads::of(&[(1, 0), (1, 1), (1, 2), (1, 4)])));
        assert_eq!((counts[10], counts[11]), (1, 1), "found again by a program that names more: one slot");
        assert_eq!(list.steps(), whole - 1);
        // A program whose account is not known: the rest, the constant view with its fill.
        let counts = bind(&mut state, &list, None);
        assert_eq!((counts[10], counts[11]), (1, 1));
        assert_eq!(list.steps(), whole, "the constant view's fill");
        let counts = bind(&mut state, &list, None);
        assert_eq!((counts[10], counts[11]), (0, 0), "the table has every slot now");
        drop(state);

        // With `check`: every slot is made as without the switch; the same is counted, by kind.
        crate::table_reads::TEST_MODE.set(Some(2));
        let list = device.new_list().expect("a host list");
        let mut state = state_for();
        let counts = bind(&mut state, &list, code());
        assert_eq!(counts[..10], [1, 1, 0, 0, 5, 2, 1, 0, 1, 0], "2 would be left: a constant view and another view");
        assert_eq!((counts[12], counts[13]), (0, 0));
        assert_eq!(list.steps(), whole, "made whole");
        let counts = bind(&mut state, &list, Some(Reads::of(&[(1, 0), (1, 1), (1, 2), (1, 4)])));
        assert_eq!((counts[10], counts[11]), (1, 1), "one slot would be made then");
        assert_eq!(list.steps(), whole);
        drop(state);
        // A program whose code reads descriptor 2 and one past the table's end; and one that reads the table
        // at a computed place, whose table is made whole.
        let list = device.new_list().expect("a host list");
        let mut state = state_for();
        let counts = bind(&mut state, &list, Some(Reads::of(&[(1, 0), (1, 1), (1, 2), (1, 4), (1, 9)])));
        assert_eq!(counts[..10], [1, 1, 0, 0, 5, 1, 1, 0, 0, 0], "only the constant view of slot 3 would be left");
        assert_eq!((counts[12], counts[13]), (1, 1), "one read past the table's end; one the used list does not name");
        drop(state);
        let list = device.new_list().expect("a host list");
        let mut state = state_for();
        let counts = bind(&mut state, &list, Some(Reads::of(&[(1, 0), (1, u32::MAX)])));
        assert_eq!(counts[..6], [1, 0, 1, 0, 5, 0], "read at a computed place: made whole");
        drop(state);

        assert_eq!(crate::draw::named_lacked(), lacked, "no slot a program named was lacking");
        crate::table_reads::TEST_MODE.set(None);
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
    }

    /// With `VICTORY_READY_ONCE`: a remembered entry stands on the buffer tables as they are when it is READ,
    /// not as they were when the call began. Here the first entry of a call is new, and making it makes a window
    /// of title memory: the tables change inside the call. The second entry, remembered from the calls before,
    /// is then made ready whole. Before, the count was looked at once a call and the second entry was found
    /// made ready. (In the game another thread changes the tables inside a call and the same view then finds
    /// another host copy: the check counted five such entries, "a step queued", in four minutes of ck39.)
    #[cfg(windows)]
    #[test]
    fn a_table_change_inside_a_call_ends_what_was_remembered() {
        use victory_shader::UsedResource;
        let Some(device) = crate::host::host() else {
            return; // no host GPU
        };
        let memory = [0u64; 64];
        let (h, first, entry) = table_of_a_buffer_view(&memory);
        // A second view, in slot 2: 64 values at the start of a buffer of 9 MiB elsewhere. The window of such a
        // buffer is three or four cells, which nothing else here asks for: it is made at the view's first use.
        let far = vec![0u8; 16 << 20];
        let address = far.as_ptr() as u64;
        let resource = [1, 0, 0, 0, 9 << 20, 0, 1, 0x1_0001, 0, 1, 0, 1, 0, 0];
        let mut words = [0u32; 16];
        words[..10].copy_from_slice(&[41, 1, 5768, 0, 0, 0, 64, 0, 0, 0]);
        words[10] = address as u32;
        words[11] = (address >> 32) as u32;
        create_placed_srv(std::ptr::null(), &resource, &words, heap(h).handle(2).unwrap());
        let other = UsedResource {
            table_offset_dwords: 16,
            ..entry
        };
        let list = device.new_list().expect("a host list");
        crate::draw::TEST_READY_ONCE.set(Some(1));
        let mut state = crate::draw::State::default();
        state.set_heaps(&[h]);
        state.set_table(true, 1, first);
        let bind = |state: &mut crate::draw::State, entries: &[UsedResource]| {
            let before = crate::draw::ready_tallied();
            state.tables(&list, entries, &[], &[], true, &[], &mut Vec::new());
            let after = crate::draw::ready_tallied();
            std::array::from_fn::<u64, 8, _>(|i| after[i] - before[i])
        };
        // The first view alone, until it is found made ready.
        settled(|| {
            bind(&mut state, &[entry]);
        });
        let quiet = crate::draw::ready_world();
        let counts = bind(&mut state, &[entry]);
        // (Held only while nothing else in the process changed what the memo stands on meanwhile.)
        let remembered = crate::draw::ready_world() == quiet && counts == [1, 1, 0, 0, 0, 1, 1, 0];
        // Both: the new view first. Making it makes its window, inside the call.
        let (steps, tables) = (list.steps(), crate::shadow::tables_count());
        let counts = bind(&mut state, &[other, entry]);
        assert_ne!(crate::shadow::tables_count(), tables, "the new view's window was made inside the call");
        assert_eq!(counts[1], 0, "nothing is found made ready once the tables changed inside the call");
        assert_eq!(list.steps(), steps + 1, "the new view's refresh; the list has the other's already");
        if remembered {
            assert_eq!(counts[..4], [2, 0, 1, 1], "the new entry is first in its list; the other is from before a change");
            assert_eq!(counts[5..7], [2, 0], "both slots asked; neither taken as mirrored and stamped");
        }
        // From the next call on the memo stands on the tables as they now are.
        let steps = list.steps();
        settled(|| {
            bind(&mut state, &[other, entry]);
        });
        let quiet = crate::draw::ready_world();
        let counts = bind(&mut state, &[other, entry]);
        assert_eq!(list.steps(), steps);
        if crate::draw::ready_world() == quiet {
            assert_eq!(counts, [2, 2, 0, 0, 0, 2, 2, 0], "both asked, both found; both slots");
        }
        crate::draw::TEST_READY_ONCE.set(None);
        drop(state);
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
    }

    /// What `VICTORY_READY_ONCE` goes by: a list's two counts are numbers no other list has, a first use is a
    /// first note and changes neither, and a title copy changes the one a refreshed range stands on.
    #[cfg(windows)]
    #[test]
    fn a_lists_counts_change_where_what_was_made_ready_no_longer_stands() {
        let Some(device) = crate::host::host() else {
            return; // no host GPU
        };
        let (a, b) = (device.new_list().expect("a host list"), device.new_list().expect("a host list"));
        assert_ne!(a.written(), b.written());
        assert_ne!(a.moved(), b.moved());
        assert_ne!(a.written(), a.moved());
        let (written, moved) = (a.written(), a.moved());
        assert!(a.first_use(7));
        assert!(!a.first_use(7));
        assert_eq!(a.firsts(), 1, "a first use is a first note, once");
        assert_eq!((a.written(), a.moved()), (written, moved), "and changes neither count");
        let (from, mut to) = ([0u8; 16], [0u8; 16]);
        a.defer_copy(to.as_mut_ptr(), from.as_ptr(), 16);
        assert_ne!(a.written(), written, "a title copy: refreshes after it copy again");
        assert_eq!(a.moved(), moved);
        assert_eq!(a.steps(), 1);
        assert_eq!((b.steps(), b.firsts()), (0, 0));
    }
}
