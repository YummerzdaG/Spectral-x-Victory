//! Host descriptor heaps behind the title's shader-visible heaps (decision
//! 0007, step 3). Translated shaders index the heaps directly at the
//! title's descriptor positions, so each host heap keeps the title heap's
//! order: slot `i` is made from what the title wrote at slot `i`, when it
//! writes it (view creation and descriptor copies) and again when a draw
//! reads it through a table and finds the slot changed.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Give-backs of dynamic slots refused because another heap took them
/// ([`HostHeap::release`]): before #1324 these freed the later heap's
/// slots under live tables.
static WRONG_HEAP: AtomicU64 = AtomicU64::new(0);

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{VIEW_TAG, View, view_at};
use crate::host::host;

/// The locks [`HostHeap::kept`] is spread over: slot `i` is behind lock
/// `i % KEPT_PIECES`, at place `i / KEPT_PIECES`. Neighbouring slots are
/// behind different locks on purpose: the recording threads take their
/// tables' dynamic slots from one ring, next to one another.
const KEPT_PIECES: u32 = 64;

/// Each host heap's identity, handed out in order: a range of dynamic slots
/// is given back to the heap that took it, and a heap made later at the same
/// address is not that heap ([`HostHeap::release`]).
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// Whether the recording threads are spared the heap's two busiest locks
/// (`VICTORY_HEAP_LOCKS=1`; after fork pull request #1146, part 1; OFF
/// unless set until a run of ours has carried it).
///
/// Run 298's profile: the recording threads wait 49.6 ms a mean frame on
/// contended locks, about three fifths of it in [`HostHeap::mirror`] and a
/// fifth in [`HostHeap::keep`]. With the switch: a slot already made from
/// the record its draw names is found in [`HostHeap::made_now`] without
/// the slots' lock (the same answer the lock gives: nothing is done for
/// such a slot under it either), and `keep` holds only its slot's own
/// piece of `kept`, and lets the old resource go after giving it back.
/// Without it: every `mirror` takes the slots' lock, and every `keep`
/// stands in one line (`kept_one`) across the letting go, as before.
///
/// `alt`: twenty seconds with, twenty without, in turn, each change said
/// in the log.
fn heap_locks() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    /// 0 off, 1 on, 2 in turn.
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| match std::env::var("VICTORY_HEAP_LOCKS").as_deref() {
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
            if LAST.swap(u8::from(on), Relaxed) != u8::from(on) {
                tracing::info!(
                    "the host heap's slots are found made without their lock, and kept without the one line, from now (VICTORY_HEAP_LOCKS=alt): {}",
                    if on { "ON" } else { "off, both locks as usual" }
                );
            }
            on
        }
    }
}

pub(crate) struct HostHeap {
    pub(crate) heap: ID3D12DescriptorHeap,
    cpu: usize,
    step: u32,
    /// Slots mirroring the title's; view heaps have `dynamic` more.
    count: u32,
    /// Dynamic slots past `count`: [`DYNAMIC`] in view heaps, none in
    /// sampler heaps. (Upstream falls back to 2^16 on a capped host heap;
    /// ours keeps 2^18 there: 2^16 and 2^17 both ran out in this title.)
    dynamic: u32,
    sampler: bool,
    /// The record (view index and generation) each slot was last made from.
    made: Mutex<Vec<u64>>,
    /// The same, readable without the lock ([`heap_locks`]): written under
    /// the lock wherever `made` is, to 0 before a slot is made again and
    /// to its record only once the slot is made and kept.
    made_now: Vec<std::sync::atomic::AtomicU64>,
    /// A fingerprint of the record each slot held when the pass over
    /// records copied in as bytes last looked at it
    /// ([`HostHeap::mirror_copied`]; 0: never looked at). Made on first use.
    copied: Mutex<Vec<u64>>,
    /// The host resource each slot views, held while the slot does: shaders
    /// index heaps directly, so a slot the title has not rewritten since it
    /// released the resource may still be read, and a freed host resource
    /// read there is a GPU page fault (the console reads stale memory).
    /// In [`KEPT_PIECES`] pieces, each behind its own lock.
    kept: Vec<Mutex<Vec<Option<ID3D12Resource>>>>,
    /// Without [`heap_locks`]: the one line every `keep` stands in, as
    /// when `kept` was behind one lock.
    kept_one: Mutex<()>,
    /// Where the search for free dynamic slots starts, and which are taken
    /// (by lists not yet reset).
    next: Mutex<(u32, Vec<bool>)>,
    /// How many dynamic slots are free (changed under `next`'s lock): with
    /// fewer than a table needs, the search is not made. Once the world
    /// had taken them all, every later table of the frame searched every
    /// slot before it was refused.
    free: std::sync::atomic::AtomicU32,
    /// The shortest table that found no run of free slots since slots were
    /// last given back (changed under `next`'s lock; `u32::MAX`: none).
    /// Until something is given back the free runs only shrink, so a table
    /// of that length or longer is refused without the search. Enough
    /// slots were free, but in pieces, and every such table walked the
    /// whole ring before it was refused: 0.33 ms each with 131,072 slots,
    /// 1.0 s of the recording threads in a frame that refused 3,143 (run
    /// 45), under the lock all of them need. (A free run that lies across
    /// the place the search starts from is seen by neither.)
    too_long: std::sync::atomic::AtomicU32,
    /// Gives back of slots so far ([`HostHeap::release`]): a refused table
    /// waiting asks again only once this moved ([`HostHeap::table_slots`]).
    releases: std::sync::atomic::AtomicU64,
    /// `releases` when a refused table's wait ran out ([`TABLE_MOST`]):
    /// until something is given back the ring is dry, and a refused table
    /// does not wait. `u64::MAX`: not dry.
    dry_at: std::sync::atomic::AtomicU64,
    /// View heaps: the bytes per element of the buffer view at each title
    /// slot, for shaders that pick a buffer by an index they compute
    /// (`victory_shader::emit::SLOT_STRIDES`): an upload buffer of
    /// `SLOT_STRIDES_COUNT` dwords, its GPU address and its mapping.
    strides: Option<(ID3D12Resource, u64, usize)>,
    /// Title slots holding buffer views. Such a view gets its host slot
    /// (and its memory a host copy) only when something reads it: a draw
    /// through a table, or [`HostHeap::buffer_slots`] for shaders that pick
    /// buffers from the whole heap.
    buffers: Mutex<std::collections::BTreeSet<u32>>,
    /// Of those and of the slots that left the set: the ones written since
    /// [`HostHeap::buffer_changes`] last took them.
    changed: Mutex<std::collections::HashSet<u32>>,
    /// Title slots holding a view of a texture the title may fill itself (a
    /// placed texture, a texture object), with the frame from which they
    /// are due: such a texture is uploaded when a draw reads it through a
    /// table; one a shader picks by a computed index is brought up to date
    /// from here ([`HostHeap::texture_slots_due`]).
    textures: Mutex<TextureQueue>,
    /// Per title slot, the frame (plus one; 0: never) in which a draw last
    /// read it through a table, or made a table it lies in (with
    /// [`TABLED_READ`] set if the draw read it). The draw that
    /// reads such a slot brings its texture up to date itself and the slot
    /// then leaves `textures`; a write of a slot that was a table's within
    /// the last [`TABLED_FRAMES`] frames is due only [`TABLED_GRACE`]
    /// frames later, by when its draw has read it. A title that builds a
    /// table per draw writes thousands of texture views a frame into slots
    /// only tables read (the title: some 2,500 a frame in its
    /// opening cutscene, a few hundred textures over and over), and every
    /// one of them stood in the queue of textures picked by index, ahead
    /// of or behind the ones shaders do pick by index.
    tabled: Vec<std::sync::atomic::AtomicU32>,
    /// Per title slot: when its view was made stale while it showed a texture (tenths of a
    /// second, plus one; 0: it was not, or it has been made again since), and the slots so
    /// marked in the order they were, with that time and the view's key
    /// ([`HostHeap::stale_kept`]; after Neptune VE 2026-11-25l).
    stale_at: Vec<std::sync::atomic::AtomicU32>,
    /// Per block of [`TABLED_BLOCK`] title slots: the frame a table was last made in it (as
    /// [`HostHeap::tabled`] stamps it), and how many of its slots were a table's at some time
    /// (up to the block's size). A block of the ring of per-draw tables fills up; one of slots
    /// shaders pick by index holds a few at most (after Neptune VE).
    tabled_blocks: Vec<std::sync::atomic::AtomicU32>,
    tabled_ever: Vec<std::sync::atomic::AtomicU8>,
    /// With `VICTORY_TABLE_SLOTS` ([`table_slots`]), made at its first use: per title slot, the frame (plus one;
    /// 0: never) in which it was last an entry of a table bound for a draw or a dispatch, with [`TABLE_DROPPED`]
    /// set if that one was not run.
    table_slots: std::sync::OnceLock<Box<[std::sync::atomic::AtomicU32]>>,
    stale_line: Mutex<std::collections::VecDeque<(u32, u32, u64)>>,
    /// The title memory each placed texture view of this heap describes,
    /// by slot and by address ([`Spans`]): which slots a newer view of
    /// other memory there makes stale, and which to look at again when the
    /// runtime maps, unmaps or writes memory ([`remapped`]).
    placed: std::sync::Arc<Mutex<Spans>>,
    /// [`NEXT_ID`]'s number for this heap ([`HostHeap::release`]).
    id: u64,
}

/// Diagnostics, since the last line (`crate::draw::tables_line`): the host
/// heap's locks as the recording threads and the others meet them.
/// 0, 1: calls of [`HostHeap::mirror`] not for a draw, for a draw; 2, 3: of
/// them, the calls that found the slot's record changed or gone; 4, 5:
/// takes of `made` that found it held, and the nanoseconds they waited
/// (every such wait is timed; a take that finds the lock free reads no
/// clock); 6, 7: of one call in 16 of each thread, the nanoseconds `made`
/// was held where the slot was as it was, where it had changed; 8, 9: the
/// calls so timed; 10: calls of `keep`; 11, 12: takes of `kept` that found
/// it held and their nanoseconds; 13, 14: the same for `next`
/// ([`HostHeap::dynamic`]).
#[cfg(feature = "diagnostics")]
pub(crate) static LOCKS: [std::sync::atomic::AtomicU64; 15] = [const { std::sync::atomic::AtomicU64::new(0) }; 15];

/// Diagnostics, since the last line (`crate::draw::tables_line`): why
/// [`HostHeap::dynamic`] refused a table. 0: fewer slots were free than it
/// asked (the ring is full: nothing to search); 1: enough were free but a
/// search for a table no longer had failed since the last release, so none
/// was made (`too_long`); 2: a search found no run of free slots that long
/// (the free slots lie apart). 3: tables that got a run lying across the
/// place the search starts from, which the search missed before it went on
/// past that place.
#[cfg(feature = "diagnostics")]
pub(crate) static DYNAMIC_WHY: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Diagnostics: the fewest free dynamic slots [`HostHeap::dynamic`] saw
/// since the last line (`u32::MAX`: it was not called).
#[cfg(feature = "diagnostics")]
pub(crate) static DYNAMIC_LOW: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);

/// Takes `lock`. Diagnostics builds count a take that finds it held in
/// [`LOCKS`]`[at]` and add the nanoseconds it then waits to `[at + 1]`.
#[cfg(feature = "diagnostics")]
fn locked<T>(lock: &Mutex<T>, at: usize) -> std::sync::MutexGuard<'_, T> {
    use std::sync::atomic::Ordering::Relaxed;
    match lock.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let started = std::time::Instant::now();
            let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            LOCKS[at].fetch_add(1, Relaxed);
            LOCKS[at + 1].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
            guard
        }
    }
}

#[cfg(not(feature = "diagnostics"))]
fn locked<T>(lock: &Mutex<T>, _: usize) -> std::sync::MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(feature = "diagnostics")]
thread_local! {
    /// This thread's calls of [`HostHeap::mirror`], for timing one in 16.
    static MIRRORS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Diagnostics: one call of [`HostHeap::mirror`] while it holds `made`
/// ([`LOCKS`] 0 to 3 and 6 to 9). Declared after the lock's guard, so it
/// is dropped before the lock is given back.
#[cfg(feature = "diagnostics")]
struct Held {
    for_draw: bool,
    started: Option<std::time::Instant>,
    changed: std::cell::Cell<bool>,
}

#[cfg(feature = "diagnostics")]
impl Held {
    fn start(for_draw: bool) -> Held {
        LOCKS[usize::from(for_draw)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let timed = MIRRORS.with(|n| {
            n.set(n.get().wrapping_add(1));
            n.get().is_multiple_of(16)
        });
        Held {
            for_draw,
            started: timed.then(std::time::Instant::now),
            changed: std::cell::Cell::new(false),
        }
    }

    /// The slot's record was not the one the slot was made from.
    fn slot_changed(&self) {
        if !self.changed.replace(true) {
            LOCKS[2 + usize::from(self.for_draw)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Held {
    fn drop(&mut self) {
        if let Some(started) = self.started {
            use std::sync::atomic::Ordering::Relaxed;
            let at = usize::from(self.changed.get());
            LOCKS[6 + at].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
            LOCKS[8 + at].fetch_add(1, Relaxed);
        }
    }
}

/// The spans of every view heap made ([`HostHeap::placed`]), for the
/// texture code, which has no heap at hand ([`next_start`],
/// [`first_viewed`]).
static PLACED_SPANS: Mutex<Vec<std::sync::Weak<Mutex<Spans>>>> = Mutex::new(Vec::new());

/// Where the next texture placed inside `[start, end)` starts, past the
/// first bytes of the one at `start` ([`HEAD`]): what is there of the
/// texture at `start` ends there, whatever its full size. `None`: no view
/// in a slot shaders pick by index describes memory in that range.
pub(crate) fn next_start(start: u64, end: u64) -> Option<u64> {
    let heaps = PLACED_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter_map(|spans| spans.lock().unwrap_or_else(|e| e.into_inner()).next_start(start, end))
        .min()
}

/// The lowest level that a view of the placed texture at `start` shows,
/// over the slots shaders pick by index that hold one now. The title
/// views a texture from the first level it holds. `None`: no such slot.
pub(crate) fn first_viewed(start: u64) -> Option<u32> {
    let heaps = PLACED_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter_map(|spans| spans.lock().unwrap_or_else(|e| e.into_inner()).first_viewed(start))
        .min()
}

/// Levels on demand (`crate::tiles`): where the placed textures start
/// whose first level with memory changed since a texture pass last took
/// them ([`HostHeap::texture_views_remade`]).
static RESHOWN: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// Since the start, of [`HostHeap::texture_views_remade`]: view slots made
/// again, those of them made while a submission was in flight, and passes
/// put off because one was (`VICTORY_VIEWS_REMADE_QUIET=1`).
static VIEWS_REMADE: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// [`VIEWS_REMADE`]'s first two counts (slots made again; those made again
/// under a flight), for the seconds a device removal's report says.
pub(crate) fn views_remade() -> [u64; 2] {
    [0, 1].map(|i| VIEWS_REMADE[i].load(std::sync::atomic::Ordering::Relaxed))
}

/// Whether view slots of textures with levels on demand are made again
/// only while no submission is in flight (`VICTORY_VIEWS_REMADE_QUIET=1`;
/// off by default: at every texture pass, as before). A texture then
/// shows its new level a pass or more later. After fork pull request
/// #1219, whose author lost the device with slots rewritten under lists
/// already sent; whether that is behind the losses here is not known.
fn views_remade_quiet() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEWS_REMADE_QUIET").is_some_and(|v| v == "1"))
}

/// The first level with memory of the placed texture at `start` changed:
/// its slots are made again at the next texture pass.
pub(crate) fn levels_changed(start: u64) {
    RESHOWN.lock().unwrap_or_else(|e| e.into_inner()).push(start);
}

/// Levels on demand (`crate::tiles`): where the placed textures start
/// whose last upload left a held level without tiles (the card had no
/// room, or no heap could be had), and when (`crate::host::moment`). A
/// texture pass makes their slots due again once the card has room
/// ([`HostHeap::texture_slots_waiting`]).
static WAITING: Mutex<std::collections::BTreeMap<u64, u64>> = Mutex::new(std::collections::BTreeMap::new());

/// The last upload of the placed texture at `start` left a held level
/// without tiles. A texture picked by index is uploaded once and then
/// only when its memory is found changed, and its staging buffer goes
/// with the upload: without this the level stayed empty (the texture
/// blurred, or black if no level had tiles) for as long as the title left
/// its memory alone, where a texture refused for want of room is tried
/// again.
pub(crate) fn levels_waiting(start: u64) {
    WAITING.lock().unwrap_or_else(|e| e.into_inner()).insert(start, crate::host::moment());
}

/// Title memory by the placed texture views that describe it: per span of
/// memory (its start, its end at full size) the title slots holding a
/// view of a texture that takes exactly that span. A console title need
/// not clear a descriptor when it streams a texture out, so a newer view
/// that cannot be there together with an older one is all that says the
/// older one is stale ([`Rule`] says when that is). Views of one span with
/// different descriptions (the formats of one family, say) are one
/// texture's.
///
/// Spans may overlap: a texture's smallest levels lie at the start of its
/// memory, and a title that holds only those puts the next texture where
/// the larger ones would be (the title: three 512x256 textures
/// of 0x2c000 bytes each whose starts are 0x2000 and 0x4000 apart, all
/// three read by the same frame's draws, run 188). What is there of a
/// texture ends where the next one starts.
/// No host heap is needed, so it is tested without one.
#[derive(Default)]
pub(crate) struct Spans {
    /// When a newer view makes an older one stale.
    rule: Rule,
    by_start: std::collections::BTreeMap<u64, (u64, std::collections::BTreeSet<u32>)>,
    by_slot: std::collections::HashMap<u32, u64>,
    /// The level each slot's view starts at ([`Spans::shows`]).
    first: std::collections::HashMap<u32, u32>,
    /// The bytes a placed texture takes, by resource description: worked
    /// out once for each (a title writes the views of a few thousand
    /// descriptions, thousands of times a frame).
    sizes: std::collections::HashMap<[u32; 14], Option<u64>>,
}

/// When a view the title writes makes an older view of other memory stale.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Rule {
    /// When it starts where the older one starts: at the same address
    /// with another length, or within the older one's first [`HEAD`]
    /// bytes (or the older within its own). No two textures share the
    /// block of their smallest levels. A view that only reaches into the
    /// address range of an older texture's larger levels says nothing.
    #[default]
    Start,
    /// Whenever their spans at full size overlap (the rule until run
    /// 188, where it made null the slots of textures packed as above:
    /// each view written took its neighbours out of the queue and off the
    /// card, for good). `VICTORY_STALE_TEXTURES=overlap`.
    Overlap,
    /// Never; a view that would be stale under [`Rule::Overlap`] is left
    /// out of the spans instead. `VICTORY_STALE_TEXTURES=0`, as before.
    Never,
    /// As [`Rule::Start`], but only for what the newer view's own head
    /// really meets: an older view that starts inside the first [`HEAD`]
    /// bytes of the newer one, or fewer if the newer texture is smaller, or
    /// one that starts up to [`HEAD`] before it and reaches past its start.
    /// `VICTORY_STALE_TEXTURES=head`.
    ///
    /// `Start` takes every older view that starts within [`HEAD`] of the
    /// newer one's start, before or after, met or not: textures smaller than
    /// 4 KiB packed side by side (512-byte palettes) take each other out of
    /// the spans each time a view of one is written, their slots go null at
    /// once ([`stale_keep_ms`] is 0 unless set), and a view a draw makes of
    /// one is left out while its neighbour is in. `Start` rests on "no two
    /// textures start closer than 0x2000", which the 129 pairs of runs 188
    /// and 189 kept and small textures do not. (After fxceless/victory-fork
    /// pull request #1391 by Nikita Romanovich, GPL-3.0-or-later, for their
    /// black and blocky faces, issues #923 and #1284: the same two
    /// conditions, here as a rule of its own so that the old one stays the
    /// default and both are counted, [`STALE_NEAR`].)
    Head,
}

/// Slots made stale under [`Rule::Start`] though the newer view does not
/// meet theirs (what [`Rule::Head`] keeps), and slots [`Rule::Head`] kept
/// for that reason, since the start.
pub(crate) static STALE_NEAR: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The first bytes of a placed texture that are its own under
/// [`Rule::Start`]: the 4 KiB block its smallest levels share. (Of 129
/// pairs of overlapping neighbours in the listings of runs 188 and 189,
/// none starts closer than 0x2000 to the one before it.)
const HEAD: u64 = 4096;

impl Spans {
    /// The bytes of title memory a placed texture with the resource
    /// description `desc` takes (`crate::resource::placed_bytes`): at full
    /// size, so that views of one texture that show more or fewer of its
    /// mips have one span.
    fn bytes(&mut self, desc: &[u32; 14]) -> Option<u64> {
        if let Some(&known) = self.sizes.get(desc) {
            return known;
        }
        let bytes = crate::resource::placed_bytes(desc);
        self.sizes.insert(*desc, bytes);
        bytes
    }

    /// The starts of the spans that overlap `[start, end)`, each taken to
    /// end where the next one starts: the last span that starts before
    /// `start`, if it reaches past it at full size, and every span that
    /// starts inside.
    fn overlapping(&self, start: u64, end: u64) -> Vec<u64> {
        let before = self
            .by_start
            .range(..start)
            .next_back()
            .filter(|(_, span)| span.0 > start)
            .map(|(at, _)| *at);
        before.into_iter().chain(self.by_start.range(start..end).map(|(at, _)| *at)).collect()
    }

    /// Slot `index` holds a view of a texture in `[start, end)`. `newer`:
    /// the title wrote it now, so the slots whose views cannot be there
    /// with it ([`Rule`]) are stale: they are returned, and forgotten.
    /// Otherwise (a draw made the slot from what it held), and under
    /// [`Rule::Never`], a view that clashes with other spans is left out.
    fn note(&mut self, index: u32, start: u64, end: u64, newer: bool) -> Vec<u32> {
        let same = |span: Option<&(u64, std::collections::BTreeSet<u32>)>| span.is_some_and(|s| s.0 == end);
        if self.by_slot.get(&index) == Some(&start) && same(self.by_start.get(&start)) {
            return Vec::new();
        }
        self.forget(index);
        if end <= start {
            return Vec::new();
        }
        let rule = self.rule;
        // Whether an older span near the view's start really meets the
        // view's own head: it starts inside it, or starts before it and
        // reaches past its start. All that [`Rule::Head`] takes.
        let head_end = end.min(start.saturating_add(HEAD));
        let meets = |at: u64, old_end: u64| at < head_end && (at >= start || old_end > start);
        // The spans the view cannot be there with.
        let clashing: Vec<u64> = match rule {
            Rule::Start | Rule::Head => {
                let near = self.by_start.range(start.saturating_sub(HEAD - 1)..start.saturating_add(HEAD));
                if rule == Rule::Head {
                    // Neighbours that only start near stay.
                    let mut kept = 0u64;
                    let met: Vec<u64> = near
                        .filter(|&(&at, (old_end, slots))| {
                            let met = meets(at, *old_end);
                            if !met {
                                kept += slots.len() as u64;
                            }
                            met
                        })
                        .map(|(at, _)| *at)
                        .collect();
                    if newer && kept > 0 {
                        STALE_NEAR[1].fetch_add(kept, std::sync::atomic::Ordering::Relaxed);
                    }
                    met
                } else {
                    near.map(|(at, _)| *at).collect()
                }
            }
            Rule::Overlap | Rule::Never => self.overlapping(start, end),
        };
        let mut stale = Vec::new();
        for at in clashing {
            if at == start && same(self.by_start.get(&at)) {
                continue;
            }
            if !newer || rule == Rule::Never {
                return stale;
            }
            if let Some((old_end, slots)) = self.by_start.remove(&at) {
                // Under `Rule::Start`: a neighbour made stale that the view
                // does not meet (what `Rule::Head` would have kept).
                let near_only = rule == Rule::Start && !meets(at, old_end);
                if near_only {
                    STALE_NEAR[0].fetch_add(slots.len() as u64, std::sync::atomic::Ordering::Relaxed);
                }
                // The first of them are said with both spans, to tell a
                // replacement from a neighbour in one launch's log.
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 48 {
                    tracing::info!(
                        slot = index,
                        start = format_args!("{start:#x}"),
                        end = format_args!("{end:#x}"),
                        stale_start = format_args!("{at:#x}"),
                        stale_end = format_args!("{old_end:#x}"),
                        stale_slots = slots.len(),
                        rule = ?rule,
                        near_only,
                        "a placed texture view makes older views of other memory stale"
                    );
                }
                for slot in slots {
                    self.by_slot.remove(&slot);
                    stale.push(slot);
                }
            }
        }
        self.by_start.entry(start).or_insert_with(|| (end, Default::default())).1.insert(index);
        self.by_slot.insert(index, start);
        stale
    }

    /// The view in slot `index` starts at level `first` of its texture.
    fn shows(&mut self, index: u32, first: u32) {
        self.first.insert(index, first);
    }

    /// The lowest level a view of the texture at `start` starts at.
    fn first_viewed(&self, start: u64) -> Option<u32> {
        self.by_start.get(&start)?.1.iter().filter_map(|slot| self.first.get(slot)).min().copied()
    }

    /// The first span that starts inside `[start, end)` past the first
    /// [`HEAD`] bytes of it.
    fn next_start(&self, start: u64, end: u64) -> Option<u64> {
        // A span shorter than its head has nothing after it (and a range
        // whose start lies past its end panics; wolfattack199/victory-fork
        // 37dd9397, their "c69 crash").
        let from = start.saturating_add(HEAD);
        if from >= end {
            return None;
        }
        self.by_start.range(from..end).next().map(|(at, _)| *at)
    }

    /// The slots that hold a view of the texture at `start`.
    fn slots_at(&self, start: u64) -> Vec<u32> {
        self.by_start.get(&start).map(|span| span.1.iter().copied().collect()).unwrap_or_default()
    }

    /// Slot `index` holds no placed texture view any more.
    fn forget(&mut self, index: u32) {
        self.first.remove(&index);
        let Some(start) = self.by_slot.remove(&index) else {
            return;
        };
        if let Some(span) = self.by_start.get_mut(&start) {
            span.1.remove(&index);
            if span.1.is_empty() {
                self.by_start.remove(&start);
            }
        }
    }

    /// What the spans say of a view of a texture in `[start, end)` in slot
    /// `index` (under [`Rule::Overlap`], whatever the rule: the sweep asks
    /// whether any other texture's memory is there), and the first span
    /// (start, end) that speaks against it.
    fn claim(&self, index: u32, start: u64, end: u64) -> (Claim, Option<(u64, u64)>) {
        let span_end = |at: u64| self.by_start.get(&at).map_or(at, |s| s.0);
        if self.by_slot.get(&index) == Some(&start) && span_end(start) == end {
            return (Claim::Own, None);
        }
        let mut spans = self.overlapping(start, end);
        spans.retain(|&at| !(at == start && span_end(at) == end));
        match spans.first() {
            None => (Claim::Free, None),
            Some(&at) if spans.iter().all(|&s| s == start) => (Claim::SameStart, Some((at, span_end(at)))),
            Some(&at) => (Claim::Other, Some((at, span_end(at)))),
        }
    }

    /// The slots whose texture's memory overlaps `[start, end)`.
    fn slots_in(&self, start: u64, end: u64) -> Vec<u32> {
        self.overlapping(start, end)
            .iter()
            .filter_map(|at| self.by_start.get(at))
            .flat_map(|span| span.1.iter().copied())
            .collect()
    }

    /// The slots of the textures that hold bytes of `[start, end)`, for a
    /// write there: as [`Spans::slots_in`], but when a texture starts at
    /// `start` itself the one before it is left out (it ends where that
    /// one starts, and a request that fills a texture begins at its first
    /// byte: `slots_in` would name its neighbour with every such write).
    fn slots_holding(&self, start: u64, end: u64) -> Vec<u32> {
        if end <= start {
            return Vec::new();
        }
        let before = if self.by_start.contains_key(&start) {
            None
        } else {
            self.by_start.range(..start).next_back().filter(|(_, span)| span.0 > start).map(|(_, span)| span)
        };
        before
            .into_iter()
            .chain(self.by_start.range(start..end).map(|(_, span)| span))
            .flat_map(|span| span.1.iter().copied())
            .collect()
    }
}

/// Title memory written behind the guards' back whose bytes are there
/// (DirectStorage's reads into physical pages, at the addresses the title
/// has them mapped; `crate::watch::title_memory_written`), since a texture
/// pass last took the ranges ([`page_written`]). Kept apart from
/// [`REMAPPED`] so that what such writes do is counted by itself.
static PAGE_WRITTEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Since the start: such ranges kept for a pass; ranges dropped because no
/// pass took them; slots of placed textures that held bytes of them when a
/// pass took them; of those, the slots whose texture had been uploaded
/// before the write (out of the queue, or in it after an upload): they are
/// the ones that kept the bytes from before, and the ones made due when
/// `VICTORY_PAGE_WRITES` asks for it.
pub(crate) static PAGE_WRITES: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Frames from the pass that takes a written range to the look at its
/// slots: the levels of one texture arrive in a few requests, and a look
/// two frames on takes those of the next frame with it.
const PAGE_WRITE_AFTER: u64 = 2;

/// The bytes of a write the guards do not see are in title memory `[at,
/// at + len)`: the placed textures there changed with no descriptor
/// written and nothing mapped. Kept for the next texture pass
/// ([`HostHeap::texture_slots_page_written`]), as [`remapped`] keeps its
/// ranges; locks one mutex and calls nothing.
pub(crate) fn page_written(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them.
    const MOST: usize = 1 << 15;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    let mut ranges = PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    PAGE_WRITES[0].fetch_add(1, Relaxed);
    if let Some(last) = ranges.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return;
    }
    if ranges.len() >= MOST {
        PAGE_WRITES[1].fetch_add(ranges.len() as u64, Relaxed);
        ranges.clear();
    }
    ranges.push((start, end));
}

/// Whose the memory of a texture view is, by [`Spans`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Claim {
    /// The slot's own.
    Own,
    /// No other texture's.
    Free,
    /// Another texture's that starts at the same address.
    SameStart,
    /// Another texture's.
    Other,
}

/// What the last whole look at the heap's placed texture views found
/// ([`HostHeap::texture_sweep`]): views; of them shown by their host slot;
/// in the queue; read through tables lately; without memory; then the ones
/// with memory that nothing brings up to date, by [`Claim`] (own, free,
/// same start, other), and of all those the ones whose host slot shows
/// another view. And since the start: the ones put back into the queue.
pub(crate) static SWEPT: [std::sync::atomic::AtomicU64; 11] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 11];

/// A look at the heap under way: the next slot, what it counted, and when
/// (milliseconds) it went on last.
static SWEEP: Mutex<(u32, [u64; 10], u64)> = Mutex::new((0, [0; 10], 0));

/// Title memory the runtime mapped, unmapped or is about to write since a
/// texture pass last took the ranges ([`remapped`]).
static REMAPPED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// The lowest start and the highest end of any span of [`Spans`] so far
/// (the start is `u64::MAX` until there is one): what the runtime does to
/// memory outside is none of the texture pass's business.
static SPANNED: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(u64::MAX),
    std::sync::atomic::AtomicU64::new(0),
];

/// Since the start: slots whose view a newer view of other memory there
/// made stale; ranges of memory noted as mapped, unmapped or written;
/// ranges dropped because no pass took them; slots made due by such
/// ranges; and made slots whose memory was found unmapped (made null).
pub(crate) static STALE: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// When a view the title writes makes older views of other memory stale
/// ([`Rule`]): where it starts in the block of their smallest levels, by
/// default; `VICTORY_STALE_TEXTURES=0`: never, as before;
/// `VICTORY_STALE_TEXTURES=overlap`: wherever their spans overlap, the rule
/// until run 188; `VICTORY_STALE_TEXTURES=head`: as the default, but only
/// where the newer view's head really meets the older view ([`Rule::Head`]:
/// small textures packed side by side no longer take each other out).
fn stale_rule() -> Rule {
    static RULE: std::sync::OnceLock<Rule> = std::sync::OnceLock::new();
    *RULE.get_or_init(|| match std::env::var("VICTORY_STALE_TEXTURES").as_deref() {
        Ok("0") => Rule::Never,
        Ok("overlap") => Rule::Overlap,
        Ok("head") => Rule::Head,
        _ => Rule::Start,
    })
}

/// The runtime mapped or unmapped title memory `[at, at + len)`, or is
/// about to write it through the kernel (`crate::watch`): the placed
/// textures there may have arrived, gone, or changed with no descriptor
/// written. The range is kept for the next texture pass
/// ([`HostHeap::texture_slots_remapped`]). Called with the runtime's own
/// locks held: this locks one mutex of its own and calls nothing.
pub(crate) fn remapped(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them.
    /// (A world's first minutes note tens of thousands between two passes:
    /// 131,072 were dropped in one run at the 32,768 there were.)
    const MOST: usize = 1 << 18;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    let mut ranges = REMAPPED.lock().unwrap_or_else(|e| e.into_inner());
    STALE[1].fetch_add(1, Relaxed);
    // Pages are mapped one after the other.
    if let Some(last) = ranges.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return;
    }
    if ranges.len() >= MOST {
        // No pass runs (no shader that picks textures by index is bound):
        // the slots there are looked at when they are due, as before.
        STALE[2].fetch_add(ranges.len() as u64, Relaxed);
        ranges.clear();
    }
    ranges.push((start, end));
}

/// Frames for which a slot a draw read through a table counts as a table's
/// slot ([`HostHeap::tabled`]).
const TABLED_FRAMES: u64 = 240;

/// Frames a write of a table's slot waits in the queue for the draw that
/// reads it, before the slot is taken for one shaders pick by index.
/// Frames as `crate::frame::current` counts them: in its opening cutscene
/// The title begins two or three of them per frame it presents
/// (435 begun in the 353 s of run 52's, for some 140 presented).
const TABLED_GRACE: u64 = 8;

/// In [`HostHeap::tabled`]: a draw read the slot in that frame.
const TABLED_READ: u32 = 1 << 31;

/// The slots of a block of [`HostHeap::tabled_blocks`] (after Neptune VE).
const TABLED_BLOCK: u32 = 64;

/// Whether the pass over records copied in as bytes also leaves to their draws the slots of
/// blocks where tables were made lately (`VICTORY_HEAP_SYNC_BLOCKS=1`; off by default here, on in
/// Neptune VE): see [`HostHeap::left_to_draws`].
fn heap_sync_blocks() -> bool {
    #[cfg(test)]
    if TEST_SYNC_RING.get().is_some() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC_BLOCKS").is_some_and(|v| v == "1"))
}

/// Whether the pass over records copied in as bytes leaves out, unread, what it would look at for nothing
/// (`VICTORY_HEAP_SYNC_RING=1`; `check`: it reads and walks everything as ever and counts what the switch would
/// have left out, and the records among them that the walk mirrored, which must be 0; off by default). 0 off,
/// 1 on, 2 check.
///
/// What is left out: a block every slot of which the pass leaves to its draws whatever its record says
/// ([`HostHeap::ring_block`]: with `VICTORY_HEAP_SYNC_BLOCKS=1`, a block of the ring of per-draw tables), and a
/// changed page none of whose slots has a host slot (the title's heap past the host's).
///
/// Why: the pass read the ring's blocks all the same, took the fingerprint of each of their records and asked,
/// once a record, the question whose answer the block already gives. In the prologue's cell (run skp, steady play)
/// 131,000 to 136,000 of the 184,000 to 194,000 records it looked at a frame were left to their draws, for 1,300
/// to 1,500 mirrored: the walk 1.3 ms a frame of the submitting thread and the reading 0.35, and about half of
/// the 180 changed pages a frame lay past the host's slots and were read to look at nothing.
///
/// What is the same: the records mirrored. A block is left out by the block's rule alone, which holds for every
/// slot of it; and for a record left to its draws nothing is kept or changed, with the switch or without.
pub(crate) fn sync_ring() -> u8 {
    #[cfg(test)]
    if let Some(mode) = TEST_SYNC_RING.get() {
        return mode;
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_HEAP_SYNC_RING").as_deref().map(str::trim) {
        Ok("1") => 1,
        Ok("check") => 2,
        _ => 0,
    })
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`sync_ring`], for its thread only; with one, `VICTORY_HEAP_SYNC_BLOCKS` counts as on.
    pub(crate) static TEST_SYNC_RING: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
    /// A test's choice for [`table_slots`], for its thread only.
    pub(crate) static TEST_TABLE_SLOTS: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// Whether the title's slot of every entry of a table bound for a draw or a dispatch counts as a table's for the
/// frames after, whatever it views and whether or not the draw was run (`VICTORY_TABLE_SLOTS=1`; `check`: the
/// slots are noted and the pass over records copied in as bytes counts the records it mirrors in them, changing
/// nothing; off by default). 0 off, 1 on, 2 check.
///
/// Why: only the texture views a draw read through a table were noted as a table's slots
/// ([`HostHeap::texture_slot_tabled`]: the note was made for the queue of textures picked by index). The pass over
/// records copied in as bytes goes by the same note ([`HostHeap::left_to_draws`]), so the title's slot of a buffer
/// view or a constant view in a table, and every slot of the tables of a draw the layer does not run (a stage of
/// the ray-tracing structure builder while it is off, a program left out or refused), is to it a slot shaders
/// pick by index: it mirrors the record (a null view made, the slot noted as a buffer view of the heap), and the
/// pass over the heap's buffer views then makes that view and brings its memory up to date, for a slot no draw
/// reads. Such slots are let be only once their block counts as the ring of per-draw tables, which goes by the
/// texture notes too and takes a minute after a scene's start. In the opening's flashback the pass mirrors 15,000
/// to 36,000 records a begun frame for 6,000 to 36,000 left to their draws, and 1,400 for 131,000 in play (run
/// lw0; 18 to 46 ms a frame of the submitting thread against 1 to 2, and 13,000 to 27,000 buffer slots a frame for
/// the pass over the heap's buffer views against 7,000 to 8,700).
///
/// What is noted: the title's slot of each table entry the bound programs read, by their own account of what they
/// read (`crate::pipeline::table_entries`), at the draw's preparing or where it is dropped. A note stands for
/// [`TABLE_SLOT_FRAMES`] frames: the ring is written anew every frame.
pub(crate) fn table_slots() -> u8 {
    #[cfg(test)]
    if let Some(mode) = TEST_TABLE_SLOTS.get() {
        return mode;
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_TABLE_SLOTS").as_deref().map(str::trim) {
        Ok("1") => 1,
        Ok("check") => 2,
        _ => 0,
    })
}

/// In [`HostHeap::table_slots`]: the draw the table was bound for was not run.
const TABLE_DROPPED: u32 = 1 << 31;

/// Frames a note of [`HostHeap::table_slots`] stands (as `crate::frame::current` counts them: two or three to a
/// frame shown in the opening). The submitting thread's pass comes a frame or two after the recording.
const TABLE_SLOT_FRAMES: u64 = TABLED_GRACE;

/// Of [`table_slots`], since the line last took them: slots noted for draws that ran and for draws that did not;
/// records the pass over records copied in as bytes mirrored (`check`) or left to their draws (`1`) in a slot
/// noted for a draw that ran (not a view, a view) and for one that did not (not a view, a view); and draws
/// dropped whose programs' table entries were not known yet.
pub(crate) static TABLE_SLOTS: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// Of [`sync_ring`], since the line last took them: changed pages every block of which is the ring's (left
/// unread), their slots, changed pages none of whose slots has a host slot (left unread), and the slots of the
/// ring's blocks on the pages that were walked. With `check`, since the start: records of such blocks that the
/// walk mirrored (must be 0), and those whose block stopped being the ring's while it was walked.
pub(crate) static SYNC_RING: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Since the start: writes of texture views into slots that count as a
/// table's (due later), and slots that left the queue because a draw read
/// them through a table.
pub(crate) static TABLED_WRITES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether slots draws read through tables leave the queue of textures
/// picked by index; `VICTORY_TABLED_TEXTURES=1` keeps them in it as
/// before.
fn tabled_out() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLED_TEXTURES").is_none_or(|v| v != "1"))
}

/// What the queue of textures picked by index knows of a title slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Waiting {
    /// The frame from which the slot is due.
    due: u64,
    /// The frame it was written in.
    written: u64,
    /// Which write of the queue put it here: the pass hands it back with
    /// what it did, so a slot written again meanwhile stays as written.
    write: u64,
    /// Looks in a row that found nothing to upload (its memory not mapped,
    /// or no more of it than at the last upload).
    looks: u8,
    /// Bytes of its memory that were mapped when it was last uploaded
    /// without all of it there; 0: not uploaded yet.
    mapped: u64,
    /// For a slot uploaded whole and looked at again
    /// ([`TextureQueue::recheck`]): where its memory is (address, bytes),
    /// the fingerprint it had at the upload, how many looks found it
    /// unchanged, and the frame of the upload. A fingerprint of 0: none.
    checked: (u64, u64, u64, u8, u64),
}

thread_local! {
    /// This thread is inside [`HostHeap::publish`].
    static PUBLISHING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The queue of title slots whose texture view waits to be brought up to
/// date for shaders that pick textures by index: which are due, and in
/// which order (no host heap needed, so it is tested without one).
#[derive(Default)]
pub(crate) struct TextureQueue {
    slots: std::collections::BTreeMap<u32, Waiting>,
    writes: u64,
    /// Slots held back because the card had no room for the host copy
    /// they need ([`TextureQueue::hold`]), each with the write it was
    /// held as.
    held: std::collections::BTreeMap<u32, u64>,
}

impl TextureQueue {
    /// A texture view was written into slot `index` in `frame`, due from
    /// frame `due`. `seen`: it was not written, a draw or the pass made
    /// the host slot from a view the queue may hold already, which then
    /// stays as it is.
    fn written(&mut self, index: u32, frame: u64, due: u64, seen: bool) {
        if seen && self.slots.contains_key(&index) {
            return;
        }
        self.writes += 1;
        let write = self.writes;
        self.slots.insert(index, Waiting { due, written: frame, write, looks: 0, mapped: 0, checked: (0, 0, 0, 0, 0) });
    }

    fn remove(&mut self, index: u32) {
        self.slots.remove(&index);
    }

    /// Up to `max` slots due at `frame`, each with its write number, in
    /// the order to serve them:
    /// - first the ones looked at before (their memory was not mapped, or
    ///   only part of it): the look is a query, and memory that has
    ///   arrived since is what the title streamed in last;
    /// - then the others, the newest write first and the oldest next, in
    ///   turns: slot order served the low slots of a backlog of
    ///   25,000-40,000 while the textures of the shot on screen waited
    ///   (run 52: 98% of the drawn pixels had no colour texture in the
    ///   first 3D frames).
    fn due(&self, frame: u64, max: usize) -> Vec<(u32, u64)> {
        let mut again: Vec<(u64, u32, u64)> = Vec::new();
        let mut fresh: Vec<(u64, u32, u64)> = Vec::new();
        for (&index, w) in self.slots.iter().filter(|(_, w)| w.due <= frame) {
            let class = if w.looks > 0 || w.mapped > 0 { &mut again } else { &mut fresh };
            class.push((w.written, index, w.write));
        }
        // By the number of the write, counted over the run.
        let newest_first = |a: &(u64, u32, u64), b: &(u64, u32, u64)| b.2.cmp(&a.2);
        again.sort_unstable_by(newest_first);
        fresh.sort_unstable_by(newest_first);
        let mut order: Vec<(u32, u64)> = again.iter().map(|&(_, index, write)| (index, write)).collect();
        let (mut new, mut old) = (0, fresh.len());
        while new < old && order.len() < max {
            order.push((fresh[new].1, fresh[new].2));
            new += 1;
            if new < old && order.len() < max {
                old -= 1;
                order.push((fresh[old].1, fresh[old].2));
            }
        }
        order.truncate(max);
        order
    }

    /// The entry of `index` if it is still the write the pass was handed.
    fn same(&mut self, index: u32, write: u64) -> Option<&mut Waiting> {
        self.slots.get_mut(&index).filter(|w| w.write == write)
    }

    /// Slot `index` is up to date: out of the queue until written again.
    fn done(&mut self, index: u32, write: u64) {
        if self.same(index, write).is_some() {
            self.slots.remove(&index);
        }
    }

    /// Nothing to upload at slot `index` now: looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    fn later(&mut self, index: u32, write: u64, frame: u64, most: u64) {
        if let Some(w) = self.same(index, write) {
            w.due = frame + (1u64 << w.looks.min(16)).min(most.max(1));
            w.looks = w.looks.saturating_add(1);
        }
    }

    /// The card has no room for the host copy slot `index` needs: it is
    /// not handed out again before frame `due`, or before the card has
    /// room again ([`TextureQueue::room`]). Nothing else of it changes: it
    /// is not a slot "waiting for its memory", and when it is due it has
    /// its old place among the slots never looked at. (It stayed due, so
    /// every pass on a full card looked at the same few hundred slots
    /// again and stopped there, and the slots behind them were never
    /// reached: the ones whose host copy exists and only wants bringing up
    /// to date, and the ones whose memory went, which is what lets host
    /// copies go and makes room.)
    fn hold(&mut self, index: u32, write: u64, due: u64) {
        if let Some(w) = self.same(index, write) {
            w.due = w.due.max(due);
            self.held.insert(index, write);
        }
    }

    /// The card has room again at `frame`: the slots held back for lack of
    /// it are due now, as if they had never been held. Returns how many.
    fn room(&mut self, frame: u64) -> usize {
        let held = std::mem::take(&mut self.held);
        let mut back = 0;
        for (index, write) in held {
            if let Some(w) = self.same(index, write) {
                w.due = w.due.min(frame);
                back += 1;
            }
        }
        back
    }

    /// Slot `index` was uploaded with `mapped` bytes of its memory there,
    /// not all of it: looked at again from frame `due`.
    fn partly(&mut self, index: u32, write: u64, due: u64, mapped: u64) {
        if let Some(w) = self.same(index, write) {
            (w.due, w.looks, w.mapped) = (due, 0, mapped.max(1));
        }
    }

    /// Slot `index` was uploaded whole from memory `at` (address, bytes)
    /// with fingerprint `print`: looked at again from frame `due`, for a
    /// title that fills a texture's memory after it wrote the view (the
    /// `looks`-th such look; `uploaded` is the upload's frame).
    #[allow(clippy::too_many_arguments)]
    fn recheck(&mut self, index: u32, write: u64, due: u64, at: (u64, u64), print: u64, looks: u8, uploaded: u64) {
        if let Some(w) = self.same(index, write) {
            (w.due, w.looks, w.mapped) = (due, 1, 0);
            w.checked = (at.0, at.1, print, looks, uploaded);
        }
    }

    /// Of the slots `indices`, the ones that wait for their upload, due or
    /// not and held or not, each with its write number as
    /// [`TextureQueue::due`] hands it out: for a pass that has to bring
    /// those very slots up to date now (`crate::draw::State::bake_sources`).
    /// Not the ones uploaded whole that wait for another look.
    fn queued(&self, indices: &[u32]) -> Vec<(u32, u64)> {
        indices
            .iter()
            .filter_map(|&index| self.slots.get(&index).filter(|w| w.checked.2 == 0).map(|w| (index, w.write)))
            .collect()
    }

    /// Puts the slots `indices` into the queue as written in `frame` and
    /// due at once, unless they wait in it for their upload already: for
    /// texture views a shader is about to pick by index whose host slot
    /// shows nothing and which nothing would bring up to date (a view the
    /// spans took for stale when the title wrote a newer one of memory it
    /// clashes with, [`Spans::note`], and which the title reads all the
    /// same). One uploaded whole that waits for another look is put back
    /// too: that look would find its memory unchanged and leave it.
    fn requeue(&mut self, indices: &[u32], frame: u64) {
        for &index in indices {
            if self.slots.get(&index).is_none_or(|w| w.checked.2 != 0) {
                self.written(index, frame, frame, false);
            }
        }
    }

    /// What [`TextureQueue::recheck`] noted of slot `index`, if it is
    /// waiting for such a look.
    fn checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64)> {
        self.slots.get(&index).map(|w| w.checked).filter(|c| c.2 != 0)
    }

    /// The memory slot `index`'s texture lies in was mapped, unmapped or
    /// written in `frame`: the slot is looked at from frame `due` as one
    /// written now, whatever was known of it (a pass at work on it does
    /// not take it out).
    fn changed(&mut self, index: u32, frame: u64, due: u64) {
        self.writes += 1;
        let write = self.writes;
        let due = self.slots.get(&index).map_or(due, |w| w.due.min(due));
        self.slots.insert(index, Waiting { due, written: frame, write, looks: 0, mapped: 0, checked: (0, 0, 0, 0, 0) });
    }

    /// Bytes of slot `index`'s memory that were mapped at its last upload
    /// (0: not uploaded, or all of it was).
    fn mapped(&self, index: u32) -> u64 {
        self.slots.get(&index).map_or(0, |w| w.mapped)
    }

    /// For the frame line: slots in the queue; of them due at `frame`;
    /// waiting for their memory (looked at, never uploaded); uploaded in
    /// part; and the frames the oldest due one has waited since its write.
    fn census(&self, frame: u64) -> [u64; 5] {
        let mut c = [self.slots.len() as u64, 0, 0, 0, 0];
        for w in self.slots.values() {
            if w.mapped > 0 {
                c[3] += 1;
            } else if w.looks > 0 {
                c[2] += 1;
            }
            if w.due <= frame {
                c[1] += 1;
                c[4] = c[4].max(frame.saturating_sub(w.written));
            }
        }
        c
    }
}

/// Whether `view` is of a texture the title may fill itself: a texture it
/// placed in memory, or a texture object.
pub(crate) fn is_texture_view(view: &View) -> bool {
    match view {
        View::Placed(false, resource, _) => resource[0] != 1,
        View::Shader(r, _) => crate::resource::buffer_bytes(*r as crate::object::This).is_none(),
        _ => false,
    }
}

/// Buffer views left null because the host would refuse them
/// ([`buffer_view_ok`]), since the start.
pub(crate) static REFUSED_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the host device is gone, and why (the first time it is asked
/// after that): for passes that make many views, to name the one that did
/// it.
pub(crate) fn device_removed() -> Option<String> {
    let host = host()?;
    // SAFETY: a plain query.
    let reason = unsafe { host.device.GetDeviceRemovedReason() };
    reason.err().map(|e| e.to_string())
}

/// Writes of title view-heap slots with a placed texture view and with a
/// view of a texture object, since the start (diagnostic counts).
/// Slots asked again by [`HostHeap::texture_slots_blank`] since the start:
/// shown with no level judged held (Z), null in no queue (N).
#[cfg(feature = "diagnostics")]
pub(crate) static REASKED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
pub(crate) static PLACED_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static OBJECT_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Bytes per element of a buffer view, as the console's descriptor holds
/// them for indexed reads (structured: the stride; raw: 1, the index is the
/// byte; typed: the format's); `None` if `view` is not a buffer view.
fn view_stride(view: &View) -> Option<u32> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32; 10], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => {
            (d[..10].try_into().ok()?, *unordered)
        }
        _ => return None,
    };
    // SAFETY: buffer views' union members.
    let (stride, raw, format) = unsafe {
        if unordered {
            let d = uav_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, d.Format)
        } else {
            let d = srv_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, d.Format)
        }
    };
    Some(if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        crate::resource::element(format.0 as u32).map_or(0, |(bytes, _)| bytes as u32)
    })
}

/// Host heaps' GPU ranges (start, bytes, bytes per slot, sampler), for
/// device-removed reports: a shader indexing a heap past its end faults.
static GPU_RANGES: Mutex<Vec<(u64, u64, u64, bool)>> = Mutex::new(Vec::new());

/// For device-removed reports: where host GPU address `va` lies against
/// the host descriptor heaps.
pub(crate) fn near_heaps(va: u64) -> String {
    let ranges = GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    for &(start, bytes, step, sampler) in ranges.iter() {
        let kind = if sampler { "sampler" } else { "view" };
        let place = if va < start {
            format!("{:#x} below", start - va)
        } else if va < start + bytes {
            format!("inside, slot {}", (va - start) / step)
        } else {
            format!("{:#x} past its end (slot {})", va - start - bytes, (va - start) / step)
        };
        text.push_str(&format!("; {kind} heap {start:#x}+{bytes:#x}: {place}"));
    }
    text
}

/// The host's limit for shader-visible view heaps on resource binding
/// tiers 1 and 2; tier 3 hardware may take more.
const PORTABLE_VIEWS: u32 = 1_000_000;

/// The size of every host view heap on a host that takes more than
/// [`PORTABLE_VIEWS`] (AMD): the title's heap (a little over 1,000,000
/// views in the retail game) plus [`DYNAMIC`] fits with room to spare, and
/// the last slot is the null slot every view index at or past it reads.
const UNCAPPED_VIEWS: u32 = 1 << 21;

/// Picks, once, the null slot at the end of every host view heap and tells
/// the translator now (`set_view_heap_limit`) instead of when the title's
/// heap is made: a shader keeps the limit it was translated with, and the
/// title makes 25 pipelines (their shaders translated at once) before it
/// makes its view heap. Called before a shader is translated and before a
/// view heap is made.
///
/// Every host clamps. A host that caps view heaps at [`PORTABLE_VIEWS`]
/// (NVIDIA) hung on a view index past the heap; one that does not (AMD
/// RDNA3, RX 7900 XT) took a page fault and removed the device on entering
/// the world: a compute program read view slot 16,777,088 (0xffff80) of a
/// heap of 1,507,328, past its end. Unclamped, that index is undefined on
/// any host.
pub(crate) fn probe_view_limit() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let Some(host) = host() else { return };
        let fits = |count: u32| {
            // SAFETY: plain heap creation; the heap is released at once.
            let made: windows::core::Result<ID3D12DescriptorHeap> = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            };
            made.is_ok()
        };
        let views = if fits(UNCAPPED_VIEWS) {
            UNCAPPED_VIEWS
        } else {
            PORTABLE_VIEWS
        };
        tracing::info!(
            views,
            "host view heaps hold {views} views; view indices are clamped to the null slot at the end from the first shader on"
        );
        victory_shader::emit::set_view_heap_limit(views - 1);
    });
}

/// Slots past the title's in a view heap, for tables a draw needs made
/// afresh (constant buffers copied per draw). A list holds the slots it
/// took until it is reset (its submissions have run) or released.
/// 2^16 ran out in the world ("no free dynamic descriptor slots", run 11;
/// upstream PR #336 takes 2^18). On a host heap capped at 1,000,000 views
/// (NVIDIA) these come out of the title's slots, whose highest seen is
/// about 720,000: 2^17 left 868,000 of them, and ran out in the opening
/// cutscene (a frame asks for up to 16,000 tables while the frame before
/// still holds its own; a draw refused its table read slots never made
/// for it, and the card stopped within frames). 2^18 leaves 737,000; a
/// table past them is made afresh in these slots like any other.
pub(crate) const DYNAMIC: u32 = 1 << 18;

/// `VICTORY_TABLE_ROOM`: whether a list waits, before it records, until the ring of dynamic slots has room for what
/// its recordings took before ([`room_wait`]; `=1`), only counts the lists that would have waited (`check`), or
/// neither (unset, as before). 0 off, 1 on, 2 check.
///
/// Why: in the owner's open-world session the ring ran dry and every draw whose table found no room was dropped
/// (580,059 tables in 30 minutes: shadow maps, the world's surfaces, trees, lighting passes). A frame there asks up
/// to 219,869 slots with about 2.2 frames' tables alive, the cell 54,738 (`face\OWNER_BUGS_map.md` 2.1). Slots come
/// back when a list's flight lands, so a wait for room must stand where slots are taken: before a list records, on
/// its own thread, holding no lock of ours (`face\DESIGN_table_room.md`, the lock order in its section 3).
///
/// What is the same: every command recorded and every table made; only when a list starts recording changes. A
/// table still refused keeps the draw dropped as before, counted ([`ROOM_STATS`]`[7]`).
pub(crate) fn table_room() -> u8 {
    #[cfg(test)]
    if let Some(mode) = TEST_ROOM.get() {
        return mode;
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("VICTORY_TABLE_ROOM").as_deref().map(str::trim) {
            Ok("1") => 1,
            Ok("check") => 2,
            _ => 0,
        };
        if mode != 0 {
            tracing::info!(
                mode = if mode == 1 { "1" } else { "check" },
                "a list waits before it records until the ring of table slots has room for what it took before (VICTORY_TABLE_ROOM; check: counts only)"
            );
        }
        mode
    })
}

#[cfg(test)]
thread_local! {
    static TEST_ROOM: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// Tests: what [`in_air`] answers (0: the line's own answer, 1: nothing in the air, 2: something).
#[cfg(test)]
static TEST_AIR: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

// Tests: the free count of the test's own heap, read by `ring_free` on that thread in place of
// `RING_FREE`, which every test that takes slots changes.
#[cfg(test)]
thread_local! {
    static TEST_RING: std::cell::Cell<Option<*const std::sync::atomic::AtomicU32>> = const { std::cell::Cell::new(None) };
}

/// The free slots of the ring ([`RING_FREE`]).
fn ring_free() -> u32 {
    #[cfg(test)]
    if let Some(free) = TEST_RING.get() {
        // SAFETY: set by a test to its own heap's count, cleared before the heap goes.
        return unsafe { (*free).load(Ordering::Relaxed) };
    }
    RING_FREE.load(Ordering::Relaxed)
}

/// Slots promised to lists being recorded ([`room_wait`]) and not yet taken by their tables.
static PROMISED: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);

/// The free slots of the ring lists take from: the view heap that last took, gave back or was made with slots
/// ([`HostHeap::dynamic`], [`HostHeap::release`]); the title records into one view heap at a time.
static RING_FREE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(DYNAMIC - 1);

/// Taken by [`room_wait`] alone, with nothing else of ours held. Its condvar is told when slots are given back,
/// without any lock (`face\DESIGN_table_room.md` section 3).
static ROOM: Mutex<()> = Mutex::new(());
static ROOM_FREED: std::sync::Condvar = std::sync::Condvar::new();

/// Lists waiting in [`room_wait`] now: [`HostHeap::release`] tells [`ROOM_FREED`] only when there are some.
static ROOM_WAITERS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The longest a list waits for room before it records all the same.
const ROOM_MOST: std::time::Duration = std::time::Duration::from_millis(250);

/// Since the last line ([`room_line`]): 0 lists promised slots; 1 lists that waited for room (`=1`) or would have
/// (`check`); 2 microseconds waited, all threads; 3 the longest wait in microseconds; 4 lists let in with no room
/// and nothing in the air that could give slots back; 5 lists let in after [`ROOM_MOST`]; 6 the most slots promised
/// at once. 7: tables refused for want of slots since the start, in every mode: not made, after any wait
/// ([`HostHeap::table_slots`]).
pub(crate) static ROOM_STATS: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// Whether a list that wants `wanted` slots has room: the free slots less those promised to lists recording now.
fn room_for(free: u32, promised: i64, wanted: u32) -> bool {
    i64::from(free) - promised.max(0) >= i64::from(wanted)
}

/// What a list remembers of the slots its recordings took: the most, less an eighth each recording.
pub(crate) fn room_most(old: u32, taken: u32) -> u32 {
    taken.max(old - old / 8)
}

/// Whether anything will give slots back without the title: what is in the air (`crate::host::tables_in_air`), or
/// parts our submit thread is about to send (`crate::queue::sends_coming`; not parts it left behind a wait not met).
/// For [`room_wait`] and [`HostHeap::table_slots`].
fn in_air() -> bool {
    #[cfg(test)]
    {
        match TEST_AIR.load(Ordering::Relaxed) {
            1 => return false,
            2 => return true,
            _ => {}
        }
    }
    crate::host::tables_in_air() || crate::queue::sends_coming()
}

/// Before a list records ([`table_room`]): with `=1` waits until the ring has room for `wanted` slots (what the
/// list took before), until nothing in the air could give slots back, or [`ROOM_MOST`]; then promises them.
/// Returns the promise, for the list's state (`crate::draw::State::room_promise`; [`room_taken`], [`room_end`]).
/// Called by the title's thread at the top of its `Reset`, holding nothing of ours; takes [`ROOM`], and under it
/// the line's lock briefly, only when there is no room.
pub(crate) fn room_wait(wanted: u32) -> u32 {
    let mode = table_room();
    if mode == 0 || wanted == 0 {
        return 0;
    }
    use std::sync::atomic::Ordering::Relaxed;
    let mut guard = ROOM.lock().unwrap_or_else(|e| e.into_inner());
    if !room_for(ring_free(), PROMISED.load(Relaxed), wanted) {
        if !in_air() {
            ROOM_STATS[4].fetch_add(1, Relaxed);
        } else if mode == 2 {
            ROOM_STATS[1].fetch_add(1, Relaxed);
        } else {
            ROOM_STATS[1].fetch_add(1, Relaxed);
            ROOM_WAITERS.fetch_add(1, Relaxed);
            let started = std::time::Instant::now();
            loop {
                let left = ROOM_MOST.saturating_sub(started.elapsed());
                if left.is_zero() {
                    ROOM_STATS[5].fetch_add(1, Relaxed);
                    break;
                }
                // In slices: a release between the look and the wait is seen at the next slice.
                guard = ROOM_FREED
                    .wait_timeout(guard, left.min(std::time::Duration::from_millis(2)))
                    .unwrap_or_else(|e| e.into_inner())
                    .0;
                if room_for(ring_free(), PROMISED.load(Relaxed), wanted) {
                    break;
                }
                if !in_air() {
                    ROOM_STATS[4].fetch_add(1, Relaxed);
                    break;
                }
            }
            ROOM_WAITERS.fetch_sub(1, Relaxed);
            let us = started.elapsed().as_micros() as u64;
            ROOM_STATS[2].fetch_add(us, Relaxed);
            ROOM_STATS[3].fetch_max(us, Relaxed);
        }
    }
    let promised = PROMISED.fetch_add(i64::from(wanted), Relaxed) + i64::from(wanted);
    drop(guard);
    ROOM_STATS[0].fetch_add(1, Relaxed);
    ROOM_STATS[6].fetch_max(promised.max(0) as u64, Relaxed);
    wanted
}

/// A table took `n` slots: they count against its list's promise `left` ([`room_wait`]).
pub(crate) fn room_taken(left: &mut u32, n: u32) {
    if *left == 0 {
        return;
    }
    let k = n.min(*left);
    *left -= k;
    PROMISED.fetch_sub(i64::from(k), Ordering::Relaxed);
}

/// What a list did not take of its promise goes back: at its close, its reset, the drop of its state.
pub(crate) fn room_end(left: &mut u32) {
    if *left == 0 {
        return;
    }
    PROMISED.fetch_sub(i64::from(*left), Ordering::Relaxed);
    *left = 0;
}

/// The line beside the frame-rate line, each reading while [`table_room`] or [`table_wait`] is set or once a table
/// was refused, per frame over the reading's `frames`, with each count in all beside it. The two ways a list starts
/// without room (nothing in the air, the cap) have their own counts; so has each way a refused table ends.
pub(crate) fn room_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let refused = ROOM_STATS[7].load(Relaxed);
    let (room, wait) = (table_room(), table_wait());
    if room == 0 && wait == 0 && refused == 0 {
        return;
    }
    let s: Vec<u64> = ROOM_STATS[..7].iter().map(|a| a.swap(0, Relaxed)).collect();
    let w: Vec<u64> = WAIT_STATS.iter().map(|a| a.swap(0, Relaxed)).collect();
    let f = frames.max(1.0);
    let per = |n: u64| n as f64 / f;
    let named = |mode: u8| match mode {
        1 => "1",
        2 => "check",
        _ => "unset",
    };
    // The asked sizes of the tables refused at their first ask: whether pieces matter only for long tables.
    #[cfg(feature = "diagnostics")]
    let sizes = format!("; the sizes they asked, by powers of two (1, 2-3, 4-7, ... 512-1023, 1024 and more): {:?}", &w[7..18]);
    #[cfg(not(feature = "diagnostics"))]
    let sizes = String::new();
    tracing::info!(
        "table room (VICTORY_TABLE_ROOM={}, VICTORY_TABLE_WAIT={}), a frame over {:.0} frames: lists promised slots {:.1} ({}); {} for room {:.2} ({}), {:.2} ms a frame on all threads, the longest wait {:.1} ms; let in with no room and nothing in the air {:.2} ({}); let in after {} ms {:.2} ({}); the most slots promised at once {}; tables that found no slot at their first ask {:.2} ({}): {} {:.2} ({}), {:.2} ms a frame on all threads, the longest wait {:.1} ms; not made with nothing in the air {:.2} ({}), with the ring dry since a wait ran out {:.2} ({}), after {} ms {:.2} ({}){}{}; tables refused for want of slots since the start: {}",
        named(room),
        named(wait),
        frames,
        per(s[0]),
        s[0],
        if room == 2 { "would have waited" } else { "waited" },
        per(s[1]),
        s[1],
        s[2] as f64 / 1000.0 / f,
        s[3] as f64 / 1000.0,
        per(s[4]),
        s[4],
        ROOM_MOST.as_millis(),
        per(s[5]),
        s[5],
        s[6],
        per(w[0]),
        w[0],
        if wait == 2 { "would have waited" } else { "made after a wait" },
        per(w[1]),
        w[1],
        w[2] as f64 / 1000.0 / f,
        w[3] as f64 / 1000.0,
        per(w[4]),
        w[4],
        per(w[5]),
        w[5],
        TABLE_MOST.as_millis(),
        per(w[6]),
        w[6],
        if wait == 1 { " (MUST BE 0)" } else { "" },
        sizes,
        refused,
    );
}

/// `VICTORY_TABLE_RING=<slots>` (diagnostics builds only): the ring of dynamic slots cut to its first `slots`
/// (1,024 to 262,143), so that a test scene runs it dry as the open world does: the proof of [`table_room`].
/// Never for play: without `VICTORY_TABLE_ROOM=1` it drops draws. So it acts only together with
/// `VICTORY_TABLE_RING_PROOF=1`, which only a queue run sets: the owner's launcher runs a diagnostics build, and one
/// stray line must not make his game drop draws. Alone, it is refused with a warning.
#[cfg(feature = "diagnostics")]
fn table_ring() -> Option<u32> {
    let n: u32 = std::env::var("VICTORY_TABLE_RING").ok()?.trim().parse().ok()?;
    if std::env::var_os("VICTORY_TABLE_RING_PROOF").is_none_or(|v| v != "1") {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!("VICTORY_TABLE_RING refused: it cuts the ring of table slots only with VICTORY_TABLE_RING_PROOF=1, which only a queue run sets")
        });
        return None;
    }
    (1024..DYNAMIC).contains(&n).then_some(n)
}

/// What a list knows of its recordings before its first close (`crate::list`'s `took`).
pub(crate) const NO_HISTORY: u32 = u32::MAX;

/// A mean of what lists' recordings took, a sixteenth each close ([`room_learn`]): what a list with no recording
/// yet asks room for.
static MEAN_TOOK: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// What a list asks room for before it records ([`room_wait`]): the most its recordings took (less an eighth a
/// recording, [`room_most`]) and a quarter more. A quarter, because a list grows as the view moves into a denser
/// place, and asking for last time's figure would ask too little exactly when the ring is tightest: the open world's
/// readings with refusals held 27 % more slots a frame than readings of as many draws without
/// (`face\BUDGET_open_world.md` 2b, "fresh tables: new places"). A list with no recording yet asks the lists' mean.
pub(crate) fn room_wanted(took: u32) -> u32 {
    if took == NO_HISTORY {
        MEAN_TOOK.load(Ordering::Relaxed)
    } else {
        took.saturating_add(took / 4)
    }
}

/// A list's recording took `taken` slots: into the lists' mean ([`MEAN_TOOK`]).
pub(crate) fn room_learn(taken: u32) {
    let _ = MEAN_TOOK.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |old| Some(old - old / 16 + taken / 16));
}

/// Whether a table refused its slots waits for slots given back before its draw is dropped (`VICTORY_TABLE_WAIT`):
/// `1` waits ([`HostHeap::table_slots`]), `check` counts the tables that would have waited, neither (unset, as
/// before). 0 off, 1 on, 2 check.
///
/// Why: with `VICTORY_TABLE_ROOM=1` the ring cut to 98,304 slots still refused 664,248 tables in the cell (fps-next's
/// tr2, 11-27), 58 % of them with enough slots free but lying apart: room counted in slots cannot see runs. A table
/// that waits until slots come back gets its run when the lists around its pieces land
/// (`face\DESIGN_table_room.md` section 10). The idea, a refused table that waits for landings off the submission
/// lock, is fxceless's (victory-fork a0767765, `VICTORY_DYNAMIC_WAIT`, GPL-3.0); written anew here for this tree,
/// which drops such a draw at once: a cap with the ring then marked dry, a wait for slots given back rather than for
/// flights marked landed, and the submit thread's parts counted as coming.
///
/// What is the same: every command recorded, every table made as before; a table that would have been refused may be
/// made later in its list's recording, on that list's own thread. A table not made still drops its draw.
pub(crate) fn table_wait() -> u8 {
    #[cfg(test)]
    if let Some(mode) = TEST_WAIT.get() {
        return mode;
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("VICTORY_TABLE_WAIT").as_deref().map(str::trim) {
            Ok("1") => 1,
            Ok("check") => 2,
            _ => 0,
        };
        if mode != 0 {
            tracing::info!(
                mode = if mode == 1 { "1" } else { "check" },
                most_ms = TABLE_MOST.as_millis() as u64,
                "a table refused its slots waits for slots given back before its draw is dropped (VICTORY_TABLE_WAIT; check: counts only)"
            );
        }
        mode
    })
}

#[cfg(test)]
thread_local! {
    static TEST_WAIT: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
    static TEST_MOST: std::cell::Cell<Option<std::time::Duration>> = const { std::cell::Cell::new(None) };
}

/// The longest a refused table waits ([`table_wait`]): past any card backlog (the line holds about two frames).
const TABLE_MOST: std::time::Duration = std::time::Duration::from_millis(250);

/// [`TABLE_MOST`]; a test cuts it.
fn table_most() -> std::time::Duration {
    #[cfg(test)]
    if let Some(most) = TEST_MOST.get() {
        return most;
    }
    TABLE_MOST
}

/// Taken only around the wait of a refused table, with nothing taken under it. Its condvar is told, with no lock,
/// once a batch of landed lists has given its slots back ([`slots_freed`]); other gives back are seen at the next
/// slice. Not told at each release: a landed list gives back hundreds of tables, and every waiter woken asks again
/// under the ring's lock, which every recording thread needs.
static SLOTS: Mutex<()> = Mutex::new(());
static SLOTS_FREED: std::sync::Condvar = std::sync::Condvar::new();

/// Refused tables waiting now: [`slots_freed`] tells [`SLOTS_FREED`] only when there are some.
static SLOT_WAITERS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Since the last line ([`room_line`]): 0 tables that found no slot at their first ask; 1 of them made after a wait
/// (`=1`) or that would have waited (`check`); 2 microseconds waited, all threads; 3 the longest wait in microseconds.
/// Not made: 4 nothing could give slots back (or the asking thread is the one sending them), 5 the ring dry since a
/// wait ran out, 6 after [`TABLE_MOST`] with slots still coming (with `=1` it MUST BE 0). 7-17, diagnostics builds:
/// the asked sizes of the tables refused at their first ask, by powers of two (1, 2-3, 4-7, ... 512-1023, 1024 and
/// more).
pub(crate) static WAIT_STATS: [std::sync::atomic::AtomicU64; 18] = [const { std::sync::atomic::AtomicU64::new(0) }; 18];

/// A batch of landed lists has given its slots back (`crate::host`'s `land`): refused tables waiting ask again.
pub(crate) fn slots_freed() {
    if SLOT_WAITERS.load(Ordering::Relaxed) > 0 {
        SLOTS_FREED.notify_all();
    }
}

impl HostHeap {
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Self> {
        let host = host()?;
        let kind = if sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        let make = |count: u32| -> windows::core::Result<ID3D12DescriptorHeap> {
            // SAFETY: plain heap creation.
            unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            }
        };
        let extra = if sampler { 0 } else { DYNAMIC };
        // A view heap ends at the null slot shaders clamp view indices to
        // (`probe_view_limit`), whatever the title's own count: the title's
        // slots, then the dynamic ones, then null up to and with that slot.
        if !sampler {
            probe_view_limit();
        }
        let null = if sampler {
            0
        } else {
            victory_shader::emit::view_heap_limit()
        };
        let (heap, count, size) = if null == 0 {
            match make(count + extra) {
                Ok(heap) => (heap, count, count + extra),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "no host descriptor heap");
                    return None;
                }
            }
        } else {
            let size = null + 1;
            let fitted = if count + extra <= null {
                count
            } else {
                // shortcut: descriptors past the host's limit are left out; a title that reaches
                // them needs remapping. They read the null slot instead.
                tracing::warn!(count, "host view heap capped at {size}; views past it read a null slot");
                null - extra
            };
            match make(size) {
                Ok(heap) => (heap, fitted, size),
                Err(e) => {
                    tracing::warn!(error = %e, count, size, "no host view heap");
                    return None;
                }
            }
        };
        // SAFETY: a live heap.
        let (cpu, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(kind),
            )
        };
        tracing::debug!(count, sampler, "host descriptor heap");
        // The last slot stays null: what shaders read for an index past the heap.
        let mut taken = vec![false; DYNAMIC as usize];
        taken[DYNAMIC as usize - 1] = true;
        // SAFETY: a live shader-visible heap.
        let gpu = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner()).push((
            gpu,
            u64::from(size) * u64::from(step),
            u64::from(step),
            sampler,
        ));
        let strides = (!sampler)
            .then(|| {
                let bytes = u64::from(victory_shader::emit::SLOT_STRIDES_DWORDS) * 4;
                let (buffer, data) = host.upload_buffer(bytes)?;
                // SAFETY: the buffer's whole mapping; a live buffer.
                let gpu = unsafe {
                    std::ptr::write_bytes(data, 0, bytes as usize);
                    buffer.GetGPUVirtualAddress()
                };
                crate::host::name(&buffer, || "element strides by view heap slot".to_owned());
                Some((buffer, gpu, data as usize))
            })
            .flatten();
        let h = HostHeap {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            heap,
            cpu,
            step,
            count,
            dynamic: extra,
            sampler,
            made: Mutex::new(vec![0; count as usize]),
            made_now: (0..count).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            copied: Mutex::new(Vec::new()),
            kept: (0..KEPT_PIECES)
                .map(|_| Mutex::new(vec![None; (count + extra).div_ceil(KEPT_PIECES) as usize]))
                .collect(),
            kept_one: Mutex::new(()),
            next: Mutex::new((0, taken)),
            free: std::sync::atomic::AtomicU32::new(DYNAMIC - 1),
            too_long: std::sync::atomic::AtomicU32::new(u32::MAX),
            releases: std::sync::atomic::AtomicU64::new(0),
            dry_at: std::sync::atomic::AtomicU64::new(u64::MAX),
            strides,
            buffers: Mutex::default(),
            changed: Mutex::default(),
            textures: Mutex::default(),
            tabled: (0..if sampler { 0 } else { count })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            stale_at: (0..if sampler { 0 } else { count })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            stale_line: Mutex::default(),
            tabled_blocks: (0..if sampler { 0 } else { count / TABLED_BLOCK + 1 })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            tabled_ever: (0..if sampler { 0 } else { count / TABLED_BLOCK + 1 })
                .map(|_| std::sync::atomic::AtomicU8::new(0))
                .collect(),
            table_slots: std::sync::OnceLock::new(),
            placed: {
                let spans = std::sync::Arc::<Mutex<Spans>>::default();
                if !sampler {
                    PLACED_SPANS
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(std::sync::Arc::downgrade(&spans));
                }
                spans
            },
        };
        // A slot never written is undefined: shaders reading one (a slot
        // the title wrote in a way we do not know, or a table entry no
        // used-resource entry names) read a wild address. Every slot starts
        // null instead.
        let started = std::time::Instant::now();
        if let Err(e) = h.fill_null(kind, size) {
            tracing::warn!(error = %e, "host descriptor heap not made null");
        }
        tracing::debug!(ms = started.elapsed().as_millis(), "host descriptor heap made null");
        if !sampler {
            RING_FREE.store(h.free.load(Ordering::Relaxed), Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            if let Some(slots) = table_ring() {
                h.cut_ring(slots);
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::warn!(
                        slots,
                        "the ring of table slots is cut to {slots} of {DYNAMIC} for a test (VICTORY_TABLE_RING with VICTORY_TABLE_RING_PROOF=1): without VICTORY_TABLE_ROOM=1 draws are dropped"
                    )
                });
            }
            #[cfg(not(feature = "diagnostics"))]
            if std::env::var_os("VICTORY_TABLE_RING").is_some() {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| tracing::warn!("VICTORY_TABLE_RING is for diagnostics builds only: ignored"));
            }
        }
        Some(h)
    }

    /// Makes the first `total` slots null: one null slot in a CPU-side heap,
    /// doubled by copies to a block, the block copied over the heap.
    fn fill_null(&self, kind: D3D12_DESCRIPTOR_HEAP_TYPE, total: u32) -> windows::core::Result<()> {
        const BLOCK: u32 = 1 << 16;
        let Some(host) = host() else { return Ok(()) };
        // SAFETY: plain heap creation and copies inside live heaps.
        unsafe {
            let block: ID3D12DescriptorHeap =
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: BLOCK,
                    ..Default::default()
                })?;
            let start = block.GetCPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + (i * self.step) as usize,
            };
            if self.sampler {
                null_sampler(start);
            } else {
                null_view(start);
            }
            let mut filled = 1;
            while filled < BLOCK {
                let n = filled.min(BLOCK - filled);
                host.device.CopyDescriptorsSimple(n, at(filled), start, kind);
                filled += n;
            }
            let mut done = 0;
            while done < total {
                let n = BLOCK.min(total - done);
                host.device.CopyDescriptorsSimple(n, self.cpu(done), start, kind);
                done += n;
            }
        }
        Ok(())
    }

    /// A plain point sampler at slot `index`, for sampler slots without a
    /// view.
    fn null_sampler(&self, index: u32) {
        null_sampler(self.cpu(index));
    }
}

/// A sampler heap of our own, one slot holding a plain point sampler: bound
/// on a host list whose title binds no sampler heap, when asked
/// (`crate::draw`'s `samplers_ours`; after upstream VIctory e53474cd). Every
/// root signature of ours says its sampler heap is indexed directly, and
/// D3D12 wants one bound before such a signature is set. Made at its first
/// use, kept for the process's life.
pub(crate) fn fallback_samplers() -> Option<&'static HostHeap> {
    static HEAP: std::sync::OnceLock<Option<HostHeap>> = std::sync::OnceLock::new();
    HEAP.get_or_init(|| {
        let heap = HostHeap::new(true, 1)?;
        null_sampler(heap.cpu(0));
        Some(heap)
    })
    .as_ref()
}

/// A plain point sampler at `at`.
fn null_sampler(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        ..Default::default()
    };
    // SAFETY: a slot of a sampler heap of ours.
    unsafe { host.device.CreateSampler(&desc, at) };
}

impl HostHeap {
    /// `n` consecutive free dynamic slots (view heaps only), taken until
    /// [`HostHeap::release`]: the first's index. A table asks through
    /// [`HostHeap::table_slots`], which may wait and ask again.
    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        self.take(n, true)
    }

    /// [`HostHeap::dynamic`]. `counted`: a table's first ask, the one the
    /// refusals by cause ([`DYNAMIC_WHY`]) and the asks count; a wait's
    /// asks again are not counted there ([`HostHeap::table_slots`]).
    fn take(&self, n: u32, counted: bool) -> Option<u32> {
        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        if counted {
            crate::copystat::add(crate::copystat::C::DynamicAsked, 1);
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = counted;
        let mut guard = locked(&self.next, 13);
        let (next, taken) = &mut *guard;
        let free = self.free.load(std::sync::atomic::Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        DYNAMIC_LOW.fetch_min(free, std::sync::atomic::Ordering::Relaxed);
        let room = free >= n;
        let enough = room && n < self.too_long.load(std::sync::atomic::Ordering::Relaxed);
        let n = n as usize;
        // Search from `next` on, then from the start and on past `next` by
        // n - 1 slots: a free run that lies across `next` is found only
        // there (the first part sees its end, the second its start; upstream
        // c1c32819e9). Without that such a table was refused with room for
        // it, and `too_long` then refused every table as long until the
        // next release.
        let (cursor, end) = (*next as usize, self.dynamic as usize);
        let starts = (cursor..end).chain(0..(cursor + n - 1).min(end));
        let mut run = 0;
        let mut found = None;
        let mut last = usize::MAX;
        for (step, at) in starts.enumerate().take(if enough { usize::MAX } else { 0 }) {
            // A run cannot wrap past the end.
            if at != last.wrapping_add(1) {
                run = 0;
            }
            last = at;
            run = if taken[at] { 0 } else { run + 1 };
            if run == n {
                found = Some(at + 1 - n);
                // Past `next` in the second part: a run across it.
                #[cfg(feature = "diagnostics")]
                if step >= end {
                    DYNAMIC_WHY[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                #[cfg(not(feature = "diagnostics"))]
                let _ = step;
                break;
            }
        }
        let Some(first) = found else {
            if enough {
                self.too_long.fetch_min(n as u32, std::sync::atomic::Ordering::Relaxed);
            }
            #[cfg(feature = "diagnostics")]
            if counted {
                DYNAMIC_WHY[if !room {
                    0
                } else if !enough {
                    1
                } else {
                    2
                }]
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            // (Whether the table goes without is [`HostHeap::table_slots`]' to say and count.)
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                if counted {
                    add(C::DynamicRefused, 1);
                }
                add(C::DynamicNs, started.elapsed().as_nanos() as u64);
            }
            return None;
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicNs, started.elapsed().as_nanos() as u64);
        taken[first..first + n].fill(true);
        self.free.fetch_sub(n as u32, std::sync::atomic::Ordering::Relaxed);
        RING_FREE.store(self.free.load(std::sync::atomic::Ordering::Relaxed), std::sync::atomic::Ordering::Relaxed);
        *next = ((first + n) % DYNAMIC as usize) as u32;
        Some(self.count + first as u32)
    }

    /// A table's `n` slots, as [`HostHeap::dynamic`]. Refused, with [`table_wait`] `=1` it waits for slots given back
    /// and asks again ([`HostHeap::wait_for_slots`]): not on the thread that sends submissions, not while the ring is
    /// dry, not when nothing could give slots back. A table given none is counted ([`ROOM_STATS`]`[7]`) and its draw
    /// dropped by the caller. Called under the asking list's state lock and nothing else of ours
    /// (`face\DESIGN_table_room.md` 10.4).
    pub(crate) fn table_slots(&self, n: u32) -> Option<u32> {
        use std::sync::atomic::Ordering::Relaxed;
        // Read before the ask: what is given back after its search is asked for again.
        let mut seen = self.releases.load(Relaxed);
        if let Some(first) = self.take(n, true) {
            return Some(first);
        }
        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        WAIT_STATS[0].fetch_add(1, Relaxed);
        #[cfg(feature = "diagnostics")]
        WAIT_STATS[7 + (n.ilog2() as usize).min(10)].fetch_add(1, Relaxed);
        let found = match table_wait() {
            0 => None,
            mode => {
                if crate::queue::sending_here() || !in_air() {
                    WAIT_STATS[4].fetch_add(1, Relaxed);
                    None
                } else if mode == 2 {
                    WAIT_STATS[1].fetch_add(1, Relaxed);
                    None
                } else if self.dry_at.load(Relaxed) == seen {
                    WAIT_STATS[5].fetch_add(1, Relaxed);
                    None
                } else {
                    self.wait_for_slots(n, &mut seen)
                }
            }
        };
        if found.is_none() {
            ROOM_STATS[7].fetch_add(1, Relaxed);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(n, "no free dynamic descriptor slots: a table is not made"));
        }
        found
    }

    /// [`HostHeap::table_slots`]' wait: asks again each time slots were given back since `seen`, looking in slices
    /// of 2 ms on [`SLOTS_FREED`]. Ends with the slots, when nothing can give slots back any more, or at
    /// [`TABLE_MOST`] (the ring then dry until the next give back, `dry_at`).
    fn wait_for_slots(&self, n: u32, seen: &mut u64) -> Option<u32> {
        use std::sync::atomic::Ordering::Relaxed;
        let most = table_most();
        let started = std::time::Instant::now();
        SLOT_WAITERS.fetch_add(1, Relaxed);
        let found = loop {
            let left = most.saturating_sub(started.elapsed());
            if left.is_zero() {
                self.dry_at.store(*seen, Relaxed);
                WAIT_STATS[6].fetch_add(1, Relaxed);
                break None;
            }
            {
                let guard = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
                // In slices: a give back between this look and the wait is seen at the next slice.
                if self.releases.load(Relaxed) == *seen {
                    drop(
                        SLOTS_FREED
                            .wait_timeout(guard, left.min(std::time::Duration::from_millis(2)))
                            .unwrap_or_else(|e| e.into_inner()),
                    );
                }
            }
            let now = self.releases.load(Relaxed);
            if now != *seen {
                *seen = now;
                if let Some(first) = self.take(n, false) {
                    WAIT_STATS[1].fetch_add(1, Relaxed);
                    break Some(first);
                }
            }
            if !in_air() {
                WAIT_STATS[4].fetch_add(1, Relaxed);
                break None;
            }
        };
        SLOT_WAITERS.fetch_sub(1, Relaxed);
        let us = started.elapsed().as_micros() as u64;
        WAIT_STATS[2].fetch_add(us, Relaxed);
        WAIT_STATS[3].fetch_max(us, Relaxed);
        found
    }

    /// Cuts the ring of dynamic slots to its first `slots`: the rest are taken for good, the title's slots and the
    /// heap's size stay as they are (`VICTORY_TABLE_RING`, diagnostics builds; the tests).
    #[cfg(any(test, feature = "diagnostics"))]
    pub(crate) fn cut_ring(&self, slots: u32) {
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let (next, taken) = &mut *guard;
        let from = (slots as usize).min(taken.len());
        let mut gone = 0;
        for slot in &mut taken[from..] {
            if !*slot {
                *slot = true;
                gone += 1;
            }
        }
        if *next as usize >= from {
            *next = 0;
        }
        self.free.fetch_sub(gone, std::sync::atomic::Ordering::Relaxed);
        RING_FREE.store(self.free.load(std::sync::atomic::Ordering::Relaxed), std::sync::atomic::Ordering::Relaxed);
    }

    /// The title slots this heap has host slots for; fewer than the title's
    /// when the host caps its size.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// This heap's identity ([`NEXT_ID`]): dynamic slots are given back only
    /// to it, never to a heap made later at the same address.
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// The GPU address of the table of element strides by title slot (view
    /// heaps).
    pub(crate) fn strides_gpu(&self) -> Option<u64> {
        self.strides.as_ref().map(|s| s.1)
    }

    /// The table's buffer, for a list to hold.
    pub(crate) fn strides_buffer(&self) -> Option<&ID3D12Resource> {
        self.strides.as_ref().map(|s| &s.0)
    }

    /// Up to `max` title slots whose texture view is due at `frame`, each
    /// with its write number, in the order to serve them
    /// ([`TextureQueue::due`]), and the queue's counts
    /// ([`TextureQueue::census`]).
    pub(crate) fn texture_slots_due(&self, frame: u64, max: usize) -> (Vec<(u32, u64)>, [u64; 5]) {
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        (if max == 0 { Vec::new() } else { textures.due(frame, max) }, textures.census(frame))
    }

    /// See [`TextureQueue::requeue`].
    pub(crate) fn texture_slots_requeue(&self, indices: &[u32], frame: u64) {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).requeue(indices, frame);
    }

    /// See [`TextureQueue::queued`].
    pub(crate) fn texture_slots_queued(&self, indices: &[u32]) -> Vec<(u32, u64)> {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).queued(indices)
    }

    /// Every title slot of the queue that is due at `frame`, and whether
    /// it was uploaded before (in part, or whole and waiting for another
    /// look): for the card accounting line
    /// (`crate::resource::card_accounting`).
    pub(crate) fn texture_slots_all_due(&self, frame: u64) -> Vec<(u32, bool)> {
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures
            .slots
            .iter()
            .filter(|(_, w)| w.due <= frame)
            .map(|(&index, w)| (index, w.mapped > 0 || w.checked.2 != 0))
            .collect()
    }

    /// The texture view of title slot `index` (as handed out with `write`)
    /// was brought up to date: due again from frame `again` (uploaded with
    /// that many bytes of its memory there, not all), or not until the
    /// slot is written again.
    pub(crate) fn texture_slot_done(&self, index: u32, write: u64, again: Option<(u64, u64)>) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        match again {
            Some((frame, mapped)) => textures.partly(index, write, frame, mapped),
            None => textures.done(index, write),
        }
    }

    /// Title slot `index` was uploaded whole: see [`TextureQueue::recheck`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn texture_slot_recheck(
        &self,
        index: u32,
        write: u64,
        due: u64,
        at: (u64, u64),
        print: u64,
        looks: u8,
        uploaded: u64,
    ) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures.recheck(index, write, due, at, print, looks, uploaded);
    }

    /// See [`TextureQueue::checked`].
    pub(crate) fn texture_slot_checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64)> {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).checked(index)
    }

    /// Nothing to upload at title slot `index` now (its memory is not
    /// mapped, or no more of it than before): looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    pub(crate) fn texture_slot_later(&self, index: u32, write: u64, frame: u64, most: u64) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures.later(index, write, frame, most);
    }

    /// See [`TextureQueue::hold`].
    pub(crate) fn texture_slot_held(&self, index: u32, write: u64, due: u64) {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).hold(index, write, due);
    }

    /// See [`TextureQueue::room`].
    pub(crate) fn texture_slots_room(&self, frame: u64) -> usize {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).room(frame)
    }

    /// Bytes of title slot `index`'s memory that were mapped when it was
    /// last uploaded in part (0: not uploaded, or whole).
    pub(crate) fn texture_slot_mapped(&self, index: u32) -> u64 {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).mapped(index)
    }

    /// Takes the ranges of title memory the runtime mapped, unmapped or
    /// wrote since the last call ([`remapped`]) and makes the slots whose
    /// placed texture lies there due from the next frame (by when a write
    /// under way has landed): memory that arrived is uploaded, memory that
    /// went makes the slot null ([`HostHeap::texture_slot_gone`]), and a
    /// texture streamed into the place of another of the same description
    /// is uploaded although no descriptor says so. Slots tables read are
    /// left to their draws. Returns how many slots it made due.
    /// shortcut: the ranges are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    pub(crate) fn texture_slots_remapped(&self, frame: u64) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        self.texture_slots_page_written(frame);
        let ranges = std::mem::take(&mut *REMAPPED.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_in(start, end)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        // A table's slot waits for its draw, as a write of it does: the
        // draw takes it out again. Left out altogether, a slot that shaders
        // also pick by index kept what it showed before.
        let lately: Vec<bool> = slots.iter().map(|&slot| self.tabled_lately(slot, frame)).collect();
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        for (&slot, lately) in slots.iter().zip(lately) {
            textures.changed(slot, frame, frame + if lately { TABLED_GRACE } else { 1 });
        }
        STALE[3].fetch_add(slots.len() as u64, Relaxed);
        slots.len()
    }

    /// Goes on with a look at all of the heap's placed texture views, a
    /// part at a time: a view whose memory is there, whose host slot shows
    /// nothing (or another view) and which is not in the queue will stay
    /// that way until the title writes it again, and a shader that picks it
    /// reads black. One whose memory no newer view describes otherwise goes
    /// back into the queue; the others are counted ([`SWEPT`]).
    /// `VICTORY_TEXTURE_SWEEP=0` turns it off, `count` only counts.
    pub(crate) fn texture_sweep(&self, heap: &super::Heap, frame: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        /// Slots looked at at a time, and the least time between.
        const SLOTS: u32 = 1 << 15;
        const EVERY_MS: u64 = 100;
        static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let mode = *MODE.get_or_init(|| match std::env::var("VICTORY_TEXTURE_SWEEP").as_deref() {
            Ok("0") => 0,
            Ok("count") => 1,
            _ => 2,
        });
        if !self.sampler {
            self.stale_expire();
        }
        if mode == 0 || self.sampler {
            return;
        }
        let now = crate::host::now_ms();
        let Ok(mut sweep) = SWEEP.try_lock() else {
            return;
        };
        if now.saturating_sub(sweep.2) < EVERY_MS {
            return;
        }
        sweep.2 = now;
        let (from, mut counts) = (sweep.0.min(self.count), sweep.1);
        let to = from.saturating_add(SLOTS).min(self.count);
        self.sweep_part(from..to, |index| heap.handle(index), frame, mode == 2, &mut counts);
        sweep.0 = to;
        sweep.1 = counts;
        if to >= self.count {
            for (to, counted) in SWEPT.iter().zip(counts) {
                to.store(counted, Relaxed);
            }
            (sweep.0, sweep.1) = (0, [0; 10]);
        }
    }

    /// [`HostHeap::texture_sweep`] of some slots, `handle` saying where the
    /// title's descriptors lie.
    fn sweep_part(
        &self,
        slots: std::ops::Range<u32>,
        handle: impl Fn(u32) -> Option<u64>,
        frame: u64,
        put_back: bool,
        counts: &mut [u64; 10],
    ) {
        use std::sync::atomic::Ordering::Relaxed;
        /// Put back per part, and only while the queue is shorter than
        /// this: a view the title forgot to clear may be among them, and
        /// the queue serves the newest first.
        const MOST: u32 = 128;
        const SHORT: usize = 4_000;
        let mut back = 0;
        // The slots whose host slot does not show what the title's says.
        let mut unmade = Vec::new();
        {
            let made = self.made.lock().unwrap_or_else(|e| e.into_inner());
            // The memory is the title's, and a heap may be larger than what
            // of it is there: asked once per page.
            let mut page = (u64::MAX, false);
            for index in slots {
                let Some(handle) = handle(index) else {
                    break;
                };
                if page.0 != handle >> 12 {
                    page = (handle >> 12, crate::texture::committed(handle as *const u8, 12));
                }
                if !page.1 {
                    continue;
                }
                // SAFETY: a descriptor slot of the title's heap, there.
                let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                if tag != VIEW_TAG || generation >> super::KIND_SHIFT == super::CONSTANT {
                    continue;
                }
                let key = u64::from(generation) << 32 | u64::from(i);
                let shown = made.get(index as usize).copied().unwrap_or(0);
                if shown == key {
                    counts[0] += 1;
                    counts[1] += 1;
                } else {
                    unmade.push((index, i, generation, shown != 0));
                }
            }
        }
        for (index, i, generation, other) in unmade {
            let Some(View::Placed(false, resource, desc)) = view_at(i, generation) else {
                continue;
            };
            if resource[0] == 1 {
                continue;
            }
            counts[0] += 1;
            let queued = {
                let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
                textures.slots.contains_key(&index)
            };
            if queued {
                counts[2] += 1;
                continue;
            }
            if self.tabled_lately(index, frame) {
                counts[3] += 1;
                continue;
            }
            let start = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            if !crate::texture::committed(start as *const u8, 1) {
                counts[4] += 1;
                continue;
            }
            let (claim, against) = {
                let mut placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
                let Some(bytes) = placed.bytes(&resource) else {
                    continue;
                };
                placed.claim(index, start, start.saturating_add(bytes))
            };
            counts[5 + claim as usize] += 1;
            counts[9] += u64::from(other);
            static SAID: [std::sync::atomic::AtomicU32; 4] = [const { std::sync::atomic::AtomicU32::new(0) }; 4];
            if SAID[claim as usize].fetch_add(1, Relaxed) < 12 {
                let (width, height, format) = (resource[4], resource[6], resource[8]);
                tracing::info!(
                    "a texture view nothing brings up to date: slot {index}, {claim:?}, {width}x{height} f{format} \
                     mips {} at {start:#x}, shows {}; against {against:x?}; its view {:x?}",
                    resource[7] >> 16,
                    if other { "another view" } else { "nothing" },
                    &desc[..10]
                );
            }
            if put_back && back < MOST && matches!(claim, Claim::Own | Claim::Free) {
                let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
                if textures.slots.len() < SHORT {
                    textures.written(index, frame, frame + 1, false);
                    back += 1;
                    SWEPT[10].fetch_add(1, Relaxed);
                }
            }
        }
    }

    /// Takes the ranges of title memory written behind the guards' back
    /// since the last call ([`page_written`]) and finds the slots whose
    /// placed texture holds bytes of them ([`Spans::slots_holding`]). A
    /// slot whose texture was uploaded before the write shows the bytes
    /// from before: with `VICTORY_PAGE_WRITES` (`crate::watch::page_writes`,
    /// bit 2) it is due again [`PAGE_WRITE_AFTER`] frames on, as memory
    /// mapped under it would make it ([`HostHeap::texture_slots_remapped`]);
    /// its host copy exists, so the upload needs no room on the card. A
    /// slot still waiting for its first upload is left as it is: that
    /// upload takes the bytes that are there by then. Slots tables read
    /// are left to their draws. Counted either way; returns how many slots
    /// it made due.
    fn texture_slots_page_written(&self, frame: u64) -> usize {
        let ranges = std::mem::take(&mut *PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        self.slots_written_under(&ranges, frame, crate::watch::page_writes() & 2 != 0)[2]
    }

    /// [`HostHeap::texture_slots_page_written`] for `ranges` (start, end):
    /// the slots that held bytes of them, those of them uploaded before,
    /// and those made due (the latter, if `due`).
    fn slots_written_under(&self, ranges: &[(u64, u64)], frame: u64, due: bool) -> [usize; 3] {
        use std::sync::atomic::Ordering::Relaxed;
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_holding(start, end)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let held = slots.len();
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        // Uploaded before: out of the queue, or in it after an upload (in
        // part, or whole and being looked at again).
        slots.retain(|slot| textures.slots.get(slot).is_none_or(|w| w.mapped > 0 || w.checked.2 != 0));
        PAGE_WRITES[2].fetch_add(held as u64, Relaxed);
        PAGE_WRITES[3].fetch_add(slots.len() as u64, Relaxed);
        if !due {
            return [held, slots.len(), 0];
        }
        for &slot in &slots {
            textures.changed(slot, frame, frame + PAGE_WRITE_AFTER);
        }
        [held, slots.len(), slots.len()]
    }

    /// Whether host slot `index` is made from the very record the title
    /// has at `handle` now. Its host texture then exists (a slot keeps what
    /// it views), so bringing that texture up to date takes no memory of
    /// the card.
    pub(crate) fn texture_slot_made_from(&self, index: u32, handle: u64) -> bool {
        if index >= self.count {
            return false;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        if tag != VIEW_TAG {
            return false;
        }
        // And the slot holds a host resource: a slot is also noted as made
        // from a view the host could not make (`make` gave nothing, the
        // slot is null and keeps nothing). The host copy of such a
        // texture is held by no slot, may have been let go, and would be
        // made anew here, with the card full. `made` first, then `kept`,
        // as `mirror` takes them.
        let made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        made.get(index as usize).is_some_and(|&made| made != 0 && made == key)
            && self.kept[(index % KEPT_PIECES) as usize]
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get((index / KEPT_PIECES) as usize)
                .is_some_and(Option::is_some)
    }

    /// Levels on demand (`crate::tiles`): makes again the host slots of the
    /// placed textures whose first level with memory changed since the
    /// last call ([`levels_changed`]), each from the view it was made
    /// from, so that it shows the texture from that level ([`make`]). Only
    /// slots that are made; a slot draws read through a table is made by
    /// its draw. Returns how many it made.
    /// shortcut: the starts are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    /// Levels on demand (`crate::tiles`): the card has room, so the slots
    /// of up to [`Self::WAITING_A_PASS`] placed textures whose upload left
    /// a held level without tiles at least a second ago
    /// ([`levels_waiting`]) are due again from the next frame, as memory
    /// mapped under them would make them
    /// ([`HostHeap::texture_slots_remapped`]): the upload then gives the
    /// level its tiles. To be called only while the card has room: without
    /// it the upload would give nothing again. Slots tables read are left
    /// to their draws (`texture.rs` `upload` asks again for those). Returns
    /// how many slots it made due.
    /// shortcut: kept in one place for all heaps, as the starts below.
    pub(crate) fn texture_slots_waiting(&self, frame: u64) -> usize {
        if self.sampler {
            return 0;
        }
        let starts: Vec<u64> = {
            let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
            if waiting.is_empty() {
                return 0;
            }
            let starts: Vec<u64> = waiting
                .iter()
                .filter(|&(_, &since)| crate::host::long_ago(since, 1000, 2))
                .map(|(&start, _)| start)
                .take(Self::WAITING_A_PASS)
                .collect();
            for start in &starts {
                waiting.remove(start);
            }
            starts
        };
        if starts.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        for &slot in &slots {
            textures.changed(slot, frame, frame + 1);
        }
        crate::tiles::STATS[10].fetch_add(slots.len() as u64, std::sync::atomic::Ordering::Relaxed);
        slots.len()
    }

    /// `VICTORY_REASK_BLANK=1` (off by default): see
    /// [`HostHeap::texture_slots_blank`].
    #[cfg(feature = "diagnostics")]
    fn reask_blank() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_REASK_BLANK").is_some_and(|v| v == "1"))
    }

    /// Slots of placed textures that read zeros for good and that nothing
    /// asks for again, whose memory's first page is mapped now: up to
    /// [`Self::REASK_A_PASS`] made due from the next frame, about once a
    /// second (`VICTORY_REASK_BLANK=1`). Two classes of the census
    /// ([`HostHeap::placed_slot_census`]): (Z) shown, made level by level,
    /// showing no level and judged holding none at its last upload; (N)
    /// null and in no texture queue. Run 319 at the boat: about 384 and 795
    /// of 13,000 slots, never asked again by anything else (gfx41). A slot
    /// asked three times that is still blank is left alone for 30 s.
    /// Returns how many. (Diagnostics builds only for now: an experiment,
    /// built on the census's helpers.)
    #[cfg(feature = "diagnostics")]
    pub(crate) fn texture_slots_blank(&self, frame: u64) -> usize {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        static LAST: AtomicU64 = AtomicU64::new(0);
        static ASKED: Mutex<Option<std::collections::HashMap<u32, (u8, u64)>>> = Mutex::new(None);
        if self.sampler || !Self::reask_blank() {
            return 0;
        }
        let now = crate::host::now_ms();
        let last = LAST.load(Relaxed);
        if now.saturating_sub(last) < 1_000 || LAST.swap(now, Relaxed) != last {
            return 0;
        }
        let slots: Vec<(u32, u64)> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            placed.by_slot.iter().map(|(&slot, &start)| (slot, start)).collect()
        };
        let keys: Vec<u64> = {
            let made = self.made.lock().unwrap_or_else(|e| e.into_inner());
            slots.iter().map(|&(slot, _)| made.get(slot as usize).copied().unwrap_or(0)).collect()
        };
        let queued: Vec<bool> = {
            let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            slots.iter().map(|&(slot, _)| textures.slots.contains_key(&slot)).collect()
        };
        let mut asked = ASKED.lock().unwrap_or_else(|e| e.into_inner());
        let asked = asked.get_or_insert_with(std::collections::HashMap::new);
        let mut due = Vec::new();
        let (mut z, mut n) = (0u64, 0u64);
        for (i, &(slot, start)) in slots.iter().enumerate() {
            if due.len() >= Self::REASK_A_PASS {
                break;
            }
            if self.tabled_lately(slot, frame) {
                continue;
            }
            let key = keys[i];
            let shows = key != 0
                && self.kept[(slot % KEPT_PIECES) as usize]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get((slot / KEPT_PIECES) as usize)
                    .is_some_and(Option::is_some);
            let class_z = shows
                && view_at(key as u32, (key >> 32) as u32)
                    .and_then(|view| match view {
                        View::Placed(false, resource, desc) => crate::resource::texture_at_made(
                            u64::from(desc[10]) | u64::from(desc[11]) << 32,
                            &resource,
                        ),
                        View::Shader(texture, _) => Some(texture as crate::object::This),
                        _ => None,
                    })
                    .and_then(|texture| {
                        let on_demand = crate::resource::host_tiled(texture)?;
                        let tiled = on_demand.tiled()?;
                        Some(tiled.first_shown().is_none() && tiled.held_now() == 0)
                    })
                    .unwrap_or(false);
            let class_n = !shows && key == 0 && !queued[i];
            if !(class_z || class_n) {
                asked.remove(&slot);
                continue;
            }
            let (times, since) = asked.get(&slot).copied().unwrap_or((0, 0));
            if times >= 3 && now.saturating_sub(since) < 30_000 {
                continue;
            }
            if !crate::texture::committed(start as *const u8, 1) {
                continue;
            }
            asked.insert(slot, (if times >= 3 { 1 } else { times + 1 }, now));
            if class_z {
                z += 1;
            } else {
                n += 1;
            }
            due.push(slot);
        }
        if due.is_empty() {
            return 0;
        }
        {
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            for &slot in &due {
                textures.changed(slot, frame, frame + 1);
            }
        }
        REASKED[0].fetch_add(z, Relaxed);
        REASKED[1].fetch_add(n, Relaxed);
        due.len()
    }

    /// Blank slots a pass asks again ([`HostHeap::texture_slots_blank`]).
    #[cfg(feature = "diagnostics")]
    const REASK_A_PASS: usize = 128;

    /// Textures a pass asks again for their levels
    /// ([`HostHeap::texture_slots_waiting`]): the first ones given tiles
    /// may take the room the others were asked for, and an upload that
    /// gives nothing is a whole texture staged and copied for nothing.
    const WAITING_A_PASS: usize = 128;

    pub(crate) fn texture_views_remade(&self) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        if self.sampler {
            return 0;
        }
        // The slots made again here are live slots of the heap the card
        // reads, and the making is the layer's own, at a moment the title
        // knows nothing of: a list already sent may be reading a slot while
        // it is written (Direct3D 12 asks that a descriptor a submitted
        // list reads is left alone until the list has run). Counted always;
        // with `VICTORY_VIEWS_REMADE_QUIET=1` the pass is put off while a
        // submission is in flight, and what is due stays due.
        let flying = crate::host::submissions_in_flight();
        if flying > 0 && views_remade_quiet() {
            if !RESHOWN.lock().unwrap_or_else(|e| e.into_inner()).is_empty() {
                VIEWS_REMADE[2].fetch_add(1, Relaxed);
            }
            return 0;
        }
        let starts = std::mem::take(&mut *RESHOWN.lock().unwrap_or_else(|e| e.into_inner()));
        if starts.is_empty() {
            return 0;
        }
        let slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        let made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        let mut remade = 0;
        for slot in slots {
            let Some(&key) = made.get(slot as usize) else {
                continue;
            };
            if key == 0 {
                continue;
            }
            let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
                continue;
            };
            if let Some(kept) = make(&view, self.cpu(slot)) {
                self.keep(slot, kept);
                remade += 1;
            }
        }
        let before = VIEWS_REMADE[0].fetch_add(remade as u64, Relaxed);
        if flying > 0 {
            VIEWS_REMADE[1].fetch_add(remade as u64, Relaxed);
        }
        // Said at every 1,024 slots made again.
        if (before + remade as u64) / 1024 != before / 1024 {
            tracing::info!(
                "view slots of textures with levels on demand made again, since the start: {}, {} of them while a submission was in flight \
                 (a list already sent may have been reading the slot); {} passes put off for that (VICTORY_VIEWS_REMADE_QUIET=1: {})",
                before + remade as u64,
                VIEWS_REMADE[1].load(Relaxed),
                VIEWS_REMADE[2].load(Relaxed),
                if views_remade_quiet() { "on" } else { "off" }
            );
        }
        remade
    }

    /// The memory of the texture title slot `index` views is not mapped
    /// (any more): a host slot made from it becomes null again, so that
    /// the host copy can be let go (`crate::resource::let_go_idle`; a slot
    /// keeps what it views). True if the slot was made.
    pub(crate) fn texture_slot_gone(&self, index: u32) -> bool {
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if made.get(index as usize).is_none_or(|&key| key == 0) {
            return false;
        }
        self.unmake(&mut made, index);
        STALE[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    }

    /// Slot `index`, whose placed texture view a newer view of other memory there made stale
    /// ([`Spans`]): if it shows a texture, it goes on showing it, counted as not made, for
    /// [`stale_keep_ms`]; true then. The caller holds `made`.
    ///
    /// A view is made stale by any newer view whose levels would reach into its memory, and
    /// that is often no word against it: the title keeps a texture's small levels and puts
    /// another texture where the large ones would lie, and the first one's view still
    /// describes all of them. Neptune VE counted 72,347 slots made stale so in 280 s, 19,724 of
    /// them of memory no other view describes, found by the look over the heap
    /// ([`HostHeap::texture_sweep`]) and uploaded again up to three seconds later: black until
    /// then. Counted as not made, the look and the queue find such a slot as before and its
    /// texture is brought up to date under the picture it shows. One that stays stale is made
    /// null when the time is up ([`HostHeap::stale_expire`]), and lets go of its host copy
    /// then. Hand port from Neptune VE 2026-11-25l (descriptor/host.rs).
    fn stale_kept(&self, made: &mut [u64], index: u32) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let ms = stale_keep_ms();
        let Some(at) = self.stale_at.get(index as usize) else {
            return false;
        };
        let key = made.get(index as usize).copied().unwrap_or(0);
        if ms == 0 || key == 0 || !view_at(key as u32, (key >> 32) as u32).as_ref().is_some_and(shows_texture) {
            return false;
        }
        if self.kept[(index % KEPT_PIECES) as usize]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get((index / KEPT_PIECES) as usize)
            .is_none_or(|k| k.is_none())
        {
            return false;
        }
        made[index as usize] = 0;
        let tick = (crate::host::now_ms() / 100) as u32 + 1;
        at.store(tick, Relaxed);
        self.stale_line.lock().unwrap_or_else(|e| e.into_inner()).push_back((index, tick, key));
        STALE_KEPT[0].fetch_add(1, Relaxed);
        true
    }

    /// The slots kept past their view ([`HostHeap::stale_kept`]) whose time is up and that
    /// were not made again: null now, as they would have been at once.
    pub(crate) fn stale_expire(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        let keep = (stale_keep_ms() / 100) as u32;
        if keep == 0 {
            return;
        }
        let now = (crate::host::now_ms() / 100) as u32 + 1;
        let due: Vec<(u32, u32, u64)> = {
            let mut line = self.stale_line.lock().unwrap_or_else(|e| e.into_inner());
            let n = line.iter().take_while(|&&(_, tick, _)| now.saturating_sub(tick) >= keep).count();
            line.drain(..n).collect()
        };
        if due.is_empty() {
            return;
        }
        let made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        for (index, tick, key) in due {
            let Some(at) = self.stale_at.get(index as usize) else {
                continue;
            };
            // Marked again later, or made again: not this entry's.
            if at.load(Relaxed) != tick {
                continue;
            }
            at.store(0, Relaxed);
            if made.get(index as usize).copied().unwrap_or(0) != 0 {
                continue;
            }
            match view_at(key as u32, (key >> 32) as u32) {
                Some(view) => null_for(&view, self.cpu(index)),
                None => null_view(self.cpu(index)),
            }
            self.keep(index, None);
            STALE_KEPT[1].fetch_add(1, Relaxed);
        }
    }

    /// Makes host slot `index` null again, as it is before its view is
    /// made: a null view of the kind it held.
    fn unmake(&self, made: &mut [u64], index: u32) {
        let Some(key) = made.get_mut(index as usize).map(std::mem::take) else {
            return;
        };
        if let Some(now) = self.made_now.get(index as usize) {
            now.store(0, std::sync::atomic::Ordering::Release);
        }
        if key == 0 {
            return;
        }
        match view_at(key as u32, (key >> 32) as u32) {
            Some(view) => null_for(&view, self.cpu(index)),
            None => null_view(self.cpu(index)),
        }
        self.keep(index, None);
    }

    /// Title slot `index` is a table's ([`HostHeap::tabled`]). `read`: a
    /// draw read it through the table and brought what it views up to
    /// date, so the slot leaves the queue of textures picked by index; the
    /// caller makes the host slot in place ([`HostHeap::mirror`]), as the
    /// pass would have, for a shader that picks it by index all the same.
    pub(crate) fn texture_slot_tabled(&self, index: u32, read: bool) {
        self.tabled_in(index, read, crate::frame::current());
    }

    /// [`HostHeap::texture_slot_tabled`] in frame `frame`.
    fn tabled_in(&self, index: u32, read: bool, frame: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(stamp) = self.tabled.get(index as usize) else {
            return;
        };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        if let Some(block) = self.tabled_blocks.get((index / TABLED_BLOCK) as usize)
            && block.load(Relaxed) != now
        {
            block.store(now, Relaxed);
        }
        let old = stamp.load(Relaxed);
        if old == 0
            && let Some(ever) = self.tabled_ever.get((index / TABLED_BLOCK) as usize)
            && ever.load(Relaxed) < TABLED_BLOCK as u8
        {
            ever.fetch_add(1, Relaxed);
        }
        if !read {
            if old & !TABLED_READ != now {
                stamp.store(now, Relaxed);
            }
            return;
        }
        // Once per slot and frame: tables are read by every draw.
        if old != now | TABLED_READ {
            stamp.store(now | TABLED_READ, Relaxed);
            if tabled_out() {
                let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
                if textures.slots.remove(&index).is_some() {
                    TABLED_WRITES[1].fetch_add(1, Relaxed);
                }
            }
        }
    }

    /// Whether title slot `index` was a table's within the last
    /// [`TABLED_FRAMES`] frames before `frame` (never, if such slots are
    /// to be queued as any other).
    fn left_to_draws(&self, index: u32, frame: u64) -> bool {
        self.left_by_tables(index, frame) || (table_slots() == 1 && self.table_slot_lately(index, frame).is_some())
    }

    /// With `VICTORY_TABLE_SLOTS` ([`table_slots`]): title slot `index` is an entry of a table bound for a draw or
    /// a dispatch in frame `frame`; `dropped`: one the layer does not run.
    pub(crate) fn table_slot_now(&self, index: u32, dropped: bool, frame: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        // (As many as `tabled`: none for a sampler heap.)
        let stamps = self.table_slots.get_or_init(|| (0..self.tabled.len()).map(|_| std::sync::atomic::AtomicU32::new(0)).collect());
        let Some(stamp) = stamps.get(index as usize) else {
            return;
        };
        let now = (frame as u32).wrapping_add(1) & !TABLE_DROPPED;
        let old = stamp.load(Relaxed);
        // Once a slot and frame; a draw that ran is not written over by one that did not.
        if old & !TABLE_DROPPED == now && (dropped || old & TABLE_DROPPED == 0) {
            return;
        }
        stamp.store(if dropped { now | TABLE_DROPPED } else { now }, Relaxed);
        TABLE_SLOTS[usize::from(dropped)].fetch_add(1, Relaxed);
    }

    /// Whether title slot `index` was an entry of a table bound for a draw within [`TABLE_SLOT_FRAMES`] frames
    /// before `frame` ([`HostHeap::table_slot_now`]), and if so whether that draw was not run.
    fn table_slot_lately(&self, index: u32, frame: u64) -> Option<bool> {
        let stamp = self.table_slots.get()?.get(index as usize)?.load(std::sync::atomic::Ordering::Relaxed);
        let (at, now) = (stamp & !TABLE_DROPPED, (frame as u32).wrapping_add(1) & !TABLE_DROPPED);
        (at != 0 && u64::from(now.wrapping_sub(at)) <= TABLE_SLOT_FRAMES).then_some(stamp & TABLE_DROPPED != 0)
    }

    /// [`HostHeap::left_to_draws`] by the notes of texture views read through tables and by the blocks' rule.
    fn left_by_tables(&self, index: u32, frame: u64) -> bool {
        // Whether the pass over records copied in as bytes leaves title slot `index` to its
        // draws: a table's slot lately ([`HostHeap::tabled_lately`]), or, with
        // `VICTORY_HEAP_SYNC_BLOCKS=1`, a slot in a block of [`TABLED_BLOCK`] slots where tables
        // were made lately that was a table's at some time, or any slot of such a block three
        // quarters of whose slots were tables' (the ring of per-draw tables).
        //
        // After Neptune VE 2026-11-25l: the title writes tables for draws that are not drawn
        // (the ray-tracing structure builder's dispatches above all, some 2,000 a frame, dropped
        // while the builder is off), in the same ring as every other draw's. No draw made their
        // tables, so their slots were "not a table's lately" and 8,400 to 10,300 records a frame
        // were mirrored, nearly all in slots a table had read at some time. A slot shaders pick
        // by index was never a table's, and is mirrored as before (unless its block is the ring's).
        use std::sync::atomic::Ordering::Relaxed;
        if self.tabled_lately(index, frame) {
            return true;
        }
        if !tabled_out() || !heap_sync_blocks() {
            return false;
        }
        let block = (index / TABLED_BLOCK) as usize;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        let stamp = self.tabled_blocks.get(block).map_or(0, |b| b.load(Relaxed));
        if stamp == 0 || u64::from(now.wrapping_sub(stamp)) > TABLED_FRAMES {
            return false;
        }
        self.tabled_stamp(index) != 0
            || self.tabled_ever.get(block).is_some_and(|e| u32::from(e.load(Relaxed)) >= TABLED_BLOCK * 3 / 4)
    }

    /// Whether every slot of block `block` (of [`TABLED_BLOCK`] title slots) is left to its draws in frame
    /// `frame` whatever its record says: the block's rule of [`HostHeap::left_to_draws`] alone, tables made in it
    /// within [`TABLED_FRAMES`] frames and three quarters of its slots a table's at some time. (For one value of
    /// `frame` a block that is the ring's stays so: its stamp is only ever set to a frame's, its count only grows.)
    fn ring_block(&self, block: usize, frame: u64) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        if !tabled_out() || !heap_sync_blocks() || sync_tables() {
            return false;
        }
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        let stamp = self.tabled_blocks.get(block).map_or(0, |b| b.load(Relaxed));
        stamp != 0
            && u64::from(now.wrapping_sub(stamp)) <= TABLED_FRAMES
            && self.tabled_ever.get(block).is_some_and(|e| u32::from(e.load(Relaxed)) >= TABLED_BLOCK * 3 / 4)
    }

    /// Whether every block that holds one of the title slots `slots` is the ring's ([`HostHeap::ring_block`]):
    /// the pass over records copied in as bytes would leave each of them to its draws ([`sync_ring`]).
    pub(crate) fn ring_only(&self, slots: &std::ops::Range<u64>, frame: u64) -> bool {
        let block = u64::from(TABLED_BLOCK);
        !slots.is_empty() && (slots.start / block..=(slots.end - 1) / block).all(|b| self.ring_block(b as usize, frame))
    }

    /// Whether this heap leaves title slot `index` to its draws in frame `frame` ([`HostHeap::left_to_draws`]):
    /// the question of the pass over records copied in as bytes, for the pass over the heap's buffer views
    /// (`crate::draw`, `VICTORY_HEAP_PASS_RING`).
    pub(crate) fn left_to_its_draws(&self, index: u32, frame: u64) -> bool {
        self.left_to_draws(index, frame)
    }

    /// For the pass over the heap's buffer views with `VICTORY_HEAP_PASS_RING=1`: takes out of `slots` (the title
    /// slots that pass is about to look at) and of `kept` (what it keeps by slot from earlier runs) every slot
    /// this heap leaves to its draws in frame `frame`. How many went of each.
    pub(crate) fn leave_to_draws<T>(&self, slots: &mut Vec<u32>, kept: &mut std::collections::HashMap<u32, T>, frame: u64) -> (u64, u64) {
        let before = (slots.len(), kept.len());
        slots.retain(|&index| !self.left_to_draws(index, frame));
        kept.retain(|&index, _| !self.left_to_draws(index, frame));
        ((before.0 - slots.len()) as u64, (before.1 - kept.len()) as u64)
    }

    /// [`HostHeap::leave_to_draws`] with nothing taken out (`check`): how many of each would go.
    pub(crate) fn left_to_draws_among<T>(&self, slots: &[u32], kept: &std::collections::HashMap<u32, T>, frame: u64) -> (u64, u64) {
        let left = |index: &u32| self.left_to_draws(*index, frame);
        (slots.iter().filter(|index| left(index)).count() as u64, kept.keys().filter(|index| left(index)).count() as u64)
    }

    fn tabled_lately(&self, index: u32, frame: u64) -> bool {
        let stamp = self.tabled_stamp(index) & !TABLED_READ;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        tabled_out() && stamp != 0 && u64::from(now.wrapping_sub(stamp)) <= TABLED_FRAMES
    }

    /// What `tabled` holds for title slot `index`; 0: never a table's.
    fn tabled_stamp(&self, index: u32) -> u32 {
        self.tabled
            .get(index as usize)
            .map_or(0, |s| s.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// The queue's part of a write of title slot `index` in `frame`:
    /// `texture`, whether it now holds a view of a texture the title may
    /// fill; `seen` as for [`HostHeap::note_buffer`].
    fn queue_texture(&self, index: u32, texture: bool, seen: bool, frame: u64) {
        if PUBLISHING.get() {
            return;
        }
        let stamp = if tabled_out() { self.tabled_stamp(index) } else { 0 };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        // A table's slot lately: the draw that reads it uploads its
        // texture, so its write waits for that draw.
        let lately = stamp != 0 && u64::from(now.wrapping_sub(stamp & !TABLED_READ)) <= TABLED_FRAMES;
        // Made now by a draw of this frame that read it through a table:
        // up to date.
        let read_now = seen && stamp == now | TABLED_READ;
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        if texture && !read_now {
            let due = if lately && !seen {
                TABLED_WRITES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                frame + TABLED_GRACE
            } else {
                if !seen {
                    FRESH_WRITES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                0
            };
            textures.written(index, frame, due, seen);
        } else {
            textures.remove(index);
        }
    }

    /// The title slots that hold buffer views.
    pub(crate) fn buffer_slots(&self) -> Vec<u32> {
        let buffers = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
        buffers.iter().copied().collect()
    }

    /// Of [`HostHeap::buffer_slots`], those of one of `parts` parts: every
    /// slot is in the same part each time (`crate::heap_aside::spread`).
    pub(crate) fn buffer_slots_of(&self, part: u32, parts: u32) -> Vec<u32> {
        let buffers = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
        buffers.iter().copied().filter(|slot| slot % parts == part).collect()
    }

    /// The title slots whose buffer view was written, or went, since the
    /// last call.
    pub(crate) fn buffer_changes(&self) -> Vec<u32> {
        let mut changed = self.changed.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *changed).into_iter().collect()
    }

    /// Records what title slot `index` now holds for shaders that pick
    /// buffers from the heap: its element stride in the table, and whether
    /// it is a buffer view at all.
    /// `seen`: the slot was not written now, a draw or a pass made its
    /// host slot from what it held.
    /// Returns the title slots whose placed texture view the write made
    /// stale ([`Spans`]): out of the queue of textures already, their host
    /// slots are the caller's to make null (it holds `made`).
    fn note_buffer(&self, index: u32, view: Option<&View>, seen: bool) -> Vec<u32> {
        if self.sampler {
            return Vec::new();
        }
        // Measured for the texture side of the same gap (textures a shader
        // picks by a computed index are neither made, if placed, nor
        // uploaded): slots written with a placed texture view, and with a
        // view of a texture object.
        let texture = match view {
            Some(View::Placed(false, resource, _)) if resource[0] != 1 => {
                PLACED_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                true
            }
            Some(View::Shader(r, _)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => {
                OBJECT_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                true
            }
            _ => false,
        };
        self.queue_texture(index, texture, seen, crate::frame::current());
        // The memory a placed texture view describes. Not for a slot
        // tables read (thousands of writes a frame, each read by its
        // draw): no pass looks at it, and the same texture's view in a
        // slot shaders pick by index says what it says.
        let placed_view = match view {
            Some(View::Placed(false, resource, desc))
                if resource[0] != 1 && !self.tabled_lately(index, crate::frame::current()) =>
            {
                // (And the level the view starts at: word 4 of a texture
                // view's description, after format, dimension, mapping
                // and a pad.)
                Some((resource, u64::from(desc[10]) | u64::from(desc[11]) << 32, desc[4]))
            }
            _ => None,
        };
        let stale = {
            use std::sync::atomic::Ordering::Relaxed;
            let mut placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            let span = placed_view.and_then(|(resource, start, first)| {
                Some((start, start.saturating_add(placed.bytes(resource)?), first))
            });
            match span {
                Some((start, end, first)) => {
                    SPANNED[0].fetch_min(start, Relaxed);
                    SPANNED[1].fetch_max(end, Relaxed);
                    placed.rule = stale_rule();
                    let stale = placed.note(index, start, end, !seen);
                    placed.shows(index, first);
                    stale
                }
                None => {
                    placed.forget(index);
                    Vec::new()
                }
            }
        };
        if !stale.is_empty() {
            STALE[0].fetch_add(stale.len() as u64, std::sync::atomic::Ordering::Relaxed);
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            for &slot in &stale {
                textures.remove(slot);
            }
        }
        let stride = view.and_then(view_stride);
        if let Some((_, _, data)) = &self.strides
            && index < victory_shader::emit::SLOT_STRIDES_COUNT
        {
            // SAFETY: inside the mapping; shaders read it while we write (a
            // dword, either value is one the slot had).
            unsafe { (*data as *mut u32).add(index as usize).write_volatile(stride.unwrap_or(0)) };
            // The title address of the buffer view, after the strides
            // (`victory_shader::emit::SLOT_ADDRESSES`): low dword, then high.
            let address = view
                .and_then(buffer_range)
                .map_or(0, |range| range.0);
            // SAFETY: as above, two dwords inside the mapping.
            unsafe {
                let at = (*data as *mut u32).add((victory_shader::emit::SLOT_ADDRESSES + 2 * index) as usize);
                at.write_volatile(address as u32);
                at.add(1).write_volatile((address >> 32) as u32);
            }
        }
        let mut buffers = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
        let was = if stride.is_some() {
            buffers.insert(index);
            true
        } else {
            buffers.remove(&index)
        };
        if was {
            self.changed
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(index);
        }
        stale
    }

    /// Gives back `n` dynamic slots from `first` (an index [`dynamic`]
    /// returned), if they were taken by this heap: `id` is [`HostHeap::id`]'s.
    /// The title can release the heap a list's slots came from, and a later
    /// heap can be made at the same address; the list's reset then names the
    /// old heap, and must not free the new one's slots ([`NEXT_ID`]).
    ///
    /// [`dynamic`]: HostHeap::dynamic
    pub(crate) fn release(&self, id: u64, first: u32, n: u32) {
        if id != self.id {
            let k = WRONG_HEAP.fetch_add(1, Ordering::Relaxed) + 1;
            if k == 1 || (k.is_power_of_two() && k >= 1024) || [10, 100, 1000].contains(&k) {
                tracing::warn!(
                    count = k,
                    "dynamic slots of a released heap given back after a later heap took its address: not given (fx #1324)"
                );
            }
            return;
        }
        let Some(at) = first.checked_sub(self.count) else {
            return;
        };
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let end = (at + n).min(self.dynamic) as usize;
        if let Some(slots) = guard.1.get_mut(at as usize..end) {
            let given = slots.iter().filter(|taken| **taken).count() as u32;
            self.free.fetch_add(given, std::sync::atomic::Ordering::Relaxed);
            self.too_long.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
            slots.fill(false);
            RING_FREE.store(self.free.load(std::sync::atomic::Ordering::Relaxed), std::sync::atomic::Ordering::Relaxed);
            // A refused table waiting asks again ([`HostHeap::table_slots`]); the ring is no longer dry.
            if given > 0 {
                self.releases.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        drop(guard);
        // A list waiting for room before it records looks again ([`room_wait`]); told with no lock held.
        if ROOM_WAITERS.load(std::sync::atomic::Ordering::Relaxed) > 0 {
            ROOM_FREED.notify_all();
        }
    }

    /// Makes slot `index` (a dynamic one) from `view`; a null view if the
    /// host cannot.
    pub(crate) fn make_at(&self, index: u32, view: &View) {
        let kept = make(view, self.cpu(index));
        if kept.is_none() {
            null_for(view, self.cpu(index));
        }
        self.keep(index, kept.flatten());
    }

    /// Makes slot `index` read nothing: a null view, or a plain sampler.
    pub(crate) fn make_null(&self, index: u32) {
        if self.sampler {
            self.null_sampler(index);
        } else {
            null_view(self.cpu(index));
        }
        self.keep(index, None);
    }

    /// Slot `index` now views `resource` (or nothing of the host's).
    fn keep(&self, index: u32, resource: Option<ID3D12Resource>) {
        // Made again: no longer one kept past its view ([`HostHeap::stale_kept`]).
        if resource.is_some()
            && let Some(at) = self.stale_at.get(index as usize)
            && at.load(std::sync::atomic::Ordering::Relaxed) != 0
        {
            at.store(0, std::sync::atomic::Ordering::Relaxed);
            STALE_KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        LOCKS[10].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let piece = &self.kept[(index % KEPT_PIECES) as usize];
        let at = (index / KEPT_PIECES) as usize;
        if heap_locks() {
            let (old, lean) = {
                let mut kept = locked(piece, 11);
                match kept.get_mut(at) {
                    Some(slot) => {
                        let lean = slot
                            .as_ref()
                            .is_some_and(|old| crate::host::slot_rewritten(old, resource.as_ref()));
                        (std::mem::replace(slot, resource), lean)
                    }
                    None => (None, false),
                }
            };
            // A running submission may still read the old resource through
            // this slot. (Outside the lock: letting go takes another lock,
            // or frees a host resource.) The same object written again is
            // held by the slot's new reference: the old one goes now.
            if let Some(old) = old {
                if lean {
                    drop(old);
                } else {
                    crate::host::retire(old);
                }
            }
            return;
        }
        // As before: one line for the whole heap, held across the letting
        // go. (The line's waits are the ones counted; the piece's lock is
        // free under it.)
        let _one = locked(&self.kept_one, 11);
        let mut kept = piece.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = kept.get_mut(at) {
            let lean = slot
                .as_ref()
                .is_some_and(|old| crate::host::slot_rewritten(old, resource.as_ref()));
            // A running submission may still read the old resource through
            // this slot (the same object written again: held by the new
            // reference, the old one goes now).
            if let Some(old) = std::mem::replace(slot, resource) {
                if lean {
                    drop(old);
                } else {
                    crate::host::retire(old);
                }
            }
        }
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view of `len` bytes
    /// of `buffer` from byte `offset` (a multiple of 16): a root SRV with a
    /// size, whose reads past it return zeros instead of reaching whatever
    /// the host placed after the buffer.
    pub(crate) fn raw_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device
                .CreateShaderResourceView(buffer, Some(&desc), self.cpu(index))
        };
        self.keep(index, Some(buffer.clone()));
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view that reads
    /// zeros.
    pub(crate) fn null_raw_at(&self, index: u32) {
        null_buffer_view(self.cpu(index));
        self.keep(index, None);
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// `len` bytes of `buffer` from byte `offset` (a multiple of 16): a
    /// root UAV with a size, whose accesses past it do nothing instead of
    /// reaching whatever the host placed after the buffer.
    pub(crate) fn raw_uav_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device.CreateUnorderedAccessView(
                buffer,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.cpu(index),
            )
        };
        self.keep(index, Some(buffer.clone()));
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// nothing: reads give zeros, writes are dropped.
    pub(crate) fn null_raw_uav_at(&self, index: u32) {
        self.keep(index, None);
        let Some(host) = host() else { return };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 1,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.cpu(index),
            )
        };
    }

    /// The shader-visible handle of slot `index`.
    pub(crate) fn gpu_handle(&self, index: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        // SAFETY: a live shader-visible heap.
        let start = unsafe { self.heap.GetGPUDescriptorHandleForHeapStart().ptr };
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: start + u64::from(index) * u64::from(self.step),
        }
    }

    /// Makes slot `index` (a dynamic one) a constant buffer view of host
    /// memory (the list's own, which it holds).
    pub(crate) fn constant_at(&self, index: u32, gpu: u64, size: u32) {
        self.keep(index, None);
        let Some(host) = host() else { return };
        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: gpu,
            SizeInBytes: constant_view_size(size),
        };
        // SAFETY: a slot of our heap; the memory is the caller's.
        unsafe {
            host.device
                .CreateConstantBufferView(Some(&desc), self.cpu(index))
        };
    }

    fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + index as usize * self.step as usize,
        }
    }

    /// For a slot on a page of the title's heap that changed with no call
    /// (`super::sync_heaps`: the title copies records into its heap as
    /// bytes): [`HostHeap::mirror`], if the `bytes` bytes of the record at
    /// `handle` are not the ones this last saw there. True if it did.
    ///
    /// The page says only that something on it was written, and `mirror`
    /// by itself would take every buffer or placed-texture record on it for
    /// newly written each time (it leaves such a slot unmade until a draw
    /// or a pass uses it): the texture queue's entry for the slot would
    /// start again, and the buffer pass would look at 2,048 slots for one
    /// that changed.
    /// `record`: the record's bytes as the caller read them (through the
    /// kernel, which fails on a page the title unmapped meanwhile where a
    /// read in place would fault: the title unmaps heap pages too).
    pub(crate) fn mirror_copied(&self, index: u32, handle: u64, record: &[u8]) -> bool {
        if index >= self.count {
            return false;
        }
        // A slot draws read through a table lately is left to its draws,
        // as the passes over slots picked by index leave it
        // (`texture_slots_remapped`, `slots_written_under`): the title
        // writes its per-draw tables into the same heap every frame, and
        // each draw makes what its table shows in a slot of its own. Those
        // were most of the 26,000 to 43,000 records a frame this pass
        // mirrored in run 200 and in the play session after it, each then
        // made and brought up to date once more by the pass over buffer
        // views (some 50 ms a frame). `VICTORY_HEAP_SYNC_TABLES=1`: they
        // are mirrored too, as in run 200.
        if !sync_tables() && self.left_to_draws(index, crate::frame::current()) {
            COPIED_TABLED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return false;
        }
        let n = record.len();
        // Never 0, which is "never looked at". (A multiply-and-fold over
        // the record's words: BLAKE3 here was most of the 35 to 42 ms a
        // frame this pass took over some 250,000 to 300,000 records, run
        // 200.)
        let print = record_print(record) | 1;
        {
            let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            if copied.is_empty() {
                copied.resize(self.count as usize, 0);
            }
            let Some(last) = copied.get_mut(index as usize) else {
                return false;
            };
            // A slot never looked at that holds nothing: as it was.
            if *last == print || (*last == 0 && record[..n].iter().all(|&b| b == 0)) {
                return false;
            }
            *last = print;
        }
        self.mirror(index, handle, false);
        true
    }

    /// [`HostHeap::mirror_copied`] for every record of one changed page of
    /// the title's heap (`super::sync_heaps`): title slots `slots`, the
    /// record of slot `i` at title address `start + i * step`, and `page`
    /// the bytes read from title address `from` on. Returns the records
    /// looked at and those mirrored.
    ///
    /// The same records are mirrored as one by one. What differs is the
    /// work for the others, which are nearly all of them (some 330,000
    /// looked at a frame for 14,000 mirrored, 16 ms, run 225): the lock of
    /// the fingerprints is taken once for the page and not once for each
    /// record, and a record whose fingerprint is the one last seen is done
    /// with before the question whether its slot was a table's lately. So
    /// the count of slots "left to the draws" is now of records that
    /// changed, not of every record on the page. The slots to mirror are
    /// made after the page's walk, in slot order as before.
    pub(crate) fn mirror_copied_page(
        &self,
        slots: std::ops::Range<u64>,
        (start, step): (u64, u64),
        from: usize,
        page: &[u8],
    ) -> (u64, u64) {
        let (frame, tables) = (crate::frame::current(), sync_tables());
        let ring = sync_ring();
        let noting = table_slots();
        let block = u64::from(TABLED_BLOCK);
        let mut looked = 0u64;
        // The slots of the ring's blocks ([`sync_ring`]): left out, or with `check` those that would be.
        let mut ringed_slots = 0u64;
        let mut due: Vec<(u32, u64)> = Vec::new();
        let walking = std::time::Instant::now();
        {
            let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            if copied.is_empty() {
                copied.resize(self.count as usize, 0);
            }
            let mut next = slots.start;
            while next < slots.end {
                // The slots of one block at a time: the block's rule is asked once for all of them.
                let end = ((next / block + 1) * block).min(slots.end);
                let ringed = ring != 0 && self.ring_block((next / block) as usize, frame);
                if ringed {
                    ringed_slots += end - next;
                    if ring == 1 {
                        next = end;
                        continue;
                    }
                }
                for index in next..end {
                    let handle = start + index * step;
                    // A record that straddles the range's ends is left to the
                    // range that holds its first byte.
                    let Some(at) = (handle as usize).checked_sub(from) else {
                        continue;
                    };
                    let Some(record) = page.get(at..at + step as usize) else {
                        continue;
                    };
                    looked += 1;
                    // None past the host heap's slots, as `mirror_copied`.
                    let Some(last) = copied.get_mut(index as usize) else {
                        continue;
                    };
                    // Never 0, which is "never looked at".
                    let print = record_print(record) | 1;
                    // The record last seen, or a slot never looked at that
                    // holds nothing: as it was.
                    if *last == print || (*last == 0 && record.iter().all(|&b| b == 0)) {
                        continue;
                    }
                    // A table's slot lately: left to its draws, and looked at
                    // again next time.
                    if !tables {
                        let left = self.left_by_tables(index as u32, frame);
                        // (`table_slots`) Not a table's by those notes, but an entry of a table bound for a
                        // draw of late: counted by what it is, and with the switch left to its draws too.
                        let noted = if noting != 0 && !left { self.table_slot_lately(index as u32, frame) } else { None };
                        if let Some(dropped) = noted {
                            let view = record.get(..4) == Some(&VIEW_TAG.to_le_bytes()[..]);
                            TABLE_SLOTS[2 + usize::from(dropped) * 2 + usize::from(view)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        if left || (noting == 1 && noted.is_some()) {
                            COPIED_TABLED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            continue;
                        }
                    }
                    if ringed {
                        // `check`: the walk mirrors a record the switch would have left to its draws. Counted
                        // apart if the block is the ring's no more (its stamp was set from a later frame meanwhile).
                        let still = self.ring_block((index / block) as usize, frame);
                        SYNC_RING[if still { 4 } else { 5 }].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    *last = print;
                    due.push((index as u32, handle));
                }
                next = end;
            }
        }
        if ringed_slots != 0 {
            use std::sync::atomic::Ordering::Relaxed;
            // With `check` a page all of the ring's blocks is one the switch would not have read.
            if ring == 2 && ringed_slots == slots.end - slots.start {
                SYNC_RING[0].fetch_add(1, Relaxed);
                SYNC_RING[1].fetch_add(ringed_slots, Relaxed);
            } else {
                SYNC_RING[3].fetch_add(ringed_slots, Relaxed);
            }
        }
        let making = std::time::Instant::now();
        for &(index, handle) in &due {
            #[cfg(feature = "diagnostics")]
            MIRROR_HOW.with(|how| how.set(MIRROR_UNSET));
            #[cfg(feature = "diagnostics")]
            let one = std::time::Instant::now();
            self.mirror(index, handle, false);
            #[cfg(feature = "diagnostics")]
            mirror_counted(one.elapsed().as_micros() as u64);
        }
        super::SYNC_PARTS[2].fetch_add((making - walking).as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        super::SYNC_PARTS[3].fetch_add(making.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        (looked, due.len() as u64)
    }

    /// The lock of what the host slots are made from, for a thread that
    /// records: the times it found another thread holding it, and how long
    /// it stood waiting, are counted (the recording line of diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn lock_made(&self) -> std::sync::MutexGuard<'_, Vec<u64>> {
        use crate::copystat::{C, add};
        match self.made.try_lock() {
            Ok(made) => made,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                let started = std::time::Instant::now();
                let made = self.made.lock().unwrap_or_else(|e| e.into_inner());
                add(C::HeapLockWaits, 1);
                add(C::HeapLockNs, started.elapsed().as_nanos() as u64);
                made
            }
        }
    }

    /// The lock of what the host slots are made from.
    #[cfg(not(feature = "diagnostics"))]
    fn lock_made(&self) -> std::sync::MutexGuard<'_, Vec<u64>> {
        self.made.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Makes host slot `index` from the record at `handle` if it is still
    /// the one with `key`, whose texture's upload is in the queue now
    /// (`crate::heap_worker`). The slot's place in the queue of textures
    /// picked by index was settled when that upload was recorded, and stays
    /// as it is. False if the title wrote the slot again.
    pub(crate) fn publish(&self, index: u32, handle: u64, key: u64) -> bool {
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        if tag != VIEW_TAG || u64::from(generation) << 32 | u64::from(i) != key {
            return false;
        }
        PUBLISHING.set(true);
        let shown = self.mirror(index, handle, true).is_some();
        PUBLISHING.set(false);
        shown
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// if it changed since, and returns the view recorded there. Buffer
    /// views are made only for draws (`for_draw`), which also copy their
    /// data: a host copy of a buffer is made on first use.
    pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        if index >= self.count {
            // Diagnostic (NVIDIA heap cap): the highest title slot past the
            // host heap seen so far.
            static HIGHEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if HIGHEST.fetch_max(index, std::sync::atomic::Ordering::Relaxed) < index {
                tracing::warn!(
                    index,
                    count = self.count,
                    for_draw,
                    "title slot past the host heap"
                );
            }
            return None;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        // Generations start at 1, so a made slot's key is never 0.
        let key = u64::from(generation) << 32 | u64::from(i);
        // Made from this record already ([`heap_locks`]): what the lock
        // would find, without it. (The view is looked up first, as under
        // the lock: a record whose view is gone is not served here.)
        if tag == VIEW_TAG
            && heap_locks()
            && self.made_now[index as usize].load(std::sync::atomic::Ordering::Acquire) == key
            && let Some(view) = view_at(i, generation)
        {
            #[cfg(feature = "diagnostics")]
            mirror_how(MIRROR_FAST);
            return Some(view);
        }
        let mut made = self.lock_made();
        #[cfg(feature = "diagnostics")]
        let held = Held::start(for_draw);
        let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
        let Some(view) = view else {
            // Not a view of ours (never written, or of a resource the
            // title released): nothing to read.
            #[cfg(feature = "diagnostics")]
            mirror_how(MIRROR_NOT_VIEW);
            if made[index as usize] != 0 {
                #[cfg(feature = "diagnostics")]
                held.slot_changed();
                made[index as usize] = 0;
                self.made_now[index as usize].store(0, std::sync::atomic::Ordering::Release);
                self.make_null(index);
                let _ = self.note_buffer(index, None, false);
            } else if for_draw {
                // Left for later and stale since: out of the sets and the stride table.
                let _ = self.note_buffer(index, None, false);
            }
            return None;
        };
        if made[index as usize] != key {
            // A draw is about to make this slot, and with it the host copy
            // of the texture it shows if this is the texture's first use.
            // The card takes milliseconds over one (an allocation, then a
            // wait for its memory), and every thread that records comes
            // through this lock for each slot it reads: with five of them
            // recording a cutscene, 0.6 threads stood here at any moment
            // behind the one that made a texture (run f1). The copy is made
            // first, with the lock let go; the slot is made as before once
            // it is there (`VICTORY_TEXTURE_MAKE_APART=1`).
            if for_draw && make_apart() && may_make_texture(&view) {
                drop(made);
                host_copy_first(&view);
                made = self.lock_made();
                if made[index as usize] == key {
                    // Another thread made the slot meanwhile.
                    return Some(view);
                }
            }
            #[cfg(feature = "diagnostics")]
            held.slot_changed();
            // Being made again: not "made" to a reader without the lock
            // until it is (the store after `keep` below).
            self.made_now[index as usize].store(0, std::sync::atomic::Ordering::Release);
            // Views of other textures in the memory this one describes
            // are stale: their host slots read nothing from here on, and
            // let go of the host copies they held.
            #[cfg(feature = "diagnostics")]
            let noting = std::time::Instant::now();
            for stale in self.note_buffer(index, Some(&view), for_draw) {
                if stale != index && !self.stale_kept(&mut made, stale) {
                    self.unmake(&mut made, stale);
                }
            }
            #[cfg(feature = "diagnostics")]
            if mirror_timing() {
                MIRROR_US[0].fetch_add(noting.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
            }
            // A view of a texture object that has no host copy yet waits
            // for it, as buffer views wait for a draw: the slot is made
            // when the texture is first used (`super::make_waiting`), or
            // here when a draw reads the slot through a table.
            let waiting = if for_draw { None } else { view.waiting_texture() };
            if let Some(texture) = waiting {
                super::wait_for(texture, handle);
            }
            let later = !for_draw && (view.is_buffer() || waiting.is_some());
            // Another view of the placed texture the slot shows already (a
            // title that streams a texture in writes its view again with
            // more mips each time some arrive): the slot goes on showing
            // the old view until a draw or the texture pass makes the new
            // one and uploads what it shows. Made null here, the texture
            // read as nothing for as long as it waited in the queue, every
            // time it got sharper.
            //
            // And a view of another texture (`VICTORY_KEEP_OTHER_VIEWS=1`; after Neptune VE
            // 2026-11-25l): the title streams a material's texture in as a new texture at
            // another address and writes the slot with it (and with the small one again when
            // it lets the large one go). The slot read as nothing from that write until the
            // texture pass had uploaded the new texture: a torso, a wall, a building black,
            // then back. What the slot keeps showing is the host copy it holds; the copy lives
            // as long as the slot does.
            let old = view_at(made[index as usize] as u32, (made[index as usize] >> 32) as u32);
            let same = old.as_ref().is_some_and(|old| same_placed_texture(old, &view));
            let marked = self.stale_at.get(index as usize).is_some_and(|at| at.load(std::sync::atomic::Ordering::Relaxed) != 0);
            let other = !same
                && keep_other_views()
                && shows_texture(&view)
                && (marked || old.as_ref().is_some_and(shows_texture))
                && self.kept[(index % KEPT_PIECES) as usize]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get((index / KEPT_PIECES) as usize)
                    .is_some_and(|k| k.is_some());
            if later && keep_views() && (same || other) {
                if same { &KEPT_VIEWS } else { &KEPT_OTHER_VIEWS }.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                mirror_how(MIRROR_KEPT);
                // The slot goes on showing what it was made from.
                self.made_now[index as usize].store(made[index as usize], std::sync::atomic::Ordering::Release);
                return Some(view);
            }
            made[index as usize] = if later { 0 } else { key };
            #[cfg(feature = "diagnostics")]
            mirror_how(if later { MIRROR_LATER } else { MIRROR_MADE });
            #[cfg(feature = "diagnostics")]
            let creating = std::time::Instant::now();
            let kept = if later {
                None
            } else {
                make(&view, self.cpu(index))
            };
            if kept.is_none() && !self.sampler {
                null_for(&view, self.cpu(index));
            }
            #[cfg(feature = "diagnostics")]
            let keeping = std::time::Instant::now();
            self.keep(index, kept.flatten());
            #[cfg(feature = "diagnostics")]
            if mirror_timing() {
                use std::sync::atomic::Ordering::Relaxed;
                MIRROR_US[1].fetch_add((keeping - creating).as_micros() as u64, Relaxed);
                MIRROR_US[2].fetch_add(keeping.elapsed().as_micros() as u64, Relaxed);
            }
            // After the slot is made and kept: a reader without the lock
            // takes the record as made only once it is.
            self.made_now[index as usize].store(made[index as usize], std::sync::atomic::Ordering::Release);
        }
        #[cfg(feature = "diagnostics")]
        mirror_how(MIRROR_SAME);
        Some(view)
    }

    /// Whether host slot `index` is made from the record with `key` now: what [`HostHeap::mirror`] looks at
    /// first for a draw, with no lock (`made_now` is kept in step with `made` under the slots' lock). For
    /// `crate::draw`'s memo of entries made ready (`VICTORY_READY_ONCE`): a slot another thread made stale since
    /// is not taken for made. Never with `VICTORY_STALE_KEEP_MS`, whose slots kept past their view count as not
    /// made in `made` alone ([`HostHeap::stale_kept`]).
    pub(crate) fn made_from(&self, index: u32, key: u64) -> bool {
        key != 0
            && stale_keep_ms() == 0
            && self
                .made_now
                .get(index as usize)
                .is_some_and(|made| made.load(std::sync::atomic::Ordering::Acquire) == key)
    }

    /// Whether title slot `index` is stamped as read through a table in frame `frame`
    /// ([`HostHeap::texture_slot_tabled`] with `read`): a second stamp in that frame changes nothing.
    pub(crate) fn tabled_read_in(&self, index: u32, frame: u64) -> bool {
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        self.tabled_stamp(index) == now | TABLED_READ
    }

    /// Whether slot `index` is backed by a made host descriptor (tests).
    #[cfg(test)]
    pub(crate) fn made(&self, index: u32) -> bool {
        self.made
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(index as usize)
            .is_some_and(|&key| key != 0)
    }

    /// Whether host slot `index` shows `buffer`; `None` if it shows no
    /// resource (diagnostics: a buffer view's slot must show the host copy
    /// that is brought up to date for it).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn shows(&self, index: u32, buffer: &ID3D12Resource) -> Option<bool> {
        let kept = self.kept[(index % KEPT_PIECES) as usize].lock().unwrap_or_else(|e| e.into_inner());
        let shown = kept.get((index / KEPT_PIECES) as usize)?.as_ref()?;
        Some(windows::core::Interface::as_raw(shown) == windows::core::Interface::as_raw(buffer))
    }

    /// What the queue of textures picked by index knows of title slot
    /// `index` at `frame`, in a few words (diagnostics).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn texture_slot_state(&self, index: u32, frame: u64) -> String {
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        match textures.slots.get(&index) {
            None => "not queued".into(),
            Some(w) => format!(
                "queued due={} written@{} looks={} part_mapped={} recheck={}",
                if w.due <= frame { "now".to_string() } else { format!("@{}", w.due) },
                w.written,
                w.looks,
                w.mapped,
                w.checked.2 != 0
            ),
        }
    }

    /// For the log, at most every five seconds (diagnostics): the title
    /// slots that hold a placed texture view shaders may pick by index (not
    /// a table's lately), by what their host slot shows now. A count each:
    /// slots; shown with a host copy that has its contents; shown with a
    /// host copy made level by level that has no level with tiles (reads
    /// zeros); made from the record but null (the host could not make it);
    /// null and held for room; null and waiting for their memory to be
    /// mapped; null and in the queue otherwise (due, or looked at later);
    /// null and in no queue (made stale, or let go and not asked again); of
    /// the last, those whose memory's first page is mapped now (every 16th
    /// asked, times 16). The black of a surface is one of the null or zero
    /// classes; which one is what this line tells, for the heap as a whole.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn placed_slot_census(&self) {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        static LAST: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms();
        let last = LAST.load(Relaxed);
        if self.sampler || now.saturating_sub(last) < 5_000 || LAST.swap(now, Relaxed) != last {
            return;
        }
        let began = std::time::Instant::now();
        // (slot, start of its texture's memory), taken under the spans' lock alone.
        let slots: Vec<(u32, u64)> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            placed.by_slot.iter().map(|(&slot, &start)| (slot, start)).collect()
        };
        // The keys, then the queue, each under its own lock alone.
        let keys: Vec<u64> = {
            let made = self.made.lock().unwrap_or_else(|e| e.into_inner());
            slots.iter().map(|&(slot, _)| made.get(slot as usize).copied().unwrap_or(0)).collect()
        };
        // 0 not queued, 1 held, 2 waiting for memory, 3 other.
        let queued: Vec<u8> = {
            let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            slots
                .iter()
                .map(|&(slot, _)| match textures.slots.get(&slot) {
                    None => 0,
                    Some(_) if textures.held.contains_key(&slot) => 1,
                    Some(w) if w.looks > 0 && w.mapped == 0 && w.checked.2 == 0 => 2,
                    Some(_) => 3,
                })
                .collect()
        };
        let mut c = [0u64; 10];
        let mut forgotten = 0u64;
        for (i, &(slot, start)) in slots.iter().enumerate() {
            c[0] += 1;
            let key = keys[i];
            let shows = key != 0
                && self.kept[(slot % KEPT_PIECES) as usize]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get((slot / KEPT_PIECES) as usize)
                    .is_some_and(Option::is_some);
            if shows {
                // Made level by level with no level shown: zeros.
                let blank = view_at(key as u32, (key >> 32) as u32)
                    .and_then(|view| match view {
                        View::Placed(false, resource, desc) => crate::resource::texture_at_made(
                            u64::from(desc[10]) | u64::from(desc[11]) << 32,
                            &resource,
                        ),
                        View::Shader(texture, _) => Some(texture as crate::object::This),
                        _ => None,
                    })
                    // The levels judged the title's at its last upload, if it
                    // shows none (0 also if never uploaded).
                    .and_then(|texture| {
                        let on_demand = crate::resource::host_tiled(texture)?;
                        let tiled = on_demand.tiled()?;
                        tiled.first_shown().is_none().then(|| tiled.held_now())
                    });
                match blank {
                    None => c[1] += 1,
                    Some(0) => {
                        c[2] += 1;
                        c[9] += 1;
                    }
                    Some(_) => c[2] += 1,
                }
                continue;
            }
            if key != 0 {
                c[3] += 1;
                continue;
            }
            match queued[i] {
                1 => c[4] += 1,
                2 => c[5] += 1,
                3 => c[6] += 1,
                _ => {
                    c[7] += 1;
                    forgotten += 1;
                    if forgotten.is_multiple_of(16) && crate::texture::committed(start as *const u8, 1) {
                        c[8] += 16;
                    }
                }
            }
        }
        tracing::info!(
            "placed texture slots picked by index, by what the host slot shows: {} slots; {} shown with their contents; \
             {} shown from a copy made level by level that has no level with tiles (reads zeros); {} made but null (the host \
             could not make the view); null: {} held for room, {} waiting for their memory, {} in the queue otherwise, {} in no \
             queue (about {} of those with their first page mapped now); the census took {} ms; placed views the host could \
             not make since the start: {} shader views, {} unordered; of the slots that read zeros, {} show a copy with no \
             level judged the title's at its last upload (never uploaded, or nothing held: no room is asked for those);              asked again since the start (VICTORY_REASK_BLANK): {} shown with no level held, {} null in no queue",
            c[0],
            c[1],
            c[2],
            c[3],
            c[4],
            c[5],
            c[6],
            c[7],
            c[8],
            began.elapsed().as_millis(),
            PLACED_NOT_MADE[0].load(Relaxed),
            PLACED_NOT_MADE[1].load(Relaxed),
            c[9],
            REASKED[0].load(Relaxed),
            REASKED[1].load(Relaxed),
        );
    }

    /// The view host slot `index` was made from, in a few words, with the
    /// title and host addresses of a buffer view (diagnostics). "null" for
    /// a slot never made or left null.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_slot(&self, index: u32) -> Option<String> {
        let key = *self.made.lock().unwrap_or_else(|e| e.into_inner()).get(index as usize)?;
        if key == 0 {
            return Some("null".into());
        }
        let view = view_at(key as u32, (key >> 32) as u32)?;
        let mut text: String = format!("{view:?}").chars().take(120).collect();
        if let Some((address, len)) = buffer_range(&view) {
            let host = crate::shadow::find(address, len.max(1)).map(|s| s.gpu(address));
            text.push_str(&format!(" title {address:#x}+{len:#x} host {host:#x?}"));
        }
        Some(text)
    }
}

/// Logs `what` the first time it happens.
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A view description from its words, with the format as the host has it.
fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    }
}

/// The unsigned integer format with the layout of a 16-bit float or
/// signed integer format (one, two or four channels), if `format` is one.
pub(crate) fn half_format(format: u32) -> Option<u32> {
    match format {
        // R16G16B16A16_FLOAT and _SINT: R16G16B16A16_UINT.
        10 | 14 => Some(12),
        // R16G16_FLOAT and _SINT: R16G16_UINT.
        34 | 38 => Some(36),
        // R16_FLOAT and _SINT: R16_UINT.
        54 | 59 => Some(57),
        _ => None,
    }
}

/// `view` as a shader is shown it where it moves a buffer's 16-bit
/// channels as unsigned integers
/// (`victory_shader::emit::HostShader::half_views`): a buffer view in a
/// 16-bit float or signed format, in the unsigned format of the same
/// layout, through which every 16-bit pattern is read and stored as it
/// is. `None` for every other view: the title's own serves (an unsigned
/// one already carries the bits; a texture can only be viewed in the
/// formats it was made for).
pub(crate) fn half_view(view: &View) -> Option<View> {
    // Buffer views: dimension 1 in the title's description of either kind.
    const BUFFER: u32 = 1;
    match view {
        View::Shader(resource, Some(desc)) if desc[1] == BUFFER => {
            let mut desc = *desc;
            desc[0] = half_format(desc[0])?;
            Some(View::Shader(*resource, Some(desc)))
        }
        View::Unordered(resource, counter, Some(desc)) if desc[1] == BUFFER => {
            let mut desc = *desc;
            desc[0] = half_format(desc[0])?;
            Some(View::Unordered(*resource, *counter, Some(desc)))
        }
        View::Placed(unordered, resource, desc) if resource[0] == BUFFER && desc[1] == BUFFER => {
            let mut desc = *desc;
            desc[0] = half_format(desc[0])?;
            Some(View::Placed(*unordered, *resource, desc))
        }
        _ => None,
    }
}

/// The format of `view`, a buffer view through which a shader moves
/// 16-bit channels as unsigned integers
/// (`victory_shader::emit::HostShader::half_views`), if those integers
/// are not what the console gives: a format of wider channels, a
/// normalised one or a signed 8-bit one, whose values the console converts
/// to and from halves. `None` for the formats the integers serve exactly
/// (16 bits a channel of any kind, through [`half_view`] where needed, and
/// unsigned channels of fewer bits; the title's are 16-bit unsigned) and
/// for any other view.
pub(crate) fn half_inexact(view: &View) -> Option<u32> {
    // Buffer views: dimension 1 in the title's description of either kind.
    const BUFFER: u32 = 1;
    // R16G16B16A16, R16G16 and R16 (float, unsigned, signed), then
    // R10G10B10A2, R8G8B8A8, R8G8 and R8 unsigned.
    const EXACT: [u32; 13] = [10, 12, 14, 34, 36, 38, 54, 57, 59, 25, 30, 50, 62];
    let format = match view {
        View::Shader(_, Some(desc)) | View::Unordered(_, _, Some(desc)) if desc[1] == BUFFER => {
            desc[0]
        }
        View::Placed(_, resource, desc) if resource[0] == BUFFER && desc[1] == BUFFER => desc[0],
        _ => return None,
    };
    (!EXACT.contains(&format)).then_some(format)
}

fn uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>()
            .read_unaligned()
    }
}

/// The format the host makes a typed buffer view in. Translated shaders
/// declare every typed buffer load and store as 32-bit float
/// (`victory_shader` `emit/lower.rs`), and a view in a 32-bit integer format
/// converts between float and integer values on the way: a store of an
/// integer's bits as a float is written as the integer the float rounds to
/// (zero for most of them), where the console moves the bits. The float
/// format of the same width moves them unchanged, and matches what the
/// shader declares. (The meshlet culling programs append packed meshlet
/// numbers to an `R32_UINT` list this way.)
fn bit_exact_format(format: DXGI_FORMAT) -> DXGI_FORMAT {
    match format {
        DXGI_FORMAT_R32G32B32A32_UINT | DXGI_FORMAT_R32G32B32A32_SINT => {
            DXGI_FORMAT_R32G32B32A32_FLOAT
        }
        DXGI_FORMAT_R32G32B32_UINT | DXGI_FORMAT_R32G32B32_SINT => DXGI_FORMAT_R32G32B32_FLOAT,
        DXGI_FORMAT_R32G32_UINT | DXGI_FORMAT_R32G32_SINT => DXGI_FORMAT_R32G32_FLOAT,
        DXGI_FORMAT_R32_UINT | DXGI_FORMAT_R32_SINT => DXGI_FORMAT_R32_FLOAT,
        other => other,
    }
}

/// A buffer view of title memory at `address` on its host copy: the first
/// element moves by the copy's offset.
/// Bytes per element of a buffer view.
fn element_size(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    }
}

/// The title memory a buffer shader or unordered access view reads: its
/// address and length.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (base, words): (u64, &[u32; 10]) = match view {
        View::Shader(r, Some(desc)) => (
            crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
            desc,
        ),
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            desc[..10].try_into().ok()?,
        ),
        View::Unordered(r, _, Some(desc)) => {
            let base = crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64;
            return unordered_range(base, desc);
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            return unordered_range(base, desc[..10].try_into().ok()?);
        }
        _ => return None,
    };
    let desc = srv_desc(words);
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The title memory the host slot of buffer view `view` is made on
/// (address, bytes): the whole buffer the view is of, which is what
/// [`make`] finds the host copy by. [`buffer_range`] is the part of it the
/// view reads.
pub(crate) fn buffer_extent(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Shader(r, Some(_)) | View::Unordered(r, _, Some(_)) => {
            let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            Some((data as u64, len))
        }
        View::Placed(_, resource, desc) if resource[0] == 1 => Some((
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            u64::from(resource[4]) | u64::from(resource[5]) << 32,
        )),
        _ => None,
    }
}

/// Whether a buffer view is brought up to date in the host copy its slot
/// shows ([`buffer_copy`]). On by default; `VICTORY_VIEW_EXTENT=0` looks the
/// copy up by the view's range alone, as before.
fn view_extent() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_EXTENT").is_none_or(|v| v != "0"))
}

/// The host copy buffer view `view` reads, and the title range (address,
/// bytes) it reads there; `None` for other views and empty ranges.
///
/// The copy is the one the view's slot shows: [`make`] finds it by the
/// whole buffer the view is of ([`buffer_extent`]). Looked up by the range
/// the view reads, as it was, the copy is another one wherever the two
/// lookups differ: for memory outside buffer objects, a view of a part of a
/// buffer that crosses a window line (the buffer's window is two cells, the
/// part's one), and for buffer objects, a part that also lies in a smaller
/// buffer object. The slot then showed a copy nothing brought up to date,
/// and what shaders wrote through it was looked for in the other copy.
pub(crate) fn buffer_copy(view: &View) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> {
    let (address, len) = buffer_range(view)?;
    if len == 0 {
        return None;
    }
    // A view off its buffer's elements is made on a copy of its own bytes
    // (`own_bytes`): the same question `buffer_srv` and `buffer_uav` ask,
    // of the copy they find, so that the copy brought up to date is the
    // one the slot shows.
    if let Some((base, width)) = buffer_extent(view)
        && let Some((first, count, element, stride, unknown)) = buffer_fields(view)
        && let Some(whole) = crate::shadow::find(base, width)
        && let Some((start, bytes)) = own_bytes(whole.offset(base), base, first, count, element, stride, unknown)
        && let Some(own) = crate::shadow::exact(start, bytes)
    {
        return Some((own, start, bytes));
    }
    if view_extent()
        && let Some((base, width)) = buffer_extent(view)
        // (The console is lax: a view may begin past its buffer's end.)
        && address >= base
        && address - base < width.max(1)
        && let Some(shadow) = crate::shadow::find(base, width)
    {
        return Some((shadow, address, len));
    }
    crate::shadow::find(address, len).map(|shadow| (shadow, address, len))
}

/// [`buffer_range`] of an unordered access view of memory at `base`.
fn unordered_range(base: u64, words: &[u32; 10]) -> Option<(u64, u64)> {
    let desc = uav_desc(words);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32)?.0
    };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The host resource a slot made by [`make`] views, if any.
type Kept = Option<ID3D12Resource>;

/// Whether the pass over records copied in as bytes also mirrors slots
/// that draws read through tables lately (`VICTORY_HEAP_SYNC_TABLES=1`;
/// off by default: [`HostHeap::mirror_copied`]).
fn sync_tables() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC_TABLES").is_some_and(|v| v == "1"))
}

/// Since the last frame line: slots on changed heap pages that
/// [`HostHeap::mirror_copied`] left to their draws (tables' slots).
pub(crate) static COPIED_TABLED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

// What the view-heap pass's "make" does with each record it mirrors
// (`HostHeap::mirror_copied_page`; fps41 round 12), by outcome of
// `HostHeap::mirror`: made already (the lock-free look), not a view of
// ours, the same view as made (under the lock), the old view kept, left
// for later (a buffer or a texture with no host copy: a null view made),
// made (a host view created). Diagnostics only.
#[cfg(feature = "diagnostics")]
const MIRROR_UNSET: usize = 6;
/// Not inside the pass's timed `mirror` (draws and other passes mirror too).
#[cfg(feature = "diagnostics")]
const MIRROR_IDLE: usize = 7;
#[cfg(feature = "diagnostics")]
const MIRROR_FAST: usize = 0;
#[cfg(feature = "diagnostics")]
const MIRROR_NOT_VIEW: usize = 1;
#[cfg(feature = "diagnostics")]
const MIRROR_SAME: usize = 2;
#[cfg(feature = "diagnostics")]
const MIRROR_KEPT: usize = 3;
#[cfg(feature = "diagnostics")]
const MIRROR_LATER: usize = 4;
#[cfg(feature = "diagnostics")]
const MIRROR_MADE: usize = 5;
#[cfg(feature = "diagnostics")]
thread_local! {
    /// The outcome of the `mirror` call being timed on this thread.
    static MIRROR_HOW: std::cell::Cell<usize> = const { std::cell::Cell::new(MIRROR_IDLE) };
}
/// By outcome (the six above and "other"): records, and their microseconds.
#[cfg(feature = "diagnostics")]
pub(crate) static MIRRORED: [std::sync::atomic::AtomicU64; 14] = [const { std::sync::atomic::AtomicU64::new(0) }; 14];
/// Inside `mirror`, summed over the records: the buffer notes and the
/// unmaking of stale slots, creating the view (or the null one), keeping
/// the slot's resource (the old one retired).
#[cfg(feature = "diagnostics")]
pub(crate) static MIRROR_US: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
fn mirror_how(how: usize) {
    MIRROR_HOW.with(|cell| {
        if cell.get() == MIRROR_UNSET {
            cell.set(how);
        }
    });
}

/// Whether this thread is inside the pass's timed `mirror`.
#[cfg(feature = "diagnostics")]
fn mirror_timing() -> bool {
    MIRROR_HOW.with(|cell| cell.get() != MIRROR_IDLE)
}

#[cfg(feature = "diagnostics")]
fn mirror_counted(us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let how = MIRROR_HOW.with(|cell| cell.replace(MIRROR_IDLE)).min(MIRROR_UNSET);
    MIRRORED[how].fetch_add(1, Relaxed);
    MIRRORED[7 + how].fetch_add(us, Relaxed);
}

/// A 64-bit fingerprint of a descriptor record's bytes (16 or 32 of them):
/// equal records give equal prints, and two different records the same
/// print about once in 2^64. Not a hash anyone can attack: the records
/// are our own.
fn record_print(record: &[u8]) -> u64 {
    const K: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut h = K ^ record.len() as u64;
    let mut words = record.chunks_exact(8);
    for word in &mut words {
        let w = u64::from_le_bytes(word.try_into().unwrap_or([0; 8]));
        h = (h ^ w).wrapping_mul(K);
        h ^= h >> 29;
    }
    for &b in words.remainder() {
        h = (h ^ u64::from(b)).wrapping_mul(K);
    }
    h ^ (h >> 32)
}

/// Diagnostics (`crate::draw::tables_line`): two fingerprints of the `n`
/// records of the table at `table`, as `crate::draw::State::tables` reads
/// them (the tag and two words of each 32-byte slot). The first is of the
/// records whole. The second takes a constant buffer view named whole in
/// its record (`super::constant_words`) by its size alone, without its
/// address: two tables with the same second fingerprint differ at most in
/// where their constants are.
#[cfg(feature = "diagnostics")]
pub(crate) fn table_prints(table: u64, n: u32) -> (u64, u64) {
    const K: u64 = 0x9e37_79b9_7f4a_7c15;
    let (mut whole, mut shape) = (K ^ u64::from(n), !K ^ u64::from(n));
    for k in 0..n {
        let at = table + u64::from(k) * 32;
        let [tag, i, generation] = super::record_at(at);
        let mut bytes = [0u8; 12];
        bytes[..4].copy_from_slice(&tag.to_le_bytes());
        bytes[4..8].copy_from_slice(&i.to_le_bytes());
        bytes[8..].copy_from_slice(&generation.to_le_bytes());
        let print = record_print(&bytes);
        whole = (whole ^ print).wrapping_mul(K);
        whole ^= whole >> 29;
        let constant = tag == VIEW_TAG && generation >> super::KIND_SHIFT == super::CONSTANT;
        let part = if constant {
            // The size's code: the 15 bits above the address's 47.
            let code = (generation & super::GENERATIONS) >> (super::CONSTANT_ADDRESS_BITS - 32);
            u64::from(code) | (1 << 40)
        } else {
            print
        };
        shape = (shape ^ part).wrapping_mul(K);
        shape ^= shape >> 29;
    }
    (whole, shape)
}

/// Whether a buffer view off its buffer's elements gets a copy of its own
/// bytes (`VICTORY_VIEW_OWN_COPY=0`: it is refused and reads zeros, as
/// before).
fn own_copy_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_OWN_COPY").is_none_or(|v| v != "0"))
}

/// The title memory (start, bytes) of a buffer view that cannot be made on
/// the host copy of its buffer: `count` elements of `element` bytes from
/// element `first` of the buffer at `base`, which lies `offset` bytes into
/// that copy, where `offset` is not a whole number of elements and the view
/// cannot be a raw view of the same bytes either ([`raw_window`]:
/// `unknown`, the view has no format, and `stride` is its structure's).
/// The host counts a view's first element from its buffer's start, so such
/// a view has no host view there; it is made on a copy of its own bytes
/// (`crate::shadow::exact`), where it starts at element 0. `None`: the
/// view is made on its buffer's copy, as every other.
fn own_bytes(offset: u64, base: u64, first: u64, count: u32, element: u64, stride: u32, unknown: bool) -> Option<(u64, u64)> {
    own_bytes_if(own_copy_on(), offset, base, first, count, element, stride, unknown)
}

#[allow(clippy::too_many_arguments)]
fn own_bytes_if(
    on: bool,
    offset: u64,
    base: u64,
    first: u64,
    count: u32,
    element: u64,
    stride: u32,
    unknown: bool,
) -> Option<(u64, u64)> {
    if !on || element == 0 || count == 0 || offset.is_multiple_of(element) {
        return None;
    }
    if unknown && raw_window(offset, first, count, stride).is_some() {
        return None;
    }
    let start = base.checked_add(first.checked_mul(element)?)?;
    Some((start, u64::from(count) * element))
}

/// Of a buffer view: its first element, its elements, the bytes of one (a
/// raw view's: 4), its structure's stride, and whether it has no format.
/// As [`buffer_srv`] and [`buffer_uav`] read them from the same words.
fn buffer_fields(view: &View) -> Option<(u64, u32, u64, u32, bool)> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32; 10], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => (d[..10].try_into().ok()?, *unordered),
        _ => return None,
    };
    if unordered {
        let d = uav_desc(words);
        // SAFETY: a buffer view's union member.
        let b = unsafe { d.Anonymous.Buffer };
        let element = if b.StructureByteStride > 0 {
            u64::from(b.StructureByteStride)
        } else if b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
            4
        } else {
            crate::resource::element(d.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
        };
        Some((b.FirstElement, b.NumElements, element, b.StructureByteStride, d.Format == DXGI_FORMAT_UNKNOWN))
    } else {
        let d = srv_desc(words);
        // SAFETY: a buffer view's union member.
        let b = unsafe { d.Anonymous.Buffer };
        Some((b.FirstElement, b.NumElements, element_size(&d), b.StructureByteStride, d.Format == DXGI_FORMAT_UNKNOWN))
    }
}

/// A structured buffer view (`first`, `count` elements of `stride` bytes,
/// `offset` bytes into its host copy) as a raw view of the same bytes:
/// its first dword and its dwords. Translated shaders read untyped buffers
/// as raw bytes at `element * stride + offset` (the stride from the
/// used-resource entry, or from the table by heap slot for a buffer picked
/// by index), and a raw read through a structured view gives zeros on
/// NVIDIA (reported upstream with PR #193; structured reads through raw
/// views were right there). So the host's view is raw whenever it can be:
/// the bytes must start on 16 (the host's raw view alignment) and be whole
/// dwords. A view that cannot stays structured.
fn raw_window(offset: u64, first: u64, count: u32, stride: u32) -> Option<(u64, u32)> {
    if stride == 0 {
        return None;
    }
    let start = first.checked_mul(u64::from(stride))?.checked_add(offset)?;
    let bytes = u64::from(count) * u64::from(stride);
    (start % 16 == 0 && bytes % 4 == 0)
        .then(|| u32::try_from(bytes / 4).ok().map(|dwords| (start / 4, dwords)))
        .flatten()
}

/// Whether the host accepts a buffer view with these fields of a buffer of
/// `width` bytes. It removes the device for one it does not (view creation
/// returns nothing), and the console is laxer: the title's heap holds
/// views past their memory's end, of no elements, of typeless formats
/// without the raw flag, with strides the host has no structured buffers
/// for. Since every buffer view of the heap is made for shaders that pick
/// them by index, one such view ended the run (2026-11-24, run 10).
fn buffer_view_ok(format: DXGI_FORMAT, first: u64, count: u32, stride: u32, raw: bool, width: u64) -> bool {
    use crate::resource::family;
    let f = format.0 as u32;
    let element = if raw {
        // raw: R32 typeless, counted in dwords, starting on 16 bytes
        if format != DXGI_FORMAT_R32_TYPELESS || stride != 0 || !first.is_multiple_of(4) {
            return false;
        }
        4
    } else if stride > 0 {
        // structured: no format, a stride the host takes
        if format != DXGI_FORMAT_UNKNOWN || stride > 2048 || !stride.is_multiple_of(4) {
            return false;
        }
        u64::from(stride)
    } else {
        // typed: a format with a size that is not typeless
        let typeless = family(f) == f && family(f + 1) == f;
        match crate::resource::element(f) {
            Some((bytes, 1)) if f != 0 && !typeless && bytes > 0 => bytes,
            _ => return false,
        }
    };
    count > 0
        && first
            .checked_add(u64::from(count))
            .and_then(|end| end.checked_mul(element))
            .is_some_and(|end| end <= width)
}

/// How many of `count` elements of `element` bytes from `first` on lie in
/// `width` bytes: the console lets a view reach past its buffer's end, the
/// host refuses one. A view with no element inside keeps its count (and is
/// refused).
fn elements_inside(first: u64, count: u32, element: u64, width: u64) -> u32 {
    let room = (width / element.max(1)).saturating_sub(first);
    match u32::try_from(room) {
        Ok(0) | Err(_) => count,
        Ok(room) => count.min(room),
    }
}

/// Diagnostics: a buffer view left null for shaders that pick views by
/// index, and why. Told at each doubling of the distinct views of a kind.
fn left_null(why: &'static str, unordered: bool, address: u64, len: u64, element: u64, first: u64) {
    if !cfg!(feature = "diagnostics") {
        return;
    }
    type Seen = std::collections::BTreeMap<(&'static str, bool, u64), std::collections::HashSet<(u64, u64)>>;
    static SEEN: Mutex<Seen> = Mutex::new(Seen::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let views = seen.entry((why, unordered, element)).or_default();
    if views.insert((address, len)) && views.len().is_power_of_two() {
        tracing::warn!(
            views = views.len(),
            unordered,
            element,
            first,
            len,
            address = format_args!("{address:#x}"),
            "buffer views left null: {why}"
        );
    }
}

/// Counts and logs (the first, then every 4096th) structured views the host
/// leaves structured: their bytes do not start on 16 bytes of their copy or
/// are not whole dwords. Translated shaders read them through raw handles,
/// which reads the wrong bytes on NVIDIA (marquezinii and rminzao, reviews
/// of upstream Marvisak/VIctory#1762).
/// shortcut: such a view needs a copy of its own bytes starting on 16
/// (upstream's `shadow::for_view` with the raw alignment, as the v2 of
/// #1762 does); this tree has no per-view copies yet.
fn left_structured(format: DXGI_FORMAT, stride: u32, offset: u64) {
    static LEFT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if format == DXGI_FORMAT_UNKNOWN && stride > 0 {
        let n = LEFT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if n.is_multiple_of(4096) {
            tracing::warn!(stride, offset, seen = n + 1, "structured buffer view left structured on the host");
        }
    }
}

fn buffer_srv(
    address: u64,
    len: u64,
    mut desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<Kept> {
    let shadow = crate::shadow::find(address, len)?;
    let offset = shadow.offset(address);
    // Off the elements of that copy: on a copy of its own bytes, from its
    // element 0 (`own_bytes`).
    let (shadow, offset) = {
        // SAFETY: a buffer view's union member.
        let b = unsafe { desc.Anonymous.Buffer };
        let unknown = desc.Format == DXGI_FORMAT_UNKNOWN;
        match own_bytes(offset, address, b.FirstElement, b.NumElements, element_size(&desc), b.StructureByteStride, unknown)
            .and_then(|(start, bytes)| crate::shadow::exact(start, bytes))
        {
            Some(own) => {
                desc.Anonymous.Buffer.FirstElement = 0;
                (own, 0)
            }
            None => (shadow, offset),
        }
    };
    // A structured view as a raw view of the same bytes (see `raw_window`).
    // SAFETY: a buffer view's union member.
    let structured = unsafe { desc.Anonymous.Buffer };
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, structured.FirstElement, structured.NumElements, structured.StructureByteStride))
        .flatten();
    if let Some((first, count)) = window {
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
        desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
            FirstElement: first,
            NumElements: count,
            StructureByteStride: 0,
            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
        };
    }
    desc.Format = bit_exact_format(desc.Format);
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    if window.is_none() {
        left_structured(desc.Format, buffer.StructureByteStride, offset);
        if element == 0 || offset % element != 0 {
            left_null("not on an element of their host copy", false, address, len, element, buffer.FirstElement);
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    // SAFETY: a live buffer.
    let width = unsafe { shadow.buffer.GetDesc() }.Width;
    let unit = if window.is_some() { 4 } else { element };
    buffer.NumElements = elements_inside(buffer.FirstElement, buffer.NumElements, unit, width);
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let why = if raw { "raw, refused by the host" } else { "refused by the host" };
        left_null(why, false, address, len, element, first);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "buffer view the host would refuse left null"
        );
        return None;
    }
    // The console has no component mapping; one the host does not know is the default's.
    if desc.Shader4ComponentMapping != D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING {
        desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    }
    let host = host()?;
    // SAFETY: a buffer view's union member.
    let b = unsafe { desc.Anonymous.Buffer };
    let key = ViewKey {
        shadow: Arc::as_ptr(&shadow) as usize,
        unordered: false,
        format: desc.Format.0,
        dimension: desc.ViewDimension.0,
        mapping: desc.Shader4ComponentMapping,
        first: b.FirstElement,
        count: b.NumElements,
        stride: b.StructureByteStride,
        flags: b.Flags.0,
    };
    // SAFETY: a live buffer and a slot of a heap of ours (the cache's or the caller's).
    cached_view(&shadow, key, at, |slot| unsafe {
        host.device.CreateShaderResourceView(&shadow.buffer, Some(&desc), slot)
    });
    Some(Some(shadow.buffer.clone()))
}

/// `VICTORY_VIEW_CACHE=1`: a buffer view a table slot needs is made once per (host copy, view description) in a
/// CPU-side heap of its own and copied into the slot (`CopyDescriptorsSimple`) every other time, instead of the
/// device making it anew for every table of every draw. pf32 (c32, the prologue cell): the six recording threads
/// spent 16.8 ms a frame together in `make_at`, most of the making in `CreateShaderResourceView` of buffer views
/// (the device and the driver ~6-7 ms). Off by default: each slot made by the device, as before.
///
/// A cached view is used only for the very host copy it was made from: the key holds the copy's address, and
/// the entry a weak handle to it, which keeps that address from being given to another copy while the entry
/// lives (a copy let go and another made at its address cannot meet the old view). The view description is
/// the one the device would be given, field by field. The cache is cut into [`VIEW_CACHE_SHARDS`] pieces, each
/// behind its own lock and holding [`VIEW_CACHE_PER`] views, the oldest made over first; a view is copied out
/// under its piece's lock, so it is not made over meanwhile.
fn view_cache_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_VIEW_CACHE.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_CACHE").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`view_cache_on`], for its thread only.
    static TEST_VIEW_CACHE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
mod view_cache_tests {
    use super::*;

    /// With the cache, the first view of a host copy is made into it and the same view again is copied from it;
    /// another description is made anew; another host copy at another address never meets the first one's view.
    /// The device stays alive throughout.
    #[test]
    fn a_buffer_view_is_made_once_and_copied_after() {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 8) else {
            return;
        };
        TEST_VIEW_CACHE.set(Some(true));
        let title = vec![0u8; 64 << 10];
        let start = title.as_ptr() as u64;
        crate::shadow::register(start as usize, start, title.len() as u64);
        let shadow = crate::shadow::find(start, title.len() as u64).expect("a host copy");
        let srv = |first: u64| D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: first,
                    NumElements: 64,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        let key = |shadow: &Arc<crate::shadow::Shadow>, first: u64| ViewKey {
            shadow: Arc::as_ptr(shadow) as usize,
            unordered: false,
            format: DXGI_FORMAT_R32_TYPELESS.0,
            dimension: D3D12_SRV_DIMENSION_BUFFER.0,
            mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            first,
            count: 64,
            stride: 0,
            flags: D3D12_BUFFER_SRV_FLAG_RAW.0,
        };
        let made = |shadow: &Arc<crate::shadow::Shadow>, first: u64, slot: u32| {
            let before = [VIEW_CACHE_ASKS[0].load(Relaxed), VIEW_CACHE_ASKS[1].load(Relaxed)];
            let desc = srv(first);
            // SAFETY: a live buffer and a slot of a heap of ours.
            cached_view(shadow, key(shadow, first), heap.cpu(slot), |at| unsafe {
                host.device.CreateShaderResourceView(&shadow.buffer, Some(&desc), at)
            });
            [VIEW_CACHE_ASKS[0].load(Relaxed) - before[0], VIEW_CACHE_ASKS[1].load(Relaxed) - before[1]]
        };
        assert_eq!(made(&shadow, 0, 0), [0, 1], "first: made");
        assert_eq!(made(&shadow, 0, 1), [1, 0], "the same view again: copied");
        assert_eq!(made(&shadow, 16, 2), [0, 1], "another description: made");
        // Another host copy (another buffer at another address): never the first one's view.
        let other_title = vec![0u8; 64 << 10];
        let other_start = other_title.as_ptr() as u64;
        crate::shadow::register(other_start as usize, other_start, other_title.len() as u64);
        let other = crate::shadow::find(other_start, other_title.len() as u64).expect("a host copy");
        assert!(!Arc::ptr_eq(&shadow, &other));
        assert_eq!(made(&other, 0, 3), [0, 1], "another copy: made");
        // Off: made by the caller every time, the cache not asked.
        TEST_VIEW_CACHE.set(Some(false));
        assert_eq!(made(&shadow, 0, 4), [0, 0]);
        TEST_VIEW_CACHE.set(None);
        // SAFETY: a plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
        crate::shadow::unregister(other_start as usize, other_start);
        crate::shadow::unregister(start as usize, start);
    }
}

const VIEW_CACHE_SHARDS: usize = 16;
const VIEW_CACHE_PER: u32 = 4096;

/// What a cached buffer view was made from ([`view_cache_on`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ViewKey {
    /// The host copy's address (`Arc::as_ptr`).
    shadow: usize,
    unordered: bool,
    format: i32,
    dimension: i32,
    /// Shader views only (0 for unordered access).
    mapping: u32,
    first: u64,
    count: u32,
    stride: u32,
    flags: i32,
}

struct ViewShard {
    map: std::collections::HashMap<ViewKey, u32>,
    /// Slot by slot: what it holds, with a weak handle to its host copy.
    slots: Vec<Option<(ViewKey, std::sync::Weak<crate::shadow::Shadow>)>>,
    /// The next slot to make over.
    hand: u32,
}

struct ViewCache {
    /// Kept alive for the cache's handles.
    _heap: ID3D12DescriptorHeap,
    start: usize,
    step: u32,
    shards: Vec<Mutex<ViewShard>>,
}

/// Since the start: views copied from the cache, and made into it.
pub(crate) static VIEW_CACHE_ASKS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

fn view_cache() -> Option<&'static ViewCache> {
    static CACHE: std::sync::OnceLock<Option<ViewCache>> = std::sync::OnceLock::new();
    CACHE
        .get_or_init(|| {
            let host = host()?;
            let total = VIEW_CACHE_SHARDS as u32 * VIEW_CACHE_PER;
            // SAFETY: plain heap creation.
            let heap: ID3D12DescriptorHeap = unsafe {
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: total,
                    ..Default::default()
                })
            }
            .map_err(|e| tracing::warn!(%e, "no heap for the buffer view cache (VICTORY_VIEW_CACHE): views made as before"))
            .ok()?;
            // SAFETY: a live heap and device.
            let (start, step) = unsafe {
                (
                    heap.GetCPUDescriptorHandleForHeapStart().ptr,
                    host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV),
                )
            };
            tracing::info!(views = total, "buffer views made once per host copy and copied into table slots (VICTORY_VIEW_CACHE=1)");
            Some(ViewCache {
                _heap: heap,
                start,
                step,
                shards: (0..VIEW_CACHE_SHARDS)
                    .map(|_| {
                        Mutex::new(ViewShard {
                            map: std::collections::HashMap::new(),
                            slots: vec![None; VIEW_CACHE_PER as usize],
                            hand: 0,
                        })
                    })
                    .collect(),
            })
        })
        .as_ref()
}

/// Writes the view `key` describes of `shadow`'s buffer at `at`: with [`view_cache_on`], copied from the cache
/// (made into it by `create` first if it holds none for this very copy); otherwise, or with no cache, made there
/// by `create`.
fn cached_view(
    shadow: &Arc<crate::shadow::Shadow>,
    key: ViewKey,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    create: impl FnOnce(D3D12_CPU_DESCRIPTOR_HANDLE),
) {
    use std::sync::atomic::Ordering::Relaxed;
    let (Some(cache), Some(host)) = (view_cache_on().then(view_cache).flatten(), host()) else {
        create(at);
        return;
    };
    let piece = (key.shadow >> 6 ^ key.first as usize ^ (key.count as usize) << 7 ^ key.unordered as usize) % VIEW_CACHE_SHARDS;
    let mut shard = cache.shards[piece].lock().unwrap_or_else(|e| e.into_inner());
    let base = piece as u32 * VIEW_CACHE_PER;
    let handle = |slot: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: cache.start + ((base + slot) * cache.step) as usize,
    };
    let hit = shard.map.get(&key).copied().filter(|&slot| {
        // The same copy (its address cannot be another copy's while the weak handle lives).
        shard.slots[slot as usize]
            .as_ref()
            .is_some_and(|(k, weak)| *k == key && std::ptr::eq(weak.as_ptr(), Arc::as_ptr(shadow)))
    });
    let slot = match hit {
        Some(slot) => {
            VIEW_CACHE_ASKS[0].fetch_add(1, Relaxed);
            slot
        }
        None => {
            VIEW_CACHE_ASKS[1].fetch_add(1, Relaxed);
            let slot = shard.hand;
            shard.hand = (shard.hand + 1) % VIEW_CACHE_PER;
            if let Some((old, _)) = shard.slots[slot as usize].take() {
                shard.map.remove(&old);
            }
            create(handle(slot));
            shard.slots[slot as usize] = Some((key, Arc::downgrade(shadow)));
            shard.map.insert(key, slot);
            slot
        }
    };
    // SAFETY: a slot of the cache's CPU-side heap (not made over while the piece's lock is held) into a slot of
    // the caller's heap.
    unsafe { host.device.CopyDescriptorsSimple(1, at, handle(slot), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    let n = VIEW_CACHE_ASKS[0].load(Relaxed) + VIEW_CACHE_ASKS[1].load(Relaxed);
    if n.is_multiple_of(1 << 20) {
        tracing::info!(
            copied = VIEW_CACHE_ASKS[0].load(Relaxed),
            made = VIEW_CACHE_ASKS[1].load(Relaxed),
            "buffer view cache, since the start: views copied from it, views made into it (VICTORY_VIEW_CACHE)"
        );
    }
}

/// An unordered access view of title buffer memory at `address` (`len`
/// bytes) on its host copy, as [`buffer_srv`]; false if the copy cannot be
/// written by shaders (upload memory).
/// shortcut: what shaders write stays in the host copy; title memory (and
/// so the CPU, and copies run on the CPU) does not see it.
fn buffer_uav(
    address: u64,
    len: u64,
    mut desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<Kept> {
    let shadow = crate::shadow::find(address, len)?;
    // Off the elements of that copy: on a copy of its own bytes, from its
    // element 0 (`own_bytes`).
    let (shadow, own) = {
        // SAFETY: a buffer view's union member.
        let b = unsafe { desc.Anonymous.Buffer };
        let element = if b.StructureByteStride > 0 {
            u64::from(b.StructureByteStride)
        } else if b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
            4
        } else {
            crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
        };
        let unknown = desc.Format == DXGI_FORMAT_UNKNOWN;
        match own_bytes(shadow.offset(address), address, b.FirstElement, b.NumElements, element, b.StructureByteStride, unknown)
            .and_then(|(start, bytes)| crate::shadow::exact(start, bytes))
        {
            Some(own) => {
                desc.Anonymous.Buffer.FirstElement = 0;
                (own, true)
            }
            None => (shadow, false),
        }
    };
    // SAFETY: a live buffer.
    let flags = unsafe { shadow.buffer.GetDesc() }.Flags;
    if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
        once!("unordered access to a buffer whose host copy shaders cannot write");
        return None;
    }
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let offset = if own { 0 } else { shadow.offset(address) };
    // A structured view as a raw view of the same bytes (see `raw_window`).
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride))
        .flatten();
    if let Some((first, count)) = window {
        buffer.FirstElement = first;
        buffer.NumElements = count;
        buffer.StructureByteStride = 0;
        buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    } else {
        left_structured(desc.Format, buffer.StructureByteStride, offset);
        if element == 0 || offset % element != 0 {
            left_null("not on an element of their host copy", true, address, len, element, buffer.FirstElement);
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    buffer.CounterOffsetInBytes = 0;
    // SAFETY: a live buffer.
    let width = unsafe { shadow.buffer.GetDesc() }.Width;
    let unit = if window.is_some() { 4 } else { element };
    buffer.NumElements = elements_inside(buffer.FirstElement, buffer.NumElements, unit, width);
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    desc.Format = bit_exact_format(desc.Format);
    if window.is_some() {
        // (Left out at first: every structured unordered access view was then
        // refused by `buffer_view_ok` and left null, runs 15 and 16.)
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
    }
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let why = if raw { "raw, refused by the host" } else { "refused by the host" };
        left_null(why, true, address, len, element, first);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "unordered buffer view the host would refuse left null"
        );
        return None;
    }
    let host = host()?;
    // SAFETY: a buffer view's union member.
    let b = unsafe { desc.Anonymous.Buffer };
    let key = ViewKey {
        shadow: Arc::as_ptr(&shadow) as usize,
        unordered: true,
        format: desc.Format.0,
        dimension: desc.ViewDimension.0,
        mapping: 0,
        first: b.FirstElement,
        count: b.NumElements,
        stride: b.StructureByteStride,
        flags: b.Flags.0,
    };
    // (No counter: `CounterOffsetInBytes` is 0 and no counter resource is given, above.)
    // SAFETY: a live buffer and a slot of a heap of ours (the cache's or the caller's).
    cached_view(&shadow, key, at, |slot| unsafe {
        host.device.CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), slot)
    });
    Some(Some(shadow.buffer.clone()))
}

/// Whether the host can make a shader (or unordered access) view of
/// `texture` in `format` (none: the texture's own). The console allows any
/// view; the host refuses (and removes the device for) views without the
/// resource's permission, of typed depth, and in another format than a
/// typed resource's. A view of a typed texture in another format of its
/// family takes the texture's format.
/// shortcut: such a view (sRGB of UNORM, say) reads without its
/// conversion; cast with castable formats if colors come out wrong.
fn fits(texture: &ID3D12Resource, mut format: Option<&mut DXGI_FORMAT>, unordered: bool) -> bool {
    use crate::resource::{DEPTH_FORMATS, family};
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let allowed = if unordered {
        d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
    } else {
        d.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0
    };
    let own = d.Format.0 as u32;
    if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        if unordered {
            crate::resource::DEPTH_UNORDERED[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        once!(
            unordered,
            format = own,
            flags = d.Flags.0,
            "view the host does not allow"
        );
        return false;
    }
    // Every family has more than one format, its typeless one first.
    let typeless = family(own) == own && family(own + 1) == own;
    if let Some(format) = format.as_deref_mut()
        && unordered
        && let Some(&(_, linear)) = crate::resource::SRGB
            .iter()
            .find(|&&(s, _)| s == format.0 as u32)
    {
        format.0 = linear as i32;
    }
    let view = format.as_ref().map_or(0, |f| f.0 as u32);
    if view == 0 {
        return !typeless;
    }
    // A view of a target whose format the host refuses, in the title's
    // format: in the stand-in the host copy has.
    if view != own && crate::resource::target_format(view) == own {
        if let Some(format) = format {
            *format = d.Format;
        }
        return true;
    }
    if family(view) != family(own) {
        once!(view, own, "view format of another family");
        return false;
    }
    if let Some(format) = format
        && !typeless
    {
        *format = d.Format;
    }
    true
}

/// The title's unordered access view of a depth texture, as a view of the
/// texture's colour twin `twin` ([`crate::resource::Twin`]): the same mip
/// and slices, in the colour format of the twin's family for a depth or
/// typeless format (R16_UNORM for 16-bit depth, R32_FLOAT for 32-bit; the
/// bits are the same). Without a description: mip 0 of every slice.
/// The twin of a stencil plane (R8) stands for the views of that plane
/// only, which become R8_UINT views of its one plane; `None` for a view of
/// the depth plane, which the twin does not stand for. The depth plane has
/// a twin of its own, viewed as a depth texture's without stencil: a view
/// in the format of the depth plane of a depth-stencil format (21, 46)
/// takes the twin's colour format too.
fn twin_uav(
    twin: &ID3D12Resource,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    // SAFETY: a live resource.
    let d = unsafe { twin.GetDesc() };
    let mut desc = desc.cloned().unwrap_or_else(|| {
        let mut all = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        if d.DepthOrArraySize > 1 {
            all.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            all.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: u32::from(d.DepthOrArraySize),
                ..Default::default()
            };
        }
        all
    });
    // A stencil plane's twin (R8 typeless, 60): the title's view is of the
    // stencil plane if it names plane 1 or a stencil view format (22, 47).
    if d.Format.0 == 60 {
        let mut plane = 0;
        match desc.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE2D => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2D };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2D = view;
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2DArray };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2DArray = view;
            }
            _ => {}
        }
        if plane != 1 && !matches!(desc.Format.0, 22 | 47) {
            return None;
        }
        desc.Format.0 = 62;
        return Some(desc);
    }
    // None, typeless and depth formats (R16: 0, 53, 55; R32: 0, 39, 40),
    // and those of a depth-stencil format's depth plane (19 to 21, 44 to
    // 46), for the twin of such a plane.
    desc.Format.0 = match (desc.Format.0, d.Format.0) {
        (0 | 53 | 55 | 19..=21 | 44..=46, 53) => 56,
        (0 | 39 | 40 | 19..=21 | 44..=46, 39) => 41,
        (other, _) => other,
    };
    Some(desc)
}

/// The size of a constant buffer view the host takes: 256-byte steps, and
/// at most 4,096 vectors (65,536 bytes, `D3D12_REQ_CONSTANT_BUFFER_ELEMENT_COUNT`).
/// The title names constant views of more (one of 1,306,368 bytes, in the
/// world); `CreateConstantBufferView` with such a size is an invalid call,
/// and NVIDIA removes the device for it (`DXGI_ERROR_INVALID_CALL`), in
/// the frame the view is made. A shader reads at most 4,096 vectors through
/// a constant view, so nothing it can read is lost.
fn constant_view_size(size: u32) -> u32 {
    const MOST: u32 = 4096 * 16;
    // The cap before the rounding (fork pull request #1206): a size within
    // 255 of the largest number would round past it, to 0 in a release
    // build, and a view of no bytes be made with no line said.
    if size > MOST {
        once!(size, "a constant buffer view over 64 KiB, made 64 KiB (the host takes no more)");
        return MOST;
    }
    // A view of no bytes stays one: a shader reads zeros through it, as on the
    // console. Rounded up from 1 it became 256 bytes of whatever lies at its
    // address in the host copy (the ring of per-draw constants among it), other
    // bytes every frame: a floor in the first rooms flickered.
    size.next_multiple_of(256)
}

/// Makes the host descriptor for `view` at `at`: the host resource it
/// views, or `None` if it cannot.
fn make(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<Kept> {
    let host = host()?;
    let device = &host.device;
    match view {
        &View::Constant(address, size) => {
            let shadow = crate::shadow::find(address, u64::from(size))?;
            let gpu = shadow.gpu(address);
            if gpu % 256 != 0 {
                once!(
                    address = format_args!("{address:#x}"),
                    "constant buffer not 256-byte aligned on the host"
                );
                return None;
            }
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: gpu,
                SizeInBytes: constant_view_size(size),
            };
            // SAFETY: a slot of our heap; the range lies in the host copy.
            unsafe { device.CreateConstantBufferView(Some(&desc), at) };
            Some(Some(shadow.buffer.clone()))
        }
        View::Shader(resource, desc) => {
            let resource = *resource as crate::object::This;
            if let Some(texture) = crate::resource::host_resource(resource) {
                // The title's views of textures with a stencil plane, as it
                // describes them (format, dimension, component mapping, a
                // pad, then first level, levels, plane): each distinct one
                // once. They say how its shaders read the stencil plane
                // (the lighting takes each pixel's material class and its
                // "inside a room" bit from it).
                #[cfg(feature = "diagnostics")]
                {
                    // SAFETY: a live resource.
                    let own = unsafe { texture.GetDesc() }.Format.0;
                    if matches!(own, 19..=22 | 44..=47) {
                        static SEEN: Mutex<Vec<(i32, Option<[u32; 10]>)>> = Mutex::new(Vec::new());
                        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                        if seen.len() < 64 && !seen.contains(&(own, *desc)) {
                            seen.push((own, *desc));
                            tracing::info!(
                                ?resource,
                                texture_format = own,
                                view = ?desc,
                                "shader view of a depth-stencil texture"
                            );
                        }
                    }
                }
                let mut desc = desc.as_ref().map(srv_desc);
                if !fits(texture, desc.as_mut().map(|d| &mut d.Format), false) {
                    return None;
                }
                // Levels on demand (`crate::tiles`): a texture made level by
                // level is shown from the first level that is the title's
                // and has memory, if the title's view starts before it (a
                // level without memory reads zeros: a black texture). The
                // title's own view mostly starts there already.
                if let Some(first) = crate::resource::first_shown(resource)
                    && first > 0
                {
                    // SAFETY: a live resource.
                    let own = unsafe { texture.GetDesc() };
                    // The texture's own view (the title gave none): all of it.
                    let whole = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: own.Format,
                        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        Shader4ComponentMapping: 5768,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_SRV {
                                MostDetailedMip: 0,
                                MipLevels: u32::MAX,
                                PlaneSlice: 0,
                                ResourceMinLODClamp: 0.0,
                            },
                        },
                    };
                    crate::tiles::show_from(desc.get_or_insert(whole), first, u32::from(own.MipLevels));
                }
                // SAFETY: a live texture and a slot of our heap.
                unsafe {
                    device.CreateShaderResourceView(
                        texture,
                        desc.as_ref().map(std::ptr::from_ref),
                        at,
                    )
                };
                Some(Some(texture.clone()))
            } else if let (Some((data, len)), Some(desc)) =
                (crate::resource::buffer_bytes(resource), desc)
            {
                buffer_srv(data as u64, len, srv_desc(desc), at)
            } else {
                None
            }
        }
        View::Unordered(resource, _counter, desc) => {
            let resource = *resource as crate::object::This;
            let Some(texture) = crate::resource::host_resource(resource) else {
                return match (crate::resource::buffer_bytes(resource), desc) {
                    (Some((data, len)), Some(desc)) => {
                        buffer_uav(data as u64, len, uav_desc(desc), at)
                    }
                    _ => None,
                };
            };
            // The first such views of depth textures are logged as the
            // title describes them (format, dimension, then mip, slices and
            // plane): they say which planes shaders write, and as what.
            if crate::resource::depth_and_unordered(resource) {
                static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 512 {
                    tracing::info!(
                        ?resource,
                        view = ?desc,
                        "unordered access view of a depth texture"
                    );
                }
            }
            let mut desc = desc.as_ref().map(uav_desc);
            // A depth texture's unordered access is its colour twin's: the
            // host gives a depth texture none.
            let twin = crate::resource::twin_resource(resource)
                .and_then(|twin| Some((twin, twin_uav(twin, desc.as_ref())?)))
                // A view of the depth plane of a texture with a stencil
                // plane: of that plane's own twin.
                .or_else(|| {
                    let twin = crate::resource::twin_plane_resource(resource)?;
                    Some((twin, twin_uav(twin, desc.as_ref())?))
                });
            let texture = match twin {
                Some((twin, view)) => {
                    desc = Some(view);
                    twin
                }
                None => texture,
            };
            if !fits(texture, desc.as_mut().map(|d| &mut d.Format), true) {
                return None;
            }
            // SAFETY: a live texture and a slot of our heap.
            unsafe {
                device.CreateUnorderedAccessView(
                    texture,
                    None::<&ID3D12Resource>,
                    desc.as_ref().map(std::ptr::from_ref),
                    at,
                )
            };
            Some(Some(texture.clone()))
        }
        View::Sampler(words) => {
            // SAFETY: 13 words in the host's layout.
            let desc = unsafe {
                std::ptr::from_ref(words)
                    .cast::<D3D12_SAMPLER_DESC>()
                    .read_unaligned()
            };
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(None)
        }
        View::ConsoleSampler(words) => {
            let desc = crate::sampler::console(words);
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(None)
        }
        View::Placed(unordered, resource, desc) => {
            if let Some(view) = placed_texture(view) {
                return make(&view, at);
            }
            const BUFFER: u32 = 1;
            if resource[0] != BUFFER {
                // Counted by kind: a shader view lands here only if no
                // resource could be made at its address.
                PLACED_NOT_MADE[usize::from(*unordered)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                // shortcut: unordered access to a texture the title placed
                // itself is not mirrored; give it a resource as shader
                // views of such textures get when a dispatch writes one.
                once!(dimension = resource[0], "placed unordered texture view not mirrored");
                return None;
            }
            // The resource description's width, after the alignment.
            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            // An empty title buffer: nothing to view, and no host copy to
            // look for (#70: such views were in flight at device removals).
            if len == 0 {
                return None;
            }
            if *unordered {
                buffer_uav(address, len, uav_desc(words), at)
            } else {
                buffer_srv(address, len, srv_desc(words), at)
            }
        }
    }
}

/// Whether a draw that is about to make a slot first makes the host copy of
/// the texture the slot shows without holding the view heap's lock
/// (`VICTORY_TEXTURE_MAKE_APART=1`; off: made inside `make`, under the lock,
/// as before).
fn make_apart() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_MAKE_APART").is_some_and(|v| v == "1"))
}

/// Whether making `view`'s slot may make a host texture first: a view of a
/// texture object that has no host copy yet (or whose copy another thread
/// is making now), or of a texture the title placed in memory itself (its
/// resource and its host copy are both made on first use, and looking them
/// up takes locks of their own: left to [`host_copy_first`]).
fn may_make_texture(view: &View) -> bool {
    const BUFFER: u32 = 1;
    match view {
        View::Shader(r, _) | View::Unordered(r, _, _) => {
            crate::resource::host_copy_pending(*r as crate::object::This)
        }
        View::Placed(false, resource, _) => resource[0] != BUFFER,
        _ => false,
    }
}

/// How many of the slots after the one the pass of textures picked by index
/// is at may have the host copies of their textures in the making by
/// threads of ours (`VICTORY_TEXTURE_MAKE_AHEAD=<n>`, at most 256; unset or
/// 0: none, the pass makes each copy as it comes to its slot, on the
/// title's thread that records). A copy is an allocation on the card and a
/// wait for its memory (0.3 ms, 150 to 270 of them a frame while a scene
/// streams in): with this the title's thread finds most of them made.
pub(crate) fn make_ahead() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_MAKE_AHEAD")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0)
            .min(256)
    })
}

/// Views handed to the threads that make host copies ahead and not yet
/// done with.
static AHEAD_WAITING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The threads that make host copies ahead of the pass.
const AHEAD_THREADS: usize = 3;

/// Has a thread of ours make the host copy of the placed texture `view`
/// shows, if it has none and fewer than [`make_ahead`] such views wait
/// already: what the pass of textures picked by index is about to ask for
/// (`draw.rs` `heap_textures`, which says which slots: only ones it will
/// make). False if the view was not taken.
pub(crate) fn make_ahead_of(view: &View) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    const BUFFER: u32 = 1;
    let View::Placed(false, resource, desc) = view else {
        return false;
    };
    if resource[0] == BUFFER {
        return false;
    }
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    if !crate::resource::placed_host_pending(address, resource) {
        return false;
    }
    if AHEAD_WAITING.load(Relaxed) >= make_ahead() {
        return false;
    }
    static TO: std::sync::OnceLock<Option<std::sync::mpsc::Sender<View>>> = std::sync::OnceLock::new();
    let to = TO.get_or_init(|| {
        let (to, from) = std::sync::mpsc::channel::<View>();
        let from = std::sync::Arc::new(Mutex::new(from));
        let mut started = 0;
        for n in 0..AHEAD_THREADS {
            let from = from.clone();
            let spawned = std::thread::Builder::new()
                .name(format!("victory-texmake-{n}"))
                .spawn(move || {
                    crate::resource::ahead_thread();
                    loop {
                        // (The lock is let go before the copy is made: the
                        // next thread takes the next view meanwhile.)
                        let view = from.lock().unwrap_or_else(|e| e.into_inner()).recv();
                        let Ok(view) = view else {
                            break;
                        };
                        host_copy_first(&view);
                        AHEAD_WAITING.fetch_sub(1, Relaxed);
                    }
                });
            started += usize::from(spawned.is_ok());
        }
        (started > 0).then_some(to)
    });
    let Some(to) = to else {
        return false;
    };
    AHEAD_WAITING.fetch_add(1, Relaxed);
    if to.send(view.clone()).is_err() {
        AHEAD_WAITING.fetch_sub(1, Relaxed);
        return false;
    }
    true
}

/// Makes the host copy of the texture `view` shows if it has none: what
/// [`make`] does first for such a view, for a caller that holds no lock of
/// the heap meanwhile. Asking is a use of the texture, as it is there.
fn host_copy_first(view: &View) {
    crate::resource::made_apart(|| match view {
        View::Shader(r, _) | View::Unordered(r, _, _) => {
            let _ = crate::resource::host_resource(*r as crate::object::This);
        }
        View::Placed(false, ..) => {
            if let Some(View::Shader(r, _)) = placed_texture(view) {
                let _ = crate::resource::host_resource(r as crate::object::This);
            }
        }
        _ => {}
    });
}

/// Placed texture views [`make`] could not make, since the start: shader
/// views (no resource at the address) and unordered access views.
pub(crate) static PLACED_NOT_MADE: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Writes of a slot with another view of the placed texture it showed,
/// since the start: the slot kept showing the old view.
pub(crate) static KEPT_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Texture slots the title wrote since the last pass over textures picked by index (the
/// passes that catch up within a frame, `draw.rs` `catch_up_ms`; after Neptune VE).
pub(crate) static FRESH_WRITES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Writes of a slot with a view of another texture than the one it showed, since the start:
/// the slot kept showing the old texture until the new one was made (after Neptune VE).
pub(crate) static KEPT_OTHER_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a slot written with a view of another texture keeps showing the one it showed until
/// the new one is made (`VICTORY_KEEP_OTHER_VIEWS=1`; off by default here, on in Neptune VE).
fn keep_other_views() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_OTHER_VIEWS").is_some_and(|v| v == "1"))
}

/// Whether the view is a shader's view of a texture: one the title placed in memory, or a
/// texture object (after Neptune VE).
fn shows_texture(view: &View) -> bool {
    const BUFFER: u32 = 1;
    match view {
        View::Placed(false, resource, _) => resource[0] != BUFFER,
        View::Shader(r, _) => crate::resource::buffer_bytes(*r as crate::object::This).is_none(),
        _ => false,
    }
}

/// Since the start: slots that went on showing their texture when their view was made stale
/// ([`HostHeap::stale_kept`]), those made null when their time was up, and those made again
/// before (after Neptune VE).
pub(crate) static STALE_KEPT: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// How long a slot made stale goes on showing its texture (`VICTORY_STALE_KEEP_MS`; unset or
/// 0: null at once, as before; Neptune VE uses 10,000). The look over the heap takes some
/// three seconds for a round and the queue its own time after that.
fn stale_keep_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| std::env::var("VICTORY_STALE_KEEP_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// Whether a slot written with another view of the placed texture it
/// shows keeps showing the old one until the new is made;
/// `VICTORY_KEEP_VIEWS=0` makes it null at once, as before.
fn keep_views() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_VIEWS").is_none_or(|v| v != "0"))
}

/// Whether both are shader views of one texture the title placed in
/// memory: the same address and the same resource description, whatever
/// part of it each shows.
fn same_placed_texture(a: &View, b: &View) -> bool {
    match (a, b) {
        (View::Placed(false, resource, desc), View::Placed(false, other, other_desc)) => {
            resource[0] != 1 && resource == other && desc[10..12] == other_desc[10..12]
        }
        _ => false,
    }
}

/// A shader view of a texture the title placed in memory itself, as a view
/// of the resource made for that memory (on first use).
pub(crate) fn placed_texture(view: &View) -> Option<View> {
    const BUFFER: u32 = 1;
    let View::Placed(false, resource, desc) = view else {
        return None;
    };
    if resource[0] == BUFFER {
        return None;
    }
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let texture = crate::resource::texture_at(address, resource)?;
    Some(View::Shader(texture as usize, desc[..10].try_into().ok()))
}

/// With `VICTORY_NULL_MAGENTA=1`, a 2D colour texture view that shows
/// nothing yet shows magenta: on the screen, a texture that is not there is
/// told from one whose contents are black. False if it is to be null.
#[cfg(feature = "diagnostics")]
fn magenta_for(desc: &[u32; 16], at: D3D12_CPU_DESCRIPTOR_HANDLE) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_NULL_MAGENTA").is_some_and(|v| v == "1")) {
        return false;
    }
    // Block-compressed colour (BC1 to BC3, BC7) and 8-bit RGBA and BGRA.
    let colour = matches!(desc[0], 27..=29 | 70..=78 | 87..=91 | 97..=99);
    if desc[1] != D3D12_SRV_DIMENSION_TEXTURE2D.0 as u32 || !colour {
        return false;
    }
    let (Some(host), Some(texture)) = (host(), magenta()) else {
        return false;
    };
    // SAFETY: a slot of our heap and a live texture.
    unsafe { host.device.CreateShaderResourceView(texture, None, at) };
    true
}

/// One magenta texel, written by the processor.
#[cfg(feature = "diagnostics")]
fn magenta() -> Option<&'static ID3D12Resource> {
    static TEXTURE: std::sync::OnceLock<Option<ID3D12Resource>> = std::sync::OnceLock::new();
    TEXTURE
        .get_or_init(|| {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 1,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            let mut texture: Option<ID3D12Resource> = None;
            // SAFETY: valid descriptions and an out pointer; the texel is
            // written while nothing reads the texture.
            unsafe {
                host()?
                    .device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut texture,
                    )
                    .ok()?;
                let texture = texture?;
                texture.Map(0, None, None).ok()?;
                let texel = [255u8, 0, 255, 255];
                texture.WriteToSubresource(0, None, texel.as_ptr().cast(), 4, 4).ok()?;
                texture.Unmap(0, None);
                Some(texture)
            }
        })
        .as_ref()
}

/// A null view of the kind `view` is, for a slot whose view the host
/// cannot make: unordered access (to a buffer or a 2D texture) or a shader
/// view. Writes to it are dropped, reads give zeros.
fn null_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    // Unordered views: whether a buffer, and the title's view dimension.
    let (buffer, dimension) = match view {
        View::Unordered(r, _, desc) => (
            is_buffer(r) || desc.is_some_and(|d| d[1] == 1),
            desc.map(|d| d[1]),
        ),
        View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
        // Shader views of buffers read nothing through a null buffer view:
        // a null 2D view where the shader expects a buffer is a mismatch
        // the hardware does not survive in general (GPU-based validation
        // reports it).
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            return null_buffer_view(at);
        }
        View::Placed(false, resource, _) if resource[0] == 1 => return null_buffer_view(at),
        // Textures: a null view of the title's dimension (1D, arrays, 3D,
        // cubes), not always 2D.
        View::Shader(_, Some(desc)) => return null_like(desc, at),
        View::Placed(false, _, desc) => {
            #[cfg(feature = "diagnostics")]
            if magenta_for(desc, at) {
                return;
            }
            return null_like(desc[..10].try_into().unwrap_or(&[0; 10]), at);
        }
        View::Constant(..) => {
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            // SAFETY: a slot of our heap; a zero location makes a null view.
            return unsafe { host.device.CreateConstantBufferView(Some(&desc), at) };
        }
        _ => return null_view(at),
    };
    let desc = if buffer {
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            ..Default::default()
        }
    } else {
        null_uav_desc(dimension)
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device.CreateUnorderedAccessView(
            None::<&ID3D12Resource>,
            None::<&ID3D12Resource>,
            Some(&desc),
            at,
        )
    };
}

/// A null texture UAV of the title's view dimension (1D, 1D or 2D arrays,
/// 3D), 2D if it names none: a 2D null view where the shader writes a 3D
/// texture is a mismatch GPU-based validation reports (the world's wind
/// field, CS_CopyWindFieldBeforeUpdateWithSmooth, 2026-11-24).
fn null_uav_desc(dimension: Option<u32>) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    match dimension.map(|d| D3D12_UAV_DIMENSION(d as i32)) {
        Some(D3D12_UAV_DIMENSION_TEXTURE1D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE3D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                WSize: u32::MAX,
                ..Default::default()
            };
        }
        _ => {}
    }
    desc
}

/// A buffer view that reads zeros (raw, as translated shaders mostly read
/// buffers).
fn null_buffer_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                NumElements: 1,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A texture view that reads zeros with the dimension (and mip and array
/// counts) of the title's description `words`; 2D if it names none.
fn null_like(words: &[u32; 10], at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    const TEXTURES: std::ops::RangeInclusive<u32> = 2..=10;
    if !TEXTURES.contains(&words[1]) {
        return null_view(at);
    }
    let Some(host) = host() else { return };
    // One mip, one slice or cube, plane 0: fields a null view still checks.
    let mut w = [0u32; 10];
    w[1] = words[1];
    match words[1] {
        6 => {}
        7 => w[5] = 1,
        3 | 5 | 10 => (w[5], w[7]) = (1, 1),
        _ => w[5] = 1,
    }
    let mut desc = srv_desc(&w);
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A view that reads zeros, for slots whose view the host cannot make.
/// shortcut: slots with no view at all (kind unknown) get this null 2D
/// view; null buffer views there did not stop the world's low-address
/// page faults (2026-11-24, run w10), so they are not the cause.
fn null_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A range of dynamic slots is given back only to the heap that took it:
    /// the title can release a heap while a list still holds slots of it,
    /// and a later heap can be made at the same address before that list is
    /// reset (fx pull request #1324, CwWwWwW).
    #[cfg(windows)]
    #[test]
    fn dynamic_slots_are_given_back_only_to_the_heap_that_took_them() {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(a) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let Some(b) = HostHeap::new(false, 4) else {
            return;
        };
        assert_ne!(a.id(), b.id());
        let first = a.dynamic(2).expect("two dynamic slots");
        let free = a.free.load(Relaxed);
        a.release(b.id(), first, 2);
        assert_eq!(
            a.free.load(Relaxed),
            free,
            "another heap's identity gave the range back"
        );
        a.release(a.id(), first, 2);
        assert_eq!(
            a.free.load(Relaxed),
            free + 2,
            "their own heap did not get the range back"
        );
    }

    /// A constant view is made in 256-byte steps and at most 64 KiB, the
    /// most the host takes (a larger size removes the device on NVIDIA).
    #[test]
    fn constant_views_are_at_most_64_kib() {
        assert_eq!(constant_view_size(0), 0);
        assert_eq!(constant_view_size(1), 256);
        assert_eq!(constant_view_size(16), 256);
        assert_eq!(constant_view_size(256), 256);
        assert_eq!(constant_view_size(65_536), 65_536);
        assert_eq!(constant_view_size(1_306_368), 65_536);
        assert_eq!(constant_view_size(65_537), 65_536);
        assert_eq!(constant_view_size(u32::MAX), 65_536);
        assert_eq!(constant_view_size(u32::MAX - 100), 65_536);
    }

    /// Typed buffer views of 32-bit integer formats are made in the float
    /// format of the same width (the shaders' float loads and stores then
    /// move the bits); every other format is the title's.
    #[test]
    fn typed_buffer_views_of_32_bit_integers_move_bits() {
        for (title, host) in [
            (DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32_FLOAT),
            (DXGI_FORMAT_R32_SINT, DXGI_FORMAT_R32_FLOAT),
            (DXGI_FORMAT_R32G32_UINT, DXGI_FORMAT_R32G32_FLOAT),
            (DXGI_FORMAT_R32G32B32_SINT, DXGI_FORMAT_R32G32B32_FLOAT),
            (DXGI_FORMAT_R32G32B32A32_UINT, DXGI_FORMAT_R32G32B32A32_FLOAT),
        ] {
            assert_eq!(bit_exact_format(title), host);
            assert_eq!(
                crate::resource::element(title.0 as u32),
                crate::resource::element(host.0 as u32)
            );
        }
        for kept in [
            DXGI_FORMAT_R32_FLOAT,
            DXGI_FORMAT_R32_TYPELESS,
            DXGI_FORMAT_UNKNOWN,
            DXGI_FORMAT_R16G16_UINT,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ] {
            assert_eq!(bit_exact_format(kept), kept);
        }
    }

    /// The unsigned twin of a 16-bit float or signed format has its layout,
    /// and only buffer views in such a format are shown as another view.
    #[test]
    fn only_16_bit_float_and_signed_buffer_views_get_an_unsigned_twin() {
        for (format, unsigned) in [(10, 12), (14, 12), (34, 36), (38, 36), (54, 57), (59, 57)] {
            assert_eq!(half_format(format), Some(unsigned));
            assert_eq!(
                crate::resource::element(format),
                crate::resource::element(unsigned),
                "format {format}"
            );
        }
        // The unsigned formats themselves, normalised 16-bit formats, and
        // wider and narrower ones.
        for other in [0, 12, 36, 57, 11, 13, 35, 37, 56, 58, 42, 17, 30, 61] {
            assert_eq!(half_format(other), None, "format {other}");
        }
        const BUFFER: u32 = 1;
        let words = |format: u32, dimension: u32| [format, dimension, 5768, 0, 0, 0, 64, 0, 0, 0];
        // R16G16B16A16_FLOAT: a buffer of halves a program moves as they are.
        assert_eq!(
            half_view(&View::Unordered(7, 0, Some(words(10, BUFFER)))),
            Some(View::Unordered(7, 0, Some(words(12, BUFFER))))
        );
        assert_eq!(
            half_view(&View::Shader(7, Some(words(54, BUFFER)))),
            Some(View::Shader(7, Some(words(57, BUFFER))))
        );
        let mut placed = [0u32; 16];
        placed[..10].copy_from_slice(&words(38, BUFFER));
        placed[10] = 0x1234_0000;
        let mut twin = placed;
        twin[0] = 36;
        let memory = [BUFFER, 0, 0, 0, 512, 0, 1, 0x1_0001, 0, 1, 0, 1, 0, 0];
        assert_eq!(
            half_view(&View::Placed(true, memory, placed)),
            Some(View::Placed(true, memory, twin))
        );
        // The title's kind (R16G16B16A16_UINT and R16_UINT buffers), a
        // texture view (dimension 4: 2D), a view without a description, a
        // constant buffer: the title's own.
        assert_eq!(
            half_view(&View::Unordered(7, 0, Some(words(12, BUFFER)))),
            None
        );
        assert_eq!(half_view(&View::Shader(7, Some(words(57, BUFFER)))), None);
        assert_eq!(half_view(&View::Unordered(7, 0, Some(words(10, 4)))), None);
        assert_eq!(half_view(&View::Shader(7, None)), None);
        assert_eq!(half_view(&View::Constant(0x1000, 256)), None);
    }

    /// The buffer views through which the integers a shader moves halves
    /// as are not what the console gives are named; the title's are not.
    #[test]
    fn views_whose_values_the_console_would_convert_are_named() {
        const BUFFER: u32 = 1;
        let words = |format: u32, dimension: u32| [format, dimension, 5768, 0, 0, 0, 64, 0, 0, 0];
        for exact in [10, 12, 14, 34, 36, 38, 54, 57, 59, 25, 30, 50, 62] {
            let view = View::Unordered(7, 0, Some(words(exact, BUFFER)));
            assert_eq!(half_inexact(&view), None, "format {exact}");
        }
        // R32_FLOAT, R32_UINT, R16G16B16A16_UNORM, R8G8B8A8_UNORM, R8_SINT,
        // and a structured or raw view (no format).
        for inexact in [41, 42, 11, 28, 64, 0] {
            let view = View::Shader(7, Some(words(inexact, BUFFER)));
            assert_eq!(half_inexact(&view), Some(inexact));
        }
        let mut placed = [0u32; 16];
        placed[..10].copy_from_slice(&words(41, BUFFER));
        let memory = [BUFFER, 0, 0, 0, 512, 0, 1, 0x1_0001, 0, 1, 0, 1, 0, 0];
        assert_eq!(half_inexact(&View::Placed(true, memory, placed)), Some(41));
        // Not a buffer view.
        assert_eq!(half_inexact(&View::Shader(7, Some(words(41, 4)))), None);
        assert_eq!(half_inexact(&View::Constant(0x1000, 256)), None);
    }

    /// The two ways a translated `buffer_load_format_d16_xyzw` and
    /// `buffer_store_format_d16_xyzw` have moved a typed buffer's 16-bit
    /// channels, on the host device, over a buffer that holds every 16-bit
    /// pattern. As unsigned integers through an unsigned view (the title's
    /// own R16G16B16A16_UINT, or the twin `half_view` gives a float one)
    /// every pattern comes back as it was. By way of floats, as before
    /// (load as floats, each to its half's bits; each half widened and
    /// stored as a float): through the title's integer view that is
    /// outside what D3D12 defines, and what the device gives is printed,
    /// not checked (1 pattern of 65,536 on the cards tried: the network
    /// that moves the title's faces computed zeros).
    #[test]
    fn halves_cross_an_unsigned_buffer_view_unchanged() {
        const MOVES: &str = r#"
#define RS "DescriptorTable(UAV(u0, numDescriptors=2))"
#ifdef BY_FLOATS
RWBuffer<float4> from : register(u0);
RWBuffer<float4> to : register(u1);
#else
RWBuffer<uint4> from : register(u0);
RWBuffer<uint4> to : register(u1);
#endif
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void BY_FLOATS_OR_NOT(uint3 id : SV_DispatchThreadID) {
#ifdef BY_FLOATS
    uint4 h = f32tof16(from[id.x]);
#else
    uint4 h = from[id.x] & 0xffff;
#endif
    uint low = h.x | h.y << 16;
    uint high = h.z | h.w << 16;
#ifdef BY_FLOATS
    to[id.x] = float4(f16tof32(low), f16tof32(low >> 16), f16tof32(high), f16tof32(high >> 16));
#else
    to[id.x] = uint4(low & 0xffff, low >> 16, high & 0xffff, high >> 16);
#endif
}
"#;
        const ELEMENTS: usize = 1 << 14;
        const BYTES: u64 = ELEMENTS as u64 * 8;
        const TITLES: u32 = 12; // R16G16B16A16_UINT
        let Some(host) = host() else {
            return; // no host GPU
        };
        let heap: ID3D12DescriptorHeap = {
            let desc = D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 2,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            };
            // SAFETY: plain heap creation.
            unsafe { host.device.CreateDescriptorHeap(&desc) }.expect("a view heap")
        };
        // How many of the 65,536 patterns come back as they were, moved by
        // the program `by_floats` or not, through views in `format`.
        let moved = |by_floats: bool, format: u32| -> usize {
            let source = if by_floats {
                MOVES
                    .replace("BY_FLOATS_OR_NOT", "main")
                    .replace("#ifdef BY_FLOATS", "#if 1")
            } else {
                MOVES
                    .replace("BY_FLOATS_OR_NOT", "main")
                    .replace("#ifdef BY_FLOATS", "#if 0")
            };
            let code = crate::host::compile(
                &source,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
            )
            .expect("the test's shader");
            let (from, filled) = host.shared_buffer(BYTES).expect("a buffer");
            let (to, result) = host.shared_buffer(BYTES).expect("a buffer");
            // SAFETY: the shader's own root signature and plain creation
            // calls; both mappings hold `BYTES` bytes; the views are of
            // live buffers, in slots of the heap made above; an open list.
            unsafe {
                let root: ID3D12RootSignature = host
                    .device
                    .CreateRootSignature(0, &code)
                    .expect("a root signature");
                let pso: ID3D12PipelineState = host
                    .device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: code.as_ptr().cast(),
                            BytecodeLength: code.len(),
                        },
                        ..Default::default()
                    })
                    .expect("a pipeline");
                let filled = std::slice::from_raw_parts_mut(filled.cast::<u16>(), ELEMENTS * 4);
                for (pattern, half) in filled.iter_mut().enumerate() {
                    *half = pattern as u16;
                }
                std::ptr::write_bytes(result, 0xee, BYTES as usize);
                let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT(format as i32),
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV {
                            NumElements: ELEMENTS as u32,
                            ..Default::default()
                        },
                    },
                };
                let start = heap.GetCPUDescriptorHandleForHeapStart();
                let step = host
                    .device
                    .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                    as usize;
                host.device.CreateUnorderedAccessView(
                    &from,
                    None::<&ID3D12Resource>,
                    Some(&view),
                    start,
                );
                let second = D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: start.ptr + step,
                };
                host.device.CreateUnorderedAccessView(
                    &to,
                    None::<&ID3D12Resource>,
                    Some(&view),
                    second,
                );
                let list = host.new_list().expect("a host list");
                list.list().SetDescriptorHeaps(&[Some(heap.clone())]);
                list.list().SetComputeRootSignature(&root);
                list.list().SetPipelineState(&pso);
                list.list()
                    .SetComputeRootDescriptorTable(0, heap.GetGPUDescriptorHandleForHeapStart());
                list.list().Dispatch(ELEMENTS as u32 / 64, 1, 1);
                list.close();
                host.execute(&[&list]);
                assert!(
                    host.device.GetDeviceRemovedReason().is_ok(),
                    "the device, after views in format {format}"
                );
                let result = std::slice::from_raw_parts(result.cast::<u16>(), ELEMENTS * 4);
                (0..=u16::MAX)
                    .filter(|&p| result[usize::from(p)] == p)
                    .count()
            }
        };
        // A float view of halves is shown as the title's kind of view.
        assert_eq!(half_format(10), Some(TITLES));
        let unsigned = moved(false, TITLES);
        let by_floats = moved(true, TITLES);
        eprintln!(
            "halves through an R16G16B16A16_UINT buffer view: {unsigned} of 65536 patterns came back unchanged moved as unsigned integers, {by_floats} moved by way of floats"
        );
        assert_eq!(
            unsigned, 65_536,
            "patterns unchanged, moved as unsigned integers"
        );
    }

    /// A null texture UAV keeps the title's dimension (3D for the world's
    /// wind field), and is 2D when the title names none.
    #[test]
    fn null_uavs_keep_the_titles_dimension() {
        let d = null_uav_desc(Some(8));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE3D);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture3D.WSize }, u32::MAX);
        let d = null_uav_desc(Some(5));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE2DARRAY);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture2DArray.ArraySize }, 1);
        let dimension = |d| null_uav_desc(d).ViewDimension;
        assert_eq!(dimension(Some(2)), D3D12_UAV_DIMENSION_TEXTURE1D);
        assert_eq!(dimension(Some(4)), D3D12_UAV_DIMENSION_TEXTURE2D);
        assert_eq!(dimension(None), D3D12_UAV_DIMENSION_TEXTURE2D);
        // Multisampled UAVs need a cap; they stay 2D.
        assert_eq!(dimension(Some(6)), D3D12_UAV_DIMENSION_TEXTURE2D);
    }

    /// What the texture code asks of the spans (levels on demand): where
    /// the next texture starts inside a span, the lowest level a view of a
    /// texture shows, and a texture's slots.
    #[test]
    fn spans_say_the_next_start_and_the_lowest_level_viewed() {
        let mut spans = Spans::default();
        // A 512x512 texture of 0x56000 bytes viewed from levels 3 and 1,
        // and the next one 0x6000 after it (run 188).
        spans.note(1, 0x1_0000, 0x1_0000 + 0x5_6000, true);
        spans.shows(1, 3);
        spans.note(2, 0x1_0000, 0x1_0000 + 0x5_6000, true);
        spans.shows(2, 1);
        spans.note(3, 0x1_6000, 0x1_6000 + 0x5_6000, true);
        assert_eq!(spans.next_start(0x1_0000, 0x1_0000 + 0x5_6000), Some(0x1_6000));
        assert_eq!(spans.next_start(0x1_6000, 0x1_6000 + 0x5_6000), None);
        assert_eq!(spans.first_viewed(0x1_0000), Some(1));
        assert_eq!(spans.first_viewed(0x1_6000), None);
        assert_eq!(spans.slots_at(0x1_0000), vec![1, 2]);
        // The view from level 1 goes: the texture is viewed from level 3.
        spans.forget(2);
        assert_eq!(spans.first_viewed(0x1_0000), Some(3));
    }

    /// Views of one placed texture are told from views of others by the
    /// address and the resource description, not by what they show.
    #[test]
    fn views_of_one_placed_texture_are_told_by_address_and_description() {
        let texture = [3, 0, 0, 0, 512, 0, 512, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let view = |resource: [u32; 14], first_mip: u32, address: u32| {
            let mut desc = [0u32; 16];
            (desc[0], desc[1], desc[4], desc[5], desc[10], desc[11]) = (98, 4, first_mip, 8 - first_mip, address, 0xb);
            View::Placed(false, resource, desc)
        };
        let low = view(texture, 3, 0x1000_0000);
        // more mips of the same texture
        assert!(same_placed_texture(&low, &view(texture, 0, 0x1000_0000)));
        // another address, another description, a buffer, an unordered view
        assert!(!same_placed_texture(&low, &view(texture, 3, 0x2000_0000)));
        let mut wider = texture;
        wider[4] = 1024;
        assert!(!same_placed_texture(&low, &view(wider, 3, 0x1000_0000)));
        let mut buffer = texture;
        buffer[0] = 1;
        assert!(!same_placed_texture(&view(buffer, 3, 0x1000_0000), &view(buffer, 3, 0x1000_0000)));
        let View::Placed(_, resource, desc) = low.clone() else { unreachable!() };
        assert!(!same_placed_texture(&low, &View::Placed(true, resource, desc)));
        assert!(!same_placed_texture(&low, &View::Shader(0, None)));
    }

    /// The texture that stands for missing ones can be made and viewed.
    #[cfg(feature = "diagnostics")]
    #[test]
    fn a_magenta_texture_is_made() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let texture = magenta().expect("the texture");
        // SAFETY: a slot of our heap and a live texture.
        unsafe { host.device.CreateShaderResourceView(texture, None, heap.cpu(0)) };
        // SAFETY: a plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// A null 3D UAV made on the real device leaves it alive.
    #[test]
    fn null_3d_uav_is_accepted_by_the_device() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let view = View::Unordered(0, 0, Some([28, 8, 0, 0, 0, 0, 0, 0, 0, 0]));
        null_for(&view, heap.cpu(0));
        // SAFETY: a plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// Dynamic slots stay taken until given back, and runs do not wrap.
    #[test]
    fn a_structured_view_made_raw_passes_the_host_check() {
        // 100 elements of 20 bytes from element 8, in a copy that starts 32
        // bytes before the view's memory: bytes 192..2192.
        let (first, count) = raw_window(32, 8, 100, 20).unwrap();
        assert_eq!((first, count), (48, 500));
        assert!(buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 4096));
        // the format a raw view must name; the structured one's is refused
        assert!(!buffer_view_ok(DXGI_FORMAT_UNKNOWN, first, count, 0, true, 4096));
        // past the buffer, not on 16 bytes, no elements
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 2000));
        assert!(raw_window(4, 0, 100, 20).is_none());
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, 0, 0, 0, true, 4096));
        // a structured view the host takes as it is
        assert!(buffer_view_ok(DXGI_FORMAT_UNKNOWN, 1, 10, 12, false, 4096));
    }

    /// The queue of textures picked by index serves the slots looked at
    /// before first, then the newest write and the oldest in turns; a
    /// slot whose memory is not there is looked at again after
    /// 1, 2, 4 frames up to the limit; and what the pass reports about a
    /// slot written again meanwhile is dropped.
    #[test]
    fn constant_views_are_whole_and_at_most_64_kib() {
        assert_eq!(constant_view_size(1), 256);
        assert_eq!(constant_view_size(969_472), 65_536);
    }

    #[test]
    fn views_past_the_end_are_cut_to_the_elements_inside() {
        assert_eq!(elements_inside(0, 10, 16, 160), 10);
        assert_eq!(elements_inside(4, 10, 16, 160), 6);
        assert_eq!(elements_inside(4, 10, 16, 167), 6);
        // Nothing inside: as it was, for the host check to refuse.
        assert_eq!(elements_inside(10, 10, 16, 160), 10);
        assert_eq!(elements_inside(0, 7, 4, 1 << 40), 7);
    }

    #[test]
    fn the_texture_queue_serves_the_newest_writes_first() {
        let mut q = TextureQueue::default();
        // Slots 10..18 written in frames 1..9, slot 5 last.
        for i in 0..8u32 {
            q.written(10 + i, u64::from(i) + 1, 0, false);
        }
        q.written(5, 9, 0, false);
        let order: Vec<u32> = q.due(9, 100).into_iter().map(|d| d.0).collect();
        // newest, oldest, newest, oldest, and so on
        assert_eq!(order, [5, 10, 17, 11, 16, 12, 15, 13, 14]);
        assert_eq!(q.due(9, 2).len(), 2);
        assert_eq!(q.census(9), [9, 9, 0, 0, 8]);
        // Slot 17's memory is not mapped: again next frame, then in 2, 4, 4.
        let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
        let w17 = write(&q, 17);
        let mut frame = 9;
        for wait in [1, 2, 4, 4] {
            q.later(17, w17, frame, 4);
            assert!(!q.due(frame + wait - 1, 100).iter().any(|d| d.0 == 17));
            frame += wait;
            // Due again, and ahead of every slot never looked at.
            assert_eq!(q.due(frame, 100)[0].0, 17);
        }
        assert_eq!(q.census(9)[2], 1);
        q.done(17, w17);
        assert!(!q.due(u64::MAX, 100).iter().any(|d| d.0 == 17));
        // Uploaded with part of its memory there: kept, with what was there.
        let w16 = write(&q, 16);
        q.partly(16, w16, 12, 4096);
        assert_eq!(q.mapped(16), 4096);
        assert_eq!(q.due(12, 100)[0].0, 16);
        // The title writes slot 16 again while the pass works on it: what
        // the pass then says about the old write changes nothing.
        q.written(16, 13, 0, false);
        q.done(16, w16);
        q.later(16, w16, 13, 4);
        assert_eq!(q.mapped(16), 0);
        assert_eq!(q.due(13, 100)[0].0, 16);
        // A draw that makes the host slot (`seen`) keeps what the queue knows,
        let w15 = write(&q, 15);
        q.partly(15, w15, 20, 8192);
        q.written(15, 14, 0, true);
        assert_eq!(q.mapped(15), 8192);
        // and queues a slot the queue did not hold.
        q.written(99, 14, 0, true);
        assert!(q.due(14, 100).iter().any(|d| d.0 == 99));
        // A write due later (a table's slot) is not handed out before.
        q.written(98, 14, 16, false);
        assert!(!q.due(15, 100).iter().any(|d| d.0 == 98));
        assert!(q.due(16, 100).iter().any(|d| d.0 == 98));
    }

    /// Slots held back for lack of room on the card are not handed out
    /// until their frame, keep their place, are not counted as waiting
    /// for their memory, and all come back at once when the card has room;
    /// a slot written again meanwhile is the title's new write.
    #[test]
    fn slots_held_for_lack_of_room_come_back_when_there_is_room() {
        let mut q = TextureQueue::default();
        for i in 0..4u32 {
            q.written(20 + i, 1, 0, false);
        }
        let due = q.due(1, 100);
        assert_eq!(due.len(), 4);
        // The card is full: slots 20 and 21 are held back until frame 101.
        for &(index, write) in due.iter().filter(|d| d.0 < 22) {
            q.hold(index, write, 101);
        }
        let now: Vec<u32> = q.due(2, 100).into_iter().map(|d| d.0).collect();
        assert!(!now.contains(&20) && !now.contains(&21));
        assert!(now.contains(&22) && now.contains(&23));
        assert_eq!(q.census(2)[2], 0, "held slots do not wait for their memory");
        // Due again at their frame, in the order they had.
        assert_eq!(q.due(101, 100), due);
        // Slot 21 is written again while held: due as written.
        q.written(21, 3, 0, false);
        assert!(q.due(3, 100).iter().any(|d| d.0 == 21));
        // Room again at frame 5: slot 20 is due at once, and only it was
        // still held as it was.
        assert_eq!(q.room(5), 1);
        assert!(q.due(5, 100).iter().any(|d| d.0 == 20));
        assert_eq!(q.room(6), 0);
    }

    /// The slots a draw names are handed out whatever their turn: not due
    /// yet, or held back for lack of room. One uploaded whole that waits
    /// for another look is not waiting for its upload; put back, it is
    /// due at once as a slot written now, and so is one the queue did not
    /// hold. A slot that waits for its upload already keeps its place.
    #[test]
    fn slots_a_draw_names_are_handed_out_whatever_their_turn() {
        let mut q = TextureQueue::default();
        q.written(5, 1, 0, false);
        q.written(6, 1, 50, false);
        q.written(7, 1, 0, false);
        let due = q.due(1, 100);
        let write = |index: u32| due.iter().find(|d| d.0 == index).map(|d| d.1).unwrap();
        assert!(!due.iter().any(|d| d.0 == 6), "slot 6 is not due before frame 50");
        q.hold(7, write(7), 101);
        let named = |q: &TextureQueue| -> Vec<u32> { q.queued(&[5, 6, 7, 8]).into_iter().map(|d| d.0).collect() };
        assert_eq!(named(&q), [5, 6, 7]);
        assert_eq!(q.queued(&[7]), [(7, write(7))], "with the write the pass hands back");
        q.recheck(5, write(5), 9, (0x1000, 0x100), 1234, 0, 1);
        assert_eq!(named(&q), [6, 7]);
        let six = q.queued(&[6]);
        q.requeue(&[5, 6, 8], 3);
        assert_eq!(named(&q), [5, 6, 7, 8]);
        assert_eq!(q.checked(5), None);
        assert_eq!(q.queued(&[6]), six, "slot 6 waited already: as it was");
        let now: Vec<u32> = q.due(3, 100).into_iter().map(|d| d.0).collect();
        assert!(now.contains(&5) && now.contains(&8) && !now.contains(&6) && !now.contains(&7));
    }

    /// Textures of which only the smallest levels are held, packed into
    /// one another's address range (the three of run 188: 0x2c000 bytes
    /// each at full size, their starts 0x2000 and 0x4000 apart): writing
    /// any of them, in any order and again, leaves the others.
    #[test]
    fn packed_neighbours_stay() {
        let mut spans = Spans::default();
        assert_eq!(spans.rule, Rule::Start);
        let at = 0xb_86bf_8000u64;
        let (a, b, c) = (at, at + 0x2000, at + 0x6000);
        assert!(spans.note(105_998, a, a + 0x2c000, true).is_empty());
        assert!(spans.note(106_004, b, b + 0x2c000, true).is_empty());
        assert!(spans.note(108_521, c, c + 0x2c000, true).is_empty());
        // The first written again (as a title does when levels arrive),
        // from another slot too: its span reaches over the other two.
        assert!(spans.note(7, a, a + 0x2c000, true).is_empty());
        assert!(spans.note(106_004, b, b + 0x2c000, true).is_empty());
        let mut all = spans.slots_in(0, u64::MAX);
        all.sort_unstable();
        assert_eq!(all, [7, 105_998, 106_004, 108_521]);
        // A draw makes a slot of the second texture: it is one of them.
        assert!(spans.note(9, b, b + 0x2c000, false).is_empty());
        assert_eq!(spans.by_slot.get(&9), Some(&b));
    }

    /// The next texture after one shorter than [`HEAD`]: none, not a panic
    /// (the range asked of the map would start past its end). After
    /// wolfattack199/victory-fork 37dd9397.
    #[test]
    fn a_span_shorter_than_its_head_has_no_next_start() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at + 0x800, at + 0x1800, true).is_empty());
        assert_eq!(spans.next_start(at, at + 0x800), None);
        assert_eq!(spans.next_start(at, at + HEAD), None);
        assert_eq!(spans.next_start(at, at + 0x10000), None, "within the head");
        assert_eq!(spans.next_start(at - HEAD, at + 0x10000), Some(at + 0x800));
    }

    /// A texture written where another starts replaces it: at the same
    /// address with another length, or inside the block of its smallest
    /// levels. The packed neighbours of the one replaced stay.
    #[test]
    fn a_texture_written_at_the_start_of_another_replaces_it() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        // Another length from the same start: slot 1 is stale, slot 2 not.
        assert_eq!(spans.note(3, at, at + 0xb000, true), [1]);
        // A start inside the first 4 KiB of slot 3's texture: stale too.
        assert_eq!(spans.note(4, at + 0x800, at + 0x1800, true), [3]);
        // And the other way: a texture that starts just before one.
        assert_eq!(spans.note(5, at + 0x1800, at + 0x4800, true), [2]);
        let mut left = spans.slots_in(0, u64::MAX);
        left.sort_unstable();
        assert_eq!(left, [4, 5]);
        // Exactly 4 KiB apart: both there.
        assert!(spans.note(6, at + 0x2800, at + 0x3800, true).is_empty());
        // A draw's view that clashes is left out, and nothing is stale.
        assert!(spans.note(8, at + 0x900, at + 0x2900, false).is_empty());
        assert_eq!(spans.by_slot.get(&8), None);
        assert_eq!(spans.by_slot.len(), 3);
    }

    /// The fault of the default rule ([`Rule::Start`]) with textures smaller
    /// than its 4 KiB head packed side by side: each view written takes its
    /// neighbours out though none overlaps it, and a draw's view of one is
    /// left out while a neighbour is in. Counted ([`STALE_NEAR`]).
    #[test]
    fn under_the_start_rule_small_packed_neighbours_take_each_other_out() {
        use std::sync::atomic::Ordering::Relaxed;
        let mut spans = Spans::default();
        let at = 0x8_0000_0000u64;
        let before = STALE_NEAR[0].load(Relaxed);
        assert!(spans.note(1, at, at + 0x200, true).is_empty());
        assert_eq!(spans.note(2, at + 0x200, at + 0x400, true), [1], "the neighbour before it, which ends where it starts");
        assert_eq!(spans.note(3, at, at + 0x200, true), [2], "and the one after it");
        assert!(STALE_NEAR[0].load(Relaxed) >= before + 2, "both counted as neighbours the view does not meet");
        // A draw's view of the neighbour is left out of the spans.
        assert!(spans.note(4, at + 0x200, at + 0x400, false).is_empty());
        assert_eq!(spans.by_slot.get(&4), None);
    }

    /// [`Rule::Head`] (`VICTORY_STALE_TEXTURES=head`; after fx pull request
    /// #1391, Nikita Romanovich): small textures packed inside 4 KiB stay
    /// beside each other, a draw's view of one is noted, and a view that
    /// really overlaps still replaces what it overlaps.
    #[test]
    fn under_the_head_rule_small_packed_neighbours_stay() {
        use std::sync::atomic::Ordering::Relaxed;
        let mut spans = Spans { rule: Rule::Head, ..Default::default() };
        let at = 0x8_0000_0000u64;
        let kept = STALE_NEAR[1].load(Relaxed);
        assert!(spans.note(1, at, at + 0x200, true).is_empty());
        assert!(spans.note(2, at + 0x200, at + 0x400, true).is_empty());
        assert!(spans.note(3, at + 0x400, at + 0x800, true).is_empty());
        assert!(spans.note(4, at + 0x800, at + 0x1000, true).is_empty());
        let mut all = spans.slots_in(0, u64::MAX);
        all.sort_unstable();
        assert_eq!(all, [1, 2, 3, 4]);
        assert!(STALE_NEAR[1].load(Relaxed) >= kept + 3, "the neighbours kept are counted");
        // A draw's view of a neighbour is noted, not left out.
        assert!(spans.note(6, at + 0x200, at + 0x400, false).is_empty());
        assert_eq!(spans.by_slot.get(&6), Some(&(at + 0x200)));
        // A view that overlaps replaces what it overlaps, and nothing else:
        // slot 1 ends before it, slot 4 starts past its end.
        assert_eq!(spans.note(5, at + 0x300, at + 0x600, true), [2, 6, 3]);
        let mut left = spans.slots_in(0, u64::MAX);
        left.sort_unstable();
        assert_eq!(left, [1, 4, 5]);
        // The cases the start rule was made for still hold: the same start
        // with another length, and a start inside a larger texture's head.
        let big = 0x9_0000_0000u64;
        assert!(spans.note(10, big, big + 0x2c000, true).is_empty());
        assert!(spans.note(11, big + 0x2000, big + 0x2e000, true).is_empty());
        assert_eq!(spans.note(12, big, big + 0xb000, true), [10]);
        assert_eq!(spans.note(13, big + 0x800, big + 0x1800, true), [12]);
        assert_eq!(spans.note(14, big + 0x1800, big + 0x4800, true), [11]);
    }

    /// A slot written with another texture leaves its old span; the same
    /// view written again changes nothing.
    #[test]
    fn a_slot_rewritten_moves_to_its_new_span() {
        let mut spans = Spans::default();
        assert!(spans.note(1, 0x10000, 0x3c000, true).is_empty());
        assert!(spans.note(2, 0x12000, 0x3e000, true).is_empty());
        assert!(spans.note(1, 0x10000, 0x3c000, true).is_empty());
        assert_eq!(spans.slots_in(0x10000, 0x10001), [1]);
        // Slot 1 now views a texture far away.
        assert!(spans.note(1, 0x90000, 0x91000, true).is_empty());
        assert_eq!(spans.slots_in(0x10000, 0x10001), [] as [u32; 0]);
        assert_eq!(spans.slots_in(0x12000, 0x12001), [2]);
        assert_eq!(spans.slots_in(0x90000, 0x90001), [1]);
        spans.forget(1);
        spans.forget(2);
        assert!(spans.by_start.is_empty() && spans.by_slot.is_empty());
    }

    /// Memory the runtime maps, unmaps or writes names the textures that
    /// are there: among packed neighbours the one whose held levels the
    /// range lies in (it ends where the next one starts), and the ones
    /// that start inside the range.
    #[test]
    fn memory_changed_under_packed_neighbours_names_the_ones_there() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        assert!(spans.note(3, at + 0x6000, at + 0x32000, true).is_empty());
        // Inside the first one's held levels.
        assert_eq!(spans.slots_in(at + 0x1000, at + 0x2000), [1]);
        // Inside the second's: not the first, which ends where it starts.
        assert_eq!(spans.slots_in(at + 0x3000, at + 0x4000), [2]);
        // Past the last start: the last one.
        assert_eq!(spans.slots_in(at + 0x20000, at + 0x21000), [3]);
        // A range over all of them.
        assert_eq!(spans.slots_in(at, at + 0x8000), [1, 2, 3]);
        // Past the end of all: none.
        assert_eq!(spans.slots_in(at + 0x32000, at + 0x33000), [] as [u32; 0]);
    }

    /// A write names the textures that hold its bytes: the one that
    /// starts where the write starts, not the neighbour before it, whose
    /// held levels end there.
    #[test]
    fn a_write_at_the_start_of_a_packed_texture_names_it_alone() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        assert!(spans.note(3, at + 0x6000, at + 0x32000, true).is_empty());
        // A request that fills the second texture's held levels.
        assert_eq!(spans.slots_in(at + 0x2000, at + 0x6000), [1, 2]);
        assert_eq!(spans.slots_holding(at + 0x2000, at + 0x6000), [2]);
        // From inside the first one's held levels on: both.
        assert_eq!(spans.slots_holding(at + 0x1000, at + 0x3000), [1, 2]);
        // A whole 64 KiB page: every texture that starts in it.
        assert_eq!(spans.slots_holding(at, at + 0x10000), [1, 2, 3]);
        // Past the last start, the last one; past all, or no bytes, none.
        assert_eq!(spans.slots_holding(at + 0x20000, at + 0x21000), [3]);
        assert_eq!(spans.slots_holding(at + 0x32000, at + 0x33000), [] as [u32; 0]);
        assert_eq!(spans.slots_holding(at + 0x2000, at + 0x2000), [] as [u32; 0]);
    }

    /// A write behind the guards' back under a placed texture: a slot
    /// waiting for its first upload is left alone, one uploaded before is
    /// counted, and made due two frames on when that is asked for. (The
    /// ranges are handed over here, not through the list all heaps share.)
    #[test]
    fn a_page_write_makes_an_uploaded_texture_slot_due_when_asked() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let at = 0x7fed_0000_0000u64;
        let mut desc = [0u32; 16];
        (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
        let view = View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc);
        assert!(heap.note_buffer(1, Some(&view), false).is_empty());
        let written = [(at, at + 0x1000)];
        // Waiting for its first upload: held, not uploaded, nothing done.
        assert_eq!(heap.slots_written_under(&written, 50, true), [1, 0, 0]);
        let (queued, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(queued, 1);
        heap.texture_slot_done(1, write, None);
        assert_eq!(slots(u64::MAX), []);
        // Uploaded and out of the queue. Memory elsewhere: nothing.
        assert_eq!(heap.slots_written_under(&[(at + 0x10_0000, at + 0x10_1000)], 60, true), [0, 0, 0]);
        // Under it, counted only: it stays out of the queue.
        assert_eq!(heap.slots_written_under(&written, 60, false), [1, 1, 0]);
        assert_eq!(slots(u64::MAX), []);
        // Under it, asked for: due two frames on, not before.
        assert_eq!(heap.slots_written_under(&written, 60, true), [1, 1, 1]);
        assert_eq!(slots(61), []);
        assert_eq!(slots(62), [1]);
    }

    /// A slot whose texture was uploaded ahead shows it when it is
    /// published, and does not go back into the queue of textures picked by
    /// index for that; one the title wrote again is left alone.
    #[test]
    fn a_published_slot_stays_out_of_the_queue() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let view = |at: u64| {
            let mut desc = [0u32; 16];
            (desc[0], desc[1], desc[2], desc[5]) = (98, 4, 5768, 1);
            (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
            View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
        };
        let title = [0u32; 8];
        let handle = title.as_ptr() as u64;
        crate::descriptor::record(handle, view(0x7fec_0000_0000));
        let (first, key) = crate::descriptor::view_and_key(handle).unwrap();
        assert!(heap.note_buffer(1, Some(&first), false).is_empty());
        let (index, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(index, 1);
        // Its upload was recorded: out of the queue, the slot not made yet.
        heap.texture_slot_done(1, write, None);
        assert!(!heap.made(1));
        assert!(heap.publish(1, handle, key));
        assert!(heap.made(1));
        assert!(heap.texture_slots_due(u64::MAX, 8).0.is_empty());
        // Written again since the upload was recorded.
        crate::descriptor::record(handle, view(0x7feb_0000_0000));
        assert!(!heap.publish(1, handle, key));
        assert_ne!(crate::descriptor::view_and_key(handle).unwrap().1, key);
    }

    /// `VICTORY_STALE_TEXTURES=0`: nothing is ever stale, and a view that
    /// overlaps others is left out of the spans, as before.
    #[test]
    fn never_stale_leaves_overlapping_views_out() {
        let mut spans = Spans { rule: Rule::Never, ..Default::default() };
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(2, 0x2000, 0x4000, true).is_empty());
        assert!(spans.note(3, 0x1000, 0x2000, true).is_empty());
        assert_eq!(spans.slots_in(0, u64::MAX), [1]);
    }

    /// The rule until run 188 (`VICTORY_STALE_TEXTURES=overlap`): a view
    /// written over memory that older views describe otherwise makes
    /// those stale; views of the same span are one texture's.
    #[test]
    fn a_newer_view_of_other_memory_makes_the_older_stale() {
        let mut spans = Spans { rule: Rule::Overlap, ..Default::default() };
        // Three textures side by side, the first in two slots.
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(3, 0x3000, 0x4000, true).is_empty());
        assert!(spans.note(4, 0x8000, 0x9000, true).is_empty());
        // The same slot written with the same span again: nothing changes.
        assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
        assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
        assert_eq!(spans.slots_in(0x4000, 0x8000), [] as [u32; 0]);
        // A draw makes a slot whose view overlaps them: left out, nothing stale.
        assert!(spans.note(9, 0x2000, 0x3800, false).is_empty());
        assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
        // The title writes a texture over the end of the first and all of
        // the second: their three slots are stale.
        let mut stale = spans.note(5, 0x2000, 0x4000, true);
        stale.sort_unstable();
        assert_eq!(stale, [1, 2, 3]);
        assert_eq!(spans.slots_in(0, u64::MAX), [5, 4]);
        // Another start in the same memory: stale in turn. Another length
        // from the same start too.
        assert_eq!(spans.note(6, 0x2800, 0x3000, true), [5]);
        assert_eq!(spans.note(7, 0x2800, 0x2c00, true), [6]);
        // A slot that moves to another texture leaves its span behind.
        assert!(spans.note(7, 0x8000, 0x9000, true).is_empty());
        assert_eq!(spans.slots_in(0x2800, 0x2c00), [] as [u32; 0]);
        assert_eq!(spans.slots_in(0x8000, 0x8001), [4, 7]);
        spans.forget(4);
        spans.forget(7);
        assert!(spans.by_start.is_empty() && spans.by_slot.is_empty());
    }

    /// Whose the memory of a view is: the slot's own span, no other's, or
    /// one that says otherwise.
    #[test]
    fn spans_say_whose_memory_a_view_is() {
        let mut spans = Spans::default();
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert_eq!(spans.claim(1, 0x1000, 0x3000), (Claim::Own, None));
        // Another slot's view of the same texture, or of memory nothing describes.
        assert_eq!(spans.claim(2, 0x1000, 0x3000), (Claim::Free, None));
        assert_eq!(spans.claim(2, 0x3000, 0x4000), (Claim::Free, None));
        // The same start with another length; another start.
        assert_eq!(spans.claim(2, 0x1000, 0x2000), (Claim::SameStart, Some((0x1000, 0x3000))));
        assert_eq!(spans.claim(2, 0x800, 0x2000), (Claim::Other, Some((0x1000, 0x3000))));
    }

    /// A view that fell out of the queue with its memory there and nothing
    /// to show for it goes back; one a newer view speaks against does not.
    #[test]
    fn a_texture_sweep_finds_views_nothing_brings_up_to_date() {
        let Some(host) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        // Below 2^40, as a title's memory is.
        // SAFETY: new memory, left to the process.
        let at = unsafe {
            use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
            VirtualAlloc(0x7d_4000_0000usize as *const _, 1 << 20, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as u64
        };
        if at == 0 {
            return; // taken
        }
        let mut slots = vec![[0u32; 8]; 8];
        let base = slots.as_mut_ptr() as u64;
        let handle = |index: u32| Some(base + u64::from(index) * 32);
        let resource = [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0];
        let view = |width: u32, address: u64| {
            let mut desc = [0u32; 16];
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            let mut resource = resource;
            resource[4] = width;
            View::Placed(false, resource, desc)
        };
        super::super::record(handle(1).unwrap(), view(64, at));
        super::super::record(handle(2).unwrap(), view(64, at + 0x8_0000));
        // A newer, wider texture in the second one's memory.
        host.note_buffer(5, Some(&view(128, at + 0x8_0000)), false);
        let queued = || -> Vec<u32> { host.texture_slots_due(u64::MAX, 8).0.into_iter().map(|d| d.0).collect() };
        for slot in queued() {
            host.textures.lock().unwrap().remove(slot);
        }
        let mut counts = [0; 10];
        host.sweep_part(0..8, handle, 50, false, &mut counts);
        assert_eq!(counts, [2, 0, 0, 0, 0, 0, 1, 1, 0, 0]);
        assert_eq!(queued(), []);
        host.sweep_part(0..8, handle, 50, true, &mut counts);
        assert_eq!(queued(), [1]);
    }

    /// Memory the runtime maps under a slot's texture makes the slot due
    /// again from the next frame; a stale slot leaves the queue.
    #[test]
    fn remapped_memory_makes_its_texture_slots_due() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let at = 0x7fee_0000_0000u64;
        let view = |address: u64, width: u32| {
            let mut desc = [0u32; 16];
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, [3, 0, 0, 0, width, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
        };
        let len = crate::resource::placed_bytes(&[3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0]).unwrap();
        assert!(heap.note_buffer(1, Some(&view(at, 64)), false).is_empty());
        let (queued, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(queued, 1);
        heap.texture_slot_done(1, write, None);
        assert_eq!(slots(u64::MAX), []);
        // Memory elsewhere: nothing. Under the texture: due from the next frame.
        remapped((at + 2 * len) as usize, 0x1000);
        remapped(at as usize, 0x1000);
        assert_eq!(heap.texture_slots_remapped(50), 1);
        assert_eq!(slots(50), []);
        assert_eq!(slots(51), [1]);
        // A wider texture written at the same address: slot 1 is stale.
        assert_eq!(heap.note_buffer(2, Some(&view(at, 128)), false), [1]);
        assert_eq!(slots(u64::MAX), [2]);
    }

    /// A slot a draw read through a table leaves the queue; the title's
    /// next write of it waits for its draw, and is due after the grace
    /// frames if none reads it.
    #[test]
    fn slots_read_through_tables_leave_the_texture_queue() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let frame = 100;
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        let texture = View::Placed(false, [3, 0, 0, 0, 4, 0, 4, 0x1_0001, 28, 1, 0, 0x105, 0, 0], [0; 16]);
        assert!(is_texture_view(&texture));
        heap.queue_texture(2, true, false, frame);
        heap.queue_texture(3, true, false, frame);
        assert_eq!(slots(frame), [3, 2]);
        heap.tabled_in(3, true, frame);
        assert_eq!(slots(frame), [2]);
        // Made in place by the draw that read it: still out.
        heap.queue_texture(3, true, true, frame);
        assert_eq!(slots(frame), [2]);
        // Written again in the next frame: due once the grace frames have
        // passed without a draw that reads it.
        heap.queue_texture(3, true, false, frame + 1);
        assert_eq!(slots(frame + TABLED_GRACE), [2]);
        assert_eq!(slots(frame + 1 + TABLED_GRACE), [3, 2]);
        // The draw comes after all: out again.
        heap.tabled_in(3, true, frame + 1);
        assert_eq!(slots(u64::MAX), [2]);
        // A slot of a table no draw read stays queued; its next write waits.
        heap.tabled_in(2, false, frame + 1);
        assert_eq!(slots(frame + 1), [2]);
        heap.queue_texture(2, true, false, frame + 2);
        assert_eq!(slots(frame + 2), []);
        // Long after the last table, a write is due at once.
        heap.queue_texture(2, true, false, frame + 3 + TABLED_FRAMES);
        assert_eq!(slots(frame + 3 + TABLED_FRAMES), [2]);
    }

    #[test]
    fn a_free_run_across_the_place_the_search_starts_from_is_found() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        // Slots 0..8 and 8..16 of the ring: the search now starts at 16.
        assert_eq!((heap.dynamic(8), heap.dynamic(8)), (Some(4), Some(12)));
        // Everything after them, so that only what is given back is free
        // (but the last slot, which is never given: ours, myokex 4436f8f1).
        let rest = heap.dynamic - 16 - 1;
        assert_eq!(heap.dynamic(rest), Some(4 + 16));
        // The search starts at 0 again. Slots 0..16 back, then 0..12 taken:
        // it starts at 12, with 12..16 free.
        heap.release(heap.id(), 4, 16);
        assert_eq!(heap.dynamic(12), Some(4));
        // 10..12 back: the free run 10..16 lies across 12. Six slots fit
        // only there.
        heap.release(heap.id(), 4 + 10, 2);
        assert_eq!(heap.dynamic(6), Some(4 + 10));
        // And nothing is found where nothing is.
        assert_eq!(heap.dynamic(1), None);
    }

    #[test]
    fn dynamic_slots_are_held_until_released() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let a = heap.dynamic(heap.dynamic - 101).unwrap(); // the last slot is never given
        let b = heap.dynamic(60).unwrap();
        assert_eq!((a, b), (4, 4 + heap.dynamic - 101));
        // 40 left at the end: 50 do not fit until something is given back.
        assert_eq!(heap.dynamic(50), None);
        heap.release(heap.id(), a, 50);
        assert_eq!(heap.dynamic(50), Some(4));
        assert_eq!(heap.dynamic(40), Some(4 + heap.dynamic - 41));
    }

    /// The room tests share the promise and the room's counts (`VICTORY_TABLE_ROOM`).
    static ROOM_TESTS: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// A room test's start: the promise at 0, the counts cleared, nothing in the air unless it says so, the ring read
    /// from `free` (the test's own heap) on this thread.
    fn room_start(mode: u8, free: Option<&std::sync::atomic::AtomicU32>) {
        PROMISED.store(0, Ordering::Relaxed);
        for stat in &ROOM_STATS[..7] {
            stat.store(0, Ordering::Relaxed);
        }
        TEST_AIR.store(1, Ordering::Relaxed);
        TEST_ROOM.set(Some(mode));
        TEST_RING.set(free.map(std::ptr::from_ref));
    }

    fn room_done() {
        TEST_ROOM.set(None);
        TEST_RING.set(None);
        TEST_AIR.store(0, Ordering::Relaxed);
        PROMISED.store(0, Ordering::Relaxed);
    }

    #[test]
    fn the_room_rule_is_free_less_promised_and_a_promise_is_counted_down() {
        let _one = ROOM_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        assert!(room_for(100_000, 30_000, 60_000));
        assert!(!room_for(100_000, 50_000, 60_000));
        assert!(room_for(100, -5, 100), "a promise below 0 counts as none");
        // What a list remembers: the most it took, less an eighth each recording.
        assert_eq!((room_most(0, 5_000), room_most(8_000, 1_000), room_most(8_000, 9_000)), (5_000, 7_000, 9_000));
        // What it asks: a quarter over that; with no recording yet, the lists' mean.
        assert_eq!(room_wanted(8_000), 10_000);
        MEAN_TOOK.store(0, Ordering::Relaxed);
        room_learn(1_600);
        assert_eq!((room_wanted(NO_HISTORY), room_wanted(0)), (100, 0));
        let free = std::sync::atomic::AtomicU32::new(10_000);
        room_start(1, Some(&free));
        // Room for 4,000: promised at once, then counted down by the tables, never below 0.
        let mut left = room_wait(4_000);
        assert_eq!((left, PROMISED.load(Ordering::Relaxed)), (4_000, 4_000));
        room_taken(&mut left, 1_500);
        assert_eq!((left, PROMISED.load(Ordering::Relaxed)), (2_500, 2_500));
        room_taken(&mut left, 9_000);
        assert_eq!((left, PROMISED.load(Ordering::Relaxed)), (0, 0));
        // Promised and not taken: given back at the close.
        let mut second = room_wait(3_000);
        assert_eq!(PROMISED.load(Ordering::Relaxed), 3_000);
        room_end(&mut second);
        assert_eq!((second, PROMISED.load(Ordering::Relaxed)), (0, 0));
        // No history, or the switch unset: nothing promised, nothing waited.
        assert_eq!(room_wait(0), 0);
        TEST_ROOM.set(Some(0));
        assert_eq!(room_wait(50_000), 0);
        assert_eq!(ROOM_STATS[1].load(Ordering::Relaxed), 0);
        room_done();
    }

    #[test]
    fn a_small_ring_runs_dry_without_the_switch_and_not_with_it() {
        let _one = ROOM_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        heap.cut_ring(4_096);
        assert_eq!(heap.free.load(Ordering::Relaxed), 4_096);
        // A list in the air holds 3,000 slots.
        let flying = heap.dynamic(3_000).expect("3,000 of 4,096");
        // Unset: a list that took 2,000 before records at once, and its table is refused.
        room_start(0, Some(&heap.free));
        TEST_AIR.store(2, Ordering::Relaxed);
        assert_eq!(room_wait(2_000), 0);
        assert_eq!(heap.dynamic(2_000), None, "the ring is dry without the switch");
        // =1: the list waits before it records until the one in the air lands (another thread gives its slots
        // back 30 ms on); then its table fits.
        room_start(1, Some(&heap.free));
        TEST_AIR.store(2, Ordering::Relaxed);
        struct Lands<'a>(&'a HostHeap, u32);
        // SAFETY: the other thread only gives slots back (`HostHeap::release`: the ring's lock and atomics).
        unsafe impl Send for Lands<'_> {}
        let lands = Lands(&heap, flying);
        let started = std::time::Instant::now();
        let mut promise = std::thread::scope(|s| {
            s.spawn(move || {
                let Lands(heap, first) = lands;
                std::thread::sleep(std::time::Duration::from_millis(30));
                heap.release(heap.id(), first, 3_000);
            });
            room_wait(2_000)
        });
        let waited = started.elapsed();
        assert_eq!(promise, 2_000);
        assert!(waited >= std::time::Duration::from_millis(25), "waited {waited:?}");
        assert!(waited < ROOM_MOST, "waited {waited:?}");
        assert!(heap.dynamic(2_000).is_some(), "no table refused with the switch");
        room_taken(&mut promise, 2_000);
        assert_eq!(promise, 0);
        // One list waited; none let in without room.
        let counts: Vec<u64> = ROOM_STATS[..6].iter().map(|s| s.load(Ordering::Relaxed)).collect();
        assert_eq!((counts[0], counts[1], counts[4], counts[5]), (1, 1, 0, 0), "{counts:?}");
        // With nothing in the air there is nothing to wait for: let in at once, counted.
        TEST_AIR.store(1, Ordering::Relaxed);
        let started = std::time::Instant::now();
        let mut none = room_wait(4_000);
        assert!(started.elapsed() < std::time::Duration::from_millis(20));
        assert_eq!(ROOM_STATS[4].load(Ordering::Relaxed), 1);
        room_end(&mut none);
        room_done();
    }

    #[test]
    fn the_check_waits_for_nothing_and_takes_the_slots_unset_takes() {
        let _one = ROOM_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let (Some(a), Some(b)) = (HostHeap::new(false, 4), HostHeap::new(false, 4)) else {
            return; // no host GPU
        };
        let mut took = Vec::new();
        for (mode, heap) in [(0u8, &a), (2u8, &b)] {
            heap.cut_ring(4_096);
            room_start(mode, Some(&heap.free));
            TEST_AIR.store(2, Ordering::Relaxed);
            let flying = heap.dynamic(3_000);
            let started = std::time::Instant::now();
            let mut promise = room_wait(2_000);
            assert!(started.elapsed() < std::time::Duration::from_millis(20), "mode {mode} waited");
            let slots = [heap.dynamic(2_000), heap.dynamic(500), heap.dynamic(100)];
            room_end(&mut promise);
            took.push((flying, slots, ROOM_STATS[1].load(Ordering::Relaxed)));
        }
        // The same slots, the same refusal; only the check counts the list that would have waited.
        assert_eq!((took[0].0, took[0].1), (took[1].0, took[1].1));
        assert_eq!(took[0].1, [None, Some(4 + 3_000), Some(4 + 3_500)]);
        assert_eq!((took[0].2, took[1].2), (0, 1));
        assert_eq!(PROMISED.load(Ordering::Relaxed), 0);
        room_done();
    }

    #[test]
    fn a_promise_goes_back_when_its_list_is_closed_reset_or_dropped() {
        let _one = ROOM_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let free = std::sync::atomic::AtomicU32::new(100_000);
        room_start(1, Some(&free));
        let promised = || PROMISED.load(Ordering::Relaxed);
        // A list released while it records: its state's drop gives the promise back.
        let mut state = crate::draw::State::default();
        state.room_promise(room_wait(500));
        assert_eq!(promised(), 500);
        drop(state);
        assert_eq!(promised(), 0, "dropped");
        // Reset again without a close or a submission.
        let mut state = crate::draw::State::default();
        state.room_promise(room_wait(300));
        state.reset(std::ptr::null());
        assert_eq!(promised(), 0, "reset");
        // Promised twice (a reset of a list still open): the older promise ends.
        state.room_promise(room_wait(200));
        state.room_promise(room_wait(100));
        assert_eq!(promised(), 100, "promised again");
        // Closed: what its tables took is counted, what they did not take goes back.
        state.took_slots(40);
        assert_eq!(promised(), 60);
        assert_eq!(state.room_close(), 40);
        assert_eq!(promised(), 0, "closed");
        // More than promised: the promise is used up and no lower.
        state.room_promise(room_wait(30));
        state.took_slots(90);
        assert_eq!((state.room_close(), promised()), (90, 0));
        drop(state);
        assert_eq!(promised(), 0);
        room_done();
    }

    /// A table-wait test's start (`VICTORY_TABLE_WAIT`): the room unset, the wait's mode, its counts cleared, its cap
    /// at `most`. Each test has its own heap, so its gives back and its dry mark are its own.
    fn wait_start(mode: u8, most: std::time::Duration) {
        room_start(0, None);
        for stat in &WAIT_STATS {
            stat.store(0, Ordering::Relaxed);
        }
        TEST_WAIT.set(Some(mode));
        TEST_MOST.set(Some(most));
    }

    fn wait_done() {
        TEST_WAIT.set(None);
        TEST_MOST.set(None);
        room_done();
    }

    /// The table wait's counts 0-6 ([`WAIT_STATS`]).
    fn waits() -> [u64; 7] {
        std::array::from_fn(|i| WAIT_STATS[i].load(Ordering::Relaxed))
    }

    /// Another thread's part: gives `n` slots from `first` back after `ms`, as a landing does, and tells the waiters.
    struct Gives<'a>(&'a HostHeap, u32, u32, u64);
    // SAFETY: the other thread only gives slots back (`HostHeap::release`: the ring's lock and atomics).
    unsafe impl Send for Gives<'_> {}
    impl Gives<'_> {
        fn run(self) {
            let Gives(heap, first, n, ms) = self;
            std::thread::sleep(std::time::Duration::from_millis(ms));
            heap.release(heap.id(), first, n);
            slots_freed();
        }
    }

    #[test]
    fn a_refused_table_waits_for_slots_given_back_and_is_made() {
        let _one = ROOM_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        heap.cut_ring(4_096);
        let flying = heap.dynamic(3_000).expect("3,000 of 4,096");
        // Unset: refused at once and not made, counted.
        wait_start(0, TABLE_MOST);
        TEST_AIR.store(2, Ordering::Relaxed);
        let refused = ROOM_STATS[7].load(Ordering::Relaxed);
        assert_eq!(heap.table_slots(2_000), None, "unset");
        assert_eq!(ROOM_STATS[7].load(Ordering::Relaxed), refused + 1);
        let w = waits();
        assert_eq!((w[0], w[1]), (1, 0), "{w:?}");
        // =1: the table waits until another thread gives the 3,000 back 30 ms on; then it is made.
        wait_start(1, TABLE_MOST);
        TEST_AIR.store(2, Ordering::Relaxed);
        let gives = Gives(&heap, flying, 3_000, 30);
        let started = std::time::Instant::now();
        let first = std::thread::scope(|s| {
            s.spawn(move || gives.run());
            heap.table_slots(2_000)
        });
        let waited = started.elapsed();
        assert!(first.is_some(), "made after its wait");
        assert!(waited >= std::time::Duration::from_millis(25), "waited {waited:?}");
        assert!(waited < TABLE_MOST, "waited {waited:?}");
        let w = waits();
        assert_eq!((w[0], w[1], w[4], w[5], w[6]), (1, 1, 0, 0, 0), "{w:?}");
        assert!(w[2] >= 25_000 && w[3] >= 25_000, "{w:?}");
        assert_eq!(ROOM_STATS[7].load(Ordering::Relaxed), refused + 1, "a table made after its wait is not refused");
        wait_done();
    }

    #[test]
    fn with_nothing_in_the_air_a_refused_table_is_not_made_at_once() {
        let _one = ROOM_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        heap.cut_ring(4_096);
        let flying = heap.dynamic(3_000).expect("3,000 of 4,096");
        wait_start(1, TABLE_MOST);
        TEST_AIR.store(1, Ordering::Relaxed);
        let started = std::time::Instant::now();
        assert_eq!(heap.table_slots(2_000), None);
        assert!(started.elapsed() < std::time::Duration::from_millis(20), "no wait");
        let w = waits();
        assert_eq!((w[0], w[1], w[4], w[5], w[6]), (1, 0, 1, 0, 0), "{w:?}");
        heap.release(heap.id(), flying, 3_000);
        wait_done();
    }

    #[test]
    fn a_wait_that_runs_out_leaves_the_ring_dry_until_something_is_given_back() {
        let _one = ROOM_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        heap.cut_ring(4_096);
        let flying = heap.dynamic(3_000).expect("3,000 of 4,096");
        let most = std::time::Duration::from_millis(20);
        wait_start(1, most);
        TEST_AIR.store(2, Ordering::Relaxed);
        // Slots coming, none given back: the wait runs out.
        let started = std::time::Instant::now();
        assert_eq!(heap.table_slots(2_000), None);
        let waited = started.elapsed();
        assert!(waited >= most && waited < std::time::Duration::from_millis(200), "waited {waited:?}");
        // Dry: the next refused table does not wait.
        let started = std::time::Instant::now();
        assert_eq!(heap.table_slots(1_500), None);
        assert!(started.elapsed() < std::time::Duration::from_millis(10), "dry: no wait");
        let w = waits();
        assert_eq!((w[0], w[1], w[4], w[5], w[6]), (2, 0, 0, 1, 1), "{w:?}");
        // Something given back, too little for the table: no longer dry, so a refused table waits again.
        let some = heap.dynamic(10).expect("10 of the 1,096 left");
        heap.release(heap.id(), some, 10);
        let started = std::time::Instant::now();
        assert_eq!(heap.table_slots(2_000), None);
        assert!(started.elapsed() >= most, "waited again");
        assert_eq!(WAIT_STATS[6].load(Ordering::Relaxed), 2);
        heap.release(heap.id(), flying, 3_000);
        wait_done();
    }

    #[test]
    fn slots_free_in_pieces_come_together_when_the_slots_between_are_given_back() {
        let _one = ROOM_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        heap.cut_ring(4_096);
        let runs = [1_000, 1_000, 1_000, 1_096].map(|n| heap.dynamic(n).expect("the ring in four runs"));
        assert_eq!(heap.free.load(Ordering::Relaxed), 0);
        // The first and the third given back: 2,000 free, in two runs of 1,000.
        heap.release(heap.id(), runs[0], 1_000);
        heap.release(heap.id(), runs[2], 1_000);
        assert_eq!(heap.free.load(Ordering::Relaxed), 2_000);
        assert_eq!(heap.dynamic(2_000), None, "2,000 free, in pieces");
        // The second lands 30 ms on: the first three are one run again.
        wait_start(1, TABLE_MOST);
        TEST_AIR.store(2, Ordering::Relaxed);
        let gives = Gives(&heap, runs[1], 1_000, 30);
        let first = std::thread::scope(|s| {
            s.spawn(move || gives.run());
            heap.table_slots(2_000)
        });
        assert_eq!(first, Some(runs[0]), "the run from the start");
        let w = waits();
        assert_eq!((w[0], w[1], w[4], w[5], w[6]), (1, 1, 0, 0, 0), "{w:?}");
        wait_done();
    }

    #[test]
    fn the_wait_check_never_waits_and_gives_what_unset_gives() {
        let _one = ROOM_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        heap.cut_ring(4_096);
        let flying = heap.dynamic(3_000).expect("3,000 of 4,096");
        wait_start(2, TABLE_MOST);
        // Slots coming: no wait, not made, one "would have waited".
        TEST_AIR.store(2, Ordering::Relaxed);
        let started = std::time::Instant::now();
        assert_eq!(heap.table_slots(2_000), None);
        assert!(started.elapsed() < std::time::Duration::from_millis(20), "check: no wait");
        // Nothing coming: not made, counted apart.
        TEST_AIR.store(1, Ordering::Relaxed);
        assert_eq!(heap.table_slots(2_000), None);
        // A table that fits is made at once, as in every mode, and counts nothing.
        assert!(heap.table_slots(500).is_some());
        let w = waits();
        assert_eq!((w[0], w[1], w[2], w[4], w[5], w[6]), (2, 1, 0, 1, 0, 0), "{w:?}");
        heap.release(heap.id(), flying, 3_000);
        wait_done();
    }
}

#[cfg(test)]
mod record_print_tests {
    use super::record_print;

    /// Equal records print alike; a record that differs in any one byte,
    /// or in its length, prints otherwise.
    #[test]
    fn a_record_that_changed_prints_otherwise() {
        let record: Vec<u8> = (0..32u8).map(|i| i.wrapping_mul(37).wrapping_add(5)).collect();
        let print = record_print(&record);
        assert_eq!(print, record_print(&record.clone()));
        for at in 0..32 {
            for bit in 0..8 {
                let mut other = record.clone();
                other[at] ^= 1 << bit;
                assert_ne!(record_print(&other), print, "byte {at} bit {bit}");
            }
        }
        assert_ne!(record_print(&record[..16]), print);
        assert_ne!(record_print(&[0u8; 32]), record_print(&[0u8; 16]));
        // A record of zeros is told from "never looked at" by the caller's `| 1`.
        assert_ne!(record_print(&[0u8; 32]) | 1, 0);
    }
}

#[cfg(test)]
mod own_copy_tests {
    use super::own_bytes_if;

    /// A buffer view gets a copy of its own bytes only when it has no host
    /// view on its buffer's copy: off that copy's elements, and not a
    /// structured view that can be a raw view of the same bytes.
    #[test]
    fn a_view_off_its_copys_elements_gets_its_own_bytes() {
        let base = 0xd_9000_0000u64;
        // On an element: the buffer's copy (the two cases of every run's
        // log are the ones below).
        assert_eq!(own_bytes_if(true, 24, base, 3, 10, 12, 0, false), None);
        assert_eq!(own_bytes_if(true, 0, base, 0, 10, 12, 0, false), None);
        // A typed view of 12-byte elements, 5,222,240 bytes into its copy
        // (8 past an element): its own bytes, from its first element.
        assert_eq!(own_bytes_if(true, 5_222_240, base, 3, 10, 12, 0, false), Some((base + 36, 120)));
        // A structured view of 32-byte elements 8 bytes in: not on 16, so
        // no raw view of the copy either.
        assert_eq!(own_bytes_if(true, 8, base, 2, 4, 32, 32, true), Some((base + 64, 128)));
        // The same 16 bytes in: off its elements, but a raw view of the
        // copy's bytes does (as before).
        assert_eq!(own_bytes_if(true, 16, base, 2, 4, 32, 32, true), None);
        // No elements, no size, or the switch off: as before.
        assert_eq!(own_bytes_if(true, 8, base, 2, 0, 32, 32, true), None);
        assert_eq!(own_bytes_if(true, 8, base, 2, 4, 0, 0, false), None);
        assert_eq!(own_bytes_if(false, 8, base, 2, 4, 32, 32, true), None);
    }
}

#[cfg(test)]
pub(crate) mod sync_ring_tests {
    use super::*;
    use std::sync::atomic::Ordering::Relaxed;

    /// One at a time: [`SYNC_RING`]'s counts are the process's.
    pub(crate) static LOCK: Mutex<()> = Mutex::new(());

    /// Tables made in frame `frame` over the first `n` slots of block `block`.
    fn tables(heap: &HostHeap, block: u32, n: u32, frame: u64) {
        for i in 0..n {
            heap.tabled_in(block * TABLED_BLOCK + i, false, frame);
        }
    }

    /// A block is the ring's exactly when the block's rule alone leaves each of its slots to its draws: tables
    /// made in it of late, and three quarters of its slots a table's at some time.
    #[test]
    fn a_ring_block_is_one_whose_every_slot_is_left_to_its_draws() {
        let Some(heap) = HostHeap::new(false, 8 * TABLED_BLOCK) else {
            return; // no host GPU
        };
        let _one = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        TEST_SYNC_RING.set(Some(1));
        let frame = 1000u64;
        let never = TABLED_BLOCK + 60; // a slot of block 1 that is never a table's
        tables(&heap, 1, TABLED_BLOCK * 3 / 4 - 1, frame);
        assert!(!heap.ring_block(1, frame));
        assert!(!heap.left_to_draws(never, frame));
        tables(&heap, 1, TABLED_BLOCK * 3 / 4, frame);
        assert!(heap.ring_block(1, frame));
        for index in TABLED_BLOCK..2 * TABLED_BLOCK {
            assert!(heap.left_to_draws(index, frame), "slot {index}");
        }
        // For as long as the block's tables are of late, and no longer.
        assert!(heap.ring_block(1, frame + TABLED_FRAMES) && heap.left_to_draws(never, frame + TABLED_FRAMES));
        assert!(!heap.ring_block(1, frame + TABLED_FRAMES + 1) && !heap.left_to_draws(never, frame + TABLED_FRAMES + 1));
        // The blocks beside it are not the ring's, and a range is only if every block it touches is.
        assert!(!heap.ring_block(0, frame) && !heap.ring_block(2, frame));
        let b = u64::from(TABLED_BLOCK);
        assert!(heap.ring_only(&(b..2 * b), frame));
        assert!(heap.ring_only(&(b + 5..b + 9), frame));
        assert!(!heap.ring_only(&(b - 1..2 * b), frame));
        assert!(!heap.ring_only(&(b..2 * b + 1), frame));
        assert!(!heap.ring_only(&(b..b), frame));
        assert!(!heap.ring_only(&(b..2 * b), frame + TABLED_FRAMES + 1));
        TEST_SYNC_RING.set(None);
    }

    /// The walk over a changed page with the switch looks at the blocks that are not the ring's alone, and
    /// mirrors and remembers exactly what the walk without it does; `check` walks everything, counts what the
    /// switch would leave out, and finds no record of the ring's blocks mirrored.
    #[test]
    fn the_walk_leaves_the_rings_blocks_out_and_mirrors_the_same_records() {
        const PART: u32 = 4 * TABLED_BLOCK; // four blocks: the second and third the ring's
        let Some(heap) = HostHeap::new(false, 3 * PART) else {
            return; // no host GPU
        };
        let _one = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // The title's records: three parts with the same bytes, none of them a view's (nothing is made of them).
        let mut title = vec![0u8; 3 * PART as usize * 32];
        for (i, record) in title.chunks_exact_mut(32).enumerate() {
            let slot = (i as u32 % PART) as u8;
            record.fill(slot ^ 0x5a);
            record[..4].copy_from_slice(&0x1111_1111u32.to_le_bytes());
            record[4] = (i as u32 % PART / 256) as u8;
        }
        // Slot 7 of each part holds nothing: never looked at, it stays so.
        for part in 0..3 {
            let at = (part * PART as usize + 7) * 32;
            title[at..at + 32].fill(0);
        }
        let frame = crate::frame::current();
        for part in 0..3 {
            tables(&heap, part * 4 + 1, TABLED_BLOCK * 3 / 4, frame);
            tables(&heap, part * 4 + 2, TABLED_BLOCK, frame);
        }
        let start = title.as_ptr() as u64;
        let walk = |mode: u8, part: u32| {
            TEST_SYNC_RING.set(Some(mode));
            let slots = u64::from(part * PART)..u64::from((part + 1) * PART);
            let from = start as usize + (part * PART) as usize * 32;
            let page = &title[(part * PART) as usize * 32..((part + 1) * PART) as usize * 32];
            let before = [0, 1, 2, 3, 4, 5].map(|i| SYNC_RING[i].load(Relaxed));
            let out = heap.mirror_copied_page(slots, (start, 32), from, page);
            let counts = [0, 1, 2, 3, 4, 5].map(|i| SYNC_RING[i].load(Relaxed) - before[i]);
            TEST_SYNC_RING.set(Some(0));
            (out, counts)
        };
        let own = u64::from(2 * TABLED_BLOCK); // the slots of the two blocks that are not the ring's
        let ring = u64::from(2 * TABLED_BLOCK);
        // Without the switch: every slot looked at, the records outside the ring mirrored (all but the empty one).
        assert_eq!(walk(0, 0), ((own + ring, own - 1), [0; 6]));
        // With it: the ring's blocks are not looked at; the same records are mirrored.
        assert_eq!(walk(1, 1), ((own, own - 1), [0, 0, 0, ring, 0, 0]));
        // `check`: as without, and nothing of the ring's blocks was mirrored.
        assert_eq!(walk(2, 2), ((own + ring, own - 1), [0, 0, 0, ring, 0, 0]));
        {
            let copied = heap.copied.lock().unwrap_or_else(|e| e.into_inner());
            let part = |n: u32| &copied[(n * PART) as usize..((n + 1) * PART) as usize];
            assert_eq!(part(0), part(1), "what the walk remembers of each slot");
            assert_eq!(part(0), part(2));
            let (first, second) = (TABLED_BLOCK as usize, 3 * TABLED_BLOCK as usize);
            assert!(part(0)[first..second].iter().all(|&print| print == 0), "nothing is kept of a record left to its draws");
            assert!(part(0)[..first].iter().enumerate().all(|(i, &print)| (print != 0) == (i != 7)));
        }
        // A range that is all the ring's: `check` counts it as a page the switch would not read.
        TEST_SYNC_RING.set(Some(2));
        let slots = u64::from(TABLED_BLOCK)..u64::from(3 * TABLED_BLOCK);
        assert!(heap.ring_only(&slots, frame));
        let before = [0, 1, 3].map(|i| SYNC_RING[i].load(Relaxed));
        let from = start as usize + TABLED_BLOCK as usize * 32;
        let page = &title[TABLED_BLOCK as usize * 32..3 * TABLED_BLOCK as usize * 32];
        assert_eq!(heap.mirror_copied_page(slots, (start, 32), from, page), (ring, 0));
        assert_eq!([0, 1, 3].map(|i| SYNC_RING[i].load(Relaxed)), [before[0] + 1, before[1] + ring, before[2]]);
        // The second walk of the first part finds every record as it left it: nothing more to mirror.
        assert_eq!(walk(1, 0).0, (own, 0));
        TEST_SYNC_RING.set(None);
    }

    /// A slot noted as an entry of a table bound for a draw is left to its draws for as long as the note stands,
    /// with the switch on; `check` and off leave the answer as it was.
    #[test]
    fn a_noted_tables_slot_is_left_to_its_draws_while_the_note_stands() {
        let Some(heap) = HostHeap::new(false, 2 * TABLED_BLOCK) else {
            return; // no host GPU
        };
        let _one = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        TEST_SYNC_RING.set(Some(0));
        TEST_TABLE_SLOTS.set(Some(1));
        let frame = 500u64;
        assert_eq!(heap.table_slot_lately(10, frame), None);
        heap.table_slot_now(10, false, frame);
        heap.table_slot_now(11, true, frame);
        assert_eq!((heap.table_slot_lately(10, frame), heap.table_slot_lately(11, frame)), (Some(false), Some(true)));
        assert!(!heap.left_by_tables(10, frame) && heap.left_to_draws(10, frame) && heap.left_to_draws(11, frame));
        assert!(!heap.left_to_draws(12, frame));
        // A draw that ran is not written over by one that did not, in its frame; the other way it is.
        heap.table_slot_now(10, true, frame);
        heap.table_slot_now(11, false, frame);
        assert_eq!((heap.table_slot_lately(10, frame), heap.table_slot_lately(11, frame)), (Some(false), Some(false)));
        // A later frame's note takes its place.
        heap.table_slot_now(10, true, frame + 1);
        assert_eq!(heap.table_slot_lately(10, frame + 1), Some(true));
        // The note stands a few frames, no longer.
        assert!(heap.left_to_draws(11, frame + TABLE_SLOT_FRAMES));
        assert!(!heap.left_to_draws(11, frame + TABLE_SLOT_FRAMES + 1));
        assert_eq!(heap.table_slot_lately(11, frame + TABLE_SLOT_FRAMES + 1), None);
        // Past the heap: nothing.
        heap.table_slot_now(2 * TABLED_BLOCK, false, frame);
        assert_eq!(heap.table_slot_lately(2 * TABLED_BLOCK, frame), None);
        // `check` and off: the notes are there, the answer is as before.
        for mode in [2, 0] {
            TEST_TABLE_SLOTS.set(Some(mode));
            assert!(heap.table_slot_lately(11, frame).is_some() && !heap.left_to_draws(11, frame));
        }
        TEST_TABLE_SLOTS.set(None);
        TEST_SYNC_RING.set(None);
    }

    /// The walk over a changed page counts the records it mirrors in noted slots by what they are (`check`), and
    /// with the switch leaves exactly those to their draws, keeping nothing of them.
    #[test]
    fn the_walk_counts_and_leaves_the_records_of_noted_slots() {
        const PART: u32 = 2 * TABLED_BLOCK;
        let Some(heap) = HostHeap::new(false, 2 * PART) else {
            return; // no host GPU
        };
        let _one = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        TEST_SYNC_RING.set(Some(0));
        // Two parts with the same bytes: the first block's records are no views, the second's carry a view's tag
        // (of no view the layer has: nothing is made of them either).
        let mut title = vec![0u8; 2 * PART as usize * 32];
        for (i, record) in title.chunks_exact_mut(32).enumerate() {
            let slot = i as u32 % PART;
            record.fill(slot as u8 ^ 0xa5);
            let tag = if slot >= TABLED_BLOCK { VIEW_TAG } else { 0x2222_2222 };
            record[..4].copy_from_slice(&tag.to_le_bytes());
            // (No view of this number and generation exists.)
            record[4..12].copy_from_slice(&[0xff; 8]);
        }
        let frame = crate::frame::current();
        // In each part: a draw that ran (a plain record, a view) and a dropped one (a plain record, a view).
        let noted = [(10, false), (TABLED_BLOCK + 6, false), (20, true), (TABLED_BLOCK + 16, true)];
        TEST_TABLE_SLOTS.set(Some(2));
        for part in 0..2 {
            for (slot, dropped) in noted {
                heap.table_slot_now(part * PART + slot, dropped, frame);
            }
        }
        let start = title.as_ptr() as u64;
        let walk = |mode: u8, part: u32| {
            TEST_TABLE_SLOTS.set(Some(mode));
            let slots = u64::from(part * PART)..u64::from((part + 1) * PART);
            let from = start as usize + (part * PART) as usize * 32;
            let page = &title[(part * PART) as usize * 32..((part + 1) * PART) as usize * 32];
            let before = [2, 3, 4, 5].map(|i| TABLE_SLOTS[i].load(Relaxed));
            let out = heap.mirror_copied_page(slots, (start, 32), from, page);
            (out, [2, 3, 4, 5].map(|i| TABLE_SLOTS[i].load(Relaxed) - before[i - 2]))
        };
        let all = u64::from(PART);
        // `check`: every record mirrored as ever, the four counted by what they are.
        assert_eq!(walk(2, 0), ((all, all), [1, 1, 1, 1]));
        // On: the four are left to their draws, the same four counted.
        assert_eq!(walk(1, 1), ((all, all - 4), [1, 1, 1, 1]));
        {
            let copied = heap.copied.lock().unwrap_or_else(|e| e.into_inner());
            for slot in 0..PART {
                let is_noted = noted.iter().any(|&(s, _)| s == slot);
                assert!(copied[slot as usize] != 0, "check keeps what it mirrored (slot {slot})");
                assert_eq!(copied[(PART + slot) as usize] != 0, !is_noted, "slot {slot} of the part walked with the switch");
                if !is_noted {
                    assert_eq!(copied[slot as usize], copied[(PART + slot) as usize]);
                }
            }
        }
        // Off: the records left before are mirrored now (nothing was kept of them), and nothing is counted.
        assert_eq!(walk(0, 1), ((all, 4), [0; 4]));
        TEST_TABLE_SLOTS.set(None);
        TEST_SYNC_RING.set(None);
    }

    /// With `VICTORY_HEAP_PASS_RING`: the pass over the heap's buffer views takes out of what it is about to look
    /// at, and of what it kept, exactly the slots the pass over copied records leaves to their draws: every slot
    /// of a block of the ring, a table's slot of late elsewhere, and none once the tables are no longer of late;
    /// `check` counts the same and takes nothing.
    #[test]
    fn the_buffer_pass_leaves_the_slots_the_copied_records_pass_leaves() {
        let Some(heap) = HostHeap::new(false, 8 * TABLED_BLOCK) else {
            return; // no host GPU
        };
        let _one = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        TEST_SYNC_RING.set(Some(1));
        let frame = 1000u64;
        // Block 1 is the ring's; in block 3 one slot alone was a table's.
        tables(&heap, 1, TABLED_BLOCK * 3 / 4, frame);
        let tabled = 3 * TABLED_BLOCK + 7;
        heap.tabled_in(tabled, false, frame);
        // A table's slot of the ring, and one of its block that never was a table's: the block's rule.
        let ring = [TABLED_BLOCK + 3, 2 * TABLED_BLOCK - 1];
        // Never a table's, in blocks that are not the ring's: what shaders may pick by index.
        let picked = [5, 3 * TABLED_BLOCK + 8, 7 * TABLED_BLOCK];
        let slots = vec![ring[0], picked[0], tabled, ring[1], picked[1]];
        let kept: std::collections::HashMap<u32, u8> =
            [ring[1], picked[1], tabled, picked[2]].into_iter().map(|index| (index, 0)).collect();
        // `check`: counted, nothing taken.
        assert_eq!(heap.left_to_draws_among(&slots, &kept, frame), (3, 2));
        // The switch: what is left to look at, and what stays kept, is what shaders may pick by index.
        let (mut looked, mut held) = (slots.clone(), kept.clone());
        assert_eq!(heap.leave_to_draws(&mut looked, &mut held, frame), (3, 2));
        assert_eq!(looked, [picked[0], picked[1]]);
        let mut held: Vec<u32> = held.into_keys().collect();
        held.sort_unstable();
        assert_eq!(held, [picked[1], picked[2]]);
        for index in slots.iter().chain(kept.keys()) {
            assert_eq!(heap.left_to_its_draws(*index, frame), !picked.contains(index), "slot {index}");
        }
        // Once the tables are no longer of late no slot is the draws': all are the pass's again.
        let later = frame + TABLED_FRAMES + 1;
        let (mut looked, mut held) = (slots.clone(), kept.clone());
        assert_eq!(heap.leave_to_draws(&mut looked, &mut held, later), (0, 0));
        assert_eq!((looked.len(), held.len()), (slots.len(), kept.len()));
        // Without HEAP_SYNC_BLOCKS the block's rule is not asked: only the slots that were tables' themselves.
        TEST_SYNC_RING.set(None);
        assert_eq!(heap.left_to_draws_among(&slots, &kept, frame), (2, 1));
    }
}
