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

/// A title buffer's host copy.
pub(crate) struct Shadow {
    pub(crate) buffer: ID3D12Resource,
    data: *mut u8,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// Per page of title memory from `start`'s on: the write-watch asking
    /// after which it was last copied (0: never).
    copied: Mutex<Vec<u64>>,
    /// With [`refresh_parts`]: for a page the refreshes hold only in part while `copied` has it as stale (never
    /// taken whole, or taken before its last write), what was taken of it since: the asking that is current as
    /// of, and the title addresses `[from, to)` taken, in order, no two touching ([`Shadow::take_part`]). Locked
    /// inside `copied`'s lock where both are held.
    parts: Mutex<BTreeMap<usize, (u64, Vec<(usize, usize)>)>>,
    /// How many entries `parts` holds, read without its lock.
    parts_held: std::sync::atomic::AtomicUsize,
    /// With `VICTORY_MERGE_PARTS`: for a page a range shaders are writing holds only in part, what the look for the
    /// title's bytes under those writes took of it ([`Shadow::merge_under_writes`]): the asking that is current
    /// as of, and the title addresses looked at, as `parts` keeps a refresh's. A note of its own: what a refresh
    /// holds of a page and what the look merged under shader writes are not the same claim about the copy.
    looked: Mutex<BTreeMap<usize, (u64, Vec<(usize, usize)>)>>,
    /// How many entries `looked` holds, read without its lock.
    looked_held: std::sync::atomic::AtomicUsize,
    /// Whether the memory is write-watched: unknown, yes, no.
    watched: AtomicU8,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy.
    pending: Mutex<Vec<(usize, usize)>>,
    /// With [`relay`]: how many submissions not yet copied back declared
    /// each range of `pending` ([`Flights`]). Locked inside `pending`'s
    /// lock.
    flights: Mutex<Flights>,
    /// The copy's bytes before the submission ran, for the ranges its
    /// shaders write (`pending`), each at its offset in the copy: what the
    /// GPU wrote differs. Room for the whole copy; only those ranges' bytes
    /// are set (and read).
    before: Mutex<Option<Vec<u8>>>,
    /// With snapshots kept ([`keeps`]): which 64 KiB pieces of the snapshot
    /// hold the copy's bytes as they are now, and whether the snapshot is
    /// counted in [`KEPT_BYTES`].
    kept: Mutex<(Vec<bool>, bool)>,
    /// When the copy was last asked for (`crate::host::moment`): a window
    /// outside buffers nothing asked for in a while, and nothing holds, is
    /// let go ([`let_go_idle`]).
    used: AtomicU64,
    /// The lowest and highest title address asked for in the copy (a
    /// window is 4 MiB whatever was asked: measured for the memory line).
    asked: [AtomicU64; 2],
    /// Asks for the copy that gave no length (root views: they read from
    /// their address to the copy's end, whatever lies there).
    unsized_asks: AtomicU64,
    /// A number no other copy has had. Its address is no name for a copy:
    /// one let go and another made may share it.
    id: u64,
    /// With [`cards`], for a big title buffer: `buffer` is in the card's
    /// own memory, and this is the rest of the copy.
    card: Option<Card>,
    /// A window of title memory outside buffers, not a title buffer's copy.
    window: bool,
    /// A window whose one buffer is in a GPU upload heap ([`window_upload`]):
    /// its bytes, counted with the windows on the card.
    uploaded: u64,
    /// With `crate::inplace`: not a copy at all. `buffer` is placed in a
    /// heap opened on the title memory itself, so shaders read and write
    /// the title's own bytes and nothing is copied either way. The heap,
    /// and the bytes from the buffer's first byte to `start` (the heap
    /// begins on a 64 KiB line; a title buffer need not).
    place: Option<(windows::Win32::Graphics::Direct3D12::ID3D12Heap, u64)>,
}

/// What a copy in the card's memory ([`cards`]) has beside the buffer
/// shaders see.
struct Card {
    /// The CPU's side, in the PC's memory: what `data` maps. Title memory
    /// is copied into it as into any copy, and what changed in it goes to
    /// the card's side before the next submission.
    staging: ID3D12Resource,
    /// The card side's bytes as they were when the submission's shaders
    /// started, in the card's memory too: made when shader writes are
    /// first declared for the copy, and compared with the card's side, on
    /// the card, after each submission that declares some.
    before: Mutex<Option<ID3D12Resource>>,
    /// Offsets of the copy whose bytes changed on the CPU's side and have
    /// not gone to the card's side yet.
    dirty: Mutex<Vec<(usize, usize)>>,
    /// With [`relay`]: the offsets that went from `dirty` to the card's
    /// side, each with the number of the send that took it
    /// ([`card_dirty`]), kept until a fetch sent after it has been merged.
    /// Locked inside `dirty`'s lock.
    sent: Mutex<Vec<(usize, usize, u64)>>,
    /// The buffers' bytes (the title buffer's, rounded up to 64 KiB).
    size: u64,
    /// The copy itself, for [`CHANGED`]: set once it is shared.
    me: std::sync::OnceLock<std::sync::Weak<Shadow>>,
}

/// Whether the host copies of big title buffers are in the card's own
/// memory (on by default since run 75 showed it holds: the BVH skinning
/// list went from 50.5 to 4.5 ms on the card; `VICTORY_CARD_BUFFERS=0`
/// keeps every copy in the PC's memory, as before. Read when a copy is
/// made, so it takes a fresh start).
///
/// Every host copy was a buffer in the PC's memory that the card reads
/// and writes over the bus, so that our code can fill it and compare it.
/// The title's shaders read almost all their buffer data from a few big
/// title buffers (in the gameplay frame of run 69, 190-330 MB of distinct
/// ranges of the 174 MB heap per list against 0-13 MB elsewhere), and a
/// skinning dispatch of ONE group of 32 threads took 1.8 ms on the card
/// (run 70): the time of some 170 loads one after the other, not of the
/// arithmetic.
///
/// With the switch, a title buffer of [`card_limits`]' size or more has two
/// sides. Shaders see `Shadow::buffer`, in the card's memory. The CPU's
/// side (`Card::staging`, what `Shadow::data` maps) takes title memory as
/// before, and the ranges that changed in it are copied to the card's side
/// before each submission (`Host::card_before`). What shaders wrote is
/// found on the card: after the submission's lists a compute pass of ours
/// compares each declared range, by 64 KiB piece, with the card side's
/// bytes from before (`Card::before`), and only the pieces that differ are
/// fetched and merged into title memory, byte by byte as
/// [`Shadow::copy_back`] does (`Host::card_back`, [`Shadow::card_merge`]).
/// No snapshot is taken and nothing is compared on the CPU for such a copy.
///
/// What it assumes is what [`keeps`] assumes: shaders write a copy only in
/// ranges declared as written. A write outside them is seen by later
/// shaders, as before, and goes back to the title the next time a declared
/// range holds its piece (before: never).
pub(crate) fn cards() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_BUFFERS").is_none_or(|v| v != "0"))
}

/// The smallest title buffer whose copy goes to the card's memory, and the
/// most bytes of such copies (their "before" twins not counted: a copy
/// shaders write takes its size twice), both in bytes:
/// `VICTORY_CARD_BUFFERS_MIN_MB` (16) and `VICTORY_CARD_BUFFERS_MB` (512).
/// Run 69's gameplay has ten title buffers of 16 MiB or more, 494 MB, and
/// 1,650 MB of the card's budget free.
fn card_limits() -> (u64, u64) {
    static LIMITS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *LIMITS.get_or_init(|| {
        let mb = |name: &str, default: u64| {
            std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default) << 20
        };
        // From 1 MiB up and 1,024 MB in all by default (it was 16 and 512):
        // the shader writes of the smaller buffers are then found by the
        // card's hashes too, and with that the first room's walls were
        // drawn in every run.
        // `VICTORY_CARD_BUFFERS_MIN_KB` (not set by default) says the least
        // size in KiB instead, so that it can go under 1 MiB: 64 is every
        // title buffer (a copy's size is rounded up to 64 KiB). Why one
        // would: the copies under 1 MiB are some 3,700 of 3,800 and 30 MB
        // in all (run 274), they stay in the PC's memory, and every load,
        // store and atomic a shader does on them crosses the bus. The
        // title's passes that are slow by the thread read and write such
        // buffers (one tile-reset pass: 737,000 one-dword requests on
        // a 288-byte and a 900 KiB buffer in 1.4 to 2 ms). What it costs:
        // 64 KiB of the card's memory a copy and as much again for one
        // shaders write, and more copies for the passes before and after
        // each submission to go through. Not tried in a game yet.
        let least = match std::env::var("VICTORY_CARD_BUFFERS_MIN_KB").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
            Some(kib) if kib > 0 => kib << 10,
            _ => mb("VICTORY_CARD_BUFFERS_MIN_MB", 1).max(1 << 20),
        };
        (least, mb("VICTORY_CARD_BUFFERS_MB", 1024))
    })
}

/// Title buffers' host copies made since the start, by where they went
/// and by size: in the card's memory; in the PC's memory of 64 KiB (the
/// least a copy is), up to 256 KiB, up to 1 MiB, larger; each as (copies,
/// bytes). Said with the memory lines ([`placed_line`]).
static PLACED: [[AtomicU64; 2]; 5] = [const { [const { AtomicU64::new(0) }; 2] }; 5];

fn placed_count(size: u64, on_card: bool) {
    let class = match (on_card, size) {
        (true, _) => 0,
        (false, ..=0x1_0000) => 1,
        (false, ..=0x4_0000) => 2,
        (false, ..=0x10_0000) => 3,
        _ => 4,
    };
    PLACED[class][0].fetch_add(1, Ordering::Relaxed);
    PLACED[class][1].fetch_add(size, Ordering::Relaxed);
}

/// Where title buffers' host copies went, since the start (a line with
/// the frame-rate line, when a copy was made since the last one).
pub(crate) fn placed_line() {
    static SAID: AtomicU64 = AtomicU64::new(0);
    let v: Vec<(u64, u64)> = PLACED.iter().map(|c| (c[0].load(Ordering::Relaxed), c[1].load(Ordering::Relaxed))).collect();
    let made: u64 = v.iter().map(|c| c.0).sum();
    if SAID.swap(made, Ordering::Relaxed) == made {
        return;
    }
    let mb = |b: u64| b as f64 / (1 << 20) as f64;
    tracing::info!(
        "title buffers' host copies made so far, by where shaders read them: {} in the card's memory {:.0} MB; in the PC's          memory (read over the bus): {} of 64 KiB {:.0} MB, {} up to 256 KiB {:.0} MB, {} up to 1 MiB {:.0} MB, {} larger {:.0} MB          (the least size for the card: {} KiB; VICTORY_CARD_BUFFERS_MIN_KB)",
        v[0].0,
        mb(v[0].1),
        v[1].0,
        mb(v[1].1),
        v[2].0,
        mb(v[2].1),
        v[3].0,
        mb(v[3].1),
        v[4].0,
        mb(v[4].1),
        card_limits().0 >> 10,
    );
}

/// Bytes alive of copies' card sides, and of their "before" twins.
static CARD_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether the texture queue leaves room on the card for the card copies
/// of title buffers that are not made yet
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=1`; off by default).
///
/// The copies are made in one burst when the world loads (run 189: 94 of
/// its 95 within two seconds, right before the first world frame), and
/// [`card_for`] makes one only while the card is under eight tenths of its
/// budget. That held as long as the textures picked by index filled the
/// card after the burst. Since the texture queue keeps packed neighbours
/// (52b8060) it fills the card while the world loads: 85% and more at the
/// burst in runs 190 to 192, so one copy of 95 was made, the CPU looked
/// for shader writes in 600 to 720 MB a frame where it had been 30, and
/// the frame went from about 240 to 370-470 ms.
///
/// With the switch, the texture queue's rule (`resource::room`) counts the
/// part of [`card_limits`]' second number that no copy has taken yet as
/// used, and a copy may be made up to nine tenths of the budget: the room
/// it takes was kept for it. After the burst what is kept is what the
/// burst left of the limit (87 MB of 1,024 in run 189).
///
/// On by default from the build after run 199
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=0`: off, as before). Run 193 had it on and still made 31 copies of 95: the copies
/// and the world's render targets (+1,603 MB) arrive in the same first
/// world frame and raced for the 448 MB left under the line, and a copy
/// turned down is not asked for again (`lookup` asks once), while its room
/// went on being kept (616 MB to the end of the run). So now: the texture
/// queue also keeps room for the targets (`resource::targets_room_kept`),
/// a copy is made up to 97 hundredths of the budget (its room was kept),
/// and the room of a copy turned down is given up ([`CARD_REFUSED`]).
fn card_room_kept_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ROOM_FOR_BUFFERS").is_none_or(|v| v != "0"))
}

/// Title buffers big enough for a copy in the card's memory that were
/// turned down for want of room, since the start, and their bytes: their
/// copies stay in the PC's memory for as long as the title keeps the
/// buffers, so no room is kept for them any more.
static CARD_REFUSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The bytes of the card's memory the texture queue leaves free for card
/// copies of title buffers not made yet ([`card_room_kept_on`]): 0 with
/// the switch off or without card copies.
pub(crate) fn card_room_kept() -> u64 {
    if !card_room_kept_on() || !cards() {
        return 0;
    }
    card_limits().1.saturating_sub(CARD_BYTES[0].load(Ordering::Relaxed) + CARD_REFUSED[1].load(Ordering::Relaxed))
}

/// The copies in the card's memory.
static CARDED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());

/// The copies in the card's memory whose CPU side changed since
/// [`card_dirty`] last took their ranges: each is put here when its list of
/// changed offsets goes from empty to not empty (`Shadow::card_changed`).
///
/// Why: [`card_dirty`] walked every copy in the card's memory at every
/// submission, two locks each, to find the few that changed. With every
/// title buffer's copy on the card (`VICTORY_CARD_BUFFERS_MIN_KB=64`) there
/// are about 3,900 of them and 10 to 18 submissions a frame.
static CHANGED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());

/// Whether [`card_dirty`] takes the changed copies from [`CHANGED`]
/// (`VICTORY_CARD_CHANGED_LIST=1`; `alt`: twenty seconds so, twenty the walk
/// over every copy, in turn, each change said in the log). Off by default
/// until a game run has carried it. Both give the same ranges of the same
/// copies; the order of the copies may differ.
fn changed_list() -> bool {
    /// 0 the walk, 1 the list, 2 in turn.
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| match std::env::var("VICTORY_CARD_CHANGED_LIST").as_deref() {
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
            if LAST.swap(u8::from(on), Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "the changed copies in the card's memory are taken from a list from now (VICTORY_CARD_CHANGED_LIST=alt): {}",
                    if on { "ON" } else { "off, every copy is walked as usual" }
                );
            }
            on
        }
    }
}

/// Whether [`CHANGED`] is kept at all (the switch is set to `1` or `alt`).
fn changed_kept() -> bool {
    static KEPT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *KEPT.get_or_init(|| std::env::var("VICTORY_CARD_CHANGED_LIST").is_ok_and(|v| v == "1" || v == "alt"))
}

/// Since the last frame line: bytes copied to card sides and the ranges
/// they were; pieces compared on the card, pieces fetched and their
/// bytes; the waits for the card the fetches added and their microseconds.
pub(crate) static CARD_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// [`CARD_STATS`], taken; then the copies in the card's memory, their
/// bytes and their "before" twins' bytes.
pub(crate) fn card_stats() -> [u64; 10] {
    let mut out = [0u64; 10];
    for (i, stat) in CARD_STATS.iter().enumerate() {
        out[i] = stat.swap(0, Ordering::Relaxed);
    }
    out[7] = {
        let mut carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
        if changed_kept() {
            // (The walk over every copy drops the ones that are gone.)
            carded.retain(|w| w.strong_count() > 0);
        }
        carded.iter().filter(|w| w.strong_count() > 0).count() as u64
    };
    out[8] = CARD_BYTES[0].load(Ordering::Relaxed) + WINDOW_CARD_BYTES.load(Ordering::Relaxed);
    out[9] = CARD_BYTES[1].load(Ordering::Relaxed);
    out
}

/// The bytes of the hashes kept on the card for a copy of `size` bytes: 16
/// for each 64 KiB piece (a copy that does not start on a piece boundary
/// has one piece more).
pub(crate) fn card_hash_bytes(size: u64) -> u64 {
    (size / PIECE as u64 + 2) * 16
}

/// A buffer of `size` bytes in the card's memory for a title buffer's
/// copy, if the copy is to be there: [`cards`] is on, the size is within
/// [`card_limits`] and below 1 GiB (the compare counts in 32 bits), and the
/// host has what it takes (`Host::card_ready`).
fn card_for(size: u64) -> Option<ID3D12Resource> {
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
    // Only while the card has room: with this copy on it, a fifth of the
    // budget the system gives us must still be free. Copies are made when
    // the world loads, before the textures fill the card; the texture
    // queue's own rule (`resource::room`: nine tenths of the budget) counts
    // them, so the card's use stays where it was and the textures' share
    // shrinks by the copies' bytes, at most `card_limits`' second number.
    // (With `card_room_kept_on` the texture queue kept this copy's room
    // free, and the copy may go up to the queue's own line.)
    let hundredths = if card_room_kept_on() { 97 } else { 80 };
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 100 * hundredths
    {
        // Said, with the numbers it was decided by: run 193 made 31 copies
        // of 95 and no line named the others. The first 64, then every
        // 32nd.
        let n = CARD_REFUSED[0].fetch_add(1, Ordering::Relaxed) + 1;
        let bytes = CARD_REFUSED[1].fetch_add(size, Ordering::Relaxed) + size;
        if n <= 64 || n.is_multiple_of(32) {
            tracing::info!(
                "no card copy for a title buffer of {} KiB: the card has {} MB in use of a budget of {} MB and a copy is made up to \
                 {} MB; the copies made hold {} MB of at most {} MB; {} buffers turned down so far ({} MB), frame {}",
                size >> 10,
                used >> 20,
                budget >> 20,
                (budget / 100 * hundredths) >> 20,
                CARD_BYTES[0].load(Ordering::Relaxed) >> 20,
                most >> 20,
                n,
                bytes >> 20,
                crate::frame::current()
            );
        }
        return None;
    }
    if CARD_BYTES[0].fetch_add(size, Ordering::Relaxed) + size > most {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let buffer = host.uav_buffer(size);
    if buffer.is_none() {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// The most bytes of windows outside buffers whose copies go to the card's
/// memory (`VICTORY_CARD_WINDOWS_MB`; 0, the default, none).
///
/// Windows are two thirds of the PC memory the card shares (run 104: 861
/// windows, 3,552 MB of 5,400), and every draw that takes vertices, indices
/// or constants from the title's own allocator reads them over the bus.
/// Shaders write none of them (run 91: "0.0 MB compared in 0 ranges of
/// windows"), so a window on the card needs only what a card copy has
/// already: the CPU's side takes title memory as before, and what changed
/// in it goes up before each submission. No hashes, no compare, no fetch,
/// unless a shader does declare a write to it one day.
///
/// A window goes to the card while there is room under this number and
/// while a fifth of the card's budget is free, as title buffers do
/// (`card_for`): textures keep their room, and once they have filled the
/// card later windows stay where they are. The CPU's side stays in the PC's
/// memory, so the memory shared with the card does not shrink by this
/// alone; what moves is what shaders read.
fn window_card_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_CARD_WINDOWS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) << 20
    })
}

/// Bytes alive of windows' card sides ([`window_card_most`]).
static WINDOW_CARD_BYTES: AtomicU64 = AtomicU64::new(0);

/// Whether windows that go to the card's memory are one buffer in a GPU
/// upload heap, which the CPU fills directly (`VICTORY_WINDOW_UPLOAD=1`;
/// off by default), where the device has such heaps
/// (`Host::gpu_upload_buffer`).
///
/// A window on the card ([`window_card_most`]) is two buffers: the CPU's
/// side in the PC's memory, which takes title memory as before, and the
/// card's side, which a list of ours brings up to date before each
/// submission (`Host::card_before`: its copies are part of "our
/// send-and-hash lists", 11 to 14 ms of the card's frame in runs 270 and
/// 271). No shader writes a window (run 91, and every run since: "0.0 MB
/// compared in 0 ranges of windows"), so nothing is ever looked for in one
/// or fetched from one: the CPU's side is only a stop on the way. With
/// the card's memory mapped through a resizable BAR the stop goes: title
/// memory is copied into the card's memory where shaders read it, with no
/// second buffer in the PC's memory and no copy on the card. The same
/// limits hold as for windows on the card (the most asked, the card's
/// room), and a window turned down or not makeable stays in the PC's
/// memory as before.
fn window_upload() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOW_UPLOAD").is_some_and(|v| v == "1"))
}

/// A window's buffer in a GPU upload heap and where it is mapped, if
/// [`window_upload`] says so and a window of `size` bytes may go to the
/// card ([`window_card_room`]).
fn window_upload_for(size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    if !window_upload() || !host()?.gpu_upload() {
        return None;
    }
    if !window_card_room(size, "in a GPU upload heap:") {
        return None;
    }
    let made = host()?.gpu_upload_buffer(size);
    if made.is_none() {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    made
}

/// A buffer in the card's memory for a window of `size` bytes, if it is to
/// be there ([`window_card_most`]).
fn window_card_for(size: u64) -> Option<ID3D12Resource> {
    if !window_card_room(size, "on the card:") {
        return None;
    }
    let buffer = host()?.uav_buffer(size);
    if buffer.is_none() {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// Whether a window of `size` bytes may go to the card's memory
/// ([`window_card_most`], the card's room); if so its bytes are counted
/// there from now, and the caller makes the buffer (or takes them off
/// again). `how` is the word for the log.
fn window_card_room(size: u64, how: &str) -> bool {
    let most = window_card_most();
    if most == 0 || !cards() {
        return false;
    }
    let Some(host) = host() else { return false };
    if !host.card_ready() {
        return false;
    }
    // Windows that went to the card, and those turned down for the card's
    // room or for the most asked: said at the first of each and then now
    // and again, so a run shows what the switch did.
    static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    let say = |which: usize, what: &str| {
        let n = COUNTS[which].fetch_add(1, Ordering::Relaxed) + 1;
        if n == 1 || n.is_multiple_of(64) {
            tracing::info!(
                "windows outside buffers and the card's memory (VICTORY_CARD_WINDOWS_MB={}): {what} one of {} KiB; so far {} on the card ({} MB), {} turned down for the card's room, {} for the most asked",
                most >> 20,
                size >> 10,
                COUNTS[0].load(Ordering::Relaxed),
                WINDOW_CARD_BYTES.load(Ordering::Relaxed) >> 20,
                COUNTS[1].load(Ordering::Relaxed),
                COUNTS[2].load(Ordering::Relaxed)
            );
        }
    };
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 10 * 8
    {
        say(1, "no room on the card for");
        return false;
    }
    if WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed) + size > most {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
        say(2, "the most is reached at");
        return false;
    }
    say(0, how);
    true
}

/// The copies in the card's memory whose CPU side changed since they were
/// last asked: each with the changed offsets, in order and joined where
/// they touch. The ranges are taken: the caller copies them to the card's
/// side (`Host::card_before`).
///
/// With [`relay`], `sent_as` is the number of the send that takes them
/// (`crate::host`'s order of the queue): each range is noted with it, in
/// the same lock that took it, so that a merge of pieces fetched before
/// that send knows the card did not hold these bytes yet
/// ([`Shadow::card_merge_relay`]). Notes of sends that every fetch still to
/// be merged came after are dropped.
pub(crate) fn card_dirty(sent_as: u64) -> Vec<(Arc<Shadow>, Vec<(usize, usize)>)> {
    let mut out = Vec::new();
    if changed_kept() {
        // Taken either way: the walk takes every changed copy's ranges, so
        // what the list holds then names copies with nothing left to take.
        let changed = std::mem::take(&mut *CHANGED.lock().unwrap_or_else(|e| e.into_inner()));
        if changed_list() {
            let fetched = RELAY_FETCHED.load(Ordering::Acquire);
            for weak in changed {
                let Some(shadow) = weak.upgrade() else {
                    continue;
                };
                let ranges = shadow.card.as_ref().map(|c| take_dirty(c, fetched, sent_as)).unwrap_or_default();
                if !ranges.is_empty() {
                    let ranges = joined(ranges);
                    #[cfg(feature = "diagnostics")]
                    census_add(shadow.id, 3, ranges.iter().map(|&(a, b)| (b - a) as u64).sum());
                    out.push((shadow, ranges));
                }
            }
            return out;
        }
    }
    let mut carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
    let fetched = RELAY_FETCHED.load(Ordering::Acquire);
    carded.retain(|weak| {
        let Some(shadow) = weak.upgrade() else {
            return false;
        };
        let ranges = shadow.card.as_ref().map(|c| take_dirty(c, fetched, sent_as)).unwrap_or_default();
        if !ranges.is_empty() {
            let ranges = joined(ranges);
            #[cfg(feature = "diagnostics")]
            census_add(shadow.id, 3, ranges.iter().map(|&(a, b)| (b - a) as u64).sum());
            out.push((shadow, ranges));
        }
        true
    });
    out
}

/// Takes a copy's changed offsets for the send numbered `sent_as`
/// ([`card_dirty`]); with [`relay`] they are noted as sent, and the notes of
/// sends that every fetch still to be merged came after (`fetched`) go.
fn take_dirty(c: &Card, fetched: u64, sent_as: u64) -> Vec<(usize, usize)> {
    let mut dirty = c.dirty.lock().unwrap_or_else(|e| e.into_inner());
    let ranges = std::mem::take(&mut *dirty);
    if relay() {
        let mut sent = c.sent.lock().unwrap_or_else(|e| e.into_inner());
        sent.retain(|s| s.2 > fetched);
        sent.extend(ranges.iter().map(|&(a, b)| (a, b, sent_as)));
    }
    ranges
}

/// Ranges in order, those that overlap or touch as one.
fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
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

/// Runs of pieces to hash again (`Host::card_before`), those that overlap
/// or touch as one, in order: every piece of `runs` is in the result once
/// and no other piece is. Ranges sent up lie close together (514 a frame
/// for 87 MB in run 102), and each had a pass of its own over its pieces,
/// so a piece that held several ranges was hashed once for each.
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

/// A declared range of a copy in the card's memory, as the compare on the
/// card takes it: its offsets in the copy, its first 64 KiB piece (pieces
/// are cut at multiples of 64 KiB of title memory; piece 0 holds offset
/// 0), how many pieces hold it, and where the copy starts in piece 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardSpan {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) first: u32,
    pub(crate) pieces: u32,
    pub(crate) skew: u32,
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
/// of a piece the compare found differing.
fn card_piece_of(start: usize, len: usize, span: &CardSpan, i: u32) -> (usize, usize) {
    let (lo, hi) = piece_at(start, len, (span.first + i) as usize);
    (lo.max(span.from as usize), hi.min(span.to as usize))
}

#[cfg(test)]
mod card_tests {
    use super::{CardSpan, PIECE, card_piece_of, card_span_of, joined, joined_piece_runs};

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
        let runs = vec![run(40, 1), run(3, 2), run(4, 1), run(5, 3), run(40, 1), run(9, 1), run(41, 2), run(100, 1)];
        let mut wanted: Vec<u32> = runs.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        wanted.sort_unstable();
        wanted.dedup();
        let joined = joined_piece_runs(runs);
        let got: Vec<u32> = joined.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        assert_eq!(got, wanted);
        assert_eq!(joined.iter().map(|r| (r.first, r.pieces)).collect::<Vec<_>>(), [(3, 5), (9, 1), (40, 3), (100, 1)]);
        assert!(joined.iter().all(|r| r.skew == 7));
        assert!(joined_piece_runs(Vec::new()).is_empty());
    }

    /// The offsets the compare's shader takes for a piece (`CARD_COMPARE`
    /// in host.rs), before it widens them to 16 bytes.
    fn shader_piece(span: &CardSpan, i: u32) -> (u32, u32) {
        let piece = span.first + i;
        let lo = piece * 65536;
        let lo = if lo > span.skew { lo - span.skew } else { 0 };
        let hi = (piece + 1) * 65536 - span.skew;
        (lo.max(span.from), hi.min(span.to))
    }

    /// The pieces of a span cover it without gaps, and the shader's
    /// arithmetic names the same bytes as ours.
    #[test]
    fn the_shader_and_the_merge_cut_the_same_pieces() {
        for start in [0usize, 4096, PIECE - 16, PIECE, 3 * PIECE + 0x1f00, 0xd_b790_df00] {
            let len = 5 * PIECE + 4096;
            for (from, to) in [(0, len), (0, 1), (16, PIECE), (PIECE - 4, PIECE + 4), (2 * PIECE, len), (12345, 4 * PIECE + 7)] {
                let span = card_span_of(start, from, to);
                let mut at = from;
                for i in 0..span.pieces {
                    let (lo, hi) = card_piece_of(start, len, &span, i);
                    assert_eq!(lo, at, "{start:#x} {from} {to} piece {i}");
                    assert!(hi > lo && hi - lo <= PIECE);
                    assert_eq!(shader_piece(&span, i), (lo as u32, hi as u32), "{start:#x} {from} {to} piece {i}");
                    at = hi;
                }
                assert_eq!(at, to, "{start:#x} {from} {to}");
            }
        }
    }

    /// The fetch inside flights (`CARD_FETCH` in host.rs) copies each piece
    /// from `inflight_piece_from` on: what the merge takes of the piece lies
    /// in that slot.
    #[test]
    fn a_piece_fetched_in_flight_fits_its_slot() {
        let slot = crate::host::INFLIGHT_SLOT as usize;
        for start in [0usize, 4096, 7, PIECE - 16, PIECE - 3, 3 * PIECE + 0x1f09, 0xd_b790_df00] {
            let len = 5 * PIECE + 4096;
            for (from, to) in [(0, len), (0, 1), (16, PIECE), (PIECE - 4, PIECE + 4), (2 * PIECE, len), (12345, 4 * PIECE + 7)] {
                let span = card_span_of(start, from, to);
                for i in 0..span.pieces {
                    let (lo, hi) = card_piece_of(start, len, &span, i);
                    let at = crate::host::inflight_piece_from(&span, i);
                    assert_eq!(at % 16, 0);
                    assert!(lo >= at && hi - at <= slot, "{start:#x} {from} {to} piece {i}: {lo}..{hi} from {at}");
                }
            }
        }
    }

    /// The slots are a power of two, one per 64 KiB asked, within the
    /// shader's 32-bit offsets.
    #[test]
    fn inflight_slots_are_a_power_of_two() {
        use crate::host::{INFLIGHT_SLOT, inflight_slots};
        assert_eq!(inflight_slots(64 << 20), 1024);
        assert_eq!(inflight_slots(100 << 20), 1024);
        assert_eq!(inflight_slots(1), 1);
        assert_eq!(inflight_slots(1 << 20), 16);
        let most = inflight_slots(u64::MAX);
        assert!(most.is_power_of_two() && u64::from(most) * INFLIGHT_SLOT <= 1 << 32);
    }

    /// Tickets drawn and landed in order, the mark raised as the landing
    /// raises it (every ticket a landed flight drew), through the counter's
    /// wrap with the slots the default gives: no two tickets in the air
    /// that got a slot share one, slots are still given after the wrap, and
    /// the mark follows the counter.
    #[test]
    fn inflight_tickets_never_share_a_slot_across_the_wrap() {
        use crate::host::{inflight_gets_slot, inflight_raise, inflight_slots};
        let slots = inflight_slots(64 << 20);
        let mut landed = u32::MAX - 3000;
        let mut next = landed;
        // Flights of 1 to 700 flagged pieces, up to three in the air:
        // (tickets drawn, those that got a slot).
        let mut air: std::collections::VecDeque<(Vec<u32>, Vec<u32>)> = Default::default();
        let mut after_wrap = 0;
        for flight in 0..40u32 {
            let drawn: Vec<u32> = (0..1 + flight * 37 % 700).map(|i| next.wrapping_add(i)).collect();
            next = next.wrapping_add(drawn.len() as u32);
            let slotted: Vec<u32> = drawn.iter().copied().filter(|&k| inflight_gets_slot(k, landed, slots)).collect();
            after_wrap += slotted.iter().filter(|&&k| k < 1 << 20).count();
            air.push_back((drawn, slotted));
            let mut used: Vec<u32> = air.iter().flat_map(|a| a.1.iter()).map(|k| k % slots).collect();
            let n = used.len();
            used.sort_unstable();
            used.dedup();
            assert_eq!(used.len(), n, "flight {flight}: two tickets in the air share a slot");
            if air.len() == 3
                && let Some((drawn, _)) = air.pop_front()
            {
                for k in drawn {
                    landed = inflight_raise(landed, k);
                }
            }
        }
        while let Some((drawn, _)) = air.pop_front() {
            for k in drawn {
                landed = inflight_raise(landed, k);
            }
        }
        assert!(next < 1 << 20, "the counter wrapped");
        assert!(after_wrap > 0, "slots after the wrap");
        assert_eq!(landed, next);
        // Raised in wrapping order, never back.
        assert_eq!(inflight_raise(u32::MAX - 1, u32::MAX), 0);
        assert_eq!(inflight_raise(5, 2), 5);
        assert_eq!(inflight_raise(u32::MAX - 1, 3), 4);
        assert!(!inflight_gets_slot(3, 4, 8));
    }

    /// Flights 5, 6, 7 in the air with the fetch inside flights: 5 lands
    /// the old way with the queue's count at 7. The title's byte that went
    /// up in send 7 must still be told apart when 6 lands from its slot
    /// (its merge leaves out sends after 6), so send 7's note must outlive
    /// the mark (`card_dirty` keeps notes above it, `card_merge_relay`
    /// leaves out those above its "fetched after").
    #[test]
    fn a_fetch_the_old_way_keeps_the_notes_flights_in_the_air_need() {
        use crate::host::fallback_fetched_mark;
        let notes = [5u64, 6, 7];
        let mark = fallback_fetched_mark(true, 7, Some(5));
        let kept: Vec<u64> = notes.iter().copied().filter(|&s| s > mark).collect();
        assert!(kept.iter().any(|&s| s > 6), "send 7's note was dropped before flight 6 merged");
        assert_eq!(mark, 5);
        // Without the switch every later merge fetches after 7: as before.
        assert_eq!(fallback_fetched_mark(false, 7, Some(5)), 7);
        assert_eq!(fallback_fetched_mark(true, 7, None), 0);
    }

    /// Changed ranges are joined where they overlap or touch, and only there.
    #[test]
    fn ranges_join_where_they_touch() {
        assert_eq!(joined(vec![(8, 12), (0, 4), (4, 6), (10, 20), (30, 31)]), [(0, 6), (8, 20), (30, 31)]);
        assert!(joined(Vec::new()).is_empty());
    }
}

/// Whether the copy-back of what shaders wrote runs on a thread of its own,
/// beside the submitting thread and outside the submission lock
/// (`VICTORY_RELAY=1` or `2`; off by default; not with kept snapshots,
/// [`keeps`]). `crate::host::relay` says what it does; here it changes
/// what a copy keeps:
///
/// - the ranges shaders may be writing are counted per submission
///   ([`Flights`]): a range two flights declared stays closed to refreshes
///   until both have been copied back;
/// - the merge of what the card wrote never stores into memory the card
///   may be writing ([`merge_piece`]): what it learns goes into title
///   memory and into the copy's reference (the snapshot, or the CPU's side
///   of a copy in the card's memory), under that reference's lock;
/// - what goes up to a copy in the card's memory is numbered
///   ([`card_dirty`]), so that a merge can tell the title's bytes the card
///   had not received from bytes the card wrote.
pub(crate) fn relay() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default (stage 2, `crate::host::relay_exact`); `VICTORY_RELAY=0`
    // turns it off, `=1` asks for the first stage.
    // The crate's own tests run without it unless they ask: several of
    // them look at title memory right after a submission, which the
    // relay's landing thread may still be writing.
    *ON.get_or_init(|| std::env::var("VICTORY_RELAY").map_or(!cfg!(test), |v| v == "1" || v == "2") && !keeps())
}

/// The submission being prepared (its number among those started): what
/// [`Shadow::writing`] counts a declared range for ([`Flights`]).
static PREPARED: AtomicU64 = AtomicU64::new(0);

/// A submission's preparing begins (`crate::host`, under the submission
/// lock).
pub(crate) fn preparing(number: u64) {
    PREPARED.store(number, Ordering::Relaxed);
}

/// With [`relay`]: the number of the last send of changed ranges to the
/// card (`crate::host`'s order of the queue) that every fetch still to be
/// merged came after. Notes of sends up to it are of no use any more.
static RELAY_FETCHED: AtomicU64 = AtomicU64::new(0);

/// A fetch sent after send `number` is the oldest one that may still be
/// merged ([`RELAY_FETCHED`]).
pub(crate) fn relay_fetched(number: u64) {
    RELAY_FETCHED.fetch_max(number, Ordering::AcqRel);
}

/// With [`relay`]: how many submissions that are not copied back yet
/// declared each range shaders may be writing (range, count, the last
/// submission that declared it).
///
/// Without it a range declared by two flights was one entry, and the end
/// of the first flight's copy-back removed it while the second was still
/// writing: the next refresh would have put title bytes over what the
/// second flight's shaders were writing.
#[derive(Default)]
struct Flights(Vec<((usize, usize), u32, u64)>);

impl Flights {
    /// Submission `number` declares `range`: counted once for it, however
    /// often it declares it.
    fn declare(&mut self, range: (usize, usize), number: u64) {
        match self.0.iter_mut().find(|f| f.0 == range) {
            Some(f) => {
                if f.2 != number {
                    f.1 += 1;
                    f.2 = number;
                }
            }
            None => self.0.push((range, 1, number)),
        }
    }

    /// One submission that declared `ranges` (each once) is copied back:
    /// the ranges no other submission still holds.
    fn done(&mut self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut free = Vec::new();
        for range in ranges {
            match self.0.iter().position(|f| f.0 == *range) {
                Some(at) => {
                    self.0[at].1 = self.0[at].1.saturating_sub(1);
                    if self.0[at].1 == 0 {
                        self.0.swap_remove(at);
                        free.push(*range);
                    }
                }
                // Not counted (declared before anything counted): free.
                None => free.push(*range),
            }
        }
        free
    }
}

/// The relay's merge of a stretch of a copy ([`relay`]). `now` is what the
/// card's memory holds, read once; `held` is the copy's reference for the
/// stretch (its snapshot, or the CPU's side of a copy in the card's
/// memory): what the card's memory held when it was last looked at;
/// `title` is title memory as just read. Every byte the card changed
/// (`now` differs from `held`) goes into `title` and into `held`; every
/// other byte of both stays as it is, so a byte the title wrote and the
/// card did not keeps the title's value. Whether `title` changed.
///
/// Nothing is stored into `now`'s source: the card may be writing it for a
/// later flight at this moment, and a store there, even of the value just
/// read, could undo that write. (The merge of a waited-for submission
/// stores every byte of a differing stretch back into the copy.)
fn merge_piece(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    let mut differs = 0u8;
    for ((n, h), t) in now.iter().zip(held.iter_mut()).zip(title.iter_mut()) {
        let wrote = if *n != *h { 0xffu8 } else { 0 };
        let merged = (*t & !wrote) | (*n & wrote);
        differs |= merged ^ *t;
        *t = merged;
        *h = (*h & !wrote) | (*n & wrote);
    }
    differs != 0
}

/// `VICTORY_RELAY_MERGE`: 0 the byte loop ([`merge_piece`]; the default), 1
/// the wide merge ([`merge_piece_wide`]), 2 (`=check`) the byte loop's
/// result kept and the wide one made beside it on copies and compared
/// ([`RELAY_MERGE_CHECK`]).
fn relay_merge_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_RELAY_MERGE").as_deref() {
        Ok("1") => 1,
        Ok("check") => 2,
        _ => 0,
    })
}

/// Whether `VICTORY_RELAY_MERGE=check` is set (for the frame line).
pub(crate) fn relay_merge_check() -> bool {
    relay_merge_mode() == 2
}

/// Since the start, with `VICTORY_RELAY_MERGE=check`: stretches merged,
/// their bytes, and stretches where the wide merge's title bytes, CPU-side
/// bytes or answer differed from the byte loop's (must be 0).
pub(crate) static RELAY_MERGE_CHECK: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The relay's merge as `VICTORY_RELAY_MERGE` picks it (see
/// [`relay_merge_mode`]); every mode leaves `held` and `title` as
/// [`merge_piece`] does.
fn merge_relay(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    match relay_merge_mode() {
        1 => merge_piece_wide(now, held, title),
        2 => {
            let (mut held2, mut title2) = (held.to_vec(), title.to_vec());
            let wide = merge_piece_wide(now, &mut held2, &mut title2);
            let old = merge_piece(now, held, title);
            RELAY_MERGE_CHECK[0].fetch_add(1, Ordering::Relaxed);
            RELAY_MERGE_CHECK[1].fetch_add(now.len() as u64, Ordering::Relaxed);
            if wide != old || held2[..] != held[..] || title2[..] != title[..] {
                RELAY_MERGE_CHECK[2].fetch_add(1, Ordering::Relaxed);
            }
            old
        }
        _ => merge_piece(now, held, title),
    }
}

/// [`merge_piece`] 64 bytes at a time. Where `now` and `held` agree on all
/// 64 bytes nothing is stored (the byte loop stores the same values back);
/// elsewhere each 16 bytes are merged with one compare and a select, and
/// `held` takes `now` whole: where they agreed it held `now`'s bytes
/// already, where they differ the byte loop puts `now`'s in. So `held` and
/// `title` end byte for byte as the byte loop leaves them.
#[cfg(target_arch = "x86_64")]
fn merge_piece_wide(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    use core::arch::x86_64::{
        __m128i, _mm_and_si128, _mm_andnot_si128, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_or_si128,
        _mm_setzero_si128, _mm_xor_si128,
        _mm_storeu_si128,
    };
    let n = now.len().min(held.len()).min(title.len());
    let (np, hp, tp) = (now.as_ptr(), held.as_mut_ptr(), title.as_mut_ptr());
    let mut base = 0;
    // SAFETY: every load and store is of 16 bytes at `base + 16 * p` with
    // `base + 64 <= n`, inside all three slices; unaligned forms. `now`,
    // `held` and `title` are separate slices (one shared, two unique
    // borrows). SSE2 is part of x86-64.
    let differs = unsafe {
        // Any bit set: a title byte the merge changed.
        let mut acc = _mm_setzero_si128();
        while base + 64 <= n {
            let a: [__m128i; 4] = core::array::from_fn(|p| _mm_loadu_si128(np.add(base + 16 * p).cast()));
            let h: [__m128i; 4] = core::array::from_fn(|p| _mm_loadu_si128(hp.add(base + 16 * p).cast::<__m128i>()));
            let eq: [__m128i; 4] = core::array::from_fn(|p| _mm_cmpeq_epi8(a[p], h[p]));
            let all = _mm_and_si128(_mm_and_si128(eq[0], eq[1]), _mm_and_si128(eq[2], eq[3]));
            if _mm_movemask_epi8(all) != 0xffff {
                for p in 0..4 {
                    let at = base + 16 * p;
                    let t = _mm_loadu_si128(tp.add(at).cast::<__m128i>());
                    let merged = _mm_or_si128(_mm_and_si128(eq[p], t), _mm_andnot_si128(eq[p], a[p]));
                    acc = _mm_or_si128(acc, _mm_xor_si128(merged, t));
                    _mm_storeu_si128(tp.add(at).cast::<__m128i>(), merged);
                    _mm_storeu_si128(hp.add(at).cast::<__m128i>(), a[p]);
                }
            }
            base += 64;
        }
        _mm_movemask_epi8(_mm_cmpeq_epi8(acc, _mm_setzero_si128())) != 0xffff
    };
    merge_piece(&now[base..n], &mut held[base..n], &mut title[base..n]) || differs
}

#[cfg(not(target_arch = "x86_64"))]
fn merge_piece_wide(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    merge_piece(now, held, title)
}

/// `[from, to)` without the ranges of `skip`, in order.
pub(crate) fn outside(from: usize, to: usize, mut skip: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    skip.sort_unstable();
    let mut out = Vec::new();
    let mut at = from;
    for (a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at, to));
    }
    out
}

/// The runs of 4-byte words of title memory (cut on its addresses;
/// `read` and `merged` are of the memory at `address`) that hold a byte in
/// which `merged` differs from `read`, as (offset, bytes) in order to
/// `put`. A shader stores words, so these are what the card wrote; every
/// other byte of `merged` is the title's as it was read.
fn word_runs(address: usize, read: &[u8], merged: &[u8], mut put: impl FnMut(usize, usize)) {
    let n = read.len().min(merged.len());
    let mut i = 0;
    while i < n {
        // Equal bytes are passed over, 32 at a time while they last.
        match first_difference(&read[i..n], &merged[i..n]) {
            Some(d) => i += d,
            None => break,
        }
        // From the word that holds this byte (or the stretch's first
        // byte) to the end of the last word in a row that holds one.
        let first = i - ((address + i) & 3).min(i);
        let mut end = first;
        while end < n {
            let word = (((address + end) | 3) + 1 - address).min(n);
            if read[end..word] == merged[end..word] {
                break;
            }
            end = word;
        }
        put(first, end - first);
        i = end;
    }
}

/// Whether the merges that write a stretch of title memory back
/// ([`Shadow::relay_merge`], [`Shadow::card_merge`],
/// [`Shadow::card_merge_relay`]) look, right before that write, for title
/// bytes it is about to put back to older values (`VICTORY_MERGE_RACE=1`;
/// off by default). Logging only: [`merge_race`].
fn merge_race_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MERGE_RACE").is_some_and(|v| v == "1"))
}

/// [`merge_race`]'s sums. Of frame `frame`, and in `total` since the
/// start: stretches written back, their bytes, title bytes put back to
/// older values, bytes the title and the card both changed, stretches with
/// either, the runs a write of the card's words alone makes
/// ([`word_runs`]) and their bytes. `said`: the frame's first stretches
/// with either. `quiet`: frames since the last line.
struct MergeRace {
    frame: u64,
    now: [u64; 7],
    said: Vec<String>,
    total: [u64; 7],
    quiet: u64,
}

static MERGE_RACE: Mutex<MergeRace> =
    Mutex::new(MergeRace { frame: 0, now: [0; 7], said: Vec::new(), total: [0; 7], quiet: 0 });

/// With [`merge_race_on`], right before a merge writes `merged` over title
/// memory at `address` (a stretch of the copy of the title buffer `copy`:
/// start and bytes): title memory is read once more and compared with
/// `read`, what the merge read of it before. A byte that changed in
/// between and that the write-back stores with its value as first read
/// (the card did not change it) is a title byte put back to an older
/// value; one the write-back stores with the card's byte is one both
/// changed. Only bytes the write-back stores are looked at. Summed per
/// frame; a line for every frame that has any, and one every 100 frames
/// whatever it holds, so that "none" is said, not assumed.
///
/// A lower bound: a title write that lands after this read (while the
/// write-back itself runs) is not seen, nor one that wrote a byte and then
/// its old value again. Costs one more read and two compares of every
/// stretch written back, on the thread that merges.
fn merge_race(read: Option<&[u8]>, copy: (u64, u64), address: usize, merged: &[u8], which: &'static str) {
    if !merge_race_on() {
        return;
    }
    let Some(read) = read else {
        return;
    };
    let n = read.len().min(merged.len());
    let (read, merged) = (&read[..n], &merged[..n]);
    let mut runs: Vec<(usize, usize)> = Vec::new();
    word_runs(address, read, merged, |off, len| runs.push((off, len)));
    let whole = [(0, n)];
    let looked: &[(usize, usize)] = &whole;
    let mut again = vec![0u8; n];
    let (mut put_back, mut both, mut first) = (0u64, 0u64, None);
    if crate::host::read_into(address as *const u8, &mut again) {
        for &(off, len) in looked {
            for i in off..off + len {
                if again[i] == read[i] || again[i] == merged[i] {
                    continue;
                }
                if merged[i] == read[i] {
                    put_back += 1;
                    first.get_or_insert(i);
                } else {
                    both += 1;
                }
            }
        }
    }
    let frame = crate::frame::current();
    let mut race = MERGE_RACE.lock().unwrap_or_else(|e| e.into_inner());
    if race.frame != frame {
        race.quiet += 1;
        if race.now[4] > 0 || race.quiet >= 100 {
            tracing::info!(
                frame = race.frame,
                stretches = race.now[0],
                stretch_bytes = race.now[1],
                put_back = race.now[2],
                both_changed = race.now[3],
                stretches_hit = race.now[4],
                word_runs = race.now[5],
                word_run_bytes = race.now[6],
                stretches_since_start = race.total[0],
                stretch_bytes_since_start = race.total[1],
                put_back_since_start = race.total[2],
                both_changed_since_start = race.total[3],
                stretches_hit_since_start = race.total[4],
                word_runs_since_start = race.total[5],
                word_run_bytes_since_start = race.total[6],
                first = ?race.said,
                "merge race: title bytes that changed between a merge's read of title memory and its write-back of what shaders wrote, in this frame (VICTORY_MERGE_RACE=1)"
            );
            race.quiet = 0;
        }
        race.frame = frame;
        race.now = [0; 7];
        race.said.clear();
    }
    let hit = u64::from(put_back + both > 0);
    let run_bytes: u64 = runs.iter().map(|r| r.1 as u64).sum();
    let add = [1, n as u64, put_back, both, hit, runs.len() as u64, run_bytes];
    for (i, v) in add.iter().enumerate() {
        race.now[i] += v;
        race.total[i] += v;
    }
    if hit > 0 && race.said.len() < 8 {
        race.said.push(format!(
            "{which}: copy {:#x}+{:#x} stretch {address:#x}+{n:#x}: {put_back} put back (first at {:#x}), {both} both changed",
            copy.0,
            copy.1,
            address + first.unwrap_or(0)
        ));
    }
}

#[cfg(test)]
mod relay_tests {
    use super::{Flights, changed_runs, merge_piece, merge_piece_wide, outside};

    /// The wide merge leaves `held` and `title` byte for byte as the byte
    /// loop does, and gives the same answer, for every length near the
    /// 16- and 64-byte steps, every start offset (unaligned slices), and
    /// card writes from none to all, with title writes on top.
    #[test]
    fn wide_merge_is_the_byte_loop() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for len in [0usize, 1, 15, 16, 17, 63, 64, 65, 127, 128, 129, 200, 4096 + 37] {
            for off in [0usize, 1, 7] {
                for card_rate in [0u64, 1, 8, 64, 256] {
                    for title_rate in [0u64, 4, 64] {
                        let held0: Vec<u8> = (0..len + off).map(|_| next() as u8).collect();
                        let now: Vec<u8> = held0
                            .iter()
                            .map(|&b| if next() % 256 < card_rate { b ^ (1 + next() as u8 % 255) } else { b })
                            .collect();
                        let title0: Vec<u8> =
                            held0.iter().map(|&b| if next() % 256 < title_rate { next() as u8 } else { b }).collect();
                        let (mut h1, mut t1) = (held0.clone(), title0.clone());
                        let (mut h2, mut t2) = (held0.clone(), title0.clone());
                        let a = merge_piece(&now[off..], &mut h1[off..], &mut t1[off..]);
                        let b = merge_piece_wide(&now[off..], &mut h2[off..], &mut t2[off..]);
                        assert_eq!(a, b, "answer {len} {off} {card_rate} {title_rate}");
                        assert_eq!(h1, h2, "held {len} {off} {card_rate} {title_rate}");
                        assert_eq!(t1, t2, "title {len} {off} {card_rate} {title_rate}");
                    }
                }
            }
        }
        // A card write that puts back the byte the title already holds is
        // no change to the title, as in the byte loop.
        let held = vec![1u8; 128];
        let mut now = held.clone();
        now[70] = 9;
        let mut title = held.clone();
        title[70] = 9;
        let (mut h, mut t) = (held.clone(), title.clone());
        assert!(!merge_piece_wide(&now, &mut h, &mut t));
        assert_eq!((h, t), (now.clone(), title));
    }

    /// Timing only (`--ignored --nocapture`): 48 MB merged by each, for card
    /// writes from none to every byte.
    #[test]
    #[ignore]
    fn wide_merge_timing() {
        // 48 MB at once (past the caches), and 48 MB as 768 merges of one
        // 64 KiB piece (in cache, as the relay's pieces are).
        for (len, reps) in [(48usize << 20, 1usize), (64 << 10, 768)] {
            let held0: Vec<u8> = (0..len).map(|i| (i * 31 + 7) as u8).collect();
            for (name, every) in [("none", 0usize), ("1 in 4096", 4096), ("1 in 64", 64), ("1 in 4", 4), ("all", 1)] {
                let mut now = held0.clone();
                if every > 0 {
                    for i in (0..len).step_by(every) {
                        now[i] ^= 0x5a;
                    }
                }
                let mut best = [f64::MAX; 2];
                for _ in 0..5 {
                    for (k, slot) in best.iter_mut().enumerate() {
                        let (mut h, mut t) = (held0.clone(), held0.clone());
                        let mut took = 0.0;
                        for _ in 0..reps {
                            h.copy_from_slice(&held0);
                            t.copy_from_slice(&held0);
                            let at = std::time::Instant::now();
                            let r = if k == 0 {
                                merge_piece(&now, &mut h, &mut t)
                            } else {
                                merge_piece_wide(&now, &mut h, &mut t)
                            };
                            took += at.elapsed().as_secs_f64() * 1e3;
                            std::hint::black_box((r, &h, &t));
                        }
                        *slot = slot.min(took);
                    }
                }
                println!(
                    "48 MB as {reps} x {} KiB, card wrote {name}: byte loop {:.2} ms, wide {:.2} ms",
                    len >> 10,
                    best[0],
                    best[1]
                );
            }
        }
    }

    /// A range two flights declared is free only when both are done, in
    /// either order; a submission that declares it many times counts once.
    #[test]
    fn a_range_stays_closed_until_every_flight_that_declared_it_is_done() {
        let (a, b) = ((0x1000, 0x2000), (0x1800, 0x3000));
        let mut flights = Flights::default();
        for _ in 0..3 {
            flights.declare(a, 7);
        }
        flights.declare(b, 7);
        flights.declare(a, 8);
        // Flight 7 lands: `a` is still flight 8's, `b` was only flight 7's.
        assert_eq!(flights.done(&[a, b]), vec![b]);
        // Declared again meanwhile by a third.
        flights.declare(a, 9);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        assert!(flights.0.is_empty());
        // The later flight first: the same.
        flights.declare(a, 1);
        flights.declare(a, 2);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        // A range never counted is free at once.
        assert_eq!(flights.done(&[b]), vec![b]);
    }

    /// The merge moves exactly the bytes the card changed, into title
    /// memory and into the reference, and stores nothing else.
    #[test]
    fn the_merge_stores_only_what_the_card_changed() {
        let held0: Vec<u8> = (0..200u32).map(|i| (i * 5 + 1) as u8).collect();
        let mut now = held0.clone();
        for at in [0usize, 3, 4, 5, 64, 199] {
            now[at] ^= 0x33;
        }
        // The title wrote other bytes meanwhile, and one the card wrote too.
        let mut title = held0.clone();
        for at in [1usize, 5, 100] {
            title[at] = 0xee;
        }
        let title0 = title.clone();
        let mut held = held0.clone();
        assert!(merge_piece(&now, &mut held, &mut title));
        for at in 0..200 {
            if now[at] != held0[at] {
                assert_eq!((title[at], held[at]), (now[at], now[at]), "the card's byte at {at}");
            } else {
                assert_eq!((title[at], held[at]), (title0[at], held0[at]), "untouched at {at}");
            }
        }
        // Again with nothing new: nothing changes and nothing is reported.
        let (title1, held1) = (title.clone(), held.clone());
        assert!(!merge_piece(&now, &mut held, &mut title));
        assert_eq!((title, held), (title1, held1));
    }

    #[test]
    fn ranges_are_cut_out() {
        assert_eq!(outside(10, 50, vec![]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(0, 10), (50, 60)]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(30, 35), (0, 12), (34, 40), (48, 99)]), vec![(12, 30), (40, 48)]);
        assert_eq!(outside(10, 50, vec![(0, 99)]), vec![]);
    }

    /// A model of a copy in the PC's memory under the relay: the card
    /// writes `copy` directly; `snap` is the snapshot; `title` is title
    /// memory. Flight A and flight B declare overlapping ranges and both
    /// are in the air; the title's CPU writes in between and its bytes are
    /// put in beside the flights' (`merge_under_writes`: into the copy and
    /// the snapshot); A lands while B is still writing; then B lands.
    #[test]
    fn two_flights_overlapping_ranges_and_a_cpu_write_in_between() {
        const N: usize = 64;
        let base: Vec<u8> = (0..N as u32).map(|i| i as u8).collect();
        let (mut copy, mut title) = (base.clone(), base.clone());
        // A declares [0, 40), B declares [24, 64): each byte's snapshot is
        // taken when the first range that holds it is declared.
        let (a, b) = ((0usize, 40usize), (24usize, 64usize));
        let mut snap = base.clone();
        // The card runs A: writes 4..12 and 30..34.
        for at in (4..12).chain(30..34) {
            copy[at] = 0xa0;
        }
        // The title's CPU writes 8..10 (over A's bytes), 20 and 50, after
        // A's refresh: the next submission's preparing finds them against
        // the snapshot and puts them in, into the copy and the snapshot.
        for at in [8usize, 9, 20, 50] {
            title[at] = 0x77;
        }
        for (at, n) in changed_runs(&title, &snap) {
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // The card starts B: it has written 32..36 so far, over A's 32..34.
        for at in 32..36 {
            copy[at] = 0xb0;
        }
        // A lands (B still on the card): its range is merged. The copy is
        // read once and not written.
        let seen = copy.clone();
        {
            let mut t = title[a.0..a.1].to_vec();
            assert!(merge_piece(&seen[a.0..a.1], &mut snap[a.0..a.1], &mut t));
            title[a.0..a.1].copy_from_slice(&t);
        }
        assert_eq!(copy, seen, "the merge stores nothing into the copy");
        // A's bytes are in title memory, except where the title wrote
        // after A's shaders did (8, 9: the title's); B's first bytes came
        // along; nothing of B's range beyond A's was touched.
        for at in (4..8).chain(10..12).chain(30..32) {
            assert_eq!(title[at], 0xa0, "A's byte at {at}");
        }
        assert_eq!((title[8], title[9], title[20], title[50]), (0x77, 0x77, 0x77, 0x77));
        for at in 32..36 {
            assert_eq!(title[at], 0xb0, "B's byte so far at {at}");
        }
        // The card finishes B: 36..44.
        for at in 36..44 {
            copy[at] = 0xb1;
        }
        // The title's CPU writes 40 after B's shader did: found against
        // the snapshot at the next preparing, which is before B lands.
        title[40] = 0x55;
        for (at, n) in changed_runs(&title[b.0..b.1], &snap[b.0..b.1]) {
            let at = at + b.0;
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // B lands.
        let seen = copy.clone();
        {
            let mut t = title[b.0..b.1].to_vec();
            assert!(merge_piece(&seen[b.0..b.1], &mut snap[b.0..b.1], &mut t));
            title[b.0..b.1].copy_from_slice(&t);
        }
        // B's results are there, never replaced by A's older ones.
        for at in 32..36 {
            assert_eq!(title[at], 0xb0);
        }
        for at in (36..40).chain(41..44) {
            assert_eq!(title[at], 0xb1, "B's byte at {at}");
        }
        assert_eq!(title[40], 0x55, "the title wrote it last");
        // In the declared ranges the copy, the snapshot and title memory
        // now agree byte for byte: nothing is left to hand back, and
        // nothing was lost.
        assert_eq!(copy[a.0..b.1], title[a.0..b.1]);
        assert_eq!(snap[a.0..b.1], title[a.0..b.1]);
        // A third merge finds nothing.
        let mut t = title.clone();
        assert!(!merge_piece(&copy, &mut snap, &mut t));
    }

    /// A model of a copy in the card's memory under the relay: `card` is
    /// the card's side, `cpu` the CPU's side, `title` title memory. The
    /// title's changed bytes go into the CPU's side at once and up to the
    /// card with a later send; pieces fetched before that send must not
    /// take the card's older bytes there for something the card wrote.
    #[test]
    fn title_bytes_not_yet_on_the_card_are_not_taken_for_shader_writes() {
        const N: usize = 48;
        let base: Vec<u8> = (0..N as u32).map(|i| (i + 100) as u8).collect();
        let (mut card, mut cpu, mut title) = (base.clone(), base.clone(), base.clone());
        // Flight A's shaders write 10..14 on the card.
        for at in 10..14 {
            card[at] = 0xa0;
        }
        // The title's CPU writes 12 (over A's) and 30; the preparing of
        // the next submission puts both into the CPU's side and notes them
        // to go up (send 5). They are not on the card yet.
        title[12] = 0x77;
        title[30] = 0x78;
        let mut noted = Vec::new();
        for (at, n) in changed_runs(&title, &cpu) {
            cpu[at..at + n].copy_from_slice(&title[at..at + n]);
            noted.push((at, at + n, 5u64));
        }
        // A's pieces are fetched after send 4, before send 5: the fetch
        // holds A's bytes and the card's old bytes at 12 and 30.
        let fetched = card.clone();
        let fetched_after = 4u64;
        // Send 5 goes up behind it.
        for &(a, b, _) in &noted {
            card[a..b].copy_from_slice(&cpu[a..b]);
        }
        // The merge leaves out what went up after the fetch.
        let skip: Vec<(usize, usize)> = noted.iter().filter(|s| s.2 > fetched_after).map(|s| (s.0, s.1)).collect();
        let mut changed = false;
        for (a, b) in outside(0, N, skip) {
            let mut t = title[a..b].to_vec();
            changed |= merge_piece(&fetched[a..b], &mut cpu[a..b], &mut t);
            title[a..b].copy_from_slice(&t);
        }
        assert!(changed);
        // A's bytes arrived; the title's two writes stand, in title memory
        // and on both sides of the copy.
        for at in [10usize, 11, 13] {
            assert_eq!((title[at], cpu[at]), (0xa0, 0xa0));
        }
        assert_eq!((title[12], cpu[12], card[12]), (0x77, 0x77, 0x77));
        assert_eq!((title[30], cpu[30], card[30]), (0x78, 0x78, 0x78));
        assert_eq!(card, cpu);
        assert_eq!(card, title);
        // Without the leaving out, the card's old byte at 30 would have
        // been taken for a shader write and put over the title's.
        let mut wrong_title = title.clone();
        let mut wrong_cpu = cpu.clone();
        merge_piece(&fetched, &mut wrong_cpu, &mut wrong_title);
        assert_eq!(wrong_title[30], base[30]);
    }
}

/// Snapshot memory kept for reuse (already touched, so no page faults).
static POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// An empty buffer with room for `n` bytes, from the pool if it has one
/// of about that size: a small copy's snapshot took the 174 MB buffer kept
/// for the big heap's, which then got another, until eight of them were
/// reserved (1.4 GB in run 24).
fn pooled(n: usize) -> Vec<u8> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let most = n.saturating_mul(4).max(1 << 20);
    let fit = pool
        .iter()
        .enumerate()
        .filter(|(_, v)| v.capacity() >= n && v.capacity() <= most)
        .min_by_key(|(_, v)| v.capacity())
        .map(|(i, _)| i);
    let mut v = match fit {
        Some(i) => pool.swap_remove(i),
        None => Vec::with_capacity(n),
    };
    v.clear();
    v
}

/// Returns a snapshot buffer to the pool: at most 8 kept, the largest, and
/// of those the largest one and the next ones up to `KEPT` bytes in all.
fn give_back(v: Vec<u8>) {
    const KEPT: usize = 512 << 20;
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.push(v);
    pool.sort_by_key(|v| std::cmp::Reverse(v.capacity()));
    pool.truncate(8);
    let (mut seen, mut total) = (0, 0usize);
    pool.retain(|v| {
        seen += 1;
        total = total.saturating_add(v.capacity());
        seen == 1 || total <= KEPT
    });
}

const NOT_WATCHED: u8 = 2;

/// [`Shadow::update_free`]'s counter (fps41 round 8): refreshes that copied
/// nothing are also looked at for being known unchanged before asking
/// (`VICTORY_REFRESH_COUNT=1`; off by default: the look takes the
/// journal's and the guards' locks once more a refresh).
#[cfg(feature = "diagnostics")]
fn refresh_count() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_COUNT").is_some_and(|v| v == "1"))
}

// Fixed-size equality compiles to two SIMD comparisons on Windows x64.
// Only the first or last unequal chunk needs a byte-wise search.
const DIFF_CHUNK: usize = 32;

/// Where `a` and `b` first differ within their common length.
fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    let (offset, a, b) = match a_chunks.iter().zip(b_chunks).position(|(x, y)| x != y) {
        Some(i) => (i * DIFF_CHUNK, &a_chunks[i][..], &b_chunks[i][..]),
        None => (len - a_tail.len(), a_tail, b_tail),
    };
    a.iter().zip(b).position(|(x, y)| x != y).map(|i| offset + i)
}

/// Where `a` and `b` last differ within their common length.
fn last_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    if let Some(i) = a_tail.iter().zip(b_tail).rposition(|(x, y)| x != y) {
        return Some(len - a_tail.len() + i);
    }
    let chunk = a_chunks.iter().zip(b_chunks).rposition(|(x, y)| x != y)?;
    a_chunks[chunk]
        .iter()
        .zip(&b_chunks[chunk])
        .rposition(|(x, y)| x != y)
        .map(|i| chunk * DIFF_CHUNK + i)
}

#[cfg(test)]
mod difference_tests {
    use super::{first_difference, last_difference};

    /// The chunk searches agree with a byte-wise scan across chunk boundaries.
    #[test]
    fn differences_are_found_as_byte_by_byte() {
        let base: Vec<u8> = (0..98u32).map(|i| (i * 7 + 3) as u8).collect();
        for len in [0, 1, 31, 32, 33, 63, 64, 65, 97] {
            let a = &base[1..1 + len];
            let same = a.to_vec();
            assert_eq!(first_difference(&same, a), None);
            assert_eq!(last_difference(&same, a), None);
            for at in 0..len {
                for other in at..len {
                    let mut b = a.to_vec();
                    b[at] ^= 0x80;
                    b[other] ^= 0x01;
                    let first = a.iter().zip(&b).position(|(x, y)| x != y);
                    let last = a.iter().zip(&b).rposition(|(x, y)| x != y);
                    assert_eq!(first_difference(a, &b), first, "{len} {at} {other}");
                    assert_eq!(last_difference(a, &b), last, "{len} {at} {other}");
                }
            }
        }
    }

    #[test]
    fn differences_ignore_bytes_past_the_shorter_slice() {
        let a = [0; 65];
        let mut b = [0; 67];
        b[65] = 1;
        assert_eq!(first_difference(&a, &b), None);
        assert_eq!(last_difference(&b, &a), None);
        b[32] = 1;
        b[64] = 1;
        assert_eq!(first_difference(&b, &a), Some(32));
        assert_eq!(last_difference(&a, &b), Some(64));
    }
}

/// The unit shader writes are looked for and put back in.
const PIECE: usize = 64 << 10;

/// Copies `len` bytes, on several threads if they are many: a snapshot of
/// the world's big heap is 100-170 MB per submission, 2-4 GB a frame, and
/// one thread copies some 8 GB/s.
///
/// # Safety
/// Both ranges are valid for `len` bytes and do not overlap.
unsafe fn copy_wide(src: *const u8, dst: *mut u8, len: usize) {
    const PER_THREAD: usize = 16 << 20;
    let threads = (len / PER_THREAD).clamp(1, 6);
    if threads == 1 {
        // SAFETY: the caller's.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
        return;
    }
    let (src, dst, each) = (src as usize, dst as usize, len.div_ceil(threads));
    std::thread::scope(|s| {
        for i in 0..threads {
            let at = (i * each).min(len);
            let n = each.min(len - at);
            s.spawn(move || {
                // SAFETY: a part of the caller's ranges.
                unsafe { std::ptr::copy_nonoverlapping((src + at) as *const u8, (dst + at) as *mut u8, n) };
            });
        }
    });
}

/// Whether the snapshots of a submission's shader-written ranges, and the
/// compare that finds what the shaders wrote, run on several threads
/// across ranges (`VICTORY_WIDE_BACK=1`; off by default).
///
/// Both ran range by range on the submitting thread, a range on several
/// threads only if it was 16 MiB or more. The ranges left on the CPU's side
/// since the big buffers went to the card are small and many: in run 86,
/// 7,024 declared ranges a frame, 375 MB of them compared after the card
/// ran in 563 pieces of work, none of 16 MiB: 51 ms a frame of snapshots
/// and 35 ms of comparing, one thread, bound by one core's memory speed.
///
/// With the switch a submission's snapshots are noted as it is prepared
/// and taken together when its refreshes are done, just before it goes to
/// the card ([`take_snapshots`]), and the compares of everything declared
/// run together after the card ([`find_all`]), both cut into pieces of
/// work of about 1 MiB for a few threads that are kept ([`wide`]). The
/// bytes taken and the bytes compared are the same ones: a range's bytes
/// cannot change between the moment it is declared and the end of the
/// preparing (a declared range is left alone by every refresh, the title's
/// own copies write title memory and not the copy, and the card runs the
/// lists only afterwards).
pub(crate) fn wide_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default; `VICTORY_WIDE_BACK=0` turns it off.
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_BACK").is_none_or(|v| v != "0"))
}

type Job = Box<dyn FnOnce() + Send>;

/// Threads kept for [`wide`]: what they are to do, and the word that there
/// is something.
struct Workers {
    jobs: Mutex<std::collections::VecDeque<Job>>,
    more: std::sync::Condvar,
}

fn workers() -> &'static Workers {
    static WORKERS: std::sync::OnceLock<Workers> = std::sync::OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let workers = WORKERS.get_or_init(|| Workers {
        jobs: Mutex::new(std::collections::VecDeque::new()),
        more: std::sync::Condvar::new(),
    });
    STARTED.call_once(|| {
        let n = std::thread::available_parallelism().map_or(4, |n| n.get() / 4).clamp(2, 6);
        for i in 0..n {
            let _ = std::thread::Builder::new().name(format!("victory-wide-{i}")).spawn(move || {
                let workers = WORKERS.get().expect("made above");
                loop {
                    let job = {
                        let mut jobs = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(job) = jobs.pop_front() {
                                break job;
                            }
                            jobs = workers.more.wait(jobs).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    job();
                }
            });
        }
    });
    workers
}

/// Runs `jobs` on the kept threads and on this one, and returns when all
/// of them are done. The jobs copy and compare memory; they do not panic.
fn wide(jobs: Vec<Job>) {
    if jobs.len() < 2 {
        for job in jobs {
            job();
        }
        return;
    }
    let workers = workers();
    let left = Arc::new((Mutex::new(jobs.len()), std::sync::Condvar::new()));
    {
        let mut queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        for job in jobs {
            let left = left.clone();
            queue.push_back(Box::new(move || {
                job();
                let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
                *n -= 1;
                if *n == 0 {
                    left.1.notify_all();
                }
            }));
        }
    }
    workers.more.notify_all();
    loop {
        let job = workers.jobs.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
        match job {
            Some(job) => job(),
            None => break,
        }
    }
    let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
    while *n > 0 {
        n = left.1.wait(n).unwrap_or_else(|e| e.into_inner());
    }
}

/// [`wide`], for the host's own work on host copies (a submission's
/// refreshes, the merge of what shaders wrote to card copies).
pub(crate) fn wide_run(jobs: Vec<Box<dyn FnOnce() + Send>>) {
    wide(jobs);
}

/// About this many bytes to a piece of work for [`wide`].
const WIDE_JOB: usize = 1 << 20;

/// With [`wide_back`]: the snapshots noted while a submission is prepared
/// (from, to, bytes), taken by [`take_snapshots`].
static SNAPS: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());

/// With [`wide_back`], when a submission's refreshes are done and before
/// its lists go to the card: takes the snapshots [`Shadow::writing`] noted.
/// Nothing to do without the switch.
pub(crate) fn take_snapshots() {
    let snaps = std::mem::take(&mut *SNAPS.lock().unwrap_or_else(|e| e.into_inner()));
    if snaps.is_empty() {
        return;
    }
    wide(copy_jobs(snaps));
}

/// `copies` (from, to, bytes) as pieces of work of about [`WIDE_JOB`]
/// bytes each: long ones cut, short ones together.
fn copy_jobs(copies: Vec<(usize, usize, usize)>) -> Vec<Job> {
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<(usize, usize, usize)> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<(usize, usize, usize)>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if !group.is_empty() {
            jobs.push(Box::new(move || {
                for (src, dst, len) in group {
                    // SAFETY: the caller's ranges: a host copy's mapping and
                    // its snapshot, which do not overlap.
                    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
                }
            }));
        }
    };
    for (src, dst, len) in copies {
        let mut at = 0;
        while at < len {
            let n = (WIDE_JOB - bytes).min(len - at);
            group.push((src + at, dst + at, n));
            at += n;
            bytes += n;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    jobs
}

/// With [`wide_back`]: for each of `work` (a copy not in the card's memory
/// and a range `[address, end)` its shaders may have written, declared and
/// not yet done), the 64 KiB pieces that differ from the snapshot, as
/// [`Shadow::copy_back_with`] takes them; found on several threads.
pub(crate) fn find_all(work: &[(Arc<Shadow>, usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    let scans = work
        .iter()
        .map(|(shadow, address, end)| {
            let (from, to) = shadow.inside(*address, end.saturating_sub(*address));
            // The snapshot's memory stays until the range is done with
            // (`copy_back_done`), which comes after this.
            match shadow.before.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                Some(before) => (shadow.data as usize, before.as_ptr() as usize, shadow.start as usize, from, to),
                None => (0, 0, 0, 0, 0),
            }
        })
        .collect();
    find_pieces(scans)
}

/// For each of `scans` (where a copy's bytes are, where its snapshot's
/// are, the title address the copy starts at, offsets from and to): the
/// 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
/// [`Shadow::differing`] cuts them) of `[from, to)` whose bytes differ, as
/// (offset, bytes) in order. On several threads ([`wide`]), in pieces of
/// work of about [`WIDE_JOB`] bytes that hold whole pieces.
fn find_pieces(scans: Vec<(usize, usize, usize, usize, usize)>) -> Vec<Vec<(usize, usize)>> {
    // What a job finds: (which scan, its place among that scan's jobs, the
    // pieces).
    type Found = Vec<(usize, usize, Vec<(usize, usize)>)>;
    // A job's part of a scan: the scan, then which and place.
    type Part = (usize, usize, usize, usize, usize, usize, usize);
    let found: Arc<Mutex<Found>> = Arc::default();
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<Part> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<Part>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if group.is_empty() {
            return;
        }
        let found = found.clone();
        jobs.push(Box::new(move || {
            let mut mine: Found = Vec::with_capacity(group.len());
            for (data, before, start, from, to, which, place) in group {
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    // SAFETY: inside the copy's mapping and its snapshot
                    // (which holds the copy's bytes at the copy's offsets);
                    // nothing writes either while a submission's results
                    // are compared.
                    let (now, old) = unsafe {
                        (
                            std::slice::from_raw_parts((data + at) as *const u8, n),
                            std::slice::from_raw_parts((before + at) as *const u8, n),
                        )
                    };
                    if now != old {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                mine.push((which, place, pieces));
            }
            found.lock().unwrap_or_else(|e| e.into_inner()).extend(mine);
        }));
    };
    let count = scans.len();
    for (which, (data, before, start, from, to)) in scans.into_iter().enumerate() {
        let (mut at, mut place) = (from, 0);
        while at < to {
            // Cut where pieces end, so that every job sees whole pieces.
            let room = (WIDE_JOB - bytes).max(PIECE);
            let mut next = (at + room).min(to);
            if next < to {
                next -= (start + next) % PIECE;
                if next <= at {
                    next = (at + PIECE - (start + at) % PIECE).min(to);
                }
            }
            group.push((data, before, start, at, next, which, place));
            bytes += next - at;
            place += 1;
            at = next;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    wide(jobs);
    let mut found = std::mem::take(&mut *found.lock().unwrap_or_else(|e| e.into_inner()));
    found.sort_unstable_by_key(|f| (f.0, f.1));
    let mut out = vec![Vec::new(); count];
    for (which, _, pieces) in found {
        out[which].extend(pieces);
    }
    out
}

/// Since the last frame-rate line, of the shader-written ranges looked for
/// on the CPU (copies not in the card's memory): bytes snapshotted in
/// windows outside buffers and in title buffers' copies; bytes compared in
/// windows, in buffers' copies, and of those in copies of 1 MiB or more;
/// ranges compared in windows and in buffers' copies.
static BACK_CLASS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// For the frame-rate line: where the CPU's search for shader writes goes
/// (per frame). A copy of a title buffer can go to the card's memory,
/// where the card does the search (`VICTORY_CARD_BUFFERS_MIN_MB`); a
/// window outside buffers cannot as the code stands.
pub(crate) fn back_line(frames: f64) {
    let c: Vec<f64> = BACK_CLASS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if c.iter().all(|&v| v == 0.0) {
        return;
    }
    let mb = |v: f64| v / (1 << 20) as f64;
    tracing::info!(
        "shader writes looked for on the CPU per frame: {:.1} MB compared in {:.0} ranges of windows outside buffers ({:.1} MB \
         snapshotted), {:.1} MB in {:.0} ranges of title buffers' copies ({:.1} MB snapshotted), of them {:.1} MB in copies \
         of 1 MiB or more (VICTORY_CARD_BUFFERS_MIN_MB=1 would have the card look there)",
        mb(c[2]),
        c[5],
        mb(c[0]),
        mb(c[3]),
        c[6],
        mb(c[1]),
        mb(c[4]),
    );
}

#[cfg(test)]
mod wide_tests {
    use super::{Job, PIECE, WIDE_JOB, copy_jobs, find_pieces, wide};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Every job runs once, however many there are, and `wide` returns
    /// only when all have.
    #[test]
    fn all_jobs_run_before_wide_returns() {
        for n in [0usize, 1, 2, 7, 300] {
            let ran = Arc::new(AtomicUsize::new(0));
            let jobs: Vec<Job> = (0..n)
                .map(|i| {
                    let ran = ran.clone();
                    Box::new(move || {
                        ran.fetch_add(i + 1, Ordering::Relaxed);
                    }) as Job
                })
                .collect();
            wide(jobs);
            assert_eq!(ran.load(Ordering::Relaxed), n * (n + 1) / 2, "{n} jobs");
        }
    }

    /// Copies cut into jobs copy every byte once: long ones, short ones
    /// and empty ones.
    #[test]
    fn copies_cut_into_jobs_copy_the_same_bytes() {
        let len = 3 * WIDE_JOB + 12345;
        let src: Vec<u8> = (0..len).map(|i| (i * 31 + i / 977) as u8).collect();
        let mut dst = vec![0u8; len];
        let (s, d) = (src.as_ptr() as usize, dst.as_mut_ptr() as usize);
        // Ranges of the buffer, each to the same offsets of the other.
        let cuts = [0, 1, 1, 4096, 70_000, WIDE_JOB + 3, 2 * WIDE_JOB + 3, 2 * WIDE_JOB + 9, len];
        let copies: Vec<(usize, usize, usize)> = cuts.windows(2).map(|w| (s + w[0], d + w[0], w[1] - w[0])).collect();
        let jobs = copy_jobs(copies);
        assert!(jobs.len() >= 3);
        wide(jobs);
        assert!(src == dst);
    }

    /// The pieces found on several threads are the ones a walk piece by
    /// piece finds, for copies that start anywhere in a 64 KiB piece of
    /// title memory and ranges that start and end anywhere.
    #[test]
    fn pieces_found_wide_are_those_found_one_by_one() {
        let len = 5 * WIDE_JOB / 2 + 777;
        let old: Vec<u8> = (0..len).map(|i| (i * 7 + i / 513) as u8).collect();
        let mut now = old.clone();
        // Changes: single bytes at piece edges, a run across two pieces,
        // the last byte, and nothing in between.
        for at in [0usize, 1, PIECE - 1, PIECE, 3 * PIECE + 5, WIDE_JOB - 1, WIDE_JOB, WIDE_JOB + PIECE / 2, 2 * WIDE_JOB + 9, len - 1] {
            now[at] ^= 0x5a;
        }
        for byte in &mut now[9 * PIECE - 40..9 * PIECE + 40] {
            *byte ^= 0x01;
        }
        let (data, before) = (now.as_ptr() as usize, old.as_ptr() as usize);
        let mut scans = Vec::new();
        let mut wanted = Vec::new();
        for start in [0usize, 4096, PIECE - 16, 0xd_b790_df00] {
            for (from, to) in [(0, len), (0, 1), (1, 2), (PIECE - 1, PIECE + 1), (3 * PIECE, 3 * PIECE), (12345, len - 1), (WIDE_JOB - 3, 2 * WIDE_JOB + 10)] {
                scans.push((data, before, start, from, to));
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    if now[at..at + n] != old[at..at + n] {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                wanted.push(pieces);
            }
        }
        // A scan of nothing (a range whose snapshot is gone).
        scans.push((0, 0, 0, 0, 0));
        wanted.push(Vec::new());
        assert_eq!(find_pieces(scans), wanted);
    }
}

/// What [`Shadow::copy_back`] does with a piece that differs from the
/// snapshot: `host` is the copy's bytes there, `old` the snapshot's. From
/// the first byte that differs to the last, title memory is read into
/// `title` (scratch, sized to that stretch) by `read` (the stretch's offset
/// in the piece, where to), the GPU's bytes are put in and `host` takes the
/// result. The stretch's offset in the piece and its length if that changed
/// title memory; none if nothing differs or title memory is not there.
/// `runs` takes the runs of the stretch (offsets into `title`, lengths)
/// whose bytes are the GPU's and differ from the title's as read: only
/// those are to be written, so a title write that lands between the read
/// and the write elsewhere in the stretch stays (upstream VIctory #2009).
/// `mask` is scratch.
fn back_piece(
    host: &mut [u8],
    old: &[u8],
    title: &mut Vec<u8>,
    mask: &mut Vec<u8>,
    runs: &mut Vec<(usize, usize)>,
    read: impl FnOnce(usize, &mut [u8]) -> bool,
) -> Option<(usize, usize)> {
    runs.clear();
    // From the first byte that differs to the last: title memory is read
    // and written there only (a shader that sets a few words of a piece
    // cost a read, a walk and a write of all 64 KiB of it).
    let first = first_difference(host, old)?;
    let last = last_difference(host, old).unwrap_or(first);
    let n = last + 1 - first;
    let (host, old) = (&mut host[first..=last], &old[first..=last]);
    title.clear();
    title.resize(n, 0);
    if !read(first, title) {
        return None;
    }
    // Title memory with the GPU's bytes put in; the copy takes the title's
    // bytes in turn.
    // Without a branch, so the loop runs many bytes at a time: the GPU's
    // byte where the copy's byte is not what it was before the submission
    // and the title left its byte as it was, else the title's. (With the
    // two searches above this was 44 ms a frame for 970 pieces.)
    // Where the shader and the title both changed a byte while the GPU ran,
    // the title's stays: the shader computed its byte from the copy's older
    // data (one cleared a bit of a record the title had already replaced,
    // and copying it back broke the title's object: an access violation
    // through 0xffffffff00000000; PalmVIDev e0b70476, VIctory f39c6c2).
    mask.clear();
    mask.resize(n, 0);
    let mut differs = 0u8;
    for (((t, h), o), m) in title.iter_mut().zip(host.iter_mut()).zip(old).zip(mask.iter_mut()) {
        let gpu = if (*h != *o) & (*t == *o) { 0xffu8 } else { 0 };
        let merged = (*t & !gpu) | (*h & gpu);
        *m = merged ^ *t;
        differs |= *m;
        *t = merged;
        *h = merged;
    }
    if differs == 0 {
        return None;
    }
    let mut i = 0;
    while i < n {
        while i < n && mask[i] == 0 {
            i += 1;
        }
        let start = i;
        while i < n && mask[i] != 0 {
            i += 1;
        }
        if i > start {
            runs.push((start, i - start));
        }
    }
    Some((first, n))
}

/// Since the last frame-rate line, of [`Shadow::merge_under_writes`]: pages
/// compared, changed runs put in, and their bytes.
static MERGED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Why [`Shadow::merge_under_writes`] gave up (the flights are then
/// settled whole, 64 to 94 ms each in run 282), since they were last
/// taken: the copy's memory is not watched; the write tracking had no
/// answer for the range; more changed runs than `VICTORY_MERGE_RUNS`
/// leaves; a copy in PC memory without its snapshot.
static MERGE_GAVE_UP: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`MERGE_GAVE_UP`], taken.
pub(crate) fn merge_gave_up() -> [u64; 4] {
    [0, 1, 2, 3].map(|i| MERGE_GAVE_UP[i].swap(0, Ordering::Relaxed))
}

/// [`MERGED`], taken.
/// The pages [`Shadow::merge_under_writes`] has compared since the last frame-rate line, as the count stands
/// now: for the look's count of pages by copy (`crate::host::stale_under_flights`).
pub(crate) fn merged_pages_now() -> u64 {
    MERGED[0].load(Ordering::Relaxed)
}

pub(crate) fn merged_stats() -> [u64; 3] {
    [0, 1, 2].map(|i| MERGED[i].swap(0, Ordering::Relaxed))
}

/// Since the last frame-rate line, with `VICTORY_MERGE_PIECES`: pages of [`Shadow::merge_under_writes`] done by
/// their written 4 KiB pages alone, and those 4 KiB pages (the others were done whole). Each stretch of them read
/// counts in [`MERGED`]'s first figure as a page does.
static MERGE_PIECES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// [`MERGE_PIECES`], taken.
pub(crate) fn merge_pieces_stats() -> [u64; 2] {
    [0, 1].map(|i| MERGE_PIECES[i].swap(0, Ordering::Relaxed))
}

/// The stretches of set bits of `mask` (bit k: the k-th 4 KiB page of a 64 KiB page), each as its first page and
/// the one past its last, and how many there are: 4 KiB pages next to one another are looked at as one stretch.
fn piece_runs(mask: u16) -> ([(usize, usize); 8], usize) {
    let mut runs = [(0, 0); 8];
    let (mut count, mut k) = (0, 0);
    while k < 16 {
        if mask & (1 << k) == 0 {
            k += 1;
            continue;
        }
        let first = k;
        while k < 16 && mask & (1 << k) != 0 {
            k += 1;
        }
        runs[count] = (first, k);
        count += 1;
    }
    (runs, count)
}

/// With `VICTORY_MERGE_PIECES=check`: pages of [`Shadow::merge_under_writes`] the journal named 4 KiB pages for,
/// looked at whole all the same (since the last frame-rate line); and since the start, the 4 KiB pages outside the
/// ones named in which those looks found bytes changed: those the kernel does not hold as written since its last
/// asking (the switch would have left their bytes behind), those it does (written after the look's asking: the next
/// asking's to find), and those it cannot say of.
static MERGE_CHECK: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`MERGE_CHECK`]: the pages since the last line, taken, and the three counts since the start.
pub(crate) fn merge_check_stats() -> [u64; 4] {
    [
        MERGE_CHECK[0].swap(0, Ordering::Relaxed),
        MERGE_CHECK[1].load(Ordering::Relaxed),
        MERGE_CHECK[2].load(Ordering::Relaxed),
        MERGE_CHECK[3].load(Ordering::Relaxed),
    ]
}

/// `VICTORY_MERGE_PIECES=check`: `changed` (offset from `lo`, length) are the runs of bytes a whole look at the 64
/// KiB page numbered `page` found changed, and `mask` the 4 KiB pages the journal named as holding everything
/// written since the copy took the page at asking `taken`. Bytes changed in another 4 KiB page were written after
/// the look's own asking if the kernel holds that page as written now ([`crate::watch::written_since`]): the next
/// asking finds them. Otherwise the journal's rule missed a write, which with `=1` would stay out of the copy:
/// counted, and the first few said.
fn check_named(page: usize, lo: usize, changed: &[(usize, usize)], mask: u16, taken: u64) {
    const KERNEL_PAGE: usize = 4096;
    for &(r, m) in changed {
        let (from, to) = (lo + r, lo + r + m);
        for piece in (from - page * PAGE) / KERNEL_PAGE..=(to - 1 - page * PAGE) / KERNEL_PAGE {
            if mask & (1 << piece) != 0 {
                continue;
            }
            let at = page * PAGE + piece * KERNEL_PAGE;
            let since = crate::watch::written_since(at);
            if since == Some(true) {
                MERGE_CHECK[2].fetch_add(1, Ordering::Relaxed);
                continue;
            }
            let n = MERGE_CHECK[if since.is_some() { 1 } else { 3 }].fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                tracing::warn!(
                    "VICTORY_MERGE_PIECES=check: title bytes changed outside the 4 KiB pages the journal named: a run of {m} \
                     bytes at {from:#x} reaches the 4 KiB page at {at:#x} of the page at {:#x}; named {mask:#06x}; the copy \
                     took the page at asking {taken}; the kernel {} ({n} such so far)",
                    page * PAGE,
                    if since.is_some() {
                        "does not hold it as written since its last asking: a write the switch would leave behind"
                    } else {
                        "cannot say (not write-watched)"
                    }
                );
            }
        }
    }
}

/// `runs` (in order) with those a gap of `gap` bytes or fewer apart made
/// one run, the gap's bytes included.
fn joined_over(runs: Vec<(usize, usize)>, gap: usize) -> Vec<(usize, usize)> {
    if gap == 0 || runs.len() < 2 {
        return runs;
    }
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
    for (at, n) in runs {
        match out.last_mut() {
            Some(last) if at - (last.0 + last.1) <= gap => last.1 = at + n - last.0,
            _ => out.push((at, n)),
        }
    }
    out
}

/// The gap, in bytes, over which the title bytes put into a copy in the
/// card's memory under flights' shader writes are joined into one run
/// (`VICTORY_MERGE_GAP`, 0 to 64; 0 by default: only the bytes the title
/// changed go up, as before).
///
/// Run 219: the title rewrites some hundred pages of its big buffer a
/// frame while flights that may write that buffer are in the air, and
/// byte by byte the new content differs from the old in 38,000 runs a
/// frame (equal bytes in between, mostly zeros), far over the 512 runs a
/// submission may send, so the flights were settled twice a frame, 50 ms
/// of the submitting thread. Joined over small gaps the same pages are a
/// few runs.
///
/// What it gives up: a gap byte is equal in title memory and on the CPU
/// side of the copy, and goes up with its run. If a flight in the air
/// wrote exactly that byte on the card (a shader store within `gap` bytes
/// between two bytes the title changed in the same frame), the store is
/// overwritten with the old value, and no compare finds it. Exact (0) is
/// the default for that reason.
fn merge_gap() -> usize {
    static GAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *GAP.get_or_init(|| std::env::var("VICTORY_MERGE_GAP").ok().and_then(|v| v.trim().parse::<usize>().ok()).map_or(0, |n| n.min(64)))
}

/// Whether a refresh of a copy in the card's memory stores and sends on
/// only the bytes that differ from the copy's CPU side
/// (`VICTORY_COPY_CHANGED=1`; `alt`: twenty seconds with, twenty without,
/// in turn, each change said in the log). Off by default.
///
/// Why: the write watch and the guards say which pages the title wrote
/// to, 4 KiB or 64 KiB at a time, not which bytes changed. A refresh
/// copied every such page into the copy's CPU side and noted all of it
/// for the card: about 78 MB a frame crossed to the card and their 64 KiB
/// pieces were hashed again there (the layer's "sync" lists, 13 to 20 ms
/// of the card a frame), for pages of which the title had changed a few
/// bytes, or had written the same bytes again. The CPU side holds what
/// the card's side holds outside the ranges shaders are writing (which a
/// refresh leaves alone), so bytes that are equal there need not go.
fn copy_changed() -> bool {
    /// 0 off, 1 on, 2 in turn.
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| match std::env::var("VICTORY_COPY_CHANGED").as_deref() {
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
            if LAST.swap(u8::from(on), Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "copies in the card's memory are refreshed by what differs from now (VICTORY_COPY_CHANGED=alt): {}",
                    if on { "ON" } else { "off, as usual" }
                );
            }
            on
        }
    }
}

/// Since the start, with [`copy_changed`]: bytes of title memory read,
/// bytes that went on, their stretches, and the refreshes.
static COPY_CHANGED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The chunk a refresh by what differs compares at a time
/// ([`changed_chunks`]): whole chunks go on, so that the compare is the
/// machine's compare of two blocks and a refresh makes a few stretches,
/// not forty (run 254: found byte by byte, the stretches cost the
/// submitting thread more than the card gained). A chunk holds at most
/// this many equal bytes beside a changed one: four times the gap the
/// merges under flights join by, which is why this form is not used for
/// ranges a flight's shaders are writing (they never come here: a refresh
/// leaves them alone, and `Shadow::copy_stale` is given whole pages).
const COPY_CHANGED_CHUNK: usize = 256;

/// The stretches of `now` that differ from `was` (of one length), in
/// whole chunks of `chunk` bytes (the last one shorter), as (offset,
/// bytes) in order, chunks side by side made one stretch.
fn changed_chunks(now: &[u8], was: &[u8], chunk: usize) -> Vec<(usize, usize)> {
    let n = now.len().min(was.len());
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut at = 0;
    while at < n {
        let len = chunk.min(n - at);
        if now[at..at + len] != was[at..at + len] {
            match out.last_mut() {
                Some(last) if last.0 + last.1 == at => last.1 += len,
                _ => out.push((at, len)),
            }
        }
        at += len;
    }
    out
}

/// The runs of bytes where `now` differs from `was` (of one length), as
/// (offset, bytes) in order: every differing byte is in a run and no equal
/// byte is.
fn changed_runs(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    if changed_runs_wide_on() { changed_runs_wide(now, was) } else { changed_runs_bytes(now, was) }
}

/// Which form [`changed_runs`] takes: the wide one unless
/// `VICTORY_CHANGED_RUNS=0` (the walk byte by byte, as before);
/// `VICTORY_CHANGED_RUNS=alt`: twenty seconds wide, twenty byte by byte, in
/// turn, each change said in the log, so that one run measures both in the
/// same scene. Both forms give the same runs for the same bytes (the test
/// `changed_runs_are_the_ones_a_walk_byte_by_byte_finds`).
fn changed_runs_wide_on() -> bool {
    /// 0 byte by byte, 1 wide, 2 in turn.
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| match std::env::var("VICTORY_CHANGED_RUNS").as_deref() {
        Ok("0") => 0,
        Ok("alt") => 2,
        _ => 1,
    }) {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20) % 2 == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "changed runs are found 64 bytes at a time from now (VICTORY_CHANGED_RUNS=alt): {}",
                    if on { "ON" } else { "off, byte by byte as before" }
                );
            }
            on
        }
    }
}

/// [`changed_runs`] as it was: equal bytes eight at a time, differing bytes
/// one by one.
fn changed_runs_bytes(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    let n = now.len().min(was.len());
    let mut runs = Vec::new();
    let mut i = 0;
    while i < n {
        // Equal bytes, eight at a time while they last.
        while i + 8 <= n && now[i..i + 8] == was[i..i + 8] {
            i += 8;
        }
        while i < n && now[i] == was[i] {
            i += 1;
        }
        if i >= n {
            break;
        }
        let first = i;
        while i < n && now[i] != was[i] {
            i += 1;
        }
        runs.push((first, i - first));
    }
    runs
}

/// [`changed_runs`] 64 bytes at a time: one mask of the bytes that differ
/// (four 16-byte compares), and the runs read off the masks. Every byte is
/// read once. Timed on 48 MB against the walk (2026-11-25, this PC): all
/// equal 4.3 against 4.3 ms; all differing 4 against 12; one byte in 64
/// differing 14 against 21; 12 of every 16 differing 24 against 34. (A form
/// that compared 64 equal bytes and then walked eight at a time was slower
/// than the walk in the last two, by a fifth: it never ran in a game.)
#[cfg(target_arch = "x86_64")]
fn changed_runs_wide(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    use core::arch::x86_64::{__m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8};
    let n = now.len().min(was.len());
    let (now, was) = (&now[..n], &was[..n]);
    let mut runs = Vec::with_capacity(64);
    // The first byte of a run not yet ended.
    let mut open: Option<usize> = None;
    let mut base = 0;
    while base + 64 <= n {
        // Bit `k`: byte `base + k` differs.
        let mut differ = 0u64;
        for part in 0..4 {
            let at = base + 16 * part;
            // SAFETY: `at + 16 <= base + 64 <= n`, the length of both
            // slices; the loads are unaligned ones. SSE2 is part of x86-64.
            let equal = unsafe {
                let a = _mm_loadu_si128(now.as_ptr().add(at).cast::<__m128i>());
                let b = _mm_loadu_si128(was.as_ptr().add(at).cast::<__m128i>());
                _mm_movemask_epi8(_mm_cmpeq_epi8(a, b)) as u32 & 0xffff
            };
            differ |= u64::from(!equal & 0xffff) << (16 * part);
        }
        if differ == 0 {
            if let Some(first) = open.take() {
                runs.push((first, base - first));
            }
        } else if differ != u64::MAX || open.is_none() {
            let mut at = 0u32;
            while at < 64 {
                match open {
                    None => {
                        // The next byte that differs, if any.
                        let skip = (differ >> at).trailing_zeros();
                        if skip >= 64 - at {
                            break;
                        }
                        at += skip;
                        open = Some(base + at as usize);
                    }
                    Some(first) => {
                        // The next byte that is equal, if any.
                        let skip = (!differ >> at).trailing_zeros();
                        if skip >= 64 - at {
                            break;
                        }
                        at += skip;
                        runs.push((first, base + at as usize - first));
                        open = None;
                    }
                }
            }
        }
        base += 64;
    }
    for i in base..n {
        match (open, now[i] != was[i]) {
            (None, true) => open = Some(i),
            (Some(first), false) => {
                runs.push((first, i - first));
                open = None;
            }
            _ => {}
        }
    }
    if let Some(first) = open {
        runs.push((first, n - first));
    }
    runs
}

#[cfg(not(target_arch = "x86_64"))]
fn changed_runs_wide(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    changed_runs_bytes(now, was)
}

#[cfg(test)]
mod merge_tests {
    use super::{PIECE, back_piece, changed_chunks, changed_runs, changed_runs_bytes, changed_runs_wide};

    #[test]
    fn changed_chunks_hold_every_changed_byte() {
        let was: Vec<u8> = (0..2000u32).map(|i| (i * 31 + 7) as u8).collect();
        for changes in [vec![], vec![0usize], vec![1999], vec![255, 256], vec![5, 300, 301, 1024, 1990]] {
            let mut now = was.clone();
            for &at in &changes {
                now[at] ^= 0x5A;
            }
            for chunk in [1usize, 64, 256, 4096] {
                let stretches = changed_chunks(&now, &was, chunk);
                let mut put = was.clone();
                for &(at, n) in &stretches {
                    assert!(at % chunk == 0 && n > 0 && at + n <= now.len());
                    put[at..at + n].copy_from_slice(&now[at..at + n]);
                }
                assert_eq!(put, now, "{changes:?} chunk {chunk}");
                // No stretch without a changed byte in each of its chunks, and none touching the next.
                assert!(stretches.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0));
                let chunks: usize = stretches.iter().map(|s| s.1.div_ceil(chunk)).sum();
                let mut changed: Vec<usize> = changes.iter().map(|c| c / chunk).collect();
                changed.dedup();
                assert_eq!(chunks, changed.len(), "{changes:?} chunk {chunk}");
            }
        }
        assert_eq!(changed_chunks(&[1, 2, 3], &[1, 2, 4], 256), [(0, 3)], "a last chunk shorter than the others");
    }

    #[test]
    fn a_piece_put_back_reads_only_its_stretch() {
        let old: Vec<u8> = (0..PIECE).map(|i| (i * 7 + i / 251) as u8).collect();
        // The title wrote 7 and 40,000 since the snapshot; the GPU wrote 5,
        // 9 and 40,000 (the GPU's byte wins where both wrote).
        let mut title_memory = old.clone();
        title_memory[7] ^= 0x11;
        title_memory[40_000] ^= 0x22;
        let mut host = old.clone();
        for at in [5, 9] {
            host[at] ^= 0x33;
        }
        let gpu = host.clone();
        let mut scratch = Vec::new();
        let (mut mask, mut runs) = (Vec::new(), Vec::new());
        let mut asked = None;
        let read = |first: usize, into: &mut [u8]| {
            asked = Some((first, into.len()));
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((5, 5)));
        assert_eq!(asked, Some((5, 5)));
        let mut wanted = title_memory[5..10].to_vec();
        wanted[0] = gpu[5];
        wanted[4] = gpu[9];
        assert_eq!(scratch, wanted);
        assert_eq!(host[5..10], wanted);
        // Only the GPU's two bytes are written back (upstream #2009).
        assert_eq!(runs, [(0, 1), (4, 1)]);
        // The copy outside the stretch is left as it was.
        assert!(host[..5] == gpu[..5] && host[10..] == gpu[10..]);
        assert!(scratch.capacity() < PIECE / 2, "scratch of {} bytes for a stretch of 5", scratch.capacity());

        // Nothing differs: title memory is not read.
        let mut same = old.clone();
        assert_eq!(back_piece(&mut same, &old, &mut scratch, &mut mask, &mut runs, |_, _| unreachable!()), None);
        // Title memory not there: nothing to write, the copy unchanged.
        let mut host = gpu.clone();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, _| false), None);
        assert!(host == gpu);
        // The GPU wrote what the title holds already: nothing to write.
        let mut title_memory = old.clone();
        title_memory[5] = gpu[5];
        title_memory[9] = gpu[9];
        let mut host = gpu.clone();
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), None);
        // A whole piece changed: the scratch grows to it.
        let mut host: Vec<u8> = old.iter().map(|b| !b).collect();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, into| into.len() == PIECE), Some((0, PIECE)));
        assert_eq!(scratch.len(), PIECE);
    }

    /// A byte the shader and the title both changed while the GPU ran keeps
    /// the title's (the shader computed it from the copy's older data); a
    /// byte only the shader changed goes back, and only such bytes are in
    /// the runs to write (PalmVIDev e0b70476, upstream #2009).
    #[test]
    fn a_byte_both_changed_keeps_the_titles_and_only_gpu_bytes_are_written() {
        let old = vec![1u8, 2, 3, 4, 5, 6];
        let mut host = old.clone();
        host[1] = 20; // the GPU alone
        host[3] = 40; // both
        host[4] = 50; // the GPU alone
        let mut title_memory = old.clone();
        title_memory[3] = 44;
        title_memory[5] = 66; // the title alone
        let (mut scratch, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((1, 4)));
        assert_eq!(scratch, [20, 3, 44, 50], "the title's byte where both changed");
        assert_eq!(host[1..5], [20, 3, 44, 50], "the copy takes the result");
        assert_eq!(runs, [(0, 1), (3, 1)], "the GPU's bytes only");
    }

    /// The runs are the ones a walk byte by byte finds, for lengths around
    /// the steps of eight and sixty-four the compare takes, and for bytes
    /// that differ one here and there, in stretches, and nearly everywhere.
    #[test]
    fn changed_runs_are_the_ones_a_walk_byte_by_byte_finds() {
        let by_bytes = |now: &[u8], was: &[u8]| {
            let mut runs: Vec<(usize, usize)> = Vec::new();
            for i in 0..now.len().min(was.len()) {
                if now[i] != was[i] {
                    match runs.last_mut() {
                        Some(last) if last.0 + last.1 == i => last.1 += 1,
                        _ => runs.push((i, 1)),
                    }
                }
            }
            runs
        };
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for case in 0..20_000u32 {
            let n = match case % 4 {
                0 => (next() % 20) as usize,
                1 => 56 + (next() % 20) as usize,
                2 => 120 + (next() % 20) as usize,
                _ => (next() % 700) as usize,
            } + if case % 97 == 0 { 4096 + (next() % 300) as usize } else { 0 };
            let was: Vec<u8> = (0..n).map(|_| next() as u8).collect();
            let mut now = was.clone();
            // One byte in `rarity` differs; some cases also get a stretch
            // that differs throughout, and some differ nearly everywhere.
            let rarity = [1, 2, 3, 9, 40, 300][(next() % 6) as usize];
            for b in now.iter_mut() {
                if next() % rarity == 0 {
                    *b ^= 1 + (next() % 255) as u8;
                }
            }
            if n > 0 && next() % 3 == 0 {
                let from = (next() as usize) % n;
                let to = (from + (next() % 90) as usize).min(n);
                for b in &mut now[from..to] {
                    *b = !*b;
                }
            }
            // (A byte may also keep a zero difference inside a stretch.)
            assert_eq!(changed_runs_wide(&now, &was), by_bytes(&now, &was), "case {case}, {n} bytes");
            assert_eq!(changed_runs_bytes(&now, &was), by_bytes(&now, &was), "case {case}, {n} bytes (byte by byte)");
        }
        // Runs that begin, end and go on at the edges of the 64-byte steps.
        for n in [63usize, 64, 65, 127, 128, 129, 191, 192, 193, 256] {
            for (from, to) in [(0, n), (0, 64.min(n)), (63.min(n), 65.min(n)), (64.min(n), n), (1, n - 1), (n - 1, n), (0, 1)] {
                let was = vec![7u8; n];
                let mut now = was.clone();
                for b in &mut now[from..to] {
                    *b = 9;
                }
                assert_eq!(changed_runs_wide(&now, &was), by_bytes(&now, &was), "{n} bytes, {from}..{to}");
                // And the same with every other byte.
                let now: Vec<u8> = (0..n).map(|i| if i % 2 == 0 && (from..to).contains(&i) { 9 } else { 7 }).collect();
                assert_eq!(changed_runs_wide(&now, &was), by_bytes(&now, &was), "{n} bytes, every other of {from}..{to}");
            }
        }
        // Slices of unlike lengths: the shorter one's bytes.
        assert_eq!(changed_runs_wide(&[1, 2, 3, 4, 5, 6, 7, 8, 9], &[1, 2, 0]), vec![(2, 1)]);
        assert_eq!(changed_runs_bytes(&[1, 2, 3, 4, 5, 6, 7, 8, 9], &[1, 2, 0]), vec![(2, 1)]);
    }

    /// The runs hold exactly the bytes that differ: putting them into the
    /// old bytes gives the new ones, and no run holds an equal byte.
    #[test]
    fn changed_runs_are_exactly_the_bytes_that_differ() {
        let was: Vec<u8> = (0..300u32).map(|i| (i * 13 + 5) as u8).collect();
        for changes in [vec![], vec![0], vec![299], vec![7, 8, 9], vec![7, 9], vec![15, 16, 17, 23, 24, 64, 65, 66, 67, 68, 69, 70, 71, 72, 298, 299]] {
            let mut now = was.clone();
            for &at in &changes {
                now[at] ^= 0x41;
            }
            let runs = changed_runs(&now, &was);
            let mut put = was.clone();
            let mut held = Vec::new();
            for &(at, n) in &runs {
                assert!(n > 0);
                put[at..at + n].copy_from_slice(&now[at..at + n]);
                held.extend(at..at + n);
            }
            assert_eq!(put, now, "{changes:?}");
            assert_eq!(held, changes, "{changes:?}");
            // Runs do not touch: two that did would be one.
            assert!(runs.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0), "{changes:?}");
        }
        assert!(changed_runs(&[], &[]).is_empty());
    }
}

/// Host copies alive (also those only a list, a descriptor pass or a
/// snapshot still holds) and the bytes of title memory they copy.
static LIVE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl Drop for Shadow {
    fn drop(&mut self) {
        if self.place.is_some() {
            // Never counted with the copies (`Shadow::placed`).
            crate::inplace::gone(self.window, self.len);
            return;
        }
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(self.len, Ordering::Relaxed);
        if self.kept.get_mut().unwrap_or_else(|e| e.into_inner()).1 {
            KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        }
        let window = self.window;
        if self.uploaded != 0 {
            WINDOW_CARD_BYTES.fetch_sub(self.uploaded, Ordering::Relaxed);
        }
        if let Some(card) = &mut self.card {
            if window {
                WINDOW_CARD_BYTES.fetch_sub(card.size, Ordering::Relaxed);
            } else {
                CARD_BYTES[0].fetch_sub(card.size, Ordering::Relaxed);
            }
            if card.before.get_mut().unwrap_or_else(|e| e.into_inner()).is_some() {
                CARD_BYTES[1].fetch_sub(card_hash_bytes(card.size), Ordering::Relaxed);
            }
        }
    }
}

/// Whether a copy's snapshot is kept from one submission to the next and
/// only the pieces that changed in between are taken again
/// (`VICTORY_KEEP_SNAPSHOTS=1`; off by default).
///
/// A snapshot is the copy's bytes before a submission, to find what its
/// shaders wrote. Taken anew for every submission it is 1,050 MB of copying
/// a frame (72-86 ms in gameplay, runs 61 and 62) for buffers of which
/// 100 MB changed. Kept, a piece of it is taken again only after something
/// changed the copy there: a refresh from title memory ([`Shadow::copy`]),
/// shader writes found after a submission, or the bytes put back then
/// ([`Shadow::copy_back`]).
///
/// What it assumes, and why it is not on by default: that nothing else
/// writes a copy. A shader that writes a buffer through a view we did not
/// declare as written (we declare the unordered-access views of shaders
/// that can store) changes the copy unseen; with a fresh snapshot that
/// write is simply never put back, with a kept one it would be taken for a
/// write of a later submission and put back then, over whatever the title
/// wrote there since.
fn keeps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_SNAPSHOTS").is_some_and(|v| v == "1"))
}

/// Bytes of the snapshots kept, and the most that may be.
static KEPT_BYTES: AtomicU64 = AtomicU64::new(0);
/// `VICTORY_KEEP_SNAPSHOTS_MB`, 256 unless set (it was 768: run 80, with
/// kept snapshots beside copies in the card's memory, ran the PC out of
/// memory in 27 s; kept snapshots are the PC's memory, all of it resident).
fn kept_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_KEEP_SNAPSHOTS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(256) << 20
    })
}

/// The 64 KiB pieces, cut at multiples of 64 KiB of title memory, that
/// hold offsets `[from, to)` of a copy of memory from `start` on
/// (`from < to`); piece 0 holds offset 0.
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

#[cfg(test)]
mod piece_tests {
    use super::{PIECE, piece_at, pieces_of};

    /// The pieces cover a copy without gaps, each cut where the compare
    /// cuts (at multiples of 64 KiB of title memory).
    #[test]
    fn pieces_cover_the_copy_as_the_compare_cuts_it() {
        for start in [0usize, 1, 4096, PIECE - 1, PIECE, PIECE + 77, 5 * PIECE + 12345] {
            for len in [1usize, 100, PIECE - 1, PIECE, PIECE + 1, 3 * PIECE + 500] {
                let count = pieces_of(start, 0, len).end;
                let mut at = 0;
                for piece in 0..count {
                    let (lo, hi) = piece_at(start, len, piece);
                    assert_eq!(lo, at, "{start} {len} {piece}");
                    // As `Shadow::differing` cuts: to the next multiple.
                    let n = (PIECE - (start + at) % PIECE).min(len - at);
                    assert_eq!(hi, at + n, "{start} {len} {piece}");
                    assert_eq!(pieces_of(start, lo, hi), piece..piece + 1);
                    assert_eq!(pieces_of(start, hi - 1, hi), piece..piece + 1);
                    at = hi;
                }
                assert_eq!(at, len, "{start} {len}");
                assert_eq!(pieces_of(start, 0, len), 0..count);
            }
        }
    }
}

/// The pages of `[a, e)` (title addresses, `a < e`) that a copy whose
/// first page is `base` must take from title memory before it holds the
/// title's bytes: those it never took (`copied` 0), whether or not the
/// title wrote them since tracking began, and those `written` (as
/// `crate::watch::writes` gives it, by page in order) shows written after
/// the copy took them. As [`Shadow::copy_stale`] decides it.
///
/// [`Shadow::stale_under_writes`] and [`Shadow::merge_under_writes`] looked
/// at `written` alone, so a page of a range shaders may be writing that the
/// copy never took, and the title had not written lately, was neither
/// merged nor a reason to settle; the refresh leaves such ranges alone, and
/// shaders read zeros there (fxceless/victory-fork#206: missing geometry
/// with `VICTORY_LATE_WAIT`/`VICTORY_RELAY`).
fn stale_pages_in(base: usize, copied: &[u64], a: usize, e: usize, written: &[(usize, u64)]) -> Vec<usize> {
    (a / PAGE..e.div_ceil(PAGE))
        .filter(|&page| page >= base)
        .filter(|&page| match copied.get(page - base) {
            None => false,
            Some(0) => true,
            Some(&at) => written
                .binary_search_by_key(&page, |&(p, _)| p)
                .is_ok_and(|i| page_stale(at, written[i].1)),
        })
        .collect()
}

#[cfg(test)]
mod stale_tests {
    use super::*;

    #[test]
    fn pages_never_taken_are_stale_written_or_not() {
        let base = 0x100;
        let copied = [5, 0, 5, 5];
        let at = |page: usize| page * PAGE;
        // Page 0x101 was never taken; page 0x102 was written after it was
        // taken, page 0x103 before.
        let written = [(0x102, 6), (0x103, 4)];
        assert_eq!(stale_pages_in(base, &copied, at(0x100), at(0x104), &written), [0x101, 0x102]);
        // Part of a page counts as the page; pages outside the copy do not.
        assert_eq!(stale_pages_in(base, &copied, at(0x101) + 8, at(0x101) + 16, &[]), [0x101]);
        assert!(stale_pages_in(base, &copied, at(0x104), at(0x106), &[(0x104, 9)]).is_empty());
    }
}

/// Copies of windows outside buffers let go since the start, and their
/// bytes.
static LET_GO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the memory line: the windows let go since the start and their
/// bytes, and of the bytes of the windows alive, how many lie between the
/// lowest and the highest address ever asked for in each.
#[cfg(feature = "diagnostics")]
pub(crate) fn windows() -> [u64; 3] {
    let asked: u64 = {
        let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        loose
            .values()
            .map(|s| {
                let low = s.asked[0].load(Ordering::Relaxed);
                let high = s.asked[1].load(Ordering::Relaxed);
                high.saturating_sub(low)
            })
            .sum()
    };
    [LET_GO[0].load(Ordering::Relaxed), LET_GO[1].load(Ordering::Relaxed), asked]
}

/// For the memory line, of the windows alive: the bytes of their pages
/// ever copied from title memory (the rest of each window is memory the
/// host zeroed and nothing read: what a window made no bigger than what is
/// read would not hold); the windows a descriptor slot shows and their
/// bytes (they stay until the title writes the slot again); the windows a
/// list or a pass over the heap holds and their bytes; the windows asked
/// for without a length (root views, which keep the 4 MiB grid) and their
/// bytes; and the window grid in bytes ([`window`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn window_use() -> [u64; 8] {
    let mut out = [0u64; 8];
    let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    for s in loose.values() {
        let copied = s.copied.lock().unwrap_or_else(|e| e.into_inner());
        let pages = copied.iter().filter(|&&at| at != 0).count() as u64;
        out[0] += (pages * PAGE as u64).min(s.len);
        if crate::host::references(&s.buffer) > 1 {
            out[1] += 1;
            out[2] += s.len;
        }
        if Arc::strong_count(s) > 1 {
            out[3] += 1;
            out[4] += s.len;
        }
        if s.unsized_asks.load(Ordering::Relaxed) > 0 {
            out[5] += 1;
            out[6] += s.len;
        }
    }
    out[7] = window();
    out
}

/// Lets go of the copies of windows outside buffers that nothing names any
/// more. They were never freed, and the world's streaming keeps asking for
/// new ones: 648 windows (2.8 GB) when the cutscene began, 974 (4.3 GB)
/// eight minutes later (run 24). A window goes when
/// - only the table of windows holds its copy: no list not yet reset reads
///   or writes it, no pass over the heap keeps its range, no submission is
///   comparing it;
/// - only the copy holds its host buffer: no descriptor slot views it (a
///   slot keeps the buffer it views, `HostHeap::kept`), so no draw can read
///   it through a slot made earlier;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next read of that memory makes a new copy and copies the window
/// again. Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    const IDLE_FRAMES: u64 = 4;
    let gone: Vec<Arc<Shadow>> = {
        // Held from the look to the removal: `loose` hands a copy out
        // under the same lock, so none is handed out in between.
        let mut map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        if map.is_empty() {
            return;
        }
        let idle_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
        let idle = |s: &Arc<Shadow>| {
            Arc::strong_count(s) == 1
                && crate::host::long_ago(s.used.load(Ordering::Relaxed), idle_ms, IDLE_FRAMES)
                && crate::host::references(&s.buffer) == 1
        };
        let keys: Vec<(u64, u64)> = map.iter().filter(|(_, s)| idle(s)).map(|(key, _)| *key).collect();
        // Counted before they leave the table, with its lock held, and
        // each looked at AGAIN after the count ([`TABLES_CHANGED`]): a
        // thread that took one from its own memory of asks before the
        // count moved holds it by now, and it stays.
        if !keys.is_empty() {
            tables_changed();
        }
        let mut gone = Vec::new();
        for key in keys {
            if map.get(&key).is_some_and(&idle) {
                gone.extend(map.remove(&key));
            }
        }
        gone
    };
    if !gone.is_empty() {
        let (went, bytes) = (gone.len(), gone.iter().map(|s| s.len).sum::<u64>());
        crate::host::trail(|| {
            format!("sweep: {went} host copies of windows of title memory let go ({} KiB), held by no list and no slot", bytes >> 10)
        });
    }
    for shadow in gone {
        LET_GO[0].fetch_add(1, Ordering::Relaxed);
        LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
        // Nothing runs now and nothing names it: freed at once unless a
        // submission is running after all.
        crate::host::retire_slow(shadow);
    }
}

/// For the memory line: host copies alive and their bytes, of them the
/// windows of memory outside buffers and their bytes, and the snapshot
/// buffers kept for reuse and the bytes they reserve.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 6] {
    let (windows, window_bytes) = {
        let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        // Each copy once: a window may stand under several keys.
        let mut seen = std::collections::HashSet::new();
        let bytes: u64 = loose
            .values()
            .filter(|s| seen.insert(Arc::as_ptr(s) as usize))
            .map(|s| s.len)
            .sum();
        (seen.len() as u64, bytes)
    };
    let (kept, kept_bytes) = {
        let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        (pool.len() as u64, pool.iter().map(|v| v.capacity() as u64).sum::<u64>())
    };
    [
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed),
        windows,
        window_bytes,
        kept,
        kept_bytes,
    ]
}

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

impl Shadow {
    /// Where the title buffer starts (`crate::wc`).
    pub(crate) fn title_start(&self) -> usize {
        self.start as usize
    }

    /// The host GPU address of a title address inside the buffer.
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + (address - self.start)
    }

    /// The title memory the copy is of: its start and length.
    pub(crate) fn span(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// The offset of a title address in the copy, if it lies in it.
    pub(crate) fn offset_in(&self, address: u64) -> Option<u64> {
        address.checked_sub(self.start).filter(|&at| at < self.len)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// Whether the memory behind the copy turned out not to be write-watched:
    /// every refresh then copies its whole range.
    pub(crate) fn unwatched(&self) -> bool {
        self.watched.load(Ordering::Relaxed) == NOT_WATCHED
    }

    /// The copy's own number (see the field).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start + self.place.as_ref().map_or(0, |place| place.1)
    }

    /// Title memory `[start, start + len)` in place: `placed` is a buffer
    /// over it in a heap opened on it. Shaped as a copy so that everything
    /// that binds, views or keeps a copy works on it unchanged; what
    /// copies does nothing ([`Shadow::update`], [`Shadow::gpu_writes`]).
    fn placed(placed: crate::inplace::Placed, start: u64, len: u64, window: bool) -> Shadow {
        crate::host::name(&placed.buffer, || format!("title memory {start:#x}+{len:#x} in place"));
        let mut shadow = Shadow::new(placed.buffer, start as *mut u8, placed.gpu, start, len);
        // Not a copy: not counted with them, and nothing asks what the
        // title wrote there.
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(len, Ordering::Relaxed);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.window = window;
        shadow.place = Some((placed.heap, placed.bias));
        shadow
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset.
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        let len = len.min(self.start + self.len - address);
        list.defer_refresh(self, address as usize, len as usize);
    }

    /// A copy of `len` bytes of title memory at `start`, for tests outside this file (`buffer` and `data` as
    /// [`Shadow::new`] takes them; no address on the card).
    #[cfg(test)]
    pub(crate) fn for_tests(buffer: ID3D12Resource, data: *mut u8, start: u64, len: u64) -> Arc<Shadow> {
        Arc::new(Shadow::new(buffer, data, 0, start, len))
    }

    fn new(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64) -> Shadow {
        let pages = (start + len).div_ceil(PAGE as u64) - start / PAGE as u64;
        LIVE[0].fetch_add(1, Ordering::Relaxed);
        LIVE[1].fetch_add(len, Ordering::Relaxed);
        Shadow {
            buffer,
            data,
            gpu,
            start,
            len,
            copied: Mutex::new(vec![0; pages as usize]),
            parts: Mutex::default(),
            parts_held: std::sync::atomic::AtomicUsize::new(0),
            looked: Mutex::default(),
            looked_held: std::sync::atomic::AtomicUsize::new(0),
            watched: AtomicU8::new(0),
            pending: Mutex::default(),
            flights: Mutex::default(),
            before: Mutex::default(),
            kept: Mutex::default(),
            used: AtomicU64::new(crate::host::moment()),
            asked: [AtomicU64::new(u64::MAX), AtomicU64::new(0)],
            unsized_asks: AtomicU64::new(0),
            id: {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                NEXT.fetch_add(1, Ordering::Relaxed)
            },
            card: None,
            window: false,
            uploaded: 0,
            place: None,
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
        // The list's prelude takes no record of this copy from here on
        // (`crate::indirect::gather_by_copy`); a copy in place is written
        // by the shaders as any other.
        list.gather_wrote(self.id);
        // In place the shaders write title memory itself: no snapshot, no
        // compare, nothing to copy back, and no wait on its account.
        // shortcut: another host copy of the same bytes (a title buffer
        // inside this one with a copy of its own, a texture in it) is not
        // told: the card's writes are not seen by write watching.
        if self.place.is_some() {
            return;
        }
        let len = len.min(self.left(address));
        list.defer_gpu_write(self, address as usize, len as usize);
    }

    /// At submission, after the range's refresh: a submitted list's shaders
    /// write this range. Its bytes are kept to tell later what the GPU wrote:
    /// one snapshot per copy and submission, each byte taken once, when the
    /// first range holding it is declared (the world declares overlapping
    /// views of its 174 MB heap dozens of times, from different offsets: a
    /// snapshot grown to cover each was copied whole every time), in reused
    /// memory (fresh snapshots cost ~2.3 million page faults per world
    /// frame).
    pub(crate) fn writing(&self, address: usize, len: usize) {
        if self.place.is_some() {
            return;
        }
        let range = (address, address + len);
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // With the copy-back on its own thread: counted for this submission
        // (once), whether or not an earlier one still holds the range.
        if relay() {
            self.flights.lock().unwrap_or_else(|e| e.into_inner()).declare(range, PREPARED.load(Ordering::Relaxed));
        }
        // Dispatches declare the same ranges thousands of times.
        if pending.contains(&range) {
            return;
        }
        #[cfg(feature = "diagnostics")]
        {
            census_add(self.id, 4, 1);
            census_add(self.id, 5, len as u64);
        }
        // In the card's memory: no snapshot. What shaders wrote is found on
        // the card (`Host::card_before` reads the declared ranges from the
        // lists).
        if self.card.is_some() {
            pending.push(range);
            return;
        }
        // The parts no declared range holds yet: their bytes are taken now,
        // just after the range's refresh (a part declared earlier has not
        // been refreshed since, and keeps the bytes taken then).
        let mut parts = vec![self.inside(address, len)];
        for &(a, e) in pending.iter() {
            let (a, e) = self.inside(a, e - a);
            let mut rest = Vec::with_capacity(parts.len() + 1);
            for (from, to) in parts {
                if e <= from || a >= to {
                    rest.push((from, to));
                    continue;
                }
                if from < a {
                    rest.push((from, a));
                }
                if e < to {
                    rest.push((e, to));
                }
            }
            parts = rest;
        }
        pending.push(range);
        let taken: usize = parts.iter().map(|&(from, to)| to.saturating_sub(from)).sum();
        BACK_CLASS[usize::from(!self.window)].fetch_add(taken as u64, Ordering::Relaxed);
        let total = self.len as usize;
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let snapshot = before.get_or_insert_with(|| pooled(total));
        if keeps() {
            // Piece by piece, and only the pieces not known current. A
            // piece the part holds whole is current from now on; of a
            // piece it holds partly only the part's bytes are taken, as
            // without the switch, and it is taken again next time (the
            // rest of it may belong to a range declared earlier, whose
            // bytes stay as they were taken).
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if kept.0.is_empty() {
                kept.0 = vec![false; self.pieces(0, total.max(1)).end];
            }
            for (from, to) in parts {
                if from >= to {
                    continue;
                }
                for piece in self.pieces(from, to) {
                    if kept.0[piece] {
                        continue;
                    }
                    let (lo, hi) = self.piece(piece);
                    let whole = from <= lo && hi <= to;
                    let (lo, hi) = (lo.max(from), hi.min(to));
                    // SAFETY: as below; `hi <= total`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(self.data.add(lo), snapshot.as_mut_ptr().add(lo), hi - lo);
                    }
                    kept.0[piece] = whole;
                }
            }
            return;
        }
        if wide_back() {
            // Noted, and taken with the submission's other snapshots when
            // its refreshes are done (`take_snapshots`): the range is
            // declared from here on, so nothing changes its bytes before
            // then. The snapshot's memory stays where it is until the
            // range is done with (`copy_back_done`).
            let mut snaps = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
            let (data, snapshot) = (self.data as usize, snapshot.as_mut_ptr() as usize);
            snaps.extend(parts.into_iter().filter(|&(from, to)| from < to).map(|(from, to)| (data + from, snapshot + from, to - from)));
            return;
        }
        for (from, to) in parts {
            if from < to {
                // SAFETY: the copy's mapping and the snapshot's allocation
                // (`pooled`) both hold `total` bytes, and `to <= total`.
                unsafe {
                    copy_wide(self.data.add(from), snapshot.as_mut_ptr().add(from), to - from);
                }
            }
        }
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (a fence list read as -1, title+0x4e9b54a). Returns the bytes
    /// written. The range must lie in ranges declared with
    /// [`Shadow::writing`] and not yet done: `Host::execute` passes the
    /// union of a submission's ranges, each byte once, then calls
    /// [`Shadow::copy_back_done`].
    pub(crate) fn copy_back(&self, address: usize, len: usize) -> usize {
        self.copy_back_with(address, len, None)
    }

    /// [`Shadow::copy_back`]; `found`, if given, is the pieces of the range
    /// that differ from the snapshot, found beforehand ([`find_all`]).
    pub(crate) fn copy_back_with(&self, address: usize, len: usize, found: Option<Vec<(usize, usize)>>) -> usize {
        if self.place.is_some() {
            return 0;
        }
        let snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let mut written = 0;
        let (from, to) = self.inside(address, len);
        #[cfg(feature = "diagnostics")]
        {
            census_add(self.id, 6, 1);
            census_add(self.id, 7, to.saturating_sub(from) as u64);
        }
        let start = self.start as usize;
        self.compared(from, to);
        if let Some(before) = &*snapshot
            && from < to
        {
            // SAFETY: `writing` set the snapshot's bytes of every declared
            // range, at the copy's offsets.
            let before = unsafe { std::slice::from_raw_parts(before.as_ptr().add(from), to - from) };
            // By 64 KiB piece: the copy compared with its bytes before the
            // submission (on several threads: gigabytes a frame, bound by
            // memory speed), title memory read only where the GPU wrote.
            #[cfg(feature = "diagnostics")]
            let scanning = std::time::Instant::now();
            let differing = match found {
                Some(found) => found,
                None => self.differing(from, to, before),
            };
            #[cfg(feature = "diagnostics")]
            let syncing = {
                use crate::copystat::{C, add};
                add(C::BackScanUs, scanning.elapsed().as_micros() as u64);
                add(C::BackDiffer, differing.len() as u64);
                std::time::Instant::now()
            };
            // Where the copy changes (the GPU wrote, and below the title's
            // bytes come in), a kept snapshot is no longer current.
            for &(at, n) in &differing {
                self.changed(at, at + n);
            }
            // Sized to each stretch read (`back_piece`): a zeroed 64 KiB per
            // range, most of whose ranges differ nowhere, was most of the
            // work for small ranges.
            let (mut title, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
            for (at, n) in differing {
                // SAFETY: inside the mapping; only the submitting thread
                // writes it.
                let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                let old = &before[at - from..at - from + n];
                let read = |first: usize, title: &mut [u8]| crate::host::read_into((start + at + first) as *const u8, title);
                let Some((first, n)) = back_piece(host, old, &mut title, &mut mask, &mut runs, read) else {
                    continue;
                };
                let at = at + first;
                crate::host::shaders_write(start + at, &title[..n.min(title.len())]);
                crate::watch::writing(start + at, n);
                // Only the GPU's bytes (upstream #2009): the rest of the
                // stretch is the title's as read, and a title write landing
                // there since stays.
                for &(off, len) in &runs {
                    crate::host::write_mapped((start + at + off) as *mut u8, title[off..].as_ptr(), len);
                    written += len;
                }
            }
            // Our write shows as a title write at the copy's next refresh,
            // which copies those pages once more (some dozens of MB a
            // frame). Asking about the whole range here, to note them
            // current, cost more: 19-31 askings a frame over 110-174 MB of
            // view memory, each a walk of its guards.
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::BackSyncUs, syncing.elapsed().as_micros() as u64);
        }
        written
    }

    /// Offsets `[from, to)` of the copy are compared with the snapshot: for
    /// the frame line's counts.
    fn compared(&self, from: usize, to: usize) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackCompared, (to - from) as u64);
        let (bytes, ranges) = if self.window { (2, 5) } else { (3, 6) };
        BACK_CLASS[bytes].fetch_add((to - from) as u64, Ordering::Relaxed);
        BACK_CLASS[ranges].fetch_add(1, Ordering::Relaxed);
        if !self.window && self.len >= 1 << 20 {
            BACK_CLASS[4].fetch_add((to - from) as u64, Ordering::Relaxed);
        }
    }

    /// [`relay`]: the declared range `[address, address + len)` of a copy
    /// in the PC's memory is about to be looked through
    /// (`crate::shadow::find_all`) by the thread that settles: counted as
    /// [`Shadow::copy_back_with`] counts it.
    pub(crate) fn relay_compared(&self, address: usize, len: usize) {
        let (from, to) = self.inside(address, len);
        self.compared(from, to);
    }

    /// [`relay`], for a copy in the PC's memory: offsets `[at, at + n)`
    /// are a 64 KiB piece of a declared range that differed from the
    /// snapshot when it was looked through. What the card wrote there
    /// since the snapshot was last brought up goes into title memory, from
    /// the first to the last such byte, and into the snapshot, so that the
    /// next flight's merge finds only what the card writes from now on.
    /// The copy is read once and never written: a later flight's shaders
    /// may be writing it at this moment. Under the snapshot's lock, which
    /// [`Shadow::merge_under_writes`] holds while it reads title memory
    /// and puts the title's bytes into the copy and the snapshot: the two
    /// never see each other half done. `now` and `title` are scratch
    /// memory. Returns the bytes written to title memory.
    pub(crate) fn relay_merge(&self, at: usize, n: usize, now: &mut Vec<u8>, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_some() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let mut snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let Some(before) = snapshot.as_mut() else {
            return 0;
        };
        now.clear();
        now.reserve(n);
        // SAFETY: inside the copy's mapping (checked above), read into
        // room just reserved; the card may write the mapping meanwhile, and
        // each byte read is one it held at some moment.
        unsafe {
            std::ptr::copy_nonoverlapping(self.data.add(at), now.as_mut_ptr(), n);
            now.set_len(n);
        }
        // SAFETY: the snapshot's allocation holds the copy's length
        // (`writing`), and these offsets are in a range declared and not
        // done with, whose bytes it holds; nothing else touches them
        // without the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(before.as_mut_ptr().add(at), n) };
        let Some(first) = first_difference(now, held) else {
            return 0;
        };
        let last = last_difference(now, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (now, held) = (&now[first..=last], &mut held[first..=last]);
        title.clear();
        title.resize(n, 0);
        // Who touched the page since its last store is looked at before our
        // own read of it (`VICTORY_BACK_READS`): counted only.
        #[cfg(feature = "diagnostics")]
        let _reads_as = crate::backreads::reading_as(crate::backreads::MERGE, self.id);
        #[cfg(feature = "diagnostics")]
        crate::backreads::before(start + at);
        // Title memory not there: looked at again when the next flight
        // that declared the range lands (the snapshot stays as it is).
        if !crate::host::read_into((start + at) as *const u8, title) {
            return 0;
        }
        // The stretch as read: what the card did not change is the
        // title's, and may have been written again since.
        let as_read = merge_race_on().then(|| title.clone());
        if !merge_relay(now, held, title) {
            return 0;
        }
        crate::host::shaders_write(start + at, &title[..]);
        if self.put_back_own(start + at, &title[..]) {
            #[cfg(feature = "diagnostics")]
            crate::backreads::stored(self.id, (self.start, self.len), start + at, n, true);
            return n;
        }
        crate::watch::writing(start + at, n);
        merge_race(as_read.as_deref(), (self.start, self.len), start + at, &title[..], "pc relay");
        crate::host::write_mapped((start + at) as *mut u8, title.as_ptr(), n);
        #[cfg(feature = "diagnostics")]
        crate::backreads::stored(self.id, (self.start, self.len), start + at, n, false);
        n
    }

    /// With `crate::inplace::back_own` (`VICTORY_BACK_OWN_VIEW=1`): stores
    /// what a merge made of title memory `[at, at + bytes.len())` (inside
    /// one 64 KiB page, as every merged stretch is) through a view of our
    /// own, tells the journal, and notes the page current for this copy if
    /// it was current before: the copy holds the same bytes (the merge put
    /// them into both), so the next refresh need not take the page again.
    /// The guards are not touched: a title write to the page still faults
    /// and is reported at a later asking, which every copy then takes,
    /// this one too. False with nothing done if the switch is off or the
    /// memory cannot be written that way (the caller writes as before).
    /// With [`merge_to_siblings`] (fx #1385): a stretch over two pages is
    /// stored a page at a time, and other copies that hold the same title
    /// bytes get them too ([`Shadow::merged_to_siblings`]).
    fn put_back_own(&self, at: usize, bytes: &[u8]) -> bool {
        if !crate::inplace::back_own() {
            return false;
        }
        if !merge_to_siblings() {
            return self.put_back_own_page(at, bytes, false);
        }
        self.put_back_own_split(at, bytes)
    }

    /// [`Shadow::put_back_own`] with the siblings, a page at a time (the
    /// switches not asked: for tests too).
    fn put_back_own_split(&self, at: usize, bytes: &[u8]) -> bool {
        let mut offset = 0;
        while offset < bytes.len() {
            let piece_at = at + offset;
            let n = (PAGE - piece_at % PAGE).min(bytes.len() - offset);
            if !self.put_back_own_page(piece_at, &bytes[offset..offset + n], true) {
                return false;
            }
            offset += n;
        }
        true
    }

    /// [`Shadow::put_back_own`] for a stretch inside one page; with
    /// `siblings`, the other copies that hold it are found and given it.
    fn put_back_own_page(&self, at: usize, bytes: &[u8], siblings: bool) -> bool {
        /// Since the start: stretches and bytes stored this way, pages
        /// noted current for their copy, stretches written the old way;
        /// and with `VICTORY_BACK_OWN_CHECK=1`: stores the title's own
        /// address did not show afterwards, pages noted current whose
        /// CPU side in the copy differs from title memory, and those of
        /// them whose guard was clean (a hole in the rule: a title write
        /// on its way leaves the guard open).
        /// With [`merge_to_siblings`] also: stretches some other copy was
        /// found to hold, and pieces of other copies given the merged bytes.
        static OWN_WRITES: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
        static CHECK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let check = *CHECK.get_or_init(|| std::env::var_os("VICTORY_BACK_OWN_CHECK").is_some_and(|v| v == "1"));
        let Some(shown) = crate::inplace::write_own(at, bytes) else {
            OWN_WRITES[3].fetch_add(1, Ordering::Relaxed);
            return false;
        };
        if check {
            // The title's own address must show what went in through ours.
            let mut back = vec![0u8; bytes.len()];
            if crate::host::read_into(at as *const u8, &mut back) && back != bytes {
                OWN_WRITES[4].fetch_add(1, Ordering::Relaxed);
            }
        }
        let page = at / PAGE;
        let mut pages: Vec<usize> = Vec::with_capacity(shown.len() + 1);
        pages.push(page);
        pages.extend(shown.iter().map(|&a| a / PAGE).filter(|&p| p != page));
        // Looked for before the journal is told, so that the guards are
        // asked under its lock only when some other copy holds the bytes.
        let others = if siblings { self.siblings_of(&pages, at % PAGE, bytes.len()) } else { Vec::new() };
        let (now, stamps) = crate::watch::wrote_own_pages(&pages, !others.is_empty());
        let before = stamps[0].1;
        // A placed texture there changed with no descriptor written (what
        // `crate::watch::writing` tells the texture table on the old way).
        crate::descriptor::host::remapped(at, bytes.len());
        let base = self.start as usize / PAGE;
        {
            let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(taken) = page.checked_sub(base).and_then(|i| copied.get_mut(i))
                && *taken != 0
                && *taken >= before
            {
                *taken = (*taken).max(now);
                OWN_WRITES[2].fetch_add(1, Ordering::Relaxed);
                // A copy in the card's memory only: its CPU side is never
                // written by the card, so it must equal title memory now.
                if check && self.card.is_some() {
                    let (start, end) = (self.start as usize, (self.start + self.len) as usize);
                    let (lo, hi) = ((page * PAGE).max(start), ((page + 1) * PAGE).min(end));
                    if lo < hi {
                        let mut title = vec![0u8; hi - lo];
                        // SAFETY: inside the copy's mapping; read only.
                        let held = unsafe { std::slice::from_raw_parts(self.data.add(lo - start).cast_const(), hi - lo) };
                        if crate::host::read_into(lo as *const u8, &mut title) && title != held {
                            OWN_WRITES[5].fetch_add(1, Ordering::Relaxed);
                            if crate::watch::clean(page) {
                                OWN_WRITES[6].fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                }
            }
        }
        // With `VICTORY_REFRESH_PARTS`: the same for the parts of the page the copy holds ([`Shadow::take_part`]).
        // Parts that were current before the store hold what went into both, and are current as of the store.
        if self.parts_held.load(Ordering::Relaxed) != 0
            && let Some(note) = self.parts.lock().unwrap_or_else(|e| e.into_inner()).get_mut(&page)
            && note.0 >= before
        {
            note.0 = note.0.max(now);
        }
        // (And with `VICTORY_MERGE_PARTS` for what the look under flights noted of it: [`Shadow::looked`].)
        if self.looked_held.load(Ordering::Relaxed) != 0
            && let Some(note) = self.looked.lock().unwrap_or_else(|e| e.into_inner()).get_mut(&page)
            && note.0 >= before
        {
            note.0 = note.0.max(now);
        }
        if !others.is_empty() {
            OWN_WRITES[7].fetch_add(1, Ordering::Relaxed);
            let given = self.merged_to_siblings(&others, at % PAGE, bytes, now, &stamps);
            OWN_WRITES[8].fetch_add(given, Ordering::Relaxed);
        }
        OWN_WRITES[1].fetch_add(bytes.len() as u64, Ordering::Relaxed);
        let n = OWN_WRITES[0].fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_multiple_of(16384) {
            tracing::info!(
                "what shaders wrote, stored through views of our own (VICTORY_BACK_OWN_VIEW=1), since the start: {n} stretches {} MB, {} pages noted current for the copy that wrote them (not copied in again), {} stretches written the old way; with VICTORY_BACK_OWN_CHECK=1: {} stores the title's address did not show, {} pages noted current whose CPU side differs from title memory, {} of those with the guard clean; with VICTORY_MERGE_TO_SIBLINGS (on unless =0): {} stretches other copies were found to hold, {} pieces of other copies given the merged bytes and kept current",
                OWN_WRITES[1].load(Ordering::Relaxed) >> 20,
                OWN_WRITES[2].load(Ordering::Relaxed),
                OWN_WRITES[3].load(Ordering::Relaxed),
                OWN_WRITES[4].load(Ordering::Relaxed),
                OWN_WRITES[5].load(Ordering::Relaxed),
                OWN_WRITES[6].load(Ordering::Relaxed),
                OWN_WRITES[7].load(Ordering::Relaxed),
                OWN_WRITES[8].load(Ordering::Relaxed)
            );
        }
        true
    }

    /// The live copies, other than this one at the page written, that hold
    /// title memory `[p * PAGE + in_page, + len)` for a page `p` of `pages`
    /// (the page written first, then its other title addresses), as (page,
    /// copy). Placed copies and copies not write-watched are left out. Each
    /// table is looked through from the stretch's end down for at most
    /// [`SIBLINGS_NEAR`] copies (fx #1385 looked through every copy that
    /// starts below it, at about 11,000 merged stretches a second over
    /// about 4,800 copies): a copy that starts further down is not given
    /// the bytes and takes the page at its next refresh, as before.
    fn siblings_of(&self, pages: &[usize], in_page: usize, len: usize) -> Vec<(usize, Arc<Shadow>)> {
        let mut out: Vec<(usize, Arc<Shadow>)> = Vec::new();
        let mut keep = |page: usize, s: &Arc<Shadow>| {
            if (s.id == self.id && page == pages[0]) || s.place.is_some() || s.watched.load(Ordering::Relaxed) == NOT_WATCHED {
                return;
            }
            if !out.iter().any(|(p, o)| *p == page && o.id == s.id) {
                out.push((page, s.clone()));
            }
        };
        for &page in pages {
            let (from, to) = ((page * PAGE + in_page) as u64, (page * PAGE + in_page + len) as u64);
            {
                let map = buffers_read();
                for (_, entry) in map.range(..(to, 0)).rev().take(SIBLINGS_NEAR) {
                    if entry.end > from
                        && let Some(s) = &entry.shadow
                    {
                        keep(page, s);
                    }
                }
            }
            {
                let map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
                for (&(start, n), s) in map.range(..(to, 0)).rev().take(SIBLINGS_NEAR) {
                    if start + n > from {
                        keep(page, s);
                    }
                }
            }
            {
                let guard = EXACT.lock().unwrap_or_else(|e| e.into_inner());
                for (&(start, n), (s, _)) in guard.1.range(..(to, 0)).rev().take(SIBLINGS_NEAR) {
                    if start + n > from {
                        keep(page, s);
                    }
                }
            }
        }
        out
    }

    /// Gives the merged `bytes` (at `in_page` of each page) to the copies
    /// [`Shadow::siblings_of`] found, where the copy holds the page current
    /// (taken at or after the journal's last write of it before ours, an
    /// echo stamp at exactly that write) and the page's guard was clean
    /// before our write (`stamps`, from [`crate::watch::wrote_own_pages`]):
    /// the bytes go in and the page is noted current at `now`. A copy with
    /// a card write pending there, or whose pending list is busy, is passed
    /// over; a stale page stays stale. (fx #1385, SalmanBarkat.) Gives the
    /// pieces given.
    fn merged_to_siblings(&self, others: &[(usize, Arc<Shadow>)], in_page: usize, bytes: &[u8], now: u64, stamps: &[(usize, u64, bool)]) -> u64 {
        let mut given = 0;
        for (page, s) in others {
            let Some(&(_, before, true)) = stamps.iter().find(|t| t.0 == *page) else {
                continue;
            };
            let v_from = page * PAGE + in_page;
            let v_to = v_from + bytes.len();
            let (s_start, s_end) = (s.start as usize, (s.start + s.len) as usize);
            let (lo, hi) = (v_from.max(s_start), v_to.min(s_end));
            if lo >= hi {
                continue;
            }
            let Ok(pending) = s.pending.try_lock() else {
                continue;
            };
            if pending.iter().any(|&(a, e)| a < hi && e > lo) {
                continue;
            }
            let mut copied = s.copied.lock().unwrap_or_else(|e| e.into_inner());
            let Some(taken) = page.checked_sub(s_start / PAGE).and_then(|i| copied.get_mut(i)) else {
                continue;
            };
            if page_stale(*taken, before) {
                continue;
            }
            // SAFETY: `[lo, hi)` lies inside the copy's range and inside the
            // merged stretch; no card write is pending there (its pending
            // list is held), and its page stamps are held across the copy.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr().add(lo - v_from), s.data.add(lo - s_start), hi - lo);
            }
            s.changed(lo - s_start, hi - s_start);
            s.card_changed(lo - s_start, hi - s_start);
            *taken = if *taken & ECHO_BIT != 0 { now } else { (*taken).max(now) };
            given += 1;
        }
        given
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory) of
    /// `[from, to)` of the copy that differ from `before` (the bytes from
    /// `from` on), as (offset, bytes) in order; compared on several threads
    /// when the range is big.
    fn differing(&self, from: usize, to: usize, before: &[u8]) -> Vec<(usize, usize)> {
        let (start, data) = (self.start as usize, self.data as usize);
        let scan = |a: usize, b: usize| -> Vec<(usize, usize)> {
            let mut found = Vec::new();
            let mut at = a;
            while at < b {
                let n = (PIECE - (start + at) % PIECE).min(b - at);
                // SAFETY: inside the mapping, which nothing writes while a
                // submission's results are compared.
                let host = unsafe { std::slice::from_raw_parts((data + at) as *const u8, n) };
                if host != &before[at - from..at - from + n] {
                    found.push((at, n));
                }
                at += n;
            }
            found
        };
        const PER_THREAD: usize = 16 << 20;
        let threads = ((to - from) / PER_THREAD).clamp(1, 8);
        if threads == 1 {
            return scan(from, to);
        }
        // Cut on piece boundaries, so that every thread sees whole pieces.
        let cut = |i: usize| {
            if i == threads {
                return to;
            }
            let at = from + (to - from) / threads * i;
            // (saturating: near the copy's start, the piece `at` lies in may
            // begin before the copy does)
            at.saturating_sub((start + at) % PIECE).max(from)
        };
        let scan = &scan;
        std::thread::scope(|s| {
            let parts: Vec<_> = (0..threads)
                .map(|i| {
                    let (a, b) = (cut(i), cut(i + 1));
                    s.spawn(move || scan(a, b))
                })
                .collect();
            parts
                .into_iter()
                .flat_map(|part| match part.join() {
                    Ok(found) => found,
                    Err(panic) => std::panic::resume_unwind(panic),
                })
                .collect()
        })
    }

    /// After [`Shadow::copy_back`] of a submission's ranges: every submitted
    /// step that declared one of `ranges` (`(address, end)`, as declared) is
    /// done with it (one submission runs at a time), and the snapshot with
    /// the last range.
    ///
    /// With [`relay`] several submissions may hold a range: `ranges` are
    /// those of one of them (each once), and a range is done with when the
    /// last submission that declared it is ([`Flights`]).
    pub(crate) fn copy_back_done(&self, ranges: &[(usize, usize)]) {
        if self.place.is_some() {
            return;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if relay() {
            let free = self.flights.lock().unwrap_or_else(|e| e.into_inner()).done(ranges);
            pending.retain(|r| !free.contains(r));
        } else {
            pending.retain(|r| !ranges.contains(r));
        }
        if !pending.is_empty() || self.card.is_some() {
            return;
        }
        if keeps() {
            // Kept for the next submission, if it is worth it (a megabyte
            // or more) and there is room.
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if !kept.1 && self.len >= 1 << 20 {
                if KEPT_BYTES.fetch_add(self.len, Ordering::Relaxed) + self.len <= kept_most() {
                    kept.1 = true;
                } else {
                    KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
                }
            }
            if kept.1 {
                return;
            }
            // Given back: nothing of it is current next time. (The lock
            // on the pieces ends here: `copy_back` takes it while it holds
            // the snapshot's.)
            kept.0.clear();
        }
        if let Some(bytes) = self.before.lock().unwrap_or_else(|e| e.into_inner()).take() {
            give_back(bytes);
        }
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
    /// [`Shadow::differing`] cuts them) that hold offsets `[from, to)` of
    /// the copy; `from < to`.
    fn pieces(&self, from: usize, to: usize) -> std::ops::Range<usize> {
        pieces_of(self.start as usize, from, to)
    }

    /// The offsets in the copy that piece `piece` holds.
    fn piece(&self, piece: usize) -> (usize, usize) {
        piece_at(self.start as usize, self.len as usize, piece)
    }

    /// The copy's bytes at offsets `[from, to)` change: a kept snapshot is
    /// not current there any more.
    fn changed(&self, from: usize, to: usize) {
        if !keeps() || from >= to {
            return;
        }
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if kept.0.is_empty() {
            return;
        }
        for piece in self.pieces(from, to) {
            kept.0[piece] = false;
        }
    }

    /// Whether shaders of a submission not yet copied back may be writing
    /// the copy.
    pub(crate) fn writes_pending(&self) -> bool {
        !self.pending.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Whether shaders of a submission not yet copied back may be writing
    /// title memory `[address, address + len)` of the copy.
    pub(crate) fn writes_pending_at(&self, address: usize, len: usize) -> bool {
        let end = address.saturating_add(len);
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(from, to)| from < end && address < to)
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would leave
    /// title bytes behind: a range shaders may be writing holds a page the
    /// title wrote since the copy last took it. The answer comes from the
    /// write-watch journal alone, as the submission's one asking left it
    /// (`crate::watch::asked`); where the journal cannot say (memory not
    /// write-watched, a range not asked about) it is yes. A page the copy
    /// never took whole counts as written if the title ever wrote it.
    ///
    /// For submissions sent to the card without a wait
    /// (`crate::host::late`): the ranges are those of flights in the air,
    /// which are then settled before this refresh.
    pub(crate) fn stale_under_writes(&self, address: usize, len: usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return true;
        }
        let base = start / PAGE;
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        busy.into_iter().any(|(a, e)| match crate::watch::asked(a, e) {
            Some((_, written)) => !stale_pages_in(base, &copied, a, e, &written).is_empty(),
            None => true,
        })
    }

    /// Where [`Shadow::stale_under_writes`] says yes: puts the bytes the
    /// title changed into the copy, in the ranges shaders may be writing,
    /// and only those bytes, so that what the shaders write beside them
    /// stays (`crate::host::late_exact`). For each page of such a range
    /// that the title wrote since the copy last took it, title memory as
    /// it is now is compared with what the copy held when the range was
    /// given to the shaders: the copy's CPU side for a copy in the card's
    /// memory (the changed runs go up before the next submission, each a
    /// copy of its own bytes, `runs_left` of them at most), the snapshot
    /// for the others (the changed bytes go into the copy and into the
    /// snapshot, so the compare after the card ran takes them for the
    /// title's and not the shaders').
    ///
    /// Whether the caller must still settle the flights: the journal
    /// cannot say what was written, a snapshot is missing, or `runs_left`
    /// ran out. Pages done before that stay done.
    pub(crate) fn merge_under_writes(&self, address: usize, len: usize, runs_left: &mut usize) -> bool {
        #[cfg(feature = "diagnostics")]
        let _reads_as = crate::backreads::reading_as(crate::backreads::UNDER, self.id);
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            MERGE_GAVE_UP[0].fetch_add(1, Ordering::Relaxed);
            return true;
        }
        let base = start / PAGE;
        let mut title = vec![0u8; PAGE];
        for (a, e) in busy {
            // As the refresh itself asks (`update_free`): the journal if
            // the submission's asking covered the range, else the kernel,
            // else the guards. The journal alone said nothing for copies
            // of view memory, which is guarded and not write-watched, and
            // those were all of run 99's cases: the flights were settled
            // 4-5 times a frame for "0 pages looked at".
            let Some((now, written)) = crate::watch::writes(a, e, true) else {
                MERGE_GAVE_UP[1].fetch_add(1, Ordering::Relaxed);
                return true;
            };
            // With each, when the copy took it (`VICTORY_MERGE_PIECES`: the journal may then name the pieces
            // written since; asked after the copy's lock is let go).
            let stale: Vec<(usize, u64)> = {
                let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                stale_pages_in(base, &copied, a, e, &written)
                    .into_iter()
                    .map(|page| (page, copied.get(page - base).copied().unwrap_or(0)))
                    .collect()
            };
            for (page, taken) in stale {
                const KERNEL_PAGE: usize = 4096;
                let (page_lo, page_hi) = ((page * PAGE).max(a), ((page + 1) * PAGE).min(e));
                if page_lo >= page_hi {
                    continue;
                }
                // What of the page is looked at: all of it, or with `VICTORY_MERGE_PIECES` the stretches of 4 KiB
                // pages that hold everything the title wrote since the copy took the page
                // (`crate::watch::written_pieces`; a stamp with the echo mark is not a taking that rule covers).
                // The journal is asked with the copy's lock let go.
                let pieces = if taken & ECHO_BIT == 0 { crate::watch::written_pieces(page, taken) } else { None };
                // `VICTORY_MERGE_PIECES=check`: the page whole after all, and what the look finds changed held
                // against the 4 KiB pages named (`check_named`).
                let named = pieces.filter(|_| crate::watch::merge_pieces_check());
                let (stretches, count) = match pieces {
                    Some(mask) if named.is_none() => {
                        MERGE_PIECES[0].fetch_add(1, Ordering::Relaxed);
                        MERGE_PIECES[1].fetch_add(u64::from(mask.count_ones()), Ordering::Relaxed);
                        piece_runs(mask)
                    }
                    _ => ([(0, PAGE / KERNEL_PAGE); 8], 1),
                };
                if named.is_some() {
                    MERGE_CHECK[0].fetch_add(1, Ordering::Relaxed);
                }
                // With `VICTORY_MERGE_PARTS`: a page the range holds only in part is never noted taken below. What
                // the look took of it since its last write is noted instead ([`Shadow::looked`]), and only the rest
                // is looked at; with `=check` all of it, and what is found in the noted part is held against the
                // note. (`spans`: the stretches of title memory looked at.)
                let whole = (page * PAGE).max(start) >= a && ((page + 1) * PAGE).min(end) <= e;
                let parts_mode = if whole || pieces.is_some() { 0 } else { merge_parts_mode() };
                let (mut spans, mut spans_n) = ([(0usize, 0usize); 8], 0);
                let (mut noted, mut noted_parts, mut write) = (0, Vec::new(), 0);
                if parts_mode != 0 {
                    write = written.binary_search_by_key(&page, |&(p, _)| p).map_or(0, |i| written[i].1);
                    (noted, noted_parts) = self.looked_of(page, write);
                    let (missing, kept) = parts_missing(&noted_parts, page_lo, page_hi, &mut spans);
                    MERGE_PARTS[0].fetch_add(1, Ordering::Relaxed);
                    MERGE_PARTS[if missing == 0 { 1 } else { 3 }].fetch_add(1, Ordering::Relaxed);
                    MERGE_PARTS[2].fetch_add(kept as u64, Ordering::Relaxed);
                    MERGE_PARTS[4].fetch_add((page_hi - page_lo - kept) as u64, Ordering::Relaxed);
                    if parts_mode == 1 {
                        if missing == 0 {
                            continue;
                        }
                        spans_n = missing;
                    }
                }
                if spans_n == 0 {
                    for &(first, past) in &stretches[..count] {
                        spans[spans_n] = ((page * PAGE + first * KERNEL_PAGE).max(page_lo), (page * PAGE + past * KERNEL_PAGE).min(page_hi));
                        spans_n += 1;
                    }
                }
                // The lock of the copy's reference (the snapshot, or the
                // CPU's side of a copy in the card's memory), from before
                // title memory is read until the title's bytes are in: with
                // the copy-back on its own thread ([`relay`]) that thread
                // puts what the card wrote into title memory and into the
                // reference under the same lock, and a page read before
                // such a merge and compared after it would take the card's
                // bytes for the title's. (Once a page, also by pieces.)
                let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
                let mut all_read = true;
                for &(lo, hi) in &spans[..spans_n] {
                    if lo >= hi {
                        continue;
                    }
                    let n = hi - lo;
                    let title = &mut title[..n];
                    // A page that is not there is left as it is, and looked at
                    // again next time.
                    if !crate::host::read_into(lo as *const u8, title) {
                        all_read = false;
                        break;
                    }
                    MERGED[0].fetch_add(1, Ordering::Relaxed);
                    let at = lo - start;
                    if self.card.is_some() {
                        // SAFETY: inside the mapping of the copy's CPU side,
                        // which only the submitting thread writes.
                        let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                        let changed = changed_runs(title, held);
                        if let Some(mask) = named {
                            check_named(page, lo, &changed, mask, taken);
                        }
                        if parts_mode == 2 && !noted_parts.is_empty() {
                            self.check_looked(page, lo, &changed, &noted_parts, write);
                        }
                        let runs = joined_over(changed, merge_gap());
                        if runs.len() > *runs_left {
                            MERGE_GAVE_UP[2].fetch_add(1, Ordering::Relaxed);
                            return true;
                        }
                        *runs_left -= runs.len();
                        for (r, m) in runs {
                            held[r..r + m].copy_from_slice(&title[r..r + m]);
                            self.card_changed(at + r, at + r + m);
                            MERGED[1].fetch_add(1, Ordering::Relaxed);
                            MERGED[2].fetch_add(m as u64, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            census_add(self.id, 2, m as u64);
                        }
                    } else {
                        let Some(snapshot) = before.as_mut() else {
                            MERGE_GAVE_UP[3].fetch_add(1, Ordering::Relaxed);
                            return true;
                        };
                        // SAFETY: the snapshot's allocation holds the copy's
                        // bytes at the copy's offsets (`writing`), and these
                        // are in a declared range.
                        let held = unsafe { std::slice::from_raw_parts_mut(snapshot.as_mut_ptr().add(at), n) };
                        let changed = changed_runs(title, held);
                        if let Some(mask) = named {
                            check_named(page, lo, &changed, mask, taken);
                        }
                        if parts_mode == 2 && !noted_parts.is_empty() {
                            self.check_looked(page, lo, &changed, &noted_parts, write);
                        }
                        for (r, m) in changed {
                            // SAFETY: inside the copy's mapping. The card may be
                            // writing the copy beside these bytes; they are
                            // written here and nothing around them.
                            unsafe { std::ptr::copy_nonoverlapping(title.as_ptr().add(r), self.data.add(at + r), m) };
                            held[r..r + m].copy_from_slice(&title[r..r + m]);
                            MERGED[1].fetch_add(1, Ordering::Relaxed);
                            MERGED[2].fetch_add(m as u64, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            census_add(self.id, 2, m as u64);
                        }
                    }
                }
                drop(before);
                if !all_read {
                    continue;
                }
                if parts_mode != 0 {
                    // All of the range's part of the page is in the copy as of this asking, or of the page's last
                    // write if that one is later (the rule of [`Shadow::take_part`]).
                    self.looked_now(page, (page_lo, page_hi), noted.max(now).max(write), noted_parts);
                    continue;
                }
                // Taken, if the range holds all of the page that is in the
                // copy; else the rest of it is the refresh's, which notes
                // only whole pages, and the page is looked at again. (By
                // pieces: every 4 KiB page the title wrote since was put
                // in; the others are as the copy took them.)
                if (page * PAGE).max(start) >= a && ((page + 1) * PAGE).min(end) <= e {
                    let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(at) = copied.get_mut(page - base) {
                        *at = now;
                    }
                }
            }
        }
        false
    }

    /// With `VICTORY_MERGE_PARTS`: the note of what the look under flights took of page `page`: its asking, and
    /// the stretches it holds if the journal's last write of the page (`write`) is no later than that asking;
    /// none if the page was found written since, or has no note.
    fn looked_of(&self, page: usize, write: u64) -> (u64, Vec<(usize, usize)>) {
        if self.looked_held.load(Ordering::Relaxed) == 0 {
            return (0, Vec::new());
        }
        match self.looked.lock().unwrap_or_else(|e| e.into_inner()).get(&page) {
            Some((noted, parts)) if write <= *noted => (*noted, parts.clone()),
            Some((noted, _)) => (*noted, Vec::new()),
            None => (0, Vec::new()),
        }
    }

    /// With `VICTORY_MERGE_PARTS`: the look took `[a, b)` of page `page`, beside the stretches `parts` its note
    /// held ([`Shadow::looked_of`]); all of them are current as of asking `through`.
    fn looked_now(&self, page: usize, (a, b): (usize, usize), through: u64, mut parts: Vec<(usize, usize)>) {
        parts_join(&mut parts, a, b);
        if self.looked.lock().unwrap_or_else(|e| e.into_inner()).insert(page, (through, parts)).is_none() {
            self.looked_held.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// `VICTORY_MERGE_PARTS=check`: a look at title memory from `lo` on found the runs `changed` (offset, bytes)
    /// to differ from what the copy held, and `noted` are the stretches of page `page` the switch would not have
    /// looked at. A run that reaches into one of them is a write the title made since the note: explained if the
    /// watch has yet to tell of it (the kernel holds one of its 4 KiB pages as written since it was last asked;
    /// or the memory is a view and the guards do not hold its block clean; or the journal has noted the page
    /// again since the look's list was read, `write` being what the list said), asked again a millisecond on as
    /// [`Shadow::part_check`] does. Otherwise the switch would have left those bytes out of the copy: counted and
    /// said.
    fn check_looked(&self, page: usize, lo: usize, changed: &[(usize, usize)], noted: &[(usize, usize)], write: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        const KERNEL_PAGE: usize = 4096;
        MERGE_PARTS[5].fetch_add(1, Relaxed);
        for &(r, m) in changed {
            for &(pa, pb) in noted {
                let (x, y) = ((lo + r).max(pa), (lo + r + m).min(pb));
                if x >= y {
                    continue;
                }
                let told = || {
                    let kernel: Vec<Option<bool>> =
                        (x / KERNEL_PAGE..y.div_ceil(KERNEL_PAGE)).map(|k| crate::watch::written_since(k * KERNEL_PAGE)).collect();
                    kernel.contains(&Some(true)) || (kernel.contains(&None) && !crate::watch::clean(page)) || crate::watch::last_write(page) > write
                };
                let under_way = told() || {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                    told()
                };
                if under_way {
                    MERGE_PARTS[7].fetch_add(1, Relaxed);
                    continue;
                }
                let n = MERGE_PARTS[6].fetch_add(1, Relaxed) + 1;
                if n <= 8 || n.is_multiple_of(256) {
                    tracing::warn!(
                        "VICTORY_MERGE_PARTS=check: title bytes changed in a part of a page the switch would not have looked \
                         at, and the watch has no write to tell of: copy {:#x}+{:#x}, {} bytes at {x:#x} in the noted part \
                         {pa:#x}..{pb:#x} of page {:#x}; the journal's last write of the page {write}; {n} such so far",
                        self.start,
                        self.len,
                        y - x,
                        page * PAGE
                    );
                }
            }
        }
    }

    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        // In place: the card reads title memory itself.
        if self.place.is_some() {
            return 0;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return 0;
        }
        #[cfg(feature = "diagnostics")]
        {
            census_add(self.id, 0, 1);
            census_add(self.id, 1, (to - from) as u64);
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
            // The light refresh (`VICTORY_LIGHT_REFRESH`): nothing of the
            // range was written that the copy does not hold, and the
            // journal says so with nothing asked.
            if crate::watch::light() && self.nothing_new(from, to) {
                self.refresh_check(from, to);
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from) as u64);
                }
                return 0;
            }
            // The counter of fps41 round 8: copied nothing or something,
            // and (with `VICTORY_REFRESH_COUNT=1`) whether it was known
            // unchanged before asking. Looked at before the asking, which
            // changes the guards and the journal.
            #[cfg(feature = "diagnostics")]
            let (asking, known) = (std::time::Instant::now(), refresh_count() && self.unchanged_known(from, to));
            // The asking, and the journal's last writes of the range. With `VICTORY_JOURNAL_TABLES=1`: the asking
            // alone, then from the journal's tables only the pages this copy has to hear of
            // (`crate::watch::newer`), read under the copy's lock. `=check` goes by the whole list as ever and has
            // `newer` hold its own answer against the tree's.
            let tables = crate::watch::journal_tables();
            let asked = if tables && !crate::watch::journal_tables_check() {
                crate::watch::asking(from, to, true).map(|now| {
                    let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                    (now, crate::watch::newer(from, to, self.start as usize / PAGE, &copied))
                })
            } else {
                crate::watch::writes(from, to, true)
            };
            if let Some((now, written)) = asked {
                if tables && crate::watch::journal_tables_check() {
                    let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                    crate::watch::newer(from, to, self.start as usize / PAGE, &copied);
                }
                self.watched.store(1, Ordering::Relaxed);
                // With `VICTORY_DIRTY_4K`: the 4 KiB pages the kernel found, read before the copy's lock.
                let subs = crate::watch::subpages(from, to);
                let copied = self.copy_stale(from, to, now, &written, &subs);
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    let us = asking.elapsed().as_micros() as u64;
                    if copied == 0 {
                        add(C::RefreshNone, 1);
                        add(C::RefreshNoneUs, us);
                        if known {
                            add(C::RefreshKnown, 1);
                            add(C::RefreshKnownUs, us);
                        }
                    } else {
                        add(C::RefreshSome, 1);
                        add(C::RefreshSomeUs, us);
                    }
                }
                self.refresh_check(from, to);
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
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::WholeBytes, (to - from) as u64);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        self.copy(from, to);
        #[cfg(feature = "diagnostics")]
        crate::copystat::whole(from, to - from, started.elapsed().as_micros() as u64);
        to - from
    }

    /// Whether a refresh of `[from, to)` would copy nothing, known before
    /// asking (`crate::watch::unchanged_known`); `false` for a copy not
    /// known to be watched yet.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    fn unchanged_known(&self, from: usize, to: usize) -> bool {
        if self.watched.load(Ordering::Relaxed) != 1 {
            return false;
        }
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        crate::watch::unchanged_known(from, to, self.start as usize / PAGE, &copied)
    }

    /// Whether [`Shadow::update_free`] of `[from, to)` would copy nothing,
    /// known without asking the kernel or the guards
    /// (`crate::watch::nothing_new`): the memory is watched, every page of
    /// the range was taken, and none was noted written after it was.
    /// `false` if the refresh would have to ask.
    fn nothing_new(&self, from: usize, to: usize) -> bool {
        if self.watched.load(Ordering::Relaxed) != 1 {
            return false;
        }
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let base = self.start as usize / PAGE;
        if crate::watch::nothing_new(from, to, base, &copied) {
            return true;
        }
        if !refresh_parts() || self.parts_held.load(Ordering::Relaxed) == 0 {
            return false;
        }
        // With `VICTORY_REFRESH_PARTS`: the range's first and last page, where the range holds only a part of them
        // and that part is noted ([`Shadow::take_part`]), are asked about by the note's asking, as a page is by
        // its own; the pages between by their own, as ever.
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (first, last) = (from / PAGE, (to - 1) / PAGE);
        let (mut a, mut b) = (from, to);
        {
            let parts = self.parts.lock().unwrap_or_else(|e| e.into_inner());
            for page in [first, last] {
                let (lo, hi) = ((page * PAGE).max(start), ((page + 1) * PAGE).min(end));
                let (pa, pb) = (lo.max(from), hi.min(to));
                // All of the page, or out of the question already (one page is both ends).
                if (pa, pb) == (lo, hi) || pa < a || pb > b {
                    continue;
                }
                let Some((noted, held)) = parts.get(&page) else {
                    continue;
                };
                if !held.iter().any(|&(ha, hb)| ha <= pa && pb <= hb) {
                    continue;
                }
                if !crate::watch::nothing_new(page * PAGE, (page + 1) * PAGE, page, &[*noted]) {
                    return false;
                }
                // Held and current: out of the question about the pages' own notes.
                if page == first {
                    a = (page + 1) * PAGE;
                }
                if page == last {
                    b = page * PAGE;
                }
            }
        }
        if (a, b) == (from, to) {
            return false;
        }
        let same = a >= b || crate::watch::nothing_new(a, b, base, &copied);
        if same {
            REFRESH_PARTS[6].fetch_add(1, Ordering::Relaxed);
        }
        same
    }

    /// Diagnostic (`VICTORY_REFRESH_CHECK=1`; off by default): after a
    /// refresh of `[from, to)` that trusted the write watch or the guards,
    /// the first 256 bytes of every 64 KiB block of it are read from title
    /// memory and compared with the copy. A block that differs on three
    /// refreshes in a row was changed with nothing to tell of it (a write
    /// through another view of its pages, as DirectStorage's page
    /// destinations make) and the card reads old bytes there: said with
    /// the copy and the address. One that differs once is a write of the
    /// title's that arrived between the refresh and the look.
    fn refresh_check(&self, from: usize, to: usize) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_CHECK").is_some_and(|v| v == "1")) {
            return;
        }
        const SAMPLE: usize = 256;
        // Blocks found differing: how many refreshes in a row.
        static DIFFERING: Mutex<Option<std::collections::HashMap<usize, u32>>> = Mutex::new(None);
        static SAID: AtomicU64 = AtomicU64::new(0);
        let start = self.start as usize;
        let mut title = [0u8; SAMPLE];
        let mut at = from;
        while at < to {
            let n = SAMPLE.min(to - at);
            if crate::host::read_into(at as *const u8, &mut title[..n]) {
                // SAFETY: `[from, to)` lies inside the buffer (`update`),
                // so these bytes are inside the copy's mapping.
                let copy = unsafe { std::slice::from_raw_parts(self.data.add(at - start).cast_const(), n) };
                let mut map = DIFFERING.lock().unwrap_or_else(|e| e.into_inner());
                let map = map.get_or_insert_with(Default::default);
                if copy == &title[..n] {
                    map.remove(&at);
                } else {
                    let times = map.entry(at).or_insert(0);
                    *times += 1;
                    if *times == 3 {
                        let said = SAID.fetch_add(1, Ordering::Relaxed) + 1;
                        if said <= 64 || said.is_power_of_two() {
                            tracing::warn!(
                                said,
                                copy = self.id,
                                copy_start = format_args!("{start:#x}"),
                                copy_bytes = self.len,
                                address = format_args!("{at:#x}"),
                                refreshed = format_args!("{from:#x}..{to:#x}"),
                                on_the_card = self.card.is_some(),
                                window = self.window,
                                "a host copy of title memory is stale after its refresh, three times in a row:                                  the memory changed with nothing to tell of it (VICTORY_REFRESH_CHECK=1)"
                            );
                        }
                    }
                }
            }
            // The first bytes of the next 64 KiB block.
            at = (at / PAGE + 1) * PAGE;
        }
    }

    /// Copies the pages of `[from, to)` written after their last copy
    /// (`written`: last writes by page, in page order; `now`: this
    /// asking), whole pages within the buffer.
    ///
    /// `subs` ([`crate::watch::subpages`], `VICTORY_DIRTY_4K`): for a page the kernel's write watch found written,
    /// the 4 KiB pages its last asking found and the asking before that which found the page written. A copy that
    /// took the page at or after that earlier asking copies only those 4 KiB pages: the others have not been written
    /// since it took them (`crate::watch::dirty4k`).
    fn copy_stale(&self, from: usize, to: usize, now: u64, written: &[(usize, u64)], subs: &[(usize, u64, u64, u16)]) -> usize {
        const KERNEL_PAGE: usize = 4096;
        let narrow = !subs.is_empty() && crate::watch::dirty4k();
        let parts = refresh_parts_mode();
        let base = self.start as usize / PAGE;
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let mut writes = written.iter().peekable();
        let mut subs = subs.iter().peekable();
        let (mut bytes, mut run): (_, Option<usize>) = (0, None);
        let last = (to - 1) / PAGE;
        for page in from / PAGE..=last {
            let write = match writes.peek() {
                Some(&&(p, w)) if p == page => {
                    writes.next();
                    w
                }
                _ => 0,
            };
            while subs.peek().is_some_and(|s| s.0 < page) {
                subs.next();
            }
            // The page's entry, if it stands for the asking the refresh was given for the page.
            let sub = subs.peek().filter(|s| s.0 == page && s.1 == write && write != 0).map(|s| (s.2, s.3));
            let at = &mut copied[page - base];
            if page_stale(*at, write) {
                // (The time the copy took the page, without our echo mark.)
                let taken = *at & !ECHO_BIT;
                // A page only partly in the range is copied in part: it
                // stays stale for the rest.
                let (start, end) = (self.start as usize, (self.start + self.len) as usize);
                let (lo, hi) = ((page * PAGE).max(start), ((page + 1) * PAGE).min(end));
                let whole = lo >= from && hi <= to;
                // Only the 4 KiB pages written since the copy took the page: the asking before the last one that
                // found it written came no later than the copy's taking.
                let found = sub.filter(|&(before, _)| taken != 0 && before <= taken).map(|(_, bits)| bits);
                if crate::watch::dirty4k_kept() {
                    crate::watch::dirty4k_count(found, narrow && found.is_some());
                }
                // With `VICTORY_REFRESH_PARTS`: the part is noted, and not taken again with nothing new
                // ([`Shadow::take_part`]). Such a page is the range's first or its last.
                if parts != 0 && !whole && !(narrow && found.is_some()) {
                    if let Some(first) = run.take() {
                        bytes += self.copy((first * PAGE).max(from), (page * PAGE).min(to));
                    }
                    bytes += self.take_part(page, (lo.max(from), hi.min(to)), (lo, hi), write, now, at, parts == 2);
                    continue;
                }
                #[cfg(feature = "diagnostics")]
                if taken != 0 && census() {
                    self.census_again(page, from, to);
                }
                if whole {
                    *at = now;
                    if parts != 0 {
                        self.part_done(page);
                    }
                }
                if narrow && let Some(bits) = found {
                    if let Some(first) = run.take() {
                        bytes += self.copy((first * PAGE).max(from), (page * PAGE).min(to));
                    }
                    let mut k = 0;
                    while k < PAGE / KERNEL_PAGE {
                        if bits & (1 << k) == 0 {
                            k += 1;
                            continue;
                        }
                        let a = k;
                        while k < PAGE / KERNEL_PAGE && bits & (1 << k) != 0 {
                            k += 1;
                        }
                        let (lo, hi) = ((page * PAGE + a * KERNEL_PAGE).max(from), (page * PAGE + k * KERNEL_PAGE).min(to));
                        if lo < hi {
                            bytes += self.copy(lo, hi);
                        }
                    }
                    continue;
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

    /// With [`refresh_parts`], for [`Shadow::copy_stale`]: page `page` is stale and the refresh holds only `[a, b)`
    /// of it, where `[lo, hi)` is the page within the copy. `write` is the journal's last write of the page (0:
    /// none), `now` the refresh's asking, `stamp` the page's note in `copied` (whose lock the caller holds).
    /// Returns the bytes copied.
    ///
    /// The page's note of parts ([`Shadow::parts`]) stands if the journal's last write of the page is no later
    /// than the note's asking; else nothing of it does. What of `[a, b)` lies in a part noted is not copied, the
    /// rest is, and `[a, b)` joins the parts (with those it touches, as one). All of them are then current as of
    /// this asking, or of the page's last write if that one is later: it is in the journal, so whoever found it
    /// had asked before these bytes are read, and the parts noted before have had nothing found written since.
    /// When the parts are all of the page in the copy, the page is noted taken as of that asking.
    ///
    /// `check` (`VICTORY_REFRESH_PARTS=check`): all of `[a, b)` is copied as without the switch and the page is
    /// never noted; what the switch would have left alone is held against title memory first
    /// ([`Shadow::part_check`]).
    #[allow(clippy::too_many_arguments)]
    fn take_part(&self, page: usize, (a, b): (usize, usize), (lo, hi): (usize, usize), write: u64, now: u64, stamp: &mut u64, check: bool) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        if a >= b {
            return 0;
        }
        REFRESH_PARTS[0].fetch_add(1, Relaxed);
        #[cfg(feature = "diagnostics")]
        let again = *stamp & !ECHO_BIT != 0 && census();
        let mut parts = self.parts.lock().unwrap_or_else(|e| e.into_inner());
        let (noted, mut held) = match parts.get_mut(&page) {
            Some(note) => {
                let mut held = std::mem::take(&mut note.1);
                // Found written since the note's asking: nothing of it stands.
                if write > note.0 {
                    held.clear();
                }
                (note.0, held)
            }
            None => (0, Vec::new()),
        };
        // What the note holds of `[a, b)` is left alone, what lies between is copied.
        let (mut bytes, mut kept, mut at) = (0, 0, a);
        let missing = |from: usize, to: usize, bytes: &mut usize| {
            if from < to && !check {
                #[cfg(feature = "diagnostics")]
                if again {
                    self.census_again(page, from, to);
                }
                *bytes += self.copy(from, to);
            }
        };
        for &(pa, pb) in &held {
            if pb <= at {
                continue;
            }
            if pa >= b {
                break;
            }
            missing(at, pa, &mut bytes);
            let (ka, kb) = (pa.max(at), pb.min(b));
            kept += kb - ka;
            if check {
                self.part_check(page, ka, kb, write, noted);
            }
            at = kb;
        }
        missing(at, b, &mut bytes);
        if check {
            bytes += self.copy(a, b);
        }
        // (With `check` the counts are of what the switch would have done.)
        let fresh = (b - a) - kept;
        REFRESH_PARTS[if fresh == 0 { 1 } else { 3 }].fetch_add(1, Relaxed);
        REFRESH_PARTS[2].fetch_add(kept as u64, Relaxed);
        REFRESH_PARTS[4].fetch_add(fresh as u64, Relaxed);
        // `[a, b)` joins the parts: one with those it touches.
        let (mut na, mut nb) = (a, b);
        held.retain(|&(pa, pb)| {
            let touches = pa <= b && a <= pb;
            if touches {
                (na, nb) = (na.min(pa), nb.max(pb));
            }
            !touches
        });
        if held.len() >= PARTS_MOST {
            held.clear();
        }
        held.insert(held.partition_point(|&(pa, _)| pa < na), (na, nb));
        let through = noted.max(now).max(write);
        if !check && held[..] == [(lo, hi)] {
            // All of the page that is in the copy: taken, as a refresh of the whole page notes it.
            *stamp = through;
            if parts.remove(&page).is_some() {
                self.parts_held.fetch_sub(1, Relaxed);
            }
            REFRESH_PARTS[5].fetch_add(1, Relaxed);
        } else if parts.insert(page, (through, held)).is_none() {
            self.parts_held.fetch_add(1, Relaxed);
        }
        bytes
    }

    /// A refresh took page `page` whole: its note of parts, if it has one, goes ([`Shadow::take_part`]). Under
    /// the lock of `copied`.
    fn part_done(&self, page: usize) {
        use std::sync::atomic::Ordering::Relaxed;
        if self.parts_held.load(Relaxed) != 0 && self.parts.lock().unwrap_or_else(|e| e.into_inner()).remove(&page).is_some() {
            self.parts_held.fetch_sub(1, Relaxed);
        }
    }

    /// `VICTORY_REFRESH_PARTS=check`: `[a, b)` of page `page` is held by the page's note of parts (current as of
    /// asking `noted`), and with the switch on the refresh would not copy it. Title memory there is read and held
    /// against the copy. If they differ, a write the watch has yet to tell of explains it: the kernel holds one of
    /// the part's 4 KiB pages as written since it was last asked, or the memory is a view and the guards do not
    /// hold its block clean, or the journal has noted the page again since the refresh's list was read (`write`
    /// is what the list said). That write makes the part stale at the asking that finds it, with the switch too.
    /// A difference with none of those, a millisecond on too, is a part the switch would have left stale: counted
    /// and said.
    ///
    /// Not read: a copy in a GPU upload heap or in place (no CPU side to read at speed).
    fn part_check(&self, page: usize, a: usize, b: usize, write: u64, noted: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        const KERNEL_PAGE: usize = 4096;
        if self.uploaded != 0 || self.place.is_some() {
            return;
        }
        let start = self.start as usize;
        let mut title = vec![0u8; b - a];
        if !crate::host::read_into(a as *const u8, &mut title) {
            return;
        }
        REFRESH_PARTS[7].fetch_add(1, Relaxed);
        // SAFETY: inside the copy's mapping, read only; a refresh's range is free of shader writes.
        let held = unsafe { std::slice::from_raw_parts(self.data.add(a - start).cast_const(), b - a) };
        if title[..] == *held {
            return;
        }
        let told = || {
            let kernel: Vec<Option<bool>> =
                (a / KERNEL_PAGE..b.div_ceil(KERNEL_PAGE)).map(|k| crate::watch::written_since(k * KERNEL_PAGE)).collect();
            kernel.contains(&Some(true)) || (kernel.contains(&None) && !crate::watch::clean(page)) || crate::watch::last_write(page) > write
        };
        // Asked once more a millisecond on before it counts: a store of ours through a view of our own (another
        // copy's shader writes landing in this memory) is in title memory a moment before the journal hears of it
        // (`Shadow::put_back_own`: the store, then `crate::watch::wrote_own`).
        let under_way = told() || {
            std::thread::sleep(std::time::Duration::from_millis(1));
            told()
        };
        if under_way {
            REFRESH_PARTS[9].fetch_add(1, Relaxed);
            return;
        }
        let n = REFRESH_PARTS[8].fetch_add(1, Relaxed) + 1;
        if n <= 8 || n.is_multiple_of(256) {
            let differing = title.iter().zip(held).filter(|(t, h)| t != h).count();
            let first = title.iter().zip(held).position(|(t, h)| t != h).unwrap_or(0);
            tracing::warn!(
                "VICTORY_REFRESH_PARTS=check: a part the switch would not have copied again is not what title memory holds, \
                 and the watch has no write to tell of: copy {:#x}+{:#x}, part {a:#x}..{b:#x} of page {:#x}, {differing} bytes \
                 differ, the first at {:#x}; the journal's last write of the page {write}, the part's note {noted}; {n} such \
                 so far",
                self.start,
                self.len,
                page * PAGE,
                a + first
            );
        }
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy.
    fn copy(&self, from: usize, to: usize) -> usize {
        #[cfg(feature = "diagnostics")]
        let _reads_as = crate::backreads::reading_as(crate::backreads::REFRESH, self.id);
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        #[cfg(feature = "diagnostics")]
        census_add(self.id, 2, to.saturating_sub(from) as u64);
        if self.card.is_some() && from < to && copy_changed() && self.copy_changed(from, to) {
            return to - from;
        }
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let at = unsafe { self.data.add(from - start) };
        crate::host::copy_mapped(at, from as *const u8, to - from, false);
        // After the bytes are in: a snapshot taken meanwhile is not current.
        self.changed(from - start, to - start);
        self.card_changed(from - start, to - start);
        to - from
    }

    /// [`Shadow::copy`] for a copy in the card's memory, with
    /// [`copy_changed`]: title memory `[from, to)` (inside the buffer) is
    /// read beside the copy's CPU side and only the stretches that differ
    /// are stored there and noted for the card. False with nothing done if
    /// title memory could not be read whole (the caller copies as before).
    fn copy_changed(&self, from: usize, to: usize) -> bool {
        thread_local! {
            static NOW: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let (start, n) = (self.start as usize, to - from);
        NOW.with(|now| {
            let mut now = now.borrow_mut();
            if now.len() < n {
                now.resize(n, 0);
            }
            if !crate::host::read_into(from as *const u8, &mut now[..n]) {
                return false;
            }
            // SAFETY: inside the copy's mapping (`from` and `to` are within
            // the buffer); nothing else writes the CPU side of these bytes
            // while a refresh has them (a refresh is one thread's).
            let held = unsafe { std::slice::from_raw_parts(self.data.add(from - start).cast_const(), n) };
            let stretches = changed_chunks(&now[..n], held, COPY_CHANGED_CHUNK);
            let mut sent = 0;
            for &(at, len) in &stretches {
                // SAFETY: as above; the stretch lies inside both.
                unsafe { std::ptr::copy_nonoverlapping(now.as_ptr().add(at), self.data.add(from - start + at), len) };
                // After the bytes are in: a snapshot taken meanwhile is not current.
                self.changed(from - start + at, from - start + at + len);
                self.card_changed(from - start + at, from - start + at + len);
                sent += len;
            }
            COPY_CHANGED[0].fetch_add(n as u64, Ordering::Relaxed);
            COPY_CHANGED[1].fetch_add(sent as u64, Ordering::Relaxed);
            COPY_CHANGED[2].fetch_add(stretches.len() as u64, Ordering::Relaxed);
            let calls = COPY_CHANGED[3].fetch_add(1, Ordering::Relaxed) + 1;
            if calls.is_multiple_of(65536) {
                tracing::info!(
                    "copies in the card's memory, refreshed by what differs (VICTORY_COPY_CHANGED=1), since the start: {calls} refreshes read {} MB of title memory the title had written to; {} MB of it differed from the copy and went on to the card, in {} stretches",
                    COPY_CHANGED[0].load(Ordering::Relaxed) >> 20,
                    COPY_CHANGED[1].load(Ordering::Relaxed) >> 20,
                    COPY_CHANGED[2].load(Ordering::Relaxed)
                );
            }
            true
        })
    }

    /// Whether shaders read and write this copy in the card's own memory
    /// ([`cards`]).
    pub(crate) fn carded(&self) -> bool {
        self.card.is_some()
    }

    /// The CPU side's bytes at offsets `[from, to)` changed: they go to the
    /// card's side before the next submission.
    fn card_changed(&self, from: usize, to: usize) {
        let Some(card) = &self.card else {
            return;
        };
        if from >= to {
            return;
        }
        let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        let first = dirty.is_empty();
        match dirty.last_mut() {
            Some(last) if from <= last.1 && to >= last.0 => *last = (last.0.min(from), last.1.max(to)),
            _ => dirty.push((from, to)),
        }
        drop(dirty);
        // From none to some: [`card_dirty`] finds the copy in the list. (A
        // copy changed again before its ranges are taken is in it already;
        // one whose ranges the walk took may be in it with nothing to take.)
        if first
            && changed_kept()
            && let Some(me) = card.me.get()
        {
            CHANGED.lock().unwrap_or_else(|e| e.into_inner()).push(me.clone());
        }
    }

    /// Of a copy in the card's memory: the CPU's side (PC memory), the
    /// card side's bytes from before if made yet, and their size.
    pub(crate) fn card_sides(&self) -> Option<(&ID3D12Resource, Option<ID3D12Resource>, u64)> {
        let card = self.card.as_ref()?;
        let before = card.before.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Some((&card.staging, before, card.size))
    }

    /// The bytes of the copy the card's hashes cover: with
    /// `VICTORY_CARD_HASH_LEN=1` the title buffer's own, rounded up to the
    /// hash's 16-byte step; else the copy's whole buffer, as before (the
    /// short form has not run in a game yet, so it is not the default). A copy's buffer is the title
    /// buffer rounded up to 64 KiB, and one thread walked all of a piece: for
    /// a title buffer of 288 bytes, 4,096 steps where 18 hold everything
    /// that can go back to the title (the pieces fetched are cut to the
    /// title buffer too, [`Shadow::card_piece`]). With every title buffer's
    /// copy on the card (`VICTORY_CARD_BUFFERS_MIN_KB=64`) run 275 had 160
    /// more hash passes and 300 more compare passes a frame over such
    /// copies, and the send-and-hash lists took 19.7 ms of the card a frame
    /// where they had taken 10.9.
    pub(crate) fn card_hashed(&self) -> Option<u64> {
        static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let size = self.card.as_ref()?.size;
        if *WHOLE.get_or_init(|| std::env::var_os("VICTORY_CARD_HASH_LEN").is_none_or(|v| v != "1")) {
            return Some(size);
        }
        Some(self.len.next_multiple_of(16).min(size))
    }

    /// Shader writes are declared for a copy in the card's memory: makes
    /// its "before" twin with `make` (bytes to buffer) if it has none.
    /// Whether one was made now: the caller fills it, whole, from the
    /// card's side before the submission's lists run. Without one (no
    /// memory) every piece of a declared range is fetched.
    pub(crate) fn card_make_before(&self, make: impl FnOnce(u64) -> Option<ID3D12Resource>) -> bool {
        let Some(card) = &self.card else {
            return false;
        };
        let mut before = card.before.lock().unwrap_or_else(|e| e.into_inner());
        if before.is_some() {
            return false;
        }
        *before = make(card.size);
        if before.is_some() {
            CARD_BYTES[1].fetch_add(card_hash_bytes(card.size), Ordering::Relaxed);
        }
        before.is_some()
    }

    /// The declared range `[address, end)` as the compare on the card
    /// takes it; `None` if none of it lies in the copy.
    pub(crate) fn card_span(&self, address: usize, end: usize) -> Option<CardSpan> {
        let (from, to) = self.inside(address, end.saturating_sub(address));
        (from < to).then(|| card_span_of(self.start as usize, from, to))
    }

    /// The pieces that hold offsets `[from, to)` of the copy (cut to it),
    /// as the card's hashing takes them.
    pub(crate) fn card_run(&self, from: usize, to: usize) -> CardSpan {
        let to = to.min(self.len as usize);
        card_span_of(self.start as usize, from.min(to.saturating_sub(1)), to)
    }

    /// The offsets of piece `i` of `span` that lie in the span.
    pub(crate) fn card_piece(&self, span: &CardSpan, i: u32) -> (usize, usize) {
        card_piece_of(self.start as usize, self.len as usize, span, i)
    }

    /// The walls trace (`crate::host::walls_trace`): a piece of `fetched`
    /// bytes of this copy came back from the card and `written` of them
    /// went into title memory. Summed per buffer and logged once a frame:
    /// which shader-written buffers the title's CPU could see fresh in
    /// that frame, and how much of each changed.
    pub(crate) fn walls_merged(&self, fetched: usize, written: usize) {
        if !crate::host::walls_trace() {
            return;
        }
        static SEEN: Mutex<(u64, BTreeMap<u64, (u64, u32, u64, u64)>)> = Mutex::new((0, BTreeMap::new()));
        let frame = crate::frame::current();
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.0 != frame {
            let buffers: Vec<String> = seen
                .1
                .iter()
                .map(|(at, v)| format!("{at:#x}+{:#x}: {} pieces, {} fetched, {} written", v.0, v.1, v.2, v.3))
                .take(32)
                .collect();
            if !buffers.is_empty() {
                tracing::info!(
                    frame = seen.0,
                    count = seen.1.len(),
                    buffers = ?buffers,
                    "walls trace: shader-written card buffers merged into title memory in this frame"
                );
            }
            seen.1.clear();
            seen.0 = frame;
        }
        let entry = seen.1.entry(self.start).or_insert((self.len, 0, 0, 0));
        entry.1 += 1;
        entry.2 += fetched as u64;
        entry.3 += written as u64;
    }

    /// After a submission, for a copy in the card's memory: `gpu` is what
    /// the card's side holds at offset `at` on, in a piece the compare
    /// found differing. The bytes shaders wrote (those that differ from the
    /// CPU's side, which is what the card's side held when they started)
    /// go into title memory, from the first to the last of them, as
    /// [`Shadow::copy_back`] puts them; the CPU's side takes the result and
    /// sends it up before the next submission. `title` is scratch memory.
    /// Returns the bytes written to title memory.
    pub(crate) fn card_merge(&self, at: usize, gpu: &[u8], title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_none() || at + gpu.len() > self.len as usize {
            return 0;
        }
        #[cfg(feature = "diagnostics")]
        {
            census_add(self.id, 6, 1);
            census_add(self.id, 7, gpu.len() as u64);
        }
        // SAFETY: inside the mapping (checked above); only the submitting
        // thread writes it.
        let old = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, old) else {
            return 0;
        };
        let last = last_difference(gpu, old).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, old) = (&gpu[first..=last], &mut old[first..=last]);
        title.clear();
        title.resize(n, 0);
        let mut written = 0;
        if crate::host::read_into((start + at) as *const u8, title) {
            // The stretch as read: what the card did not change is the
            // title's, and may have been written again since.
            let as_read = merge_race_on().then(|| title.clone());
            // As in `copy_back`: the card's byte where it is not what it
            // was before the submission, else the title's.
            let mut differs = 0u8;
            for ((t, g), o) in title.iter_mut().zip(gpu).zip(old.iter_mut()) {
                let wrote = if *g != *o { 0xffu8 } else { 0 };
                let merged = (*t & !wrote) | (*g & wrote);
                differs |= merged ^ *t;
                *t = merged;
                *o = merged;
            }
            if differs != 0 {
                crate::host::shaders_write(start + at, &title[..]);
                crate::watch::writing(start + at, n);
                merge_race(as_read.as_deref(), (self.start, self.len), start + at, &title[..], "card");
                crate::host::write_mapped((start + at) as *mut u8, title.as_ptr(), n);
                written = n;
            }
        } else {
            // Title memory is not mapped there: the copy keeps what the
            // card wrote, as before.
            old.copy_from_slice(gpu);
        }
        // The card's side and its "before" take the result.
        self.card_changed(at, at + n);
        written
    }

    /// [`relay`], for a copy in the card's memory: `gpu` is what the
    /// card's side held at offset `at` on when a fetch sent after send
    /// `fetched_after` (`crate::host`'s order of the queue) ran, in a piece
    /// the compare found differing. The bytes that differ from the CPU's
    /// side are what shaders wrote; they go into title memory, from the
    /// first to the last of them, and into the CPU's side. Nothing is sent
    /// up afterwards (the card holds these bytes or newer ones: sending
    /// them up could undo a later flight's write), and the title's other
    /// bytes are left to the refresh.
    ///
    /// Left out: bytes of the CPU's side that hold title bytes the card
    /// had not received when the fetch ran, those still to go up and those
    /// that went up with a later send. There the card's side is the older
    /// one, and taking it for a shader's write would put it over what the
    /// title wrote. Under the CPU side's lock (the snapshot's, which such
    /// a copy has no other use for), as [`Shadow::merge_under_writes`].
    /// `title` is scratch memory. Returns the bytes written to title
    /// memory.
    pub(crate) fn card_merge_relay(&self, at: usize, gpu: &[u8], fetched_after: u64, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        let Some(card) = &self.card else {
            return 0;
        };
        if at + gpu.len() > self.len as usize {
            return 0;
        }
        #[cfg(feature = "diagnostics")]
        {
            census_add(self.id, 6, 1);
            census_add(self.id, 7, gpu.len() as u64);
        }
        let _side = self.before.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: inside the mapping (checked above). The offsets are in a
        // range declared and not done with, which no refresh writes; what
        // does write it (the title's bytes put in under shader writes)
        // holds the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, held) else {
            return 0;
        };
        let last = last_difference(gpu, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, held) = (&gpu[first..=last], &mut held[first..=last]);
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            dirty
                .iter()
                .copied()
                .chain(sent.iter().filter(|s| s.2 > fetched_after).map(|s| (s.0, s.1)))
                .filter(|&(a, b)| a < at + n && b > at)
                .collect()
        };
        title.clear();
        title.resize(n, 0);
        // Who touched the page since its last store is looked at before our
        // own read of it (`VICTORY_BACK_READS`): counted only.
        #[cfg(feature = "diagnostics")]
        let _reads_as = crate::backreads::reading_as(crate::backreads::MERGE, self.id);
        #[cfg(feature = "diagnostics")]
        crate::backreads::before(start + at);
        let mapped = crate::host::read_into((start + at) as *const u8, title);
        // The stretch as read: what the card did not change is the
        // title's, and may have been written again since.
        let as_read = (mapped && merge_race_on()).then(|| title.clone());
        let mut changed = false;
        for (a, b) in outside(at, at + n, skip) {
            let (a, b) = (a - at, b - at);
            // Title memory that is not mapped: the CPU's side keeps what
            // the card wrote, as before; `title` is scratch then.
            changed |= merge_relay(&gpu[a..b], &mut held[a..b], &mut title[a..b]);
        }
        if !mapped || !changed {
            return 0;
        }
        crate::host::shaders_write(start + at, &title[..]);
        if self.put_back_own(start + at, &title[..]) {
            #[cfg(feature = "diagnostics")]
            crate::backreads::stored(self.id, (self.start, self.len), start + at, n, true);
            return n;
        }
        crate::watch::writing(start + at, n);
        merge_race(as_read.as_deref(), (self.start, self.len), start + at, &title[..], "card relay");
        if echo_skip() && self.watched.load(Ordering::Relaxed) != NOT_WATCHED {
            self.write_back_quiet(start + at, n, title);
        } else {
            crate::host::write_mapped((start + at) as *mut u8, title.as_ptr(), n);
            let pages = ((start + at + n).div_ceil(PAGE) - (start + at) / PAGE) as u64;
            ECHO[0].fetch_add(pages, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        crate::backreads::stored(self.id, (self.start, self.len), start + at, n, false);
        n
    }

    /// `VICTORY_ECHO_SKIP`: writes `bytes` into title memory at `addr` (in
    /// this copy, whose CPU side already holds them) so that this copy's
    /// next refresh does not read them in again, send them up and hash them
    /// on the card: our own write would otherwise show as the title's in
    /// the write watch (the echo).
    ///
    /// The kernel is asked just before the write and just after it, and no
    /// other asking may come between (else, as when the memory is not
    /// write-watched, the write is an ordinary one). A page of this copy is
    /// kept current only if it was current before the write (no title write
    /// since its last copy), the second asking found no written kernel page
    /// but the ones our bytes lie in, and those kernel pages read back now
    /// as the CPU side holds them (a title write between our write and the
    /// asking would differ). Its stamp then names exactly that asking
    /// ([`ECHO_BIT`]): any later asking that finds it written makes it
    /// stale again. Every other host copy of these bytes still sees the
    /// pages written and copies them, as before.
    fn write_back_quiet(&self, addr: usize, n: usize, bytes: &[u8]) {
        const KERNEL: usize = 4096;
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (first, last) = (addr / PAGE, (addr + n).div_ceil(PAGE));
        let pages = (last - first) as u64;
        let base = start / PAGE;
        let before = crate::watch::ask_fine(first * PAGE, last * PAGE);
        let fresh: Vec<usize> = match before {
            Some(_) => {
                let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                (first..last)
                    .filter(|&p| p >= base && p - base < copied.len())
                    .filter(|&p| !page_stale(copied[p - base], crate::watch::last_write(p)))
                    .collect()
            }
            None => Vec::new(),
        };
        crate::host::write_mapped(addr as *mut u8, bytes.as_ptr(), n);
        let after = crate::watch::ask_fine(first * PAGE, last * PAGE);
        let kept = match (before, after) {
            (Some((_, r0, _)), Some((now, r1, found))) if r1 == r0 + 1 && !fresh.is_empty() => {
                let (lo, hi) = (addr / KERNEL * KERNEL, (addr + n).div_ceil(KERNEL) * KERNEL);
                let ours = found.iter().all(|&k| k >= lo && k < hi);
                let (lo, hi) = (lo.max(start), hi.min(end));
                let mut now_bytes = vec![0u8; hi.saturating_sub(lo)];
                // SAFETY: `[lo, hi)` lies in the copy's mapping.
                let held = unsafe { std::slice::from_raw_parts(self.data.add(lo - start), now_bytes.len()) };
                if ours && lo < hi && crate::host::read_into(lo as *const u8, &mut now_bytes) && now_bytes == held {
                    let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                    let mut kept = 0u64;
                    for &p in &fresh {
                        if crate::watch::last_write(p) == now {
                            copied[p - base] = now | ECHO_BIT;
                            kept += 1;
                        }
                    }
                    kept
                } else {
                    0
                }
            }
            _ => 0,
        };
        ECHO[0].fetch_add(pages, Ordering::Relaxed);
        ECHO[1].fetch_add(kept, Ordering::Relaxed);
        ECHO[2].fetch_add(pages - kept.min(pages), Ordering::Relaxed);
    }
}

/// `VICTORY_MERGE_PARTS=1` (off by default): the look for the title's bytes under flights' shader writes
/// ([`Shadow::merge_under_writes`]) notes what it took of a page its range holds only in part, and does not look
/// at that again while the journal has nothing newer of the page.
///
/// The look notes a page taken only if the range shaders are writing holds all of the page that is in the copy;
/// "else the rest of it is the refresh's ... and the page is looked at again". Ranges shaders write begin and end
/// anywhere, so their first and last page are mostly held in part, and such a page, once the title wrote it, was
/// read and compared again at every submission for as long as the range stayed with the shaders: 8 submissions a
/// frame in the cell, where the title writes a place once a frame at most. skp has the look at 6.35 ms a frame of
/// the submitting thread for about 150 pages.
///
/// With the switch the copy notes what the look took of such a page and the asking that is current as of
/// (`Shadow::looked`, kept as [`refresh_parts`] keeps a refresh's parts and by the same rule): the next look
/// reads only what is not noted, and nothing if the journal's last write of the page is no later than the note's
/// asking. Whole pages go as before, and so does a page `VICTORY_MERGE_PIECES` names 4 KiB pages for.
///
/// `VICTORY_MERGE_PARTS=check` looks at everything as without the switch and keeps the same notes: a byte the
/// look finds changed in a part the switch would not have looked at, with no write the watch has yet to tell of,
/// is a write the switch would have left out of the copy: counted and said ([`Shadow::check_looked`]).
///
/// 0 off, 1 on, 2 check.
fn merge_parts_mode() -> u8 {
    #[cfg(test)]
    if let Some(mode) = TEST_MERGE_PARTS.get() {
        return mode;
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("VICTORY_MERGE_PARTS").as_deref() {
            Ok("1") => 1,
            Ok("check") => 2,
            _ => 0,
        };
        match mode {
            1 => tracing::info!(
                "the look for title bytes under flights' shader writes notes what it took of a page it holds in part and \
                 does not look at it again with nothing new (VICTORY_MERGE_PARTS=1)"
            ),
            2 => tracing::info!(
                "the look for title bytes under flights' shader writes looks at everything as ever and checks that it finds \
                 nothing changed where it would not have looked (VICTORY_MERGE_PARTS=check)"
            ),
            _ => {}
        }
        mode
    })
}

#[cfg(test)]
thread_local! {
    /// A test's choice for `VICTORY_MERGE_PARTS` (0 off, 1 on, 2 check), for its thread only.
    pub(crate) static TEST_MERGE_PARTS: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_MERGE_PARTS`, since the last line (0 to 4) or since the start (5 to 7): 0 stale pages the look held
/// only in part; 1 those it did not look at at all (all noted); 2 the bytes noted and left alone (of 1 and 3); 3
/// those it looked at; 4 the bytes it looked at; 5 with `=check`, looks over a part that was noted; 6 runs of
/// bytes those found changed inside what was noted with no write the watch had yet to tell of; 7 with such a
/// write.
static MERGE_PARTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// With the frame-rate lines: what `VICTORY_MERGE_PARTS` did per frame over `frames`, and what `=check` found.
pub(crate) fn merge_parts_line(frames: f64) {
    let mode = merge_parts_mode();
    if mode == 0 {
        return;
    }
    let [met, skipped, kept, looked, read] = [0, 1, 2, 3, 4].map(|i| MERGE_PARTS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let [checked, missed, racing] = [5, 6, 7].map(|i| MERGE_PARTS[i].load(Ordering::Relaxed));
    if mode == 2 {
        tracing::info!(
            "the look under flights' parts of stale pages per frame (VICTORY_MERGE_PARTS=check: all looked at as ever): \
             {met:.0} stale pages held only in part; {skipped:.0} of them the switch would not have looked at, {looked:.0} it \
             would ({:.2} MB), {:.2} MB in all left alone; since the start: {checked} looks over a noted part, {missed} \
             runs of bytes found changed in one with no write the watch had yet to tell of (must be 0), {racing} with \
             such a write",
            read / 1e6,
            kept / 1e6
        );
    } else {
        tracing::info!(
            "the look under flights' parts of stale pages per frame (VICTORY_MERGE_PARTS=1): {met:.0} stale pages held \
             only in part; {skipped:.0} of them not looked at, {looked:.0} looked at ({:.2} MB), {:.2} MB in all noted and \
             left alone",
            read / 1e6,
            kept / 1e6
        );
    }
}

/// The stretches of `[a, b)` that none of `held` holds (`held`: in order, none touching, [`PARTS_MOST`] at most),
/// put into `out`: how many, and the bytes of `[a, b)` that `held` does hold.
fn parts_missing(held: &[(usize, usize)], a: usize, b: usize, out: &mut [(usize, usize); 8]) -> (usize, usize) {
    let (mut n, mut kept, mut at) = (0, 0, a);
    for &(pa, pb) in held {
        if pb <= at {
            continue;
        }
        if pa >= b {
            break;
        }
        if pa > at {
            out[n] = (at, pa);
            n += 1;
        }
        kept += pb.min(b) - pa.max(at);
        at = pb.min(b);
    }
    if at < b {
        out[n] = (at, b);
        n += 1;
    }
    (n, kept)
}

/// `[a, b)` joins `held`: one stretch with those it touches, the others as they were, in order. With one more
/// than [`PARTS_MOST`] it alone stays.
fn parts_join(held: &mut Vec<(usize, usize)>, a: usize, b: usize) {
    let (mut na, mut nb) = (a, b);
    held.retain(|&(pa, pb)| {
        let touches = pa <= b && a <= pb;
        if touches {
            (na, nb) = (na.min(pa), nb.max(pb));
        }
        !touches
    });
    if held.len() >= PARTS_MOST {
        held.clear();
    }
    held.insert(held.partition_point(|&(pa, _)| pa < na), (na, nb));
}

/// Whether a refresh notes the part it takes of a stale page, and does not take that part again while the journal
/// has nothing newer of the page (`VICTORY_REFRESH_PARTS=1`; off by default).
///
/// A copy notes when it took each 64 KiB page, and a refresh notes a page only if its range holds all of the page
/// that is in the copy. A submission's refresh of a copy is one range, from the lowest address its lists read to
/// the highest, and around ranges shaders are writing it is the gaps between them: its first and last page are
/// mostly held in part. Such a page, once written (or never taken whole), stayed stale, and its part was copied
/// in again at every refresh, sent up to the card and hashed there, with nothing new in it. The census of the
/// cell (fxnext\cen, c35 with the stack, 2,712 frames): of 1,710 pages a frame brought in that their copy had
/// taken before, 1,170 (45 of the 89 MB brought in) held just what the copy already had; outside four buffers
/// that read their own shader writes back, those pages were 29 KiB each on average, parts of pages. A page never
/// taken whole is not even in that count.
///
/// With the switch the copy notes, for such a page, what it took of it and the asking that is current as of
/// (`Shadow::parts`). The next refresh of the part copies nothing if the journal's last write of the page is no
/// later than that asking; a refresh of more of the page copies what is missing; when the parts are all of the
/// page in the copy, the page is noted taken and the entry goes. The rule is the pages' own ([`page_stale`]):
/// bytes read after an asking are current until a later asking finds the page written.
///
/// `VICTORY_REFRESH_PARTS=check` copies every part as without the switch and keeps the same notes. Where the
/// switch would have copied nothing, title memory is read and held against the copy first. A difference with no
/// write the watch has yet to tell of (the kernel holds none of its 4 KiB pages as written, the guards hold its
/// block clean, and the journal has noted nothing since) is a part the switch would have left stale: counted and
/// said ([`Shadow::part_check`]). For a run of the title before `=1` is trusted.
pub(crate) fn refresh_parts() -> bool {
    refresh_parts_mode() == 1
}

/// Whether the parts are noted at all (`=1` or `=check`): the journal's list for a refresh then names the pages
/// the copy never took whole too (`crate::watch::newer`), for their parts' notes to be held against.
pub(crate) fn refresh_parts_kept() -> bool {
    refresh_parts_mode() != 0
}

/// `VICTORY_REFRESH_PARTS`: 0 off, 1 on, 2 check ([`refresh_parts`]).
fn refresh_parts_mode() -> u8 {
    #[cfg(test)]
    if let Some(mode) = TEST_REFRESH_PARTS.get() {
        return mode;
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("VICTORY_REFRESH_PARTS").as_deref() {
            Ok("1") => 1,
            Ok("check") => 2,
            _ => 0,
        };
        match mode {
            1 => tracing::info!(
                "a refresh notes the part it takes of a stale page and does not take it again with nothing new (VICTORY_REFRESH_PARTS=1)"
            ),
            2 => tracing::info!(
                "refreshes copy the parts of stale pages as ever and check that the parts they would not have copied again \
                 are what title memory holds (VICTORY_REFRESH_PARTS=check)"
            ),
            _ => {}
        }
        mode
    })
}

#[cfg(test)]
thread_local! {
    /// A test's choice for `VICTORY_REFRESH_PARTS` (0 off, 1 on, 2 check), for its thread only.
    pub(crate) static TEST_REFRESH_PARTS: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// [`refresh_parts`], since the last line (0 to 6) or since the start (7 to 9): 0 stale pages a refresh held only
/// in part; 1 those whose part was held already, nothing copied; 2 the bytes held already (of 1 and 3); 3 those
/// that had bytes copied; 4 the bytes copied; 5 pages whose parts came to all of the page (noted taken); 6
/// refreshes that copied nothing, known before asking only by a part's note; 7 parts held against title memory
/// (`=check`); 8 of them not what title memory held, with no write the watch had yet to tell of; 9 with such a
/// write.
static REFRESH_PARTS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// The most parts noted of one page ([`Shadow::take_part`]); one more and the page's note starts again.
const PARTS_MOST: usize = 6;

/// With the frame-rate lines: what [`refresh_parts`] did per frame over `frames`.
pub(crate) fn refresh_parts_line(frames: f64) {
    let mode = refresh_parts_mode();
    if mode == 0 {
        return;
    }
    let [met, held, held_bytes, taken, taken_bytes, whole, quick] =
        [0, 1, 2, 3, 4, 5, 6].map(|i| REFRESH_PARTS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let [checked, stale, racing] = [7, 8, 9].map(|i| REFRESH_PARTS[i].load(Ordering::Relaxed));
    if mode == 2 {
        tracing::info!(
            "refreshes' parts of stale pages per frame (VICTORY_REFRESH_PARTS=check: all copied as ever): {met:.0} stale \
             pages held only in part; of {held:.0} the switch would have copied nothing and of {taken:.0} it would have \
             copied {:.2} MB, {:.2} MB in all left alone; since the start: {checked} parts held against title memory, \
             {stale} of them not what it held with no write the watch had yet to tell of (must be 0), {racing} more with \
             such a write",
            taken_bytes / 1e6,
            held_bytes / 1e6
        );
    } else {
        tracing::info!(
            "refreshes' parts of stale pages per frame (VICTORY_REFRESH_PARTS=1): {met:.0} stale pages held only in part; \
             of {held:.0} nothing was copied and of {taken:.0} {:.2} MB, {:.2} MB in all held already and left alone; \
             {whole:.0} came to all of their page and were noted taken; {quick:.0} refreshes copied nothing, known before \
             asking by a part's note",
            taken_bytes / 1e6,
            held_bytes / 1e6
        );
    }
}

/// In a page's stamp (`Shadow::copied`): the page is current as long as the
/// journal's last write of it is exactly the asking in the other bits
/// ([`Shadow::write_back_quiet`]).
pub(crate) const ECHO_BIT: u64 = 1 << 63;

/// `VICTORY_MERGE_TO_SIBLINGS` (on unless `=0`): what a relay merge
/// stores through a view of our own ([`Shadow::put_back_own`]) also goes
/// into the other current copies that hold those title bytes (fx #1385).
fn merge_to_siblings() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MERGE_TO_SIBLINGS").is_none_or(|v| v != "0"))
}

/// How many copies, nearest first, [`Shadow::siblings_of`] looks through
/// in each table.
const SIBLINGS_NEAR: usize = 32;

/// A page stamped `at` (the asking of its last copy; 0 never copied) is
/// stale if the journal found it written by asking `write` since.
pub(crate) fn page_stale(at: u64, write: u64) -> bool {
    if at & ECHO_BIT != 0 {
        return write != at & !ECHO_BIT;
    }
    at == 0 || write > at
}

/// `VICTORY_ECHO_SKIP=1` (off by default): the relay's write-back of what
/// shaders wrote does not count as the title's write for the copy it came
/// from ([`Shadow::write_back_quiet`]).
fn echo_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_ECHO_SKIP").is_ok_and(|v| v == "1"))
}

/// Since the last frame line: 64 KiB pages the relay wrote back into title
/// memory; of them kept current in their copy (`VICTORY_ECHO_SKIP`); and
/// left to be read in again.
static ECHO: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// [`ECHO`], taken.
pub(crate) fn echo_stats() -> [u64; 3] {
    ECHO.each_ref().map(|e| e.swap(0, Ordering::Relaxed))
}

struct Entry {
    end: u64,
    shadow: Option<Arc<Shadow>>,
}

/// Title buffers by (start address, resource), with their copy once made.
/// Behind a reader-writer lock: everything but [`lookup_tables`] with
/// `VICTORY_LOOKUP_SHARED=1` takes it whole ([`buffers`]), as the one
/// mutex it was.
static BUFFERS: std::sync::RwLock<BTreeMap<(u64, usize), Entry>> = std::sync::RwLock::new(BTreeMap::new());

fn buffers() -> std::sync::RwLockWriteGuard<'static, BTreeMap<(u64, usize), Entry>> {
    BUFFERS.write().unwrap_or_else(|e| e.into_inner())
}

/// The tables shared with other readers ([`lookup_shared`]).
fn buffers_read() -> std::sync::RwLockReadGuard<'static, BTreeMap<(u64, usize), Entry>> {
    BUFFERS.read().unwrap_or_else(|e| e.into_inner())
}

/// `VICTORY_LOOKUP_SHARED=1`: an ask for a buffer's host copy ([`lookup_tables`]) that finds the copy made reads
/// the tables under a lock shared with other asks; only one that must make the copy (a buffer's first use) takes
/// the tables whole, as every ask did before. pf32 (c32, the prologue cell): the title's six recording threads
/// spent 25.7 ms a frame together in `lookup_tables`, 15.9 of it taking the one lock (about 10 blocked or
/// spinning behind each other), and almost every ask finds a copy made. Registrations, releases, the in-place
/// letting go and the census take it whole as before, so [`TABLES_CHANGED`]'s order (counted under the tables'
/// lock) holds: a reader holds the shared lock, which no writer has while it counts. With
/// `VICTORY_LOOKUP_CACHE` too, this serves the asks the threads' memories miss. Off by default.
fn lookup_shared() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LOOKUP_SHARED").is_some_and(|v| v == "1"))
}

/// A title buffer exists at `start` (`len` bytes).
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    let mut map = buffers();
    map.insert(
        (start, resource),
        Entry {
            end: start + len,
            shadow: None,
        },
    );
    // After the insert, with the table's lock still held ([`TABLES_CHANGED`];
    // fork pull request #1245: said before it, a thread that asked between
    // the two kept the old table's answer under the new count for good).
    tables_changed();
}

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    #[cfg(feature = "diagnostics")]
    if census() {
        CENSUS_MADE.lock().unwrap_or_else(|e| e.into_inner()).remove(&(start, resource));
    }
    let mut map = buffers();
    tables_changed();
    map.remove(&(start, resource));
}

/// The title buffer holding `address`, as (start, length), without making
/// its copy (diagnostics: which buffer a dropped program's root view names).
#[cfg(feature = "diagnostics")]
pub(crate) fn extent(address: u64) -> Option<(u64, u64)> {
    buffers()
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end > address)
        .map(|(k, e)| (k.0, e.end - k.0))
}

/// Title memory `[at, at + len)` is about to show something else or be
/// given up: what is in place there (`crate::inplace`) is taken out of the
/// tables, so that the next ask makes a copy or opens the memory anew, and
/// goes when no list and no slot holds it any more. Returns how many.
pub(crate) fn in_place_let_go(at: u64, len: u64) -> u64 {
    let end = at.saturating_add(len);
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    {
        let mut map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<(u64, u64)> = map
            .range((at.saturating_sub(WINDOW), 0)..(end, 0))
            .filter(|(key, shadow)| shadow.place.is_some() && key.0 + key.1 > at)
            .map(|(key, _)| *key)
            .collect();
        if !keys.is_empty() {
            tables_changed();
        }
        gone.extend(keys.into_iter().filter_map(|key| map.remove(&key)));
    }
    {
        // As `lookup` finds a buffer: among the 256 that start below.
        let mut map = buffers();
        let placed = |entry: &Entry| entry.end > at && entry.shadow.as_ref().is_some_and(|s| s.place.is_some());
        if map.range(..(end, 0)).rev().take(256).any(|(_, entry)| placed(entry)) {
            tables_changed();
            for (_, entry) in map.range_mut(..(end, 0)).rev().take(256) {
                if placed(entry) {
                    gone.extend(entry.shadow.take());
                }
            }
        }
    }
    let n = gone.len() as u64;
    for shadow in gone {
        crate::host::retire_slow(shadow);
    }
    n
}

/// For the in-place census (`crate::inplace`): the title buffers (start,
/// bytes, false) and the windows outside buffers that have a copy (start,
/// bytes, true).
pub(crate) fn spans() -> Vec<(u64, u64, bool)> {
    let mut spans: Vec<(u64, u64, bool)> = buffers().iter().map(|(key, entry)| (key.0, entry.end - key.0, false)).collect();
    let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    spans.extend(loose.keys().map(|&(start, len)| (start, len, true)));
    spans
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use. A `len` of 0 or 1 is an ask without a length
/// (a root view: the caller reads on to the copy's end).
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    lookup(address, len, false)
}

/// As [`find`], for an ask that is done with the copy when its list has
/// run (a draw's vertex and index buffers, indirect arguments): outside
/// buffer objects it takes a window that is there already and holds the
/// range ([`holder`]), and makes one of its own only if none does.
///
/// [`find`] names a window by the ask alone, which a descriptor slot needs
/// (the slot shows the window its view found when it was made, and the
/// pass that brings it up to date must find the same one). A draw needs no
/// such thing: it binds the copy it found and brings that copy up to date.
/// Named by the ask alone, every draw's range was a window of its own
/// wherever the windows are cut finer than 4 MiB: draws that bind
/// different ranges of the same memory then each copied their range, and
/// windows nothing asked for again for ten seconds were let go and made
/// (and copied) anew. Run 71, on a 256 KiB grid: 350 MB copied per frame
/// against 120 MB, 7,087 write-watch askings against 2,600, and 5,263
/// windows (4.5 GB) let go in two minutes against 393 in a whole run.
pub(crate) fn find_any(address: u64, len: u64) -> Option<Arc<Shadow>> {
    // With whole windows (the default) there is one window to a cell and
    // nothing to choose: exactly `find`.
    if !fine() {
        return find(address, len);
    }
    lookup(address, len, true)
}

/// Counts the changes of the tables [`lookup`] reads that can change what an
/// ask finds: a buffer registered or released, a copy taken out of a table,
/// a window made. A thread's remembered answers ([`FOUND`]) are from one
/// count.
///
/// The order that makes a thread's remembered answer safe with no lock on
/// a remembered ask: a copy that LEAVES a table is counted before it
/// leaves, an entry that COMES is counted after it is in, both with the
/// table's lock held; and a thread that finds a remembered answer looks at
/// the count again before it uses it ([`lookup`]). So an answer used was
/// the tables' own at the moment of that second look, or a moment before
/// a change that had not been made yet: what an ask of the tables just
/// ahead of the change would have found. The idle sweep, which lets go
/// only what nobody holds, looks at each copy's holders again after it
/// counted: the thread took its handle and then read the count, the sweep
/// counts and then reads the holders, so one of the two sees the other.
/// (That last step leans on the processor: the handle's count is the
/// standard library's, whose orderings are not ours to choose; on x86-64,
/// the only processor the layer runs on, taking a handle and adding to the
/// count are both locked instructions, which is what it needs.)
static TABLES_CHANGED: AtomicU64 = AtomicU64::new(0);

fn tables_changed() {
    TABLES_CHANGED.fetch_add(1, Ordering::SeqCst);
}

/// [`TABLES_CHANGED`] now: while it is the same, an ask finds the copy it found before (what a thread's
/// remembered answers stand on; `crate::draw`'s memo of entries made ready stands on it too).
pub(crate) fn tables_count() -> u64 {
    TABLES_CHANGED.load(Ordering::Acquire)
}

#[cfg(test)]
mod registration_tests {
    use super::{TABLES_CHANGED, buffers, register, unregister};
    use std::sync::{Barrier, atomic::Ordering};
    use std::time::{Duration, Instant};

    /// A registration that waits for the table's lock has not counted yet:
    /// who reads the old table reads it under the old count (fork pull
    /// request #1245's test).
    #[test]
    fn a_pending_registration_invalidates_readers_of_the_old_table() {
        // No card: the address of a stack slot is the key.
        let slot = 0u64;
        let start = (&raw const slot) as u64;
        let resource = start as usize;
        let table = buffers();
        let initial = TABLES_CHANGED.load(Ordering::Acquire);
        let ready = Barrier::new(2);
        let observed = std::thread::scope(|scope| {
            scope.spawn(|| {
                ready.wait();
                register(resource, start, 8);
            });
            ready.wait();
            // Time for a writer that counted before taking the lock to
            // show it; a right one stays blocked all the while.
            let deadline = Instant::now() + Duration::from_millis(50);
            while TABLES_CHANGED.load(Ordering::Acquire) == initial && Instant::now() < deadline {
                std::thread::yield_now();
            }
            let count = TABLES_CHANGED.load(Ordering::Acquire);
            assert!(!table.contains_key(&(start, resource)));
            drop(table);
            count
        });
        let committed = TABLES_CHANGED.load(Ordering::Acquire);
        unregister(resource, start);
        assert_ne!(committed, observed, "the old table still has the current count");
    }
}

/// Since the last frame line: asks answered from a thread's own memory of
/// them, and asks that went to the tables.
pub(crate) static LOOKUPS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether a thread remembers what its asks found (fork pull request
/// #1237; `VICTORY_LOOKUP_CACHE=1`).
///
/// Every bind of a draw asks for the host copy of each buffer it reads:
/// under the tables' one lock, among the 64 buffers that start below the
/// address, then, for memory outside buffers, under the windows' lock. The
/// title's six recording threads spent 54 ms a frame there together in the
/// prologue cell (`VICTORY_PROFILE`), and asked for the same ranges again
/// and again. A thread now keeps what each ask (address, length, kind)
/// found, weakly (a copy nothing else holds can still be let go), for as
/// long as the tables have not changed ([`TABLES_CHANGED`]).
///
/// Here: OFF unless `VICTORY_LOOKUP_CACHE=1` until a run of ours has carried
/// it (the pull request has it on by default); `alt`: twenty seconds with,
/// twenty without, in turn, each change said in the log.
fn lookup_cache() -> bool {
    /// 0 off, 1 on, 2 in turn.
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| match std::env::var("VICTORY_LOOKUP_CACHE").as_deref() {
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
            if LAST.swap(u8::from(on), Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "a thread remembers what its asks for a buffer's host copy found from now (VICTORY_LOOKUP_CACHE=alt): {}",
                    if on { "ON" } else { "off, every ask goes to the tables as usual" }
                );
            }
            on
        }
    }
}

/// The most asks a thread remembers before it starts again.
const FOUND_MOST: usize = 8192;

type Found = std::collections::HashMap<(u64, u64, bool), std::sync::Weak<Shadow>>;

thread_local! {
    /// What this thread's asks found, and the count of table changes they
    /// are from.
    static FOUND: std::cell::RefCell<(u64, Found)> = std::cell::RefCell::new((u64::MAX, Found::new()));
}

fn lookup(address: u64, len: u64, any: bool) -> Option<Arc<Shadow>> {
    if !lookup_cache() {
        return lookup_tables(address, len, any);
    }
    let changes = TABLES_CHANGED.load(Ordering::Acquire);
    let found = FOUND.with(|f| {
        let f = &mut *f.borrow_mut();
        if f.0 != changes {
            f.1.clear();
            f.0 = changes;
        }
        f.1.get(&(address, len, any)).and_then(std::sync::Weak::upgrade)
    });
    // (The count again: a copy the sweep is taking out of its table at
    // this moment can still be alive for the weak handle.)
    if let Some(shadow) = found.filter(|_| TABLES_CHANGED.load(Ordering::SeqCst) == changes) {
        LOOKUPS[0].fetch_add(1, Ordering::Relaxed);
        if shadow.window {
            // As `loose` notes an ask of a window it hands out.
            shadow.used.store(crate::host::moment(), Ordering::Relaxed);
            shadow.asked[0].fetch_min(address, Ordering::Relaxed);
            shadow.asked[1].fetch_max(address.saturating_add(len.max(1)), Ordering::Relaxed);
            if len <= 1 {
                shadow.unsized_asks.fetch_add(1, Ordering::Relaxed);
            }
        }
        return Some(shadow);
    }
    LOOKUPS[1].fetch_add(1, Ordering::Relaxed);
    let shadow = lookup_tables(address, len, any)?;
    FOUND.with(|f| {
        let f = &mut *f.borrow_mut();
        // (from the count read before the tables were: a change since
        // clears it at the next ask)
        if f.0 == changes {
            if f.1.len() >= FOUND_MOST {
                f.1.clear();
            }
            f.1.insert((address, len, any), Arc::downgrade(&shadow));
        }
    });
    Some(shadow)
}

/// The key of the title buffer [`lookup_tables`] gives `[address, end)` to: among the 64 that start at or below
/// `address`, the nearest whose end reaches `end`.
fn innermost(map: &BTreeMap<(u64, usize), Entry>, address: u64, end: u64) -> Option<(u64, usize)> {
    map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end).map(|(k, _)| *k)
}

/// `VICTORY_COPY_CENSUS=1` (diagnostics; off by default): each host copy's traffic is counted and said with the
/// frame-rate lines ([`census_line`]): how often it is refreshed and for how much title memory, the bytes those
/// refreshes bring in, the bytes sent to its card side, the shader writes declared on it and the pieces fetched
/// back. To see which copies the cost of keeping copies in step with title memory is for, and how much of it is in
/// copies shaders never write (`PORTPort/face/DESIGN_memory_layer.md`, stage 0). Counts only: nothing a refresh, a
/// send or a copy-back does changes; each count takes one lock of its own, so not for a timed run.
#[cfg(feature = "diagnostics")]
pub(crate) fn census() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_CENSUS.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COPY_CENSUS").is_some_and(|v| v == "1"))
}

#[cfg(all(test, feature = "diagnostics"))]
thread_local! {
    /// A test's choice for [`census`], for its thread only.
    static TEST_CENSUS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The census's counts by copy ([`Shadow::id`]) since the last line: 0 refreshes; 1 the bytes of title memory they
/// asked about; 2 the bytes they (and the merge under flights) brought into the copy, whole 64 KiB pages for a
/// refresh; 3 bytes sent to the card's side; 4 ranges declared as written by shaders; 5 their bytes; 6 pieces
/// fetched back from the card (or ranges compared on the CPU); 7 their bytes; 8 pages a refresh brought in that the
/// copy had taken before; 9 those of them where title memory held just what the copy already had; 10 those of 9 with
/// a 4 KiB page of zeros; 11 the bytes of 9 ([`Shadow::census_again`]).
#[cfg(feature = "diagnostics")]
static CENSUS: Mutex<BTreeMap<u64, [u64; 12]>> = Mutex::new(BTreeMap::new());

/// For the census: title buffers by (start, resource) that the title made with unordered access (true) or without,
/// told by `crate::resource` when it registers one.
#[cfg(feature = "diagnostics")]
static CENSUS_MADE: Mutex<BTreeMap<(u64, usize), bool>> = Mutex::new(BTreeMap::new());

#[cfg(feature = "diagnostics")]
impl Shadow {
    /// The census ([`census`]): a refresh of `[from, to)` brings in page `page`, which the copy had taken before.
    /// Counted, with whether title memory there holds just what the copy already has (the page is then copied for
    /// nothing), and if so whether one of its 4 KiB pages is all zeros. That is what a page made by the refresh's
    /// own read looks like: a 4 KiB page nothing ever touched is created by the first read of it, and the kernel's
    /// write watch then has it as written at the next asking, which brings its 64 KiB page in once more.
    ///
    /// Read without the lock of the copy's CPU side (the caller holds the lock of the copy's notes): a landing may
    /// write the copy meanwhile, and such a page then counts as changed. A copy in a GPU upload heap is not read
    /// (that runs at tens of MB a second): its pages are only counted.
    fn census_again(&self, page: usize, from: usize, to: usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (a, b) = ((page * PAGE).max(from).max(start), ((page + 1) * PAGE).min(to).min(end));
        if a >= b {
            return;
        }
        census_add(self.id, 8, 1);
        if self.uploaded != 0 || self.place.is_some() {
            return;
        }
        let mut title = vec![0u8; b - a];
        if !crate::host::read_into(a as *const u8, &mut title) {
            return;
        }
        // SAFETY: inside the copy's mapping, read only.
        let held = unsafe { std::slice::from_raw_parts(self.data.add(a - start), b - a) };
        if title[..] != *held {
            return;
        }
        census_add(self.id, 9, 1);
        census_add(self.id, 11, (b - a) as u64);
        if title.chunks(4096).any(|piece| piece.iter().all(|&byte| byte == 0)) {
            census_add(self.id, 10, 1);
        }
    }
}

/// `n` more of count `what` of [`CENSUS`] for the copy numbered `id`.
#[cfg(feature = "diagnostics")]
fn census_add(id: u64, what: usize, n: u64) {
    if census() {
        CENSUS.lock().unwrap_or_else(|e| e.into_inner()).entry(id).or_default()[what] += n;
    }
}

/// For the census: the title buffer registered as (`start`, `resource`) was made with unordered access, or not.
#[cfg(feature = "diagnostics")]
pub(crate) fn census_made(resource: usize, start: u64, unordered: bool) {
    if census() {
        CENSUS_MADE.lock().unwrap_or_else(|e| e.into_inner()).insert((start, resource), unordered);
    }
}

/// The census's rows, the counts taken: for each live copy its start, its length, what it is (1 a window outside
/// buffers, 2 in the card's memory, 4 in a GPU upload heap, 8 in place, 16 a buffer made with unordered access, 32
/// one made without) and its counts ([`CENSUS`]).
#[cfg(feature = "diagnostics")]
fn census_rows() -> Vec<(u64, u64, u32, [u64; 12])> {
    let counts = std::mem::take(&mut *CENSUS.lock().unwrap_or_else(|e| e.into_inner()));
    let made = CENSUS_MADE.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let row = |shadow: &Arc<Shadow>, unordered: Option<bool>| {
        let kind = u32::from(shadow.window)
            | u32::from(shadow.card.is_some()) << 1
            | u32::from(shadow.uploaded != 0) << 2
            | u32::from(shadow.place.is_some()) << 3
            | match unordered {
                Some(true) => 16,
                Some(false) => 32,
                None => 0,
            };
        (shadow.start, shadow.len, kind, counts.get(&shadow.id).copied().unwrap_or_default())
    };
    let mut rows: Vec<_> = buffers_read()
        .iter()
        .filter_map(|(key, entry)| entry.shadow.as_ref().map(|shadow| row(shadow, made.get(key).copied())))
        .collect();
    rows.extend(LOOSE.lock().unwrap_or_else(|e| e.into_inner()).values().map(|shadow| row(shadow, None)));
    rows
}

/// With the frame-rate lines and [`census`]: the copies' traffic per frame over `frames`, all of them together and
/// the thirty that brought in most.
#[cfg(feature = "diagnostics")]
pub(crate) fn census_line(frames: f64) {
    if !census() {
        return;
    }
    let mut rows = census_rows();
    let mb = |n: u64| n as f64 / (1 << 20) as f64 / frames;
    let per = |n: u64| n as f64 / frames;
    let mut all = [0u64; 12];
    for row in &rows {
        for (sum, n) in all.iter_mut().zip(row.3) {
            *sum += n;
        }
    }
    // The bytes brought in, by what their copy is.
    let brought = |of: &dyn Fn(u32, &[u64; 12]) -> bool| rows.iter().filter(|r| of(r.2, &r.3)).map(|r| r.3[2]).sum::<u64>();
    let share = |n: u64| if all[2] > 0 { 100.0 * n as f64 / all[2] as f64 } else { 0.0 };
    let unwritten = brought(&|_, c| c[4] == 0 && c[6] == 0);
    let without = brought(&|kind, _| kind & 32 != 0);
    let with = brought(&|kind, _| kind & 16 != 0);
    let windows = brought(&|kind, _| kind & 1 != 0);
    tracing::info!(
        "the copy census per frame (VICTORY_COPY_CENSUS=1, {frames:.0} frames): {} copies, {} of them in the card's memory, {} \
         windows; {:.0} refreshes asked about {:.0} MB and brought in {:.1} MB (whole 64 KiB pages), {:.1} MB sent up; shader \
         writes declared {:.0} times, {:.0} pieces fetched back ({:.1} MB). Of the bytes brought in: {:.1} MB ({:.0} %) in copies \
         with no shader write declared and nothing fetched in these frames; by how the title made the buffer, {:.1} MB ({:.0} %) \
         without unordered access, {:.1} MB ({:.0} %) with it, {:.1} MB ({:.0} %) in windows outside buffers. Pages \
         brought in that their copy had taken before: {:.0} a frame; {:.0} of them ({:.2} MB) held just what the copy \
         already had, {:.0} of those with a 4 KiB page of zeros (what a page made by the refresh's own read looks like)",
        rows.len(),
        rows.iter().filter(|r| r.2 & 2 != 0).count(),
        rows.iter().filter(|r| r.2 & 1 != 0).count(),
        per(all[0]),
        mb(all[1]),
        mb(all[2]),
        mb(all[3]),
        per(all[4]),
        per(all[6]),
        mb(all[7]),
        mb(unwritten),
        share(unwritten),
        mb(without),
        share(without),
        mb(with),
        share(with),
        mb(windows),
        share(windows),
        per(all[8]),
        per(all[9]),
        mb(all[11]),
        per(all[10]),
    );
    rows.sort_by(|a, b| b.3[2].cmp(&a.3[2]).then(b.3[3].cmp(&a.3[3])).then(a.0.cmp(&b.0)));
    for (start, len, kind, c) in rows.iter().take(30).filter(|r| r.3.iter().any(|&n| n != 0)) {
        tracing::info!(
            "  census {start:#x}+{len:#x} ({}{}{}): brought in {:.2} MB in {:.1} refreshes of {:.0} MB, sent up {:.2} MB; shader \
             writes declared {:.1} times ({:.0} MB), {:.1} pieces fetched back ({:.2} MB); {:.1} pages brought in again, \
             {:.1} of them with nothing new ({:.1} with a 4 KiB page of zeros)",
            if kind & 1 != 0 { "a window" } else { "a buffer" },
            if kind & 8 != 0 {
                ", in place"
            } else if kind & 4 != 0 {
                ", in a GPU upload heap"
            } else if kind & 2 != 0 {
                ", in the card's memory"
            } else {
                ", in the PC's memory"
            },
            if kind & 16 != 0 {
                ", made with unordered access"
            } else if kind & 32 != 0 {
                ", made without unordered access"
            } else {
                ""
            },
            mb(c[2]),
            per(c[0]),
            mb(c[1]),
            mb(c[3]),
            per(c[4]),
            mb(c[5]),
            per(c[6]),
            mb(c[7]),
            per(c[8]),
            per(c[9]),
            per(c[10]),
        );
    }
}

#[cfg(all(test, windows, feature = "diagnostics"))]
mod census_tests {
    use super::{PAGE, TEST_CENSUS, census_made, census_rows, find, register, take_snapshots, unregister};
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    /// `VICTORY_COPY_CENSUS`: a copy's refreshes, the bytes they bring in and the shader writes declared on it are
    /// counted for that copy, with how the title made its buffer, and the counts are taken by the line.
    #[test]
    fn a_copys_traffic_is_counted_for_it() {
        if crate::host::host().is_none() {
            return; // no host GPU
        }
        TEST_CENSUS.set(Some(true));
        let len = 4 * PAGE;
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        // (Every byte written first, as title memory in use is: a 4 KiB page nothing ever touched is made by the
        // refresh's own read, and the kernel's write watch then has it as written at the next asking, so its 64
        // KiB page would be brought in a second time.)
        // SAFETY: committed memory of ours, `len` bytes.
        unsafe { std::ptr::write_bytes(p as *mut u8, 7, len) };
        register(p, p as u64, len as u64);
        census_made(p, p as u64, false);
        let shadow = find(p as u64, len as u64).expect("a host copy");
        let mine = |rows: Vec<(u64, u64, u32, [u64; 12])>| rows.into_iter().find(|r| r.0 == p as u64).expect("the copy's row");
        // (Whatever other tests' copies counted before is taken here.)
        census_rows();
        assert_eq!(shadow.update(p, len), len);
        // SAFETY: committed memory of ours.
        unsafe { ((p + PAGE + 9) as *mut u8).write(1) };
        assert_eq!(shadow.update(p, len), PAGE);
        assert_eq!(shadow.update(p + PAGE, PAGE), 0);
        shadow.writing(p + 2 * PAGE, PAGE);
        shadow.writing(p + 2 * PAGE, PAGE);
        // (The snapshot the declaration asked for is taken now: none is left pointing at this copy.)
        take_snapshots();
        let row = mine(census_rows());
        assert_eq!((row.1, row.2 & 1, row.2 & 48), (len as u64, 0, 32), "a buffer, made without unordered access");
        assert_eq!(row.3[0], 3, "refreshes");
        assert_eq!(row.3[1], (2 * len + PAGE) as u64, "bytes asked about");
        assert_eq!(row.3[2], (len + PAGE) as u64, "bytes brought in");
        assert_eq!((row.3[4], row.3[5]), (1, PAGE as u64), "a range declared once, however often it is named");
        assert_eq!((row.3[8], row.3[9], row.3[10]), (1, 0, 0), "one page brought in again, with new bytes");
        assert_eq!(mine(census_rows()).3, [0; 12], "taken by the line before");
        drop(shadow);
        unregister(p, p as u64);
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
        // The case the last three counts are for: memory of which only one byte in each 64 KiB page was ever
        // written. The first refresh's read makes the other 4 KiB pages, the write watch then has them as written,
        // and the next refresh brings every page in again, with nothing new in any.
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        for page in 0..4 {
            // SAFETY: committed memory of ours.
            unsafe { ((p + page * PAGE) as *mut u8).write(7) };
        }
        register(p, p as u64, len as u64);
        let shadow = find(p as u64, len as u64).expect("a host copy");
        let mine = |rows: Vec<(u64, u64, u32, [u64; 12])>| rows.into_iter().find(|r| r.0 == p as u64).expect("the copy's row");
        assert_eq!(shadow.update(p, len), len);
        assert_eq!(mine(census_rows()).3[8], 0, "the first taking is not a second one");
        let again = shadow.update(p, len);
        let row = mine(census_rows());
        // (Counted as it is found: if a Windows to come no longer has such pages as written, nothing is brought in.)
        assert_eq!(row.3[8] as usize * PAGE, again, "every page brought in again is counted");
        assert_eq!((row.3[9], row.3[10], row.3[11] as usize), (row.3[8], row.3[8], again), "all with nothing new, and zeros in each");
        eprintln!("pages made by the refresh's own read and brought in again: {} of 4", row.3[8]);
        assert_eq!(shadow.update(p, len), 0, "once only");
        TEST_CENSUS.set(None);
        drop(shadow);
        unregister(p, p as u64);
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }
}

#[cfg(all(test, windows))]
mod merge_pieces_tests {
    use super::{MERGE_PIECES, MERGED, PAGE, find, merge_check_stats, piece_runs, register, take_snapshots, unregister};
    use std::sync::atomic::Ordering::Relaxed;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    /// 4 KiB pages next to one another make one stretch; every written one is in exactly one stretch.
    #[test]
    fn neighbouring_4k_pages_are_one_stretch() {
        let runs = |mask: u16| {
            let (runs, count) = piece_runs(mask);
            runs[..count].to_vec()
        };
        assert!(runs(0).is_empty());
        assert_eq!(runs(1), [(0, 1)]);
        assert_eq!(runs(0b0110_1000), [(3, 4), (5, 7)]);
        assert_eq!(runs(0x8001), [(0, 1), (15, 16)]);
        assert_eq!(runs(0xFFFF), [(0, 16)]);
        assert_eq!(runs(0x5555).len(), 8, "the most there can be");
        for mask in [0x0001u16, 0x00F0, 0xA5A5, 0x7FFE, 0x8000, 0x1234, 0xAAAA] {
            let mut back = 0u16;
            for (first, past) in runs(mask) {
                assert!(first < past && past <= 16);
                for k in first..past {
                    assert_eq!(back & (1 << k), 0);
                    back |= 1 << k;
                }
            }
            assert_eq!(back, mask);
        }
    }

    /// With `VICTORY_MERGE_PIECES` the look for the title's bytes under shader writes reads a stale page's written
    /// 4 KiB pages alone and still puts every changed byte into the copy; a page the journal heard of another way
    /// in between is read whole.
    #[test]
    fn the_merge_under_writes_reads_a_pages_written_4k_pages_alone() {
        if crate::host::host().is_none() {
            return; // no host GPU
        }
        crate::watch::TEST_MERGE_PIECES.set(Some(1));
        let len = 3 * PAGE;
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        // SAFETY: committed memory of ours, `len` bytes.
        let title = unsafe { std::slice::from_raw_parts_mut(p as *mut u8, len) };
        for (i, b) in title.iter_mut().enumerate() {
            *b = (i * 7 + i / 251) as u8;
        }
        register(p, p as u64, len as u64);
        let shadow = find(p as u64, len as u64).expect("a host copy");
        // The copy takes every page; then shaders may write all of it.
        shadow.update(p, len);
        shadow.writing(p, len);
        take_snapshots();
        // The title writes two 4 KiB pages next to each other and one apart in the first page, one in the second,
        // and one in the third, which the journal also hears of by the page alone (a write of ours).
        for at in [3 * 4096 + 17, 4 * 4096 + 5, 9 * 4096 + 4095, PAGE + 12 * 4096, 2 * PAGE + 100] {
            title[at] ^= 0x5A;
        }
        crate::watch::wrote_own(p / PAGE + 2, &[]);
        let stats = || [MERGE_PIECES[0].load(Relaxed), MERGE_PIECES[1].load(Relaxed), MERGED[0].load(Relaxed), MERGED[2].load(Relaxed)];
        let was = stats();
        let mut runs_left = 64;
        assert!(!shadow.merge_under_writes(p, len, &mut runs_left), "the merge leaves the flights to be settled");
        let now = stats();
        // SAFETY: the copy's mapping holds `len` bytes.
        let copy = unsafe { std::slice::from_raw_parts(shadow.data, len) };
        assert!(copy == &title[..], "the copy holds the title's bytes");
        assert_eq!(now[0] - was[0], 2, "pages done by their 4 KiB pages: the first and the second");
        assert_eq!(now[1] - was[1], 4, "4 KiB pages looked at: three of the first page, one of the second");
        assert_eq!(now[2] - was[2], 4, "stretches read: two, one, and the third page whole");
        assert_eq!(now[3] - was[3], 5, "bytes put in");
        // Taken: a second look finds nothing stale.
        assert!(!shadow.merge_under_writes(p, len, &mut runs_left));
        assert_eq!(stats()[2], now[2], "no page looked at again");
        // `=check`: the look stays whole and holds what it finds against the 4 KiB pages named. The title writes 4
        // KiB page 6 of the first page, which the look's asking names; and the copy's reference is made to differ
        // from title memory in 4 KiB page 11, which nothing wrote: bytes changed outside the pages named that the
        // kernel does not hold as written, so what `=1` would have left behind.
        crate::watch::TEST_MERGE_PIECES.set(Some(2));
        title[6 * 4096 + 9] ^= 0x33;
        {
            let mut before = shadow.before.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: the snapshot's allocation holds the copy's `len` bytes (`writing`; its length as a vector
            // is not what says so).
            unsafe { *before.as_mut().expect("the snapshot").as_mut_ptr().add(11 * 4096 + 1) ^= 0x44 };
        }
        let (checked, reads) = (merge_check_stats(), MERGED[0].load(Relaxed));
        assert!(!shadow.merge_under_writes(p, len, &mut runs_left));
        let after = merge_check_stats();
        assert_eq!(after[0], 1, "one page the journal named 4 KiB pages for");
        assert_eq!(MERGED[0].load(Relaxed) - reads, 1, "looked at whole");
        assert_eq!(after[1] - checked[1], 1, "the 4 KiB page nothing wrote: left behind by the switch");
        assert_eq!((after[2] - checked[2], after[3] - checked[3]), (0, 0), "none written later, none unknown");
        assert_eq!(MERGE_PIECES[0].load(Relaxed), now[0], "no page done by its 4 KiB pages");
        assert!(copy == &title[..], "the copy holds the title's bytes");
        crate::watch::TEST_MERGE_PIECES.set(None);
        drop(shadow);
        unregister(p, p as u64);
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// With `VICTORY_JOURNAL_TABLES` a refresh copies the pages the title wrote and only those, whole or a part of
    /// the copy, as without it; `=check` finds the tables' answers to be the tree's.
    #[test]
    fn a_refresh_by_the_journals_tables_copies_what_the_title_wrote() {
        if crate::host::host().is_none() {
            return; // no host GPU
        }
        const PAGES: usize = 300;
        let len = PAGES * PAGE;
        let differences = || [3, 4, 5].map(|i| crate::watch::JOURNAL_TABLES[i].load(Relaxed));
        let before = differences();
        for mode in [0u8, 1, 2] {
            crate::watch::TEST_JOURNAL_TABLES.set(Some(mode));
            // SAFETY: a fresh write-watched allocation, freed at the end.
            let p = unsafe {
                VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
            } as usize;
            assert_ne!(p, 0);
            // SAFETY: committed memory of ours, `len` bytes.
            let title = unsafe { std::slice::from_raw_parts_mut(p as *mut u8, len) };
            for (i, b) in title.iter_mut().enumerate() {
                *b = (i * 13 + i / 4093) as u8;
            }
            register(p, p as u64, len as u64);
            let shadow = find(p as u64, len as u64).expect("a host copy");
            // SAFETY: the copy's mapping holds `len` bytes.
            let copy = unsafe { std::slice::from_raw_parts(shadow.data, len) };
            assert_eq!(shadow.update(p, len), len, "mode {mode}: never taken, all of it is copied");
            assert!(copy == &title[..], "mode {mode}");
            assert_eq!(shadow.update(p, len), 0, "mode {mode}: nothing written since");
            // The title writes three pages, two of them in the second table.
            for at in [3 * PAGE + 17, 280 * PAGE + 5, 281 * PAGE + 4095] {
                title[at] ^= 0x5A;
            }
            assert_eq!(shadow.update(p, len), 3 * PAGE, "mode {mode}: the three written pages");
            assert!(copy == &title[..], "mode {mode}");
            // A part of the copy: one page written inside it and one outside, which waits for its own refresh.
            title[100 * PAGE] ^= 1;
            title[200 * PAGE + 9] ^= 1;
            assert_eq!(shadow.update(p + 90 * PAGE, 20 * PAGE), PAGE, "mode {mode}: the page in the part");
            assert!(copy[90 * PAGE..110 * PAGE] == title[90 * PAGE..110 * PAGE], "mode {mode}");
            assert!(copy[200 * PAGE + 9] != title[200 * PAGE + 9], "mode {mode}: outside the part, not taken yet");
            assert_eq!(shadow.update(p, len), PAGE, "mode {mode}: the page left over");
            assert!(copy == &title[..], "mode {mode}");
            assert_eq!(shadow.update(p, len), 0, "mode {mode}");
            drop(shadow);
            unregister(p, p as u64);
            // SAFETY: our allocation.
            unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
        }
        crate::watch::TEST_JOURNAL_TABLES.set(None);
        assert_eq!(differences(), before, "the tables' answers were the tree's");
    }
}

#[cfg(test)]
mod shared_lookup_tests {
    use super::{TABLES_CHANGED, buffers_read, register, unregister};
    use std::sync::{Barrier, atomic::Ordering};
    use std::time::{Duration, Instant};

    /// With `VICTORY_LOOKUP_SHARED`, asks read the tables under the shared lock: two asks hold it at once, and a
    /// registration waiting for the tables has not counted while an ask reads them (the order
    /// [`TABLES_CHANGED`] needs: a reader of the old tables reads them under the old count).
    #[test]
    fn asks_share_the_tables_and_a_registration_waits_for_them() {
        let slot = 0u64;
        let start = (&raw const slot) as u64;
        let resource = start as usize;
        let reading = buffers_read();
        // A second ask meanwhile, on another thread: shared.
        let shared = std::thread::scope(|scope| scope.spawn(|| buffers_read().len()).join().unwrap());
        assert_eq!(shared, reading.len());
        let initial = TABLES_CHANGED.load(Ordering::Acquire);
        let ready = Barrier::new(2);
        let observed = std::thread::scope(|scope| {
            scope.spawn(|| {
                ready.wait();
                register(resource, start, 8);
            });
            ready.wait();
            let deadline = Instant::now() + Duration::from_millis(50);
            while TABLES_CHANGED.load(Ordering::Acquire) == initial && Instant::now() < deadline {
                std::thread::yield_now();
            }
            let count = TABLES_CHANGED.load(Ordering::Acquire);
            assert!(!reading.contains_key(&(start, resource)));
            drop(reading);
            count
        });
        let committed = TABLES_CHANGED.load(Ordering::Acquire);
        unregister(resource, start);
        assert_ne!(committed, observed, "the tables an ask read still have the current count");
    }
}

fn lookup_tables(address: u64, len: u64, any: bool) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    if lookup_shared() {
        // The same search as below, shared: done here if the buffer's copy is made. Not found, or found without
        // its copy, the ask goes on below with the tables whole (they may have changed between the two locks;
        // it searches again).
        let map = buffers_read();
        let found = innermost(&map, address, end).and_then(|k| map.get(&k)).map(|e| e.shadow.clone());
        drop(map);
        match found {
            Some(Some(shadow)) => return Some(shadow),
            None => return loose(address, end, len <= 1, any),
            Some(None) => {}
        }
    }
    let mut map = buffers();
    let key = innermost(&map, address, end);
    let Some(key) = key else {
        drop(map);
        return loose(address, end, len <= 1, any);
    };
    let entry = map.get_mut(&key)?;
    if entry.shadow.is_none() {
        let len = entry.end - key.0;
        // Rounded up so that views ending in the buffer's last 256 bytes fit.
        // Shaders write some buffers (unordered access), so not upload memory.
        let size = len.next_multiple_of(1 << 16);
        // In place, if asked for and the memory can be opened
        // (`crate::inplace::place_for`): the buffer is the title's own
        // memory. Not the big ones `cards` puts in the card's memory: those
        // are read too often to stay in the PC's.
        let big = cards() && size >= card_limits().0;
        if !big && let Some(placed) = crate::inplace::place_for(key.0, len, false) {
            entry.shadow = Some(Arc::new(Shadow::placed(placed, key.0, len, false)));
            return entry.shadow.clone();
        }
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
                let card = Card {
                    staging: buffer,
                    before: Mutex::default(),
                    dirty: Mutex::default(),
                    sent: Mutex::default(),
                    size,
                    me: std::sync::OnceLock::new(),
                };
                (on_card, Some(card))
            }
            None => (buffer, None),
        };
        placed_count(size, card.is_some());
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
        if let Some(card) = &shadow.card {
            let _ = card.me.set(Arc::downgrade(&shadow));
            CARDED.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(&shadow));
        }
        entry.shadow = Some(shadow);
    }
    entry.shadow.clone()
}

/// Titles also use memory outside any buffer object as GPU memory (
/// the title's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// A window nothing names any more is let go ([`let_go_idle`]).
/// shortcut: a window is 4 MiB however little of it is read (the memory
/// line says how much was ever asked for, and how much was ever copied);
/// [`window`] cuts the windows of asks that give a length on a finer grid.
const WINDOW: u64 = 4 << 20;

/// The grid the windows of asks with a length are cut on, in bytes: 4 MiB
/// unless `VICTORY_WINDOW_KB` names a smaller power of two (64 at least).
/// A window is the PC's memory, all of it, however little of it is read:
/// 803 windows held 3.3 GB in run 60's gameplay, and all that was ever
/// asked for in them lay within 1.6 GB. On a grid of 1 MiB or 256 KiB a
/// window ends nearer to what is read. An ask without a length keeps the
/// 4 MiB grid whatever is set: a root view reads from its address to its
/// window's end, and mesh streams bound that way reach megabytes.
/// shortcut: the default stays 4 MiB until a run with the memory line's
/// window counts has shown what the finer grids give; the same memory
/// asked for with different ranges then lies in more than one window.
fn window() -> u64 {
    static GRID: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *GRID.get_or_init(|| {
        let kb = std::env::var("VICTORY_WINDOW_KB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        grid(kb)
    })
}

/// The window grid in bytes for a setting in KiB: a power of two from
/// 64 KiB to 4 MiB, 4 MiB for anything else.
fn grid(kb: Option<u64>) -> u64 {
    match kb {
        Some(kb) if kb.is_power_of_two() && (64..=4096).contains(&kb) => kb << 10,
        _ => WINDOW,
    }
}

/// The window (start, bytes) of title memory for an ask of `[address,
/// end)` on a grid of `grid` bytes.
fn window_of(address: u64, end: u64, grid: u64) -> (u64, u64) {
    let start = address & !(grid - 1);
    (start, end.next_multiple_of(grid) - start)
}

/// Whether the window of an ask without a length begins at the ask instead
/// of at the 4 MiB line below it. Such an ask (a root view) reads from its
/// address to the end of its 4 MiB cell; what lies below the lowest
/// address ever asked for in the cell is memory the host zeroed and nothing
/// reads (513 of run 65's 782 windows were asked for that way, 2,052 MB;
/// of all windows' 3,236 MB, 1,988 MB were ever copied). With this on, the
/// window is the cell's tail from the ask's step on ([`TAIL_STEP`]); an ask
/// lower in the cell later makes a longer tail, which every ask from then
/// on takes, and the shorter one goes when nothing holds it any more.
/// shortcut: off unless `VICTORY_WINDOW_TAILS=1`. A longer tail is another
/// host buffer than the shorter one: what was bound to the shorter stays
/// right only because every list brings up to date the copy it bound
/// (`draw.rs` keeps a root view's copy with its slot). It pays only
/// together with `VICTORY_WINDOW_KB` below 4096: on the 4 MiB grid an ask
/// with a length in the same cell makes the whole cell's window, and the
/// tail is that.
fn tails() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOW_TAILS").is_some_and(|v| v == "1"))
}

/// Tails begin on multiples of this. A longer tail is a new host buffer,
/// filled from title memory from its first byte to its last: begun on the
/// 64 KiB page of each ask, a cell whose asks came from the top down made
/// up to 63 of them, one after the other (part of run 71's copies). On
/// this step it is 15 at most, and a tail holds up to 192 KiB it did not
/// need.
const TAIL_STEP: u64 = 256 << 10;

/// The window (start, bytes) a tail ask at `address` makes: from the ask's
/// step ([`TAIL_STEP`]) to the end of its 4 MiB cell.
fn tail_of(address: u64, end: u64) -> (u64, u64) {
    let (cell, len) = window_of(address, end, WINDOW);
    let start = address & !(TAIL_STEP - 1);
    (start, cell + len - start)
}

/// Of `windows` (start, bytes), the one an ask of `[address, end)` that
/// may take any window takes ([`find_any`]): the longest that holds the
/// whole range.
fn holder(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    windows
        .filter(|&(start, bytes)| start <= address && start + bytes >= end)
        .max_by_key(|&(start, bytes)| (bytes, std::cmp::Reverse(start)))
}

/// Whether windows may be smaller than their 4 MiB cell (a finer grid, or
/// tails): only then is there more than one window to choose from.
fn fine() -> bool {
    tails() || window() < WINDOW
}

/// For the memory line: the bytes of title memory the windows alive lie
/// over (each byte once), beside the windows' own bytes in
/// [`memory`]: the difference is memory that is in more than one window,
/// which is copied once for each.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_cover() -> u64 {
    let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    cover(loose.keys().copied())
}

/// The bytes `windows` (start, bytes; in order of start) lie over, each
/// byte once.
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
fn cover(windows: impl Iterator<Item = (u64, u64)>) -> u64 {
    let (mut covered, mut reached) = (0, 0);
    for (start, bytes) in windows {
        let end = start + bytes;
        if end > reached {
            covered += end - start.max(reached);
            reached = end;
        }
    }
    covered
}

/// Of `windows` (start, bytes; in order), the longest tail a tail ask at
/// `address` can take: the first that begins in the ask's cell at or below
/// the ask's page and ends where the cell ends.
fn longest_tail(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    let (cell, len) = window_of(address, end, WINDOW);
    let step = address & !(TAIL_STEP - 1);
    windows
        .filter(|&(start, bytes)| start >= cell && start <= step && start + bytes == cell + len)
        .min()
}

/// Copies of title memory outside buffers, by (start, length).
static LOOSE: Mutex<BTreeMap<(u64, u64), Arc<Shadow>>> = Mutex::new(BTreeMap::new());

fn loose(address: u64, end: u64, unsized_ask: bool, any: bool) -> Option<Arc<Shadow>> {
    let mut map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    let (cell, _) = window_of(address, end, WINDOW);
    let named = window_of(address, end, if unsized_ask { WINDOW } else { window() });
    let (start, len) = if unsized_ask && tails() {
        let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
        longest_tail(there, address, end).unwrap_or_else(|| tail_of(address, end))
    } else if any && fine() && !unsized_ask {
        // The windows that begin in the ask's cell at or below the ask (one
        // that begins in a cell below and reaches this far is passed over:
        // the ask then makes its own).
        let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
        holder(there, address, end).unwrap_or(named)
    } else {
        named
    };
    // Under the lock, with the handing out: see `let_go_idle`.
    let note = |shadow: &Shadow| {
        shadow.used.store(crate::host::moment(), Ordering::Relaxed);
        shadow.asked[0].fetch_min(address, Ordering::Relaxed);
        shadow.asked[1].fetch_max(end, Ordering::Relaxed);
        if unsized_ask {
            shadow.unsized_asks.fetch_add(1, Ordering::Relaxed);
        }
    };
    if let Some(shadow) = map.get(&(start, len)) {
        note(shadow);
        return Some(shadow.clone());
    }
    // In place, if asked for and the window's memory can be opened: the
    // window is the title's own memory, with nothing to copy.
    if let Some(placed) = crate::inplace::place_for(start, len, true) {
        let shadow = Arc::new(Shadow::placed(placed, start, len, true));
        note(&shadow);
        map.insert((start, len), shadow.clone());
        tables_changed();
        return Some(shadow);
    }
    // In a GPU upload heap, if asked for and there is room: one buffer in
    // the card's memory, which the CPU fills and shaders read.
    if let Some((buffer, data)) = window_upload_for(len) {
        crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} in a GPU upload heap"));
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(buffer, data, gpu, start, len);
        shadow.window = true;
        shadow.uploaded = len;
        let shadow = Arc::new(shadow);
        note(&shadow);
        map.insert((start, len), shadow.clone());
        tables_changed();
        return Some(shadow);
    }
    let (buffer, data) = host()?.shared_buffer(len)?;
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}"));
    // With room for windows on the card (`window_card_most`): shaders get a
    // buffer there, and the one just made is the CPU's side.
    let (buffer, card) = match window_card_for(len) {
        Some(on_card) => {
            crate::host::name(&on_card, || format!("title memory {start:#x}+{len:#x} on the card"));
            let card = Card {
                staging: buffer,
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                size: len,
                me: std::sync::OnceLock::new(),
            };
            (on_card, Some(card))
        }
        None => (buffer, None),
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::debug!(
        start = format_args!("{start:#x}"),
        len,
        "loose memory copied to the host"
    );
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.card = card;
    let shadow = Arc::new(shadow);
    if let Some(card) = &shadow.card {
        let _ = card.me.set(Arc::downgrade(&shadow));
        CARDED.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(&shadow));
    }
    note(&shadow);
    map.insert((start, len), shadow.clone());
    tables_changed();
    Some(shadow)
}

/// Copies of single buffer views' own bytes ([`exact`]), by (start,
/// bytes), each with the asking that last took it; and the askings so far.
#[allow(clippy::type_complexity)]
static EXACT: Mutex<(u64, BTreeMap<(u64, u64), (Arc<Shadow>, u64)>)> = Mutex::new((0, BTreeMap::new()));

/// Since the last frame line: askings for such copies, and copies made.
static EXACT_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A copy of the title memory `[address, address + len)` that starts at
/// `address` itself: for a buffer view whose bytes do not start on an
/// element of the copy its buffer has (`descriptor/host.rs` `own_bytes`).
/// A host view counts its first element from its buffer's start; a console
/// view starts at any address, and the title places views at ring
/// positions inside its big GPU heap. Such a view was refused and its slot
/// read zeros ("buffer view not on an element of its host copy", in every
/// run; upstream VIctory 86a5ed6 found its meshlet culling constants and
/// colour-bake parameter blocks among them and gives each a copy of its
/// own bytes, as here).
///
/// The copy is brought up to date and written back like any other (a list
/// refreshes the copy its view's slot shows, `buffer_copy`). Kept by
/// (start, bytes) for as long as a list or a slot holds it; of the others,
/// those not asked for lately go once there are many (ring positions
/// change every frame).
pub(crate) fn exact(address: u64, len: u64) -> Option<Arc<Shadow>> {
    /// Copies kept before the idle ones are looked for, and the askings an
    /// idle one stays for.
    const MANY: usize = 256;
    const LATELY: u64 = 512;
    if len == 0 {
        return None;
    }
    EXACT_STATS[0].fetch_add(1, Ordering::Relaxed);
    let mut guard = EXACT.lock().unwrap_or_else(|e| e.into_inner());
    let (tick, map) = &mut *guard;
    *tick += 1;
    let now = *tick;
    if let Some((shadow, used)) = map.get_mut(&(address, len)) {
        *used = now;
        shadow.used.store(crate::host::moment(), Ordering::Relaxed);
        return Some(shadow.clone());
    }
    if map.len() >= MANY {
        // Held by the map alone (no list), its buffer by the copy alone (no
        // slot shows it), and not asked for lately.
        map.retain(|_, (shadow, used)| {
            Arc::strong_count(shadow) > 1 || crate::host::references(&shadow.buffer) > 1 || *used + LATELY > now
        });
    }
    let (buffer, data) = host()?.shared_buffer(len.next_multiple_of(256))?;
    crate::host::name(&buffer, || format!("title view {address:#x}+{len:#x}"));
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let shadow = Arc::new(Shadow::new(buffer, data, gpu, address, len));
    map.insert((address, len), (shadow.clone(), now));
    EXACT_STATS[1].fetch_add(1, Ordering::Relaxed);
    Some(shadow)
}

/// With the frame line: the buffer views that got a copy of their own
/// bytes ([`exact`]), per frame over `frames`, and the copies kept now.
/// Nothing while there are none.
pub(crate) fn exact_line(frames: f64) {
    let [asked, made] = [0, 1].map(|i| EXACT_STATS[i].swap(0, Ordering::Relaxed));
    if asked == 0 {
        return;
    }
    let kept = EXACT.lock().unwrap_or_else(|e| e.into_inner()).1.len();
    tracing::info!(
        "buffer views off their copy's elements (they were refused and read zeros; VICTORY_VIEW_OWN_COPY=0 refuses them again): \
         {:.1} asked for per frame, {:.1} copies of their own bytes made per frame, {kept} kept",
        asked as f64 / frames,
        made as f64 / frames
    );
}

#[cfg(test)]
mod window_tests {
    use super::{WINDOW, cover, grid, holder, longest_tail, tail_of, window_of};

    /// An ask that may take any window takes the longest that holds all of
    /// it, and none that holds only a part.
    #[test]
    fn an_ask_takes_the_longest_window_that_holds_it() {
        let cell = 0xd_1200_0000u64;
        let (ask, end) = (cell + 0x9_0000, cell + 0xb_0000);
        assert_eq!(holder([].into_iter(), ask, end), None);
        let there = [
            (cell, 0x4_0000),            // ends below the ask
            (cell + 0x8_0000, 0x2_0000), // holds its first half only
            (cell + 0x8_0000, 0x4_0000), // holds it
            (cell + 0x4_0000, 0x10_0000), // holds it, longer
            (cell + 0xa_0000, 0x40_0000), // begins above it
        ];
        assert_eq!(holder(there.into_iter(), ask, end), Some((cell + 0x4_0000, 0x10_0000)));
        // Of two as long, the one that begins lower.
        let two = [(cell + 0x8_0000, 0x8_0000), (cell + 0x4_0000, 0x8_0000)];
        assert_eq!(holder(two.into_iter(), ask, end), Some((cell + 0x4_0000, 0x8_0000)));
    }

    /// What windows lie over counts each byte once.
    #[test]
    fn overlapping_windows_cover_their_memory_once() {
        assert_eq!(cover([].into_iter()), 0);
        let apart = [(0x10_0000u64, 0x4_0000u64), (0x20_0000, 0x4_0000)];
        assert_eq!(cover(apart.into_iter()), 0x8_0000);
        // One inside another, one overlapping its end, one touching.
        let over = [
            (0x10_0000u64, 0x10_0000u64),
            (0x14_0000, 0x4_0000),
            (0x1c_0000, 0x8_0000),
            (0x24_0000, 0x4_0000),
        ];
        assert_eq!(cover(over.into_iter()), 0x18_0000);
    }

    /// A tail runs from the ask's page to the end of its 4 MiB cell, and an
    /// ask takes the longest tail there is that holds it.
    #[test]
    fn tails_run_to_the_cells_end_and_the_longest_is_taken() {
        let cell = 0xd_1200_0000u64;
        let ask = cell + 0x12_3456;
        assert_eq!(tail_of(ask, ask + 1), (cell + 0x10_0000, WINDOW - 0x10_0000));
        // The cell's first page: the whole cell, the window there always was.
        assert_eq!(tail_of(cell + 0xffff, cell + 0x1_0000), (cell, WINDOW));
        let end = cell + WINDOW;
        let tail = |from: u64| (cell + from, WINDOW - from);
        // Nothing there, or only tails that begin above the ask.
        assert_eq!(longest_tail([].into_iter(), ask, ask + 1), None);
        assert_eq!(longest_tail([tail(0x20_0000)].into_iter(), ask, ask + 1), None);
        // The longest of those that hold the ask; windows that do not reach
        // the cell's end (cut on a finer grid for asks with a length) and
        // windows of other cells are not tails.
        let there = [
            (cell - WINDOW, WINDOW),
            (cell, 0x4_0000),
            tail(0x8_0000),
            tail(0x10_0000),
            (cell + 0x10_0000, 0x4_0000),
            tail(0x20_0000),
        ];
        assert_eq!(longest_tail(there.into_iter(), ask, ask + 1), Some(tail(0x8_0000)));
        let (start, bytes) = tail(0x8_0000);
        assert!(start <= ask && start + bytes == end);
        // The whole cell's window is the longest tail of all.
        let with_whole = [(cell, WINDOW), tail(0x8_0000)];
        assert_eq!(longest_tail(with_whole.into_iter(), ask, ask + 1), Some((cell, WINDOW)));
    }

    /// The setting takes powers of two from 64 KiB to 4 MiB; anything else
    /// leaves the grid as it was.
    #[test]
    fn the_grid_is_a_power_of_two_or_the_default() {
        assert_eq!(grid(None), WINDOW);
        assert_eq!(grid(Some(4096)), WINDOW);
        assert_eq!(grid(Some(1024)), 1 << 20);
        assert_eq!(grid(Some(256)), 256 << 10);
        assert_eq!(grid(Some(64)), 64 << 10);
        for bad in [0, 32, 100, 1000, 8192] {
            assert_eq!(grid(Some(bad)), WINDOW, "{bad}");
        }
    }

    /// A window holds its ask and is cut on the grid; on the default grid
    /// it is the window there always was.
    #[test]
    fn windows_hold_their_ask_on_the_grid() {
        let (address, end) = (0xd_1234_5678u64, 0xd_1234_5678u64 + 0x9000);
        assert_eq!(window_of(address, end, WINDOW), (0xd_1200_0000, 4 << 20));
        assert_eq!(window_of(address, end, 1 << 20), (0xd_1230_0000, 1 << 20));
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 256 << 10));
        // An ask across a grid line takes both cells.
        let end = address + 0x4_0000;
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 512 << 10));
        for g in [64u64 << 10, 256 << 10, 1 << 20, WINDOW] {
            let (start, len) = window_of(address, end, g);
            assert!(start <= address && start + len >= end);
            assert!(start % g == 0 && len % g == 0);
        }
    }
}

#[cfg(test)]
mod card_merge_tests {
    use super::{Card, Shadow};
    use std::sync::Mutex;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::Graphics::Dxgi::*;

    /// A plain buffer on the software adapter: what a copy's `buffer` and
    /// its card's `staging` are; the merge never touches them.
    fn warp_buffer() -> Option<ID3D12Resource> {
        // SAFETY: plain DXGI and D3D12 creation calls on the software adapter.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
            let adapter: IDXGIAdapter = factory.EnumWarpAdapter().ok()?;
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).ok()?;
            let device = device?;
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 64 << 10,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut buffer: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer)
                .ok()?;
            buffer
        }
    }

    /// The mixed landing the fetch inside flights must survive, on a real
    /// copy in the card's memory and its merge (`Shadow::card_merge_relay`):
    /// flights 5, 6, 7 in the air; 5 lands the old way with the queue's
    /// count at 7; the title wrote a byte that went up in send 7 into a
    /// piece flight 6's shaders write; 6 then lands from its own slot, which
    /// holds that byte as it was before send 7. The notes of sends are
    /// dropped as `card_dirty` drops them, below the mark the old-way fetch
    /// sets (`crate::host::fallback_fetched_mark`): with the mark at the
    /// landed plans' send the title's byte survives and the shader's write
    /// lands; with the mark at the fetch's count (as before the fix) the
    /// title's byte is put back to the card's older one.
    #[test]
    fn a_title_byte_sent_after_a_flight_survives_its_slot() {
        let (Some(buffer), Some(staging)) = (warp_buffer(), warp_buffer()) else {
            return;
        };
        const LEN: usize = 64 << 10;
        let (title_byte, shader_byte) = (100usize, 200usize);
        let content: Vec<u8> = (0..LEN).map(|i| (i * 7 + 3) as u8).collect();
        let land = |mark: u64| -> Vec<u8> {
            let mut title = content.clone();
            let mut side = content.clone();
            // The title's byte, refreshed into the CPU's side and sent up in send 7.
            title[title_byte] ^= 0x5a;
            side[title_byte] = title[title_byte];
            let mut shadow = Shadow::new(buffer.clone(), side.as_mut_ptr(), 0, title.as_ptr() as u64, LEN as u64);
            shadow.card = Some(Card {
                staging: staging.clone(),
                before: Mutex::new(None),
                dirty: Mutex::default(),
                sent: Mutex::new(vec![(title_byte, title_byte + 1, 7)]),
                // 0: no card bytes counted (`Drop` takes them off again).
                size: 0,
                me: std::sync::OnceLock::new(),
            });
            // As `card_dirty` with the mark set by the old-way fetch.
            if let Some(card) = &shadow.card {
                card.sent.lock().unwrap().retain(|s| s.2 > mark);
            }
            // Flight 6's slot: the card's bytes behind its lists, before send 7.
            let mut slot = content.clone();
            slot[shader_byte] ^= 0xc3;
            let written = shadow.card_merge_relay(0, &slot, 6, &mut Vec::new());
            assert!(written > 0);
            drop(shadow);
            title
        };
        let fixed = land(crate::host::fallback_fetched_mark(true, 7, Some(5)));
        assert_eq!(fixed[title_byte], content[title_byte] ^ 0x5a, "the title's byte was lost");
        assert_eq!(fixed[shader_byte], content[shader_byte] ^ 0xc3, "the shader's write did not land");
        // The mark at the fetch's count: the note of send 7 is gone and the
        // older card byte is taken for a shader's write.
        let before = land(7);
        assert_eq!(before[title_byte], content[title_byte]);
    }

    /// A pagefile section with title views of it at the given (section
    /// offset, length), unmapped again on drop (fx #1385's test helper).
    struct MappedSection {
        section: usize,
        views: Vec<(usize, usize)>,
    }

    impl MappedSection {
        fn new(bytes: usize, mappings: &[(u64, usize)]) -> Self {
            use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
            use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, PAGE_READWRITE};
            // SAFETY: a fresh pagefile section for test views, closed on drop.
            let section = unsafe { CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, bytes as u32, std::ptr::null()) };
            assert!(!section.is_null());
            let section_id = section as usize;
            crate::inplace::title_memory_section(section_id, bytes as u64, true);
            let mut views = Vec::with_capacity(mappings.len());
            for &(offset, len) in mappings {
                // SAFETY: `offset + len <= bytes` in the section just made.
                let view = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, (offset >> 32) as u32, offset as u32, len) };
                assert!(!view.Value.is_null());
                let addr = view.Value as usize;
                crate::inplace::title_memory_view(addr, len, section_id, offset);
                views.push((addr, len));
            }
            Self { section: section_id, views }
        }
    }

    impl Drop for MappedSection {
        fn drop(&mut self) {
            use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
            use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
            for &(addr, len) in &self.views {
                crate::watch::title_memory_remapped(addr, len);
                // SAFETY: mapped in `MappedSection::new`; no copy uses it any more.
                unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: addr as *mut _ }) };
            }
            // SAFETY: the handle `CreateFileMappingW` gave in `MappedSection::new`.
            unsafe { CloseHandle(self.section as HANDLE) };
        }
    }

    /// A copy registered in the buffer table over its own CPU side, taken
    /// out again on drop (fx #1385's test helper).
    struct RegisteredShadow {
        resource: usize,
        start: u64,
        shadow: std::sync::Arc<Shadow>,
        backing: Vec<u8>,
    }

    impl RegisteredShadow {
        fn new(buffer: &ID3D12Resource, resource: usize, start: u64, len: usize) -> Self {
            let mut backing = vec![0u8; len];
            let shadow = std::sync::Arc::new(Shadow::new(buffer.clone(), backing.as_mut_ptr(), 0, start, len as u64));
            super::register(resource, start, len as u64);
            super::buffers().get_mut(&(start, resource)).unwrap().shadow = Some(shadow.clone());
            Self { resource, start, shadow, backing }
        }

        fn bytes(&self) -> &[u8] {
            &self.backing
        }
    }

    impl Drop for RegisteredShadow {
        fn drop(&mut self) {
            super::unregister(self.resource, self.start);
        }
    }

    /// A relay merge gives its bytes to a current sibling copy (also one
    /// at a view offset) and notes its page current, and leaves stale
    /// siblings stale: their next refresh takes the page from title
    /// memory (fx #1385, SalmanBarkat).
    #[test]
    fn relay_merge_updates_current_sibling_across_view_offsets_and_leaves_stale_sibling_stale() {
        let Some(buffer) = warp_buffer() else {
            return;
        };
        const PAGE: usize = super::PAGE;
        let mapped = MappedSection::new(2 * PAGE, &[(0, 2 * PAGE), (PAGE as u64, PAGE), (0, 2 * PAGE)]);
        let (v_owner, v_offset, v_stale) = (mapped.views[0].0, mapped.views[1].0, mapped.views[2].0);
        // SAFETY: `v_owner` is a writable view of 2 pages.
        unsafe { std::ptr::write_bytes((v_owner + PAGE) as *mut u8, 0x11, PAGE) };
        let owner = RegisteredShadow::new(&buffer, 0xA001, v_owner as u64, 2 * PAGE);
        // `cur` starts 64 bytes into `v_offset` (section offset `PAGE`).
        let cur = RegisteredShadow::new(&buffer, 0xA002, (v_offset + 64) as u64, PAGE - 128);
        let stale = RegisteredShadow::new(&buffer, 0xA003, v_stale as u64, 2 * PAGE);
        owner.shadow.update(v_owner, 2 * PAGE);
        cur.shadow.update(v_offset + 64, PAGE - 128);
        assert_eq!(cur.bytes()[64..80], [0x11; 16]);
        // A sibling with an older stamp: taken, then the title writes the page, then only the others take it again.
        let stale2 = RegisteredShadow::new(&buffer, 0xA004, (v_stale + PAGE) as u64, PAGE);
        stale2.shadow.update(v_stale + PAGE, PAGE);
        // SAFETY: a title write in page 1: it faults and opens the page.
        unsafe { ((v_stale + PAGE + 300) as *mut u8).write(0x22) };
        owner.shadow.update(v_owner + PAGE, PAGE);
        cur.shadow.update(v_offset + 64, PAGE - 128);
        assert_eq!(cur.bytes()[300 - 64], 0x22);
        let merged = [0xAAu8, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0, 0x42, 0x99];
        assert!(owner.shadow.put_back_own_split(v_owner + PAGE + 128, &merged));
        assert_eq!(&cur.bytes()[128 - 64..144 - 64], &merged);
        assert_eq!(cur.shadow.update(v_offset + 64, PAGE - 128), 0);
        assert_eq!(stale.shadow.update(v_stale + PAGE, PAGE), PAGE);
        assert_eq!(&stale.bytes()[PAGE + 128..PAGE + 144], &merged);
        assert_eq!(stale2.shadow.update(v_stale + PAGE, PAGE), PAGE);
        assert_eq!(&stale2.bytes()[128..144], &merged);
        assert_eq!(stale2.bytes()[300], 0x22);
    }

    /// A stretch over two pages gives a sibling only the pages it holds
    /// current, and a title write that opened a page's guard first keeps
    /// the sibling's page stale, so its refresh takes both writes
    /// (fx #1385, SalmanBarkat).
    #[test]
    fn relay_merge_handles_boundary_crossing_and_concurrent_title_write() {
        let Some(buffer) = warp_buffer() else {
            return;
        };
        const PAGE: usize = super::PAGE;
        let mapped = MappedSection::new(2 * PAGE, &[(0, 2 * PAGE), (0, 2 * PAGE)]);
        let (v_owner, v_sib) = (mapped.views[0].0, mapped.views[1].0);
        // SAFETY: a writable title view of 2 pages.
        unsafe { std::ptr::write_bytes(v_owner as *mut u8, 0x33, 2 * PAGE) };
        let owner = RegisteredShadow::new(&buffer, 0xB001, v_owner as u64, 2 * PAGE);
        // The sibling crosses the page boundary: `[PAGE - 16, PAGE + 32)`.
        let sib = RegisteredShadow::new(&buffer, 0xB002, (v_sib + PAGE - 16) as u64, 48);
        owner.shadow.update(v_owner, 2 * PAGE);
        sib.shadow.update(v_sib + PAGE - 16, 16);
        let cross1 = [0x5Au8; 16];
        assert!(owner.shadow.put_back_own_split(v_owner + PAGE - 8, &cross1));
        assert_eq!(&sib.bytes()[8..16], &cross1[..8]);
        assert_eq!(sib.shadow.update(v_sib + PAGE - 16, 16), 0);
        assert_eq!(sib.shadow.update(v_sib + PAGE, 32), 32);
        assert_eq!(&sib.bytes()[16..24], &cross1[8..16]);
        let cross2 = [0x7Cu8; 16];
        assert!(owner.shadow.put_back_own_split(v_owner + PAGE - 8, &cross2));
        assert_eq!(&sib.bytes()[8..24], &cross2);
        assert_eq!(sib.shadow.update(v_sib + PAGE - 16, 48), 0);
        // SAFETY: a title write in page 1: it faults and opens the page.
        unsafe { ((v_sib + PAGE + 24) as *mut u8).write(0xE1) };
        let after_write = [0x44u8; 8];
        assert!(owner.shadow.put_back_own_split(v_owner + PAGE + 4, &after_write));
        assert_eq!(sib.shadow.update(v_sib + PAGE, 32), 32);
        assert_eq!(&sib.bytes()[20..28], &after_write);
        assert_eq!(sib.bytes()[40], 0xE1);
    }

    /// The compare after a submission (`Shadow::differing`) cuts a range of
    /// 32 MiB or more into slices on several threads, each cut on a piece of
    /// title memory. A copy that starts 32 KiB into a piece, compared from
    /// its first byte: the first cut lay below the copy's start, so the
    /// subtraction wrapped (and panicked with overflow checks), and in a
    /// release build the first slice was never compared. Every changed byte
    /// is found now, in the first slice too, and no unchanged piece.
    #[test]
    fn a_big_compare_finds_changes_in_its_first_slice() {
        let Some(buffer) = warp_buffer() else {
            return;
        };
        const LEN: usize = 48 << 20;
        let before = vec![0u8; LEN];
        let mut copy = before.clone();
        let changed = [0usize, 100, (64 << 10) - 1, (64 << 10) + 5, 3 << 20, 20 << 20, 40 << 20, LEN - 1];
        for &at in &changed {
            copy[at] = 1;
        }
        // A title address 32 KiB into a 64 KiB piece (never read: the
        // compare reads the copy's own bytes).
        let start = 0x0012_3456_8000u64;
        let shadow = Shadow::new(buffer, copy.as_mut_ptr(), 0, start, LEN as u64);
        let found = shadow.differing(0, LEN, &before);
        drop(shadow);
        for &at in &changed {
            assert!(found.iter().any(|&(a, n)| (a..a + n).contains(&at)), "the change at {at:#x} was not found: {found:x?}");
        }
        for &(a, n) in &found {
            assert!(changed.iter().any(|&at| (a..a + n).contains(&at)), "an unchanged piece at {a:#x}+{n:#x}");
            // Cut on pieces of title memory: each ends on a piece or at the range's end.
            assert!((start as usize + a + n).is_multiple_of(super::PIECE) || a + n == LEN, "{a:#x}+{n:#x}");
        }
    }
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

#[cfg(all(test, windows))]
mod parts_tests {
    use super::{PAGE, REFRESH_PARTS, Shadow, TEST_REFRESH_PARTS, find, register, unregister};
    use crate::watch::{TEST_JOURNAL_TABLES, TEST_LIGHT};
    use std::sync::Arc;
    use std::sync::atomic::Ordering::Relaxed;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
    const MEM_WRITE_WATCH: u32 = 0x20_0000;
    const LEN: usize = 4 * PAGE;

    /// Four write-watched pages of title memory, every byte written (a page nothing ever touched is made by the
    /// first read of it and then counts as written), and their host copy.
    fn title() -> (usize, Arc<Shadow>) {
        // SAFETY: a fresh write-watched allocation, freed by `done`.
        let p = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        assert_ne!(p, 0);
        // SAFETY: committed memory of ours, `LEN` bytes.
        unsafe { std::ptr::write_bytes(p as *mut u8, 7, LEN) };
        register(p, p as u64, LEN as u64);
        (p, find(p as u64, LEN as u64).expect("a host copy"))
    }

    fn done(p: usize, shadow: Arc<Shadow>) {
        drop(shadow);
        unregister(p, p as u64);
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    fn write(at: usize, byte: u8) {
        // SAFETY: committed memory of a test's allocation.
        unsafe { (at as *mut u8).write(byte) };
    }

    /// The copy's byte for title address `at`.
    fn held(shadow: &Shadow, p: usize, at: usize) -> u8 {
        // SAFETY: inside the copy's mapping.
        unsafe { *shadow.data.add(at - p) }
    }

    /// Without the switch a stale page held in part is copied in again at every refresh; with it once, then what
    /// is missing of a wider part, then again after a write; parts join, and those that come to all of a page
    /// note it taken. The same by the journal's tree, by its tables, and with the tables held against the tree.
    #[test]
    fn a_part_taken_of_a_stale_page_is_not_taken_again() {
        if crate::host::host().is_none() {
            return; // no host GPU
        }
        let differing = || [3, 4, 5].map(|i| crate::watch::JOURNAL_TABLES[i].load(Relaxed));
        let before = differing();
        for tables in [0, 1, 2] {
            TEST_JOURNAL_TABLES.set(Some(tables));
            // As ever.
            TEST_REFRESH_PARTS.set(Some(0));
            let (p, shadow) = title();
            assert_eq!(shadow.update(p, LEN), LEN);
            write(p + PAGE + 200, 1);
            for _ in 0..3 {
                assert_eq!(shadow.update(p + PAGE + 100, 1000), 1000, "without the switch: at every refresh");
            }
            done(p, shadow);
            // With the switch.
            TEST_REFRESH_PARTS.set(Some(1));
            let (p, shadow) = title();
            let p1 = p + PAGE;
            assert_eq!(shadow.update(p, LEN), LEN);
            write(p1 + 200, 1);
            assert_eq!(shadow.update(p1 + 100, 1000), 1000, "the first refresh after the write");
            assert_eq!(held(&shadow, p, p1 + 200), 1);
            assert_eq!(shadow.update(p1 + 100, 1000), 0, "held already");
            assert_eq!(shadow.update(p1 + 50, 2000), 50 + 950, "what is missing on both sides");
            assert_eq!(shadow.update(p1 + 50, 2000), 0);
            assert_eq!(shadow.update(p1 + 500, 100), 0, "inside the part");
            write(p1 + 300, 2);
            assert_eq!(shadow.update(p1 + 50, 2000), 2000, "written since: nothing of the note stands");
            assert_eq!(held(&shadow, p, p1 + 300), 2);
            assert_eq!(shadow.update(p1 + 50, 2000), 0);
            // A second part of the page, apart from the first.
            assert_eq!(shadow.update(p1 + 0x8000, 0x100), 0x100);
            assert_eq!(shadow.update(p1 + 0x8000, 0x100), 0);
            assert_eq!(shadow.update(p1 + 50, 2000), 0, "the first part is still noted");
            assert_eq!(shadow.parts_held.load(Relaxed), 1);
            // The page whole: noted taken, its note of parts gone.
            assert_eq!(shadow.update(p1, PAGE), PAGE);
            assert_eq!(shadow.parts_held.load(Relaxed), 0);
            assert_eq!(shadow.update(p1 + 50, 2000), 0);
            // Two parts that come to all of a page.
            let p2 = p + 2 * PAGE;
            write(p2 + 10, 3);
            assert_eq!(shadow.update(p2, 100), 100);
            assert_eq!(shadow.update(p2 + 100, PAGE - 100), PAGE - 100);
            assert_eq!(shadow.parts_held.load(Relaxed), 0, "the page is noted taken");
            assert_eq!(shadow.update(p2, PAGE), 0);
            assert_eq!(held(&shadow, p, p2 + 10), 3);
            // A write to a page whose parts were noted taken is found as for any page.
            write(p2 + 10, 4);
            assert_eq!(shadow.update(p, LEN), PAGE);
            assert_eq!(held(&shadow, p, p2 + 10), 4);
            done(p, shadow);
        }
        assert_eq!(differing(), before, "the tables' lists and answers are the tree's");
        TEST_JOURNAL_TABLES.set(None);
        TEST_REFRESH_PARTS.set(None);
    }

    /// A page the copy never took whole: its part is copied once, not at every refresh (the journal's list names
    /// such a page too, for the part's note to be held against its last write).
    #[test]
    fn a_part_of_a_page_never_taken_whole_is_taken_once() {
        if crate::host::host().is_none() {
            return; // no host GPU
        }
        for tables in [0, 1, 2] {
            TEST_JOURNAL_TABLES.set(Some(tables));
            TEST_REFRESH_PARTS.set(Some(0));
            let (p, shadow) = title();
            assert_eq!(shadow.update(p + 100, 1000), 1000);
            assert_eq!(shadow.update(p + 100, 1000), 1000, "without the switch: at every refresh");
            done(p, shadow);
            TEST_REFRESH_PARTS.set(Some(1));
            let (p, shadow) = title();
            assert_eq!(shadow.update(p + 100, 1000), 1000);
            assert_eq!(shadow.update(p + 100, 1000), 0);
            // On into the next page: the rest of this one, and the first bytes of that one.
            assert_eq!(shadow.update(p + 100, PAGE), (PAGE - 1100) + 100);
            assert_eq!(shadow.update(p + 100, PAGE), 0);
            assert_eq!(shadow.parts_held.load(Relaxed), 2);
            write(p + 150, 9);
            assert_eq!(shadow.update(p + 100, PAGE), PAGE - 100, "the page written, not the one after it");
            assert_eq!(held(&shadow, p, p + 150), 9);
            done(p, shadow);
        }
        TEST_JOURNAL_TABLES.set(None);
        TEST_REFRESH_PARTS.set(None);
    }

    /// `=check` copies as without the switch, keeps the notes, and holds what the switch would have left alone
    /// against title memory: a copy that is not what title memory holds, with no write to explain it, is counted.
    #[test]
    fn check_copies_as_ever_and_counts_a_part_that_is_not_title_memory() {
        if crate::host::host().is_none() {
            return; // no host GPU
        }
        TEST_REFRESH_PARTS.set(Some(2));
        let (p, shadow) = title();
        let p1 = p + PAGE;
        assert_eq!(shadow.update(p, LEN), LEN);
        write(p1 + 200, 1);
        let counts = || [7, 8, 9].map(|i| REFRESH_PARTS[i].load(Relaxed));
        let before = counts();
        assert_eq!(shadow.update(p1 + 100, 1000), 1000);
        assert_eq!(counts(), before, "nothing held yet: nothing to hold against title memory");
        assert_eq!(shadow.update(p1 + 100, 1000), 1000, "copied as ever");
        assert_eq!(counts(), [before[0] + 1, before[1], before[2]], "held, and what title memory holds");
        assert!(shadow.copied.lock().unwrap()[1] < crate::watch::last_write(p1 / PAGE), "the page is never noted taken");
        // The copy is made wrong by hand: the switch would have left it so.
        // SAFETY: inside the copy's mapping; nothing else has the copy.
        unsafe { *shadow.data.add(PAGE + 150) ^= 0xff };
        assert_eq!(shadow.update(p1 + 100, 1000), 1000);
        assert_eq!(counts(), [before[0] + 2, before[1] + 1, before[2]], "counted: a part that is not title memory");
        assert_eq!(held(&shadow, p, p1 + 150), 7, "and copied over, as without the switch");
        // The notes it kept are the switch's own.
        TEST_REFRESH_PARTS.set(Some(1));
        assert_eq!(shadow.update(p1 + 100, 1000), 0);
        done(p, shadow);
        TEST_REFRESH_PARTS.set(None);
    }

    /// Before asking (the light refresh, here inside a submission's standing asking): a range whose first page is
    /// held in part by a note that is current is known to have nothing new, the pages after it by their own notes.
    #[test]
    fn nothing_new_is_known_by_a_parts_note() {
        if crate::host::host().is_none() {
            return; // no host GPU
        }
        TEST_REFRESH_PARTS.set(Some(1));
        TEST_LIGHT.set(Some(true));
        let (p, shadow) = title();
        let (p1, p2, p3) = (p + PAGE, p + 2 * PAGE, p + 3 * PAGE);
        assert_eq!(shadow.update(p, LEN), LEN);
        write(p1 + 200, 1);
        crate::watch::ask_once(&[(p, p + LEN)]);
        assert!(!shadow.nothing_new(p1 + 100, p3), "the page was found written");
        let quick = REFRESH_PARTS[6].load(Relaxed);
        assert_eq!(shadow.update(p1 + 100, p3 - (p1 + 100)), PAGE - 100, "the first page's part; the next page is current");
        assert!(shadow.nothing_new(p1 + 100, p3), "by the part's note, and the next page's own");
        assert!(shadow.nothing_new(p1 + 300, p2), "inside the part");
        assert!(!shadow.nothing_new(p1 + 50, p3), "more of the page than the part holds");
        assert_eq!(REFRESH_PARTS[6].load(Relaxed), quick + 2);
        assert_eq!(shadow.update(p1 + 100, p3 - (p1 + 100)), 0);
        // The next submission's asking finds a write: the note no longer says so.
        write(p1 + 400, 2);
        crate::watch::ask_once(&[(p, p + LEN)]);
        assert!(!shadow.nothing_new(p1 + 100, p3));
        assert_eq!(shadow.update(p1 + 100, p3 - (p1 + 100)), PAGE - 100);
        assert_eq!(held(&shadow, p, p1 + 400), 2);
        assert!(shadow.nothing_new(p1 + 100, p3));
        crate::watch::ask_once_end();
        done(p, shadow);
        TEST_LIGHT.set(None);
        TEST_REFRESH_PARTS.set(None);
    }
}

#[cfg(all(test, windows))]
mod merge_parts_tests {
    use super::{MERGE_PARTS, MERGED, PAGE, PARTS_MOST, Shadow, TEST_MERGE_PARTS, find, parts_join, parts_missing, register, take_snapshots, unregister};
    use std::sync::Arc;
    use std::sync::atomic::Ordering::Relaxed;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
    const MEM_WRITE_WATCH: u32 = 0x20_0000;
    const LEN: usize = 3 * PAGE;

    /// What is missing of a range beside stretches held, and a range joined to them.
    #[test]
    fn stretches_held_missing_and_joined() {
        let missing = |held: &[(usize, usize)], a: usize, b: usize| {
            let mut out = [(0, 0); 8];
            let (n, kept) = parts_missing(held, a, b, &mut out);
            (out[..n].to_vec(), kept)
        };
        assert_eq!(missing(&[], 10, 20), (vec![(10, 20)], 0));
        assert_eq!(missing(&[(0, 30)], 10, 20), (vec![], 10));
        assert_eq!(missing(&[(12, 15)], 10, 20), (vec![(10, 12), (15, 20)], 3));
        assert_eq!(missing(&[(0, 12), (15, 17), (19, 40)], 10, 20), (vec![(12, 15), (17, 19)], 5));
        assert_eq!(missing(&[(0, 10), (20, 30)], 10, 20), (vec![(10, 20)], 0), "touching is not holding");
        assert_eq!(missing(&[(0, 5), (30, 40)], 10, 20), (vec![(10, 20)], 0));
        let joined = |held: &[(usize, usize)], a: usize, b: usize| {
            let mut held = held.to_vec();
            parts_join(&mut held, a, b);
            held
        };
        assert_eq!(joined(&[], 10, 20), [(10, 20)]);
        assert_eq!(joined(&[(0, 5), (30, 40)], 10, 20), [(0, 5), (10, 20), (30, 40)]);
        assert_eq!(joined(&[(0, 10), (20, 30), (50, 60)], 10, 20), [(0, 30), (50, 60)], "one with those it touches");
        assert_eq!(joined(&[(12, 15)], 10, 20), [(10, 20)]);
        let many: Vec<(usize, usize)> = (0..PARTS_MOST).map(|i| (i * 100, i * 100 + 10)).collect();
        assert_eq!(joined(&many, 5000, 5010), [(5000, 5010)], "one more than the most: it alone stays");
        // What is missing never needs more room than there is.
        let mut out = [(0, 0); 8];
        assert_eq!(parts_missing(&many, 5, PARTS_MOST * 100, &mut out).0, PARTS_MOST);
    }

    /// Three write-watched pages of title memory, every byte written, their host copy taken whole, and shaders
    /// given the second half of the first page and the first half of the second.
    fn given() -> (usize, Arc<Shadow>, &'static mut [u8]) {
        // SAFETY: a fresh write-watched allocation, freed by `done`.
        let p = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        assert_ne!(p, 0);
        // SAFETY: committed memory of ours, `LEN` bytes, until `done`.
        let title = unsafe { std::slice::from_raw_parts_mut(p as *mut u8, LEN) };
        for (i, b) in title.iter_mut().enumerate() {
            *b = (i * 7 + i / 251) as u8;
        }
        register(p, p as u64, LEN as u64);
        let shadow = find(p as u64, LEN as u64).expect("a host copy");
        shadow.update(p, LEN);
        shadow.writing(p + PAGE / 2, PAGE);
        take_snapshots();
        (p, shadow, title)
    }

    fn done(p: usize, shadow: Arc<Shadow>) {
        drop(shadow);
        unregister(p, p as u64);
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// The copy's bytes of the range given to shaders are the title's.
    fn merged(shadow: &Shadow, title: &[u8]) -> bool {
        // SAFETY: the copy's mapping holds `LEN` bytes.
        let copy = unsafe { std::slice::from_raw_parts(shadow.data, LEN) };
        copy[PAGE / 2..PAGE + PAGE / 2] == title[PAGE / 2..PAGE + PAGE / 2]
    }

    /// Without the switch a page the range holds in part is looked at again at every look; with it once, and
    /// again only after the title wrote it; a second range beside the first is looked at for what is new of it.
    #[test]
    fn a_part_the_look_took_is_not_looked_at_again() {
        if crate::host::host().is_none() {
            return; // no host GPU
        }
        let looks = || MERGED[0].load(Relaxed);
        let mut runs_left = 4096;
        // As ever.
        TEST_MERGE_PARTS.set(Some(0));
        let (p, shadow, title) = given();
        title[PAGE / 2 + 0x1000] ^= 0x5A;
        title[PAGE + 0x100] ^= 0x5A;
        for _ in 0..3 {
            let was = looks();
            assert!(!shadow.merge_under_writes(p, LEN, &mut runs_left));
            assert_eq!(looks() - was, 2, "without the switch: both pages at every look");
        }
        assert!(merged(&shadow, title));
        done(p, shadow);
        // With the switch.
        TEST_MERGE_PARTS.set(Some(1));
        let (p, shadow, title) = given();
        title[PAGE / 2 + 0x1000] ^= 0x5A;
        title[PAGE + 0x100] ^= 0x5A;
        // (A byte of the first page outside the range: the page is written, the range's part of it is as it was.)
        title[0x100] ^= 0x5A;
        let was = looks();
        assert!(!shadow.merge_under_writes(p, LEN, &mut runs_left));
        assert_eq!(looks() - was, 2, "the first look after the writes");
        assert!(merged(&shadow, title));
        let (was, skipped) = (looks(), MERGE_PARTS[1].load(Relaxed));
        assert!(!shadow.merge_under_writes(p, LEN, &mut runs_left));
        assert!(!shadow.merge_under_writes(p, LEN, &mut runs_left));
        assert_eq!(looks(), was, "noted: not looked at again");
        assert_eq!(MERGE_PARTS[1].load(Relaxed) - skipped, 4);
        // The title writes the first page's part again: that page is looked at, the other is not.
        title[PAGE / 2 + 0x2000] ^= 0x33;
        let was = looks();
        assert!(!shadow.merge_under_writes(p, LEN, &mut runs_left));
        assert_eq!(looks() - was, 1);
        assert!(merged(&shadow, title));
        // Shaders are given more of the second page: only that is new to the look.
        shadow.writing(p + PAGE + PAGE / 2, 0x4000);
        take_snapshots();
        let was = looks();
        assert!(!shadow.merge_under_writes(p, LEN, &mut runs_left));
        assert!(looks() - was <= 1, "at most the new stretch");
        let was = looks();
        assert!(!shadow.merge_under_writes(p, LEN, &mut runs_left));
        assert_eq!(looks(), was);
        done(p, shadow);
        TEST_MERGE_PARTS.set(None);
    }

    /// `=check` looks at everything as without the switch and finds nothing changed where the switch would not
    /// have looked; a reference made to differ there by hand, with no write to explain it, is counted.
    #[test]
    fn check_looks_as_ever_and_counts_a_change_in_a_noted_part() {
        if crate::host::host().is_none() {
            return; // no host GPU
        }
        TEST_MERGE_PARTS.set(Some(2));
        let (p, shadow, title) = given();
        title[PAGE / 2 + 0x1000] ^= 0x5A;
        title[PAGE + 0x100] ^= 0x5A;
        let mut runs_left = 4096;
        let counts = || [5, 6, 7].map(|i| MERGE_PARTS[i].load(Relaxed));
        let (before, was) = (counts(), MERGED[0].load(Relaxed));
        assert!(!shadow.merge_under_writes(p, LEN, &mut runs_left));
        assert_eq!(counts(), before, "nothing noted yet");
        assert!(!shadow.merge_under_writes(p, LEN, &mut runs_left));
        assert_eq!(MERGED[0].load(Relaxed) - was, 4, "looked at as ever, both times");
        assert_eq!(counts(), [before[0] + 2, before[1], before[2]], "two looks over noted parts, nothing changed in them");
        // The reference is made to differ from title memory inside the first page's noted part.
        {
            let mut reference = shadow.before.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: the snapshot's allocation holds the copy's `LEN` bytes (`writing`).
            unsafe { *reference.as_mut().expect("the snapshot").as_mut_ptr().add(PAGE / 2 + 0x3000) ^= 0x44 };
        }
        assert!(!shadow.merge_under_writes(p, LEN, &mut runs_left));
        assert_eq!(counts(), [before[0] + 4, before[1] + 1, before[2]], "counted: bytes the switch would have left out");
        assert!(merged(&shadow, title));
        done(p, shadow);
        TEST_MERGE_PARTS.set(None);
    }
}
