//! Texture contents the title writes itself (decision 0007, "Texture
//! memory"): streamed pages, layout-library copies, movie frames, glyph
//! atlases. Such a texture lives in console memory in its tiled layout;
//! before a submission samples its host copy, the memory is detiled into a
//! staging buffer when its content changed, and the staging buffer is
//! copied into the host texture.
//!
//! "Changed" means a page of the memory was written since the last detiling
//! ([`crate::watch`]), in write-watched memory; in physical-page views,
//! which cannot be watched, a content hash of the whole memory at every
//! submission that samples it.
//!
//! shortcut: a change detiles the whole texture, not the pages written.
//! Only textures read through descriptor tables are brought up to date
//! (directly indexed views are not known per draw); plane 0 is uploaded
//! (every mip and array slice), depth and stencil planes are not.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::{HostList, host};
use crate::object::This;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A texture's upload state: the staging buffer laid out as the host
/// texture's subresources, and what was last detiled.
pub(crate) struct Staging {
    buffer: ID3D12Resource,
    /// Its bytes.
    #[cfg(feature = "diagnostics")]
    total: u64,
    data: *mut u8,
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    layout: victory_formats::texture::Layout,
    /// Mips per array slice.
    mips: u32,
    /// The first of them that is uploaded, and the bytes of title memory
    /// read for it and the smaller ones.
    first: u32,
    size: usize,
    /// The staging buffer's bytes (counted in `STAGED` while it lives).
    bytes: u64,
    memory: *const u8,
    last: Mutex<Last>,
    /// Whether the staging buffer was detiled since a submitted list last
    /// uploaded it, and whether one has uploaded it at all: a list records
    /// the upload only then. (Every list that sampled a title texture
    /// uploaded all of it again, changed or not: 5,411 subresource copies
    /// of 1,120 textures in one frame of run 18.)
    dirty: std::sync::atomic::AtomicBool,
    uploaded: std::sync::atomic::AtomicBool,
    /// When a list last recorded a use of it (`crate::host::moment`).
    used: std::sync::atomic::AtomicU64,
    /// Levels on demand (`crate::tiles`): the texture's host copy was made
    /// without memory of its own when the staging buffer was made.
    on_demand: bool,
    /// For such a texture: the levels that were the title's at the last
    /// detiling (a bit a level; the staging buffer holds zeros for the
    /// others), and what that was judged by ([`Staging::judgement`]).
    detiled: std::sync::atomic::AtomicU32,
    judged: [std::sync::atomic::AtomicU64; 2],
    /// For such a texture: when an upload last left a held level without
    /// tiles (`crate::host::moment`, never 0; 0: none did). The upload is
    /// recorded again about a second later if the card has room by then
    /// ([`upload`]).
    waiting: std::sync::atomic::AtomicU64,
    /// The size of the buffer if it came from a pool and goes back to it
    /// when the staging goes: the host's upload pool with
    /// `VICTORY_UPLOAD_POOL=1` (`crate::host::give_upload_buffer`), else the
    /// pool of spare staging buffers ([`staging_buffer`]); 0: a buffer of
    /// its own, released when this is dropped.
    pooled: u64,
    /// The fence value behind the last submission sent ahead whose list
    /// copies from the staging buffer ([`staging_wait`]); 0: none. Until the
    /// card has reached it, the card may still be reading the buffer.
    sent: std::sync::atomic::AtomicU64,
}

/// A staging buffer nothing holds: the buffer and where it is mapped.
struct Spare(ID3D12Resource, usize);

// SAFETY: a D3D12 buffer and its mapping, touched by nobody while it is
// spare.
unsafe impl Send for Spare {}

/// Spare staging buffers by size (a power of two), and their bytes in all.
static SPARE: Mutex<(std::collections::BTreeMap<u64, Vec<Spare>>, u64)> =
    Mutex::new((std::collections::BTreeMap::new(), 0));
/// The most bytes kept spare, and the largest buffer that is pooled.
const SPARE_MOST: (u64, u64) = (256 << 20, 8 << 20);
/// Staging buffers taken from the spare ones, and made, since the start.
pub(crate) static SPARE_STATS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// A mapped upload buffer of `total` bytes for a texture's staging, all
/// zeros, and its pool size (0: not pooled).
///
/// Every texture the title streams in got a buffer of its own from the
/// host and gave it back when its staging went: about a quarter of a
/// millisecond to make (run 213's profile: 25 ms a frame on the recording
/// threads for some 100 uploads, most of it the graphics kernel waiting)
/// and more to free on the thread that submits. A streaming burst is 200
/// to 500 uploads in a frame (run 222), and those are the frames that
/// dip. Buffers of up to 8 MiB are now kept by size and used again,
/// zeroed as a new one is (levels not there yet must read as zeros).
/// `VICTORY_STAGING_POOL=0`: made and freed each time, as before.
/// `VICTORY_STAGING_POOL=alt`: twenty seconds with the pool, twenty
/// without, in turn, each change said in the log: a buffer made without
/// is freed as before, and the spare ones wait for the next turn.
/// `VICTORY_STAGING_POOL_MB`: the most kept spare (256 unless said).
fn staging_buffer(host: &crate::host::Host, total: u64) -> Option<(ID3D12Resource, *mut u8, u64)> {
    let size = total.max(64 << 10).next_power_of_two();
    if size > SPARE_MOST.1 || !staging_pool() {
        // (Counted as made: the frame log's "staging N made" is then the
        // buffers of a run without the pool too.)
        SPARE_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return host.upload_buffer(total).map(|(buffer, data)| (buffer, data, 0));
    }
    let spare = {
        let mut all = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let taken = all.0.get_mut(&size).and_then(Vec::pop);
        if taken.is_some() {
            all.1 -= size;
        }
        taken
    };
    if let Some(Spare(buffer, data)) = spare {
        SPARE_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: the buffer's own mapping, `size` bytes, which nothing
        // else holds.
        unsafe { std::ptr::write_bytes(data as *mut u8, 0, total as usize) };
        return Some((buffer, data as *mut u8, size));
    }
    SPARE_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    host.upload_buffer(size).map(|(buffer, data)| (buffer, data, size))
}

/// Whether staging buffers are taken from and returned to the spare ones
/// now (`VICTORY_STAGING_POOL`).
fn staging_pool() -> bool {
    /// 0 off, 1 on, 2 in turn.
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| match std::env::var("VICTORY_STAGING_POOL").as_deref() {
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
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "texture staging buffers are taken from the spare ones from now (VICTORY_STAGING_POOL=alt): {}",
                    if on { "ON" } else { "off, made and freed each time" }
                );
            }
            on
        }
    }
}

/// The most bytes of staging buffers kept spare (`VICTORY_STAGING_POOL_MB`).
fn spare_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_STAGING_POOL_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).map_or(SPARE_MOST.0, |mb| mb << 20)
    })
}

/// What a texture's staging buffer holds: the hash of the memory detiled
/// (memory not watched; [`digest`]), or the write-watch asking it was
/// detiled after.
#[derive(Default)]
struct Last {
    hash: Option<Digest>,
    asked: u64,
    /// The frame a partly mapped texture was last read in.
    partial: Option<u64>,
    /// The texture was found changed without a write the guard saw
    /// ([`Staging::unseen_write`]): it is hashed at every check until this
    /// frame.
    unguarded: u64,
    /// The frame it was read in ahead of its submission
    /// ([`Staging::refresh_ahead`]).
    ahead: Option<u64>,
    /// With `VICTORY_TEXTURE_TURNS_EVEN`: the turn dealt to the texture for
    /// the hash that finds writes the guard does not see ([`Turn`]).
    turn: Option<Turn>,
    /// With `VICTORY_TEXTURE_TURNS_EVEN`: the last frame the texture was
    /// checked in under the guard, and the frames in a row up to it in which
    /// its dealt turn had not come ([`turn_missed`]).
    waited: (u64, u8),
}

impl Last {
    /// Whether memory that hashes to `now` is what the staging buffer holds (the hash it was detiled from).
    /// With `VICTORY_TEXTURE_HASH_FAST=check` BLAKE3 says, and the 128-bit hash is held against it: where one finds
    /// the memory changed and the other does not, that is counted and said ([`HASH_FAST`]).
    fn same(&self, now: Digest) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let (Some(Digest::Both(strong, fast)), Digest::Both(strong_now, fast_now)) = (self.hash, now) else {
            return self.hash == Some(now);
        };
        let (by_strong, by_fast) = (strong == strong_now, fast == fast_now);
        HASH_FAST[2].fetch_add(1, Relaxed);
        if by_strong != by_fast {
            let n = HASH_FAST[if by_fast { 3 } else { 4 }].fetch_add(1, Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                tracing::warn!(
                    "VICTORY_TEXTURE_HASH_FAST=check: {} ({n} such so far)",
                    if by_fast {
                        "BLAKE3 finds a texture's memory changed and the 128-bit hash does not: a change the switch would miss"
                    } else {
                        "the 128-bit hash finds a texture's memory changed and BLAKE3 does not: the same bytes hashed two ways"
                    }
                );
            }
        }
        by_strong
    }
}

/// The hash of a texture's memory, as [`Last`] keeps it to tell whether the memory changed ([`digest`]).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Digest {
    /// BLAKE3, as ever.
    Strong(blake3::Hash),
    /// With `VICTORY_TEXTURE_HASH_FAST=1`: [`hash128`].
    Fast([u64; 2]),
    /// With `VICTORY_TEXTURE_HASH_FAST=check`: both, and BLAKE3 says ([`Last::same`]).
    Both(blake3::Hash, [u64; 2]),
}

/// `VICTORY_TEXTURE_HASH_FAST`: 0 off, 1 on, 2 check ([`digest`]).
fn hash_fast_mode() -> u8 {
    #[cfg(test)]
    if let Some(mode) = TEST_HASH_FAST.get() {
        return mode;
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("VICTORY_TEXTURE_HASH_FAST").as_deref() {
            Ok("1") => 1,
            Ok("check") => 2,
            _ => 0,
        };
        match mode {
            1 => tracing::info!("texture memory is hashed by a 128-bit hash that is not cryptographic (VICTORY_TEXTURE_HASH_FAST=1)"),
            2 => tracing::info!(
                "texture memory is hashed by BLAKE3 as ever and by the 128-bit hash beside it, and the two are held \
                 against each other (VICTORY_TEXTURE_HASH_FAST=check)"
            ),
            _ => {}
        }
        mode
    })
}

#[cfg(test)]
thread_local! {
    /// A test's choice for `VICTORY_TEXTURE_HASH_FAST` (0 off, 1 on, 2 check), for its thread only.
    static TEST_HASH_FAST: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// With `VICTORY_TEXTURE_HASH_FAST` set: textures hashed and their bytes, since the last line; and with `=check`,
/// since the start: comparisons of a texture's memory with what its staging buffer holds made by both hashes,
/// those where BLAKE3 found a change and the 128-bit hash none (a change the switch would miss), and those the
/// other way round (the same bytes hashed to two values: the hash is not a function of the bytes).
static HASH_FAST: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// The hash of a texture's tiled memory `bytes`, for telling at the next check whether it changed.
///
/// BLAKE3 unless `VICTORY_TEXTURE_HASH_FAST=1` (off by default): then [`hash128`]. The hash is kept in memory
/// only and held against the next one of the same texture; nothing needs it to resist anyone. skp (the cell,
/// c35 with the stack) has BLAKE3 at 1.84 ms a frame of the submitting threads, its AVX-512 code. What a weaker
/// hash can cost is a change it does not see (the texture keeps its old picture until the memory changes again);
/// `=check` hashes both ways, lets BLAKE3 say, and counts where the two differ on "changed" ([`Last::same`]).
fn digest(bytes: &[u8]) -> Digest {
    let mode = hash_fast_mode();
    if mode != 0 {
        HASH_FAST[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        HASH_FAST[1].fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
    }
    match mode {
        0 => Digest::Strong(blake3::hash(bytes)),
        1 => Digest::Fast(hash128(bytes)),
        _ => Digest::Both(blake3::hash(bytes), hash128(bytes)),
    }
}

/// With the frame-rate lines: what [`digest`] hashed per frame over `frames`, and what `=check` found.
pub(crate) fn hash_fast_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let mode = hash_fast_mode();
    if mode == 0 {
        return;
    }
    let [textures, bytes] = [0, 1].map(|i| HASH_FAST[i].swap(0, Relaxed) as f64 / frames);
    if mode == 2 {
        let [compared, missed, split] = [2, 3, 4].map(|i| HASH_FAST[i].load(Relaxed));
        tracing::info!(
            "texture memory hashed per frame (VICTORY_TEXTURE_HASH_FAST=check: by BLAKE3 and by the 128-bit hash): \
             {textures:.1} textures, {:.2} MB; since the start {compared} comparisons made by both, {missed} where BLAKE3 \
             found a change and the 128-bit hash none (must be 0), {split} where the 128-bit hash found one and BLAKE3 \
             none (must be 0)",
            bytes / 1e6
        );
    } else {
        tracing::info!(
            "texture memory hashed per frame by the 128-bit hash (VICTORY_TEXTURE_HASH_FAST=1): {textures:.1} textures, {:.2} MB",
            bytes / 1e6
        );
    }
}

/// A guarded texture nothing was seen writing is hashed in one frame of this many, its turn
/// ([`hash_turn_due`]): what the guard cannot see (a write to the same pages through another view) is found then.
const HASH_EVERY: u64 = 8;

/// `VICTORY_TEXTURE_TURNS_EVEN`: 0 off, 1 on, 2 check ([`hash_turn_due`]).
fn turns_even_mode() -> u8 {
    #[cfg(test)]
    if let Some(mode) = TEST_TURNS_EVEN.get() {
        return mode;
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("VICTORY_TEXTURE_TURNS_EVEN").as_deref() {
            Ok("1") => 1,
            Ok("check") => 2,
            _ => 0,
        };
        match mode {
            1 => tracing::info!(
                "guarded textures are dealt their turns for the hash that finds unseen writes, evenly by bytes over the \
                 eight frames (VICTORY_TEXTURE_TURNS_EVEN=1; by address they fall together)"
            ),
            2 => tracing::info!(
                "guarded textures take their turns for the hash that finds unseen writes by address as ever, and are \
                 dealt turns beside them that only count (VICTORY_TEXTURE_TURNS_EVEN=check)"
            ),
            _ => {}
        }
        mode
    })
}

#[cfg(test)]
thread_local! {
    /// A test's choice for `VICTORY_TEXTURE_TURNS_EVEN` (0 off, 1 on, 2 check), for its thread only.
    static TEST_TURNS_EVEN: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// The bytes of the live guarded textures dealt to each turn ([`Turn`]).
static TURN_BYTES: [std::sync::atomic::AtomicU64; HASH_EVERY as usize] =
    [const { std::sync::atomic::AtomicU64::new(0) }; HASH_EVERY as usize];

/// A guarded texture's dealt turn for the hash by turns: it is hashed in the frames whose number plus `key` is a
/// multiple of [`HASH_EVERY`]. Dealt at the texture's first check under the guard, to the turn with the fewest
/// bytes of live textures, and given back when its record goes ([`Last`]: the staging buffer dropped or told to
/// forget).
struct Turn {
    key: u8,
    bytes: u64,
}

impl Turn {
    fn deal(bytes: u64) -> Self {
        Turn { key: deal_in(&TURN_BYTES, bytes), bytes }
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        TURN_BYTES[usize::from(self.key)].fetch_sub(self.bytes, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The turn of `table` with the fewest bytes (the first of equals), `bytes` added to it.
fn deal_in(table: &[std::sync::atomic::AtomicU64; HASH_EVERY as usize], bytes: u64) -> u8 {
    use std::sync::atomic::Ordering::Relaxed;
    let key = (0..table.len()).min_by_key(|&key| table[key].load(Relaxed)).unwrap_or(0);
    table[key].fetch_add(bytes, Relaxed);
    key as u8
}

/// Hashing by turns counted. Since the last line: the bytes sent to the hash for their turn alone, by the frame's
/// number mod [`HASH_EVERY`]; with `=check` the bytes the dealt turns would send, the same way; the textures.
/// Since the start: the largest of those textures, and textures checked [`HASH_EVERY`] frames in a row without
/// their dealt turn (must be 0).
static TURN_HASHED: [std::sync::atomic::AtomicU64; HASH_EVERY as usize] =
    [const { std::sync::atomic::AtomicU64::new(0) }; HASH_EVERY as usize];
static TURN_WOULD: [std::sync::atomic::AtomicU64; HASH_EVERY as usize] =
    [const { std::sync::atomic::AtomicU64::new(0) }; HASH_EVERY as usize];
static TURN_TEXTURES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TURN_LARGEST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TURN_MISSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The frame number [`hash_turns_line`] last ran in.
static TURN_LINE_FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the guarded texture at `start`, `size` bytes, has its turn for the hash in `frame`; and with
/// `VICTORY_TEXTURE_TURNS_EVEN=check`, whether its dealt turn would be now.
///
/// By address, as ever: `frame + (start >> 16)` a multiple of [`HASH_EVERY`], "so the textures take turns". They
/// do not where the title places textures at multiples of 512 KB: all of those have the same turn. The cell at
/// 4,500 draws hashes 12.6-18.4 MB a frame this way (17 textures a frame, none of them changed), which is
/// 100-150 MB in the frames numbered 0 mod 8 and nothing in the seven between: 16-19 ms of the submit thread in
/// one frame, where its margin to the title is 6-9 ms. With the present not waited for
/// (`VICTORY_ASYNC_PRESENT`) that leaves a present unsent when the next comes, and the next waits for both:
/// 25-48 frames of 110-130 ms a run on those frame numbers (sk0b, sk4b, skp, ld1, sa0; the frame lines' texture
/// refresh is 20-24 ms in them against 2.2-2.5).
///
/// `VICTORY_TEXTURE_TURNS_EVEN=1` (off by default): the turn is dealt ([`Turn`]). A texture is hashed in one frame
/// of any [`HASH_EVERY`] in a row as before; which one is no longer its address. `=check` keeps the turns by
/// address and deals beside: [`hash_turns_line`] says where the same bytes would fall, and both count a texture
/// checked [`HASH_EVERY`] frames in a row without its dealt turn (must be 0: [`turn_missed`]).
fn hash_turn_due(last: &mut Last, start: usize, size: usize, frame: u64) -> (bool, Option<bool>) {
    let by_address = frame.wrapping_add((start >> 16) as u64).is_multiple_of(HASH_EVERY);
    let mode = turns_even_mode();
    if mode == 0 {
        return (by_address, None);
    }
    let key = last.turn.get_or_insert_with(|| Turn::deal(size as u64)).key;
    let dealt = frame.wrapping_add(u64::from(key)).is_multiple_of(HASH_EVERY);
    if turn_missed(&mut last.waited, frame, dealt) {
        let missed = TURN_MISSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if missed <= 8 {
            tracing::warn!(
                frame,
                start = format_args!("{start:#x}"),
                size,
                key,
                "VICTORY_TEXTURE_TURNS_EVEN: a guarded texture was checked eight frames in a row without its dealt turn"
            );
        }
    }
    if mode == 1 { (dealt, None) } else { (by_address, Some(dealt)) }
}

/// Keeps `waited`, the last frame a texture was checked in under the guard and the frames in a row up to it in
/// which its turn had not come (`due`); true when that makes [`HASH_EVERY`] of them. A turn is one frame number
/// of every [`HASH_EVERY`], so this is never true while the texture keeps its turn: the count of it is what
/// `VICTORY_TEXTURE_TURNS_EVEN` must leave at 0. A frame the texture was not checked in ends the row (nothing drew
/// it), and so does a second check in the same frame.
fn turn_missed(waited: &mut (u64, u8), frame: u64, due: bool) -> bool {
    let (seen, row) = *waited;
    if due {
        *waited = (frame, 0);
        return false;
    }
    if seen == frame {
        return false;
    }
    let row = if seen.checked_add(1) == Some(frame) { row + 1 } else { 1 };
    if u64::from(row) >= HASH_EVERY {
        *waited = (frame, 0);
        return true;
    }
    *waited = (frame, row);
    false
}

/// Counts `size` bytes sent to the hash in `frame` for their turn alone.
fn turn_hashed(frame: u64, size: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    TURN_HASHED[(frame % HASH_EVERY) as usize].fetch_add(size as u64, Relaxed);
    TURN_TEXTURES.fetch_add(1, Relaxed);
    TURN_LARGEST.fetch_max(size as u64, Relaxed);
}

/// How many of the frame numbers after `before` up to `upto` are `number` mod [`HASH_EVERY`].
fn frames_numbered(number: u64, before: u64, upto: u64) -> u64 {
    let to = |n: u64| (n + HASH_EVERY - number) / HASH_EVERY;
    to(upto).saturating_sub(to(before))
}

/// With the frame-rate lines, in every mode: the guarded textures hashed for their turn alone since the last
/// line (no write seen, not a movie's picture, not in the frames after an unseen change), per frame over `frames`
/// and by the frame's number mod [`HASH_EVERY`]; with `VICTORY_TEXTURE_TURNS_EVEN` what it counts.
pub(crate) fn hash_turns_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let frame = crate::frame::current();
    let before = TURN_LINE_FRAME.swap(frame, Relaxed);
    let hashed: [u64; HASH_EVERY as usize] = std::array::from_fn(|k| TURN_HASHED[k].swap(0, Relaxed));
    let would: [u64; HASH_EVERY as usize] = std::array::from_fn(|k| TURN_WOULD[k].swap(0, Relaxed));
    let textures = TURN_TEXTURES.swap(0, Relaxed) as f64 / frames;
    let all: u64 = hashed.iter().sum();
    if all == 0 && would.iter().all(|&bytes| bytes == 0) {
        return;
    }
    // MB in one frame of each number: the bytes over the frames of that number since the last line.
    let by_number = |bytes: &[u64; HASH_EVERY as usize]| {
        let mb: Vec<f64> = (0..HASH_EVERY)
            .map(|k| bytes[k as usize] as f64 / 1e6 / frames_numbered(k, before.min(frame), frame).max(1) as f64)
            .collect();
        let most = mb.iter().cloned().fold(0.0, f64::max);
        let mean = mb.iter().sum::<f64>() / mb.len() as f64;
        let list = mb.iter().map(|v| format!("{v:.1}")).collect::<Vec<_>>().join(" ");
        format!("{list} (the most {most:.1}, {:.1} times their mean)", if mean > 0.0 { most / mean } else { 0.0 })
    };
    let mode = turns_even_mode();
    let how = match mode {
        1 => "turns dealt by bytes: VICTORY_TEXTURE_TURNS_EVEN=1",
        2 => "turns by address as ever; VICTORY_TEXTURE_TURNS_EVEN=check deals beside",
        _ => "turns by address as ever",
    };
    let missed = TURN_MISSED.load(Relaxed);
    let counted = match mode {
        1 => format!("; textures checked eight frames in a row without their turn, since the start: {missed} (must be 0)"),
        2 => format!(
            "; dealt, the same bytes would fall: {}; textures that would be checked eight frames in a row without their \
             dealt turn, since the start: {missed} (must be 0)",
            by_number(&would)
        ),
        _ => String::new(),
    };
    tracing::info!(
        "guarded textures hashed for their turn alone ({how}): {textures:.1} textures {:.2} MB a frame; MB in a frame by its \
         number mod 8: {}; the largest such texture {:.1} MB{counted}",
        all as f64 / 1e6 / frames,
        by_number(&hashed),
        TURN_LARGEST.load(Relaxed) as f64 / 1e6
    );
}

/// A 128-bit hash of `bytes` that is not cryptographic: enough to tell whether a texture's memory changed since
/// it was last hashed, and several times faster than BLAKE3.
///
/// With AVX2, four 256-bit states take 128 bytes a step: each of their sixteen 64-bit words is XORed with its
/// word of the memory, and becomes the sum of its two halves times two odd 32-bit constants (`vpmuludq`). What
/// is left over, and everything on a processor without AVX2, goes through [`hash128_plain`]. The length goes
/// in at the end, so memory that grew by zeros hashes otherwise.
///
/// After n-romanovich's fxceless/victory-fork#1395 (02cd2e33, GPL-3.0-or-later), by hand: its constants and its
/// steps.
fn hash128(bytes: &[u8]) -> [u64; 2] {
    #[cfg(target_arch = "x86_64")]
    {
        static AVX2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *AVX2.get_or_init(|| std::is_x86_feature_detected!("avx2")) {
            // SAFETY: the processor has AVX2 (asked just above).
            return unsafe { hash128_avx2(bytes) };
        }
    }
    hash128_plain(bytes)
}

/// The four constants of [`hash128`]'s 64-bit steps.
const HASH_K: [u64; 4] = [0x9e37_79b9_7f4a_7c15, 0xc2b2_ae3d_27d4_eb4f, 0x1656_67b1_9e37_79f9, 0x85eb_ca77_c2b2_ae63];

/// The end of [`hash128`]: every bit of `x` into every bit of the result.
fn hash_mix(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// [`hash128`] without AVX2, and its tail with it: four 64-bit states over 32 bytes a step (XOR the word in,
/// multiply, rotate), then the words left over into the first state and the last bytes into the second.
fn hash128_plain(bytes: &[u8]) -> [u64; 2] {
    let [k0, k1, k2, k3] = HASH_K;
    let word = |at: &[u8]| u64::from_le_bytes([at[0], at[1], at[2], at[3], at[4], at[5], at[6], at[7]]);
    let mut s = [k0 ^ bytes.len() as u64, k1, k2, k3];
    let mut steps = bytes.chunks_exact(32);
    for step in &mut steps {
        s[0] = (s[0] ^ word(&step[0..8])).wrapping_mul(k1).rotate_left(27);
        s[1] = (s[1] ^ word(&step[8..16])).wrapping_mul(k2).rotate_left(31);
        s[2] = (s[2] ^ word(&step[16..24])).wrapping_mul(k3).rotate_left(29);
        s[3] = (s[3] ^ word(&step[24..32])).wrapping_mul(k0).rotate_left(33);
    }
    let mut rest = steps.remainder();
    while rest.len() >= 8 {
        s[0] = (s[0] ^ word(&rest[..8])).wrapping_mul(k2).rotate_left(29);
        rest = &rest[8..];
    }
    if !rest.is_empty() {
        let mut last = [0u8; 8];
        last[..rest.len()].copy_from_slice(rest);
        s[1] = (s[1] ^ u64::from_le_bytes(last)).wrapping_mul(k3).rotate_left(31);
    }
    let a = hash_mix(s[0] ^ s[2] ^ bytes.len() as u64);
    let b = hash_mix(s[1] ^ s[3] ^ a.rotate_left(17));
    [a ^ b.rotate_left(32), hash_mix(b ^ a)]
}

/// [`hash128`] with AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hash128_avx2(bytes: &[u8]) -> [u64; 2] {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi64, _mm256_loadu_si256, _mm256_mul_epu32, _mm256_set_epi64x, _mm256_set1_epi32,
        _mm256_srli_epi64, _mm256_storeu_si256, _mm256_xor_si256,
    };
    let [k0, k1, k2, k3] = HASH_K.map(|k| k as i64);
    let (m0, m1) = (_mm256_set1_epi32(0x9e37_79b1u32 as i32), _mm256_set1_epi32(0x85eb_ca77u32 as i32));
    /// Each 64-bit word: its low half times one constant plus its high half times the other.
    #[target_feature(enable = "avx2")]
    fn step(state: __m256i, memory: __m256i, low: __m256i, high: __m256i) -> __m256i {
        let x = _mm256_xor_si256(state, memory);
        _mm256_add_epi64(_mm256_mul_epu32(x, low), _mm256_mul_epu32(_mm256_srli_epi64(x, 32), high))
    }
    let mut a = [
        _mm256_set_epi64x(k0, k1, k2, k3),
        _mm256_set_epi64x(k1, k2, k3, k0),
        _mm256_set_epi64x(k2, k3, k0, k1),
        _mm256_set_epi64x(k3, k0, k1, k2),
    ];
    let mut blocks = bytes.chunks_exact(128);
    for block in &mut blocks {
        let at = block.as_ptr().cast::<__m256i>();
        // SAFETY: `block` is 128 bytes: four unaligned loads of 32.
        let v = unsafe { [_mm256_loadu_si256(at), _mm256_loadu_si256(at.add(1)), _mm256_loadu_si256(at.add(2)), _mm256_loadu_si256(at.add(3))] };
        a = [step(a[0], v[0], m0, m1), step(a[1], v[1], m1, m0), step(a[2], v[2], m0, m1), step(a[3], v[3], m1, m0)];
    }
    let mut words = [0u64; 8];
    // SAFETY: `words` is 64 bytes: two unaligned stores of 32.
    unsafe {
        _mm256_storeu_si256(words.as_mut_ptr().cast(), _mm256_xor_si256(a[0], a[2]));
        _mm256_storeu_si256(words.as_mut_ptr().add(4).cast(), _mm256_xor_si256(a[1], a[3]));
    }
    let rest = blocks.remainder();
    let tail = if rest.is_empty() { [0, 0] } else { hash128_plain(rest) };
    let low = hash_mix(words[0] ^ words[2] ^ words[4] ^ words[6] ^ tail[0] ^ bytes.len() as u64);
    let high = hash_mix(words[1] ^ words[3] ^ words[5] ^ words[7] ^ tail[1] ^ low.rotate_left(19));
    [low ^ high.rotate_left(32), hash_mix(high ^ low)]
}

// SAFETY: the staging mapping is written only at submission, under
// `last`'s lock; the title memory is only read.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}

static STAGING: Mutex<Option<HashMap<usize, Arc<Staging>>>> = Mutex::new(None);

/// The buffer a texture the host writes is copied through into the texture
/// of a view the title placed in its memory in another format
/// ([`alias`]): every level of every layer as each of the two formats lays
/// it out for a copy (the same bytes: the texels are as wide), the written
/// texture's layout first.
struct Through {
    buffer: ID3D12Resource,
    parts: Vec<(
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    )>,
}

/// The most levels times layers [`alias`] copies (a cube of nine levels).
const ALIAS_PARTS: u32 = 54;

// SAFETY: a device-local buffer only lists record copies with.
unsafe impl Send for Through {}
// SAFETY: as above.
unsafe impl Sync for Through {}

/// The copy buffers of [`alias`], by the placed view's texture.
static THROUGH: Mutex<Option<HashMap<usize, Arc<Through>>>> = Mutex::new(None);

/// Brings `placed`, the texture of a view the title placed in the memory
/// of `source` in another format (`crate::resource::alias_of`), up to date
/// with what the host wrote to `source`: the texels of every level and
/// layer are copied as they are, through a buffer (the host copies between
/// two formats of one texel width in no other way). Recorded the first time
/// the list reads the view
/// and again whenever the list used `source` in another way since (wrote
/// it, or read it itself). Leaves `placed` in the copy destination state,
/// as [`upload`] does. False if the copy cannot be made: the caller fills
/// the texture from title memory, as before.
pub(crate) fn alias(list: &HostList, placed: This, source: This) -> bool {
    const TARGET_OR_UNORDERED: u32 = 0x4 | 0x8;
    const COPY_DEST: u32 = 0x400;
    const COPY_SOURCE: u32 = 0x800;
    let (Some(to), Some(from)) = (
        crate::resource::host_resource(placed),
        crate::resource::host_resource(source),
    ) else {
        return false;
    };
    let Some(host) = host() else { return false };
    let through = {
        let mut map = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
        let map = map.get_or_insert_with(HashMap::new);
        match map.get(&(placed as usize)) {
            Some(through) => through.clone(),
            None => {
                // SAFETY: live textures.
                let (of_from, of_to) = unsafe { (from.GetDesc(), to.GetDesc()) };
                // Levels times layers (a volume's slices are one part).
                let count = |d: &D3D12_RESOURCE_DESC| {
                    let layers = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                        1
                    } else {
                        u32::from(d.DepthOrArraySize)
                    };
                    u32::from(d.MipLevels) * layers
                };
                let parts = count(&of_from);
                if parts == 0 || parts > ALIAS_PARTS || parts != count(&of_to) {
                    return false;
                }
                let mut rows = [(); 2]
                    .map(|()| vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); parts as usize]);
                let mut bytes = [0u64; 2];
                // SAFETY: plain queries; the out pointers are ours and
                // hold `parts` layouts each.
                unsafe {
                    host.device.GetCopyableFootprints(
                        &of_from,
                        0,
                        parts,
                        0,
                        Some(rows[0].as_mut_ptr()),
                        None,
                        None,
                        Some(&mut bytes[0]),
                    );
                    host.device.GetCopyableFootprints(
                        &of_to,
                        0,
                        parts,
                        0,
                        Some(rows[1].as_mut_ptr()),
                        None,
                        None,
                        Some(&mut bytes[1]),
                    );
                }
                let alike = rows[0].iter().zip(&rows[1]).all(|(a, b)| {
                    let (fa, fb) = (a.Footprint, b.Footprint);
                    a.Offset == b.Offset
                        && (fa.Width, fa.Height, fa.Depth, fa.RowPitch)
                            == (fb.Width, fb.Height, fb.Depth, fb.RowPitch)
                });
                if bytes[0] == 0 || bytes[0] != bytes[1] || !alike {
                    return false;
                }
                let Some(buffer) = host.uav_buffer(bytes[0]) else {
                    return false;
                };
                crate::host::name(&buffer, || {
                    format!(
                        "alias copy {}x{} f{} to f{}",
                        of_from.Width, of_from.Height, of_from.Format.0, of_to.Format.0
                    )
                });
                tracing::info!(
                    view = ?placed,
                    texture = ?source,
                    width = of_from.Width,
                    height = of_from.Height,
                    parts,
                    written_as = of_from.Format.0,
                    read_as = of_to.Format.0,
                    "a view placed in the memory of a texture the host writes, in another format: read from that texture by a copy on the host"
                );
                let [of_written, of_read] = rows;
                let through = Arc::new(Through {
                    buffer,
                    parts: of_written.into_iter().zip(of_read).collect(),
                });
                map.insert(placed as usize, through.clone());
                through
            }
        }
    };
    // (`VICTORY_ALIAS_GROUP` set) Alias copies waiting that name the source,
    // the texture or the buffer go first: this one's barriers come after
    // their copies.
    let group = crate::host::alias_group();
    if group != 0 {
        list.alias_starts([from, to, &through.buffer]);
    }
    // An upload from title memory can have already used this view. Only
    // a copy from the same GPU source can satisfy this read.
    list.first_use(placed as usize);
    let new_source = list.alias_source_changed(to, from);
    // The source's first use in the list records nothing (its prelude
    // brings it to the state); a use in another way since the last copy
    // shows as a change of state.
    let before = list.transition(source, COPY_SOURCE).map(|(texture, before)| {
        let state = crate::host::legal_state(texture, COPY_SOURCE);
        let barrier = crate::host::transition(
            texture,
            D3D12_RESOURCE_STATES(before as i32),
            D3D12_RESOURCE_STATES(state as i32),
        );
        // SAFETY: an open list and a live texture.
        unsafe { list.barrier(&[barrier]) };
        before
    });
    if !new_source && before.is_none() {
        return true;
    }
    card_writes(list, placed, to, None);
    crate::list::ensure_state(list, placed, COPY_DEST);
    let part = |texture: &ID3D12Resource, index: usize| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index as u32,
        },
    };
    let rows = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(&through.buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, read, written) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("alias copy of {source:?} into {placed:?}"));
    let copies_in: Vec<_> =
        through.parts.iter().enumerate().map(|(index, (of_written, _))| (rows(of_written), part(from, index))).collect();
    let copies_out: Vec<_> =
        through.parts.iter().enumerate().map(|(index, (_, of_read))| (part(to, index), rows(of_read))).collect();
    let (between, after) = (
        crate::host::transition(&through.buffer, written, read),
        crate::host::transition(&through.buffer, read, common),
    );
    // SAFETY: an open list and live resources; the buffer is as big as
    // the footprints and rests in the common state between copies. The
    // copies and barriers borrow their pointers and release nothing.
    unsafe {
        list.barrier(&[crate::host::transition(&through.buffer, common, written)]);
        if group == 1 {
            // They wait with the ones before for the list's next command
            // (`VICTORY_ALIAS_GROUP=1`); a barrier on one of the three
            // waits with them.
            list.alias_wait(copies_in, between, copies_out, after, [from, to, &through.buffer]);
        } else {
            for (dst, src) in &copies_in {
                list.alias_copy_now(dst, src);
            }
            list.barrier(&[between]);
            for (dst, src) in &copies_out {
                list.alias_copy_now(dst, src);
            }
            list.barrier(&[after]);
            if group == 2 {
                list.alias_counted([from, to, &through.buffer]);
            }
        }
    }
    list.keep(&through.buffer);
    list.alias_recorded();
    // A draw that also writes the source (a view of it handled before
    // this one) needs it in that state again; the next read of the alias
    // then copies once more, as it must after a write. (With
    // `VICTORY_ALIAS_GROUP=1` the barrier waits with the copy, after it.)
    if let Some(before) = before
        && before & TARGET_OR_UNORDERED != 0
    {
        crate::list::ensure_state(list, source, before);
    }
    true
}

/// Whether a texture refresh that finds the runtime remapping title memory
/// goes on without waiting for it (`VICTORY_TEXTURE_NO_WAIT=1`; off by
/// default).
///
/// A texture whose memory is all mapped is read in place, under a lock
/// the runtime takes alone while it changes a mapping
/// (`crate::watch::title_memory_reading`), so that no page goes away under
/// the read. While the world streams in the runtime remaps all the time,
/// and each of the frame's 150-360 refreshes waited for it: runs 99-101
/// have 4, 15 and 16 frame lines with over 300 ms of "textures", up to
/// 3,708 ms, and on every one of them the wait for this lock is the whole
/// of it (1,345 of 1,381 ms; 3,630 of 3,708; the write-watch askings 3-12
/// ms, the texture's own lock 0).
///
/// With the switch the refresh asks for the lock without waiting. If the
/// runtime has it, the texture is read through the kernel instead, which
/// needs no lock: it fails if a page is not there, and then the texture is
/// left as it is and read at its next refresh, a frame later. A read
/// through the kernel costs about 0.6 ms a megabyte against 0.3 in place.
///
/// What changes for the picture: a texture that arrives while the runtime
/// is remapping may show a frame later. It never shows partly read.
/// `VICTORY_DETILE_PARTIAL` (on unless `=0`): fx #1392's fallback in
/// [`refresh_unlocked_with`]. A never-filled texture whose memory is
/// partly mapped when a no-wait refresh misses has its mapped pages detiled
/// and the rest zeroed, instead of being looked at again at its next
/// refresh (without it such a texture can stay blank). It was put behind
/// this switch after c36's boat run drew a whole face as coloured blocks;
/// the face root-cause work cleared it (11-27): that is the bake-overwrite
/// fault (`VICTORY_UPLOAD_AFTER_COPY`), seen without #1392 too.
fn detile_partial() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DETILE_PARTIAL").is_none_or(|v| v != "0"))
}

fn no_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_NO_WAIT").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line, with [`no_wait`]: refreshes that read
/// through the kernel because title memory was being remapped, and those
/// left for the next refresh because a page was not there.
pub(crate) static UNLOCKED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether a refresh that is about to detile into a staging buffer first
/// waits for the submission sent ahead whose list still copies from that
/// buffer (`VICTORY_STAGING_WAIT=1`; off by default; `check`: such refreshes
/// are counted and nothing is waited for). 0 off, 1 on, 2 check.
///
/// A list copies a title texture from its staging buffer when the card runs
/// it, not when it is recorded. With submissions sent ahead
/// (`crate::host::late`) the card may still be at that copy when the next
/// submission's check finds the texture's memory changed and detiles into
/// the same mapped buffer: the copy then takes part of the old texture and
/// part of the new, in whatever blocks the two met at. The next list that
/// samples the texture copies it again, whole; what a draw of the flight in
/// between made of the mix (a bake, a decoration pass) stays. Nothing else
/// waits for that flight: `late_blocked` looks only at the title memory that
/// flights' shaders may write.
///
/// After fxceless/victory-fork pull request #141 (Adrito, GPL-3.0-or-later),
/// which found the fault under the same switches. Theirs settles the flights
/// from the submission's preparing, through a callback handed down to the
/// detiling; here the detiling itself waits, on the fence, for that one
/// flight, on whichever thread it runs, so no refresh path is left out.
///
/// The wait is for the card alone (the fence value signalled behind the
/// flight): not for the flight's copy-back, and it reads and writes nothing
/// of the title's. A texture whose memory did not change is never waited
/// for, nor one whose last copying submission the card has run. Unset,
/// nothing is noted and no refresh looks: as before.
pub(crate) fn staging_wait() -> u8 {
    #[cfg(test)]
    if let Some(mode) = TEST_STAGING_WAIT.with(std::cell::Cell::get) {
        return mode;
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_STAGING_WAIT").as_deref() {
        Ok("1") => 1,
        Ok("check") => 2,
        _ => 0,
    })
}

#[cfg(test)]
thread_local! {
    /// For tests: what [`staging_wait`] says on this thread.
    pub(crate) static TEST_STAGING_WAIT: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// With [`staging_wait`], since the last frame-rate line: detilings that
/// found the card still reading their staging buffer; those waited for; the
/// microseconds waited; and those the card was still reading after the wait
/// (must be 0: the wait failed).
pub(crate) static UNDER_FLIGHT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

thread_local! {
    /// The microseconds the refresh running on this thread stood for the
    /// card ([`staging_wait`]): left out of the refreshes' own times.
    static STOOD_FOR_CARD: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// For tests: the staging of title texture `resource`, if it has one.
#[cfg(test)]
pub(crate) fn staging_of(resource: This) -> Option<Arc<Staging>> {
    STAGING.lock().unwrap_or_else(|e| e.into_inner()).as_ref()?.get(&(resource as usize)).cloned()
}

/// Since the last frame-rate line, of texture refreshes on every thread, in
/// microseconds: waiting for the texture's own lock (another thread is
/// refreshing the same texture), asking the write watch and the guards,
/// waiting for title memory to hold still (the lock the runtime takes
/// alone while it remaps, `crate::watch::title_memory_reading`), and the
/// refreshes in all.
///
/// While the world streams in, the frame line's "textures" is seconds a
/// frame in some runs and tenths in others for the same megabytes (2,566
/// ms for 110 MB in run 93, 314 ms for 132 MB in run 91; before these
/// counters, runs 81, 83, 85 and 94 each had lines of 1.5-2.9 s), and the
/// submitting thread is not running while it lasts (run 93: 240-310 ms of
/// its own time a frame beside 1,100-1,800 ms of "textures"): it waits.
/// These say for what.
pub(crate) static REFRESH_WAITS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// `f`'s result, its time added to [`REFRESH_WAITS`]' place `slot`.
fn waited<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    let us = started.elapsed().as_micros() as u64;
    REFRESH_WAITS[slot].fetch_add(us, std::sync::atomic::Ordering::Relaxed);
    if slot == 2 {
        crate::framelog::add(crate::framelog::T::RefreshStillUs, us);
    }
    out
}

thread_local! {
    /// Room to read a texture's memory into: one buffer per submitting
    /// thread. Each texture kept its own, a second copy in memory of every
    /// write-watched or partly mapped texture ever sampled, for the run.
    static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Calls `f` with `size` bytes of this thread's read buffer (their
/// contents are whatever the last texture left).
fn with_read<R>(size: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    READ.with(|read| {
        let mut read = read.borrow_mut();
        if read.len() < size {
            read.resize(size, 0);
        }
        f(&mut read[..size])
    })
}

/// Whether a texture all of whose memory is mapped is read through the
/// kernel's copy instead of in place (`VICTORY_TEXTURE_COPY=1`; off by
/// default). Round 3 of the memory work read every such texture that way
/// to be safe from pages taken away under the read; it cost 0.6 ms per MB
/// against 0.3 in place (90-105 ms a frame while the world streams in, runs
/// 72 and 73, against 20-40), and both runs with it lost the graphics
/// device, for a reason not found. The read in place is safe now for
/// another reason (`crate::watch::title_memory_reading`); this switch is
/// left to tell whether the copy was what lost the device.
/// `VICTORY_TEXTURE_SHORT_HOLD=1` (off by default): a texture read in place
/// is copied into this thread's read buffer while title memory is held
/// still, and hashed and detiled after it is let go. Without it the hold
/// lasts through the hash and the detiling, the runtime's remapping waits
/// behind it and every other refresh behind the remapping (lod-streaming
/// 11-25: 174 of 189 ms a frame of texture refreshes waited for title
/// memory to hold still in the club cutscene).
fn short_hold() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SHORT_HOLD").is_some_and(|v| v == "1"))
}

fn through_copy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_COPY").is_some_and(|v| v == "1"))
}

/// Calls `f` with the `size` bytes of title memory at `memory`, read
/// through the kernel into this thread's read buffer; pages that are not
/// there read as zeros. The bytes are those a read in place would see.
fn with_title<R>(memory: *const u8, size: usize, f: impl FnOnce(&[u8]) -> R) -> R {
    with_read(size, |read| {
        crate::host::copy_mapped(read.as_mut_ptr(), memory, size, false);
        f(read)
    })
}

/// Staging buffers alive (also those only a list still holds) and their
/// bytes.
static STAGED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl Drop for Staging {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        STAGED[0].fetch_sub(1, Relaxed);
        STAGED[1].fetch_sub(self.bytes, Relaxed);
        // Nothing holds the staging any more (lists keep it until they are
        // reset, after their submission has run): its buffer is spare, for
        // the pool it came from (`VICTORY_UPLOAD_POOL=1`: the host's upload
        // pool; else this file's spare staging, `VICTORY_STAGING_POOL`).
        if self.pooled != 0 && crate::host::upload_pool() {
            crate::host::give_upload_buffer(self.buffer.clone(), self.data, self.pooled);
        } else if self.pooled != 0 {
            let mut all = SPARE.lock().unwrap_or_else(|e| e.into_inner());
            if all.1 + self.pooled <= spare_most() {
                all.1 += self.pooled;
                all.0.entry(self.pooled).or_default().push(Spare(self.buffer.clone(), self.data as usize));
            }
        }
    }
}

/// For the memory line: staging buffers alive, their bytes, and how many
/// of them their texture still has (the others wait for a list's reset).
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 3] {
    use std::sync::atomic::Ordering::Relaxed;
    let kept = STAGING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, |map| map.len() as u64);
    [STAGED[0].load(Relaxed), STAGED[1].load(Relaxed), kept]
}

/// Staging buffers let go as idle since the start, and their bytes.
static LET_GO: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// For the memory line: staging buffers let go as idle, and their bytes.
#[cfg(feature = "diagnostics")]
pub(crate) fn let_go() -> [u64; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    [LET_GO[0].load(Relaxed), LET_GO[1].load(Relaxed)]
}

/// Lets go of the staging buffers no list recorded a use of for `IDLE_MS`
/// and `IDLE_FRAMES` frames and no list holds: a staging buffer is system memory the size of its
/// texture, kept so that an unchanged texture is not uploaded again, and
/// those of textures no longer sampled were kept for the run (2,246 of
/// them, 2.1 GB, at the end of run 24). The next list that samples such a
/// texture makes a staging buffer anew, detiles and uploads once more.
/// Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    const IDLE_FRAMES: u64 = 4;
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = map.as_mut() else {
        return;
    };
    if map.is_empty() {
        return;
    }
    let idle_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
    // A list that recorded an upload or a check holds the staging until it
    // is reset: one only the table holds is named by no list, recorded or
    // running.
    let (mut went, mut bytes) = (0u64, 0u64);
    map.retain(|_, s| {
        let keep = Arc::strong_count(s) > 1
            || !crate::host::long_ago(s.used.load(Relaxed), idle_ms, IDLE_FRAMES);
        if !keep {
            // (Counted before it leaves, under the lock: [`STAGING_GONE`].)
            staging_goes();
            LET_GO[0].fetch_add(1, Relaxed);
            LET_GO[1].fetch_add(s.bytes, Relaxed);
            went += 1;
            bytes += s.bytes;
        }
        keep
    });
    if went > 0 {
        crate::host::trail(|| format!("sweep: {went} staging buffers of textures let go ({} KiB), held by no list", bytes >> 10));
    }
}

/// Textures the host GPU wrote by a copy or resolve: their contents are on
/// the host, not in title memory, which stays as it was.
static HOST_WRITTEN: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);

/// A host copy or resolve writes `resource`.
pub(crate) fn host_written(resource: This) {
    let new = {
        let mut set = HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
        set.get_or_insert_with(Default::default).insert(resource as usize)
    };
    // Diagnostics (run 177): where its title memory is, for placed views
    // the title reads that memory through ([`placed_in_host_written`]).
    if new && let Some((at, desc)) = crate::resource::texture_memory(resource) {
        // SAFETY: 56 bytes in the description's layout.
        let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
        let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
        if !at.is_null() && bytes > 0 {
            HOST_WRITTEN_AT
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(at as u64, (bytes, words[4], words[6], words[7], words[8], resource as usize));
        }
    }
}

/// The title memory of textures the host copied into, by address: bytes
/// and description words 4, 6, 7 and 8 (width, height, layers and levels,
/// format).
static HOST_WRITTEN_AT: Mutex<std::collections::BTreeMap<u64, (u64, u32, u32, u32, u32, usize)>> =
    Mutex::new(std::collections::BTreeMap::new());

/// A texture the title placed at `address` (description words `desc`) was
/// made: says so once if it lies in the memory of a texture the host
/// copied into ([`host_written`]). Its own host copy is filled from title
/// memory, which the copy never reached: the copied texels are on the
/// card in the other texture, where no shader that reads this view finds
/// them.
pub(crate) fn placed_in_host_written(address: u64, desc: &[u32; 14]) {
    let hit = {
        let map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
        map.range(..=address)
            .next_back()
            .filter(|(at, d)| address < **at + d.0)
            .map(|(at, d)| (*at, *d))
    };
    if let Some((at, (bytes, width, height, layers_levels, format, _))) = hit {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 200 {
            tracing::warn!(
                view_address = format_args!("{address:#x}"),
                view_offset = address - at,
                view_width = desc[4],
                view_height = desc[6],
                view_layers_levels = format_args!("{:#x}", desc[7]),
                view_format = desc[8],
                copied_address = format_args!("{at:#x}"),
                copied_bytes = bytes,
                copied_width = width,
                copied_height = height,
                copied_layers_levels = format_args!("{layers_levels:#x}"),
                copied_format = format,
                "HERO LEAD: a placed texture view lies in the memory of a texture the host copied into: it is filled from title memory, which the copy never reached"
            );
        }
    }
}

/// Whether the host GPU wrote `resource` by a copy or resolve
/// ([`host_written`]): its host copy cannot be made again from title
/// memory.
pub(crate) fn host_wrote(resource: usize) -> bool {
    HOST_WRITTEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&resource))
}

/// What `VICTORY_UPLOAD_AFTER_COPY` asks for an upload from title memory
/// that goes to the card after a copy the card itself made into the same
/// texture: 0 nothing (unset: it runs, as before), 1 it is left out on the
/// card, 2 `check` (found, counted and said; it runs), 3 `always`
/// (diagnostics builds: that order is made on purpose,
/// [`upload_once_more`]).
///
/// The title bakes a character's textures on the card and copies each
/// level of the result into a block-compressed texture. On the console the
/// copy writes that texture's memory; here it writes the host copy, and
/// title memory at that address never holds the bake. The texture's views
/// sit in slots shaders pick by index, so every texture pass of the frame
/// uploads it from title memory until the copy is recorded
/// ([`host_written`]). An upload recorded before that, in a list that is
/// submitted after the list with the copy, runs after the copy on the card
/// and puts what title memory holds over every level of the bake: zeros,
/// or the bytes of the textures that lived there before, detiled as this
/// one (the mosaic of coloured blocks on a shirt, a mouth, a chin). It
/// stays for good: the texture counts as written by the card and is never
/// uploaded again, its memory never changes, the title bakes once.
/// Capture HW0, begun frame 2600: six bake results (256x256, f71, f78,
/// f99) each uploaded 8 to 10 times by a list that was sixth in the
/// submission whose third list held their copies.
///
/// [`upload_from`] says "a texture the host copied into keeps the host's
/// contents" and goes by the order of recording; the card goes by the
/// order of submission. With the switch the rule goes by that order too.
pub(crate) fn upload_after_copy() -> u8 {
    #[cfg(test)]
    if let Some(mode) = TEST_UPLOAD_AFTER_COPY.get() {
        return mode;
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("VICTORY_UPLOAD_AFTER_COPY").as_deref().map(str::trim) {
            Ok("1") => 1,
            Ok("check") => 2,
            #[cfg(feature = "diagnostics")]
            Ok("always") => 3,
            _ => 0,
        };
        match mode {
            1 => tracing::info!(
                "an upload from title memory that goes to the card after the card's own copy into the same texture is left out \
                 there (VICTORY_UPLOAD_AFTER_COPY=1)"
            ),
            2 => tracing::info!(
                "uploads from title memory that go to the card after the card's own copy into the same texture are counted \
                 and said, and run as before (VICTORY_UPLOAD_AFTER_COPY=check)"
            ),
            3 => tracing::warn!(
                "every whole level the card copies into a texture the title could fill is uploaded from title memory once \
                 more, after the copy: the picture is wrong on purpose (VICTORY_UPLOAD_AFTER_COPY=always)"
            ),
            _ => {}
        }
        mode
    })
}

#[cfg(test)]
thread_local! {
    /// A test's choice for `VICTORY_UPLOAD_AFTER_COPY` (0 off, 1 on, 2 check, 3 always), for its thread only.
    pub(crate) static TEST_UPLOAD_AFTER_COPY: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// With `VICTORY_UPLOAD_AFTER_COPY`: the textures a copy or resolve of the
/// card's wrote in a list that has gone to the card
/// ([`host_written_in`]). Always among those of [`HOST_WRITTEN`].
static COPY_RAN: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);

/// Since the start, with `VICTORY_UPLOAD_AFTER_COPY`: uploads from title
/// memory found going to the card after the card's own copy into their
/// texture; those of them left out on the card (`=1`); those that ran all
/// the same because the list had no memory for the word that leaves one
/// out (`=1`; must be 0); and uploads made on purpose after a copy
/// (`=always`).
pub(crate) static AFTER_COPY: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// A copy or resolve recorded into `list` writes `resource`
/// ([`host_written`]). With `VICTORY_UPLOAD_AFTER_COPY` the texture also
/// counts as written by the card from the moment that list goes to the
/// card: a step of the list's, in the order of its other steps, so an
/// upload earlier in the same list, or in a list submitted before it,
/// does not see it ([`upload_from`]).
pub(crate) fn host_written_in(list: &HostList, resource: This) {
    host_written(resource);
    if upload_after_copy() == 0 {
        return;
    }
    let key = resource as usize;
    // Once a list and texture (a bake's copies come a level at a time); an
    // odd key is no texture's.
    if !list.first_use(key | 1) {
        return;
    }
    list.defer_host(move || {
        COPY_RAN.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(key);
    });
}

/// Whether a list holding a copy or resolve of the card's into `resource`
/// has gone to the card ([`host_written_in`]).
fn copy_ran(resource: usize) -> bool {
    COPY_RAN.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|set| set.contains(&resource))
}

/// With the texture queue's lines, if `VICTORY_UPLOAD_AFTER_COPY` is set:
/// what [`AFTER_COPY`] holds.
pub(crate) fn after_copy_line() {
    use std::sync::atomic::Ordering::Relaxed;
    let mode = upload_after_copy();
    if mode == 0 {
        return;
    }
    let [found, left_out, ran, provoked] = [0, 1, 2, 3].map(|i| AFTER_COPY[i].load(Relaxed));
    tracing::info!(
        "uploads from title memory that went to the card after the card's own copy into the same texture \
         (VICTORY_UPLOAD_AFTER_COPY={}), since the start: {found} found, {left_out} left out on the card, {ran} run all the \
         same for want of memory for the word that leaves one out (must be 0); {provoked} made on purpose after a copy \
         (=always)",
        match mode {
            1 => "1",
            2 => "check",
            _ => "always",
        }
    );
}

/// The title released a resource.
pub(crate) fn forget(resource: usize) {
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = map.as_mut()
        && map.contains_key(&resource)
    {
        staging_goes();
        map.remove(&resource);
    }
    let mut set = HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(set) = set.as_mut() {
        set.remove(&resource);
    }
    if let Some(set) = COPY_RAN.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        set.remove(&resource);
    }
    // Its memory may be given to other textures now (run 177: most of the
    // "HERO LEAD" lines were views in memory a released texture had held).
    HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner()).retain(|_, d| d.5 != resource);
    let mut through = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(through) = through.as_mut() {
        through.remove(&resource);
    }
}

/// Whether `resource`'s host copy takes its contents from title memory:
/// a texture the host GPU does not render to or write.
pub(crate) fn title_written(texture: &ID3D12Resource) -> bool {
    const TARGET_DEPTH_UNORDERED: i32 = 0x7;
    // SAFETY: a live resource.
    unsafe { texture.GetDesc() }.Flags.0 & TARGET_DEPTH_UNORDERED == 0
}

/// Whether another [`upload_from`] of `resource` from level `first`, in a list that made one, returns at once:
/// the host wrote the texture, or it has a staging buffer from that level or a lower one. That holds until a
/// staging buffer leaves the table ([`staging_gone`]): one made anew for more levels takes the old one's place,
/// so the first level only falls meanwhile. Not so for a texture that gets no staging buffer (no console layout,
/// an XOR mode): the next draw asks again (`crate::draw`, `VICTORY_READY_ONCE`).
pub(crate) fn upload_settled(resource: This, first: u32) -> bool {
    host_wrote(resource as usize) || staged_from(resource) <= first
}

/// How often a staging buffer left the table of them ([`unstage`], [`forget`], [`let_go_idle`]). While the count
/// is the same, a texture whose upload was settled ([`upload_settled`]) has it settled still: what
/// `crate::draw`'s memo of entries made ready stands on for a texture the title fills (`VICTORY_READY_ONCE`).
/// Counted before the buffer leaves, with the table's lock held: who reads the same count as before reads it
/// before any buffer counted later has left, and who then looks into the table finds it as the count says or
/// newer, never older.
static STAGING_GONE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`STAGING_GONE`] now.
pub(crate) fn staging_gone() -> u64 {
    STAGING_GONE.load(std::sync::atomic::Ordering::Acquire)
}

/// A staging buffer is about to leave the table, whose lock the caller holds ([`STAGING_GONE`]).
fn staging_goes() {
    STAGING_GONE.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
}

/// Records, once per list, the copy of `resource`'s staging buffer into
/// its host copy, and the detiling that refreshes the staging buffer at
/// submission if the memory changed. Leaves the texture in the copy
/// destination state.
pub(crate) fn upload(list: &HostList, resource: This, texture: &ID3D12Resource) {
    upload_from(list, resource, texture, 0);
}

/// [`upload`] of the mips from `first` on, the ones a view shows: of a
/// placed texture the title may have no memory for the larger ones, and
/// what lies there is another texture's.
pub(crate) fn upload_from(list: &HostList, resource: This, texture: &ID3D12Resource, first: u32) {
    let host_written = HOST_WRITTEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&(resource as usize)));
    // shortcut: a texture the host copied into keeps the host's contents
    // even if the title later writes its memory too.
    if host_written || !list.first_use(resource as usize) && staged_from(resource) <= first {
        return;
    }
    let Some(staging) = staging(resource, texture, first) else {
        return;
    };
    use std::sync::atomic::Ordering::Relaxed;
    staging.used.store(crate::host::moment(), Relaxed);
    // Levels on demand: a view of the texture now starts at another
    // level, or another texture now starts inside its span, with no byte
    // of its memory changed. The levels are judged anew: detiled again at
    // this list's submission, and uploaded by this list.
    if staging.on_demand && staging.judgement() != staging.judged() {
        staging.forget();
        staging.dirty.store(true, Relaxed);
    }
    // Levels on demand: the last upload left a held level without tiles
    // (the card had no room, or no heap could be had), and nothing else
    // would record an upload again until the title writes the texture: the
    // level stayed empty, the texture blurred or black. Asked again about
    // once a second, and only when the card has room; the staging buffer
    // still holds the level's bytes.
    if staging.on_demand {
        let since = staging.waiting.load(Relaxed);
        if since != 0 && crate::host::long_ago(since, 1000, 2) {
            if crate::resource::room_lately() {
                staging.waiting.store(0, Relaxed);
                staging.dirty.store(true, Relaxed);
                crate::tiles::STATS[10].fetch_add(1, Relaxed);
            } else {
                staging.waiting.store(crate::host::moment().max(1), Relaxed);
            }
        }
    }
    // The host texture has the staging buffer's contents: only the check
    // at submission is left, and what it finds changed the next list that
    // samples the texture uploads (a frame late where every list of the
    // frame was recorded before that check).
    if staging.uploaded.load(Relaxed) && !staging.dirty.load(Relaxed) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexSkipped, 1);
        list.defer_texture(staging);
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::TexUploads, 1);
    crate::framelog::add(crate::framelog::T::Uploads, 1);
    const COPY_DEST: u32 = 0x400;
    crate::list::ensure_state(list, resource, COPY_DEST);
    // `VICTORY_UPLOAD_AFTER_COPY` ([`upload_after_copy`]): whether this
    // upload goes to the card after a copy the card made into the texture
    // is known when this list is submitted, by a step that runs before the
    // upload's other steps. With `=1` the copies below are recorded under a
    // predicate, eight bytes of the list's own upload memory that hold 0:
    // the step writes 1 there and the card leaves the copies out.
    let after_copy = upload_after_copy();
    let left_out = (after_copy == 1).then(|| Arc::new(std::sync::atomic::AtomicBool::new(false)));
    let word = if after_copy == 1 { list.scratch_in(8) } else { None };
    if let Some((buffer, at, data)) = &word {
        // SAFETY: eight bytes of upload memory the list holds until it is
        // reset; an open list (a direct one: predication is its to set, and
        // the layer sets none for the title).
        unsafe {
            data.cast::<u64>().write_unaligned(0);
            list.list().SetPredication(buffer, *at, D3D12_PREDICATION_OP_NOT_EQUAL_ZERO);
        }
    }
    if matches!(after_copy, 1 | 2) {
        let key = resource as usize;
        let word = word.as_ref().map(|w| w.2 as usize);
        let left_out = left_out.clone();
        let (memory, size) = staging.memory();
        // SAFETY: a live resource.
        let d = unsafe { texture.GetDesc() };
        let (width, height, format, levels) = (d.Width, d.Height, d.Format.0, d.MipLevels);
        list.defer_host(move || {
            if !copy_ran(key) {
                return;
            }
            let found = AFTER_COPY[0].fetch_add(1, Relaxed);
            match word {
                Some(word) => {
                    // SAFETY: the eight bytes taken above: the list holds
                    // them until it is reset, and it has not run yet.
                    unsafe { (word as *mut u64).write_unaligned(1) };
                    AFTER_COPY[1].fetch_add(1, Relaxed);
                    if let Some(left_out) = &left_out {
                        left_out.store(true, Relaxed);
                    }
                }
                None if after_copy == 1 => {
                    AFTER_COPY[2].fetch_add(1, Relaxed);
                }
                None => {}
            }
            if found < 64 {
                // What the upload carries: zeros leave a bake bare, anything
                // else is the picture of what lay in that memory before.
                let zeros = with_title(memory as *const u8, size, |bytes| bytes.iter().all(|&b| b == 0));
                tracing::warn!(
                    frame = crate::frame::current(),
                    width,
                    height,
                    format,
                    levels,
                    address = format_args!("{memory:#x}"),
                    bytes = size,
                    title_memory_all_zero = zeros,
                    left_out = word.is_some(),
                    so_far = found + 1,
                    "an upload from title memory goes to the card after the card's own copy into the same texture \
                     (VICTORY_UPLOAD_AFTER_COPY)"
                );
            }
        });
    }
    // The staging buffer lives as long as `staging`, which the deferred
    // refresh below holds until the list is reset.
    for (i, footprint) in staging.footprints.iter().enumerate() {
        #[cfg(feature = "diagnostics")]
        {
            let f = footprint.Footprint;
            // SAFETY: live resources.
            let (gpu, d) = unsafe { (staging.buffer.GetGPUVirtualAddress(), texture.GetDesc()) };
            let len = u64::from(f.RowPitch) * u64::from(staging.rows[i]) * u64::from(f.Depth);
            list.note_read(
                || {
                    format!(
                        "texture upload {resource:?} ({}x{}x{} f{} mips {}) sub {i} of {} from staging {gpu:#x}+{:#x}: offset {:#x} {}x{}x{} pitch {}",
                        d.Width,
                        d.Height,
                        d.DepthOrArraySize,
                        d.Format.0,
                        d.MipLevels,
                        staging.footprints.len(),
                        staging.total,
                        footprint.Offset,
                        f.Width,
                        f.Height,
                        f.Depth,
                        f.RowPitch
                    )
                },
                (gpu + footprint.Offset, len),
            );
        }
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: staging.subresource(i),
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(&staging.buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: *footprint,
            },
        };
        // SAFETY: an open list; both locations name live resources.
        unsafe { list.list().CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
    if word.is_some() {
        // SAFETY: an open list; what follows is the title's own again.
        unsafe { list.list().SetPredication(None::<&ID3D12Resource>, 0, D3D12_PREDICATION_OP_EQUAL_ZERO) };
    }
    // The card reads the staging buffer when it runs this list: noted for
    // the list, which gives it the fence value behind its submission if
    // that is sent ahead ([`staging_wait`]).
    if staging_wait() != 0 {
        list.staged(staging.clone());
    }
    // When the list is submitted, its copy takes what the staging buffer
    // holds by then: noted before the check below, which sets `dirty`
    // again if it detiles (the next list then uploads once more).
    {
        let staging = staging.clone();
        let left_out = left_out.clone();
        list.defer_host(move || {
            // (Left out on the card: the host texture did not take it.)
            if left_out.as_ref().is_some_and(|left_out| left_out.load(Relaxed)) {
                return;
            }
            staging.uploaded.store(true, Relaxed);
            staging.dirty.store(false, Relaxed);
        });
    }
    // Levels on demand (`crate::tiles`): after the check below, in the
    // order of this list's steps, and before the list is executed, the
    // levels the staging buffer holds as the title's are given the card's
    // memory if they have none. The list copies every level, so each one
    // given here is written whole by it (the rest are copies into no
    // memory, which the card drops).
    let on_demand = if staging.on_demand { crate::resource::host_tiled(resource) } else { None };
    let Some(on_demand) = on_demand else {
        // Once per submission however many of its lists sample the texture.
        list.defer_texture(staging);
        return;
    };
    list.defer_texture(staging.clone());
    list.defer_host(move || {
        // Left out on the card (`VICTORY_UPLOAD_AFTER_COPY`): no level is
        // written by this list, so none is given tiles here (tiles hold
        // what their last owner left); the card's own copy gave its levels
        // theirs ([`card_writes`]).
        if left_out.as_ref().is_some_and(|left_out| left_out.load(Relaxed)) {
            return;
        }
        let waiting = on_demand.uploaded(staging.detiled.load(Relaxed), staging.memory as u64);
        staging.waiting.store(if waiting { crate::host::moment().max(1) } else { 0 }, Relaxed);
        // A texture picked by index has no staging buffer after this
        // upload: its slots are made due again by the texture pass.
        if waiting {
            crate::descriptor::host::levels_waiting(staging.memory as u64);
        }
    });
}

/// `VICTORY_UPLOAD_AFTER_COPY=always` (diagnostics builds): the card has
/// just copied a whole level into subresource `level` of `resource`, a
/// block-compressed texture the title could fill; that level is uploaded
/// from title memory once more, after the copy, in the same list. What an
/// upload that goes to the card after the copy leaves there
/// ([`upload_after_copy`]), made at every such copy: every bake result
/// shows what title memory holds at its address, in every run. To tell,
/// in one run, which surfaces are bake results and what the fault looks
/// like on them. Leaves the texture in the copy destination state, as
/// the copy did.
#[cfg(feature = "diagnostics")]
pub(crate) fn upload_once_more(list: &HostList, resource: This, texture: &ID3D12Resource, level: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    // SAFETY: a live resource.
    let format = unsafe { texture.GetDesc() }.Format.0;
    // BC1 to BC5, BC6H and BC7: what a bake's result is copied into.
    if !title_written(texture) || !matches!(format, 70..=84 | 94..=99) {
        return;
    }
    let Some(staging) = staging(resource, texture, 0) else {
        return;
    };
    staging.used.store(crate::host::moment(), Relaxed);
    let Some((i, footprint)) =
        staging.footprints.iter().enumerate().find(|&(i, _)| staging.subresource(i) == level)
    else {
        return;
    };
    // Detiled anew at this list's submission, whatever was known of it.
    staging.forget();
    const COPY_DEST: u32 = 0x400;
    crate::list::ensure_state(list, resource, COPY_DEST);
    list.note_op(|| format!("texture upload once more of {resource:?} sub {} (VICTORY_UPLOAD_AFTER_COPY=always)", staging.subresource(i)));
    let to = D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: level },
    };
    let from = D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above; the step below holds the staging buffer until
        // the list is reset.
        pResource: unsafe { std::mem::transmute_copy(&staging.buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
    };
    // SAFETY: an open list; both locations name live resources.
    unsafe { list.list().CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    AFTER_COPY[3].fetch_add(1, Relaxed);
    list.defer_texture(staging);
}

/// Levels on demand: the levels a list claimed for its zeros
/// (`crate::tiles::Tiled::claim`), held by the list's submission-time
/// step. A list that is reset without having been submitted gives the
/// claim up, or the next list that writes those levels would send no zeros
/// and what its write does not cover would be what the tiles' last owner
/// left.
struct Claimed {
    on_demand: crate::resource::OnDemand,
    fresh: u32,
    ran: std::sync::atomic::AtomicBool,
}

impl Drop for Claimed {
    fn drop(&mut self) {
        if self.fresh != 0
            && !*self.ran.get_mut()
            && let Some(tiled) = self.on_demand.tiled()
        {
            tiled.unclaim(self.fresh);
        }
    }
}

/// Levels on demand (`crate::tiles`): the card itself is about to write
/// title texture `resource` in `list` (a copy or a resolve into level
/// `level`, or into every level). If its host copy `texture` was made
/// without memory, the levels written get theirs when the list is
/// submitted, ahead of it on the queue; the ones that have none yet are
/// first written with zeros, here in the same list, so that what the
/// card's write does not cover is not what the tiles' last owner left.
/// To be called before the list is brought to the state of that write.
/// shortcut: two lists that write the same new level, submitted in the
/// other order than recorded, lose the first one's write under the zeros
/// of the other; so does an upload recorded and not yet submitted.
pub(crate) fn card_writes(list: &HostList, resource: This, texture: &ID3D12Resource, level: Option<u32>) {
    let Some(on_demand) = crate::resource::host_tiled(resource) else {
        return;
    };
    let Some(tiled) = on_demand.tiled() else {
        return;
    };
    let levels = match level {
        Some(level) => tiled.with_level(level),
        None => tiled.every_level(),
    };
    if levels == 0 {
        return;
    }
    let fresh = tiled.claim(levels);
    // Of them, the ones whose zeros could not be recorded.
    let mut unzeroed = if host().is_none() { fresh } else { 0 };
    if fresh != 0
        && let Some(host) = host()
    {
        const COPY_DEST: u32 = 0x400;
        crate::list::ensure_state(list, resource, COPY_DEST);
        // SAFETY: a live resource.
        let d = unsafe { texture.GetDesc() };
        for level in (0..u32::from(d.MipLevels).min(32)).filter(|&level| fresh & (1u32 << level) != 0) {
            let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut bytes = 0u64;
            // SAFETY: outputs for one subresource.
            unsafe {
                host.device
                    .GetCopyableFootprints(&d, level, 1, 0, Some(&mut footprint), None, None, Some(&mut bytes));
            }
            let Some((buffer, data)) = list.upload(host, bytes) else {
                // (With the levels that share its tiles, if it is one of
                // the small ones.)
                unzeroed |= tiled.with_level(level);
                continue;
            };
            // SAFETY: a mapped buffer of `bytes` bytes, just made.
            unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: level },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above; the list holds the buffer until it is reset.
                pResource: unsafe { std::mem::transmute_copy(&buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
            };
            // SAFETY: an open list; both locations name live resources.
            unsafe { list.list().CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
    }
    // A new level without its zeros gets no tiles from this list: the
    // card's write into it is lost (the level reads zeros, as before the
    // write), which is less wrong than a part write over what the tiles'
    // last owner left. The next list that writes it claims it again.
    unzeroed &= fresh;
    if unzeroed != 0 {
        tiled.unclaim(unzeroed);
    }
    let levels = levels & !unzeroed;
    if levels == 0 {
        return;
    }
    let memory = crate::resource::texture_memory(resource).map_or(0, |(memory, _)| memory as u64);
    let step = Claimed {
        on_demand,
        fresh: fresh & !unzeroed,
        ran: std::sync::atomic::AtomicBool::new(false),
    };
    list.defer_host(move || {
        step.ran.store(true, std::sync::atomic::Ordering::Relaxed);
        step.on_demand.card_wrote(levels, memory);
    });
}

impl Staging {
    /// Levels on demand: what says, beside the mapping, which levels of
    /// the texture are the title's now. First the lowest level a live view
    /// of the texture shows (0 without a view that says): the title's own
    /// word, a texture it holds from level 3 on is viewed from level 3.
    /// Then where the next texture placed in this one's span starts, in
    /// bytes from this one's start (`u64::MAX`: none does): for a texture
    /// viewed from level 0 although a neighbour sits where its large
    /// levels would be.
    fn judgement(&self) -> [u64; 2] {
        let start = self.memory as u64;
        let first = crate::descriptor::host::first_viewed(start).map_or(0, u64::from);
        let limit = crate::descriptor::host::next_start(start, start.saturating_add(self.layout.size))
            .map_or(u64::MAX, |at| at - start);
        [first, limit]
    }

    /// What [`Staging::judgement`] said at the last detiling.
    fn judged(&self) -> [u64; 2] {
        use std::sync::atomic::Ordering::Relaxed;
        [self.judged[0].load(Relaxed), self.judged[1].load(Relaxed)]
    }

    /// Levels on demand: the levels that are the title's now, a bit a
    /// level. A level is held if no view starts above it, its bytes end
    /// before the next texture starts, and all of them are mapped. The
    /// smallest levels share the texture's first block and are held
    /// together. (The console layout: that block first, then the other
    /// levels from the smallest up, level 0 last:
    /// `victory_formats::texture::Layout`.) A texture this cannot tell
    /// the levels of holds them all.
    fn held_levels(&self, [first, limit]: [u64; 2]) -> u32 {
        let mips = &self.layout.mips;
        if self.layout.slices != 1 || mips.is_empty() || mips.len() > 32 {
            return u32::MAX;
        }
        let tail = (self.layout.first_tail_mip as usize).min(mips.len());
        let there = |from: u64, to: u64| {
            to > from && to <= limit && committed(self.memory.wrapping_add(from as usize), (to - from) as usize)
        };
        let mut held = 0u32;
        for (level, m) in mips.iter().enumerate().take(tail) {
            let end = if level == 0 { self.layout.slice_size } else { mips[level - 1].offset };
            if level as u64 >= first && there(m.offset, end) {
                held |= 1 << level;
            }
        }
        if tail < mips.len() && there(0, self.layout.alignment.min(self.layout.slice_size)) {
            for level in tail..mips.len() {
                if level as u64 >= first {
                    held |= 1 << level;
                }
            }
        }
        held
    }

    /// Forgets what the staging buffer was last filled from: the next
    /// refresh detiles anew, whether the memory changed or not.
    fn forget(&self) {
        *self.last.lock().unwrap_or_else(|e| e.into_inner()) = Last::default();
    }

    /// The title memory the texture is read from: address and bytes.
    pub(crate) fn memory(&self) -> (usize, usize) {
        (self.memory as usize, self.size)
    }

    /// The mip and the array slice of the `i`th part of the staging buffer.
    fn part(&self, i: usize) -> (u32, u32) {
        let mips = self.mips - self.first;
        (self.first + i as u32 % mips, i as u32 / mips)
    }

    /// The texture's subresource the `i`th part of the staging buffer is.
    fn subresource(&self, i: usize) -> u32 {
        let (mip, slice) = self.part(i);
        slice * self.mips + mip
    }

    /// Detiles the texture memory into the staging buffer if it changed
    /// since the last time (and is mapped at all).
    pub(crate) fn refresh(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        let started = std::time::Instant::now();
        let read = self.refresh_now();
        // (What it stood for the card is no texture work: [`staging_wait`].)
        let stood = STOOD_FOR_CARD.with(|s| s.replace(0));
        let preparing = &crate::host::PREPARING;
        preparing[2].fetch_add((started.elapsed().as_micros() as u64).saturating_sub(stood), Relaxed);
        preparing[3].fetch_add(read as u64, Relaxed);
    }

    /// Returns the bytes of title memory read.
    fn refresh_now(&self) -> usize {
        STOOD_FOR_CARD.with(|s| s.set(0));
        let whole = std::time::Instant::now();
        let read = self.refresh_timed();
        let us = (whole.elapsed().as_micros() as u64).saturating_sub(STOOD_FOR_CARD.with(std::cell::Cell::get));
        REFRESH_WAITS[3].fetch_add(us, std::sync::atomic::Ordering::Relaxed);
        crate::framelog::add(crate::framelog::T::RefreshUs, us);
        read
    }

    fn refresh_timed(&self) -> usize {
        let size = self.size;
        let start = self.memory as usize;
        let mut last = waited(0, || self.last.lock().unwrap_or_else(|e| e.into_inner()));
        let last = &mut *last;
        if let Some((now, written)) = waited(1, || crate::watch::writes(start, start + size, false)) {
            if last.asked != 0 && written.iter().all(|&(_, w)| w <= last.asked) {
                return 0;
            }
            last.asked = now;
            // Read through the copy, which stands unmapped pages: memory of
            // big pools is too slow to ask page by page.
            with_read(size, |read| {
                crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false);
                self.detile(read);
            });
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexWatched, size as u64);
            return size;
        }
        // View memory has no write-watch, and a texture there was hashed
        // whole at every check: 229 MB and 51 ms a frame in a gameplay view
        // where two textures change (run 58). It is guarded now, as buffers
        // in view memory are: a write of the title's to it faults once and
        // is noted, a mapping is announced by the runtime. While neither
        // happened the texture is as it was. What the guard cannot see (a
        // write to the same pages through another view) is still found by
        // the hash, which is taken every eighth frame only, by the
        // texture's address, so the textures take turns.
        // `VICTORY_TEXTURE_GUARD=0` hashes at every check, as before.
        static GUARD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // A texture that changed without the guard seeing it is hashed at
        // every check for a while (the intro's movie: three pictures in turn
        // that only changed every eighth frame, one old picture after
        // another on the screen).
        let mut unseen = false;
        if *GUARD.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_GUARD").is_none_or(|v| v != "0"))
            && let Some((now, written)) = waited(1, || crate::watch::writes(start, start + size, true))
        {
            let unwritten = last.asked != 0 && written.iter().all(|&(_, w)| w <= last.asked);
            last.asked = now;
            let frame = crate::frame::current();
            // By its address, or dealt (`VICTORY_TEXTURE_TURNS_EVEN`).
            let (due, beside) = hash_turn_due(last, start, size, frame);
            let rested = last.ahead.is_none_or(|at| frame > at + 1);
            let turn = due && rested;
            // Linear pictures of one level are what the processor draws (the
            // planes of a movie), through a view of its own.
            let desc = &self.layout.desc;
            let film = desc.swizzle.0 == 0 && desc.mips == 1;
            if unwritten && !film && frame >= last.unguarded {
                // Nothing but its turn has this texture hashed.
                if beside == Some(true) && rested {
                    TURN_WOULD[(frame % HASH_EVERY) as usize].fetch_add(size as u64, std::sync::atomic::Ordering::Relaxed);
                }
                if !turn {
                    return 0;
                }
                turn_hashed(frame, size);
            }
            unseen = unwritten;
        }
        // From here on the texture's memory may be read in place. Held until
        // that read is done: the runtime changes what title memory shows
        // only with this taken alone, so what `committed` finds mapped
        // stays mapped (see `crate::watch::title_memory_reading`; without
        // it a page went between the asking and the read in runs 71 and
        // 74).
        let _mapped = if no_wait() {
            // Not waited for: while the runtime remaps title memory the
            // texture is read through the kernel instead, whole or not at
            // all (`no_wait`).
            let Some(mapped) = crate::watch::title_memory_reading_now() else {
                return self.refresh_unlocked(last, size);
            };
            mapped
        } else {
            waited(2, crate::watch::title_memory_reading)
        };
        if !committed(self.memory, size) {
            // Partly mapped: a streamed texture with only some mips' pages
            // there, the usual state while it streams in. Read through the
            // copy, which stands unmapped pages (zeros), and upload what
            // is there; nothing at all mapped changes nothing.
            // shortcut: read again at most every 30 frames (reading around
            // unmapped pages is slow, and nothing tells us when pages
            // arrive): a mip that streams in shows up to 30 frames late.
            let frame = crate::frame::current();
            if last.partial.is_some_and(|at| frame < at + 30) {
                return 0;
            }
            last.partial = Some(frame);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
            let changed = with_read(size, |read| {
                crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false);
                let hash = digest(read);
                if last.same(hash) {
                    return false;
                }
                last.hash = Some(hash);
                if read.iter().all(|&b| b == 0) {
                    return false;
                }
                self.detile(read);
                true
            });
            #[cfg(feature = "diagnostics")]
            if changed {
                crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
            }
            let _ = changed;
            return size;
        }
        if through_copy() {
            return with_title(self.memory, size, |tiled| {
                let hash = digest(tiled);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
                if last.same(hash) {
                    return size;
                }
                if unseen && last.hash.is_some() {
                    self.unseen_write(last);
                }
                last.hash = Some(hash);
                self.detile(tiled);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
                size
            });
        }
        if short_hold() {
            return with_read(size, |read| {
                // SAFETY: as below; only the copy happens under `_mapped`.
                unsafe { std::ptr::copy_nonoverlapping(self.memory, read.as_mut_ptr(), size) };
                drop(_mapped);
                let hash = digest(read);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
                if last.same(hash) {
                    return size;
                }
                if unseen && last.hash.is_some() {
                    self.unseen_write(last);
                }
                last.hash = Some(hash);
                self.detile(read);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
                size
            });
        }
        // SAFETY: committed memory of the texture's layout size, and it
        // stays committed while `_mapped` is held.
        let tiled = unsafe { std::slice::from_raw_parts(self.memory, size) };
        let hash = digest(tiled);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
        if last.same(hash) {
            return size;
        }
        if unseen && last.hash.is_some() {
            self.unseen_write(last);
        }
        last.hash = Some(hash);
        self.detile(tiled);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
        size
    }

    /// The texture's memory changed and the guard says nothing wrote it: it
    /// is hashed at every check for the next frames, the longer the more
    /// often this happens (a texture streamed in once is soon guarded
    /// again, a movie's is not).
    fn unseen_write(&self, last: &mut Last) {
        let frame = crate::frame::current();
        let more = if frame < last.unguarded { 120 } else { 16 };
        #[cfg(feature = "diagnostics")]
        {
            use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
            static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 24 {
                // SAFETY: plain data filled in by the query.
                let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
                // SAFETY: a valid out pointer of the right size.
                unsafe { VirtualQuery(self.memory.cast(), &mut info, size_of_val(&info)) };
                tracing::info!(
                    frame,
                    memory = ?self.memory,
                    size = self.layout.size,
                    protection = format_args!("{:#x}", info.Protect),
                    kind = format_args!("{:#x}", info.Type),
                    run = info.RegionSize,
                    desc = ?self.layout.desc,
                    "a guarded texture changed and no write to it was seen"
                );
            }
        }
        last.unguarded = frame + more;
    }

    /// Detiles the texture memory into the staging buffer ahead of the
    /// submission, on the thread of `crate::heap_worker`: read through the
    /// kernel, so that the runtime's remapping never waits for it, whole or
    /// not at all (the submission then does it, as ever). False if it was
    /// not read. What the title writes after this is found at submission.
    pub(crate) fn refresh_ahead(&self) -> bool {
        let size = self.layout.size as usize;
        let start = self.memory as usize;
        let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        let last = &mut *last;
        if last.hash.is_some() || last.asked != 0 {
            // Detiled before: the submission's check is cheap.
            return true;
        }
        let asked = crate::watch::writes(start, start + size, false).or_else(|| crate::watch::writes(start, start + size, true));
        let Some((now, _)) = asked else {
            return false;
        };
        with_read(size, |read| {
            if !crate::host::read_into(self.memory, read) {
                return false;
            }
            last.hash = Some(digest(read));
            self.detile(read);
            last.asked = now;
            last.ahead = Some(crate::frame::current());
            true
        })
    }

    /// A refresh while the runtime is remapping title memory ([`no_wait`]):
    /// the texture is read through the kernel, which fails if a page of it
    /// is not there at this moment. When the staging buffer has never been
    /// filled (`last.hash.is_none()`), falls back to [`crate::host::copy_mapped`]
    /// so a partly mapped texture still gets its mapped pages detiled instead
    /// of staying all zeros; otherwise nothing is taken and the texture is
    /// looked at again at its next refresh. Returns the bytes read.
    fn refresh_unlocked(&self, last: &mut Last, size: usize) -> usize {
        refresh_unlocked_with(self.memory, last, size, detile_partial(), |bytes| self.detile(bytes))
    }

    /// A list of a submission sent ahead copies from the staging buffer:
    /// the card reads it until the fence reaches `value` ([`staging_wait`]).
    pub(crate) fn sent(&self, value: u64) {
        self.sent.fetch_max(value, std::sync::atomic::Ordering::Relaxed);
    }

    /// Before the staging buffer is written ([`staging_wait`]): if the card
    /// has not yet run the last submission whose list copies from it, that
    /// is counted, and with the switch on waited for.
    fn before_rewrite(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        let mode = staging_wait();
        if mode == 0 {
            return;
        }
        let sent = self.sent.load(Relaxed);
        if sent == 0 || crate::host::card_ran(sent) {
            return;
        }
        UNDER_FLIGHT[0].fetch_add(1, Relaxed);
        if mode != 1 {
            return;
        }
        let us = crate::host::wait_for_card(sent);
        UNDER_FLIGHT[1].fetch_add(1, Relaxed);
        UNDER_FLIGHT[2].fetch_add(us, Relaxed);
        STOOD_FOR_CARD.with(|s| s.set(s.get() + us));
        if !crate::host::card_ran(sent) {
            UNDER_FLIGHT[3].fetch_add(1, Relaxed);
        }
    }

    /// For tests: the first `n` bytes of the staging buffer.
    #[cfg(test)]
    pub(crate) fn first_bytes(&self, n: usize) -> Vec<u8> {
        // SAFETY: the mapped staging buffer holds at least a row.
        unsafe { std::slice::from_raw_parts(self.data, n).to_vec() }
    }

    /// For tests: where the staging buffer is mapped.
    #[cfg(test)]
    pub(crate) fn mapped_at(&self) -> usize {
        self.data as usize
    }

    /// Detiles `tiled` (the texture's memory) into the staging buffer.
    fn detile(&self, tiled: &[u8]) {
        self.before_rewrite();
        self.dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        // Levels on demand: which levels are the title's is judged here,
        // once, for what the staging buffer holds from now on. The step
        // that gives levels their memory goes by this answer.
        let held = if self.on_demand {
            use std::sync::atomic::Ordering::Relaxed;
            let judged = self.judgement();
            self.judged[0].store(judged[0], Relaxed);
            self.judged[1].store(judged[1], Relaxed);
            let held = self.held_levels(judged);
            self.detiled.store(held, Relaxed);
            held
        } else {
            u32::MAX
        };
        #[cfg(feature = "diagnostics")]
        if tiled.iter().all(|&b| b == 0) {
            tracing::debug!(
                memory = ?self.memory,
                desc = ?self.layout.desc,
                "a sampled texture's memory is all zero (not streamed yet, or a failed BCPack read)"
            );
        }
        for (i, (footprint, &rows)) in self.footprints.iter().zip(&self.rows).enumerate() {
            let (mip, slice) = self.part(i);
            let f = footprint.Footprint;
            let pitch = f.RowPitch as usize;
            let len = pitch * rows as usize * f.Depth as usize;
            // SAFETY: the subresource's part of the mapped staging buffer.
            let linear = unsafe {
                std::slice::from_raw_parts_mut(self.data.add(footprint.Offset as usize), len)
            };
            if mip < 32 && held & (1 << mip) == 0 {
                // Not the title's: zeros, not what lies in that memory.
                linear.fill(0);
                continue;
            }
            if let Err(e) =
                self.layout
                    .detile(tiled, mip, slice, linear, pitch, pitch * rows as usize)
            {
                tracing::warn!(?e, mip, slice, "texture not detiled");
                return;
            }
        }
    }
}

/// Lets go of a title texture's staging buffer (lists that recorded an
/// upload from it hold it until they have run); the next upload makes one
/// anew.
pub(crate) fn unstage(resource: This) {
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = map.as_mut()
        && map.contains_key(&(resource as usize))
    {
        staging_goes();
        map.remove(&(resource as usize));
    }
}

/// Has the next list that uploads a title texture with a staging buffer
/// copy it whole, changed or not since: what the check at a submission
/// finds changed is copied by the next list that samples the texture
/// through a table, and there may be none for one that shaders now pick by
/// index alone.
pub(crate) fn upload_again(resource: This) {
    let staging = {
        let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
        map.as_ref().and_then(|map| map.get(&(resource as usize)).cloned())
    };
    if let Some(staging) = staging {
        staging.uploaded.store(false, std::sync::atomic::Ordering::Relaxed);
        staging.last.lock().unwrap_or_else(|e| e.into_inner()).partial = None;
    }
}

/// Where a staged title texture's memory is: address and bytes.
pub(crate) fn staged_memory(resource: This) -> Option<(u64, u64)> {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let (at, len) = map.as_ref()?.get(&(resource as usize))?.memory();
    Some((at as u64, len as u64))
}

/// A fingerprint of the title memory `[at, at + len)`, never 0: of all of
/// it up to 48 KiB, else of 16 KiB at its start, its middle and its end
/// (a texture streams in whole mips; the small ones lie first). Read
/// through the kernel, so pages not there count as zeros.
pub(crate) fn fingerprint(at: u64, len: u64) -> u64 {
    const WINDOW: usize = 16 << 10;
    thread_local! {
        static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let len = len as usize;
    let mut hasher = blake3::Hasher::new();
    READ.with(|read| {
        let mut read = read.borrow_mut();
        read.resize(3 * WINDOW, 0);
        let mut take = |from: usize, bytes: usize| {
            read[..bytes].fill(0);
            crate::host::copy_mapped(read.as_mut_ptr(), (at as usize + from) as *const u8, bytes, false);
            hasher.update(&read[..bytes]);
        };
        if len <= 3 * WINDOW {
            take(0, len);
        } else {
            take(0, WINDOW);
            take((len / 2) & !0xfff, WINDOW);
            take(len - WINDOW, WINDOW);
        }
    });
    let hash = hasher.finalize();
    let mut first = [0u8; 8];
    first.copy_from_slice(&hash.as_bytes()[..8]);
    u64::from_le_bytes(first) | 1
}

/// Whether a title texture has a staging buffer: a list recorded its
/// upload, and the lists that sample it check it at submission.
/// For the frame listing: whether a list has uploaded `resource`'s staging
/// buffer, and whether it was detiled since. None: it has none.
#[cfg(feature = "diagnostics")]
pub(crate) fn staged_state(resource: This) -> Option<(bool, bool)> {
    use std::sync::atomic::Ordering::Relaxed;
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let staging = map.as_ref()?.get(&(resource as usize))?;
    Some((staging.uploaded.load(Relaxed), staging.dirty.load(Relaxed)))
}

pub(crate) fn is_staged(resource: This) -> bool {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    map.as_ref().is_some_and(|map| map.contains_key(&(resource as usize)))
}

/// The bytes of a title texture's memory, and whether all of it is mapped,
/// if the texture has been staged for upload: for the pass over textures
/// picked by index, after it recorded the upload. `looked`: the memory (an
/// address and its bytes) every block of which the pass has just found
/// mapped, block by block ([`mapped_bytes`]); `None`: it looked at nothing.
///
/// "All of it mapped" was asked again here, page by page, of the memory the
/// pass had asked about a moment before: 256 pages a question, and a
/// one-byte read through the kernel for every page not in this process's
/// working set, which is most pages of a texture that has just streamed in
/// (3.6 ms a presented frame in the opening's cafe, 10.5 in its montage, on
/// the thread that records the frame: cut35w's profile). With
/// `VICTORY_MAPPED_ONCE=1` the blocks' answer stands where the staging
/// buffer reads no byte outside what the pass looked at ([`whole_after`]).
pub(crate) fn staged_after(resource: This, looked: Option<(u64, u64)>) -> Option<(u64, bool)> {
    let s = {
        let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
        map.as_ref()?.get(&(resource as usize))?.clone()
    };
    let within = within(s.memory as u64, s.size as u64, looked);
    Some((s.size as u64, whole_after(mapped_once_mode(), within, || committed(s.memory, s.size))))
}

/// `VICTORY_MAPPED_ONCE` (off by default): 0 off, 1 on, 2 check. The pass
/// over textures picked by index asks the kernel once what of a texture's
/// memory is mapped: every block's page in one question ([`mapped_bytes`]),
/// and no second look page by page after the upload ([`staged_after`]).
/// `=check` asks both ways everywhere, goes by the answers as before, and
/// counts where the two differ ([`mapped_once_line`]: 0 and 0 expected).
fn mapped_once_mode() -> u8 {
    #[cfg(test)]
    if let Some(mode) = TEST_MAPPED_ONCE.get() {
        return mode;
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("VICTORY_MAPPED_ONCE").as_deref() {
            Ok("1") => 1,
            Ok("check") => 2,
            _ => 0,
        };
        match mode {
            1 => tracing::info!(
                "what of a texture's memory is mapped is asked of the kernel once: every block in one question, and no look page by page after the upload (VICTORY_MAPPED_ONCE=1)"
            ),
            2 => tracing::info!(
                "what of a texture's memory is mapped is asked both ways and the answers are held against each other (VICTORY_MAPPED_ONCE=check)"
            ),
            _ => {}
        }
        mode
    })
}

#[cfg(test)]
thread_local! {
    /// A test's choice for `VICTORY_MAPPED_ONCE` (0 off, 1 on, 2 check), for its thread only.
    static TEST_MAPPED_ONCE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// With `VICTORY_MAPPED_ONCE` set. Since the last line: lookings by blocks
/// made with one question for all their pages, the questions they took, the
/// questions they took before (one a block and two more), and looks page by
/// page spared after an upload. Since the start, with `=check`: lookings
/// held against the way before and those that gave another sum; looks page
/// by page the blocks' answer would have spared and those that found a page
/// missing where every block was there.
static MAPPED_ONCE: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];
const LOOKINGS: usize = 0;
const QUESTIONS: usize = 1;
const QUESTIONS_BEFORE: usize = 2;
const WALKS_SPARED: usize = 3;
const SUMS_COMPARED: usize = 4;
const SUMS_DIFFERED: usize = 5;
const WHOLES_COMPARED: usize = 6;
const WHOLES_DIFFERED: usize = 7;

/// With the frame-rate lines: what `VICTORY_MAPPED_ONCE` did per frame over
/// `frames`, and what `=check` found.
pub(crate) fn mapped_once_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let mode = mapped_once_mode();
    if mode == 0 {
        return;
    }
    let [lookings, questions, before, spared] =
        [LOOKINGS, QUESTIONS, QUESTIONS_BEFORE, WALKS_SPARED].map(|i| MAPPED_ONCE[i].swap(0, Relaxed) as f64 / frames);
    if mode == 2 {
        let [sums, sums_differed, wholes, wholes_differed] =
            [SUMS_COMPARED, SUMS_DIFFERED, WHOLES_COMPARED, WHOLES_DIFFERED].map(|i| MAPPED_ONCE[i].load(Relaxed));
        tracing::info!(
            "what of textures' memory is mapped, per frame (VICTORY_MAPPED_ONCE=check: asked both ways): {lookings:.1} lookings by \
             blocks would take {questions:.1} questions to the kernel in place of {before:.1}; since the start {sums} lookings held \
             against the way before, {sums_differed} gave another sum (must be 0); {wholes} looks page by page the blocks' answer \
             would have spared, {wholes_differed} of them found a page missing (must be 0)"
        );
    } else {
        tracing::info!(
            "what of textures' memory is mapped, per frame (VICTORY_MAPPED_ONCE=1): {lookings:.1} lookings by blocks took \
             {questions:.1} questions to the kernel in place of {before:.1}; {spared:.1} looks page by page spared after an upload"
        );
    }
}

/// Whether a staging buffer that reads `size` bytes of title memory at
/// `memory` reads no byte outside what the pass looked at (`looked`: an
/// address and its bytes).
fn within(memory: u64, size: u64, looked: Option<(u64, u64)>) -> bool {
    looked.is_some_and(|(at, len)| memory >= at && memory.saturating_add(size) <= at.saturating_add(len))
}

/// Whether all of a staged texture's memory is mapped, after its upload by
/// the pass over textures picked by index ([`staged_after`]). `walk` asks
/// page by page, as before. With `mode` 1 and `within` (every block of
/// that memory was found mapped a moment ago) the walk is not made: title
/// memory is mapped by the console's page of 64 KiB, so a block whose first
/// page is there is there. With `mode` 2 the walk is made and says, and a
/// page it finds missing where the blocks said whole is counted.
fn whole_after(mode: u8, within: bool, walk: impl FnOnce() -> bool) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    if mode == 1 && within {
        MAPPED_ONCE[WALKS_SPARED].fetch_add(1, Relaxed);
        return true;
    }
    let whole = walk();
    if mode == 2 && within {
        MAPPED_ONCE[WHOLES_COMPARED].fetch_add(1, Relaxed);
        if !whole {
            let n = MAPPED_ONCE[WHOLES_DIFFERED].fetch_add(1, Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                tracing::warn!(
                    "VICTORY_MAPPED_ONCE=check: a texture's blocks were all found mapped and a page of it is not there ({n} such so far): the switch would have taken it for whole"
                );
            }
        }
    }
    whole
}

/// The first mip a title texture's staging buffer holds; `u32::MAX` without
/// one.
fn staged_from(resource: This) -> u32 {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    map.as_ref()
        .and_then(|map| map.get(&(resource as usize)))
        .map_or(u32::MAX, |s| s.first)
}

/// Whether `[at, at + len)` is committed memory (streamed textures may be
/// unmapped until their pages arrive).
pub(crate) fn committed(at: *const u8, len: usize) -> bool {
    if by_query() {
        return committed_by_query(at, len);
    }
    if len == 0 {
        return true;
    }
    let (there, of) = readable(at as usize, len, true);
    there == of
}

/// Whether the two questions above and below are put to `VirtualQuery`, as
/// they were (`VICTORY_COMMITTED_QUERY=1`). `VirtualQuery` answers with the
/// length of the run of pages in the same state, which it finds by walking
/// the page tables to the run's end: 8.8 ms for one question in the title's
/// 1.1 GB block (round 6). The pass over the heap's views asks three or
/// more of them for every texture slot that is due, 3,000 slots a frame
/// when the card has no room (run 75): that pass then ran 208-264 ms, and
/// while it ran the submitting thread's write-watch askings waited behind
/// the walks (run 76: 8-22 askings a frame of 6-21 ms each, 46-172 ms).
fn by_query() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COMMITTED_QUERY").is_some_and(|v| v == "1"))
}

/// Of the kernel's pages that hold `[at, at + len)` (`len > 0`): how many
/// can be read, and how many there are; with `all`, it stops at the first
/// that cannot. One question to the kernel for up to 256 pages at once
/// (`QueryWorkingSetEx`: the state of each page asked about, no walk); a
/// page not in the working set may still be there (never touched, or
/// trimmed), and a one-byte read through the kernel says.
/// A page that is committed and may not be read counts as not there, which
/// is what the callers ask for: they read or write the memory next.
fn readable(at: usize, len: usize, all: bool) -> (usize, usize) {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const KERNEL_PAGE: usize = 4096;
    let (first, last) = (at / KERNEL_PAGE, at.saturating_add(len - 1) / KERNEL_PAGE);
    let of = last - first + 1;
    let mut there = 0;
    // SAFETY: plain data.
    let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; 256] = unsafe { std::mem::zeroed() };
    let mut page = first;
    while page <= last {
        let n = (last - page + 1).min(info.len());
        for (i, entry) in info[..n].iter_mut().enumerate() {
            entry.VirtualAddress = ((page + i) * KERNEL_PAGE) as *mut _;
        }
        // SAFETY: `n` entries of the size given; our own process.
        let asked = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                info.as_mut_ptr().cast(),
                (n * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
            )
        } != 0;
        for (i, entry) in info[..n].iter().enumerate() {
            // Bit 0 of the answer: the page is in the working set.
            // SAFETY: plain data the query filled in.
            let valid = asked && unsafe { entry.VirtualAttributes.Flags } & 1 != 0;
            let mut byte = [0u8];
            if valid || crate::host::read_into(((page + i) * KERNEL_PAGE) as *const u8, &mut byte) {
                there += 1;
            } else if all {
                return (there, of);
            }
        }
        page += n;
    }
    (there, of)
}

fn committed_by_query(at: *const u8, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut p = at as usize;
    let end = p + len;
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        if n == 0 || info.State != MEM_COMMIT {
            return false;
        }
        p = info.BaseAddress as usize + info.RegionSize;
    }
    true
}

/// How many bytes of `[at, at + len)` are committed memory: all of a
/// texture that is there, some of one streaming in (its smaller mips lie
/// at the start of its memory, and their pages are mapped first), none of
/// one not there. With neither the first nor the last page committed the
/// answer is none without a look at the pages between (two queries for the
/// slots whose texture is away, which are asked again and again).
pub(crate) fn mapped_bytes(at: *const u8, len: usize) -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    if len == 0 {
        return 0;
    }
    // Only the look by blocks has another way (`VICTORY_MAPPED_ONCE`).
    let mode = if by_query() || by_page() { 0 } else { mapped_once_mode() };
    let (start, end) = (at as usize, (at as usize).saturating_add(len));
    if mode == 1 {
        return mapped_by_blocks_at_once(start, end);
    }
    let before = mapped_bytes_as_before(at, len);
    if mode == 2 {
        let at_once = mapped_by_blocks_at_once(start, end);
        MAPPED_ONCE[SUMS_COMPARED].fetch_add(1, Relaxed);
        if at_once != before {
            let n = MAPPED_ONCE[SUMS_DIFFERED].fetch_add(1, Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                tracing::warn!(
                    address = format_args!("{start:#x}"),
                    bytes = len,
                    before,
                    at_once,
                    "VICTORY_MAPPED_ONCE=check: the blocks asked in one question give another sum than asked one by one ({n} such so far)"
                );
            }
        }
    }
    before
}

/// Whether [`mapped_bytes`] asks page by page (`VICTORY_MAPPED_BY_PAGE=1`).
fn by_page() -> bool {
    static BY_PAGE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *BY_PAGE.get_or_init(|| std::env::var_os("VICTORY_MAPPED_BY_PAGE").is_some_and(|v| v == "1"))
}

/// Whether the kernel's page that holds each address of `at` (256 at most)
/// can be read, into `there`: one question for all of them, then a one-byte
/// read through the kernel for each page not in the working set. The two
/// tests [`readable`] makes of each page, for pages that need not lie in a
/// row.
fn pages_there(at: &[usize], there: &mut [bool]) {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const KERNEL_PAGE: usize = 4096;
    let n = at.len().min(256).min(there.len());
    // SAFETY: plain data.
    let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; 256] = unsafe { std::mem::zeroed() };
    for (entry, &address) in info[..n].iter_mut().zip(at) {
        entry.VirtualAddress = (address & !(KERNEL_PAGE - 1)) as *mut _;
    }
    // SAFETY: `n` entries of the size given; our own process.
    let asked = unsafe {
        K32QueryWorkingSetEx(
            GetCurrentProcess(),
            info.as_mut_ptr().cast(),
            (n * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
        )
    } != 0;
    for (i, entry) in info[..n].iter().enumerate() {
        // Bit 0 of the answer: the page is in the working set.
        // SAFETY: plain data the query filled in.
        let valid = asked && unsafe { entry.VirtualAttributes.Flags } & 1 != 0;
        let mut byte = [0u8];
        there[i] = valid || crate::host::read_into((at[i] & !(KERNEL_PAGE - 1)) as *const u8, &mut byte);
    }
}

/// [`mapped_bytes`] of `[start, end)` (`end > start`) by 64 KiB block, the
/// kernel asked once for up to 256 pages: the range's last page and the
/// page each block is judged by, which are the pages the way before asks
/// about one at a time (the first and the last page, then each block's;
/// the first block's is the first page). The same tests of the same pages
/// and the same sum: with neither the first nor the last page there, none;
/// else the bytes of the blocks whose page is there.
///
/// One by one a texture of 232 KiB, the opening's mean, was six questions;
/// the pass over textures picked by index asks of each due texture twice
/// (when a thread of ours is to make its host copy ahead, and when the pass
/// comes to it): 2.9 ms a presented frame in the cafe, 5.5 in the montage,
/// on the thread that records the frame (cut35w's profile).
fn mapped_by_blocks_at_once(start: usize, end: usize) -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    const BLOCK: usize = 64 << 10;
    let last = end - 1;
    let first_block = start & !(BLOCK - 1);
    let blocks = last / BLOCK - start / BLOCK + 1;
    let (mut asked, mut answers) = ([0usize; 256], [false; 256]);
    let (mut there, mut done) = (0u64, 0usize);
    let mut questions = 0;
    while done < blocks {
        // The first question also asks about the range's last page.
        let mut count = usize::from(done == 0);
        if done == 0 {
            asked[0] = last;
        }
        let from = done;
        while done < blocks && count < asked.len() {
            asked[count] = first_block.saturating_add(done * BLOCK).max(start);
            count += 1;
            done += 1;
        }
        pages_there(&asked[..count], &mut answers[..count]);
        questions += 1;
        let of_blocks = if from == 0 {
            // (`answers[1]` is the first block's page: the range's first.)
            if !answers[0] && !answers[1] {
                MAPPED_ONCE[LOOKINGS].fetch_add(1, Relaxed);
                MAPPED_ONCE[QUESTIONS].fetch_add(1, Relaxed);
                MAPPED_ONCE[QUESTIONS_BEFORE].fetch_add(2, Relaxed);
                return 0;
            }
            &answers[1..count]
        } else {
            &answers[..count]
        };
        for (i, _) in of_blocks.iter().enumerate().filter(|(_, is_there)| **is_there) {
            let block = first_block.saturating_add((from + i) * BLOCK);
            there += (block.saturating_add(BLOCK).min(end) - block.max(start)) as u64;
        }
    }
    MAPPED_ONCE[LOOKINGS].fetch_add(1, Relaxed);
    MAPPED_ONCE[QUESTIONS].fetch_add(questions, Relaxed);
    MAPPED_ONCE[QUESTIONS_BEFORE].fetch_add(blocks as u64 + 2, Relaxed);
    there
}

/// [`mapped_bytes`] as it was before `VICTORY_MAPPED_ONCE`.
fn mapped_bytes_as_before(at: *const u8, len: usize) -> u64 {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    if len == 0 {
        return 0;
    }
    let start = at as usize;
    let end = start.saturating_add(len);
    if !committed(at, 1) && !committed((end - 1) as *const u8, 1) {
        return 0;
    }
    if !by_query() {
        if by_page() {
            // By page, without the walk: whole pages, cut to the range.
            let (there, _) = readable(start, len, false);
            return (there as u64 * 4096).min(len as u64);
        }
        // By 64 KiB block, one page asked of each: the title's memory is
        // mapped in blocks of that size (the console's page), and the
        // answer is a measure of how much of a texture has arrived, not a
        // promise that every byte can be read (the upload reads through the
        // kernel). By page, a texture half there cost a failed kernel read
        // for each of its missing pages, every frame it stayed due: 1,663
        // textures "uploaded in part" kept the pass over the heap's views at
        // 90-160 ms a frame (run 81). `VICTORY_MAPPED_BY_PAGE=1`: by page.
        const BLOCK: usize = 64 << 10;
        let mut there = 0u64;
        let mut block = start & !(BLOCK - 1);
        while block < end {
            let (lo, hi) = (block.max(start), block.saturating_add(BLOCK).min(end));
            if readable(lo, 1, true).0 == 1 {
                there += (hi - lo) as u64;
            }
            block = block.saturating_add(BLOCK);
        }
        return there;
    }
    let (mut p, mut there) = (start, 0u64);
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize).min(end);
        if n == 0 || next <= p {
            break;
        }
        if info.State == MEM_COMMIT {
            there += (next - p) as u64;
        }
        p = next;
    }
    there
}

/// The staging state of a title texture from mip `first` on, made on first
/// use (and made anew for larger mips than the one there holds).
fn staging(resource: This, texture: &ID3D12Resource, first: u32) -> Option<Arc<Staging>> {
    // Asked before the table is locked: the sweep lets go of a staging
    // buffer with its texture's host side locked, in that order.
    let on_demand = crate::resource::host_tiled(resource).is_some();
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    if let Some(s) = map.get(&(resource as usize))
        && s.first <= first
    {
        return Some(s.clone());
    }
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let Some(layout) = crate::resource::texture_layout(&desc).map(|t| t.planes[0].layout.clone())
    else {
        once!(
            ?desc,
            "texture contents without a console layout not uploaded"
        );
        return None;
    };
    if layout.desc.swizzle.xor() {
        once!(?desc, "texture contents in an XOR mode not uploaded");
        return None;
    }
    let host = host()?;
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    // Only where the title's layout can end behind the smaller mips.
    let first = if first < u32::from(d.MipLevels) && layout.bytes_from(first) < layout.size {
        first
    } else {
        0
    };
    let size = layout.bytes_from(first) as usize;
    let count = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        u32::from(d.MipLevels)
    } else {
        u32::from(d.MipLevels) * u32::from(d.DepthOrArraySize) - first
    };
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut rows = vec![0u32; count as usize];
    let mut total = 0;
    // SAFETY: outputs for `count` subresources.
    unsafe {
        host.device.GetCopyableFootprints(
            &d,
            first,
            count,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        );
    }
    let (buffer, data, pooled) =
        if crate::host::upload_pool() { host.staging_buffer(total)? } else { staging_buffer(host, total)? };
    crate::host::name_frame(&buffer, || {
        format!(
            "staging of {resource:?} {}x{}x{} f{}",
            d.Width, d.Height, d.DepthOrArraySize, d.Format.0
        )
    });
    tracing::debug!(?desc, total, "texture contents uploaded from title memory");
    STAGED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    STAGED[1].fetch_add(total, std::sync::atomic::Ordering::Relaxed);
    let s = Arc::new(Staging {
        buffer,
        #[cfg(feature = "diagnostics")]
        total,
        data,
        footprints,
        rows,
        layout,
        mips: u32::from(d.MipLevels),
        first,
        size,
        bytes: total,
        memory,
        last: Mutex::default(),
        dirty: std::sync::atomic::AtomicBool::new(true),
        uploaded: std::sync::atomic::AtomicBool::new(false),
        used: std::sync::atomic::AtomicU64::new(crate::host::moment()),
        on_demand,
        detiled: std::sync::atomic::AtomicU32::new(0),
        judged: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
        waiting: std::sync::atomic::AtomicU64::new(0),
        pooled,
        sent: std::sync::atomic::AtomicU64::new(0),
    });
    map.insert(resource as usize, s.clone());
    Some(s)
}

/// Shared body of [`Staging::refresh_unlocked`], separated for unit tests.
fn refresh_unlocked_with(
    memory: *const u8,
    last: &mut Last,
    size: usize,
    partial: bool,
    detile: impl FnOnce(&[u8]),
) -> usize {
    use std::sync::atomic::Ordering::Relaxed;
    let read = with_read(size, |read| {
        if crate::host::read_into(memory, read) {
            let hash = digest(read);
            if !last.same(hash) {
                last.hash = Some(hash);
                detile(read);
            }
            return true;
        }
        // If the staging buffer was never filled, a partly mapped streamed
        // texture would otherwise stay all zeros forever when `no_wait()`
        // misses the remap lock. Read mapped pages via `copy_mapped` instead.
        if partial && last.hash.is_none() {
            crate::host::copy_mapped(read.as_mut_ptr(), memory, size, false);
            if read.iter().any(|&b| b != 0) {
                last.hash = Some(digest(read));
                last.partial = Some(crate::frame::current());
                detile(read);
                return true;
            }
        }
        false
    });
    if read {
        UNLOCKED[0].fetch_add(1, Relaxed);
        size
    } else {
        UNLOCKED[1].fetch_add(1, Relaxed);
        last.asked = 0;
        0
    }
}

#[cfg(test)]
mod title_memory_tests {
    use super::with_title;

    /// Title memory whose tail is reserved and not committed reads through
    /// the copy as its bytes and then zeros, without a fault; so does
    /// memory a page of which is taken away between two reads, and the
    /// zeros are zeros whatever the read buffer held before.
    #[test]
    fn an_uncommitted_tail_reads_as_zeros() {
        use windows_sys::Win32::System::Memory::*;
        const HEAD: usize = 0xb_0000;
        const SIZE: usize = 0x20_0000;
        // SAFETY: a private reservation of our own; only committed pages
        // are written in place, and nothing else reads them in place.
        unsafe {
            // The read buffer holds something else first.
            let other = vec![0x77u8; SIZE];
            with_title(other.as_ptr(), SIZE, |bytes| assert!(bytes.iter().all(|&b| b == 0x77)));
            let base = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            assert_eq!(VirtualAlloc(base.cast(), HEAD, MEM_COMMIT, PAGE_READWRITE), base.cast());
            base.write_bytes(0x5a, HEAD);
            with_title(base, SIZE, |bytes| {
                assert!(bytes[..HEAD].iter().all(|&b| b == 0x5a), "what is mapped");
                assert!(bytes[HEAD..].iter().all(|&b| b == 0), "what is not: zeros");
            });
            // The title takes a page in the middle away: zeros from then
            // on, the rest as before.
            assert_ne!(VirtualFree(base.add(0x4_0000).cast(), 0x1_0000, MEM_DECOMMIT), 0);
            with_title(base, SIZE, |bytes| {
                assert!(bytes[..0x4_0000].iter().all(|&b| b == 0x5a));
                assert!(bytes[0x4_0000..0x5_0000].iter().all(|&b| b == 0));
                assert!(bytes[0x5_0000..HEAD].iter().all(|&b| b == 0x5a));
                assert!(bytes[HEAD..].iter().all(|&b| b == 0));
            });
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn no_wait_unlocked_falls_back_for_never_filled_partly_mapped_texture() {
        use windows_sys::Win32::System::Memory::*;
        const MAPPED: usize = 0x1000;
        const SIZE: usize = 0x4000;
        // SAFETY: private reservation owned by this test; committed head has
        // known bytes, uncommitted tail forces `read_into` to fail.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            assert_eq!(VirtualAlloc(base.cast(), MAPPED, MEM_COMMIT, PAGE_READWRITE), base.cast());
            base.write_bytes(0x3c, MAPPED);

            let mut last = super::Last { asked: 7, ..Default::default() };
            let mut detiled = Vec::new();
            let read = super::refresh_unlocked_with(base, &mut last, SIZE, true, |bytes| {
                detiled = bytes.to_vec();
            });
            assert_eq!(read, SIZE);
            assert!(last.hash.is_some());
            assert!(last.partial.is_some());
            assert_eq!(detiled.len(), SIZE);
            assert!(detiled[..MAPPED].iter().all(|&b| b == 0x3c));
            assert!(detiled[MAPPED..].iter().all(|&b| b == 0));

            // Once filled, a failed `read_into` does not overwrite the staging buffer.
            let mut detiled_again = false;
            let read2 = super::refresh_unlocked_with(base, &mut last, SIZE, true, |_| {
                detiled_again = true;
            });
            assert_eq!(read2, 0);
            assert_eq!(last.asked, 0);
            assert!(!detiled_again);

            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// The texture both device-loss runs named last (16 texels wide, 4 or 8
    /// high, format 10, layout 0x100, console flags 0x300000; its memory
    /// began 0x300 into a page in run 73 and 0x700 in run 72, and here also
    /// 0xf00, so that a page line runs through it): what the detiling is
    /// given and what it writes are the same read in place and read through
    /// the copy, and the rows it writes end where the staging buffer the
    /// host sizes for it ends (896 bytes for 4 rows of 128 bytes 256 apart,
    /// 1,920 for 8).
    #[test]
    fn the_small_texture_of_runs_72_and_73_detiles_the_same_both_ways() {
        use windows_sys::Win32::System::Memory::*;
        for (height, within) in [(4u32, 0x300usize), (8, 0x700), (4, 0xf00), (8, 0xf00)] {
            // The description as the log printed it, word for word.
            let words: [u32; 14] = [3, 0, 0, 0, 16, 0, height, 65537, 10, 1, 0, 256, 3_145_728, 0];
            // SAFETY: fourteen words are a resource description (56 bytes,
            // plain numbers).
            let desc: crate::resource::ResourceDesc = unsafe { std::mem::transmute(words) };
            let layout = crate::resource::texture_layout(&desc)
                .expect("a console layout")
                .planes[0]
                .layout
                .clone();
            let size = layout.size as usize;
            let (row, pitch) = (16 * 8, 256usize);
            assert!(size >= row * height as usize, "the layout holds every texel");
            // Committed pages and a reserved one after them; the texture
            // begins `within` bytes into the first, as the title placed it.
            // SAFETY: our own reservation; the committed part is written
            // and read in place, by this thread alone.
            unsafe {
                let pages = size.div_ceil(4096) + 1;
                let base = VirtualAlloc(std::ptr::null(), (pages + 1) * 4096, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
                assert!(!base.is_null());
                assert_eq!(VirtualAlloc(base.cast(), pages * 4096, MEM_COMMIT, PAGE_READWRITE), base.cast());
                for i in 0..pages * 4096 {
                    base.add(i).write((i * 7 + i / 251) as u8);
                }
                let memory = base.add(within);
                let in_place = std::slice::from_raw_parts(memory, size);
                // The bytes: the same in place and through the copy.
                with_title(memory, size, |copied| assert_eq!(copied, in_place));
                // What the detiling writes: the same, and inside the bytes
                // the host's staging buffer for this texture has.
                let staged = (height as usize - 1) * pitch + row;
                assert_eq!(staged, if height == 4 { 896 } else { 1920 });
                let detile = |tiled: &[u8]| {
                    // The slice `Staging::detile` hands over: whole rows.
                    let mut linear = vec![0xeeu8; pitch * height as usize];
                    layout
                        .detile(tiled, 0, 0, &mut linear, pitch, pitch * height as usize)
                        .expect("detiled");
                    linear
                };
                let direct = detile(in_place);
                let through = with_title(memory, size, |copied| detile(copied));
                assert_eq!(direct, through);
                for y in 0..height as usize {
                    assert!(direct[y * pitch..][..row].iter().any(|&b| b != 0xee), "row {y} written");
                    assert!(direct[y * pitch + row..(y + 1) * pitch].iter().all(|&b| b == 0xee), "nothing past row {y}");
                }
                // A buffer of exactly the staged bytes is enough.
                let mut exact = vec![0u8; staged];
                layout
                    .detile(in_place, 0, 0, &mut exact, pitch, pitch * height as usize)
                    .expect("the staging buffer's bytes are enough");
                assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
            }
        }
    }
}

#[cfg(test)]
mod hash_fast_tests {
    use super::{Digest, HASH_FAST, Last, TEST_HASH_FAST, digest, hash128, hash128_plain};
    use std::sync::atomic::Ordering::Relaxed;

    fn memory(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i.wrapping_mul(37) ^ (i >> 3)) as u8).collect()
    }

    /// The same bytes hash the same; one bit turned anywhere, or a zero more at the end, hashes otherwise. For
    /// lengths around every step of the hash (8, 32 and 128 bytes), with AVX2 and without.
    #[test]
    fn a_bit_turned_or_a_byte_more_changes_the_hash() {
        for hash in [hash128 as fn(&[u8]) -> [u64; 2], hash128_plain] {
            let mut seen = std::collections::HashSet::new();
            for len in [0usize, 1, 7, 8, 9, 31, 32, 33, 64, 127, 128, 129, 160, 255, 256, 257, 513, 4096, 65536 + 5] {
                let mut bytes = memory(len);
                let whole = hash(&bytes);
                assert_eq!(whole, hash(&bytes));
                assert!(seen.insert(whole), "two lengths of the same memory hash alike ({len})");
                for at in (0..len).step_by((len / 61).max(1)).chain(len.checked_sub(1)) {
                    for bit in [0, 3, 7] {
                        bytes[at] ^= 1 << bit;
                        assert_ne!(hash(&bytes), whole, "length {len}, byte {at}, bit {bit}");
                        bytes[at] ^= 1 << bit;
                    }
                }
            }
            for len in [63usize, 64, 127, 128, 255, 256] {
                assert_ne!(hash(&vec![0u8; len]), hash(&vec![0u8; len + 1]), "zeros, {len} and one more");
            }
        }
    }

    /// Two parts of the memory exchanged, and a byte moved from one 64-bit word to the next, hash otherwise: no
    /// part's place is lost in the sum.
    #[test]
    fn where_the_bytes_lie_is_in_the_hash() {
        for hash in [hash128 as fn(&[u8]) -> [u64; 2], hash128_plain] {
            let bytes = memory(1024);
            let whole = hash(&bytes);
            for (a, b, n) in [(0, 128, 128), (0, 32, 32), (64, 192, 64), (8, 16, 8), (256, 512, 256), (0, 64, 8)] {
                let mut swapped = bytes.clone();
                let (first, second) = (bytes[a..a + n].to_vec(), bytes[b..b + n].to_vec());
                swapped[a..a + n].copy_from_slice(&second);
                swapped[b..b + n].copy_from_slice(&first);
                assert_ne!(hash(&swapped), whole, "{n} bytes at {a} and at {b} exchanged");
            }
            let mut moved = vec![0u8; 512];
            moved[40] = 1;
            let one = hash(&moved);
            moved[40] = 0;
            moved[48] = 1;
            assert_ne!(hash(&moved), one);
        }
    }

    /// The switch says which hash a texture's memory gets; `=check` keeps both, lets BLAKE3 say, and counts a
    /// comparison where the two would not agree.
    #[test]
    fn the_switch_chooses_the_hash_and_check_holds_one_against_the_other() {
        let bytes = memory(3000);
        TEST_HASH_FAST.set(Some(0));
        assert!(matches!(digest(&bytes), Digest::Strong(hash) if hash == blake3::hash(&bytes)));
        TEST_HASH_FAST.set(Some(1));
        assert!(matches!(digest(&bytes), Digest::Fast(hash) if hash == hash128(&bytes)));
        let mut last = Last::default();
        assert!(!last.same(digest(&bytes)), "nothing detiled yet");
        last.hash = Some(digest(&bytes));
        assert!(last.same(digest(&bytes)));
        let mut other = bytes.clone();
        other[1500] ^= 0x10;
        assert!(!last.same(digest(&other)));
        TEST_HASH_FAST.set(Some(2));
        let counts = || [2, 3, 4].map(|i| HASH_FAST[i].load(Relaxed));
        let before = counts();
        let mut last = Last { hash: Some(digest(&bytes)), ..Last::default() };
        assert!(last.same(digest(&bytes)));
        assert!(!last.same(digest(&other)));
        assert_eq!(counts(), [before[0] + 2, before[1], before[2]], "both hashes agree both times");
        // What a change the 128-bit hash did not see would look like: BLAKE3 of other bytes beside the same hash.
        last.hash = Some(Digest::Both(blake3::hash(&other), hash128(&bytes)));
        assert!(!last.same(digest(&bytes)), "BLAKE3 says");
        assert_eq!(counts(), [before[0] + 3, before[1] + 1, before[2]], "counted: a change the switch would miss");
        TEST_HASH_FAST.set(None);
    }

    /// How fast each hash runs here (16 MiB in the cache's reach is not what a texture is, so also 256 MiB once):
    /// `cargo test --release -p victory-gpu hash_speeds -- --ignored --nocapture`.
    #[test]
    #[ignore = "a timing, not a test"]
    fn hash_speeds() {
        for (mb, turns) in [(1usize, 256), (16, 32), (256, 2)] {
            let bytes = memory(mb << 20);
            let time = |hash: &dyn Fn(&[u8]) -> u64| {
                let started = std::time::Instant::now();
                let mut all = 0u64;
                for _ in 0..turns {
                    all ^= hash(std::hint::black_box(&bytes));
                }
                std::hint::black_box(all);
                (mb * turns) as f64 / 1024.0 / started.elapsed().as_secs_f64()
            };
            eprintln!(
                "{mb} MiB x {turns}: BLAKE3 {:.1} GB/s, the 128-bit hash {:.1} GB/s, without AVX2 {:.1} GB/s",
                time(&|b| u64::from(blake3::hash(b).as_bytes()[0])),
                time(&|b| hash128(b)[0]),
                time(&|b| hash128_plain(b)[0])
            );
        }
    }
}

#[cfg(test)]
mod mapped_once_tests {
    use std::sync::atomic::Ordering::Relaxed;

    use windows_sys::Win32::System::Memory::*;

    use super::*;

    const BLOCK: usize = 64 << 10;

    /// The tests below read the same counts.
    static COUNTS: Mutex<()> = Mutex::new(());

    fn counts() -> [u64; 8] {
        [0, 1, 2, 3, 4, 5, 6, 7].map(|i| MAPPED_ONCE[i].load(Relaxed))
    }

    /// Memory as a title's streaming leaves it: blocks mapped and not, in
    /// the working set and never touched, a page taken away at the start of
    /// a block and inside one, a page that may not be read. Asked in one
    /// question, the blocks give the sum they give asked one by one, for
    /// ranges that start and end anywhere, also past one question's 256
    /// pages; and `=check` finds no difference.
    #[test]
    fn blocks_asked_at_once_give_the_same_sum() {
        const BLOCKS: usize = 600;
        let _counts = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: a private reservation of our own; only committed pages
        // are written in place.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), BLOCKS * BLOCK, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            let there = |b: usize| b % 3 != 0 && !(100..140).contains(&b) && b < BLOCKS - 5;
            for b in (0..BLOCKS).filter(|&b| there(b)) {
                assert!(!VirtualAlloc(base.add(b * BLOCK).cast(), BLOCK, MEM_COMMIT, PAGE_READWRITE).is_null());
                // Every fourth is in the working set; the others were never touched.
                if b % 4 == 0 {
                    base.add(b * BLOCK).write(1);
                }
            }
            assert_ne!(VirtualFree(base.add(7 * BLOCK).cast(), 4096, MEM_DECOMMIT), 0);
            assert_ne!(VirtualFree(base.add(10 * BLOCK + 4096).cast(), 4096, MEM_DECOMMIT), 0);
            let mut old = 0;
            assert_ne!(VirtualProtect(base.add(11 * BLOCK).cast(), 4096, PAGE_NOACCESS, &mut old), 0);
            let ranges = [
                (0, BLOCKS * BLOCK),
                (BLOCK, BLOCK),
                (BLOCK + 100, 3 * BLOCK),
                (0, 1),
                (BLOCK, 1),
                (5 * BLOCK - 1, 2),
                (3 * BLOCK, BLOCK),
                (3 * BLOCK, 2 * BLOCK),
                (0, 4 * BLOCK),
                (2 * BLOCK + 4096, 300 * BLOCK),
                (BLOCK / 2, 256 * BLOCK),
                (BLOCK, 255 * BLOCK),
                (BLOCK, 256 * BLOCK),
                (99 * BLOCK, 43 * BLOCK),
                (7 * BLOCK, BLOCK),
                (7 * BLOCK + 4096, BLOCK),
                (10 * BLOCK, BLOCK),
                (11 * BLOCK, 2 * BLOCK),
                ((BLOCKS - 7) * BLOCK, 7 * BLOCK),
                ((BLOCKS - 4) * BLOCK, 3 * BLOCK),
            ];
            TEST_MAPPED_ONCE.set(Some(0));
            for (from, len) in ranges {
                let before = mapped_bytes_as_before(base.add(from), len);
                assert_eq!(mapped_bytes(base.add(from), len), before, "off: as before");
                let at_once = mapped_by_blocks_at_once(base as usize + from, base as usize + from + len);
                assert_eq!(at_once, before, "the range {from:#x} + {len:#x}");
            }
            // (The sums are not all nothing: what a few of them are.)
            assert_eq!(mapped_bytes_as_before(base.add(BLOCK), BLOCK), BLOCK as u64);
            assert_eq!(mapped_bytes_as_before(base.add(BLOCK), 3 * BLOCK), 2 * BLOCK as u64);
            assert_eq!(mapped_bytes_as_before(base.add(3 * BLOCK), BLOCK), 0);
            // Neither end there: none, whatever lies between.
            assert_eq!(mapped_by_blocks_at_once(base as usize, base as usize + 4 * BLOCK), 0);
            // A block whose first page is gone counts as not there, one
            // with a page gone inside as there, one whose first page may
            // not be read as not there.
            assert_eq!(mapped_by_blocks_at_once(base as usize + 7 * BLOCK, base as usize + 9 * BLOCK), BLOCK as u64);
            assert_eq!(mapped_by_blocks_at_once(base as usize + 10 * BLOCK, base as usize + 11 * BLOCK), BLOCK as u64);
            assert_eq!(mapped_by_blocks_at_once(base as usize + 11 * BLOCK, base as usize + 12 * BLOCK), 0);
            // On: the same sums, and the questions counted. Blocks 1 to
            // 593, both ends mapped: three questions where they were 595.
            let was = counts();
            TEST_MAPPED_ONCE.set(Some(1));
            let sum = mapped_bytes(base.add(BLOCK), 593 * BLOCK);
            let now = counts();
            assert_eq!(sum, mapped_bytes_as_before(base.add(BLOCK), 593 * BLOCK));
            assert!(sum > 300 * BLOCK as u64);
            assert_eq!(now[LOOKINGS] - was[LOOKINGS], 1);
            assert_eq!(now[QUESTIONS] - was[QUESTIONS], 3);
            assert_eq!(now[QUESTIONS_BEFORE] - was[QUESTIONS_BEFORE], 595);
            // Neither end mapped: one question where they were two.
            let was = counts();
            assert_eq!(mapped_bytes(base, BLOCKS * BLOCK), 0);
            let now = counts();
            assert_eq!((now[QUESTIONS] - was[QUESTIONS], now[QUESTIONS_BEFORE] - was[QUESTIONS_BEFORE]), (1, 2));
            // Check: both ways for every range, none differs.
            let was = counts();
            TEST_MAPPED_ONCE.set(Some(2));
            for (from, len) in ranges {
                assert_eq!(mapped_bytes(base.add(from), len), mapped_bytes_as_before(base.add(from), len));
            }
            let now = counts();
            assert_eq!(now[SUMS_COMPARED] - was[SUMS_COMPARED], ranges.len() as u64);
            assert_eq!(now[SUMS_DIFFERED] - was[SUMS_DIFFERED], 0);
            TEST_MAPPED_ONCE.set(None);
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// After an upload "all of it mapped" is the blocks' answer only with
    /// the switch on and only where the staging buffer reads nothing outside
    /// what the pass looked at; else the look page by page says, as before.
    #[test]
    fn the_look_page_by_page_is_spared_only_inside_what_was_looked_at() {
        let _counts = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
        // A staging that reads 0x3000 bytes at 0x10000.
        assert!(within(0x1_0000, 0x3000, Some((0x1_0000, 0x3000))));
        assert!(within(0x1_0000, 0x3000, Some((0x8000, 0x1_0000))));
        assert!(!within(0x1_0000, 0x3000, Some((0x1_0000, 0x2fff))), "it reads a byte more");
        assert!(!within(0x1_0000, 0x3000, Some((0x1_0001, 0x4000))), "it starts before");
        assert!(!within(0x1_0000, 0x3000, None), "the pass looked at nothing (a texture object)");
        assert!(within(u64::MAX - 1, 8, Some((0, u64::MAX))), "no wrapping");
        let was = counts();
        assert!(whole_after(1, true, || panic!("the look page by page is spared")));
        assert!(!whole_after(1, false, || false), "outside what was looked at: the pages say");
        assert!(whole_after(1, false, || true));
        assert!(whole_after(0, true, || true), "off: the pages say");
        assert!(!whole_after(0, true, || false));
        assert!(whole_after(2, true, || true), "check: the pages say, and agree");
        assert!(!whole_after(2, true, || false), "check: the pages say, and the difference is counted");
        assert!(!whole_after(2, false, || false), "check: nothing to hold against");
        let now = counts();
        assert_eq!(now[WALKS_SPARED] - was[WALKS_SPARED], 1);
        assert_eq!(now[WHOLES_COMPARED] - was[WHOLES_COMPARED], 2);
        assert_eq!(now[WHOLES_DIFFERED] - was[WHOLES_DIFFERED], 1);
    }

    /// On mapped memory the blocks and the pages agree that a texture is
    /// whole. The one case in which they would not, a page gone inside a
    /// block whose first page is there, is what `=check` counts.
    #[test]
    fn the_check_sees_a_page_gone_inside_a_block() {
        let _counts = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
        let len = 4 * BLOCK;
        // SAFETY: a private reservation of our own.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE).cast::<u8>();
            assert!(!base.is_null());
            TEST_MAPPED_ONCE.set(Some(1));
            assert_eq!(mapped_bytes(base, len), len as u64);
            assert!(committed(base, len));
            let was = counts();
            assert!(whole_after(2, true, || committed(base, len)));
            assert_eq!(counts()[WHOLES_DIFFERED], was[WHOLES_DIFFERED]);
            assert_ne!(VirtualFree(base.add(2 * BLOCK + 8192).cast(), 4096, MEM_DECOMMIT), 0);
            assert_eq!(mapped_bytes(base, len), len as u64, "every block's first page is there");
            assert!(!committed(base, len), "a page is not");
            assert!(!whole_after(2, true, || committed(base, len)), "the pages' answer stands");
            assert_eq!(counts()[WHOLES_DIFFERED], was[WHOLES_DIFFERED] + 1);
            TEST_MAPPED_ONCE.set(None);
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }
}

#[cfg(test)]
mod hash_turn_tests {
    use super::{HASH_EVERY, Last, TEST_TURNS_EVEN, TURN_BYTES, deal_in, frames_numbered, hash_turn_due, turn_missed};
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// The tests that deal on the one table of the live textures run one at a time.
    static DEALING: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Textures as the title places them in the cell: every one at a multiple of 512 KB, of 0.2 to 4.3 MB.
    fn textures() -> Vec<(usize, usize)> {
        (0..96usize).map(|i| (0x2_4000_0000 + i * 0x8_0000, 0x3_0000 + (i * 7919 % 64) * 0x1_0000)).collect()
    }

    /// By address every texture at a multiple of 512 KB has the same turn: one frame of eight hashes them all.
    /// Dealt, no frame is more than one texture ahead of another, and each texture still has one turn in any
    /// eight frames in a row. `=check` keeps the turns by address and deals beside.
    #[test]
    fn by_address_the_turns_fall_together_and_dealt_they_fall_evenly() {
        let _one = DEALING.lock().unwrap_or_else(|e| e.into_inner());
        assert!(TURN_BYTES.iter().all(|turn| turn.load(Relaxed) == 0));
        let textures = textures();
        let largest = textures.iter().map(|t| t.1 as u64).max().unwrap();
        let all: u64 = textures.iter().map(|t| t.1 as u64).sum();
        // The bytes hashed in each of eight frames in a row, every texture checked in every frame.
        let by_frame = |mode: u8| {
            TEST_TURNS_EVEN.set(Some(mode));
            let mut lasts: Vec<Last> = textures.iter().map(|_| Last::default()).collect();
            let mut bytes = [0u64; HASH_EVERY as usize];
            let mut turns = vec![0u32; textures.len()];
            for frame in 800..800 + 3 * HASH_EVERY {
                for (i, &(start, size)) in textures.iter().enumerate() {
                    let (due, beside) = hash_turn_due(&mut lasts[i], start, size, frame);
                    assert_eq!(beside.is_some(), mode == 2);
                    if due {
                        bytes[(frame % HASH_EVERY) as usize] += size as u64;
                        turns[i] += 1;
                    }
                }
            }
            assert!(turns.iter().all(|&n| n == 3), "every texture has one turn in eight frames in a row");
            TEST_TURNS_EVEN.set(None);
            bytes.map(|b| b / 3)
        };
        let by_address = by_frame(0);
        assert_eq!(by_address.iter().filter(|&&b| b > 0).count(), 1, "512 KB apart: one frame number has them all");
        assert_eq!(by_address.iter().max(), Some(&all));
        let dealt = by_frame(1);
        assert_eq!(dealt.iter().sum::<u64>(), all);
        let (most, least) = (dealt.iter().max().unwrap(), dealt.iter().min().unwrap());
        assert!(most - least <= largest, "dealt: no frame number is more than a texture ahead of another ({dealt:?})");
        assert_eq!(by_frame(2), by_address, "check keeps the turns by address");
        assert!(TURN_BYTES.iter().all(|turn| turn.load(Relaxed) == 0), "every record that went gave its bytes back");
    }

    /// A texture keeps the turn it was dealt; its record gone (the staging dropped, or told to forget) gives the
    /// bytes back and the next check deals anew. Off, nothing is dealt and the turn is the address's.
    #[test]
    fn a_dealt_turn_is_kept_and_given_back_with_the_record() {
        let _one = DEALING.lock().unwrap_or_else(|e| e.into_inner());
        assert!(TURN_BYTES.iter().all(|turn| turn.load(Relaxed) == 0));
        let held = |key: u8| TURN_BYTES[usize::from(key)].load(Relaxed);
        TEST_TURNS_EVEN.set(Some(1));
        let (mut first, mut second) = (Last::default(), Last::default());
        hash_turn_due(&mut first, 0x1000_0000, 3 << 20, 5);
        hash_turn_due(&mut second, 0x1008_0000, 1 << 20, 5);
        let (a, b) = (first.turn.as_ref().unwrap().key, second.turn.as_ref().unwrap().key);
        assert_ne!(a, b, "the second goes to a turn with nothing yet");
        assert_eq!((held(a), held(b)), (3 << 20, 1 << 20));
        hash_turn_due(&mut first, 0x1000_0000, 3 << 20, 6);
        assert_eq!(first.turn.as_ref().unwrap().key, a, "kept");
        assert_eq!(held(a), 3 << 20, "dealt once");
        // What `Staging::forget` does.
        first = Last::default();
        assert_eq!(held(a), 0, "given back");
        hash_turn_due(&mut first, 0x1000_0000, 3 << 20, 7);
        assert_eq!(TURN_BYTES.iter().map(|turn| turn.load(Relaxed)).sum::<u64>(), 4 << 20, "dealt anew");
        drop((first, second));
        assert!(TURN_BYTES.iter().all(|turn| turn.load(Relaxed) == 0));
        TEST_TURNS_EVEN.set(Some(0));
        let mut off = Last::default();
        // 0x1008_0000 >> 16 is a multiple of 8: its turn by address is every frame numbered 0 mod 8.
        assert_eq!(hash_turn_due(&mut off, 0x1008_0000, 1 << 20, 8), (true, None));
        assert_eq!(hash_turn_due(&mut off, 0x1008_0000, 1 << 20, 9), (false, None));
        assert_eq!(hash_turn_due(&mut off, 0x1009_0000, 1 << 20, 15), (true, None));
        assert!(off.turn.is_none() && off.waited == (0, 0), "off: nothing dealt, nothing kept");
        TEST_TURNS_EVEN.set(None);
    }

    /// The must-be-0 count: a turn that comes every eighth frame is never missed, whatever the frames the texture
    /// is checked in; no turn at all is found at the eighth frame in a row.
    #[test]
    fn eight_frames_in_a_row_without_a_turn_are_found() {
        let mut waited = (0, 0);
        for frame in 100..400u64 {
            assert!(!turn_missed(&mut waited, frame, frame % HASH_EVERY == 3));
            assert!(!turn_missed(&mut waited, frame, frame % HASH_EVERY == 3), "a second check in the frame");
        }
        let mut waited = (0, 0);
        let found: Vec<u64> = (100..124u64).filter(|&frame| turn_missed(&mut waited, frame, false)).collect();
        assert_eq!(found, [107, 115, 123]);
        // Twice in every frame: the same.
        let mut waited = (0, 0);
        let found: Vec<u64> =
            (200..216u64).flat_map(|frame| [frame, frame]).filter(|&frame| turn_missed(&mut waited, frame, false)).collect();
        assert_eq!(found, [207, 215]);
        // A frame the texture is not checked in ends the row: nothing drew it.
        let mut waited = (0, 0);
        for frame in (100..200u64).filter(|frame| frame % 7 != 0) {
            assert!(!turn_missed(&mut waited, frame, false));
        }
    }

    #[test]
    fn a_turn_is_dealt_to_the_fewest_bytes() {
        let table: [AtomicU64; HASH_EVERY as usize] = std::array::from_fn(|_| AtomicU64::new(0));
        assert_eq!((0..8).map(|_| deal_in(&table, 10)).collect::<Vec<_>>(), [0, 1, 2, 3, 4, 5, 6, 7]);
        table[5].store(4, Relaxed);
        assert_eq!(deal_in(&table, 100), 5);
        assert_eq!(deal_in(&table, 1), 0, "the first of equals");
        assert_eq!(table[5].load(Relaxed), 104);
    }

    /// The line's "MB in a frame by its number": the frames of each number between two lines.
    #[test]
    fn the_frames_of_a_number_between_two_lines_are_counted() {
        assert_eq!((0..HASH_EVERY).map(|k| frames_numbered(k, 0, 16)).collect::<Vec<_>>(), [2; 8]);
        // After frame 13 up to frame 21: one of each number.
        assert_eq!((0..HASH_EVERY).map(|k| frames_numbered(k, 13, 21)).collect::<Vec<_>>(), [1; 8]);
        assert_eq!(frames_numbered(0, 15, 16), 1);
        assert_eq!(frames_numbered(0, 16, 23), 0);
        assert_eq!(frames_numbered(7, 16, 23), 1);
        assert_eq!(frames_numbered(3, 20, 20), 0);
    }
}
