//! `VICTORY_REFRESH_SPLIT=1` (diagnostics builds; off by default): a submission's texture checks
//! (`crate::texture::Staging::refresh`) split into their steps, and which of the textures they read DirectStorage
//! had written since their last check. Counts only: nothing is done differently.
//!
//! Why: in the open world a texture check costs 45 us in the frames where the title streams and 21 us in the
//! others, and the frame log cannot say whether those are bigger textures or slower reads, nor how much of the
//! refresh is bytes DirectStorage had just written (what filling the staging at DirectStorage's completion would
//! take off the submitting thread). The figures are the frame log's own totals (`crate::framelog::T::Split...`), so
//! each frame has its own: the frame log's reading prints them after each long frame it lists, and once a reading as
//! the mean of its frames.
//!
//! DirectStorage's writes: every [`disk_wrote`] (from `crate::watch::title_memory_written`: a read to a plain
//! address that finished, or pages it wrote through a view of the runtime's own, at each address showing them)
//! stamps the 64 KiB blocks it covers with a running number. A check takes the number before it starts
//! ([`check_begin`]); after it, the texture's blocks stamped after its last check and up to that number say whether
//! DirectStorage wrote it since ([`check_end`]). shortcut: a block keeps only its newest stamp, so a block written
//! once before a check began and once more during it is counted for the next check, not this one.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use crate::framelog::{T, add};

/// `VICTORY_REFRESH_SPLIT`: 0 not asked yet, 1 on, 2 off.
static MODE: AtomicU8 = AtomicU8::new(0);

/// Whether the checks are split (`VICTORY_REFRESH_SPLIT=1`, with the frame log on: its readings print them).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    match MODE.load(Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let on = std::env::var_os("VICTORY_REFRESH_SPLIT").is_some_and(|v| v == "1") && crate::framelog::on();
            MODE.store(if on { 1 } else { 2 }, Relaxed);
            if on {
                tracing::info!(
                    "a submission's texture checks are split into their steps in the frame log, and the textures \
                     DirectStorage wrote since their last check are counted (VICTORY_REFRESH_SPLIT=1; counts only)"
                );
            }
            on
        }
    }
}

thread_local! {
    /// This thread is inside a submission's texture check ([`check_begin`] .. [`check_end`]): a hash or a detile
    /// here is the check's, elsewhere (the heap worker's read ahead, a whole upload) it is counted apart.
    static IN_CHECK: Cell<bool> = const { Cell::new(false) };
}

#[cfg(test)]
thread_local! {
    /// A test's choice for the switch, for its thread only.
    static TEST_ON: Cell<Option<bool>> = const { Cell::new(None) };
}

/// A test's choice for the switch, for its thread only (`None`: as the environment says).
#[cfg(test)]
pub(crate) fn set_test(on: Option<bool>) {
    TEST_ON.set(on);
}

/// The blocks DirectStorage's writes are stamped by: 64 KiB.
const BLOCK_SHIFT: u32 = 16;
const BLOCK: u64 = 1 << BLOCK_SHIFT;

/// Locks the stamps are spread over, by block.
const SHARDS: usize = 16;

/// The running number of DirectStorage's writes noted.
static STAMP: AtomicU64 = AtomicU64::new(0);

/// Each 64 KiB block DirectStorage wrote, with the stamp of its newest write. Never shrunk: one entry a block ever
/// written (G: some 10-40 MB over a long session).
static BLOCKS: [Mutex<Option<HashMap<u64, u64>>>; SHARDS] = [const { Mutex::new(None) }; SHARDS];

/// The first and the last block of `[at, at + len)` (`len` > 0).
fn blocks(at: usize, len: usize) -> (u64, u64) {
    let first = at as u64 >> BLOCK_SHIFT;
    let last = (at as u64).saturating_add(len as u64 - 1) >> BLOCK_SHIFT;
    (first, last)
}

/// The bytes of block `block` that lie in `[start, start + size)`.
fn overlap(block: u64, start: usize, size: usize) -> u64 {
    let (from, to) = (block << BLOCK_SHIFT, (block << BLOCK_SHIFT) + BLOCK);
    let (start, end) = (start as u64, (start as u64).saturating_add(size as u64));
    to.min(end).saturating_sub(from.max(start))
}

/// DirectStorage's bytes are there: title memory `[at, at + len)`. Its blocks are stamped.
pub(crate) fn disk_wrote(at: usize, len: usize) {
    if len == 0 || !on() {
        return;
    }
    let started = Instant::now();
    let stamp = STAMP.fetch_add(1, Relaxed) + 1;
    stamp_blocks(at, len, stamp);
    add(T::SplitDiskNotes, 1);
    add(T::SplitDiskNoteBytes, len as u64);
    add(T::SplitOwnNs, started.elapsed().as_nanos() as u64);
}

fn stamp_blocks(at: usize, len: usize, stamp: u64) {
    let (first, last) = blocks(at, len);
    for block in first..=last {
        let mut shard = BLOCKS[block as usize % SHARDS].lock().unwrap_or_else(|e| e.into_inner());
        shard.get_or_insert_with(HashMap::new).insert(block, stamp);
    }
}

/// The bytes of `[start, start + size)` in blocks whose newest stamp is after `seen` and not after `upto`.
fn written_between(start: usize, size: usize, seen: u64, upto: u64) -> u64 {
    if size == 0 || upto <= seen {
        return 0;
    }
    let (first, last) = blocks(start, size);
    let mut bytes = 0;
    for block in first..=last {
        let shard = BLOCKS[block as usize % SHARDS].lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&stamp) = shard.as_ref().and_then(|map| map.get(&block))
            && stamp > seen
            && stamp <= upto
        {
            bytes += overlap(block, start, size);
        }
    }
    bytes
}

/// A submission's texture check under way.
pub(crate) struct Check {
    started: Instant,
    /// DirectStorage's stamp when it began: its writes up to here are this check's to have read.
    upto: u64,
}

/// A texture check begins (on the thread that runs it). `None` when the switch is off.
pub(crate) fn check_begin() -> Option<Check> {
    if !on() {
        return None;
    }
    IN_CHECK.set(true);
    Some(Check { started: Instant::now(), upto: STAMP.load(Relaxed) })
}

/// The check `check` of the texture at `[start, start + size)` has ended, having read `read` bytes of title memory;
/// `seen` is the texture's own stamp of its last check (`Staging`'s), taken over here.
pub(crate) fn check_end(check: Check, read: usize, start: usize, size: usize, seen: &AtomicU64) {
    IN_CHECK.set(false);
    add(T::SplitChecks, 1);
    add(T::SplitCheckNs, check.started.elapsed().as_nanos() as u64);
    if read > 0 {
        add(T::SplitReads, 1);
        add(T::SplitReadBytes, read as u64);
    }
    let own = Instant::now();
    let last = seen.swap(check.upto, Relaxed);
    let written = written_between(start, size, last, check.upto);
    if written > 0 {
        if read > 0 {
            add(T::SplitDiskTextures, 1);
            add(T::SplitDiskTextureBytes, size as u64);
            add(T::SplitDiskWrittenBytes, written);
        } else {
            // Written by DirectStorage, yet the check read nothing: a write the write watch or the guards did not
            // report (pages written through a view of the runtime's own), or one the check had read before.
            add(T::SplitDiskUnread, 1);
            add(T::SplitDiskUnreadBytes, written);
        }
    }
    add(T::SplitOwnNs, own.elapsed().as_nanos() as u64);
}

/// Time a check spent in [`crate::texture`]'s `waited` place `slot` (0 the texture's lock, 1 asking the write watch
/// or the guards, 2 waiting for title memory to hold still), in nanoseconds.
pub(crate) fn waited(slot: usize, ns: u64) {
    if !IN_CHECK.get() {
        return;
    }
    add(
        match slot {
            0 => T::SplitLockNs,
            1 => T::SplitAskNs,
            _ => T::SplitStillNs,
        },
        ns,
    );
}

/// A hash of `bytes` bytes that began at `started`.
pub(crate) fn hashed(started: Instant, bytes: usize) {
    let ns = started.elapsed().as_nanos() as u64;
    if IN_CHECK.get() {
        add(T::SplitHashNs, ns);
        add(T::SplitHashBytes, bytes as u64);
    } else {
        add(T::SplitHashOutNs, ns);
        add(T::SplitHashOutBytes, bytes as u64);
    }
}

/// A detile of `bytes` bytes of title memory that began at `started`.
pub(crate) fn detiled(started: Instant, bytes: usize) {
    let ns = started.elapsed().as_nanos() as u64;
    if IN_CHECK.get() {
        add(T::SplitDetileNs, ns);
        add(T::SplitDetileBytes, bytes as u64);
    } else {
        add(T::SplitDetileOutNs, ns);
        add(T::SplitDetileOutBytes, bytes as u64);
    }
}

/// A check's read while the runtime was remapping title memory (`VICTORY_TEXTURE_NO_WAIT`: through the kernel).
pub(crate) fn read_no_wait(bytes: usize) {
    if IN_CHECK.get() {
        add(T::SplitNoWaitReads, 1);
        add(T::SplitNoWaitBytes, bytes as u64);
    }
}

/// An upload recorded a copy of one subresource, `bytes` bytes, from a staging buffer.
pub(crate) fn level_uploaded(bytes: u64) {
    if on() {
        add(T::SplitLevels, 1);
        add(T::SplitLevelBytes, bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Test addresses far from any other: the stamps are one table for the whole process.
    const BASE: usize = 0x7a_0000_0000;

    #[test]
    fn blocks_and_their_overlap() {
        assert_eq!(blocks(BASE, 1), (BASE as u64 >> 16, BASE as u64 >> 16));
        assert_eq!(blocks(BASE, 0x1_0000), (BASE as u64 >> 16, BASE as u64 >> 16));
        assert_eq!(blocks(BASE + 0xffff, 2), (BASE as u64 >> 16, (BASE as u64 >> 16) + 1));
        let block = (BASE as u64 >> 16) + 3;
        assert_eq!(overlap(block, BASE, 0x4_0000), 0x1_0000, "a whole block inside");
        assert_eq!(overlap(block, BASE + 0x3_8000, 0x1_0000), 0x8000, "the texture begins in its middle");
        assert_eq!(overlap(block, BASE, 0x3_4000), 0x4000, "the texture ends in its first 16 KiB");
        assert_eq!(overlap(block, BASE, 0x3_0000), 0, "the texture ends before it");
    }

    /// A write counts for the next check of a texture it covers, once; a write elsewhere, or one stamped after the
    /// check began, does not.
    #[test]
    fn a_write_counts_for_the_next_check_only() {
        TEST_ON.set(Some(true));
        let texture = (BASE + 0x10_0000 + 0x2000, 0x4_0000);
        let seen = AtomicU64::new(STAMP.load(Relaxed));
        // DirectStorage writes 96 KiB from the texture's second block on, and 64 KiB elsewhere.
        disk_wrote(BASE + 0x11_0000, 0x1_8000);
        disk_wrote(BASE + 0x40_0000, 0x1_0000);
        let check = check_begin().expect("on");
        let upto = check.upto;
        let written = written_between(texture.0, texture.1, seen.load(Relaxed), upto);
        // Blocks 0x11 and 0x12 (relative), both inside the texture: a block counts whole, though the write covered
        // half of 0x12.
        assert_eq!(written, 0x2_0000);
        let before = crate::framelog::total(T::SplitDiskTextures);
        check_end(check, texture.1, texture.0, texture.1, &seen);
        assert_eq!(crate::framelog::total(T::SplitDiskTextures), before + 1);
        assert_eq!(seen.load(Relaxed), upto, "the texture's stamp taken over");
        // The next check: nothing new.
        let check = check_begin().expect("on");
        assert_eq!(written_between(texture.0, texture.1, seen.load(Relaxed), check.upto), 0);
        check_end(check, 0, texture.0, texture.1, &seen);
        assert_eq!(crate::framelog::total(T::SplitDiskTextures), before + 1);
        // A write that lands after a check began is the next check's.
        let check = check_begin().expect("on");
        disk_wrote(BASE + 0x13_0000, 0x100);
        assert_eq!(written_between(texture.0, texture.1, seen.load(Relaxed), check.upto), 0);
        check_end(check, 0, texture.0, texture.1, &seen);
        let check = check_begin().expect("on");
        assert_eq!(written_between(texture.0, texture.1, seen.load(Relaxed), check.upto), 0x1_0000);
        // ... and if that check reads nothing, it is counted as written and not read.
        let unread = crate::framelog::total(T::SplitDiskUnread);
        check_end(check, 0, texture.0, texture.1, &seen);
        assert_eq!(crate::framelog::total(T::SplitDiskUnread), unread + 1);
        TEST_ON.set(None);
    }

    /// Inside a check a hash, a detile and the waits are the check's; outside one they are counted apart, or not.
    #[test]
    fn steps_are_the_checks_only_inside_one() {
        TEST_ON.set(Some(true));
        let total = crate::framelog::total;
        let (h, ho, d, a) = (total(T::SplitHashBytes), total(T::SplitHashOutBytes), total(T::SplitDetileBytes), total(T::SplitAskNs));
        hashed(Instant::now(), 100);
        detiled(Instant::now(), 7);
        waited(1, 5);
        assert_eq!((total(T::SplitHashBytes), total(T::SplitHashOutBytes), total(T::SplitDetileBytes)), (h, ho + 100, d));
        assert_eq!(total(T::SplitAskNs), a, "a wait outside a check is not the split's");
        let seen = AtomicU64::new(STAMP.load(Relaxed));
        let check = check_begin().expect("on");
        hashed(Instant::now(), 300);
        detiled(Instant::now(), 4096);
        waited(1, 9);
        read_no_wait(4096);
        check_end(check, 4096, BASE + 0x80_0000, 4096, &seen);
        assert_eq!((total(T::SplitHashBytes), total(T::SplitDetileBytes)), (h + 300, d + 4096));
        assert_eq!(total(T::SplitAskNs), a + 9);
        TEST_ON.set(Some(false));
        assert!(check_begin().is_none(), "off: nothing begins");
        TEST_ON.set(None);
    }

    /// What the switch costs when on, in this build's test binary: a stamp of a 1 MiB write (16 blocks) and a
    /// check's lookup of a 1 MiB texture. `cargo test -p victory-gpu --features diagnostics refresh_split_cost --
    /// --ignored --nocapture`.
    #[test]
    #[ignore = "a timing, not a test"]
    fn refresh_split_cost() {
        TEST_ON.set(Some(true));
        let turns = 20_000u64;
        let started = Instant::now();
        for i in 0..turns {
            disk_wrote(BASE + 0x100_0000 + (i as usize % 64) * 0x10_0000, 0x10_0000);
        }
        let note = started.elapsed().as_nanos() as f64 / turns as f64;
        // Each check's texture stamp before the writes, as in the game, where DirectStorage keeps writing: every
        // check looks its 16 blocks up (a check whose texture saw the newest stamp would stop at once).
        let seen = AtomicU64::new(0);
        let started = Instant::now();
        for i in 0..turns {
            seen.store(0, Relaxed);
            let check = check_begin().expect("on");
            check_end(check, 0x10_0000, BASE + 0x100_0000 + (i as usize % 64) * 0x10_0000, 0x10_0000, &seen);
        }
        let look = started.elapsed().as_nanos() as f64 / turns as f64;
        let started = Instant::now();
        for _ in 0..turns {
            let check = check_begin().expect("on");
            check_end(check, 0x10_0000, BASE + 0x100_0000, 0x10_0000, &seen);
        }
        let quick = started.elapsed().as_nanos() as f64 / turns as f64;
        eprintln!(
            "refresh split: a 1 MiB DirectStorage write noted in {note:.0} ns (16 blocks); a check of a 1 MiB texture closed \
             in {look:.0} ns with its 16 blocks looked up, {quick:.0} ns when no write was noted since its last check"
        );
        TEST_ON.set(None);
    }
}
