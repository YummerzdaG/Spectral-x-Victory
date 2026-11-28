//! `VICTORY_WRITE_SITES` (diagnostics; off by default): a census of the code that writes the title memory our
//! readers take, for `PORTPort/face/DESIGN_write_sites.md` (the title's write sites: who writes what the card
//! reads, and whether a handful of routines does most of it).
//!
//! Our layer learns that title memory was written in two ways, and neither says who wrote it: the guards of view
//! memory (`crate::watch`: a 64 KiB block left read-only, whose first write faults into our handler) and the
//! kernel's write watch (a dirty bit a 4 KiB page, read and reset by an asking: no fault, no address). The census
//! names the writer of both:
//!
//! - View memory (`=views` and up): the fault that opens a guarded block happens on the writing thread, and the
//!   handler now also walks that thread's stack ([`frames_from`]): the instruction that wrote and the return
//!   addresses above it (a copy routine alone names nothing). One record a block opened: the first writer of
//!   its guard period; with `=views` nothing else changes. With `=1` the census makes such a block read-only
//!   again at its slicer's rounds while the guards hold it open, so the period's later writers are named too: a
//!   fault is spared by a list of writers that report themselves only if ALL of its period's writers are on it,
//!   and the census counts the periods by their writer sets ([`Census::sets`]).
//! - Write-watched memory (`=asked`, `=1`): a range a reader asked about is made read-only, page by page, once an
//!   asking of it has gone through ("armed"); the first write to a page faults into the same handler, is recorded,
//!   and the page is made writable again before the write is retried. The retried write sets the kernel's dirty
//!   bit as ever, so the next asking finds the page written as without the census, and there the find is joined to
//!   the record ([`after_reset`]). A page opened so is armed again just before its range's next asking (no write
//!   between that asking and its arming goes unseen) and every [`slice_ms`] ([`slice`]): a page asked rarely shows
//!   its later writers too, up to [`WRITERS`] between two askings. With `=1` memory the title commits is armed at
//!   once ([`committed`]), so its first fill is named too.
//! - The runtime's own writes into title memory announce themselves (`kernel_will_write`; DirectStorage's page
//!   destinations through `title_memory_written`): the announcement opens the armed pages under it for
//!   [`grace_ms`] (the kernel writes after it, and a kernel write into a read-only page fails instead of faulting)
//!   and is recorded with its own stack ([`announced`]).
//!
//! What it cannot name is counted ([`C`]): a page found written at its range's first asking (written before the
//! census watched it), in the window between that asking and the arming, while it could not be armed (not plainly
//! read-write, or partly committed), or under an announcement's grace; and a page found written that was armed all
//! along (`raced`: by the kernel or a device, or read for the first time, which the write watch reports as a write
//! for a page never touched). Must be 0: `lost` (a page found written that we had opened, with no record),
//! `dropped` (a record left out: the table of sites was full), `refused` (a kernel read refused at a page the
//! census held read-only: the census broke a read).
//!
//! Output (`VICTORY_WRITE_SITES_OUT`, default `write_sites.tsv` in the working folder): a snapshot every ten
//! seconds, appended, tab-separated ([`snapshot`]), and a line with the frame-rate lines; read with
//! `PORTPort/face/write_sites/sites_read.py`. One lock of its own ([`CENSUS`]), taken after the journal's and the
//! guards' or alone, and never held while taking either. Not for a timed run: a fault and a stack walk for every
//! page written between askings.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write as _;
use std::ptr::null_mut;
use std::sync::Mutex;
use std::time::Instant;

use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, RtlCaptureContext, RtlLookupFunctionEntry, RtlVirtualUnwind, UNW_FLAG_NHANDLER,
};
use windows_sys::Win32::System::Memory::{
    GetWriteWatch, MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE, VirtualProtect,
    VirtualQuery,
};
use windows_sys::Win32::System::Threading::GetCurrentThreadStackLimits;

use crate::watch::PAGE;

/// [`mode`]: off.
pub(crate) const OFF: u8 = 0;
/// `=views`: the writers of guarded view memory only. Nothing changes but the handler's stack walk.
pub(crate) const VIEWS: u8 = 1;
/// `=asked`: and of write-watched memory readers ask about, armed after its first asking.
pub(crate) const ASKED: u8 = 2;
/// `=1`: and of write-watched memory from its commit.
pub(crate) const ALL: u8 = 3;

/// Frames kept of a writer: the instruction that wrote and the return addresses above it.
const FRAMES: usize = 5;
/// Writers kept of a page between two askings of it.
const WRITERS: usize = 3;
/// Writers kept of a block over a snapshot's period (more: counted as many).
const BLOCK_WRITERS: usize = 8;
/// Sites kept at most (more: [`C::Dropped`]).
const MOST_SITES: usize = 1 << 16;
/// Seconds between snapshots.
const EVERY_S: u64 = 10;

/// Whether and how far the census is kept (`VICTORY_WRITE_SITES`: `views`, `asked`, `1`; unset: off). Read first
/// where the write fault's handler is registered (`crate::watch`'s `install`): reading the environment allocates,
/// and the handler asks this.
pub(crate) fn mode() -> u8 {
    #[cfg(test)]
    if let Some(mode) = TEST.get() {
        return mode;
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("VICTORY_WRITE_SITES").as_deref().map(str::trim) {
            Ok("views") => VIEWS,
            Ok("asked") => ASKED,
            Ok("1") => ALL,
            _ => OFF,
        };
        if mode != OFF {
            // The other switches are read now too (the handler reads `grace_ms`).
            let (slice, grace) = (slice_ms(), grace_ms());
            tracing::warn!(
                "the write sites census is on (VICTORY_WRITE_SITES={}): the writers of {} are named by their stacks, \
                 snapshots every {EVERY_S} s to {}; write-watched pages armed again every {slice} ms, opened for {grace} ms \
                 by the runtime's announcements; NOT for a timed run",
                ["", "views", "asked", "1"][mode as usize],
                ["", "guarded view memory", "view memory and the write-watched memory readers ask about", "view memory and all write-watched memory from its commit"][mode as usize],
                out_path()
            );
        }
        mode
    })
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`mode`], for its thread only (the fault handler runs on the faulting thread).
    pub(crate) static TEST: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// Milliseconds between the slicer's armings of opened pages (`VICTORY_WRITE_SITES_SLICE_MS`, default 50).
fn slice_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_WRITE_SITES_SLICE_MS").ok().and_then(|v| v.trim().parse().ok()).filter(|&ms| ms > 0).unwrap_or(50)
    })
}

/// Milliseconds an announcement keeps its pages open (`VICTORY_WRITE_SITES_GRACE_MS`, default 2,000): the kernel
/// writes after the announcement, a file read that waits for the disk later still.
fn grace_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_WRITE_SITES_GRACE_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2000)
    })
}

fn out_path() -> String {
    std::env::var("VICTORY_WRITE_SITES_OUT").ok().filter(|v| !v.trim().is_empty()).unwrap_or_else(|| "write_sites.tsv".to_owned())
}

/// Milliseconds since the census began.
fn now_ms() -> u64 {
    static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// The census's counts, since the start ([`NAMES`]).
#[derive(Clone, Copy)]
enum C {
    /// Faults recorded on write-watched pages, on view blocks; announcements recorded.
    FaultsW,
    FaultsG,
    Announced,
    /// A writer recorded again on a page it had written since the page's last asking; a writer past [`WRITERS`].
    Again,
    More,
    /// Must be 0: records left out (the table of sites was full).
    Dropped,
    /// Askings joined, pages they found written in armed memory and those pages' 4 KiB pages; of them named.
    Resets,
    Found,
    FoundPieces,
    Named,
    NamedPieces,
    /// Found at the range's first asking (written before the census watched it); not in `Found`.
    First,
    FirstPieces,
    /// Found with no record: in the window between the first asking and the arming; not armable; under an
    /// announcement's grace; armed all along (`Raced`); must be 0: opened by us with no record (`Lost`).
    Window,
    WindowPieces,
    Skipped,
    SkippedPieces,
    Grace,
    GracePieces,
    Raced,
    RacedPieces,
    Lost,
    LostPieces,
    /// Records of pages the asking did not find written (written after it began).
    Unconfirmed,
    /// `VirtualProtect` calls that armed pages, their nanoseconds; nanoseconds of the handler for write-watched
    /// faults (stack walk included); slicer rounds.
    ArmCalls,
    ArmNs,
    FaultNs,
    Slices,
    /// Must be 0: kernel reads refused at a page the census held read-only. Refused elsewhere (view guards).
    Refused,
    RefusedElsewhere,
    /// Armed pages given up because the title committed memory over them; pages armed at a commit (`=1`); pages
    /// that could not be armed (not plainly read-write, partly committed); pages forgotten (remapped as views).
    Recommitted,
    CommitArmed,
    NotArmable,
    Forgot,
    /// With `=1`: view blocks the slicer made read-only again within a guard period, and the later writers' faults
    /// on them; block periods closed (their writer sets counted, [`Census::sets`]).
    ViewArmed,
    ViewLater,
    ViewPeriods,
}
const COUNTERS: usize = C::ViewPeriods as usize + 1;
const NAMES: [&str; COUNTERS] = [
    "faults_w", "faults_g", "announced", "again", "more", "dropped", "resets", "found", "found_pieces", "named",
    "named_pieces", "first", "first_pieces", "window", "window_pieces", "skipped", "skipped_pieces", "grace",
    "grace_pieces", "raced", "raced_pieces", "lost", "lost_pieces", "unconfirmed", "arm_calls", "arm_ns",
    "fault_ns", "slices", "refused", "refused_elsewhere", "recommitted", "commit_armed", "not_armable", "forgot",
    "view_armed", "view_later", "view_periods",
];

/// A writer: the frames of its stack and what kind of write it was.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Key {
    frames: [u64; FRAMES],
    /// `b'F'` a fault, `b'A'` an announcement of the runtime.
    kind: u8,
    /// `b'W'` write-watched memory, `b'G'` guarded view memory.
    class: u8,
}

/// What a site's index into [`Site::n`] counts.
const FIRST_PAGES: usize = 0;
const FIRST_PIECES: usize = 1;
const ANY_PAGES: usize = 2;
const ANY_PIECES: usize = 3;
const BLOCKS: usize = 4;
const HANDLER_NS: usize = 5;
const RECORDS: usize = 6;
const LATER: usize = 7;
const SITE_COUNTS: usize = 8;

struct Site {
    key: Key,
    /// Frames the walk found (at most [`FRAMES`]).
    depth: u8,
    /// Its `S` record is written.
    told: bool,
    /// Write-watched: pages found written with this site their first writer, their 4 KiB pages; pages found
    /// written with it among their writers, their 4 KiB pages. View memory: blocks it opened (a guard period's
    /// first writer), nanoseconds of the handler for them (its lock and protection change, not the walk); with
    /// `=1`, faults as a later writer within a period. Both: records made.
    n: [u64; SITE_COUNTS],
}

/// The writers of a page since its last asking (of a view block in its guard period), in order; `more`: past
/// [`WRITERS`].
#[derive(Clone, Copy, Default)]
struct Writers {
    sites: [u32; WRITERS],
    n: u8,
    more: bool,
}

/// Adds `site` to `w`: `Some(C::Again)` if it was there already, `Some(C::More)` if `w` was full (noted in it).
fn add_writer(w: &mut Writers, site: u32) -> Option<C> {
    let n = usize::from(w.n);
    if w.sites[..n].contains(&site) {
        Some(C::Again)
    } else if n < WRITERS {
        w.sites[n] = site;
        w.n += 1;
        None
    } else {
        w.more = true;
        Some(C::More)
    }
}

impl Writers {
    /// The set, for [`Census::sets`]: the writers in order of their ids, the unused slots `u32::MAX`.
    fn set(&self) -> (u8, bool, [u32; WRITERS]) {
        let mut sites = [u32::MAX; WRITERS];
        sites[..usize::from(self.n)].copy_from_slice(&self.sites[..usize::from(self.n)]);
        sites.sort_unstable();
        (self.n, self.more, sites)
    }
}

/// The writers of a block (a 64 KiB page) over a snapshot's period.
#[derive(Clone, Copy, Default)]
struct Block {
    sites: [u32; BLOCK_WRITERS],
    n: u8,
    many: bool,
    /// Also found written with no record.
    unnamed: bool,
    class: u8,
}

impl Block {
    fn add(&mut self, site: u32) {
        let n = usize::from(self.n);
        if self.sites[..n].contains(&site) {
            return;
        }
        if n < BLOCK_WRITERS {
            self.sites[n] = site;
            self.n += 1;
        } else {
            self.many = true;
        }
    }
}

/// A range readers asked about over a snapshot's period: askings, their microseconds (the kernel call alone), pages
/// found written, and the writers of those pages.
#[derive(Clone, Copy, Default)]
struct Asked {
    askings: u64,
    us: u64,
    found: u64,
    writers: Block,
}

struct Census {
    /// Write-watched pages armed at least once, as runs `start → end` (page numbers). The census holds their
    /// protection: read-only, but for those in `open` and `skipped`.
    covered: BTreeMap<usize, usize>,
    /// Pages of `covered` we made writable again (a fault, an announcement), to be armed again.
    open: BTreeSet<usize>,
    /// Pages of `covered` that could not be armed.
    skipped: BTreeSet<usize>,
    /// Pages armed after their range's first asking, until its next: a write between the two is unseen.
    window: BTreeSet<usize>,
    /// Page → the writers recorded since its last asking.
    writers: BTreeMap<usize, Writers>,
    /// Page → the millisecond until which an announcement keeps it open.
    grace: BTreeMap<usize, u64>,
    /// Pages under an announcement's grace since their last asking.
    graced: BTreeSet<usize>,
    keys: BTreeMap<Key, u32>,
    sites: Vec<Site>,
    blocks: BTreeMap<usize, Block>,
    asked: BTreeMap<(usize, usize), Asked>,
    reserved: Vec<(usize, usize, u32)>,
    /// With `=1`, view memory: blocks a write opened in their guard period, to be made read-only again by the
    /// slicer; blocks the census made read-only itself (the guards hold them open); the writers of each block's
    /// current guard period.
    vopen: BTreeSet<usize>,
    varmed: BTreeSet<usize>,
    vwriters: BTreeMap<usize, Writers>,
    /// Over a snapshot's period, by kind (`b'W'` a page between two askings, `b'G'` a view block's guard period):
    /// how many had exactly this writer set (count, past three, the ids in order; count 0 is a page found written
    /// that no record names). What a fault, or an asking, saved by a list of writers that report themselves is
    /// read from this: only a period whose writers are ALL on the list is spared.
    sets: BTreeMap<(u8, (u8, bool, [u32; WRITERS])), u64>,
    n: [u64; COUNTERS],
}

/// The census ([`Census`]): its lock is taken after the journal's and the guards' or alone.
static CENSUS: Mutex<Census> = Mutex::new(Census {
    covered: BTreeMap::new(),
    open: BTreeSet::new(),
    skipped: BTreeSet::new(),
    window: BTreeSet::new(),
    writers: BTreeMap::new(),
    grace: BTreeMap::new(),
    graced: BTreeSet::new(),
    keys: BTreeMap::new(),
    sites: Vec::new(),
    blocks: BTreeMap::new(),
    asked: BTreeMap::new(),
    reserved: Vec::new(),
    vopen: BTreeSet::new(),
    varmed: BTreeSet::new(),
    vwriters: BTreeMap::new(),
    sets: BTreeMap::new(),
    n: [0; COUNTERS],
});

fn census() -> std::sync::MutexGuard<'static, Census> {
    CENSUS.lock().unwrap_or_else(|e| e.into_inner())
}

/// `VirtualProtect` of `pages` pages from page `first`; true if it took. Counted as arming when made read-only.
fn protect(census: &mut Census, first: usize, pages: usize, to: u32) -> bool {
    let started = Instant::now();
    let mut old = 0;
    // SAFETY: pages the census holds (committed write-watched title memory) or is about to.
    let done = unsafe { VirtualProtect((first * PAGE) as *const _, pages * PAGE, to, &mut old) } != 0;
    if to == PAGE_READONLY {
        census.add(C::ArmCalls, 1);
        census.add(C::ArmNs, started.elapsed().as_nanos() as u64);
    }
    done
}

impl Census {
    fn add(&mut self, c: C, n: u64) {
        self.n[c as usize] += n;
    }

    fn covered(&self, page: usize) -> bool {
        self.covered.range(..=page).next_back().is_some_and(|(_, &end)| page < end)
    }

    /// The runs of `[first, last)` not covered yet.
    fn uncovered(&self, first: usize, last: usize) -> Vec<(usize, usize)> {
        let mut gaps = Vec::new();
        let mut at = first;
        if let Some((_, &end)) = self.covered.range(..=first).next_back() {
            at = at.max(end);
        }
        for (&start, &end) in self.covered.range(first..last) {
            if start > at {
                gaps.push((at, start));
            }
            at = at.max(end);
        }
        if at < last {
            gaps.push((at, last));
        }
        gaps
    }

    fn add_covered(&mut self, mut first: usize, mut last: usize) {
        if let Some((&start, &end)) = self.covered.range(..=first).next_back()
            && end >= first
        {
            first = start;
            last = last.max(end);
            self.covered.remove(&start);
        }
        let inside: Vec<(usize, usize)> = self.covered.range(first..=last).map(|(&s, &e)| (s, e)).collect();
        for (start, end) in inside {
            self.covered.remove(&start);
            last = last.max(end);
        }
        self.covered.insert(first, last);
    }

    /// The covered pages of `[first, last)`, as runs.
    fn covered_in(&self, first: usize, last: usize) -> Vec<(usize, usize)> {
        let mut runs = Vec::new();
        if let Some((_, &end)) = self.covered.range(..first).next_back()
            && end > first
        {
            runs.push((first, end.min(last)));
        }
        for (&start, &end) in self.covered.range(first..last) {
            runs.push((start, end.min(last)));
        }
        runs
    }

    /// Pages `[first, last)` are no longer the census's: those it holds read-only are made read-write first (a
    /// write there would otherwise fault with nobody to open it), then all it knew of them goes. The count of
    /// covered pages given up.
    fn forget(&mut self, first: usize, last: usize) -> u64 {
        let mut gone = 0;
        for (start, end) in self.covered_in(first, last) {
            for page in start..end {
                gone += 1;
                if !self.open.contains(&page) && !self.skipped.contains(&page) && !self.grace.contains_key(&page) {
                    // Fails harmlessly where the memory is gone.
                    protect(self, page, 1, PAGE_READWRITE);
                }
            }
        }
        let runs: Vec<(usize, usize)> = {
            let mut runs: Vec<(usize, usize)> = Vec::new();
            if let Some((&s, &e)) = self.covered.range(..first).next_back()
                && e > first
            {
                runs.push((s, e));
            }
            runs.extend(self.covered.range(first..last).map(|(&s, &e)| (s, e)));
            runs
        };
        for (start, end) in runs {
            self.covered.remove(&start);
            if start < first {
                self.covered.insert(start, first);
            }
            if end > last {
                self.covered.insert(last, end);
            }
        }
        for set in [&mut self.open, &mut self.skipped, &mut self.window, &mut self.graced] {
            let inside: Vec<usize> = set.range(first..last).copied().collect();
            for page in inside {
                set.remove(&page);
            }
        }
        let inside: Vec<usize> = self.writers.range(first..last).map(|(&p, _)| p).collect();
        for page in inside {
            self.writers.remove(&page);
        }
        let inside: Vec<usize> = self.grace.range(first..last).map(|(&p, _)| p).collect();
        for page in inside {
            self.grace.remove(&page);
        }
        // View blocks the census held read-only there are read-write again too (the range is new).
        let held: Vec<usize> = self.varmed.range(first..last).copied().collect();
        for block in held {
            self.varmed.remove(&block);
            protect(self, block, 1, PAGE_READWRITE);
        }
        let inside: Vec<usize> = self.vopen.range(first..last).copied().collect();
        for block in inside {
            self.vopen.remove(&block);
        }
        let inside: Vec<usize> = self.vwriters.range(first..last).map(|(&b, _)| b).collect();
        for block in inside {
            self.close_view(block);
        }
        gone
    }

    /// Arms pages `[first, last)` for the first time: the whole 64 KiB pages of it that are committed and plainly
    /// read-write are made read-only, the others are skipped; the range is covered from now on. `window`: whether
    /// an asking went before (then a write between it and now went unseen).
    fn arm_fresh(&mut self, first: usize, last: usize, window: bool) {
        crate::watch::install();
        slicer();
        let end = last * PAGE;
        let mut at = first * PAGE;
        while at < end {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            if unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) } == 0 {
                break;
            }
            let (base, next) = (info.BaseAddress as usize, (info.BaseAddress as usize).saturating_add(info.RegionSize));
            if next <= at {
                break;
            }
            let (low, high) = (at.max(base), next.min(end));
            let (whole_first, whole_last) = (low.div_ceil(PAGE), high / PAGE);
            if info.State == MEM_COMMIT {
                // A page only partly in this region is not wholly read-write: skipped (from either side).
                for page in [low / PAGE, (high - 1) / PAGE] {
                    if page < whole_first || page >= whole_last {
                        self.skipped.insert(page);
                    }
                }
                if whole_first < whole_last {
                    if info.Protect == PAGE_READWRITE && protect(self, whole_first, whole_last - whole_first, PAGE_READONLY) {
                        if window {
                            self.window.extend(whole_first..whole_last);
                        }
                    } else {
                        self.add(C::NotArmable, (whole_last - whole_first) as u64);
                        self.skipped.extend(whole_first..whole_last);
                    }
                }
            }
            at = next;
        }
        self.add_covered(first, last);
    }

    /// Arms again the pages of `[first, last)` we opened, but those under an announcement's grace: a run of
    /// pages in one call (each making pages read-only costs every processor a flush of what it holds of them),
    /// page by page where the run's call fails (it crosses into another reservation, or part of it is gone).
    fn arm_open(&mut self, first: usize, last: usize, now: u64) {
        let pages: Vec<usize> = self
            .open
            .range(first..last)
            .copied()
            .filter(|page| !self.grace.get(page).is_some_and(|&until| now < until))
            .collect();
        let mut i = 0;
        while i < pages.len() {
            let mut k = i + 1;
            while k < pages.len() && pages[k] == pages[k - 1] + 1 {
                k += 1;
            }
            for page in &pages[i..k] {
                self.open.remove(page);
                self.grace.remove(page);
            }
            if !protect(self, pages[i], k - i, PAGE_READONLY) {
                for &page in &pages[i..k] {
                    if !protect(self, page, 1, PAGE_READONLY) {
                        self.skipped.insert(page);
                    }
                }
            }
            i = k;
        }
    }

    /// The site of `key`, made if new; `None` (counted) when the table is full.
    fn site(&mut self, key: Key, depth: u8) -> Option<u32> {
        if let Some(&id) = self.keys.get(&key) {
            return Some(id);
        }
        if self.sites.len() >= MOST_SITES {
            self.add(C::Dropped, 1);
            return None;
        }
        let id = self.sites.len() as u32;
        self.sites.push(Site { key, depth, told: false, n: [0; SITE_COUNTS] });
        self.keys.insert(key, id);
        Some(id)
    }

    /// `site` wrote write-watched page `page` since its last asking.
    fn record(&mut self, page: usize, site: u32) {
        self.sites[site as usize].n[RECORDS] += 1;
        let w = self.writers.entry(page).or_default();
        let counted = add_writer(w, site);
        if let Some(counted) = counted {
            self.add(counted, 1);
        }
    }

    /// One more period with the writer set of `w` ([`Census::sets`]).
    fn tally(&mut self, kind: u8, w: &Writers) {
        *self.sets.entry((kind, w.set())).or_default() += 1;
    }

    /// The guard period of view block `block` is over (a new one began, or a snapshot is taken): its writer set is
    /// counted.
    fn close_view(&mut self, block: usize) {
        if let Some(w) = self.vwriters.remove(&block) {
            self.tally(b'G', &w);
            self.add(C::ViewPeriods, 1);
        }
    }

    fn block(&mut self, page: usize, class: u8) -> &mut Block {
        let b = self.blocks.entry(page).or_default();
        b.class = class;
        b
    }
}

/// Before a resetting asking of the write-watched pages `[first, last)` (page numbers; under the journal's lock):
/// the pages we opened there are armed again, so a write between the asking and the arming cannot go unseen.
pub(crate) fn before_reset(first: usize, last: usize) {
    if mode() < ASKED || first >= last {
        return;
    }
    let mut c = census();
    if c.open.range(first..last).next().is_some() {
        c.arm_open(first, last, now_ms());
    }
}

/// After a resetting asking of `[first, last)` that went through (the memory is write-watched; under the journal's
/// lock): `found` are the 4 KiB pages it found written, `us` the call's microseconds. Each page found is joined to
/// the writers recorded since its last asking, or counted by why it has none; the pages opened since are armed
/// again, and those of the range never armed are armed now.
pub(crate) fn after_reset(first: usize, last: usize, found: &[usize], us: u64) {
    if mode() < ASKED || first >= last {
        return;
    }
    let mut pages: Vec<(usize, u64)> = Vec::with_capacity(found.len().min(4096));
    let mut sorted = true;
    for &at in found {
        let page = at / PAGE;
        match pages.last_mut() {
            Some((p, n)) if *p == page => *n += 1,
            Some((p, _)) if *p > page => {
                sorted = false;
                pages.push((page, 1));
            }
            _ => pages.push((page, 1)),
        }
    }
    if !sorted {
        pages.sort_unstable();
        pages.dedup_by(|b, a| {
            if a.0 == b.0 {
                a.1 += b.1;
                true
            } else {
                false
            }
        });
    }
    let now = now_ms();
    let mut c = census();
    let c = &mut *c;
    c.add(C::Resets, 1);
    let fresh = c.uncovered(first, last);
    let mut asked = Asked { askings: 1, us, ..Asked::default() };
    for &(page, pieces) in &pages {
        if fresh.iter().any(|&(a, b)| a <= page && page < b) {
            c.add(C::First, 1);
            c.add(C::FirstPieces, pieces);
            continue;
        }
        c.add(C::Found, 1);
        c.add(C::FoundPieces, pieces);
        asked.found += 1;
        if let Some(w) = c.writers.remove(&page) {
            c.add(C::Named, 1);
            c.add(C::NamedPieces, pieces);
            c.tally(b'W', &w);
            for (k, &site) in w.sites[..usize::from(w.n)].iter().enumerate() {
                let n = &mut c.sites[site as usize].n;
                n[ANY_PAGES] += 1;
                n[ANY_PIECES] += pieces;
                if k == 0 {
                    n[FIRST_PAGES] += 1;
                    n[FIRST_PIECES] += pieces;
                }
                c.block(page, b'W').add(site);
                asked.writers.add(site);
            }
            continue;
        }
        let why = if c.window.contains(&page) {
            (C::Window, C::WindowPieces)
        } else if c.skipped.contains(&page) {
            (C::Skipped, C::SkippedPieces)
        } else if c.grace.contains_key(&page) || c.graced.contains(&page) {
            (C::Grace, C::GracePieces)
        } else if c.open.contains(&page) {
            (C::Lost, C::LostPieces)
        } else {
            (C::Raced, C::RacedPieces)
        };
        c.add(why.0, 1);
        c.add(why.1, pieces);
        c.tally(b'W', &Writers::default());
        c.block(page, b'W').unnamed = true;
        asked.writers.unnamed = true;
    }
    // Records the asking did not find: their writes came after it began. They are gone with it.
    let unfound: Vec<usize> = c.writers.range(first..last).map(|(&p, _)| p).collect();
    c.add(C::Unconfirmed, unfound.len() as u64);
    for page in unfound {
        c.writers.remove(&page);
    }
    // A new interval of the range: the window and the graces seen are behind it (a page still under one stays so).
    for set in [&mut c.window, &mut c.graced] {
        let inside: Vec<usize> = set.range(first..last).copied().collect();
        for page in inside {
            set.remove(&page);
        }
    }
    let still: Vec<usize> = c.grace.range(first..last).filter(|&(_, &until)| now < until).map(|(&p, _)| p).collect();
    c.graced.extend(still);
    c.arm_open(first, last, now);
    for (a, b) in fresh {
        c.arm_fresh(a, b, true);
    }
    let entry = c.asked.entry((first, last - first)).or_default();
    entry.askings += asked.askings;
    entry.us += asked.us;
    entry.found += asked.found;
    for &site in &asked.writers.sites[..usize::from(asked.writers.n)] {
        entry.writers.add(site);
    }
    entry.writers.many |= asked.writers.many;
    entry.writers.unnamed |= asked.writers.unnamed;
}

/// A context the stack walk can be given (`RtlVirtualUnwind` wants it 16-byte aligned).
#[repr(C, align(16))]
struct Aligned(CONTEXT);

/// The frames of this thread from `context`, innermost first: the address it was at, then the return addresses
/// above it, each made one less (into its call); frames whose function starts at one of `skip` are left out. At
/// most [`FRAMES`]; their count. The stack is this thread's own and live, so it is read in place, within its
/// limits (or, for a stack the thread's record does not know, the region the stack pointer is in), and a step is
/// taken only where the profiler's check says that all it reads lies there (`crate::profile::frame_fits`).
///
/// # Safety
/// `context` is a context of this thread whose frames are still on its stack: the faulting frame's while its
/// handler runs, or one captured in a function that has not returned.
unsafe fn frames_from(context: &CONTEXT, skip: &[u64]) -> ([u64; FRAMES], u8) {
    // SAFETY: a plain copy of the caller's context.
    let mut c = Aligned(unsafe { std::ptr::read(context) });
    let (mut low, mut high) = (0usize, 0usize);
    // SAFETY: two out pointers of ours.
    unsafe { GetCurrentThreadStackLimits(&mut low, &mut high) };
    let rsp = c.0.Rsp as usize;
    if rsp < low || rsp >= high {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(rsp as *const _, &mut info, size_of_val(&info)) };
        if n == 0 || info.State != MEM_COMMIT || info.Protect != PAGE_READWRITE {
            return ([c.0.Rip, 0, 0, 0, 0], 1);
        }
        low = info.BaseAddress as usize;
        high = low.saturating_add(info.RegionSize);
    }
    let mut out = [0u64; FRAMES];
    let mut kept = 0usize;
    let mut address = c.0.Rip;
    let (mut blind, mut last) = (0, 0usize);
    for _ in 0..FRAMES + 8 {
        let skipped = !skip.is_empty() && crate::profile::function_start(address).is_some_and(|f| skip.contains(&f));
        if !skipped {
            out[kept] = address;
            kept += 1;
            if kept == FRAMES {
                break;
            }
        }
        let rsp = c.0.Rsp as usize;
        if rsp < low || rsp + 8 > high || rsp <= last {
            break;
        }
        last = rsp;
        let mut image = 0;
        // SAFETY: looks up the unwind data covering `Rip`, if any.
        let entry = unsafe { RtlLookupFunctionEntry(c.0.Rip, &mut image, null_mut()) };
        if entry.is_null() {
            // Code without unwind data is a leaf function: its return address is at `rsp`. Twice in a row it is
            // no stack of calls.
            blind += 1;
            if blind > 2 {
                break;
            }
            // SAFETY: `rsp..rsp + 8` lies in the stack (checked above).
            c.0.Rip = unsafe { (rsp as *const u64).read_unaligned() };
            c.0.Rsp += 8;
        } else {
            blind = 0;
            // SAFETY: `entry` is `image`'s, as just looked up.
            if !unsafe { crate::profile::frame_fits(image, entry.cast(), &c.0, low, high, high) } {
                break;
            }
            let (mut data, mut frame) = (null_mut(), 0);
            // SAFETY: `entry` belongs to `image`; the context is our aligned copy, and what the step reads lies in
            // the stack (checked above).
            unsafe {
                RtlVirtualUnwind(UNW_FLAG_NHANDLER, image, c.0.Rip, entry, &mut c.0, &mut data, &mut frame, null_mut())
            };
        }
        if c.0.Rip == 0 {
            break;
        }
        address = c.0.Rip - 1;
    }
    (out, kept as u8)
}

/// The write fault at `at` opened a guarded view block (`crate::watch`'s handler, after the guards' lock is let
/// go): a guard period of the block begins, with this writer its first (the period before is counted). With `=1`
/// the block is made read-only again at the slicer's next round, so its later writers in the period are seen too
/// ([`kernel_fault`]). `ns`: the handler's time until the block was open.
///
/// # Safety
/// `context` is the faulting thread's context, and this is that thread, in the fault's handler.
pub(crate) unsafe fn view_fault(at: usize, context: *const CONTEXT, ns: u64) {
    let mode = mode();
    if mode == OFF {
        return;
    }
    // SAFETY: the caller's context of this thread, in its handler.
    let (frames, depth) = unsafe { frames_from(&*context, &[]) };
    let block = at / PAGE;
    let mut c = census();
    c.add(C::FaultsG, 1);
    c.close_view(block);
    // Guarded by the guards, so none of the census's own any more.
    c.varmed.remove(&block);
    let Some(site) = c.site(Key { frames, kind: b'F', class: b'G' }, depth) else {
        return;
    };
    let n = &mut c.sites[site as usize].n;
    n[BLOCKS] += 1;
    n[HANDLER_NS] += ns;
    n[RECORDS] += 1;
    c.block(block, b'G').add(site);
    c.vwriters.insert(block, Writers { sites: [site, 0, 0], n: 1, more: false });
    if mode >= ALL {
        c.vopen.insert(block);
    }
}

/// The write fault at `at` was not on a guarded view block (`crate::watch`'s handler, under the guards' lock):
/// whether it is a page the census armed, now recorded and open again (the write is retried), or one the census
/// holds open already (another thread opened it since this one faulted).
///
/// # Safety
/// As [`view_fault`].
pub(crate) unsafe fn kernel_fault(at: usize, context: *const CONTEXT) -> bool {
    if mode() < ASKED {
        return false;
    }
    let started = Instant::now();
    let page = at / PAGE;
    let mut c = census();
    if c.varmed.contains(&page) {
        // A view block the census made read-only within its guard period (`=1`): a later writer of the period.
        // SAFETY: the caller's context of this thread, in its handler.
        let (frames, depth) = unsafe { frames_from(&*context, &[]) };
        if let Some(site) = c.site(Key { frames, kind: b'F', class: b'G' }, depth) {
            let n = &mut c.sites[site as usize].n;
            n[LATER] += 1;
            n[RECORDS] += 1;
            c.block(page, b'G').add(site);
            let counted = add_writer(c.vwriters.entry(page).or_default(), site);
            if let Some(counted) = counted {
                c.add(counted, 1);
            }
        }
        c.varmed.remove(&page);
        if !protect(&mut c, page, 1, PAGE_READWRITE) {
            return writable_now(at);
        }
        c.vopen.insert(page);
        c.add(C::ViewLater, 1);
        c.add(C::FaultNs, started.elapsed().as_nanos() as u64);
        return true;
    }
    if !c.covered(page) || c.skipped.contains(&page) {
        return false;
    }
    if c.open.contains(&page) || c.grace.contains_key(&page) {
        // Opened by another thread since this one faulted, under this lock: retried, if it is writable indeed
        // (protected again by someone else, it would fault for ever).
        return writable_now(at);
    }
    // SAFETY: the caller's context of this thread, in its handler.
    let (frames, depth) = unsafe { frames_from(&*context, &[]) };
    if let Some(site) = c.site(Key { frames, kind: b'F', class: b'W' }, depth) {
        c.record(page, site);
    }
    if !protect(&mut c, page, 1, PAGE_READWRITE) {
        // Not ours to open after all (gone, or protected by someone else): left to the next handler.
        c.skipped.insert(page);
        return false;
    }
    c.open.insert(page);
    c.add(C::FaultsW, 1);
    c.add(C::FaultNs, started.elapsed().as_nanos() as u64);
    true
}

/// Whether `at` is committed read-write memory now.
fn writable_now(at: usize) -> bool {
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

/// The function starts of the frames an announcement's own stack begins with: this file's and the watch's
/// announcing functions, left out of its record.
fn announcing() -> &'static [u64] {
    static STARTS: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    STARTS.get_or_init(|| {
        let own: [usize; 3] = [
            announced as fn(usize, usize, usize, bool) as usize,
            crate::watch::writing as fn(usize, usize) as usize,
            crate::watch::title_memory_written as fn(usize, usize, bool) as usize,
        ];
        own.iter().filter_map(|&f| crate::profile::function_start(body(f) as u64)).collect()
    })
}

/// The code a function pointer leads to: through a jump thunk (an incrementally linked build's), if there is one.
fn body(f: usize) -> usize {
    // SAFETY: the first bytes of a function of ours.
    let [op, a, b, c, d] = unsafe { (f as *const [u8; 5]).read_unaligned() };
    if op == 0xe9 {
        f.wrapping_add(5).wrapping_add(i32::from_le_bytes([a, b, c, d]) as isize as usize)
    } else {
        f
    }
}

/// The runtime announces a write into title memory `[at, end)`: `views` guarded view blocks there were opened for
/// it; with `kernel`, the kernel writes it next (`kernel_will_write`), and the armed write-watched pages there are
/// opened for [`grace_ms`]. Recorded with the announcing stack.
#[inline(never)]
pub(crate) fn announced(at: usize, end: usize, views: usize, kernel: bool) {
    let mode = mode();
    if mode == OFF || at >= end {
        return;
    }
    // SAFETY: plain data, filled in by the capture.
    let mut context = Aligned(unsafe { std::mem::zeroed() });
    // SAFETY: captures this thread's registers into our aligned context.
    unsafe { RtlCaptureContext(&mut context.0) };
    // SAFETY: captured in this function, which has not returned.
    let (frames, depth) = unsafe { frames_from(&context.0, announcing()) };
    let now = now_ms();
    let mut c = census();
    c.add(C::Announced, 1);
    // `=1`: view blocks the census holds read-only within their guard period are opened too (the guards opened
    // theirs), and kept open while the kernel writes.
    let mut views = views;
    if mode >= ALL {
        let held: Vec<usize> = c.varmed.range(at / PAGE..end.div_ceil(PAGE)).copied().collect();
        for block in held {
            c.varmed.remove(&block);
            if protect(&mut c, block, 1, PAGE_READWRITE) {
                c.grace.insert(block, now + grace_ms());
                views += 1;
            }
        }
    }
    if views > 0
        && let Some(site) = c.site(Key { frames, kind: b'A', class: b'G' }, depth)
    {
        let n = &mut c.sites[site as usize].n;
        n[BLOCKS] += views as u64;
        n[RECORDS] += 1;
        for page in at / PAGE..end.div_ceil(PAGE) {
            c.block(page, b'G').add(site);
        }
    }
    if !kernel || mode < ASKED {
        return;
    }
    // The site is made at the first page the census holds (most announcements fall on memory no reader asked about).
    let mut site: Option<Option<u32>> = None;
    let until = now + grace_ms();
    for page in at / PAGE..end.div_ceil(PAGE) {
        if !c.covered(page) || c.skipped.contains(&page) {
            continue;
        }
        if !c.open.contains(&page) {
            if !protect(&mut c, page, 1, PAGE_READWRITE) {
                c.skipped.insert(page);
                continue;
            }
            c.open.insert(page);
        }
        c.grace.insert(page, until);
        c.graced.insert(page);
        if site.is_none() {
            site = Some(c.site(Key { frames, kind: b'A', class: b'W' }, depth));
        }
        if let Some(Some(site)) = site {
            c.record(page, site);
        }
    }
}

/// A kernel read into title memory `[at, at + len)` was refused (the runtime's `ReadFile`, an access error): counted
/// as the census's (must be 0) if a page there is one it holds read-only, otherwise elsewhere (the view guards).
pub(crate) fn refused(at: usize, len: usize) {
    if mode() < ASKED {
        return;
    }
    let mut c = census();
    let ours = (at / PAGE..at.saturating_add(len).div_ceil(PAGE)).any(|page| {
        c.varmed.contains(&page)
            || (c.covered(page) && !c.open.contains(&page) && !c.skipped.contains(&page) && !c.grace.contains_key(&page))
    });
    if ours {
        c.add(C::Refused, 1);
        if c.n[C::Refused as usize] <= 10 {
            tracing::warn!("write sites census: a kernel read into {at:#x}+{len:#x} was refused at a page the census held read-only (must not happen)");
        }
    } else {
        c.add(C::RefusedElsewhere, 1);
    }
}

/// The title committed `[at, at + len)` (`XMemVirtualAlloc`): what the census held there is new memory now (given
/// up, read-write again where it was armed); with `=1` its whole pages are armed at once if it is write-watched.
pub(crate) fn committed(at: usize, len: usize) {
    let mode = mode();
    if mode < ASKED || len == 0 {
        return;
    }
    let end = at.saturating_add(len);
    let mut c = census();
    let gone = c.forget(at / PAGE, end.div_ceil(PAGE));
    c.add(C::Recommitted, gone);
    let (first, last) = (at.div_ceil(PAGE), end / PAGE);
    if mode < ALL || first >= last || !write_watched(first * PAGE, (last - first) * PAGE) {
        return;
    }
    let before = c.n[C::NotArmable as usize];
    c.arm_fresh(first, last, false);
    let skipped = c.n[C::NotArmable as usize] - before;
    c.add(C::CommitArmed, (last - first) as u64 - skipped.min((last - first) as u64));
}

/// Whether `[at, at + len)` is write-watched memory of one reservation (an asking without a reset).
fn write_watched(at: usize, len: usize) -> bool {
    let mut found = [0usize; 1];
    let (mut count, mut granularity) = (1usize, 0u32);
    // SAFETY: the answer buffer holds one entry.
    unsafe { GetWriteWatch(0, at as *const _, len, found.as_mut_ptr().cast(), &mut count, &mut granularity) == 0 }
}

/// The runtime mapped or unmapped title memory `[at, at + len)`: it is view memory or a hole now, and nothing the
/// census knew of it stands.
pub(crate) fn forget(at: usize, len: usize) {
    if mode() < ASKED || len == 0 {
        return;
    }
    let mut c = census();
    let gone = c.forget(at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    c.add(C::Forgot, gone);
}

/// The runtime reserved `[at, at + len)` for the title with the title's own `protect` (`crate::wc`).
pub(crate) fn reserved(at: usize, len: usize, protect: u32) {
    if mode() == OFF || at == 0 || len == 0 {
        return;
    }
    census().reserved.push((at, len, protect));
}

/// One round of the slicer: the pages we opened are armed again, but those under an announcement's grace.
fn slice() {
    let now = now_ms();
    let mut c = census();
    c.add(C::Slices, 1);
    let ended: Vec<usize> = c.grace.iter().filter(|&(_, &until)| until <= now).map(|(&p, _)| p).collect();
    for page in ended {
        c.grace.remove(&page);
    }
    let open = c.open.first().copied().zip(c.open.last().copied());
    if let Some((first, last)) = open {
        c.arm_open(first, last + 1, now);
    }
    // `=1`, view memory: the blocks written in their guard period are made read-only again (by the census, not the
    // guards, which hold them open): the next write in the period faults into `kernel_fault`. A block read-only
    // already is the guards' again (guarded at an asking) and left to them.
    let blocks: Vec<usize> = std::mem::take(&mut c.vopen).into_iter().collect();
    for block in blocks {
        if c.grace.get(&block).is_some_and(|&until| now < until) {
            c.vopen.insert(block);
            continue;
        }
        if writable_now(block * PAGE) && protect(&mut c, block, 1, PAGE_READONLY) {
            c.varmed.insert(block);
            c.add(C::ViewArmed, 1);
        }
    }
}

/// Starts the slicer's thread once (not in tests: they call [`slice`]).
fn slicer() {
    #[cfg(not(test))]
    {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            let every = std::time::Duration::from_millis(slice_ms());
            let _ = std::thread::Builder::new().name("write sites slicer".into()).spawn(move || {
                loop {
                    std::thread::sleep(every);
                    slice();
                }
            });
        });
    }
}

/// What a snapshot takes of the census under its lock.
struct Taken {
    new_sites: Vec<(u32, Key, u8)>,
    sites: Vec<(u32, [u64; SITE_COUNTS])>,
    blocks: Vec<(usize, Block)>,
    asked: Vec<((usize, usize), Asked)>,
    reserved: Vec<(usize, usize, u32)>,
    sets: Vec<((u8, (u8, bool, [u32; WRITERS])), u64)>,
    n: [u64; COUNTERS],
    held: [usize; 5],
}

fn take() -> Taken {
    let mut c = census();
    let c = &mut *c;
    // The view blocks' guard periods still open are counted with this period (a guard period lasts until the
    // block's next asking, a frame or so: one cut at a snapshot every ten seconds).
    let open: Vec<usize> = c.vwriters.keys().copied().collect();
    for block in open {
        c.close_view(block);
    }
    let new_sites = c
        .sites
        .iter_mut()
        .enumerate()
        .filter(|(_, s)| !s.told)
        .map(|(i, s)| {
            s.told = true;
            (i as u32, s.key, s.depth)
        })
        .collect();
    let sites = c.sites.iter().enumerate().filter(|(_, s)| s.n[RECORDS] > 0).map(|(i, s)| (i as u32, s.n)).collect();
    let covered = c.covered.iter().map(|(&s, &e)| e - s).sum();
    Taken {
        new_sites,
        sites,
        blocks: std::mem::take(&mut c.blocks).into_iter().collect(),
        asked: std::mem::take(&mut c.asked).into_iter().collect(),
        reserved: std::mem::take(&mut c.reserved),
        sets: std::mem::take(&mut c.sets).into_iter().collect(),
        n: c.n,
        held: [covered, c.open.len(), c.skipped.len(), c.writers.len(), c.sites.len()],
    }
}

/// The loaded modules as the profiler names them (`crate::profile`): ours `victory`, the title's images by size
/// (`title`, the others `title-` and their file name's first six letters after `victory-image-`), the others by
/// file name. By base: `(base, end, label)`.
fn modules() -> Vec<(u64, u64, String)> {
    use windows_sys::Win32::Foundation::HMODULE;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
    use windows_sys::Win32::System::ProcessStatus::{K32EnumProcessModules, K32GetModuleInformation, MODULEINFO};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut out = Vec::new();
    // SAFETY: plain queries of our own process with sized buffers.
    unsafe {
        let me = GetCurrentProcess();
        let mut handles: Vec<HMODULE> = vec![null_mut(); 4096];
        let mut bytes = 0;
        if K32EnumProcessModules(me, handles.as_mut_ptr(), (handles.len() * size_of::<HMODULE>()) as u32, &mut bytes) == 0 {
            return out;
        }
        handles.truncate(bytes as usize / size_of::<HMODULE>());
        let exe = GetModuleHandleW(std::ptr::null());
        for handle in handles {
            let mut info = MODULEINFO { lpBaseOfDll: null_mut(), SizeOfImage: 0, EntryPoint: null_mut() };
            if K32GetModuleInformation(me, handle, &mut info, size_of::<MODULEINFO>() as u32) == 0 {
                continue;
            }
            let mut path = [0u16; 520];
            let len = GetModuleFileNameW(handle, path.as_mut_ptr(), path.len() as u32) as usize;
            let path = String::from_utf16_lossy(&path[..len.min(path.len())]);
            let file = path.rsplit(['\\', '/']).next().unwrap_or(&path).to_ascii_lowercase();
            let label = if handle == exe { "victory".to_owned() } else { file };
            let base = handle as u64;
            out.push((base, base + u64::from(info.SizeOfImage), label));
        }
    }
    out.sort_by_key(|m| m.0);
    let largest = out.iter().filter(|m| m.2.starts_with("victory-image-")).map(|m| m.1 - m.0).max();
    for m in out.iter_mut().filter(|m| m.2.starts_with("victory-image-")) {
        m.2 = if Some(m.1 - m.0) == largest {
            "title".to_owned()
        } else {
            let hash = m.2.trim_start_matches("victory-image-").to_owned();
            format!("title-{}", &hash[..hash.len().min(6)])
        };
    }
    out
}

/// `address` as `module+offset@function` (the function's start, from its image's unwind data, where it has some).
fn name(modules: &[(u64, u64, String)], address: u64) -> String {
    if address == 0 {
        return "-".to_owned();
    }
    let at = modules.partition_point(|m| m.0 <= address);
    match at.checked_sub(1).map(|i| &modules[i]).filter(|m| address < m.1) {
        Some((base, _, label)) => match crate::profile::function_start(address) {
            Some(f) if f >= *base && f <= address => format!("{label}+{:#x}@{:#x}", address - base, f - base),
            _ => format!("{label}+{:#x}", address - base),
        },
        None => format!("?{address:#x}"),
    }
}

/// The snapshot file and what was said in it.
struct Out {
    file: Option<std::io::BufWriter<std::fs::File>>,
    failed: bool,
    last: Option<Instant>,
    started: Option<Instant>,
    frames: f64,
    modules: (usize, u64),
}

static OUT: Mutex<Out> =
    Mutex::new(Out { file: None, failed: false, last: None, started: None, frames: 0.0, modules: (0, 0) });

/// With the frame-rate lines (`frames` since the last): every [`EVERY_S`] seconds a snapshot ([`snapshot`]).
pub(crate) fn line(frames: f64) {
    if mode() == OFF {
        return;
    }
    let mut out = OUT.lock().unwrap_or_else(|e| e.into_inner());
    out.frames += frames;
    let now = Instant::now();
    let started = *out.started.get_or_insert(now);
    let last = out.last;
    match last {
        Some(last) if now.duration_since(last).as_secs() < EVERY_S => {}
        Some(_) => {
            out.last = Some(now);
            snapshot(&mut out, now.duration_since(started).as_secs_f64());
        }
        None => out.last = Some(now),
    }
}

/// Appends a snapshot: `T` seconds since the first frame-rate line and frames since; `M` modules (when they
/// change); `R` reservations made since; `S` sites new since (id, kind, class, depth, addresses, names); `P` every
/// site's counts so far ([`Site::n`]); `I` the period's writer sets (kind, count, past three, ids, how many pages'
/// intervals or blocks' guard periods had it); `B` blocks written in the period with their writers; `A` ranges asked
/// in the period; `C` the counts so far ([`NAMES`]). And a line in the log, with the must-be-0 counts.
fn snapshot(out: &mut Out, secs: f64) {
    if out.failed {
        return;
    }
    if out.file.is_none() {
        let path = out_path();
        match std::fs::OpenOptions::new().create(true).append(true).open(&path) {
            Ok(file) => out.file = Some(std::io::BufWriter::with_capacity(1 << 20, file)),
            Err(error) => {
                tracing::warn!("write sites census: cannot open {path}: {error}; no snapshots");
                out.failed = true;
                return;
            }
        }
    }
    let t = take();
    let modules = modules();
    let signature = (modules.len(), modules.iter().fold(0u64, |a, m| a.wrapping_mul(31).wrapping_add(m.0 ^ m.1)));
    let mut text = String::with_capacity(1 << 20);
    use std::fmt::Write as _;
    let _ = writeln!(text, "T\t{secs:.1}\t{:.0}\t{}", out.frames, ["off", "views", "asked", "1"][mode() as usize]);
    if signature != out.modules {
        out.modules = signature;
        for (base, end, label) in &modules {
            let _ = writeln!(text, "M\t{base:#x}\t{end:#x}\t{label}");
        }
    }
    for (at, len, protect) in &t.reserved {
        let _ = writeln!(text, "R\t{at:#x}\t{len:#x}\t{protect:#x}");
    }
    for (id, key, depth) in &t.new_sites {
        let addresses: Vec<String> = key.frames[..usize::from(*depth)].iter().map(|a| format!("{a:#x}")).collect();
        let names: Vec<String> = key.frames[..usize::from(*depth)].iter().map(|&a| name(&modules, a)).collect();
        let _ = writeln!(
            text,
            "S\t{id}\t{}\t{}\t{depth}\t{}\t{}",
            key.kind as char,
            key.class as char,
            addresses.join(","),
            names.join(";")
        );
    }
    for (id, n) in &t.sites {
        let _ = writeln!(text, "P\t{id}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}", n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7]);
    }
    for ((kind, (n, more, sites)), count) in &t.sets {
        let ids: Vec<String> = sites[..usize::from(*n)].iter().map(|s| s.to_string()).collect();
        let _ = writeln!(text, "I\t{}\t{n}\t{}\t{}\t{count}", *kind as char, u8::from(*more), ids.join(","));
    }
    let list = |b: &Block| b.sites[..usize::from(b.n)].iter().map(|s| s.to_string()).collect::<Vec<_>>().join(",");
    for (page, b) in &t.blocks {
        let _ = writeln!(text, "B\t{page:#x}\t{}\t{}\t{}\t{}", b.class as char, list(b), u8::from(b.many), u8::from(b.unnamed));
    }
    for ((first, pages), a) in &t.asked {
        let _ = writeln!(
            text,
            "A\t{first:#x}\t{pages}\t{}\t{}\t{}\t{}\t{}\t{}",
            a.askings,
            a.us,
            a.found,
            list(&a.writers),
            u8::from(a.writers.many),
            u8::from(a.writers.unnamed)
        );
    }
    for (name, value) in NAMES.iter().zip(t.n) {
        let _ = writeln!(text, "C\t{name}\t{value}");
    }
    let wrote = out.file.as_mut().is_some_and(|f| f.write_all(text.as_bytes()).and_then(|()| f.flush()).is_ok());
    if !wrote {
        tracing::warn!("write sites census: the snapshot could not be written; no more");
        out.failed = true;
    }
    let n = |c: C| t.n[c as usize];
    let pct = |a: u64, b: u64| if b == 0 { 0.0 } else { 100.0 * a as f64 / b as f64 };
    tracing::info!(
        "write sites census at {secs:.0} s ({} sites; {} snapshot bytes): write-watched pages found written {} ({} MB \
         of 4 KiB pages), named {} ({:.1} %); not named: window {}, not armable {}, under grace {}, raced {}; first \
         askings {}; faults {} write-watched, {} on view blocks; announcements {}; arming {} calls {:.0} ms, faults \
         {:.0} ms; held: {} pages covered, {} open, {} skipped; MUST BE 0: lost {}, dropped {}, refused {} (refused \
         elsewhere {})",
        t.held[4],
        text.len(),
        n(C::Found),
        n(C::FoundPieces) * 4096 / (1 << 20),
        n(C::Named),
        pct(n(C::Named), n(C::Found)),
        n(C::Window),
        n(C::Skipped),
        n(C::Grace),
        n(C::Raced),
        n(C::First),
        n(C::FaultsW),
        n(C::FaultsG),
        n(C::Announced),
        n(C::ArmCalls),
        n(C::ArmNs) as f64 / 1e6,
        n(C::FaultNs) as f64 / 1e6,
        t.held[0],
        t.held[1],
        t.held[2],
        n(C::Lost),
        n(C::Dropped),
        n(C::Refused),
        n(C::RefusedElsewhere),
    );
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        GetWriteWatch, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE,
        VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery,
    };

    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    /// Writes a byte at `at` from a function of its own, with a frame of its own (its address names the writer).
    /// A plain store: the write is this function's own instruction (`write_volatile` is a call in a test build).
    #[inline(never)]
    pub(crate) fn writer_a(at: usize) {
        let mut room = [0u8; 64];
        std::hint::black_box(&mut room);
        // SAFETY: the caller's committed memory.
        unsafe { *(at as *mut u8) = 0xa };
        std::hint::black_box(&room);
    }

    #[inline(never)]
    pub(crate) fn writer_b(at: usize) {
        let mut room = [0u8; 64];
        std::hint::black_box(&mut room);
        // SAFETY: the caller's committed memory.
        unsafe { *(at as *mut u8) = 0xb };
        std::hint::black_box(&room);
    }

    /// The counts so far.
    fn counts() -> [u64; COUNTERS] {
        census().n
    }

    fn delta(after: &[u64; COUNTERS], before: &[u64; COUNTERS], c: C) -> u64 {
        after[c as usize] - before[c as usize]
    }

    /// The counts of the sites of `class` whose first frame is in the function `f` (summed).
    pub(crate) fn of_writer(f: usize, class: u8) -> [u64; SITE_COUNTS] {
        let start = crate::profile::function_start(body(f) as u64).expect("the writer has unwind data");
        let c = census();
        let mut sum = [0u64; SITE_COUNTS];
        for s in c.sites.iter().filter(|s| s.key.class == class && s.depth >= 1) {
            if crate::profile::function_start(s.key.frames[0]) == Some(start) {
                for (a, b) in sum.iter_mut().zip(s.n) {
                    *a += b;
                }
            }
        }
        sum
    }

    /// View blocks the writer in `f` opened, and the handler's nanoseconds for them.
    pub(crate) fn view_blocks_of(f: usize) -> (u64, u64) {
        let n = of_writer(f, b'G');
        (n[BLOCKS], n[HANDLER_NS])
    }

    /// Faults of the writer in `f` as a later writer of a view block's guard period (`=1`).
    pub(crate) fn view_later_of(f: usize) -> u64 {
        of_writer(f, b'G')[LATER]
    }

    /// The periods of kind `kind` counted so far with exactly the writers in the functions `fs` (none: a period no
    /// record names), and the view slicer's round ([`slice`]).
    pub(crate) fn periods_with(kind: u8, fs: &[usize]) -> u64 {
        let starts: Vec<Option<u64>> = fs.iter().map(|&f| crate::profile::function_start(body(f) as u64)).collect();
        let c = census();
        c.sets
            .iter()
            .filter(|((k, (n, more, ids)), _)| {
                *k == kind
                    && !more
                    && usize::from(*n) == starts.len()
                    && ids[..usize::from(*n)].iter().all(|&id| {
                        starts.contains(&crate::profile::function_start(c.sites[id as usize].key.frames[0]))
                    })
            })
            .map(|(_, &count)| count)
            .sum()
    }

    pub(crate) fn slice_now() {
        slice();
    }

    /// The view guard periods still open are counted now, as a snapshot would.
    pub(crate) fn close_views() {
        let mut c = census();
        let open: Vec<usize> = c.vwriters.keys().copied().collect();
        for block in open {
            c.close_view(block);
        }
    }

    /// The deepest stack recorded for a writer in `f`: whether its second frame is in the caller `g`.
    pub(crate) fn called_from(f: usize, g: usize, class: u8) -> bool {
        let (f, g) = (crate::profile::function_start(body(f) as u64), crate::profile::function_start(body(g) as u64));
        let c = census();
        c.sites.iter().filter(|s| s.key.class == class && s.depth >= 2).any(|s| {
            crate::profile::function_start(s.key.frames[0]) == f && crate::profile::function_start(s.key.frames[1]) == g
        })
    }

    fn protection(at: usize) -> u32 {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        info.Protect
    }

    /// The 4 KiB pages of `[at, at + len)` the kernel holds as written, without a reset.
    fn dirty(at: usize, len: usize) -> Vec<usize> {
        let mut found = vec![0usize; len / 4096];
        let (mut count, mut granularity) = (found.len(), 0u32);
        // SAFETY: the answer buffer holds `count` entries.
        let ok = unsafe { GetWriteWatch(0, at as *const _, len, found.as_mut_ptr().cast(), &mut count, &mut granularity) } == 0;
        assert!(ok, "write-watched");
        found.truncate(count);
        found
    }

    struct Watched(usize, usize);

    impl Watched {
        fn new(pages: usize) -> Watched {
            // SAFETY: a fresh write-watched allocation, freed when dropped.
            let p = unsafe {
                VirtualAlloc(std::ptr::null(), pages * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
            } as usize;
            assert_ne!(p, 0);
            Watched(p, pages * PAGE)
        }
    }

    impl Drop for Watched {
        fn drop(&mut self) {
            forget(self.0, self.1);
            // SAFETY: our allocation.
            unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
            TEST.set(None);
        }
    }

    /// An asking of the whole range, as a reader's refresh makes one (`crate::watch::asking`).
    fn ask(m: &Watched) -> u64 {
        crate::watch::asking(m.0, m.0 + m.1, false).expect("watched")
    }

    #[test]
    fn a_write_to_an_armed_page_is_named_by_its_writer_and_seen_by_the_kernel_as_ever() {
        TEST.set(Some(ASKED));
        let m = Watched::new(4);
        let before = counts();
        // Written before the census watched the range: found at the first asking, named by nobody.
        writer_b(m.0 + 3 * PAGE);
        ask(&m);
        let after = counts();
        assert_eq!(delta(&after, &before, C::First), 1, "the page written before the first asking");
        assert_eq!(protection(m.0 + PAGE), PAGE_READONLY, "armed after the first asking");
        assert!(dirty(m.0, m.1).is_empty(), "arming sets no write-watch bit");
        let (a, b) = (of_writer(writer_a as fn(usize) as usize, b'W'), of_writer(writer_b as fn(usize) as usize, b'W'));
        writer_a(m.0 + PAGE + 8);
        assert_eq!(protection(m.0 + PAGE), PAGE_READWRITE, "opened by the fault");
        assert_eq!(protection(m.0 + 2 * PAGE), PAGE_READONLY, "the other pages stay armed");
        // SAFETY: committed memory of ours.
        assert_eq!(unsafe { ((m.0 + PAGE + 8) as *const u8).read_volatile() }, 0xa, "the write was retried and landed");
        assert_eq!(dirty(m.0, m.1), [m.0 + PAGE], "the kernel saw the write as ever");
        let asking = ask(&m);
        assert_eq!(crate::watch::last_write(m.0 / PAGE + 1), asking, "the journal found the page written");
        let done = counts();
        assert_eq!(delta(&done, &after, C::Found), 1);
        assert_eq!(delta(&done, &after, C::Named), 1);
        assert_eq!(delta(&done, &after, C::Raced) + delta(&done, &after, C::Lost) + delta(&done, &after, C::Window), 0);
        let a2 = of_writer(writer_a as fn(usize) as usize, b'W');
        assert_eq!([a2[FIRST_PAGES] - a[FIRST_PAGES], a2[FIRST_PIECES] - a[FIRST_PIECES], a2[ANY_PAGES] - a[ANY_PAGES]], [1, 1, 1]);
        assert_eq!(of_writer(writer_b as fn(usize) as usize, b'W')[ANY_PAGES], b[ANY_PAGES], "the early write is not named");
        assert!(
            called_from(writer_a as fn(usize) as usize, a_write_to_an_armed_page_is_named_by_its_writer_and_seen_by_the_kernel_as_ever as fn() as usize, b'W'),
            "the walk found the writer's caller"
        );
        assert_eq!(protection(m.0 + PAGE), PAGE_READONLY, "armed again by the asking");
        assert_eq!(delta(&counts(), &before, C::Dropped), 0);
    }

    #[test]
    fn the_slicer_arms_opened_pages_again_and_a_page_keeps_its_writers_in_order() {
        TEST.set(Some(ASKED));
        let m = Watched::new(2);
        ask(&m);
        let (a, b) = (of_writer(writer_a as fn(usize) as usize, b'W'), of_writer(writer_b as fn(usize) as usize, b'W'));
        let before = counts();
        writer_a(m.0 + 16);
        writer_a(m.0 + 32);
        slice();
        assert_eq!(protection(m.0), PAGE_READONLY, "armed again by the slicer");
        writer_b(m.0 + 48);
        slice();
        writer_a(m.0 + 64);
        ask(&m);
        let after = counts();
        let (a2, b2) = (of_writer(writer_a as fn(usize) as usize, b'W'), of_writer(writer_b as fn(usize) as usize, b'W'));
        assert_eq!(delta(&after, &before, C::Named), 1, "one page found, named");
        assert_eq!(delta(&after, &before, C::Again), 1, "the first writer again after the second slice");
        assert_eq!([a2[FIRST_PAGES] - a[FIRST_PAGES], a2[ANY_PAGES] - a[ANY_PAGES]], [1, 1]);
        assert_eq!([b2[FIRST_PAGES] - b[FIRST_PAGES], b2[ANY_PAGES] - b[ANY_PAGES]], [0, 1]);
        // The page's interval is counted with both its writers: a list holding one of them would not spare it.
        let both = [writer_a as fn(usize) as usize, writer_b as fn(usize) as usize];
        assert!(periods_with(b'W', &both) >= 1);
    }

    #[test]
    fn a_page_written_behind_the_census_is_counted_raced_and_none_is_lost() {
        TEST.set(Some(ASKED));
        let m = Watched::new(2);
        // The first asking arms the range; until the second its pages are in the window after the first.
        ask(&m);
        ask(&m);
        let before = counts();
        let mut old = 0;
        // SAFETY: our committed page, made writable behind the census's back.
        unsafe { VirtualProtect((m.0 + PAGE) as *const _, PAGE, PAGE_READWRITE, &mut old) };
        // SAFETY: committed memory of ours.
        unsafe { ((m.0 + PAGE + 8) as *mut u8).write_volatile(1) };
        ask(&m);
        let after = counts();
        assert_eq!(delta(&after, &before, C::Raced), 1);
        assert_eq!(delta(&after, &before, C::Lost), 0);
        assert_eq!(delta(&after, &before, C::Named), 0);
    }

    #[test]
    fn an_announced_kernel_read_lands_on_an_armed_page_and_is_named() {
        use std::io::{Read, Seek, Write};
        TEST.set(Some(ASKED));
        let m = Watched::new(2);
        ask(&m);
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        let read = |file: &mut std::fs::File| {
            file.rewind().unwrap();
            // SAFETY: 13 bytes of our committed memory, nothing else refers to them.
            let into = unsafe { std::slice::from_raw_parts_mut((m.0 + PAGE + 100) as *mut u8, 13) };
            file.read(into).is_ok_and(|n| n == 13)
        };
        let before = counts();
        assert!(!read(&mut file), "the kernel does not fault into our handler: an armed page refuses its write");
        crate::watch::write_refused(m.0 + PAGE + 100, 13);
        assert_eq!(delta(&counts(), &before, C::Refused), 1, "counted as the census's");
        crate::watch::writing(m.0 + PAGE + 100, 13);
        assert!(read(&mut file), "opened by the announcement");
        // SAFETY: the bytes just read.
        assert_eq!(unsafe { std::slice::from_raw_parts((m.0 + PAGE + 100) as *const u8, 13) }, b"from the disk");
        // Under the announcement's grace the slicer leaves the page open.
        slice();
        assert_eq!(protection(m.0 + PAGE), PAGE_READWRITE);
        ask(&m);
        let after = counts();
        assert_eq!(delta(&after, &before, C::Named), 1, "named by the announcement");
        assert_eq!(delta(&after, &before, C::Announced), 1);
        let c = census();
        let named = c.sites.iter().any(|s| s.key.kind == b'A' && s.key.class == b'W' && s.n[FIRST_PAGES] > 0);
        drop(c);
        assert!(named, "an announced site was the page's first writer");
    }

    #[test]
    fn a_commit_gives_armed_pages_back_and_with_all_arms_new_memory_at_once() {
        TEST.set(Some(ALL));
        let m = Watched::new(2);
        ask(&m);
        assert_eq!(protection(m.0), PAGE_READONLY);
        let before = counts();
        crate::watch::title_memory_committed(m.0, m.1);
        let after = counts();
        assert_eq!(delta(&after, &before, C::Recommitted), 2, "both pages given up");
        assert_eq!(delta(&after, &before, C::CommitArmed), 2, "and armed again at once (=1)");
        assert_eq!(protection(m.0), PAGE_READONLY);
        let a = of_writer(writer_a as fn(usize) as usize, b'W');
        writer_a(m.0 + 8);
        ask(&m);
        let done = counts();
        assert_eq!(delta(&done, &after, C::First), 0, "the committed range counts as watched from its commit");
        assert_eq!(of_writer(writer_a as fn(usize) as usize, b'W')[FIRST_PAGES] - a[FIRST_PAGES], 1, "the first fill is named");
        // `=asked`: a commit gives the pages back and arms nothing.
        TEST.set(Some(ASKED));
        crate::watch::title_memory_committed(m.0, m.1);
        assert_eq!(protection(m.0), PAGE_READWRITE);
        TEST.set(Some(ALL));
    }

    #[test]
    fn off_the_census_changes_nothing() {
        TEST.set(Some(OFF));
        let m = Watched::new(2);
        ask(&m);
        assert_eq!(protection(m.0), PAGE_READWRITE, "nothing armed");
        writer_a(m.0 + 8);
        ask(&m);
        assert!(!census().covered(m.0 / PAGE));
    }
}
