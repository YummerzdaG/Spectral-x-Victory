//! Diagnostics: where the CPU structure builder's bottom-level inputs come
//! from (`VICTORY_BVH_TRACE`; off unless set; diagnostics builds only).
//!
//! The question (11-26, from an outside build's notes): is the geometry a
//! bottom level is built from made by the title's shaders on the card?
//! The builder reads title memory when the list is submitted
//! (`crate::bvh_build`): before the card runs the list's dispatches, and
//! before what shaders wrote is copied back after the submission
//! (`Shadow::card_merge_relay`). Bytes made on the card would then be read
//! stale. And does a send-up of title memory (`card_dirty`) put the CPU's
//! side over what the card wrote there?
//!
//! For every bottom level the builder reads (counted, a line every 10 s):
//! its input ranges (positions with the packed prefix, indices, the
//! transform), whether dispatches ever declared shader writes over them
//! (`Shadow::gpu_writes`, with the dispatch's program), and whether such
//! writes were still pending (declared, not yet copied back:
//! `Shadow::writes_pending_at`) when the builder read them.
//!
//! `VICTORY_BVH_TRACE=N` (1 if not a number) also follows N bottom levels
//! in detail: the first ones whose inputs shaders wrote or, with none by
//! 150 s, the first of 64 triangles or more. Logged: its inputs, what the
//! builder made of them and the declarations over them, then for 20 s
//! every declaration at submission (its number), send-up (its number),
//! merge of fetched card bytes (bytes written into title memory) and
//! later build over them, and a re-read of the inputs 0.5, 2 and 10 s
//! after the first build: changed since the builder read them or not.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};
use std::time::Instant;

use victory_formats::xdxr::Triangle;

use crate::shadow::Shadow;

/// Declared ranges longer than this are kept in a list of their own (few:
/// views of whole heaps).
const SMALL: usize = 1 << 20;
/// How long a followed bottom level is followed.
const FOLLOW_MS: u64 = 20_000;
/// Re-reads of a followed bottom level's inputs, after its first build.
const REREADS: [u64; 3] = [500, 2_000, 10_000];
/// Event lines per followed bottom level at most.
const EVENTS: u32 = 96;
/// With no bottom level read from shader-written memory by then, the
/// first of [`FALLBACK_TRIANGLES`] or more is followed.
const FALLBACK_MS: u64 = 150_000;
const FALLBACK_TRIANGLES: usize = 64;
/// Declarations kept per input range in a line.
const SHOWN: usize = 4;

const BOTTOMS: usize = 0;
const RANGES: usize = 1;
const WRITTEN: usize = 2;
const PENDING: usize = 3;
const LEVELS_WRITTEN: usize = 4;
const LEVELS_PENDING: usize = 5;
const DECLS: usize = 6;
const SENDS: usize = 7;
const MERGES: usize = 8;
const MERGES_SAME: usize = 9;

const NAMES: [&str; 10] = [
    "bottom levels read",
    "input ranges",
    "ranges shaders declared writes over",
    "ranges with writes pending at the read",
    "levels with a shader-written input",
    "levels with a pending input",
    "declarations",
    "send-ups over followed inputs",
    "merges writing followed inputs",
    "fetched pieces over followed inputs that changed nothing",
];

fn setting() -> Option<usize> {
    static N: OnceLock<Option<usize>> = OnceLock::new();
    *N.get_or_init(|| match std::env::var("VICTORY_BVH_TRACE").as_deref().map(str::trim) {
        Err(_) | Ok("") | Ok("0") => None,
        Ok(v) => Some(v.parse::<usize>().unwrap_or(1).max(1)),
    })
}

/// Whether the trace is on.
pub(crate) fn on() -> bool {
    setting().is_some()
}

fn ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

thread_local! {
    /// The program of the dispatch whose views are being bound.
    static PROGRAM: RefCell<Option<Arc<str>>> = const { RefCell::new(None) };
}

/// Names the program whose views are bound (`DrawState::bind`) while it
/// lives; a draw is named by none.
pub(crate) struct Binding;

impl Binding {
    pub(crate) fn new(program: Option<&str>) -> Option<Binding> {
        if !on() {
            return None;
        }
        let program = program.map(|n| Arc::<str>::from(n.char_indices().nth(100).map_or(n, |(i, _)| &n[..i])));
        PROGRAM.with(|p| *p.borrow_mut() = program);
        Some(Binding)
    }
}

impl Drop for Binding {
    fn drop(&mut self) {
        PROGRAM.with(|p| *p.borrow_mut() = None);
    }
}

/// A range dispatches declared they may write.
struct Decl {
    end: usize,
    shadow: Weak<Shadow>,
    id: u64,
    /// The copy's start and length, and whether it is in the card's memory.
    copy: (u64, u64, bool),
    program: Option<Arc<str>>,
    /// (ms, frame) of the first and of the last declaration.
    first: (u64, u64),
    last: (u64, u64),
    count: u64,
}

impl Decl {
    fn new(shadow: &Arc<Shadow>, end: usize, program: Option<Arc<str>>, now: (u64, u64)) -> Decl {
        let (start, len) = shadow.span();
        Decl {
            end,
            shadow: Arc::downgrade(shadow),
            id: shadow.id(),
            copy: (start, len, shadow.carded()),
            program,
            first: now,
            last: now,
            count: 0,
        }
    }

    fn describe(&self, start: usize) -> String {
        format!(
            "copy {} {:#x}+{:#x}{}, declared {start:#x}..{:#x} by {} {}x, frames {}..{} ({}..{} ms)",
            self.id,
            self.copy.0,
            self.copy.1,
            if self.copy.2 { " (card)" } else { "" },
            self.end,
            self.program.as_deref().unwrap_or("a draw"),
            self.count,
            self.first.1,
            self.last.1,
            self.first.0,
            self.last.0,
        )
    }
}

/// A bottom level followed in detail.
struct Followed {
    dest: u64,
    /// Title ranges `[from, to)` and what each is: v positions, i indices,
    /// t transform.
    ranges: Vec<(usize, usize, char)>,
    at: u64,
    hash: u64,
    rereads: usize,
    events: u32,
    builds: u32,
}

#[derive(Default)]
struct State {
    small: BTreeMap<(usize, u64), Decl>,
    big: BTreeMap<(usize, u64), Decl>,
    followed: Vec<Followed>,
    n: [u64; 10],
    next_line: u64,
    next_tick: u64,
    next_prune: u64,
}

impl State {
    /// Lines for an event over `[from, to)` of the followed inputs, counted
    /// in `n[count]`; a quiet one is only counted.
    fn event(&mut self, from: usize, to: usize, now: u64, count: Option<usize>, quiet: bool, what: impl Fn() -> String) -> Vec<String> {
        let mut lines = Vec::new();
        for f in &mut self.followed {
            if now.saturating_sub(f.at) > FOLLOW_MS || !f.ranges.iter().any(|&(a, e, _)| a < to && from < e) {
                continue;
            }
            if let Some(c) = count {
                self.n[c] += 1;
            }
            if !quiet && f.events < EVENTS {
                f.events += 1;
                lines.push(format!("bvh trace {:#x}: +{} ms, frame {}: {}", f.dest, now.saturating_sub(f.at), crate::frame::current(), what()));
            }
        }
        lines
    }

    /// The re-reads that are due, the summary line every 10 s, and the
    /// declarations of released copies let go once a minute.
    fn tick(&mut self, now: u64) -> Vec<String> {
        let mut lines = Vec::new();
        if now < self.next_tick {
            return lines;
        }
        self.next_tick = now + 100;
        for f in &mut self.followed {
            while f.rereads < REREADS.len() && now >= f.at + REREADS[f.rereads] {
                f.rereads += 1;
                let (hash, mapped) = hash_of(&f.ranges);
                lines.push(format!(
                    "bvh trace {:#x}: re-read +{} ms, frame {}: inputs {} since the builder read them{}",
                    f.dest,
                    now.saturating_sub(f.at),
                    crate::frame::current(),
                    if hash == f.hash { "unchanged" } else { "CHANGED" },
                    if mapped { "" } else { " (not all mapped)" },
                ));
            }
        }
        if now >= self.next_line {
            self.next_line = now + 10_000;
            let counts: Vec<String> = NAMES.iter().zip(self.n).map(|(name, n)| format!("{name} {n}")).collect();
            lines.push(format!(
                "bvh trace: {}; declared ranges kept {} + {} long",
                counts.join(", "),
                self.small.len(),
                self.big.len()
            ));
        }
        if now >= self.next_prune {
            self.next_prune = now + 60_000;
            self.small.retain(|_, d| d.shadow.strong_count() > 0);
            self.big.retain(|_, d| d.shadow.strong_count() > 0);
        }
        lines
    }
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn lock() -> MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn log(lines: Vec<String>) {
    for line in lines {
        tracing::info!(target: "bvh_trace", "{line}");
    }
}

/// A hash of the title bytes of `ranges`, and whether all were mapped.
fn hash_of(ranges: &[(usize, usize, char)]) -> (u64, bool) {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut mapped = true;
    for &(from, to, _) in ranges {
        let mut b = vec![0u8; to - from];
        mapped &= crate::host::read_into(from as *const u8, &mut b);
        for chunk in b.chunks(8) {
            let mut w = [0u8; 8];
            w[..chunk.len()].copy_from_slice(chunk);
            h = (h ^ u64::from_le_bytes(w)).wrapping_mul(0x100_0000_01b3);
        }
    }
    (h, mapped)
}

/// What the builder made of a bottom level's inputs.
fn shape(tris: &[Triangle]) -> String {
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    let (mut inactive, mut flat, mut origin) = (0usize, 0usize, 0usize);
    for t in tris {
        if t.v.iter().flatten().any(|c| !c.is_finite()) {
            inactive += 1;
            continue;
        }
        for p in &t.v {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        if t.v.iter().all(|p| *p == [0.0; 3]) {
            origin += 1;
        }
        let [a, b, c] = t.v;
        let (e, f) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
        if e[1] * f[2] == e[2] * f[1] && e[2] * f[0] == e[0] * f[2] && e[0] * f[1] == e[1] * f[0] {
            flat += 1;
        }
    }
    format!("{} triangles ({inactive} inactive, {flat} flat, {origin} at the origin), box {lo:?}..{hi:?}", tris.len())
}

/// Record time (`Shadow::gpu_writes`): shaders of a list may write
/// `[address, address + len)` of `shadow`.
pub(crate) fn declaring(shadow: &Arc<Shadow>, address: usize, len: usize) {
    if len == 0 {
        return;
    }
    let program = PROGRAM.with(|p| p.borrow().clone());
    let now = (ms(), crate::frame::current());
    let (key, end) = ((address, shadow.id()), address + len);
    let lines = {
        let mut g = lock();
        let s = g.get_or_insert_with(State::default);
        s.n[DECLS] += 1;
        let map = if len > SMALL { &mut s.big } else { &mut s.small };
        let d = map.entry(key).or_insert_with(|| Decl::new(shadow, end, program.clone(), now));
        d.end = d.end.max(end);
        d.last = now;
        d.count += 1;
        if program.is_some() {
            d.program = program;
        }
        s.tick(now.0)
    };
    log(lines);
}

/// Submission time (`Shadow::writing`): a list of the submission numbered
/// `sub` declared `[address, address + len)` of copy `id` shader-written.
pub(crate) fn submitted(id: u64, address: usize, len: usize, sub: u64) {
    let now = ms();
    let lines = {
        let mut g = lock();
        let Some(s) = g.as_mut() else { return };
        if s.followed.is_empty() {
            return;
        }
        let key = (address, id);
        let program = s
            .small
            .get(&key)
            .or_else(|| s.big.get(&key))
            .and_then(|d| d.program.clone());
        s.event(address, address + len, now, None, false, || {
            format!(
                "declared shader-written in submission {sub}: copy {id} {address:#x}..{:#x} by {}",
                address + len,
                program.as_deref().unwrap_or("a draw")
            )
        })
    };
    log(lines);
}

/// A send-up numbered `sent_as` (`crate::shadow::card_dirty`) takes these
/// changed ranges (offsets in the copy) of the CPU's side to the card.
pub(crate) fn sent(shadow: &Shadow, ranges: &[(usize, usize)], sent_as: u64) {
    let now = ms();
    let (start, id) = (shadow.span().0 as usize, shadow.id());
    let lines = {
        let mut g = lock();
        let Some(s) = g.as_mut() else { return };
        if s.followed.is_empty() {
            return;
        }
        let mut lines = Vec::new();
        for &(a, b) in ranges {
            let (from, to) = (start + a, start + b);
            lines.extend(s.event(from, to, now, Some(SENDS), false, || {
                format!("sent up in send {sent_as}: copy {id} {from:#x}..{to:#x} ({} bytes of the CPU's side)", to - from)
            }));
        }
        lines
    };
    log(lines);
}

/// What shaders wrote came back: `fetched` bytes at offset `at` of the
/// copy, of which `written` went into title memory (a fetch sent after
/// send `after`, 0 if not numbered).
pub(crate) fn merged(shadow: &Shadow, at: usize, fetched: usize, written: usize, after: u64) {
    let now = ms();
    let (start, id) = (shadow.span().0 as usize, shadow.id());
    let (from, to) = (start + at, start + at + fetched);
    let lines = {
        let mut g = lock();
        let Some(s) = g.as_mut() else { return };
        if s.followed.is_empty() {
            return;
        }
        let count = if written > 0 { MERGES } else { MERGES_SAME };
        s.event(from, to, now, Some(count), written == 0, || {
            format!("fetched back after send {after}: copy {id} {from:#x}..{to:#x}, {written} of {fetched} bytes written into title memory")
        })
    };
    log(lines);
}

/// The builder read a bottom level's inputs (`ranges`: title `[from, to)`
/// and kind) and made `tris` of them, for the structure at `dest`.
pub(crate) fn bottom(dest: u64, flags: u32, ranges: &[(usize, usize, char)], tris: &[Triangle]) {
    let now = ms();
    let frame = crate::frame::current();
    // The declarations over each range; the copies are asked outside the
    // lock (their own locks).
    let over: Vec<Vec<(Weak<Shadow>, String)>> = {
        let mut g = lock();
        let s = g.get_or_insert_with(State::default);
        ranges
            .iter()
            .map(|&(from, to, _)| {
                let mut v: Vec<(usize, &Decl)> = s
                    .small
                    .range((from.saturating_sub(SMALL), 0)..(to, 0))
                    .filter(|(_, d)| d.end > from)
                    .map(|(k, d)| (k.0, d))
                    .chain(s.big.range(..(to, 0)).filter(|(_, d)| d.end > from).map(|(k, d)| (k.0, d)))
                    .collect();
                v.sort_by_key(|(_, d)| std::cmp::Reverse(d.last.0));
                v.iter().map(|&(start, d)| (d.shadow.clone(), d.describe(start))).collect()
            })
            .collect()
    };
    let (mut written, mut pending) = (0u64, 0u64);
    let mut detail = Vec::new();
    for (&(from, to, kind), v) in ranges.iter().zip(&over) {
        if v.is_empty() {
            continue;
        }
        written += 1;
        let busy = v.iter().any(|(w, _)| w.upgrade().is_some_and(|sh| sh.writes_pending_at(from, to - from)));
        pending += u64::from(busy);
        let shown: Vec<&str> = v.iter().take(SHOWN).map(|(_, t)| t.as_str()).collect();
        detail.push(format!(
            "{kind} {from:#x}..{to:#x}: writes pending at the read {busy}; {} declaration(s), latest first: {}",
            v.len(),
            shown.join(" / ")
        ));
    }
    let candidate = written > 0 || (now >= FALLBACK_MS && tris.len() >= FALLBACK_TRIANGLES);
    let hash = candidate.then(|| hash_of(ranges).0);
    let lines = {
        let mut g = lock();
        let s = g.get_or_insert_with(State::default);
        s.n[BOTTOMS] += 1;
        s.n[RANGES] += ranges.len() as u64;
        s.n[WRITTEN] += written;
        s.n[PENDING] += pending;
        s.n[LEVELS_WRITTEN] += u64::from(written > 0);
        s.n[LEVELS_PENDING] += u64::from(pending > 0);
        let mut lines = Vec::new();
        let none_written = s.n[LEVELS_WRITTEN] == 0;
        if let Some(f) = s.followed.iter_mut().find(|f| f.dest == dest) {
            f.builds += 1;
            if f.events < EVENTS && now.saturating_sub(f.at) <= FOLLOW_MS {
                f.events += 1;
                let (h, _) = hash_of(ranges);
                lines.push(format!(
                    "bvh trace {dest:#x}: +{} ms, frame {frame}: built again (build {}, flags {flags:#x}), inputs {} since the first build; {}; {}",
                    now.saturating_sub(f.at),
                    f.builds,
                    if h == f.hash { "the same" } else { "CHANGED" },
                    shape(tris),
                    if detail.is_empty() { "no input shader-written".to_owned() } else { detail.join(" | ") }
                ));
            }
        } else if let Some(hash) = hash
            && s.followed.len() < setting().unwrap_or(0)
            && (written > 0 || none_written)
        {
            s.followed.push(Followed { dest, ranges: ranges.to_vec(), at: now, hash, rereads: 0, events: 0, builds: 1 });
            let inputs: Vec<String> = ranges.iter().map(|&(a, e, k)| format!("{k} {a:#x}..{e:#x}")).collect();
            lines.push(format!(
                "bvh trace {dest:#x}: FOLLOWED from here ({}; frame {frame}, {now} ms, flags {flags:#x}): {}; inputs {}",
                if written > 0 { "an input shaders declared writes over" } else { "no shader-written input by 150 s: the first big one" },
                shape(tris),
                inputs.join(", ")
            ));
            for d in &detail {
                lines.push(format!("bvh trace {dest:#x}:   {d}"));
            }
        }
        lines.extend(s.tick(now));
        lines
    };
    log(lines);
}
