//! Where the title's threads run, and ours beside them (`VICTORY_TITLE_MASKS`).
//!
//! The title pins its own threads as on the console: one helper of its
//! (`title+0x1ad0fd0` in this build) creates each thread suspended, sets its
//! priority and its processors (`SetThreadGroupAffinity`) and resumes it.
//! Its five recording workers ("Subrender:00" to ":04", `title+0x43c4140`)
//! ask for mask 0x1F00, logical processors 8-12: where logical processors
//! come in pairs, two and a half cores for five busy threads, with six more
//! of its threads on the same mask (`face\DESIGN_recording_pool.md`: each
//! worker waits about 4 ms a frame for a processor). The kernel module
//! (`victory-hle`) routes the title's `SetThreadGroupAffinity` and
//! `GetThreadGroupAffinity` here.
//!
//! Unset: both are the host's, called as before, and nothing else is done.
//! `VICTORY_TITLE_MASKS=<rule>[,<rule>...]`:
//! - `log`: each title thread logged once (its function and parameter,
//!   read from its start block while it is still suspended; its priority;
//!   the mask it asks for), and where the recording threads run looked at;
//!   no mask is changed.
//! - `<mask>=<given>`: a title thread that asks for that mask (hex).
//! - `fn<offset>=<given>`: a title thread whose function is `title+<offset>`
//!   (hex); it comes before a mask rule.
//! - `ours=<given>`: our threads the frame waits for (the submitting
//!   worker, the relay, the late wait, the heap worker, the view-heap pass
//!   beside the preparing, the wide copies), where the layer starts them.
//!
//! `<given>` is a mask (hex), `all` (the process's processors), `cores` (a
//! title thread gets a physical core of its own, both its logical
//! processors: the next free one from the top of the process's processors,
//! in the order the threads come) or `rest` (ours: the process's processors
//! less the cores `cores` gave out). A given mask is cut to the process's
//! own processors; nothing left, or no core left: as asked. The title is
//! answered as if its mask had been set, and `GetThreadGroupAffinity` gives
//! it its own mask back. A mask set on the whole process gives every thread
//! that mask: when the process's processors change, every placement is made
//! again at the next 5-second line.
//!
//! Every list call and every turn of the submitting worker may look at the
//! processor it runs on (one call in 256): the 5-second line says where
//! each looked-at thread ran and how many looks fell outside what it was
//! told, by its rule or by the title. Measured as an arm's proof that a
//! rule took effect (and, with `log`, whether the title's own masks are in
//! force at all).

use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock};

use windows_sys::Win32::Foundation::{CloseHandle, DuplicateHandle, HANDLE, LocalFree, WAIT_OBJECT_0};
use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, CONTEXT_INTEGER_AMD64, GetThreadContext, ReadProcessMemory};
use windows_sys::Win32::System::SystemInformation::{GROUP_AFFINITY, GetLogicalProcessorInformationEx, RelationProcessorCore};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentProcessorNumber, GetCurrentThread, GetCurrentThreadId, GetProcessAffinityMask,
    GetThreadDescription, GetThreadGroupAffinity, GetThreadId, GetThreadPriority, SetThreadGroupAffinity,
    THREAD_QUERY_INFORMATION, THREAD_SET_INFORMATION, THREAD_SYNCHRONIZE, WaitForSingleObject,
};

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    /// `(thread, class, out, size, written)`: an NTSTATUS.
    fn NtQueryInformationThread(thread: HANDLE, class: i32, information: *mut c_void, size: u32, written: *mut u32) -> i32;
}

/// `ThreadSuspendCount` (Windows 8.1 and later): how often the thread is
/// suspended now.
const THREAD_SUSPEND_COUNT: i32 = 35;
/// `ThreadQuerySetWin32StartAddress`: where it started.
const THREAD_START_ADDRESS: i32 = 9;
/// The census lines written at most.
const CENSUS_MOST: u32 = 160;
/// A list call in this many is looked at.
pub(crate) const LOOK_EVERY: u32 = 256;

/// What a rule gives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Given {
    /// These processors, cut to the process's.
    Mask(usize),
    /// All of the process's processors.
    All,
    /// A physical core of its own (a title thread's).
    Cores,
    /// The process's processors less the cores `Cores` gave out (ours).
    Rest,
}

/// The rules of `VICTORY_TITLE_MASKS`, each with its own text.
#[derive(Debug, Default, PartialEq)]
struct Rules {
    by_function: Vec<(usize, Given, String)>,
    by_mask: Vec<(usize, Given, String)>,
    ours: Option<(Given, String)>,
}

fn hex(text: &str) -> Option<usize> {
    let text = text.trim();
    let text = text.strip_prefix("0x").unwrap_or(text);
    usize::from_str_radix(text, 16).ok()
}

impl Rules {
    /// The rules of `text`, and the items that are none.
    fn parse(text: &str) -> (Rules, Vec<String>) {
        let mut rules = Rules::default();
        let mut bad = Vec::new();
        for item in text.split(',').map(|i| i.trim().to_ascii_lowercase()).filter(|i| !i.is_empty()) {
            if item == "log" {
                continue;
            }
            let Some((key, value)) = item.split_once('=') else {
                bad.push(item);
                continue;
            };
            let given = match value.trim() {
                "all" => Given::All,
                "cores" => Given::Cores,
                "rest" => Given::Rest,
                v => match hex(v) {
                    Some(mask) if mask != 0 => Given::Mask(mask),
                    _ => {
                        bad.push(item);
                        continue;
                    }
                },
            };
            let key = key.trim();
            if key == "ours" {
                if given == Given::Cores {
                    bad.push(item);
                } else {
                    rules.ours = Some((given, item));
                }
            } else if given == Given::Rest {
                // What is left after the cores is ours only.
                bad.push(item);
            } else if let Some(function) = key.strip_prefix("fn") {
                match hex(function) {
                    Some(offset) => rules.by_function.push((offset, given, item)),
                    None => bad.push(item),
                }
            } else {
                match hex(key) {
                    Some(mask) if mask != 0 => rules.by_mask.push((mask, given, item)),
                    _ => bad.push(item),
                }
            }
        }
        (rules, bad)
    }

    /// The rule for a title thread that asks for `asked` and whose function
    /// is `function` (from the title's image start), if known.
    fn for_title(&self, asked: usize, function: Option<usize>) -> Option<(Given, &str)> {
        if let Some(function) = function
            && let Some((_, given, text)) = self.by_function.iter().find(|r| r.0 == function)
        {
            return Some((*given, text));
        }
        self.by_mask.iter().find(|r| r.0 == asked).map(|(_, given, text)| (*given, text.as_str()))
    }
}

/// The process's processors and its physical cores.
#[derive(Clone, Debug, PartialEq)]
struct Topology {
    /// The process's processors (group 0).
    process: usize,
    /// Each core's processors within `process`, the highest core first.
    cores: Vec<usize>,
}

impl Topology {
    /// The cores of `all` (each core's processors, group 0) within `process`.
    fn of(process: usize, all: &[usize]) -> Topology {
        let mut cores: Vec<usize> = all.iter().map(|&c| c & process).filter(|&c| c != 0).collect();
        cores.sort_by_key(|&c| std::cmp::Reverse(usize::BITS - c.leading_zeros()));
        Topology { process, cores }
    }

    /// As the system has them now.
    fn now() -> Topology {
        Topology::of(process_mask(), &core_masks())
    }
}

/// The process's processors (group 0); 0 if they cannot be asked.
fn process_mask() -> usize {
    let (mut process, mut system) = (0usize, 0usize);
    // SAFETY: our own process and two out pointers.
    if unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut process, &mut system) } == 0 {
        return 0;
    }
    process
}

/// Each physical core's logical processors in group 0, as the system tells
/// them (`RelationProcessorCore`); one a processor if it cannot be asked.
fn core_masks() -> Vec<usize> {
    let mut bytes = 0u32;
    // SAFETY: a size query.
    unsafe { GetLogicalProcessorInformationEx(RelationProcessorCore, null_mut(), &mut bytes) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: a buffer of `bytes` bytes, 8-aligned.
    let ok = unsafe { GetLogicalProcessorInformationEx(RelationProcessorCore, buffer.as_mut_ptr().cast(), &mut bytes) } != 0;
    let mut cores = Vec::new();
    if ok {
        // SAFETY: the bytes the call wrote.
        let raw = unsafe { std::slice::from_raw_parts(buffer.as_ptr().cast::<u8>(), bytes as usize) };
        let word = |at: usize, n: usize| raw.get(at..at + n).map(|b| b.iter().rev().fold(0usize, |v, &x| (v << 8) | x as usize));
        // A record: its relationship (4 bytes), its size (4), then a core's:
        // flags, efficiency class, 20 bytes kept, the group count (2), the
        // groups' masks of 16 bytes from offset 24 (the mask, then the group).
        let mut at = 0;
        while let (Some(relationship), Some(size)) = (word(at, 4), word(at + 4, 4)) {
            if size == 0 {
                break;
            }
            if relationship == RelationProcessorCore as usize {
                let groups = word(at + 8 + 22, 2).unwrap_or(0);
                for g in 0..groups {
                    let group_at = at + 8 + 24 + 16 * g;
                    if let (Some(mask), Some(0)) = (word(group_at, 8), word(group_at + 8, 2)) {
                        cores.push(mask);
                    }
                }
            }
            at += size;
        }
    }
    if cores.is_empty() {
        let all = process_mask();
        cores = (0..usize::BITS).map(|p| 1usize << p).filter(|bit| all & bit != 0).collect();
    }
    cores
}

/// What `given` gives a title thread, `held` being the cores other title
/// threads hold and `keep` what this one has now; 0: nothing (as asked).
fn grant(given: Given, keep: usize, held: usize, topology: &Topology) -> usize {
    match given {
        Given::Mask(mask) => mask & topology.process,
        Given::All => topology.process,
        Given::Cores => {
            if keep != 0 && keep & held == 0 && topology.cores.contains(&keep) {
                keep
            } else {
                topology.cores.iter().copied().find(|&core| core & held == 0).unwrap_or(0)
            }
        }
        Given::Rest => 0,
    }
}

/// Our threads' processors under `given`, `held` being the cores title
/// threads hold; 0: not placed.
fn ours_mask(given: Given, held: usize, topology: &Topology) -> usize {
    match given {
        Given::Rest => match topology.process & !held {
            0 => topology.process,
            rest => rest,
        },
        Given::All => topology.process,
        Given::Mask(mask) => mask & topology.process,
        Given::Cores => 0,
    }
}

/// Who a title thread is.
#[derive(Clone, Debug, Default)]
struct Who {
    /// Where it starts, if known.
    start: Option<usize>,
    /// From the title's start block: the function (from the image start)
    /// and its parameter.
    function: Option<usize>,
    argument: Option<usize>,
    /// Still suspended (never run) when the title set its mask.
    suspended: bool,
    priority: i32,
    name: String,
}

/// `GetThreadContext` wants the context 16-byte aligned, and windows-sys
/// declares it without that alignment.
#[repr(C, align(16))]
struct Aligned(CONTEXT);

/// Reads `words.len()` words at `at` of this process; false if they cannot
/// be read.
fn read(at: usize, words: &mut [usize]) -> bool {
    let size = std::mem::size_of_val(words);
    let mut got = 0;
    // SAFETY: our own process; the system checks the source and writes at
    // most `size` bytes into `words`.
    let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), at as *const c_void, words.as_mut_ptr().cast(), size, &mut got) };
    ok != 0 && got == size
}

fn thread_name(thread: HANDLE) -> String {
    let mut text: *mut u16 = null_mut();
    // SAFETY: the system allocates the string; it is freed with LocalFree.
    unsafe {
        if GetThreadDescription(thread, &mut text) < 0 || text.is_null() {
            return String::new();
        }
        let len = (0..).take_while(|&i| *text.add(i) != 0).count();
        let name = String::from_utf16_lossy(std::slice::from_raw_parts(text, len));
        LocalFree(text.cast());
        name
    }
}

/// Who `thread` is: its priority and name; and, while it is suspended
/// and has never run, its start routine and parameter from its context
/// (a new thread begins in `RtlUserThreadStart` with those two in rcx and
/// rdx). The title's helper hands every thread the same start routine and
/// a block of the thread's own function, its parameter and the thread's
/// handle (written before the mask is set): a block whose third word is
/// `thread` and whose first is inside the title's image (`title`: start,
/// size) is that.
fn inspect(thread: HANDLE, title: Option<(usize, usize)>) -> Who {
    let mut who = Who {
        // SAFETY: a thread handle the title passed.
        priority: unsafe { GetThreadPriority(thread) },
        name: thread_name(thread),
        ..Who::default()
    };
    let mut suspended = 0u32;
    // SAFETY: four bytes written.
    let counted = unsafe { NtQueryInformationThread(thread, THREAD_SUSPEND_COUNT, (&raw mut suspended).cast(), 4, null_mut()) } == 0;
    // SAFETY: plain queries.
    let mine = unsafe { GetThreadId(thread) == GetCurrentThreadId() };
    if counted && suspended > 0 && !mine {
        // SAFETY: plain data, filled in by the call.
        let mut context = Aligned(unsafe { std::mem::zeroed() });
        context.0.ContextFlags = CONTEXT_INTEGER_AMD64;
        // SAFETY: a suspended thread and an aligned context.
        if unsafe { GetThreadContext(thread, &mut context.0) } != 0 {
            who.suspended = true;
            let (start, block) = (context.0.Rcx as usize, context.0.Rdx as usize);
            who.start = Some(start);
            if let Some((base, size)) = title {
                let image = base..base.saturating_add(size);
                let mut words = [0usize; 3];
                if image.contains(&start) && read(block, &mut words) && words[2] == thread as usize && image.contains(&words[0]) {
                    who.function = Some(words[0] - base);
                    who.argument = Some(words[1]);
                }
            }
        }
    }
    if who.start.is_none() {
        let mut start = 0usize;
        // SAFETY: one pointer-sized address written.
        if unsafe { NtQueryInformationThread(thread, THREAD_START_ADDRESS, (&raw mut start).cast(), 8, null_mut()) } == 0 && start != 0 {
            who.start = Some(start);
        }
    }
    who
}

/// The title's image: its start and size (the PE header's `SizeOfImage`).
fn image_of(base: usize) -> Option<(usize, usize)> {
    let mut lfanew = [0usize; 1];
    if !read(base + 0x38, &mut lfanew) {
        return None;
    }
    // `e_lfanew` is the upper half of the word at 0x38.
    let pe = base + ((lfanew[0] >> 32) & 0xFFFF_FFFF);
    let mut words = [0usize; 1];
    // "PE\0\0", then the optional header 24 bytes on; its `SizeOfImage` 56 bytes into it.
    if !read(pe, &mut words) || words[0] & 0xFFFF_FFFF != 0x4550 || !read(pe + 0x50, &mut words) {
        return None;
    }
    Some((base, words[0] & 0xFFFF_FFFF))
}

/// A handle of ours to `thread` (to set its processors and to see whether
/// it has ended); null if none can be had.
fn handle_of(thread: HANDLE) -> HANDLE {
    let mut out = null_mut();
    // SAFETY: our own process; the system checks the handle.
    let ok = unsafe {
        DuplicateHandle(
            GetCurrentProcess(),
            thread,
            GetCurrentProcess(),
            &mut out,
            THREAD_SET_INFORMATION | THREAD_QUERY_INFORMATION | THREAD_SYNCHRONIZE,
            0,
            0,
        )
    };
    if ok != 0 { out } else { null_mut() }
}

/// `SetThreadGroupAffinity` with `mask` in group 0.
fn host_set(thread: HANDLE, mask: usize, previous: *mut GROUP_AFFINITY) -> i32 {
    let affinity = GROUP_AFFINITY { Mask: mask, Group: 0, Reserved: [0; 3] };
    // SAFETY: a thread handle and an affinity of ours.
    unsafe { SetThreadGroupAffinity(thread, &affinity, previous) }
}

/// A title thread seen.
struct Title {
    tid: u32,
    /// Ours, held while it lives (so its id is not given to another).
    handle: HANDLE,
    who: Who,
    /// The mask it asked for last.
    asked: usize,
    /// The rule of its last request, and what that gave (0: as asked).
    rule: Option<(Given, String)>,
    given: usize,
    requests: u32,
}

/// A thread of ours placed by `ours=`.
struct Ours {
    name: String,
    tid: u32,
    handle: HANDLE,
    given: usize,
}

struct State {
    text: String,
    rules: Rules,
    topology: Topology,
    /// The title's image (start, size), once known.
    title: Option<(usize, usize)>,
    titles: Vec<Title>,
    ours: Vec<Ours>,
    requests: u64,
    census: u32,
    placed_again: u32,
}

// SAFETY: the handles are the kernel's, good on any thread; the state is
// only used under its lock.
unsafe impl Send for State {}

impl State {
    fn new(text: String, rules: Rules, topology: Topology) -> State {
        State { text, rules, topology, title: None, titles: Vec::new(), ours: Vec::new(), requests: 0, census: 0, placed_again: 0 }
    }

    /// The cores title threads hold, but for `except`.
    fn held(&self, except: Option<usize>) -> usize {
        self.titles
            .iter()
            .enumerate()
            .filter(|&(i, t)| Some(i) != except && matches!(t.rule, Some((Given::Cores, _))))
            .fold(0, |held, (_, t)| held | t.given)
    }

    /// What title thread `i`'s rule gives it now.
    fn place(&self, i: usize) -> usize {
        let t = &self.titles[i];
        match &t.rule {
            Some((given, _)) => grant(*given, t.given, self.held(Some(i)), &self.topology),
            None => 0,
        }
    }

    /// The title's mask if it was replaced for thread `tid`.
    fn replaced(&self, tid: u32) -> Option<usize> {
        self.titles.iter().find(|t| t.tid == tid && t.given != 0).map(|t| t.asked)
    }

    /// A function or start address, by the title's image if it is in it.
    fn name(&self, at: usize) -> String {
        match self.title {
            Some((base, size)) if (base..base.saturating_add(size)).contains(&at) => format!("title+{:#x}", at - base),
            _ => format!("{at:#x}"),
        }
    }

    /// The title's `SetThreadGroupAffinity`, with a rule set.
    fn set(&mut self, thread: HANDLE, tid: u32, asked: GROUP_AFFINITY, affinity: *const GROUP_AFFINITY, previous: *mut GROUP_AFFINITY, lines: &mut Vec<String>) -> i32 {
        self.requests += 1;
        let i = match self.titles.iter().position(|t| t.tid == tid) {
            Some(i) => i,
            None => {
                let who = inspect(thread, self.title);
                self.titles.push(Title { tid, handle: handle_of(thread), who, asked: asked.Mask, rule: None, given: 0, requests: 0 });
                self.titles.len() - 1
            }
        };
        let (earlier, was_replaced, held_core) = {
            let t = &self.titles[i];
            (t.asked, t.given != 0, matches!(t.rule, Some((Given::Cores, _))) && t.given != 0)
        };
        let changed = self.titles[i].requests == 0 || earlier != asked.Mask;
        self.titles[i].requests += 1;
        self.titles[i].asked = asked.Mask;
        let function = self.titles[i].who.function;
        let rule = self.rules.for_title(asked.Mask, function).map(|(given, text)| (given, text.to_owned()));
        let cores = matches!(rule, Some((Given::Cores, _)));
        self.titles[i].rule = rule;
        let mut given = if self.titles[i].rule.is_some() { self.place(i) } else { 0 };
        let mut result = if given != 0 { host_set(thread, given, previous) } else { 0 };
        if result == 0 {
            // As asked: no rule, nothing left of the process's, or the host
            // refused what a rule gave.
            given = 0;
            // SAFETY: the title's own arguments, for the host function of the same name.
            result = unsafe { SetThreadGroupAffinity(thread, affinity, previous) };
        }
        self.titles[i].given = given;
        if result != 0 {
            slot_told(tid, if given != 0 { given } else { asked.Mask });
        }
        if was_replaced && !previous.is_null() {
            // The title's own mask from before, not the one we gave.
            // SAFETY: the title's out pointer.
            unsafe { previous.write_unaligned(GROUP_AFFINITY { Mask: earlier, Group: 0, Reserved: [0; 3] }) };
        }
        if cores || held_core {
            // A core given out or let go: our threads elsewhere.
            self.apply_ours(lines);
        }
        if changed && self.census < CENSUS_MOST {
            self.census += 1;
            lines.push(self.census_line(i, result));
        }
        result
    }

    fn census_line(&self, i: usize, result: i32) -> String {
        let t = &self.titles[i];
        let who = &t.who;
        let mut line = format!("title thread {}: ", t.tid);
        match (who.function, who.argument) {
            (Some(function), Some(argument)) => line += &format!(
                "title+{function:#x} with parameter {argument:#x} (from its start block, while it was suspended; started at {})",
                who.start.map_or("?".into(), |s| self.name(s))
            ),
            _ => line += &format!(
                "{} at {}",
                if who.suspended { "suspended, started" } else { "running already, started" },
                who.start.map_or("?".into(), |s| self.name(s))
            ),
        }
        if !who.name.is_empty() {
            line += &format!(" \"{}\"", who.name);
        }
        line += &format!("; priority {}; asks {:#x}: ", who.priority, t.asked);
        line += &match (&t.rule, t.given) {
            (Some((given, text)), 0) => match given {
                Given::Cores => format!("as asked, rule {text} found no core left"),
                _ => format!("as asked, rule {text} leaves nothing of the process's processors {:#x}", self.topology.process),
            },
            (Some((given, text)), mask) => format!(
                "given {mask:#x} (rule {text}{})",
                if *given == Given::Cores { ": a core of its own" } else { "" }
            ),
            (None, _) => "as asked".into(),
        };
        if result == 0 {
            line += " (the host refused it)";
        }
        line
    }

    /// Our threads' processors made what `ours=` says, where they differ.
    fn apply_ours(&mut self, lines: &mut Vec<String>) {
        let Some((given, text)) = self.rules.ours.clone() else {
            return;
        };
        let mask = ours_mask(given, self.held(None), &self.topology);
        if mask == 0 {
            return;
        }
        let mut told = Vec::new();
        for o in &mut self.ours {
            if o.given != mask && host_set(o.handle, mask, null_mut()) != 0 {
                o.given = mask;
                slot_told(o.tid, mask);
                told.push(o.name.clone());
            }
        }
        if !told.is_empty() {
            lines.push(format!("our threads told to run on {mask:#x} (VICTORY_TITLE_MASKS {text}): {}", told.join(", ")));
        }
    }

    /// When the process's processors changed (a mask set on the whole
    /// process gives every thread that mask), every placement made again.
    fn check_process(&mut self, lines: &mut Vec<String>) {
        let now = process_mask();
        if now == 0 || now == self.topology.process {
            return;
        }
        let before = self.topology.process;
        self.topology = Topology::of(now, &core_masks());
        // In the order the threads came, as at the start.
        for t in &mut self.titles {
            if matches!(t.rule, Some((Given::Cores, _))) {
                t.given = 0;
            }
        }
        let mut placed = 0;
        for i in 0..self.titles.len() {
            if self.titles[i].rule.is_none() || self.titles[i].handle.is_null() {
                continue;
            }
            let given = self.place(i);
            let t = &mut self.titles[i];
            t.given = given;
            let mask = if given != 0 { given } else { t.asked };
            if host_set(t.handle, mask, null_mut()) != 0 {
                placed += 1;
                slot_told(t.tid, mask);
            }
        }
        for o in &mut self.ours {
            o.given = 0;
        }
        self.apply_ours(lines);
        self.placed_again += 1;
        lines.push(format!(
            "title thread masks: the process's processors changed from {before:#x} to {now:#x} (which gives every thread that \
             mask): {placed} title threads placed again by their rules; the cores now, highest first: {:x?}",
            self.topology.cores
        ));
    }

    /// Threads that ended: out, their handles closed, their cores free.
    fn drop_ended(&mut self) {
        let ended = |handle: HANDLE| {
            // SAFETY: a handle of ours.
            !handle.is_null() && unsafe { WaitForSingleObject(handle, 0) } == WAIT_OBJECT_0
        };
        self.titles.retain(|t| {
            let gone = ended(t.handle);
            if gone {
                // SAFETY: ours.
                unsafe { CloseHandle(t.handle) };
            }
            !gone
        });
        self.ours.retain(|o| {
            let gone = ended(o.handle);
            if gone {
                // SAFETY: ours.
                unsafe { CloseHandle(o.handle) };
            }
            !gone
        });
    }

    fn count_line(&self) -> String {
        let mut by_rule: Vec<(String, u32)> = Vec::new();
        let mut asked = 0;
        for t in &self.titles {
            match &t.rule {
                Some((_, text)) if t.given != 0 => match by_rule.iter_mut().find(|r| r.0 == *text) {
                    Some(r) => r.1 += 1,
                    None => by_rule.push((text.clone(), 1)),
                },
                _ => asked += 1,
            }
        }
        let rules = if by_rule.is_empty() {
            "none".to_owned()
        } else {
            by_rule.iter().map(|(text, n)| format!("{text} {n}")).collect::<Vec<_>>().join(", ")
        };
        let ours = match &self.rules.ours {
            None => "not placed (no ours= rule)".to_owned(),
            Some((_, text)) => {
                let names: Vec<String> = self.ours.iter().map(|o| format!("{} on {:#x}", o.name, o.given)).collect();
                format!("{text}: {}", if names.is_empty() { "none started yet".into() } else { names.join(", ") })
            }
        };
        format!(
            "title thread masks (VICTORY_TITLE_MASKS={}), since the start: {} requests from {} threads; given another mask by \
             rule: {rules}; as asked: {asked}; our threads: {ours}; placed again after the process's processors changed: {} \
             times",
            self.text,
            self.requests,
            self.titles.len(),
            self.placed_again
        )
    }

    /// The label of a looked-at thread.
    fn label(&self, tid: u32) -> String {
        if let Some(t) = self.titles.iter().find(|t| t.tid == tid) {
            return match (t.who.function, t.who.argument) {
                (Some(function), Some(argument)) => format!("title+{function:#x} #{argument}"),
                _ => format!("title thread {tid}"),
            };
        }
        if let Some(o) = self.ours.iter().find(|o| o.tid == tid) {
            return o.name.clone();
        }
        format!("thread {tid}")
    }

    /// Where the looked-at threads ran since the last line.
    fn where_line(&self) -> Option<String> {
        let mut parts = Vec::new();
        let mut outside = 0u64;
        for slot in &TABLE {
            let tid = slot.tid.load(Relaxed);
            if tid == 0 {
                continue;
            }
            let counts: Vec<u32> = slot.counts.iter().map(|c| c.swap(0, Relaxed)).collect();
            outside += u64::from(slot.outside.swap(0, Relaxed));
            let Some(shares) = shares(&counts) else {
                continue;
            };
            let told = match slot.told.load(Relaxed) {
                0 => "not pinned".to_owned(),
                mask => format!("told {mask:#x}"),
            };
            parts.push(format!("{} {told}: {shares}", self.label(tid)));
        }
        if parts.is_empty() {
            return None;
        }
        Some(format!(
            "where the title's recording threads and our submitting worker ran since the last line (one list call in \
             {LOOK_EVERY} looked at; the worker at each of its turns), processor:share: {}; looks outside the processors \
             the thread was told, by its rule or by the title: {outside} (must be 0 once the rules are in place)",
            parts.join("; ")
        ))
    }
}

/// "12:51% 13:49% (412 looks)": processors by their share of `counts`, the
/// eight largest; None for no looks.
fn shares(counts: &[u32]) -> Option<String> {
    let total: u64 = counts.iter().map(|&n| u64::from(n)).sum();
    if total == 0 {
        return None;
    }
    let mut by: Vec<(usize, u32)> = counts.iter().copied().enumerate().filter(|&(_, n)| n > 0).collect();
    by.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let shown: Vec<String> = by.iter().take(8).map(|&(p, n)| format!("{p}:{:.0}%", 100.0 * f64::from(n) / total as f64)).collect();
    let more = if by.len() > 8 { format!(" +{} more", by.len() - 8) } else { String::new() };
    Some(format!("{}{more} ({total} looks)", shown.join(" ")))
}

/// The rules, the state and its lock, if `VICTORY_TITLE_MASKS` is set.
fn engine() -> Option<&'static Mutex<State>> {
    static ENGINE: OnceLock<Option<Mutex<State>>> = OnceLock::new();
    ENGINE
        .get_or_init(|| {
            let text = std::env::var("VICTORY_TITLE_MASKS").ok()?.trim().to_owned();
            if text.is_empty() {
                return None;
            }
            let (rules, bad) = Rules::parse(&text);
            if !bad.is_empty() {
                tracing::warn!("VICTORY_TITLE_MASKS: not understood, left out: {}", bad.join(", "));
            }
            let topology = Topology::now();
            tracing::info!(
                "title thread masks (VICTORY_TITLE_MASKS={text}): {} rules by function, {} by mask, ours {}; the process's \
                 processors {:#x}, its cores highest first {:x?}",
                rules.by_function.len(),
                rules.by_mask.len(),
                rules.ours.as_ref().map_or("not placed", |o| o.1.as_str()),
                topology.process,
                topology.cores
            );
            LOOKING.store(true, Relaxed);
            Some(Mutex::new(State::new(text, rules, topology)))
        })
        .as_ref()
}

fn lock(engine: &Mutex<State>) -> MutexGuard<'_, State> {
    engine.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title's `SetThreadGroupAffinity` (`victory-hle`'s kernel module
/// routes it here; `title`: the title's image start).
pub fn title_set(thread: *mut c_void, affinity: *const c_void, previous: *mut c_void, title: Option<usize>) -> i32 {
    let (affinity, previous) = (affinity.cast::<GROUP_AFFINITY>(), previous.cast::<GROUP_AFFINITY>());
    let Some(engine) = engine() else {
        // SAFETY: the title's own arguments, for the host function of the same name.
        return unsafe { SetThreadGroupAffinity(thread, affinity, previous) };
    };
    // SAFETY: a plain query.
    let tid = unsafe { GetThreadId(thread) };
    // SAFETY: the title passes a GROUP_AFFINITY.
    let asked = (!affinity.is_null()).then(|| unsafe { affinity.read_unaligned() });
    let Some(asked) = asked.filter(|a| tid != 0 && a.Group == 0) else {
        // SAFETY: as above.
        return unsafe { SetThreadGroupAffinity(thread, affinity, previous) };
    };
    let mut lines = Vec::new();
    let result = {
        let mut state = lock(engine);
        if state.title.is_none()
            && let Some(base) = title
        {
            state.title = Some(image_of(base).unwrap_or_else(|| {
                // Functions are still found by their offset; only the
                // names of addresses past the image can be wrong.
                tracing::warn!("title thread masks: the title's image header could not be read; its size taken as 512 MB");
                (base, 0x2000_0000)
            }));
        }
        state.set(thread, tid, asked, affinity, previous, &mut lines)
    };
    for line in lines {
        tracing::info!("{line}");
    }
    result
}

/// The title's `GetThreadGroupAffinity`: its own mask for a thread whose
/// mask a rule replaced, else the host's.
pub fn title_get(thread: *mut c_void, affinity: *mut c_void) -> i32 {
    let affinity = affinity.cast::<GROUP_AFFINITY>();
    if let Some(engine) = engine()
        && !affinity.is_null()
    {
        // SAFETY: a plain query.
        let tid = unsafe { GetThreadId(thread) };
        let own = lock(engine).replaced(tid);
        if let Some(mask) = own {
            // SAFETY: the title's out pointer.
            unsafe { affinity.write_unaligned(GROUP_AFFINITY { Mask: mask, Group: 0, Reserved: [0; 3] }) };
            return 1;
        }
    }
    // SAFETY: the title's own arguments, for the host function of the same name.
    unsafe { GetThreadGroupAffinity(thread, affinity) }
}

/// A thread of ours the frame waits for starts (`name`): placed by `ours=`
/// if there is that rule, and the line says where it is told to run.
pub(crate) fn ours(name: &str) {
    let Some(engine) = engine() else {
        return;
    };
    let mut lines = Vec::new();
    {
        let mut state = lock(engine);
        if state.rules.ours.is_none() {
            return;
        }
        // SAFETY: the calling thread's pseudo handle, made a real one.
        let handle = handle_of(unsafe { GetCurrentThread() });
        if handle.is_null() {
            return;
        }
        // SAFETY: a plain query.
        let tid = unsafe { GetCurrentThreadId() };
        state.ours.push(Ours { name: name.to_owned(), tid, handle, given: 0 });
        state.apply_ours(&mut lines);
    }
    for line in lines {
        tracing::info!("{line}");
    }
}

/// With the frame-rate lines, every 5 s: the rules' counts and where the
/// looked-at threads ran (after placing all again if the process's
/// processors changed).
pub(crate) fn line() {
    let Some(engine) = engine() else {
        return;
    };
    let mut lines = Vec::new();
    {
        let mut state = lock(engine);
        state.check_process(&mut lines);
        state.drop_ended();
        lines.push(state.count_line());
        lines.extend(state.where_line());
    }
    for line in lines {
        tracing::info!("{line}");
    }
}

// ---------------------------------------------------------------------
// Where threads run: a look at the processor now and then.
// ---------------------------------------------------------------------

/// Threads are looked at (`VICTORY_TITLE_MASKS` is set).
static LOOKING: AtomicBool = AtomicBool::new(false);

/// A looked-at thread: its id, what it was told (0: not pinned), looks by
/// processor, and looks outside what it was told.
struct Slot {
    tid: AtomicU32,
    told: AtomicUsize,
    outside: AtomicU32,
    counts: [AtomicU32; 64],
}

impl Slot {
    const fn new() -> Slot {
        Slot { tid: AtomicU32::new(0), told: AtomicUsize::new(0), outside: AtomicU32::new(0), counts: [const { AtomicU32::new(0) }; 64] }
    }
}

static TABLE: [Slot; 64] = [const { Slot::new() }; 64];

/// The slot of thread `tid`: its own, or a free one taken; none when all
/// are taken.
fn slot_index(tid: u32) -> Option<usize> {
    if let Some(i) = TABLE.iter().position(|s| s.tid.load(Relaxed) == tid) {
        return Some(i);
    }
    TABLE.iter().position(|s| s.tid.compare_exchange(0, tid, Relaxed, Relaxed).is_ok())
}

/// Thread `tid` was told to run on `mask`.
fn slot_told(tid: u32, mask: usize) {
    if let Some(i) = slot_index(tid) {
        TABLE[i].told.store(mask, Relaxed);
    }
}

thread_local! {
    /// Calls since the last look, and this thread's slot (0: not looked
    /// for yet; `NO_SLOT`: none to be had).
    static HERE: std::cell::Cell<(u32, u8)> = const { std::cell::Cell::new((0, 0)) };
}
const NO_SLOT: u8 = u8::MAX;

/// A call of a thread that may be looked at: one in `every` is (the
/// processor it runs on, counted), while `VICTORY_TITLE_MASKS` is set.
#[inline]
pub(crate) fn sample(every: u32) {
    if LOOKING.load(Relaxed) {
        look(every);
    }
}

#[inline(never)]
fn look(every: u32) {
    HERE.with(|here| {
        let (calls, slot) = here.get();
        if calls + 1 < every {
            here.set((calls + 1, slot));
            return;
        }
        let slot = if slot == 0 {
            // SAFETY: a plain query.
            slot_index(unsafe { GetCurrentThreadId() }).map_or(NO_SLOT, |i| i as u8 + 1)
        } else {
            slot
        };
        here.set((0, slot));
        if slot == NO_SLOT {
            return;
        }
        let s = &TABLE[slot as usize - 1];
        // SAFETY: a plain query.
        let processor = unsafe { GetCurrentProcessorNumber() } as usize;
        if processor < 64 {
            s.counts[processor].fetch_add(1, Relaxed);
            let told = s.told.load(Relaxed);
            if told != 0 && (told >> processor) & 1 == 0 {
                s.outside.fetch_add(1, Relaxed);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Threading::{CREATE_SUSPENDED, CreateThread, ResumeThread};

    /// The rule table: what is read, what is left out, which rule a thread
    /// gets (by its function before its mask), and what each rule gives in
    /// the order the threads come, on the pinned half of a processor whose
    /// logical processors come in pairs.
    #[test]
    fn the_rules_give_in_the_order_the_threads_come() {
        let (rules, bad) =
            Rules::parse(" fn23cefb0=cores, FN43c4140=cores ,1f00=ffff, 3f00=all, ours=rest, log, fnzz=1, 12=rest, ours=cores, 0=1, nonsense");
        assert_eq!(bad, ["fnzz=1", "12=rest", "ours=cores", "0=1", "nonsense"]);
        assert_eq!(rules.ours, Some((Given::Rest, "ours=rest".into())));
        assert_eq!(rules.for_title(0x1f00, Some(0x43c4140)), Some((Given::Cores, "fn43c4140=cores")), "the function first");
        assert_eq!(rules.for_title(0x1f00, Some(0x1234)).map(|r| r.0), Some(Given::Mask(0xffff)));
        assert_eq!(rules.for_title(0x1f00, None).map(|r| r.0), Some(Given::Mask(0xffff)));
        assert_eq!(rules.for_title(0x3f00, None).map(|r| r.0), Some(Given::All));
        assert_eq!(rules.for_title(0xff, None), None, "no rule: as asked");
        assert_eq!(Rules::parse("log").0, Rules::default(), "the census alone");
        // Sixteen cores of two logical processors; the process pinned to the lower half.
        let all: Vec<usize> = (0..16).map(|c| 0b11usize << (2 * c)).collect();
        let topology = Topology::of(0xffff, &all);
        assert_eq!(topology.cores, [0xc000, 0x3000, 0xc00, 0x300, 0xc0, 0x30, 0xc, 0x3]);
        // The render thread, then the five workers: a core each from the top.
        let mut held = 0;
        let got: Vec<usize> = (0..6)
            .map(|_| {
                let core = grant(Given::Cores, 0, held, &topology);
                held |= core;
                core
            })
            .collect();
        assert_eq!(got, [0xc000, 0x3000, 0xc00, 0x300, 0xc0, 0x30]);
        assert_eq!(ours_mask(Given::Rest, held, &topology), 0xf, "ours on the two cores left");
        assert_eq!(ours_mask(Given::All, held, &topology), 0xffff);
        assert_eq!(ours_mask(Given::Mask(0xff00_0000), held, &topology), 0, "nothing of the process's: not placed");
        // A thread placed again keeps its core; a seventh and eighth, then none.
        assert_eq!(grant(Given::Cores, 0x300, held & !0x300, &topology), 0x300);
        assert_eq!(grant(Given::Cores, 0, held, &topology), 0xc);
        assert_eq!(grant(Given::Cores, 0, held | 0xc | 0x3, &topology), 0, "no core left: as asked");
        assert_eq!(ours_mask(Given::Rest, 0xffff, &topology), 0xffff, "every core given out: ours keep all");
        // Masks are cut to the process's processors.
        assert_eq!(grant(Given::Mask(0xffff_ffff), 0, 0, &topology), 0xffff);
        assert_eq!(grant(Given::Mask(0xffff_0000), 0, 0, &topology), 0, "nothing of the process's: as asked");
        assert_eq!(grant(Given::All, 0, 0, &topology), 0xffff);
        assert_eq!(grant(Given::Rest, 0, 0, &topology), 0);
        // The process moved to the other half: an old core is not kept.
        let other = Topology::of(0xffff_0000, &all);
        assert_eq!(grant(Given::Cores, 0x3000, 0, &other), 0xc000_0000);
        // A machine without pairs: a processor is a core.
        let single = Topology::of(0xf, &[1, 2, 4, 8]);
        assert_eq!(grant(Given::Cores, 0, 0, &single), 8);
        // The shares a line prints.
        let mut counts = [0u32; 64];
        counts[12] = 51;
        counts[13] = 49;
        assert_eq!(shares(&counts).as_deref(), Some("12:51% 13:49% (100 looks)"));
        assert_eq!(shares(&[0; 64]), None);
    }

    /// This machine's cores as the system tells them: each of the
    /// process's processors in exactly one, the highest first.
    #[test]
    fn the_cores_of_this_machine_hold_each_processor_once() {
        let topology = Topology::now();
        assert_ne!(topology.process, 0);
        let mut seen = 0usize;
        for &core in &topology.cores {
            assert_eq!(seen & core, 0, "cores overlap: {:x?}", topology.cores);
            assert!((1..=4).contains(&core.count_ones()), "a core of {core:#x}");
            seen |= core;
        }
        assert_eq!(seen, topology.process);
        assert!(topology.cores.windows(2).all(|w| w[0].leading_zeros() < w[1].leading_zeros()));
    }

    unsafe extern "system" fn stand(_: *mut c_void) -> u32 {
        0
    }

    /// A thread made as the title's helper makes them: suspended, with a
    /// block of its function, its parameter and (written after it is made)
    /// its own handle.
    fn suspended(block: *mut [usize; 3]) -> HANDLE {
        let mut tid = 0;
        // SAFETY: a thread of ours that returns at once; the block outlives it.
        let thread = unsafe { CreateThread(std::ptr::null(), 0, Some(stand), block.cast_const().cast(), CREATE_SUSPENDED, &mut tid) };
        assert!(!thread.is_null());
        // SAFETY: the caller's block.
        unsafe { (*block)[2] = thread as usize };
        thread
    }

    fn finish(thread: HANDLE) {
        // SAFETY: a thread of ours, made suspended above.
        unsafe {
            ResumeThread(thread);
            assert_eq!(WaitForSingleObject(thread, 10_000), WAIT_OBJECT_0);
            CloseHandle(thread);
        }
    }

    /// A real suspended thread: its start routine and block are read from
    /// its context; a block that does not name the thread is not taken; a
    /// running thread's context is not read.
    #[test]
    fn a_suspended_threads_start_block_is_read() {
        let mut block = Box::new([0x1234usize, 7, 0]);
        let thread = suspended(&raw mut *block);
        // The whole address range as "the title's image".
        let image = Some((0, usize::MAX));
        let who = inspect(thread, image);
        assert!(who.suspended);
        assert_eq!(who.start, Some(stand as *const () as usize));
        assert_eq!((who.function, who.argument), (Some(0x1234), Some(7)));
        assert_eq!(who.priority, 0);
        // Not the title's block: the third word is not the thread's handle.
        let handle = block[2];
        block[2] = 0;
        let who = inspect(thread, image);
        assert!(who.suspended && who.function.is_none());
        // Outside the title's image: not read either.
        block[2] = handle;
        let who = inspect(thread, Some((stand as *const () as usize + 1, 16)));
        assert!(who.function.is_none());
        finish(thread);
        // The calling thread runs: its start from the system, no context.
        // SAFETY: the calling thread's pseudo handle.
        let me = inspect(unsafe { GetCurrentThread() }, image);
        assert!(!me.suspended && me.function.is_none() && me.start.is_some());
    }

    /// Get after set: a rule gives the thread another processor than the
    /// one the title asks for, and the title is told its own mask back; a
    /// later request no rule names is as asked, and the title's earlier
    /// mask comes back as the previous one.
    #[test]
    fn the_title_gets_its_own_mask_back() {
        let topology = Topology::now();
        if topology.process.count_ones() < 2 {
            return;
        }
        let low = topology.process & topology.process.wrapping_neg();
        let next = (topology.process & !low) & (topology.process & !low).wrapping_neg();
        let (rules, bad) = Rules::parse(&format!("{low:x}={next:x}"));
        assert!(bad.is_empty());
        let mut state = State::new("test".into(), rules, topology.clone());
        state.title = Some((0, usize::MAX));
        let mut block = Box::new([0x4321usize, 3, 0]);
        let thread = suspended(&raw mut *block);
        // SAFETY: a plain query.
        let tid = unsafe { GetThreadId(thread) };
        let affinity = |mask| GROUP_AFFINITY { Mask: mask, Group: 0, Reserved: [0; 3] };
        let host = || {
            let mut now = affinity(0);
            // SAFETY: a thread of ours.
            assert_ne!(unsafe { GetThreadGroupAffinity(thread, &mut now) }, 0);
            now.Mask
        };
        let mut lines = Vec::new();
        let mut previous = affinity(0);
        let asked = affinity(low);
        assert_eq!(state.set(thread, tid, asked, &asked, &mut previous, &mut lines), 1);
        assert_eq!(host(), next, "the host has what the rule gave");
        assert_eq!(state.replaced(tid), Some(low), "the title is told its own mask");
        assert_eq!(lines.len(), 1);
        assert!(lines[0].contains("title+0x4321 with parameter 0x3") && lines[0].contains(&format!("given {next:#x}")), "{}", lines[0]);
        // A mask no rule names: as asked.
        lines.clear();
        let asked = affinity(low | next);
        assert_eq!(state.set(thread, tid, asked, &asked, &mut previous, &mut lines), 1);
        assert_eq!(host(), low | next);
        assert_eq!(previous.Mask, low, "the title's own earlier mask, not the one given");
        assert_eq!(state.replaced(tid), None);
        assert!(lines[0].ends_with("as asked"), "{}", lines[0]);
        // The same mask again: no line.
        lines.clear();
        state.set(thread, tid, asked, &asked, &mut previous, &mut lines);
        assert!(lines.is_empty());
        assert_eq!(state.requests, 3);
        assert!(state.count_line().contains("3 requests from 1 threads"), "{}", state.count_line());
        finish(thread);
        state.drop_ended();
        assert!(state.titles.is_empty(), "a thread that ended is let go");
    }
}
