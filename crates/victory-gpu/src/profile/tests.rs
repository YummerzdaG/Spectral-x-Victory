//! The profiler on threads whose work is known. No graphics card is used.

use super::*;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, mpsc};

fn config(hz: u32) -> Config {
    Config::new(hz, std::env::temp_dir().join("victory_profile_test.txt"))
}

/// Starts a thread running `work` and returns its id once it runs.
fn thread(work: impl FnOnce() + Send + 'static) -> (u32, std::thread::JoinHandle<()>) {
    let (said, hears) = mpsc::channel();
    let running = std::thread::spawn(move || {
        // SAFETY: a plain query.
        said.send(unsafe { GetCurrentThreadId() }).unwrap();
        work();
    });
    (hears.recv().unwrap(), running)
}

/// Looks at the followed threads for `time`, a look every `period`, with
/// `frames` presents spread over it.
fn sample(sampler: &mut Sampler, time: Duration, period: Duration, frames: &AtomicU64, each: u64) {
    sampler.resync();
    let began = Instant::now();
    let mut looks = 0u64;
    while began.elapsed() < time {
        std::thread::sleep(period);
        sampler.tick();
        looks += 1;
        if each > 0 && looks.is_multiple_of(each) {
            frames.fetch_add(1, Relaxed);
        }
    }
}

#[inline(never)]
fn profile_test_spin_inner(stop: &AtomicBool) -> u64 {
    let mut sum = 0u64;
    while !stop.load(Relaxed) {
        for i in 0..2000u64 {
            sum = std::hint::black_box(sum.wrapping_mul(31).wrapping_add(i));
        }
    }
    sum
}

#[inline(never)]
fn profile_test_spins(stop: &AtomicBool) -> u64 {
    std::hint::black_box(profile_test_spin_inner(stop)).wrapping_add(1)
}

#[inline(never)]
fn profile_test_sleeps(stop: &AtomicBool) -> u64 {
    let mut naps = 0;
    while !stop.load(Relaxed) {
        std::thread::sleep(Duration::from_millis(5));
        naps = std::hint::black_box(naps + 1);
    }
    naps
}

#[inline(never)]
fn profile_test_locks(lock: &Mutex<u64>) -> u64 {
    let mut held = lock.lock().unwrap();
    *held += 1;
    std::hint::black_box(*held)
}

#[inline(never)]
fn profile_test_deep(left: u32, stop: &AtomicBool) -> u64 {
    // A frame of a kilobyte, so a hundred of them pass any small limit.
    let mut room = [0u64; 128];
    room[left as usize % 128] = u64::from(left);
    let room = std::hint::black_box(room);
    let below = if left == 0 {
        profile_test_sleeps(stop)
    } else {
        profile_test_deep(left - 1, stop)
    };
    std::hint::black_box(below.wrapping_add(room[3]))
}

/// Whether `address` is committed code.
fn executable(address: u64) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: a zeroed MEMORY_BASIC_INFORMATION is valid; the query reads
    // the address space's bookkeeping, not `address`.
    unsafe {
        let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        VirtualQuery(address as *const _, &mut info, size_of_val(&info)) != 0
            && info.State == MEM_COMMIT
            && info.Protect & 0xf0 != 0
            && info.Protect & 0x100 == 0
    }
}

fn own(role: &RoleSummary, what: &str) -> u64 {
    role.functions
        .iter()
        .filter(|f| f.0.contains(what))
        .map(|f| f.1)
        .sum()
}

fn with(role: &RoleSummary, what: &str) -> u64 {
    role.functions
        .iter()
        .filter(|f| f.0.contains(what))
        .map(|f| f.2)
        .max()
        .unwrap_or(0)
}

fn role(report: &Report, role: Role) -> &RoleSummary {
    report
        .roles
        .iter()
        .find(|r| r.role == role)
        .unwrap_or_else(|| panic!("no {role:?} in\n{}", report.text))
}

/// A busy loop in one function, a sleep in another, a wait for a lock in
/// a third: the report gives each thread's time to the right one, as
/// running or as waiting, and per frame.
#[test]
fn time_goes_to_the_function_that_spent_it() {
    static PRESENTS: AtomicU64 = AtomicU64::new(0);
    let stop = Arc::new(AtomicBool::new(false));
    let lock = Arc::new(Mutex::new(0u64));
    let held = lock.lock().unwrap();
    let (spinning, a) = thread({
        let stop = stop.clone();
        move || {
            std::hint::black_box(profile_test_spins(&stop));
        }
    });
    let (sleeping, b) = thread({
        let stop = stop.clone();
        move || {
            std::hint::black_box(profile_test_sleeps(&stop));
        }
    });
    let (locked, c) = thread({
        let lock = lock.clone();
        move || {
            std::hint::black_box(profile_test_locks(&lock));
        }
    });
    std::thread::sleep(Duration::from_millis(50));

    let mut sampler = Sampler::new(config(1000));
    sampler.presents = &PRESENTS;
    sampler.follow(spinning, Role::Submit, null_mut(), Some("spins".into()));
    sampler.follow(sleeping, Role::Record, null_mut(), Some("sleeps".into()));
    sampler.follow(locked, Role::Wide, null_mut(), Some("locks".into()));
    assert_eq!(sampler.threads.len(), 3);
    assert!(
        sampler.threads.iter().all(|t| t.low != 0 && t.low < t.high),
        "stack bounds"
    );
    sample(
        &mut sampler,
        Duration::from_millis(1500),
        Duration::from_millis(1),
        &PRESENTS,
        20,
    );
    let report = sampler.report();
    stop.store(true, Relaxed);
    drop(held);
    for running in [a, b, c] {
        running.join().unwrap();
    }
    println!("{}", report.text);
    assert!(sampler.presented >= 20, "{} frames", sampler.presented);
    assert!(
        sampler.symbols.as_ref().is_some_and(|s| s.pdb.0),
        "the test's PDB was not found"
    );

    // The busy loop: all of it in the inner function, called from the outer.
    let spins = role(&report, Role::Submit);
    assert!(spins.wall >= 1_200_000, "{} us sampled", spins.wall);
    // (An unoptimised build calls the loop's own pieces; an optimised one
    // has them inside it.)
    let inner = with(spins, "profile_test_spin_inner");
    assert!(
        inner * 100 >= spins.wall * 95,
        "inner {inner} of {}",
        spins.wall
    );
    assert!(with(spins, "profile_test_spins") * 100 >= spins.wall * 95);
    assert!(own(spins, "profile_test_spins") * 100 <= spins.wall * 5);
    assert!(
        spins.waiting * 100 <= spins.wall * 5,
        "waiting {}",
        spins.waiting
    );
    // Every sample is some function's own time, once.
    assert_eq!(spins.functions.iter().map(|f| f.1).sum::<u64>(), spins.wall);

    // The sleep: waiting, for the function that slept.
    let sleeps = role(&report, Role::Record);
    assert!(
        sleeps.waiting * 100 >= sleeps.wall * 85,
        "{} of {}",
        sleeps.waiting,
        sleeps.wall
    );
    let (kind, caller, time) = &sleeps.waits[0];
    assert!(
        kind == "sleep" && caller.contains("profile_test_sleeps"),
        "{kind}, {caller}"
    );
    assert!(time * 100 >= sleeps.waiting * 95);

    // The lock: waiting, for the function that wanted it.
    let locks = role(&report, Role::Wide);
    assert!(
        locks.waiting * 100 >= locks.wall * 95,
        "{} of {}",
        locks.waiting,
        locks.wall
    );
    let (kind, caller, _) = &locks.waits[0];
    assert!(
        kind == "lock (ours)" && caller.contains("profile_test_locks"),
        "{kind}, {caller}"
    );

    // Per frame, and the stacks for a flame graph: outer before inner.
    assert!(report.text.contains("ms a frame"));
    let stack = report
        .folded
        .lines()
        .find(|l| l.starts_with("submit;") && l.contains("profile_test_spin_inner"))
        .unwrap_or_else(|| panic!("{}", report.folded));
    let (outer, inner) = (
        stack.find("profile_test_spins").unwrap(),
        stack.find("profile_test_spin_inner").unwrap(),
    );
    assert!(outer < inner, "{stack}");
    // The thread that waited the whole time was suspended once at most a
    // few times: it had not run since the look before.
    let waiting = sampler.threads.iter().find(|t| t.id == locked).unwrap();
    assert!(
        waiting.reused * 10 >= waiting.looks * 9,
        "{} of {}",
        waiting.reused,
        waiting.looks
    );
}

/// A stack deeper than is kept, and one longer than is copied: the
/// innermost frames are still named, and the stack is marked as cut.
#[test]
fn deep_stacks_are_cut_not_lost() {
    let stop = Arc::new(AtomicBool::new(false));
    let (deep, running) = thread({
        let stop = stop.clone();
        move || {
            std::hint::black_box(profile_test_deep(150, &stop));
        }
    });
    std::thread::sleep(Duration::from_millis(50));
    for (depth, stack) in [(24, 128 << 10), (MAX_DEPTH, 8 << 10)] {
        static PRESENTS: AtomicU64 = AtomicU64::new(0);
        let mut settings = config(500);
        (settings.depth, settings.stack, settings.reuse) = (depth, stack, false);
        let mut sampler = Sampler::new(settings);
        sampler.presents = &PRESENTS;
        sampler.follow(deep, Role::Busy, null_mut(), None);
        sample(
            &mut sampler,
            Duration::from_millis(300),
            Duration::from_millis(2),
            &PRESENTS,
            0,
        );
        let report = sampler.report();
        let thread = &sampler.threads[0];
        assert!(
            thread.looks > 20 && thread.missed == 0,
            "{} looks",
            thread.looks
        );
        assert_eq!(
            thread.cut, thread.looks,
            "depth {depth}, {stack} bytes copied"
        );
        let busy = role(&report, Role::Busy);
        assert!(
            with(busy, "[frames not kept]") * 100 >= busy.wall * 99,
            "{}",
            report.text
        );
        assert!(
            with(busy, "profile_test_sleeps") * 100 >= busy.wall * 90,
            "{}",
            report.text
        );
        assert!(report.text.contains("ms a second"));
    }
    stop.store(true, Relaxed);
    running.join().unwrap();
}

/// Registers and stack bytes that mean nothing, at addresses inside real
/// code: the walk stops, and reads nothing outside its copy (a read
/// elsewhere would end the test with an access violation).
#[test]
fn stacks_that_mean_nothing_are_walked_without_a_fault() {
    let mut symbols = Symbols::new(false);
    symbols.refresh();
    let modules: Vec<(u64, u64)> = symbols.modules.iter().map(|m| (m.base, m.end)).collect();
    assert!(modules.len() > 3);
    let mut sampler = Sampler::new(config(1000));
    // SAFETY: a plain query.
    let me = unsafe { GetCurrentThreadId() };
    // A thread entry is all the walk needs; this one is never suspended.
    sampler.follow(me, Role::Busy, null_mut(), None);
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    // Return instructions (bytes that read as one) in the modules' code.
    let mut returns = Vec::new();
    while returns.len() < 20_000 {
        let r = next();
        let (base, end) = modules[(r >> 32) as usize % modules.len()];
        let at = base + 0x1000 + r % (end - base - 0x1000).max(1);
        if !executable(at) {
            continue;
        }
        // SAFETY: committed code of a loaded module, as just asked, to
        // the end of its page.
        let bytes =
            unsafe { std::slice::from_raw_parts(at as *const u8, 0x1000 - (at as usize & 0xfff)) };
        if let Some(ret) = bytes.iter().skip(16).position(|&b| b == 0xc3) {
            returns.push(at + 16 + ret as u64);
        }
    }
    let limit = sampler.config.stack;
    let (mut walked, mut frames) = (0u64, 0u64);
    let rounds = env_number("VICTORY_PROFILE_TEST_WALKS").map_or(60_000, |n| n as u64);
    for round in 0..rounds {
        let got = (next() as usize % limit) & !7;
        // A pretended stack somewhere, or the thread's own range.
        let rsp = if round.is_multiple_of(2) {
            (0x7000_0000_0000u64 + (next() & 0xffff_fff0)) as usize
        } else {
            sampler.threads[0].low + 0x1000 + (next() as usize & 0xff8)
        };
        let code = |r: u64| {
            if r.is_multiple_of(3) {
                // A few bytes before a return: where functions end.
                return returns[(r >> 32) as usize % returns.len()] - (r >> 8 & 15);
            }
            let (base, end) = modules[(r >> 32) as usize % modules.len()];
            base + 0x1000 + r % (end - base - 0x1000).max(1)
        };
        // The copy: words that are nothing, stack addresses, code addresses.
        for at in (0..got).step_by(8) {
            let r = next();
            let word = match r % 4 {
                0 => r,
                1 => (rsp + (next() as usize % (got + 4096))) as u64,
                2 => code(next()),
                _ => r & 0xffff,
            };
            // SAFETY: inside the copy.
            unsafe {
                sampler
                    .copy
                    .add((rsp & 15) + at)
                    .cast::<u64>()
                    .write_unaligned(word)
            };
        }
        let end = (rsp & 15) + got;
        if end < sampler.dirty {
            // SAFETY: inside the copy.
            unsafe { sampler.copy.add(end).write_bytes(0, sampler.dirty - end) };
        }
        sampler.dirty = end;
        let context = &mut sampler.context.0;
        for register in [
            &mut context.Rax,
            &mut context.Rbx,
            &mut context.Rcx,
            &mut context.Rdx,
            &mut context.Rbp,
            &mut context.Rsi,
            &mut context.Rdi,
            &mut context.R8,
            &mut context.R9,
            &mut context.R10,
            &mut context.R11,
            &mut context.R12,
            &mut context.R13,
            &mut context.R14,
            &mut context.R15,
        ] {
            let r = next();
            *register = match r % 3 {
                0 => r,
                1 => (rsp + (next() as usize % (got + 4096))) as u64,
                _ => r & 0xfff,
            };
        }
        context.Rsp = rsp as u64;
        context.Rip = code(next());
        let (count, _, used) = sampler.walk(0, got);
        assert!(used <= got + 8, "{used} of {got}");
        walked += 1;
        frames += count as u64;
    }
    println!("{walked} walks of stacks that mean nothing, {frames} frames");
    assert!(frames > walked);
}

/// The walk of another thread's copied stack names the same callers as
/// the system's own walk of that thread by itself.
#[test]
fn the_walk_in_the_copy_is_the_systems_walk() {
    use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
    let (said, hears) = mpsc::channel();
    let (go, wait) = mpsc::channel::<()>();
    #[inline(never)]
    fn profile_test_parked(said: &mpsc::Sender<Vec<u64>>, wait: &mpsc::Receiver<()>) -> u64 {
        let mut own = [null_mut(); 32];
        // SAFETY: writes at most 32 return addresses into `own`.
        let n = unsafe { RtlCaptureStackBackTrace(0, 32, own.as_mut_ptr(), null_mut()) };
        said.send(own[..usize::from(n)].iter().map(|&a| a as u64).collect())
            .unwrap();
        wait.recv().ok();
        std::hint::black_box(u64::from(n))
    }
    let (parked, running) = thread(move || {
        std::hint::black_box(profile_test_parked(&said, &wait));
    });
    let own = hears.recv().unwrap();
    std::thread::sleep(Duration::from_millis(50));
    let mut sampler = Sampler::new(config(1000));
    sampler.follow(parked, Role::Busy, null_mut(), None);
    let (got, _) = sampler.capture(0).expect("the thread is looked at");
    let (frames, whole, used) = sampler.walk(0, got);
    assert!(used > 64 && used <= got, "{used} of {got} bytes");
    assert_eq!(sampler.refused, 0, "a frame of a real stack did not fit");
    let walked: Vec<u64> = sampler.frames[..frames].to_vec();
    go.send(()).unwrap();
    running.join().unwrap();
    assert!(whole, "{frames} frames");
    // The system's walk starts in the function that asked; ours deeper, in
    // the wait. From that function's caller on they are the same calls
    // (ours keeps the byte before each return address).
    let callers: Vec<u64> = own[1..].iter().map(|a| a - 1).collect();
    assert!(callers.len() >= 3, "{own:x?}");
    let at = walked
        .iter()
        .position(|&a| a == callers[0])
        .unwrap_or_else(|| panic!("{walked:x?} {callers:x?}"));
    assert_eq!(
        &walked[at..],
        &callers[..],
        "ours {walked:x?}, the system's {own:x?}"
    );
}

/// A word that is no address. Given back by the unwinder as a return
/// address it says which word of the copy that was (its low bits), and
/// anything read through one faults.
const TAG: u64 = 0x5a5a_0000_0000_0000;
/// A register that points nowhere.
const NOWHERE: u64 = 0x6b6b_0000_dead_0000;

/// Unwind data of the pretended functions, by where it lies in their
/// ground: a frame of 40 bytes; the same with `rbp` as the frame register,
/// set 8 bytes into the function; the same, set 240 bytes in; no frame at
/// all; a frame that begins with a push of the stack pointer; a frame of 40
/// bytes with `rbp` saved 3 MiB above it.
const FRAME_40: u32 = 0x100;
const FRAME_RBP: u32 = 0x110;
const FRAME_RBP_LATE: u32 = 0x120;
const NO_FRAME: u32 = 0x130;
const PUSHES_RSP: u32 = 0x140;
const SAVES_FAR: u32 = 0x150;

fn put(at: u64, bytes: &[u8]) {
    // SAFETY: the callers' ground.
    unsafe { (at as *mut u8).copy_from_nonoverlapping(bytes.as_ptr(), bytes.len()) };
}

/// Ground for pretended functions: a page with their unwind data, `pages`
/// pages for their code after it, and then a page that cannot be read.
fn ground(pages: usize) -> u64 {
    use windows_sys::Win32::System::Memory::PAGE_NOACCESS;
    // SAFETY: fresh address space, kept for the process's life, and all
    // but its last page committed.
    let ground = unsafe {
        let all = VirtualAlloc(null(), (pages + 2) << 12, MEM_RESERVE, PAGE_NOACCESS);
        assert!(!all.is_null());
        VirtualAlloc(all, (pages + 1) << 12, MEM_COMMIT, PAGE_READWRITE) as u64
    };
    assert!(ground != 0);
    let data = |at: u32, bytes: &[u8]| put(ground + u64::from(at), bytes);
    data(FRAME_40, &[0x01, 0x04, 0x01, 0x00, 0x04, 0x42, 0x00, 0x00]);
    data(FRAME_RBP, &[0x01, 0x08, 0x02, 0x05, 0x08, 0x03, 0x04, 0x42]);
    data(
        FRAME_RBP_LATE,
        &[0x01, 0xf0, 0x02, 0x05, 0xf0, 0x03, 0x04, 0x42],
    );
    data(NO_FRAME, &[0x01, 0x00, 0x00, 0x00]);
    data(
        PUSHES_RSP,
        &[0x01, 0x01, 0x01, 0x00, 0x01, 0x40, 0x00, 0x00],
    );
    data(
        SAVES_FAR,
        &[
            0x01, 0x04, 0x04, 0x00, 0x04, 0x55, 0x00, 0x00, 0x30, 0x00, 0x04, 0x42,
        ],
    );
    ground
}

/// Fills the first `got` bytes of the sampler's copy with [`TAG`]s, as the
/// copy of a stack whose stack pointer is a multiple of 16: where that
/// stack begins and ends in the copy, and where the zeroes after it end.
fn tagged(sampler: &mut Sampler, got: usize) -> (usize, usize, usize) {
    for word in 0..got / 8 {
        // SAFETY: inside the copy.
        unsafe {
            sampler
                .copy
                .cast::<u64>()
                .add(word)
                .write(TAG + word as u64)
        };
    }
    sampler.dirty = sampler.dirty.max(got);
    let start = sampler.copy as usize;
    (start, start + got, start + sampler.room)
}

/// Every general register but the stack pointer.
fn registers(context: &mut CONTEXT) -> [&mut u64; 15] {
    [
        &mut context.Rax,
        &mut context.Rcx,
        &mut context.Rdx,
        &mut context.Rbx,
        &mut context.Rbp,
        &mut context.Rsi,
        &mut context.Rdi,
        &mut context.R8,
        &mut context.R9,
        &mut context.R10,
        &mut context.R11,
        &mut context.R12,
        &mut context.R13,
        &mut context.R14,
        &mut context.R15,
    ]
}

/// A thread standing `lead` bytes into a pretended function of `ground`
/// with the unwind data `info`. The function goes on with `code`, of which
/// `own` bytes are the function's: the rest lies after its end.
#[derive(Clone, Copy)]
struct Stand<'a> {
    ground: u64,
    info: u32,
    lead: usize,
    code: &'a [u8],
    own: usize,
    rsp: usize,
    rbp: u64,
}

impl Stand<'_> {
    /// Writes the function and the thread's registers: the function's
    /// entry. Every register but the stack pointer and `rbp` points
    /// nowhere.
    fn set(&self, context: &mut CONTEXT) -> [u32; 3] {
        let at = self.ground + 0x1000;
        // SAFETY: the ground's code.
        unsafe { (at as *mut u8).write_bytes(0x90, self.lead) };
        put(at + self.lead as u64, self.code);
        for (n, register) in registers(context).into_iter().enumerate() {
            *register = NOWHERE + n as u64;
        }
        context.Rsp = self.rsp as u64;
        context.Rbp = self.rbp;
        context.Rip = at + self.lead as u64;
        [0x1000, 0x1000 + (self.lead + self.own) as u32, self.info]
    }

    /// Whether the walk takes the step.
    fn fits(&self, context: &mut CONTEXT, (start, end, limit): (usize, usize, usize)) -> bool {
        let entry = self.set(context);
        // SAFETY: the pretended function's entry, in its ground.
        unsafe { frame_fits(self.ground, &entry, context, start, end, limit) }
    }
}

/// What the walk lets the unwinder do where a thread stands at a
/// function's last instructions, which the unwinder runs itself.
///
/// First the cases by name: the one that was caught (in rpcrt4, the second
/// byte of a `pop r12` reads as `pop rsp`, and the `ret` behind the `pop`s
/// has a function entry of its own: the walk took the bytes past its entry
/// for nothing, the unwinder read them) and its kin. Then the unwinder as
/// the judge: function ends of every shape, and whatever step the walk
/// takes is run and must have taken its return address from the copy. A
/// step that reads elsewhere ends the test with an access violation: the
/// copy's words are no addresses, and nothing can be read for two
/// gigabytes around it.
#[test]
fn a_function_end_is_stepped_through_only_inside_the_copy() {
    let (image, wide) = (ground(1), ground(2));
    let mut sampler = Sampler::new(config(1000));
    let got = 0x1000;
    let bounds @ (start, end, limit) = tagged(&mut sampler, got);
    let (mid, inside) = (start + 0x200, (start + 0x400) as u64);
    // SAFETY: a zeroed CONTEXT is valid.
    let mut context = Box::new(Aligned(unsafe { std::mem::zeroed() }));
    let context = &mut context.0;
    let plain = Stand {
        ground: image,
        info: FRAME_40,
        lead: 16,
        code: &[],
        own: 0,
        rsp: mid,
        rbp: inside,
    };
    let mut many = vec![0x5b; 65];
    many.push(0xc3);
    let cases = [
        (
            "pop rsp; pop rdi; pop rbx, and the ret after the function's entry",
            false,
            Stand {
                code: &[0x5c, 0x5f, 0x5b, 0xc3],
                own: 3,
                ..plain
            },
        ),
        (
            "the same inside one entry",
            false,
            Stand {
                code: &[0x5c, 0x5f, 0x5b, 0xc3],
                own: 4,
                ..plain
            },
        ),
        (
            "pop r12; pop rdi; pop rbx, and the ret after the function's entry",
            true,
            Stand {
                code: &[0x41, 0x5c, 0x5f, 0x5b, 0xc3],
                own: 4,
                ..plain
            },
        ),
        (
            "add rsp, 1 GiB, and the ret after the function's entry",
            false,
            Stand {
                code: &[0x48, 0x81, 0xc4, 0, 0, 0, 0x40, 0xc3],
                own: 7,
                ..plain
            },
        ),
        (
            "add rsp, -128 at the copy's first word; pop rbx; a return behind a prefix",
            false,
            Stand {
                code: &[0x48, 0x83, 0xc4, 0x80, 0x5b, 0xf2, 0xc3, 0xcc],
                own: 7,
                rsp: start,
                ..plain
            },
        ),
        (
            "pop rsp; a return behind a prefix",
            false,
            Stand {
                code: &[0x5c, 0xf2, 0xc3, 0xcc],
                own: 3,
                ..plain
            },
        ),
        (
            "lea rsp, [rbp + 16] with rbp nowhere and not yet the frame register; ret after the entry",
            false,
            Stand {
                info: FRAME_RBP_LATE,
                code: &[0x48, 0x8d, 0x65, 0x10, 0xc3],
                own: 4,
                rbp: NOWHERE,
                ..plain
            },
        ),
        (
            "lea rsp, [rbp] with rbp eight bytes below the end of all addresses; ret",
            false,
            Stand {
                info: FRAME_RBP_LATE,
                code: &[0x48, 0x8d, 0x65, 0x00, 0xc3, 0xcc],
                own: 5,
                rbp: u64::MAX - 7,
                ..plain
            },
        ),
        (
            "add rsp, 8; pop rbx; ret, in the middle of the copy",
            true,
            Stand {
                code: &[0x48, 0x83, 0xc4, 0x08, 0x5b, 0xc3],
                own: 6,
                ..plain
            },
        ),
        (
            "the same at the copy's last word",
            false,
            Stand {
                code: &[0x48, 0x83, 0xc4, 0x08, 0x5b, 0xc3],
                own: 6,
                rsp: end - 8,
                ..plain
            },
        ),
        (
            "65 pops; ret",
            false,
            Stand {
                code: &many,
                own: 66,
                ..plain
            },
        ),
        (
            "pop rbx; ret as the last bytes before a page that cannot be read",
            false,
            Stand {
                lead: 0x1000 - 2,
                code: &[0x5b, 0xc3],
                own: 2,
                ..plain
            },
        ),
        (
            "pop rbx as a page's last byte, the ret on the next page, which can be read",
            true,
            Stand {
                ground: wide,
                lead: 0x1000 - 1,
                code: &[0x5b, 0xc3, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc],
                own: 1,
                ..plain
            },
        ),
        (
            "unwind data that pushes the stack pointer",
            false,
            Stand {
                info: PUSHES_RSP,
                code: &[0x90, 0x90, 0xcc],
                own: 2,
                ..plain
            },
        ),
        (
            "unwind data that saves a register 3 MiB above the frame",
            false,
            Stand {
                info: SAVES_FAR,
                code: &[0x90, 0x90, 0xcc],
                own: 2,
                ..plain
            },
        ),
    ];
    let mut wrong = Vec::new();
    for (what, expect, stand) in &cases {
        // A sum that leaves the address space panics in a test build.
        let fits =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| stand.fits(context, bounds)));
        if fits.as_ref().ok() != Some(expect) {
            wrong.push(format!("{what}: {fits:?}, should be {expect}"));
        }
    }
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));

    // The unwinder as the judge.
    let step = |stand: &Stand, context: &mut CONTEXT| -> Option<u64> {
        let entry = stand.set(context);
        // SAFETY: the pretended function's entry, in its ground.
        if !unsafe { frame_fits(stand.ground, &entry, context, start, end, limit) } {
            return None;
        }
        let (mut data, mut frame) = (null_mut(), 0);
        // SAFETY: the entry and its unwind data are the ground's, the
        // context is aligned, and what the step reads is in the copy: if
        // not, this is where the test ends.
        unsafe {
            RtlVirtualUnwind(
                UNW_FLAG_NHANDLER,
                stand.ground,
                context.Rip,
                entry.as_ptr().cast(),
                context,
                &mut data,
                &mut frame,
                null_mut(),
            )
        };
        let from = context.Rip;
        // From a word of the copy, or from the zeroes after it.
        assert!(
            from == 0 || from & !0xffff == TAG && from - TAG < (got / 8) as u64,
            "{:02x?} ({} bytes the function's) with unwind data {:#x}, rsp at +{:#x}, rbp {:#x}: \
             the return address came from {from:#x}",
            stand.code,
            stand.own,
            stand.info,
            stand.rsp - start,
            stand.rbp
        );
        Some(from)
    };
    // Across the page: the unwinder reads the `ret` on the next page, pops
    // one word and returns through the next.
    let across = cases
        .iter()
        .find(|c| c.2.ground == wide)
        .expect("the case across a page");
    assert_eq!(step(&across.2, context), Some(TAG + 0x200 / 8 + 1));
    let adjusts: [&[u8]; 13] = [
        &[],
        &[0x48, 0x83, 0xc4, 0x08],
        &[0x48, 0x83, 0xc4, 0x80],
        &[0x48, 0x83, 0xc4, 0x78],
        &[0x48, 0x81, 0xc4, 0x00, 0x01, 0x00, 0x00],
        &[0x48, 0x81, 0xc4, 0x00, 0x00, 0x00, 0x40],
        &[0x48, 0x81, 0xc4, 0x00, 0xf0, 0xff, 0xff],
        &[0x48, 0x8d, 0x65, 0x10],
        &[0x48, 0x8d, 0x65, 0xf0],
        &[0x48, 0x8d, 0xa5, 0x00, 0x01, 0x00, 0x00],
        &[0x48, 0x8d, 0xa5, 0x00, 0x00, 0x00, 0x40],
        &[0x49, 0x8d, 0x65, 0x10],
        &[0x48, 0x8d, 0x66, 0x10],
    ];
    let pops: [&[u8]; 8] = [
        &[],
        &[0x5b],
        &[0x5d, 0x5b],
        &[0x41, 0x5c],
        &[0x5c],
        &[0x41, 0x5c, 0x5c],
        &[0x44, 0x5c],
        &[0x5f, 0x5c, 0x5b],
    ];
    let leaves: [&[u8]; 10] = [
        &[0xc3],
        &[0xc2, 0x08, 0x00],
        &[0xf3, 0xc3],
        &[0xf2, 0xc3],
        &[0xeb, 0x40],
        &[0xe9, 0x00, 0x10, 0x00, 0x00],
        &[0xff, 0x25, 0x00, 0x00, 0x00, 0x00],
        &[0x48, 0xff, 0xe0],
        &[0x90],
        &[0xcc],
    ];
    let (mut taken, mut refused) = (0u64, 0u64);
    let mut code = Vec::new();
    for info in [FRAME_40, FRAME_RBP, FRAME_RBP_LATE] {
        for (adjust, pop, leave) in adjusts
            .iter()
            .flat_map(|a| pops.iter().map(move |p| (a, p)))
            .flat_map(|(a, p)| leaves.iter().map(move |l| (a, p, l)))
        {
            code.clear();
            code.extend_from_slice(adjust);
            code.extend_from_slice(pop);
            let before = code.len();
            code.extend_from_slice(leave);
            let whole = code.len();
            code.extend_from_slice(&[0xcc; 8]);
            // The function ends after the leaving instruction, before it,
            // or one byte in.
            for own in [whole, before, 1] {
                if own == 0 {
                    continue;
                }
                for rsp in [start, mid, end - 8] {
                    for rbp in [inside, NOWHERE, end as u64] {
                        let stand = Stand {
                            ground: image,
                            info,
                            lead: 16,
                            code: &code,
                            own,
                            rsp,
                            rbp,
                        };
                        match step(&stand, context) {
                            Some(_) => taken += 1,
                            None => refused += 1,
                        }
                    }
                }
            }
        }
    }
    println!("{taken} function ends stepped through by the unwinder, {refused} refused");
    assert!(taken > 10_000 && refused > 10_000, "{taken} {refused}");
}

/// The game's shape of it. A thread stands in code without unwind data (the
/// title's is such): the walk takes the first word of its stack for its
/// return address, and that word is none. Here it points into the last
/// instructions of a function whose `ret` has an entry of its own (the
/// system's modules and the graphics driver have such functions), one
/// byte into a `pop r12`: the walk ends there, counted, and the unwinder is
/// not let at the stack.
#[test]
fn a_guessed_return_address_at_a_function_end_ends_the_walk() {
    use windows_sys::Win32::System::Diagnostics::Debug::{
        RtlAddFunctionTable, RtlDeleteFunctionTable,
    };
    let image = ground(1);
    // Sixteen bytes of nothing, then pop r12; pop rdi; pop rbx | ret.
    put(image + 0x1000, &[0x90; 16]);
    put(image + 0x1010, &[0x41, 0x5c, 0x5f, 0x5b, 0xc3]);
    let table = (image + 0x800) as *mut [u32; 3];
    // SAFETY: two entries' room in the ground's first page; the system is
    // told of them, and they stay until it is told otherwise below.
    unsafe {
        table.write([0x1000, 0x1014, FRAME_40]);
        table.add(1).write([0x1014, 0x1015, NO_FRAME]);
        assert!(RtlAddFunctionTable(table.cast(), 2, image));
    }
    let mut sampler = Sampler::new(config(1000));
    // SAFETY: a plain query.
    let me = unsafe { GetCurrentThreadId() };
    // A thread entry is all the walk needs; this one is never suspended.
    sampler.follow(me, Role::Busy, null_mut(), None);
    let got = 1024;
    let (start, end, limit) = tagged(&mut sampler, got);
    // A pretended stack, and code the system knows no function for.
    let (lo, title) = (0x7000_1234_5000u64, image + 0x1800);
    let stands = |sampler: &mut Sampler, guessed: u64| {
        // SAFETY: the copy's first word.
        unsafe { sampler.copy.cast::<u64>().write(guessed) };
        let context = &mut sampler.context.0;
        for (n, register) in registers(context).into_iter().enumerate() {
            *register = NOWHERE + n as u64;
        }
        context.Rsp = lo;
        context.Rip = title;
    };
    // What the walk asks before it lets the unwinder step, by itself first:
    // where the check says yes to this frame, the unwinder pops the stack
    // pointer from a word of the stack and reads through it.
    stands(&mut sampler, image + 0x1011);
    let mut second = Aligned(sampler.context.0);
    second.0.Rip = image + 0x1011;
    second.0.Rsp = (start + 8) as u64;
    // SAFETY: the function's entry, as the system would look it up.
    let fits = unsafe { frame_fits(image, table, &second.0, start, end, limit) };
    assert!(
        !fits,
        "a pop of the stack pointer before a ret after the function's entry"
    );
    let (frames, whole, _) = sampler.walk(0, got);
    assert_eq!((frames, whole, sampler.refused), (2, false, 1));
    assert_eq!(sampler.frames[..2], [title, image + 0x1010]);
    // The instruction's first byte is a function end like any other: three
    // words popped, and the return address behind them (none: the stack's
    // last frame).
    stands(&mut sampler, image + 0x1010);
    // SAFETY: the copy's fifth word.
    unsafe { sampler.copy.cast::<u64>().add(4).write(0) };
    let (frames, whole, used) = sampler.walk(0, got);
    assert_eq!(
        (frames, whole, sampler.refused),
        (2, true, 1),
        "{used} bytes"
    );
    // SAFETY: the table registered above.
    unsafe { RtlDeleteFunctionTable(table.cast()) };
}

/// The function table of the module loaded at `base`: (start, end, unwind
/// data) of each of its functions, as offsets from `base`.
fn functions_of(base: u64) -> &'static [[u32; 3]] {
    // SAFETY: the headers of a module that is loaded, and the table of
    // functions they name.
    unsafe {
        let pe = base + u64::from(((base + 0x3c) as *const u32).read_unaligned());
        let (kind, tables) = (
            ((pe + 0x18) as *const u16).read_unaligned(),
            ((pe + 0x84) as *const u32).read_unaligned(),
        );
        if kind != 0x20b || tables < 4 {
            return &[];
        }
        let [at, size] = ((pe + 0x88 + 3 * 8) as *const [u32; 2]).read_unaligned();
        if at == 0 || !at.is_multiple_of(4) {
            return &[];
        }
        std::slice::from_raw_parts(
            (base + u64::from(at)) as *const [u32; 3],
            size as usize / 12,
        )
    }
}

/// The walk from each of the last bytes of the loaded modules' functions,
/// where the unwinder runs the instructions it finds: at every function
/// whose end is followed by what the unwinder takes for the end of one (a
/// return, a jump, a prefix of one; the case that was caught is a `ret`
/// with a function entry of its own), and at every 97th of the others
/// (`VICTORY_PROFILE_TEST_ENDS=all`: at all of them). The stack's words
/// are no addresses, the registers point nowhere, into the stack or at its
/// last word: a step that reads through any of them ends the test with an
/// access violation.
#[test]
fn the_loaded_modules_function_ends_are_walked_without_a_fault() {
    use windows_sys::Win32::Foundation::FreeLibrary;
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GetModuleHandleExW,
    };
    let mut symbols = Symbols::new(false);
    symbols.refresh();
    let modules: Vec<u64> = symbols.modules.iter().map(|m| m.base).collect();
    assert!(modules.len() > 3);
    let mut sampler = Sampler::new(config(1000));
    // SAFETY: a plain query.
    let me = unsafe { GetCurrentThreadId() };
    // A thread entry is all the walk needs; this one is never suspended.
    sampler.follow(me, Role::Busy, null_mut(), None);
    let got = 2048;
    tagged(&mut sampler, got);
    let lo = 0x7000_1234_5000u64;
    let all = std::env::var("VICTORY_PROFILE_TEST_ENDS").is_ok_and(|v| v == "all");
    let (mut walks, mut ends, mut returns, mut held) = (0u64, 0u64, 0u64, 0u64);
    for &base in &modules {
        // Held while its code is read: its last user may be letting go of it.
        let mut module = null_mut();
        // SAFETY: asks for the module at an address; the handle is ours
        // to give back.
        let found = unsafe {
            GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
                base as *const u16,
                &mut module,
            )
        };
        if found == 0 {
            continue;
        }
        held += 1;
        for (n, &[begin, end, _]) in functions_of(base).iter().enumerate() {
            let after = base + u64::from(end);
            if end <= begin
                || (after - 1) >> 12 != (after + 3) >> 12
                    && !(executable(after) && executable(after + 3))
            {
                continue;
            }
            // SAFETY: code of a module held loaded, on the page of the
            // function's last byte or on one just asked about.
            let next = unsafe { (after as *const [u8; 2]).read_unaligned() };
            let leaves = matches!(next[0], 0xc3 | 0xc2 | 0xf2 | 0xf3 | 0xeb | 0xe9 | 0xff)
                || next[0] & 0xf0 == 0x40 && next[1] == 0xff;
            if !(all || leaves || n.is_multiple_of(97)) || !executable(after - 1) {
                continue;
            }
            ends += 1;
            returns += u64::from(matches!(next[0], 0xc3 | 0xc2));
            for back in 1..=u64::from((end - begin).min(16)) {
                for kind in 0..3u64 {
                    let context = &mut sampler.context.0;
                    for (r, register) in registers(context).into_iter().enumerate() {
                        *register = match kind {
                            0 => NOWHERE + r as u64,
                            1 => lo + 0x100 + 8 * r as u64,
                            _ => lo + got as u64 - 8,
                        };
                    }
                    context.Rsp = lo;
                    context.Rip = after - back;
                    let (_, _, used) = sampler.walk(0, got);
                    assert!(used <= got + 8, "{used} of {got}");
                    walks += 1;
                }
            }
        }
        // SAFETY: the handle taken above.
        unsafe { FreeLibrary(module) };
    }
    println!(
        "{walks} walks from the last bytes of {ends} functions of {held} modules ({returns} of \
         them end before a return that is not theirs); {} ended at a frame that did not fit",
        sampler.refused
    );
    assert!(walks > 10_000 && returns > 0, "{walks} walks, {returns}");
}

#[test]
fn names_say_what_waits_and_whose_code_it_is() {
    assert!(waits("ntdll!NtWaitForSingleObject"));
    assert!(waits("ntdll!ZwWaitForAlertByThreadId"));
    assert!(waits("ntdll!NtDelayExecution"));
    assert!(waits(
        "win32u!NtGdiDdDDIWaitForSynchronizationObjectFromCpu"
    ));
    assert!(!waits("ntdll!NtQueryVirtualMemory"));
    assert!(!waits("ntdll!NtYieldExecution"));
    assert!(!waits("victory_gpu::host::Host::submit"));
    assert_eq!(
        wait_kind(&[
            "ntdll!NtWaitForAlertByThreadId",
            "ntdll!RtlAcquireSRWLockExclusive"
        ]),
        "lock (SRW)"
    );
    assert_eq!(
        wait_kind(&[
            "ntdll!NtWaitForAlertByThreadId",
            "ntdll.dll+0x1230",
            "std::sys::sync::mutex::futex::Mutex::lock_contended"
        ]),
        "lock (ours)"
    );
    assert_eq!(
        wait_kind(&[
            "ntdll!NtWaitForAlertByThreadId",
            "std::sys::sync::condvar::futex::Condvar::wait"
        ]),
        "condition variable"
    );
    assert_eq!(
        wait_kind(&[
            "ntdll!NtWaitForSingleObject",
            "KERNELBASE!WaitForSingleObjectEx"
        ]),
        "event or handle"
    );
    assert_eq!(
        wait_kind(&["ntdll!NtDelayExecution", "KERNELBASE!SleepEx"]),
        "sleep"
    );
    assert_eq!(kind_of("nvwgf2umx.dll", false), Kind::Driver);
    assert_eq!(kind_of("ntdll.dll", false), Kind::System);
    assert_eq!(kind_of("d3d12core.dll", false), Kind::Direct3d);
    assert_eq!(
        kind_of("victory-image-0123456789abcdef.dll", false),
        Kind::Title
    );
    assert_eq!(kind_of("vcruntime140.dll", false), Kind::Other);
    assert_eq!(kind_of("victory.exe", true), Kind::Ours);
    assert_eq!(Role::of_name("victory-pipelines-3"), Some(Role::Pipelines));
    assert_eq!(Role::of_name("victory-wide-0"), Some(Role::Wide));
    assert_eq!(Role::of_name("victory-window"), None);
}

#[test]
fn times_are_classed_four_to_a_power_of_two() {
    assert_eq!(held_class(0), (0, 0));
    assert_eq!(held_class(3), (3, 3));
    assert_eq!(held_class(4), (8, 4));
    assert_eq!(held_class(7), (11, 7));
    assert_eq!(held_class(8), (12, 8));
    assert_eq!(held_class(9), (12, 8));
    assert_eq!(held_class(10), (13, 10));
    assert_eq!(held_class(20_000), (56, 16_384));
    let mut sampler = Sampler::new(config(1000));
    for ns in [1000, 20_000, 20_000, 20_000, 500_000] {
        sampler.held += 1;
        sampler.held_by[held_class(ns).0] += 1;
        sampler.held_longest = sampler.held_longest.max(ns);
    }
    // The middle one of five is a 20 us one: its class ends at 20.48.
    assert_eq!(sampler.held_within(0.5), 20.48);
    assert_eq!(sampler.held_within(0.99), 524.288);
}

#[test]
fn a_tree_keeps_each_call_site_once() {
    let mut tree = Tree::new();
    // Innermost first: 3 called by 2 called by 1.
    let a = tree.place(&[3, 2, 1], true, true);
    let b = tree.place(&[3, 2, 1], true, true);
    let c = tree.place(&[4, 2, 1], true, true);
    assert_eq!(a, b);
    assert_ne!(a, c);
    assert_eq!(tree.nodes.len(), 5);
    assert_eq!(tree.nodes[a as usize].parent, tree.nodes[c as usize].parent);
    // A cut stack hangs under the marker, not under the first frame.
    let cut = tree.place(&[3, 2, 1], false, true);
    assert_ne!(cut, a);
    assert_eq!(tree.nodes[1 + 4].address, CUT);
    // With no room, what is new goes to the one node for it.
    let nodes = tree.nodes.len();
    let full = tree.place(&[9, 8, 1], true, false);
    assert_eq!(tree.nodes[full as usize].address, FULL);
    assert_eq!(tree.nodes.len(), nodes + 1);
    assert_eq!(tree.place(&[3, 2, 1], true, false), a);
}

/// The hooks' own cost and the roles they give: a thread that submits is
/// followed as submitting once it has done so often enough.
#[test]
fn threads_are_followed_by_what_they_were_seen_doing() {
    STATE.store(ON, Relaxed);
    let stop = Arc::new(AtomicBool::new(false));
    let (submits, a) = thread({
        let stop = stop.clone();
        move || {
            for _ in 0..SUBMITS {
                seen(Seen::Submit);
            }
            for _ in 0..LIST_CALLS {
                seen(Seen::Record);
            }
            profile_test_sleeps(&stop);
        }
    });
    let (records, b) = thread({
        let stop = stop.clone();
        move || {
            seen(Seen::Submit);
            for _ in 0..LIST_CALLS {
                seen(Seen::Record);
            }
            profile_test_sleeps(&stop);
        }
    });
    let (named, c) = {
        let stop = stop.clone();
        let (said, hears) = mpsc::channel();
        let running = std::thread::Builder::new()
            .name("victory-wide-7".into())
            .spawn(move || {
                // SAFETY: a plain query.
                said.send(unsafe { GetCurrentThreadId() }).unwrap();
                profile_test_sleeps(&stop);
            })
            .unwrap();
        (hears.recv().unwrap(), running)
    };
    std::thread::sleep(Duration::from_millis(50));
    let mut settings = config(1000);
    settings.busy = 0;
    let mut sampler = Sampler::new(settings);
    sampler.rescan();
    let role_of = |id: u32| sampler.threads.iter().find(|t| t.id == id).map(|t| t.role);
    assert_eq!(role_of(submits), Some(Role::Submit));
    assert_eq!(role_of(records), Some(Role::Record));
    assert_eq!(role_of(named), Some(Role::Wide));
    assert!(sampler.threads.iter().all(|t| t.id != sampler.me));
    // A thread that ends is no longer looked at, and its place is free.
    stop.store(true, Relaxed);
    for running in [a, b, c] {
        running.join().unwrap();
    }
    sampler.rescan();
    sampler.rescan();
    assert!(
        sampler
            .threads
            .iter()
            .filter(|t| [submits, records, named].contains(&t.id))
            .all(|t| !t.alive)
    );
    assert!(
        KNOWN_THREADS
            .iter()
            .all(|k| ![submits, records].contains(&k.thread.load(Relaxed)))
    );
    sampler.tick();
}

/// The sampler's own thread, as the game runs it: it finds a worker by
/// its name and a busy thread by its work, and writes the report and the
/// stacks file when its time is up.
#[test]
fn the_sampler_finds_threads_and_writes_its_files() {
    let stop = Arc::new(AtomicBool::new(false));
    let named = {
        let stop = stop.clone();
        std::thread::Builder::new()
            .name("victory-pipelines-9".into())
            .spawn(move || {
                profile_test_sleeps(&stop);
            })
            .unwrap()
    };
    let (_, busy) = thread({
        let stop = stop.clone();
        move || {
            std::hint::black_box(profile_test_spins(&stop));
        }
    });
    let folder = std::env::temp_dir().join(format!("victory_profile_test_{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let mut settings = config(500);
    settings.out = folder.join("profile.txt");
    (settings.every, settings.length, settings.busy) = (1.2, Some(3.0), 2);
    let out = settings.out.clone();
    std::thread::spawn(move || run(settings)).join().unwrap();
    stop.store(true, Relaxed);
    named.join().unwrap();
    busy.join().unwrap();
    let text = std::fs::read_to_string(&out).unwrap();
    let mut stacks = out.clone().into_os_string();
    stacks.push(".folded");
    let folded = std::fs::read_to_string(&stacks).unwrap();
    let _ = std::fs::remove_dir_all(&folder);
    println!("{text}");
    assert!(text.contains("=== PIPELINE WORKERS"), "{text}");
    assert!(text.contains("victory-pipelines-9"));
    assert!(text.contains("=== OTHER BUSY THREADS"), "{text}");
    // The sleeping thread is seen sleeping: its wake-ups are on the same
    // clock as the sampler's ticks, and are not what is sampled.
    let pipelines = text.split("=== PIPELINE WORKERS").nth(1).unwrap();
    let waiting: f64 = pipelines
        .split("waiting ")
        .nth(1)
        .and_then(|rest| rest.split('(').nth(1))
        .and_then(|rest| rest.split(' ').next())
        .and_then(|share| share.parse().ok())
        .unwrap_or_else(|| panic!("{pipelines}"));
    assert!(
        waiting >= 93.0,
        "the sleeping thread waits {waiting} % of its time"
    );
    assert!(
        folded
            .lines()
            .any(|l| l.starts_with("busy;") && l.contains("profile_test_spin_inner")),
        "{folded}"
    );
    assert!(
        folded
            .lines()
            .any(|l| l.starts_with("pipelines;") && l.contains("profile_test_sleeps")),
        "{folded}"
    );
    // Each stack line ends in its microseconds.
    assert!(folded.lines().all(|l| {
        l.rsplit(' ')
            .next()
            .is_some_and(|n| n.parse::<u64>().is_ok())
    }));
    assert!(DONE.load(Relaxed));
}

/// Measures what the profiler costs the threads it looks at. Not a test
/// of anything: run it by name, in a release build:
/// `cargo test --profile diag -p victory-gpu --features diagnostics
/// profile::tests::what_looking_costs -- --ignored --nocapture`.
///
/// Eight threads do work that is counted, one to a core and above the
/// priority other programs run at, so that a busy machine does not
/// decide the result; rounds with and without the profiler alternate.
#[test]
#[ignore = "a measurement, not a test"]
fn what_looking_costs() {
    use windows_sys::Win32::System::Threading::{SetThreadAffinityMask, THREAD_PRIORITY_HIGHEST};
    #[repr(align(128))]
    struct Count(AtomicU64);
    const THREADS: usize = 8;
    static COUNTS: [Count; THREADS] = [const { Count(AtomicU64::new(0)) }; THREADS];
    static STOP: AtomicBool = AtomicBool::new(false);
    static WAITS: AtomicBool = AtomicBool::new(false);

    #[inline(never)]
    fn profile_cost_work(depth: u32, count: &AtomicU64, seed: u64) -> u64 {
        if depth > 0 {
            return std::hint::black_box(profile_cost_work(
                depth - 1,
                count,
                seed ^ u64::from(depth),
            )) + 1;
        }
        let mut x = seed | 1;
        while !STOP.load(Relaxed) {
            for _ in 0..4096 {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
            }
            count.fetch_add(1, Relaxed);
            if WAITS.load(Relaxed) && x.is_multiple_of(64) {
                // Now and then a wait, as a thread that waits for the card has.
                std::thread::sleep(Duration::from_micros(500));
            }
        }
        x
    }

    let pinned = std::thread::available_parallelism().map_or(1, |n| n.get()) >= 2 * THREADS;
    let mut running = Vec::new();
    let mut ids = Vec::new();
    for (i, count) in COUNTS.iter().enumerate() {
        let (id, thread) = thread(move || {
            // SAFETY: plain calls on our own thread.
            unsafe {
                if pinned {
                    SetThreadAffinityMask(GetCurrentThread(), 1 << (2 * i));
                }
                SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
            }
            std::hint::black_box(profile_cost_work(30, &count.0, i as u64 + 1));
        });
        ids.push(id);
        running.push(thread);
    }
    std::thread::sleep(Duration::from_millis(200));
    // The parts of a look at a running thread, each timed on its own.
    {
        // SAFETY: a thread of this test, suspended and resumed in turn; the
        // context is aligned; the copy is ours.
        unsafe {
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
            let thread = OpenThread(ACCESS, 0, ids[0]);
            let mut context = Box::new(Aligned(std::mem::zeroed()));
            let mut copy = vec![0u8; 256 << 10];
            let mut parts: [Vec<u64>; 5] = Default::default();
            for _ in 0..3000 {
                std::thread::sleep(Duration::from_micros(300));
                context.0.ContextFlags = CONTEXT_CONTROL_AMD64 | CONTEXT_INTEGER_AMD64;
                let mut got = 0;
                let t0 = Instant::now();
                SuspendThread(thread);
                let t1 = Instant::now();
                GetThreadContext(thread, &mut context.0);
                let t2 = Instant::now();
                ReadProcessMemory(
                    GetCurrentProcess(),
                    context.0.Rsp as *const c_void,
                    copy.as_mut_ptr().cast(),
                    4096,
                    &mut got,
                );
                let t3 = Instant::now();
                ResumeThread(thread);
                let t4 = Instant::now();
                for (part, time) in
                    parts
                        .iter_mut()
                        .zip([t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0])
                {
                    part.push(time.as_nanos() as u64);
                }
            }
            CloseHandle(thread);
            SetThreadPriority(GetCurrentThread(), 0);
            let median = |part: &mut Vec<u64>| {
                part.sort_unstable();
                (
                    part[part.len() / 2] as f64 / 1000.0,
                    part[part.len() * 9 / 10] as f64 / 1000.0,
                )
            };
            let [a, b, c, d, e] = parts.each_mut().map(median);
            println!(
                "a look at a running thread, 3000 of them, median (and 9 in 10 under), microseconds: \
                 suspend {:.1} ({:.1}), read its registers {:.1} ({:.1}), copy 4 KB of stack {:.1} ({:.1}), \
                 resume {:.1} ({:.1}), all {:.1} ({:.1})",
                a.0, a.1, b.0, b.1, c.0, c.1, d.0, d.1, e.0, e.1
            );
            // The kernel's copy against a plain one, by size.
            let source = vec![7u8; 256 << 10];
            for size in [4usize << 10, 16 << 10, 64 << 10, 128 << 10, 256 << 10] {
                let (mut kernel, mut plain) = (Vec::new(), Vec::new());
                for _ in 0..400 {
                    let mut got = 0;
                    let t0 = Instant::now();
                    ReadProcessMemory(
                        GetCurrentProcess(),
                        source.as_ptr().cast(),
                        copy.as_mut_ptr().cast(),
                        size,
                        &mut got,
                    );
                    let t1 = Instant::now();
                    std::ptr::copy_nonoverlapping(
                        source.as_ptr(),
                        std::hint::black_box(copy.as_mut_ptr()),
                        size,
                    );
                    let t2 = Instant::now();
                    kernel.push((t1 - t0).as_nanos() as u64);
                    plain.push((t2 - t1).as_nanos() as u64);
                }
                println!(
                    "a copy of {} KB: the kernel's {:.1} us, a plain one {:.1} us (medians of 400)",
                    size >> 10,
                    median(&mut kernel).0,
                    median(&mut plain).0
                );
            }
        }
    }
    let total = || COUNTS.iter().map(|c| c.0.load(Relaxed)).sum::<u64>();
    let round = Duration::from_millis(1000);
    let rounds = 9;
    // The timer the sampler ticks by.
    {
        let mut pace = Pace::new(1000, 0);
        let (began, mut longest, mut last) = (Instant::now(), Duration::ZERO, Instant::now());
        for _ in 0..2000 {
            pace.wait();
            longest = longest.max(last.elapsed());
            last = Instant::now();
        }
        println!(
            "the timer: 2000 ticks of a millisecond took {:.1} ms, the longest {:.2} ms (repeating: {})",
            began.elapsed().as_secs_f64() * 1000.0,
            longest.as_secs_f64() * 1000.0,
            pace.repeats
        );
    }
    for (what, waits, reuse, budget) in [
        (
            "8 threads always running, no limit on what looks may cost (VICTORY_PROFILE_BUDGET=0)",
            false,
            true,
            0.0,
        ),
        (
            "8 threads always running, the usual limit of 3 %",
            false,
            true,
            0.03,
        ),
        (
            "8 threads that run and wait, the usual limit",
            true,
            true,
            0.03,
        ),
        (
            "8 threads that run and wait, every look a suspension (VICTORY_PROFILE_REUSE=0), no limit",
            true,
            false,
            0.0,
        ),
    ] {
        WAITS.store(waits, Relaxed);
        std::thread::sleep(Duration::from_millis(300));
        for hz in [1000u32, 4000] {
            let (mut without, mut with) = (Vec::new(), Vec::new());
            let (mut half, mut most, mut longest, mut looks, mut reused, mut late, mut used) =
                (0.0f64, 0.0f64, 0.0f64, 0, 0, 0, 0.0);
            let (mut ticks, mut every) = (0, 1);
            for _ in 0..rounds {
                // Without the profiler.
                let (from, began) = (total(), Instant::now());
                std::thread::sleep(round);
                without.push((total() - from) as f64 / began.elapsed().as_secs_f64());
                // With it, on a thread of its own as in the game.
                let ids = ids.clone();
                let measured = std::thread::spawn(move || {
                    // SAFETY: a plain call on our own thread.
                    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL) };
                    let mut settings = config(hz);
                    settings.reuse = reuse;
                    settings.budget = budget;
                    let mut sampler = Sampler::new(settings);
                    for &id in &ids {
                        sampler.follow(id, Role::Record, null_mut(), None);
                    }
                    sampler.resync();
                    let mut pace = Pace::new(hz, 250);
                    let (cpu, from, began) = (own_cpu(), total(), Instant::now());
                    while began.elapsed() < round {
                        pace.wait();
                        sampler.tick();
                    }
                    let rate = (total() - from) as f64 / began.elapsed().as_secs_f64();
                    let used = (own_cpu() - cpu).as_secs_f64() / began.elapsed().as_secs_f64();
                    let threads = &sampler.threads;
                    (
                        rate,
                        used,
                        sampler.held_within(0.5),
                        sampler.held_within(0.99),
                        sampler.held_longest as f64 / 1000.0,
                        threads.iter().map(|t| t.looks).sum::<u64>(),
                        threads.iter().map(|t| t.reused).sum::<u64>(),
                        sampler.late,
                        threads.iter().map(|t| t.missed).sum::<u64>(),
                        sampler.ticks,
                        threads.iter().map(|t| t.every).max().unwrap_or(1),
                    )
                })
                .join()
                .unwrap();
                with.push(measured.0);
                used += measured.1 / rounds as f64;
                half = half.max(measured.2);
                most = most.max(measured.3);
                longest = longest.max(measured.4);
                looks += measured.5;
                reused += measured.6;
                late += measured.7;
                assert_eq!(measured.8, 0, "looks that failed");
                ticks += measured.9;
                every = every.max(measured.10);
            }
            let median = |values: &mut Vec<f64>| {
                values.sort_by(f64::total_cmp);
                values[values.len() / 2]
            };
            let spread = |values: &[f64]| {
                100.0 * (values[values.len() - 1] - values[0]) / values[values.len() / 2]
            };
            let (off, on) = (median(&mut without), median(&mut with));
            println!(
                "{what}, {hz} looks a second: work done {:.2} % less with the profiler (medians of {rounds} \
                 rounds of 1 s: {off:.0} against {on:.0} a second; the rounds without it differ by {:.1} %, \
                 with it by {:.1} %); a suspension under {half:.0} us half the times, under {most:.0} us 99 \
                 in 100, {longest:.0} us at longest; {ticks} ticks ({late} late), {looks} looks, {reused} \
                 without a suspension, a thread looked at every {every} ticks at most; the sampler's \
                 thread used {:.1} % of a processor",
                100.0 * (off - on) / off,
                spread(&without),
                spread(&with),
                100.0 * used,
            );
        }
    }
    STOP.store(true, Relaxed);
    for thread in running {
        thread.join().unwrap();
    }
}
