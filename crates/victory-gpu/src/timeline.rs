//! A queue's timeline: its work in submission order, held back behind a
//! GPU-side wait (`ID3D12CommandQueue::Wait`) until the fence reaches the
//! value.
//!
//! Work runs on the thread that submits it, as before, unless the queue is
//! held back: then the submission returns at once and the work runs later,
//! on the thread that moves the fence (a signal or a bottom-of-pipe write
//! from another queue, or the title's CPU signal). Nothing blocks a
//! submitting thread behind a wait, so a thread may submit a queue's wait
//! before the signal it waits for.
//!
//! Locks: a timeline's state is taken before a fence's waiters, never
//! after; work runs with no lock held.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

use crate::fence::Held;

/// One step of a queue's work.
pub(crate) enum Op {
    /// Hold back what follows until the fence reaches the value.
    Wait(Held, u64),
    Memory(crate::fence::MemoryWait),
    /// Command lists to run, a fence to signal.
    Run(Box<dyn FnOnce() + Send>),
}

#[derive(Default)]
pub(crate) struct Timeline {
    state: Mutex<State>,
    /// Signalled whenever work is done or the queue stops running it.
    moved: Condvar,
}

#[derive(Default)]
struct State {
    ops: VecDeque<Op>,
    /// Ops submitted and ops done (a submission's ticket is its count).
    pushed: u64,
    done: u64,
    /// A thread is running the queue's work.
    busy: bool,
    /// The first op is a wait not reached yet, registered with its fence.
    held: bool,
}

impl Timeline {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Adds work to the queue and runs it unless the queue is held back.
    /// Work another thread is running for the queue is waited for, as a
    /// submission's own work is.
    pub(crate) fn submit(self: &Arc<Self>, op: Op) {
        self.submit_batch([op]);
    }

    /// Publish a whole ExecuteCommandLists call before starting its first segment.
    pub(crate) fn submit_batch(self: &Arc<Self>, ops: impl IntoIterator<Item = Op>) {
        register(self);
        let mut s = self.lock();
        for op in ops {
            s.ops.push_back(op);
            s.pushed += 1;
        }
        let ticket = s.pushed;
        while s.busy && s.done < ticket {
            s = self.moved.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        if s.done >= ticket {
            return;
        }
        // Still held back unless the value was reached by a path that does
        // not wake us (a CPU write to the fence's memory).
        if s.held
            && let Some(Op::Wait(fence, value)) = s.ops.front()
            && !fence.reached(*value)
        {
            return;
        }
        self.run(s);
    }

    /// The fence this queue waits for moved: runs what it held back.
    pub(crate) fn wake(self: &Arc<Self>) {
        let s = self.lock();
        if !s.busy {
            self.run(s);
        }
    }

    fn run<'a>(self: &'a Arc<Self>, mut s: MutexGuard<'a, State>) {
        s.busy = true;
        s.held = false;
        while let Some(op) = s.ops.pop_front() {
            match op {
                Op::Wait(fence, value) => {
                    // Checked and registered under the fence's lock, so a
                    // signal after this check wakes us.
                    if !fence.wait_on_gpu(value, self) {
                        s.ops.push_front(Op::Wait(fence, value));
                        s.held = true;
                        break;
                    }
                }
                Op::Memory(mut wait) => {
                    // With no intervening operation, identical fresh predicates
                    // may all retire at this observation. A latched wake from
                    // an earlier write must re-sample the next predicate.
                    if !wait.register(self, |predicate| {
                        while matches!(s.ops.front(), Some(Op::Memory(next)) if next.is_fresh_repeat(predicate)) {
                            s.ops.pop_front();
                            s.done += 1;
                        }
                    }) {
                        s.ops.push_front(Op::Memory(wait));
                        s.held = true;
                        break;
                    }
                }
                Op::Run(work) => {
                    let op = s.done + 1;
                    drop(s);
                    let me = Some((Arc::as_ptr(self) as usize, op));
                    let before = crate::fence::RUNNING.with(|r| r.replace(me));
                    work();
                    crate::fence::RUNNING.with(|r| r.set(before));
                    s = self.lock();
                }
            }
            s.done += 1;
            self.moved.notify_all();
        }
        s.busy = false;
        self.moved.notify_all();
    }
}

/// Timelines by address, for [`describe`] (diagnostics of memory waits).
static TIMELINES: Mutex<Option<std::collections::HashMap<usize, std::sync::Weak<Timeline>>>> =
    Mutex::new(None);

fn register(timeline: &Arc<Timeline>) {
    let mut all = TIMELINES.lock().unwrap_or_else(|e| e.into_inner());
    let all = all.get_or_insert_with(Default::default);
    let key = Arc::as_ptr(timeline) as usize;
    if !all.contains_key(&key) {
        all.retain(|_, t| t.strong_count() > 0);
        all.insert(key, Arc::downgrade(timeline));
    }
}

/// What the queue at `address` is doing: held back on what, ops left.
/// Never blocks (callers hold fence locks, which come after a timeline's).
pub(crate) fn describe(address: usize) -> String {
    let timeline = TIMELINES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&address).and_then(std::sync::Weak::upgrade));
    let Some(timeline) = timeline else {
        return "gone".into();
    };
    let Ok(s) = timeline.state.try_lock() else {
        return "busy (its state is locked)".into();
    };
    let front = match s.ops.front() {
        None => "nothing queued".to_string(),
        Some(Op::Wait(fence, value)) => {
            format!("fence wait for {value:#x} (fence at {:#x})", fence.current())
        }
        Some(Op::Memory(wait)) => format!("memory wait at {:#x}", wait.address()),
        Some(Op::Run(_)) => "lists to run".into(),
    };
    format!(
        "held {}, running {}, {} ops queued, first: {front}",
        s.held,
        s.busy,
        s.ops.len()
    )
}
