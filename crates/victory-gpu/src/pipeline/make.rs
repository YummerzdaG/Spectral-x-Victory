//! Host pipelines are made by workers, not by the title thread that first
//! records a draw with them. Translating a shader and the host driver's
//! compile take from milliseconds to seconds each (structurisation of the
//! biggest compute programs ~0.4 s, some driver compiles 3.4 s), and
//! the title's first world frame wants over 1,200 new pipelines: made
//! on its recording threads, that frame took more than 30 s and the
//! title's GPU watchdog ended the run (decision 0007, "Pipelines made off
//! the title's threads").
//!
//! A first use queues the pipeline and waits for it within a budget per
//! frame, so the cheap ones (menus, one-off passes such as a colour-grading
//! bake) are there at once as before; past the budget a draw or dispatch
//! whose pipeline is not ready is dropped, as an untranslated one is.
//!
//! The default budget is half a second per title frame. A pass the title
//! runs only once and whose pipeline takes longer is lost.

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{GraphicsState, HostPipeline, TargetFormats};

/// `VICTORY_DENY_PIPELINES=<16-hex shader hash>,...` (off unless set): the
/// hash of a shader of `shaders` that is listed there. Such a pipeline is
/// never built (no driver compile) and counts as refused, so its draws and
/// dispatches are dropped: a test of whether building a pipeline, rather
/// than running it, is what loses the card (runs 281 and 318: the removal
/// 32 and 81 ms after the 3-second build of `CS_RaytracingResolve` of the
/// two-layer vehicle wheel material, 57a3fad03cac36af and d5b9c94a30d7cf28;
/// gfx41). Unlike `VICTORY_SKIP_PIPELINES`, in release builds too.
fn denied(shaders: &[Arc<Shader>]) -> Option<&str> {
    static LIST: OnceLock<std::collections::HashSet<String>> = OnceLock::new();
    let list = LIST.get_or_init(|| {
        // `VICTORY_DENY_PIPELINES_FILE=<path>`: more hashes, any 16 hex
        // digits in the file (one a line, say), with the list's own.
        let file = std::env::var_os("VICTORY_DENY_PIPELINES_FILE")
            .and_then(|path| std::fs::read_to_string(path).ok())
            .unwrap_or_default();
        let list: std::collections::HashSet<String> = std::env::var("VICTORY_DENY_PIPELINES")
            .unwrap_or_default()
            .split(|c: char| !c.is_ascii_hexdigit())
            .chain(file.split(|c: char| !c.is_ascii_hexdigit()))
            .map(|h| h.trim().to_ascii_lowercase())
            .filter(|h| h.len() == 16)
            .collect();
        if !list.is_empty() {
            tracing::info!(pipelines = list.len(), "shaders whose pipelines are not built (VICTORY_DENY_PIPELINES / _FILE)");
        }
        list
    });
    if list.is_empty() {
        return None;
    }
    shaders.iter().find(|s| list.contains(&s.hash)).map(|s| s.hash.as_str())
}

/// The shaders of `p` (for logs).
pub(crate) fn shaders(p: &Pending) -> &[Arc<Shader>] {
    &p.shaders
}

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Box<GraphicsState>>,
    queue_state: AtomicU8,
    made: OnceLock<Option<HostPipeline>>,
    /// What identifies it across runs (shader containers and state), and
    /// whether a draw or dispatch has requested it yet.
    key: String,
    used: AtomicBool,
    /// Whether the made pipeline has gone to a draw or dispatch yet
    /// (`crate::host::first_use`: for a device removal's report).
    handed: AtomicBool,
    /// The formats its state declares for what a draw draws into (zeros
    /// without a graphics state).
    pub(crate) formats: TargetFormats,
    /// The same shaders and state for other formats, bound at a draw
    /// ([`for_formats`]): a chain from the title's pipeline, one link per
    /// set of formats met, never shortened.
    variant: OnceLock<Arc<Pending>>,
    /// Why it is not made, if it is not ([`left_out`]).
    left_out: Option<&'static str>,
    /// When a worker began it ([`slow`]).
    begun: OnceLock<Instant>,
    /// How long frames have waited for it so far, in microseconds
    /// ([`wait_once`]).
    waited_us: AtomicU64,
}

/// Why a pipeline with these shaders is not made, if it is not.
fn left_out(shaders: &[Arc<Shader>]) -> Option<&'static str> {
    if without_structures(shaders) {
        Some("shades ray-tracing hits, left out")
    } else if too_dear(shaders) {
        Some("too dear to compile, left out")
    } else {
        None
    }
}

/// Whether a run never makes a pipeline of `shaders`: it is left out
/// ([`left_out`]) or its building is denied ([`denied`]). For the pipelines
/// made ahead of a run (`super::known::make`), which are these or none.
pub(super) fn never_made(shaders: &[Arc<Shader>]) -> bool {
    left_out(shaders).is_some() || denied(shaders).is_some()
}

/// Whether some compute shader of `shaders` holds `name`.
fn named(shaders: &[Arc<Shader>], name: &[u8]) -> bool {
    shaders
        .iter()
        .any(|s| s.stage == "compute" && s.container.windows(name.len()).any(|w| w == name))
}

/// Whether a shader is left out for what it costs the host's driver:
/// `CS_ScreenProbes_ActivateRays` of the title
/// (39f0e9aeb156a61c, 66,501 instructions, 9,948 branches). As translated
/// before the clean-up passes (`emit::shader_opt`), AMD's took a core and
/// 0.8 GB more every 10 s for it and did not finish (RX 7800 XT: 47 GB after
/// 8 minutes); cleaned up, it takes 85 s and 1.3 GB, once.
/// `VICTORY_ACTIVATE_RAYS=0` leaves it out.
fn too_dear(shaders: &[Arc<Shader>]) -> bool {
    static OUT: OnceLock<bool> = OnceLock::new();
    let out = *OUT.get_or_init(|| std::env::var_os("VICTORY_ACTIVATE_RAYS").is_some_and(|v| v == "0"));
    out && named(shaders, b"CS_ScreenProbes_ActivateRays")
}

/// Whether a shader only shades what the console's ray-tracing structures
/// were hit by: about 1,000 compute programs of the title, all bound
/// at the world's first frame, each 5 to 9 s of AMD's compiler. They stood in
/// the queue before the passes that make the picture, and with the structure
/// builder off there is no hit to shade.
/// `VICTORY_RT_RESOLVE=1` makes them, as does the builder being on.
fn without_structures(shaders: &[Arc<Shader>]) -> bool {
    static MADE: OnceLock<bool> = OnceLock::new();
    let on = |name| std::env::var_os(name).is_some_and(|v| v == "1");
    let made = *MADE.get_or_init(|| on("VICTORY_RT_RESOLVE") || on("VICTORY_BVH_BUILDER"));
    !made && named(shaders, b"CS_RaytracingResolve")
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    /// Whether it is a compute pipeline.
    fn computes(&self) -> bool {
        matches!(self.shaders.as_slice(), [only] if only.stage == "compute")
    }

    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Box<GraphicsState>>) -> Pending {
        let mut key = blake3::Hasher::new();
        for s in &shaders {
            key.update(s.stage.as_bytes());
            key.update(s.hash.as_bytes());
        }
        key.update(graphics.as_ref().map(|g| g.describe()).unwrap_or_default().as_bytes());
        let left_out = left_out(&shaders);
        Pending {
            formats: graphics.as_ref().map_or([0; 9], |g| g.formats()),
            variant: OnceLock::new(),
            shaders,
            graphics,
            left_out,
            begun: OnceLock::new(),
            waited_us: AtomicU64::new(0),
            queue_state: AtomicU8::new(NOT_QUEUED),
            made: OnceLock::new(),
            key: key.finalize().to_hex()[..32].to_owned(),
            used: AtomicBool::new(false),
            handed: AtomicBool::new(false),
        }
    }

    pub(super) fn key(&self) -> &str {
        &self.key
    }

    fn make(&self) {
        let _ = self.begun.set(Instant::now());
        self.make_with(|| {
            if let Some(hash) = denied(&self.shaders) {
                tracing::warn!(hash, shaders = ?self.shaders, "pipeline not built: its shader is in VICTORY_DENY_PIPELINES");
                return None;
            }
            HostPipeline::new(&self.shaders, self.graphics.as_deref())
        });
    }

    fn make_with(&self, build: impl FnOnce() -> Option<HostPipeline>) {
        self.made.get_or_init(|| {
            // A failed translation must complete this queue entry and wake its waiters.
            match catch_unwind(AssertUnwindSafe(build)) {
                Ok(pipeline) => pipeline,
                Err(_) => {
                    tracing::warn!(shaders = ?self.shaders, "host pipeline build panicked");
                    None
                }
            }
        });
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some(p.left_out.map_or_else(
            || format!("being made {:?}", p.shaders),
            str::to_owned,
        )),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

/// Signalled whenever a worker has made a pipeline.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Waiting allowed per title frame, over all threads.
fn wait_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_PIPELINE_WAIT_MS")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(500);
        tracing::info!(millis, "host pipeline wait budget per frame");
        Duration::from_millis(millis)
    })
}

/// Whether the host's driver has been at `p` for longer than most take
/// (one of the title's takes 85 s): no frame waits for it.
fn slow(p: &Pending) -> bool {
    // A pass a title runs once (it unpacks a model, say) is lost if its
    // pipeline is not there; a draw comes again in the next frame.
    let (graphics, compute) = slow_seconds();
    let most = if p.computes() { compute } else { graphics };
    p.begun.get().is_some_and(|at| at.elapsed() > Duration::from_secs(most))
}

/// `VICTORY_PIPELINE_SLOW_S=<graphics>,<compute>` (default 3,10): how long
/// the driver may be at a pipeline before no frame waits for it. With a
/// cold cache the driver makes hundreds at once and each takes longer than
/// that (lod-streaming 11-25: 46 loading frames waited ~350 ms each while
/// 606 were being made, and the passes that style the hair strands and
/// build the face, which run while a character is made, were lost for the
/// whole run). The per-frame and per-run bounds still hold.
fn slow_seconds() -> (u64, u64) {
    static SECONDS: OnceLock<(u64, u64)> = OnceLock::new();
    *SECONDS.get_or_init(|| {
        let value = std::env::var("VICTORY_PIPELINE_SLOW_S").unwrap_or_default();
        let mut parts = value.split(',').map(|v| v.trim().parse::<u64>().ok());
        let graphics = parts.next().flatten().unwrap_or(3);
        let compute = parts.next().flatten().unwrap_or(10);
        if !value.is_empty() {
            tracing::info!(graphics, compute, "seconds at the driver before no frame waits for a pipeline");
        }
        (graphics, compute)
    })
}

/// Logs the first pipelines no frame waited for because the driver was
/// slow at them (they are dropped until made).
fn note_slow(p: &Pending) {
    static NOTED: AtomicU64 = AtomicU64::new(0);
    let n = NOTED.fetch_add(1, Ordering::Relaxed);
    if n < 64 || n.is_power_of_two() {
        let shaders: Vec<String> = p.shaders.iter().map(|s| format!("{} {}", s.stage, s.hash)).collect();
        tracing::info!(
            count = n + 1,
            seconds = p.begun.get().map_or(0, |at| at.elapsed().as_secs()),
            ?shaders,
            "a pipeline the driver is slow at: no frame waits for it"
        );
    }
}

/// What a frame may wait while a world loads: pipelines are asked for by
/// the hundred then, and a pass the title runs once is lost if its
/// pipeline is not there. All such waits of a run together are bounded;
/// the title's GPU watchdog bounds one frame's (30 s).
const LOADING_FRAME: Duration = Duration::from_secs(4);
/// The same for compute pipelines, waited for apart: the passes that unpack
/// a world's models are dispatched once, and in a run whose pipelines were
/// all still to be loaded 130 of them were dropped, and with them walls,
/// floor, ceiling and faces (they never came back).
const LOADING_FRAME_COMPUTE: Duration = Duration::from_secs(12);

/// `VICTORY_PIPELINE_GATE_S`: the bound on all of them (0: none of them).
fn loading_left(spent: Duration) -> Duration {
    static TOTAL: OnceLock<Duration> = OnceLock::new();
    let total = *TOTAL.get_or_init(|| {
        let seconds = std::env::var("VICTORY_PIPELINE_GATE_S")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(120);
        Duration::from_secs(seconds)
    });
    total.saturating_sub(spent)
}

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    if p.left_out.is_some() {
        return None;
    }
    // A still-pending pipeline was requested by the title too. Prewarm it
    // on the next launch, even if this run never got to use it.
    if !p.used.load(Ordering::Relaxed) && !p.used.swap(true, Ordering::Relaxed) {
        super::library::note_used(&p.key);
    }
    if p.made.get().is_none() {
        start(p, REQUESTED);
        if p.graphics.is_none() && compute_waits() {
            // Made here, or waited for while a worker makes it.
            let waiting = Instant::now();
            p.make();
            let us = waiting.elapsed().as_micros() as u64;
            COMPUTE_WAITED[0].fetch_add(1, Ordering::Relaxed);
            COMPUTE_WAITED[1].fetch_add(us, Ordering::Relaxed);
            COMPUTE_WAITED[2].fetch_max(us, Ordering::Relaxed);
        } else {
            wait(p, crate::frame::current());
        }
    }
    let made = p.made.get()?.as_ref();
    // The first time the made pipeline goes to a draw or dispatch: noted
    // for a device removal's report (one load a call after that).
    if let Some(host) = made
        && !p.handed.load(Ordering::Relaxed)
        && !p.handed.swap(true, Ordering::Relaxed)
    {
        crate::host::first_use(&host.name);
    }
    made
}

/// Whether a dispatch waits for its compute pipeline until it is made,
/// whatever the frame's budget ([`wait_budget`])
/// (`VICTORY_PIPELINE_COMPUTE_WAIT=1`; off by default). A draw still waits
/// within the budget and is dropped while its pipeline is not there.
///
/// A dropped draw is drawn again in the next frame. A dropped dispatch may
/// not be: the title runs some compute passes once, when a scene changes (a
/// buffer reset or cleared), and what they leave is read for as long as the
/// scene lasts. (After fxceless/victory-fork a42b627e, pull request #1312
/// by Exopus, GPL-3.0-or-later: in their run 195 a compute program met for
/// the first time took 4.4 s to make on a 16 GB machine, its one dispatch
/// was dropped after the half second of budget, and the windows of the room
/// before stayed blended over the whole picture for minutes. On by default
/// there; here it is a switch, because the wait is on a recording thread
/// and can be seconds on a cold cache, and it is counted:
/// [`COMPUTE_WAITED`].)
///
/// With it the dispatch's thread makes the pipeline itself, or waits for
/// the worker that is making it. A program the host refuses comes back at
/// once, as before. `VICTORY_PIPELINE_WAIT_TOGETHER=compute` only says
/// which waits share a budget; it still drops a dispatch when the budget is
/// spent.
fn compute_waits() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_COMPUTE_WAITS.with(std::cell::Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_COMPUTE_WAIT").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// For tests: what [`compute_waits`] says on this thread.
    static TEST_COMPUTE_WAITS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// With [`compute_waits`], since the start: dispatches that waited for
/// their compute pipeline until it was made, the microseconds they waited
/// in all, and the longest wait.
pub(crate) static COMPUTE_WAITED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Pipelines made again for the formats bound at a draw, since the start.
static VARIANTS: AtomicU64 = AtomicU64::new(0);

/// Whether a draw into views of other formats than its pipeline declares
/// gets a host pipeline for those formats ([`for_formats`]). On by
/// default; `VICTORY_TARGET_VARIANTS=0` sends such a draw to the host with
/// the title's pipeline, as before.
fn variants_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TARGET_VARIANTS").is_none_or(|v| v != "0"))
}

/// The host pipeline for a draw with `p` into views of the formats
/// `bound`, which `p` does not declare (`host::formats_differ`): that of
/// the same shaders and state for those formats. It is a pipeline like the
/// title's own: queued at its first draw, made by a worker, waited for
/// within the frame's budget, and the draw is dropped while it is not
/// there ([`ready`]).
#[cold]
pub(crate) fn for_formats<'a>(p: &'a Arc<Pending>, bound: &TargetFormats) -> Option<&'a HostPipeline> {
    match p.graphics.as_deref() {
        Some(g) if variants_on() => ready(variant(p, g, &super::host::formats_for(&p.formats, bound))),
        _ => ready(p),
    }
}

/// The pipeline of `p`'s shaders and its state `g` for the formats
/// `bound`: found in the chain that starts at `p`, or added to it (logged
/// then: once per pipeline and set of formats).
fn variant<'a>(p: &'a Arc<Pending>, g: &GraphicsState, bound: &TargetFormats) -> &'a Arc<Pending> {
    let mut at = p;
    // (`bound` is what `host::formats_for` gives, and a state made for it
    // declares exactly it, so the walk ends at the link made for it; the
    // count is a bound all the same: past it the title's own pipeline.)
    for _ in 0..64 {
        let next = at.variant.get_or_init(|| {
            let so_far = VARIANTS.fetch_add(1, Ordering::Relaxed) + 1;
            tracing::info!(
                pipeline = ?p.shaders,
                declared = ?p.formats,
                bound = ?bound,
                so_far,
                "a pipeline is made again for the render target formats bound at its draw (eight render targets, then depth; VICTORY_TARGET_VARIANTS=0: the draw goes out with the title's pipeline)"
            );
            let made = Pending::new(p.shaders.clone(), Some(Box::new(g.with_formats(bound))));
            // Written down like a pipeline the title created
            // (VICTORY_PIPELINE_BOOK=1): only this draw knows its formats.
            super::known::note(made.key(), &made.shaders, made.graphics.as_deref());
            Arc::new(made)
        });
        // (A state made for `bound` declares exactly `bound`.)
        if next.formats == *bound {
            return next;
        }
        at = next;
    }
    p
}

/// Makes `p` on this thread if it is not made yet (waiting for a worker
/// that is making it); whether it has a host pipeline.
pub(crate) fn now(p: &Arc<Pending>) -> bool {
    if p.left_out.is_some() {
        return false;
    }
    p.make();
    p.made.get().is_some_and(|made| made.is_some())
}

/// Translates the containers of compute programs and makes their host
/// pipelines, for the caches on disk; whether it has one (`None`: left out).
pub(crate) fn warm(shaders: Vec<Arc<Shader>>) -> Option<bool> {
    let p = Pending::new(shaders, None);
    if p.left_out.is_some() {
        return None;
    }
    Some(HostPipeline::new(&p.shaders, None).is_some())
}

/// At the title's creation of a pipeline: starts it at once if an earlier
/// run drew with it (during loading, so the world's first frames find it).
pub(crate) fn early(p: &Arc<Pending>) {
    CREATED[usize::from(p.computes())].fetch_add(1, Ordering::Relaxed);
    if p.left_out.is_none() && !p.shaders.is_empty() && super::library::wanted_early(&p.key) {
        super::library::EARLY.fetch_add(1, Ordering::Relaxed);
        start(p, EARLY);
    }
}

/// Whether the frame's budget is one for all threads together: a thread
/// that waits takes what is left of it and gives back what it did not
/// use. Counted only when a wait had ended, the budget was one per thread:
/// each of the title's five recording threads began its first wait of a
/// frame with nothing counted yet and waited the whole half second, 2.5 s
/// of waiting in every frame in which pipelines were being made (runs
/// 34-49: "2504 ms waiting for pipelines" in each such frame).
/// On by default; `VICTORY_PIPELINE_WAIT_SHARED=0` counts as before.
fn shared_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_WAIT_SHARED").is_none_or(|v| v != "0"))
}

/// `VICTORY_PIPELINE_WAIT_TOGETHER=1` (off by default): the frame's budget
/// is wall time in which one thread or several wait at once. With the
/// shared budget above, a thread that waits takes all that is left of the
/// frame's budget until it is done, and every other thread that asks for a
/// pipeline meanwhile finds nothing left and drops its draw or dispatch at
/// once, though the frame was waiting anyway (lod-streaming 11-25: in a
/// cold start 46 loading frames waited ~350 ms each with 606 pipelines
/// being made and 759 draws and dispatches dropped a frame, among them the
/// passes that style a character's hair and build the face, which the title
/// runs once).
/// `=compute` waits together for compute pipelines only: the passes a title
/// runs once are dispatches, and a draw that goes without its pipeline comes
/// again in the next frame, while a frame that waits out its budget for
/// graphics pipelines stands still (three frames of 1.3 to 2.4 s in a
/// cutscene with 19 to 33 pipelines being made, run x2).
fn wait_together(compute: bool) -> bool {
    static MODE: OnceLock<u8> = OnceLock::new();
    let mode = *MODE.get_or_init(|| match std::env::var("VICTORY_PIPELINE_WAIT_TOGETHER").as_deref() {
        Ok("1") => 2,
        Ok("compute") => 1,
        _ => 0,
    });
    mode == 2 || mode == 1 && compute
}

/// What became of the askings that found their pipeline not made, since the
/// last frame-rate line; graphics, then compute: made within the wait, not
/// waited for because the driver is slow at it, not waited for because the
/// frame's budget was used up (or, with the shared budget, taken by a
/// thread waiting now), waited to the end of the budget without it.
static OUTCOMES: [[AtomicU64; 4]; 2] = [const { [const { AtomicU64::new(0) }; 4] }; 2];
const MADE_IN_WAIT: usize = 0;
const DRIVER_SLOW: usize = 1;
const NO_BUDGET: usize = 2;
const WAITED_OUT: usize = 3;

/// [`OUTCOMES`] since the last call, and the title's pipelines created so
/// far (graphics, compute), for the frame-rate line.
pub(crate) fn take_outcomes() -> ([[u64; 4]; 2], [u64; 2]) {
    (
        [0, 1].map(|class| [0, 1, 2, 3].map(|i| OUTCOMES[class][i].swap(0, Ordering::Relaxed))),
        [0, 1].map(|class| CREATED[class].load(Ordering::Relaxed)),
    )
}

/// Title pipelines created so far: graphics, compute.
static CREATED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The frame a budget belongs to and what it knows of the threads waiting
/// in it ([`wait_together`]).
struct FrameWait {
    frame: u64,
    /// Wall time waited in this frame so far, by one thread or several at
    /// once.
    spent: Duration,
    /// Threads waiting now, and since when at least one is.
    waiters: u32,
    since: Option<Instant>,
}

/// [`wait`] with the frame's budget as wall time ([`wait_together`]).
fn wait_as_one(p: &Pending, frame: u64, compute: bool, budget: Duration, past_total: &AtomicU64) {
    static FRAMES: [Mutex<FrameWait>; 2] = [const {
        Mutex::new(FrameWait {
            frame: u64::MAX,
            spent: Duration::ZERO,
            waiters: 0,
            since: None,
        })
    }; 2];
    let class = usize::from(compute);
    let of_frame = &FRAMES[class];
    let left = {
        let mut f = of_frame.lock().unwrap_or_else(|e| e.into_inner());
        if f.frame != frame {
            f.frame = frame;
            f.spent = Duration::ZERO;
            if f.waiters > 0 {
                f.since = Some(Instant::now());
            }
        }
        let running = f.since.map_or(Duration::ZERO, |since| since.elapsed());
        let left = budget.saturating_sub(f.spent + running);
        if left.is_zero() {
            OUTCOMES[class][NO_BUDGET].fetch_add(1, Ordering::Relaxed);
            return;
        }
        if f.waiters == 0 {
            f.since = Some(Instant::now());
        }
        f.waiters += 1;
        left
    };
    let started = Instant::now();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    let mut gave_up = false;
    while p.made.get().is_none() {
        if slow(p) {
            gave_up = true;
            break;
        }
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        // Woken now and then to see whether it has become a slow one.
        let rest = rest.min(Duration::from_millis(250));
        held = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner()).0;
    }
    drop(held);
    let outcome = if p.made.get().is_some() {
        MADE_IN_WAIT
    } else if gave_up {
        DRIVER_SLOW
    } else {
        WAITED_OUT
    };
    OUTCOMES[class][outcome].fetch_add(1, Ordering::Relaxed);
    {
        let mut f = of_frame.lock().unwrap_or_else(|e| e.into_inner());
        f.waiters = f.waiters.saturating_sub(1);
        if f.waiters == 0
            && let Some(since) = f.since.take()
        {
            // What this stretch of waiting added past the plain budget
            // counts against the run's loading allowance.
            let base = wait_budget();
            let before = f.spent;
            f.spent += since.elapsed();
            let past = f.spent.saturating_sub(base).saturating_sub(before.saturating_sub(base));
            past_total.fetch_add(past.as_millis() as u64, Ordering::Relaxed);
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::PipelineWaitUs,
        started.elapsed().as_micros() as u64,
    );
}

/// `VICTORY_PIPELINE_WAIT_ONCE=1` (off by default): a pipeline is waited
/// for at most one budget over the whole run, not one budget in every frame
/// a draw asks for it; past that its draws are dropped until it is made, as
/// with any pipeline past the frame's budget. A pipeline the driver takes
/// seconds over otherwise cost the budget in every frame its object was in
/// view. (The problem of fxceless issue #1181; ported from
/// trustno1-coder's VIctory-NVIDIA, GPL-3.0, where it is on and goes with
/// `VICTORY_PIPELINE_WAIT_MS=10000`.) The budget is the frame's as it is
/// then, loading's included; the pipelines waited for together
/// (`VICTORY_PIPELINE_WAIT_TOGETHER`) are not counted.
fn wait_once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_WAIT_ONCE").is_some_and(|v| v == "1"))
}

/// Waits for `p` while frame `frame` has budget left.
fn wait(p: &Pending, frame: u64) {
    let budget = wait_budget();
    if budget.is_zero() {
        return;
    }
    if slow(p) {
        note_slow(p);
        OUTCOMES[usize::from(p.computes())][DRIVER_SLOW].fetch_add(1, Ordering::Relaxed);
        return;
    }
    // What was waited past the budget since the start, in milliseconds; the
    // second of each is the compute pipelines'.
    static LOADINGS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    let compute = p.computes();
    let past_total = &LOADINGS[usize::from(compute)];
    let loading = loading_left(Duration::from_millis(past_total.load(Ordering::Relaxed)));
    let budget = budget.max((if compute { LOADING_FRAME_COMPUTE } else { LOADING_FRAME }).min(loading));
    if wait_together(compute) {
        return wait_as_one(p, frame, compute, budget, past_total);
    }
    // ([`wait_once`]) What is left of the pipeline's own budget.
    let own = if wait_once() {
        let own = budget.saturating_sub(Duration::from_micros(p.waited_us.load(Ordering::Relaxed)));
        if own.is_zero() {
            OUTCOMES[usize::from(compute)][NO_BUDGET].fetch_add(1, Ordering::Relaxed);
            return;
        }
        own
    } else {
        Duration::MAX
    };
    // The frame the budget belongs to, and what was waited of it (or is
    // taken by a thread waiting now).
    static SPENTS: [Mutex<(u64, Duration)>; 2] = [const { Mutex::new((u64::MAX, Duration::ZERO)) }; 2];
    let frame_spent = &SPENTS[usize::from(compute)];
    let shared = shared_budget();
    let left = {
        let mut spent = frame_spent.lock().unwrap_or_else(|e| e.into_inner());
        if spent.0 != frame {
            *spent = (frame, Duration::ZERO);
        }
        let left = budget.saturating_sub(spent.1).min(own);
        if shared {
            spent.1 += left;
        }
        left
    };
    if left.is_zero() {
        OUTCOMES[usize::from(compute)][NO_BUDGET].fetch_add(1, Ordering::Relaxed);
        return;
    }
    let started = Instant::now();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() && !slow(p) {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        // Woken now and then to see whether it has become a slow one.
        let rest = rest.min(Duration::from_millis(250));
        held = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner()).0;
    }
    drop(held);
    let outcome = if p.made.get().is_some() {
        MADE_IN_WAIT
    } else if slow(p) {
        DRIVER_SLOW
    } else {
        WAITED_OUT
    };
    OUTCOMES[usize::from(compute)][outcome].fetch_add(1, Ordering::Relaxed);
    let waited = started.elapsed().min(left);
    if wait_once() && p.made.get().is_none() {
        let before = p.waited_us.fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
        if Duration::from_micros(before) + waited >= budget {
            static SAID: AtomicU64 = AtomicU64::new(0);
            let n = SAID.fetch_add(1, Ordering::Relaxed);
            if n < 64 || n.is_power_of_two() {
                let shaders: Vec<String> = p.shaders.iter().map(|s| format!("{} {}", s.stage, s.hash)).collect();
                tracing::info!(
                    count = n + 1,
                    ms = budget.as_millis() as u64,
                    ?shaders,
                    "a pipeline not made within its one wait: its draws are dropped until it is (VICTORY_PIPELINE_WAIT_ONCE=1)"
                );
            }
        }
    }
    let past = waited.saturating_sub(wait_budget());
    past_total.fetch_add(past.as_millis() as u64, Ordering::Relaxed);
    {
        let mut spent = frame_spent.lock().unwrap_or_else(|e| e.into_inner());
        // A frame that began meanwhile has its own budget.
        if spent.0 == frame {
            if shared {
                spent.1 = spent.1.saturating_sub(left - waited);
            } else {
                spent.1 += waited;
            }
        }
    }
    crate::framelog::add(crate::framelog::T::PipelineWaitUs, started.elapsed().as_micros() as u64);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::PipelineWaitUs,
        started.elapsed().as_micros() as u64,
    );
}

const NOT_QUEUED: u8 = 0;
const EARLY: u8 = 1;
const REQUESTED: u8 = 2;
const MAKING: u8 = 3;

struct Queue {
    early: VecDeque<Arc<Pending>>,
    requested: VecDeque<Arc<Pending>>,
    /// Requested compute pipelines, made before the other requested ones
    /// ([`compute_first`]).
    requested_compute: VecDeque<Arc<Pending>>,
}

/// `VICTORY_PIPELINE_COMPUTE_FIRST=1` (off by default): the workers make the
/// compute pipelines dispatches ask for before the graphics pipelines draws
/// ask for. A draw that goes without its pipeline comes again in the next
/// frame; a pass the title dispatches once does not, and behind some hundred
/// graphics pipelines its own waits out the frame's budget.
fn compute_first() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_COMPUTE_FIRST").is_some_and(|v| v == "1"))
}

impl Queue {
    const fn new() -> Self {
        Self {
            early: VecDeque::new(),
            requested: VecDeque::new(),
            requested_compute: VecDeque::new(),
        }
    }

    /// Queues an unrequested pipeline or promotes one queued at creation.
    /// Returns whether it is new to the queue, or `None` if nothing changed.
    fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev >= priority {
            return None;
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        if priority == REQUESTED {
            if compute_first() && p.computes() {
                self.requested_compute.push_back(p.clone());
            } else {
                self.requested.push_back(p.clone());
            }
        } else {
            self.early.push_back(p.clone());
        }
        Some(prev == NOT_QUEUED)
    }

    fn pop(&mut self) -> Option<Arc<Pending>> {
        let p = self.requested_compute.pop_front().or_else(|| self.requested.pop_front()).or_else(|| {
            // An early entry can have been promoted and claimed already.
            std::iter::from_fn(|| self.early.pop_front())
                .find(|p| p.queue_state.load(Ordering::Relaxed) == EARLY)
        })?;
        p.queue_state.store(MAKING, Ordering::Relaxed);
        Some(p)
    }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
static AVAILABLE: Condvar = Condvar::new();

/// Start or promote work for a draw without waiting behind the entire early
/// list. Queue changes and worker claims happen under the same lock.
fn start(p: &Arc<Pending>, priority: u8) {
    if p.queue_state.load(Ordering::Relaxed) >= priority {
        return;
    }
    if !workers() {
        if p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED {
            p.make();
        }
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(new) = queue.push(p, priority) {
        if new {
            PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
        }
        AVAILABLE.notify_one();
    }
}

fn next() -> Arc<Pending> {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if let Some(p) = queue.pop() {
            return p;
        }
        queue = AVAILABLE.wait(queue).unwrap_or_else(|e| e.into_inner());
    }
}

/// Workers at work until the title draws a world.
const MENU_WORKERS: usize = 2;
static WORLD: AtomicBool = AtomicBool::new(false);

/// At every present, with the draws run on the host so far: a frame of many
/// draws is the world's (menus run about ten).
pub(crate) fn frame_drew(drawn: u64) {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let drew = drawn.saturating_sub(LAST.swap(drawn, Ordering::Relaxed));
    if drew >= 60 {
        WORLD.store(true, Ordering::Relaxed);
    }
    // What the driver builds from the world's first frame on is counted.
    super::library::frame_drew(drew);
}

/// Starts the workers (half the logical processors, 2 to 8) on first use.
fn workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let mut running = false;
        // `VICTORY_PIPELINE_WORKERS=<n>` sets their number (1 to 64).
        let workers = std::env::var("VICTORY_PIPELINE_WORKERS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|n| n.clamp(1, 64))
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(2, |n| (n.get() / 2).clamp(2, 8)));
        tracing::info!(workers, "host pipeline workers");
        for i in 0..workers {
            let spawned = std::thread::Builder::new()
                .name(format!("victory-pipelines-{i}"))
                .spawn(move || {
                    // Below the title's own threads (loading, recording).
                    // SAFETY: a plain call on our own thread.
                    unsafe {
                        use windows::Win32::System::Threading::*;
                        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                    }
                    loop {
                        // All of them during the intro and the menus starve
                        // the title's threads: frames come unevenly.
                        while i >= MENU_WORKERS && !WORLD.load(Ordering::Relaxed) {
                            std::thread::sleep(Duration::from_millis(50));
                        }
                        next().make();
                        if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
                            drained();
                        } else {
                            super::library::save(false);
                        }
                    }
                });
            if let Err(e) = spawned {
                tracing::warn!(error = %e, "no pipeline worker");
            } else {
                running = true;
            }
        }
        running
    })
}

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: logged after a batch of 10 or more, and
/// the cache saved (at most every 20 s).
fn drained() {
    use super::library::{EARLY, LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        tracing::info!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            "host pipelines all made"
        );
    }
    super::library::save(false);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a run leaves out is not made ahead of it either
    /// (`super::known::make` asks this before the driver is asked).
    #[test]
    fn what_a_run_leaves_out_is_never_made() {
        // (Neither VICTORY_RT_RESOLVE nor VICTORY_BVH_BUILDER is set here.)
        let resolve = super::super::shader("compute", b"a container that names CS_RaytracingResolve_Standard in it");
        let plain = super::super::shader("compute", b"a container that names CS_Tonemap in it");
        // The name counts in a compute shader only.
        let pixel = super::super::shader("pixel", b"a pixel container with CS_RaytracingResolve in it");
        assert!(never_made(&[resolve]));
        assert!(!never_made(&[plain]));
        assert!(!never_made(&[pixel]));
        assert!(!never_made(&[]));
    }

    #[test]
    fn a_panicking_pipeline_is_refused_and_the_worker_continues() {
        let bad = Arc::new(Pending::new(Vec::new(), None));
        let good = Arc::new(Pending::new(Vec::new(), None));
        let failed = bad.clone();
        let next = good.clone();
        let worker = std::thread::spawn(move || {
            failed.make_with(|| panic!("synthetic pipeline build panic"));
            next.make_with(|| None);
        });

        worker.join().expect("the pipeline worker should survive");
        assert!(matches!(bad.made.get(), Some(None)));
        assert!(matches!(good.made.get(), Some(None)));

        bad.make_with(|| panic!("the refused pipeline should stay complete"));
    }

    /// A first use queues the pipeline and, within the budget, gets the
    /// worker's answer (here: no host pipeline for no shaders).
    #[test]
    fn first_use_is_made_by_a_worker() {
        let p = Arc::new(Pending::new(Vec::new(), None));
        assert!(ready(&p).is_none());
        assert_ne!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        let started = Instant::now();
        while p.made.get().is_none() && started.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(matches!(p.made.get(), Some(None)));
    }

    /// A draw into other formats than its pipeline declares finds the
    /// pipeline for them, which exists once per set of formats and is
    /// queued by its first draw like any other.
    #[test]
    fn a_pipeline_for_bound_formats_is_made_once() {
        // The title's pipeline declares one render target, format 24.
        let p = Arc::new(Pending::new(Vec::new(), Some(Box::new(GraphicsState::declaring(24)))));
        assert_eq!(p.formats, [24, 0, 0, 0, 0, 0, 0, 0, 0]);
        let g = p.graphics.as_deref().unwrap();
        let (a, b) = ([26, 0, 0, 0, 0, 0, 0, 0, 0], [28, 0, 0, 0, 0, 0, 0, 0, 0]);
        let first = variant(&p, g, &a);
        assert_eq!(first.formats, a);
        assert_ne!(first.key, p.key);
        assert!(Arc::ptr_eq(first, variant(&p, g, &a)));
        let second = variant(&p, g, &b);
        assert_eq!(second.formats, b);
        assert!(!Arc::ptr_eq(first, second));
        assert_ne!(second.key, first.key);
        assert!(Arc::ptr_eq(first, variant(&p, g, &a)));
        assert!(Arc::ptr_eq(second, variant(&p, g, &b)));
        assert_eq!(first.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        assert_eq!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
    }

    #[test]
    fn pending_pipeline_is_recorded_for_the_next_launch() {
        let mut p = Pending::new(Vec::new(), None);
        p.key = "pending-pipeline-test".to_owned();
        // Simulate a worker that has taken the job but cannot finish it yet.
        p.queue_state.store(MAKING, Ordering::Relaxed);
        let p = Arc::new(p);

        assert!(!super::super::library::wanted_early(&p.key));
        assert!(ready(&p).is_none());
        assert!(p.made.get().is_none());
        assert!(super::super::library::wanted_early(&p.key));
    }

    /// With `VICTORY_PIPELINE_COMPUTE_WAIT=1` a dispatch does not come back
    /// while its compute pipeline is still to be made: it is made there (it
    /// has no shaders here, so nothing comes of it), counted, and noted for
    /// the next launch as before. A graphics pipeline still waits within the
    /// budget. (After fx pull request #1312, Exopus.)
    #[test]
    fn with_the_switch_a_dispatch_waits_until_its_compute_pipeline_is_made() {
        TEST_COMPUTE_WAITS.set(Some(true));
        let waited = COMPUTE_WAITED[0].load(Ordering::Relaxed);
        let mut p = Pending::new(Vec::new(), None);
        p.key = "compute-wait-test".to_owned();
        // As in the test above: taken by a worker that has not begun it.
        p.queue_state.store(MAKING, Ordering::Relaxed);
        let p = Arc::new(p);
        assert!(ready(&p).is_none());
        assert!(p.made.get().is_some(), "made before the dispatch goes on, not left to a later frame");
        assert!(COMPUTE_WAITED[0].load(Ordering::Relaxed) > waited);
        assert!(super::super::library::wanted_early(&p.key));
        // Made once: the next dispatch finds it and waits for nothing.
        let again = COMPUTE_WAITED[0].load(Ordering::Relaxed);
        assert!(ready(&p).is_none());
        assert_eq!(COMPUTE_WAITED[0].load(Ordering::Relaxed), again);
        TEST_COMPUTE_WAITS.set(None);
    }

    #[test]
    fn draws_promote_early_pipelines_without_claiming_them_twice() {
        let earlier = Arc::new(Pending::new(Vec::new(), None));
        let promoted = Arc::new(Pending::new(Vec::new(), None));
        let requested = Arc::new(Pending::new(Vec::new(), None));
        let mut queue = Queue::new();

        assert_eq!(queue.push(&earlier, EARLY), Some(true));
        assert_eq!(queue.push(&promoted, EARLY), Some(true));
        assert_eq!(queue.push(&requested, REQUESTED), Some(true));
        assert_eq!(queue.push(&promoted, REQUESTED), Some(false));
        assert_eq!(queue.push(&promoted, REQUESTED), None);

        assert!(Arc::ptr_eq(&queue.pop().unwrap(), &requested));
        assert!(Arc::ptr_eq(&queue.pop().unwrap(), &promoted));
        assert_eq!(queue.push(&promoted, REQUESTED), None);
        assert!(Arc::ptr_eq(&queue.pop().unwrap(), &earlier));
        assert!(queue.pop().is_none());
    }

    /// Two threads that ask in the same frame for pipelines a worker is
    /// still making both wait and both get theirs, in one budget of wall
    /// time (with the shared budget the second found nothing left and went
    /// without at once).
    #[test]
    fn threads_wait_together_within_one_budget() {
        let pending = || {
            let p = Pending::new(Vec::new(), None);
            p.queue_state.store(MAKING, Ordering::Relaxed);
            Arc::new(p)
        };
        let (first, second) = (pending(), pending());
        let worker = {
            let (first, second) = (first.clone(), second.clone());
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(150));
                first.make();
                std::thread::sleep(Duration::from_millis(100));
                second.make();
            })
        };
        let frame = 0x77a1_7065_7468_6572;
        let past = AtomicU64::new(0);
        let started = Instant::now();
        std::thread::scope(|s| {
            for p in [&first, &second] {
                let past = &past;
                s.spawn(move || wait_as_one(p, frame, false, Duration::from_secs(5), past));
            }
        });
        let waited = started.elapsed();
        assert!(first.made.get().is_some() && second.made.get().is_some());
        assert!(waited >= Duration::from_millis(240) && waited < Duration::from_secs(3), "{waited:?}");
        worker.join().unwrap();
        // The budget is wall time: what both waited at once counts once, so
        // a third asking of the frame still has most of it.
        let third = pending();
        let made = {
            let third = third.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(100));
                third.make();
            })
        };
        wait_as_one(&third, frame, false, Duration::from_secs(5), &past);
        assert!(third.made.get().is_some());
        made.join().unwrap();
        // And a used-up budget waits for nothing.
        let fourth = pending();
        let started = Instant::now();
        wait_as_one(&fourth, frame, false, Duration::from_millis(1), &past);
        assert!(fourth.made.get().is_none());
        assert!(started.elapsed() < Duration::from_millis(100));
    }

    #[test]
    fn requested_compute_pipelines_are_popped_first_when_asked_to() {
        // The switch is read once per process: this test only checks the
        // queue's order with its own deque filled.
        let graphics = Arc::new(Pending::new(Vec::new(), None));
        let compute = Arc::new(Pending::new(Vec::new(), None));
        let mut queue = Queue::new();
        assert_eq!(queue.push(&graphics, REQUESTED), Some(true));
        compute.queue_state.store(REQUESTED, Ordering::Relaxed);
        queue.requested_compute.push_back(compute.clone());
        assert!(Arc::ptr_eq(&queue.pop().unwrap(), &compute));
        assert!(Arc::ptr_eq(&queue.pop().unwrap(), &graphics));
        assert!(queue.pop().is_none());
    }
}
