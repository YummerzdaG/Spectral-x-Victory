//! `VICTORY_SKIP_PASSES`: passes of the title that are left out by name, for
//! what they cost while their result is wasted (the ray-traced passes while
//! every ray misses, the stages that only feed them), and for finding out
//! which passes a picture does not need.
//!
//! The value is a list of parts separated by `;`. A part is a list of items
//! separated by `,`, with `@<frame>:` before it if it is to hold only from
//! that frame on (the frame numbers of `VICTORY_CAPTURE_FRAMES`); without,
//! it holds from the start. An item is
//! - a name, or a piece of one: a pipeline is named by it if the container
//!   of one of its shaders holds those bytes (a container holds its entry's
//!   name, `CS_TraceShadowRays_Checkerboard_<hash>_Wrapped`, not the file's);
//! - 8 to 16 hex digits: the start of a shader's hash as the log prints it
//!   (for passes whose name another effect's pass has too);
//! - `wasted`: the names of [`WASTED`].
//!
//! Every draw and dispatch of a pipeline a part names is dropped while the
//! part holds; nothing else changes (the pipeline is still made, so a part
//! that begins later costs nothing when it begins). Parts that begin at
//! different frames turn one run into several pictures of the same view,
//! each with a few more passes left out:
//! `VICTORY_SKIP_PASSES=@1140:CSComputeSkinning;@1180:CS_TraceShadowRays`.
//!
//! Off unless set. What a skipped pass would have written keeps what it
//! held, so a list is only right for as long as the picture shows it is.
//!
//! The preset `wasted` is the one list meant to stay on: the ray-tracing
//! structures' vertex streams, which only the structure builder reads. In
//! the cell they are 149 dispatches a frame whose two buffers the layer
//! fetches back and sends up again every frame (about 6 MB and 3.6 MB:
//! `PORTPort\face\CENSUS_left_out.md`, section T). Two rules keep it exact:
//! - with the builder on (`VICTORY_BVH_BUILDER=1`) the preset is refused,
//!   and said: the structures then need those streams;
//! - `VICTORY_SKIP_PASSES=check` (that word alone) drops nothing, names the
//!   preset's passes, and counts every view of another pipeline that meets
//!   a range they wrote ([`Check`]): that count must be 0 before the preset
//!   is set.

use std::sync::OnceLock;

/// `wasted`: passes whose result nothing uses today. Each comes out again
/// when what it feeds works.
///
/// The ray-tracing structures' own vertex streams (skinned for the builder,
/// which is off: `bvh_skinning`, `bvh_skinning_smh`).
pub(crate) const WASTED: &[&str] = &[
    "CSComputeSkinning",
    "CSComputeCrossCardTree",
    "CSGenerateHairVB",
    "CSGenerateHairIB",
];

/// One item of a part.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Item {
    /// Bytes a shader's container holds.
    Name(Vec<u8>),
    /// The start of a shader's hash (lower-case hex).
    Hash(String),
}

/// A part: its items hold from `from` on.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Part {
    from: u64,
    items: Vec<Item>,
}

/// A parsed `VICTORY_SKIP_PASSES`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Plan {
    parts: Vec<Part>,
    /// `VICTORY_SKIP_PASSES=check`: the passes of [`WASTED`] are named and
    /// nothing is dropped ([`Check`]).
    check: bool,
}

/// More parts than a mask has bits are not taken.
const MOST: usize = 64;

impl Plan {
    /// `value` as described above; what cannot be read is left out and
    /// named in `unread`.
    pub(crate) fn parse(value: &str, unread: &mut Vec<String>) -> Plan {
        Self::parse_with(value, unread, false).0
    }

    /// The run's plan from the switch's `value`, and whether the preset
    /// was refused. `check` alone names the preset's passes and drops
    /// nothing. With the ray-tracing structure builder on (`builder`) the
    /// preset is refused, in a list and as `check`: with structures built
    /// its vertex streams feed their bottom levels (rt-gate's caution).
    pub(crate) fn read(value: &str, builder: bool, unread: &mut Vec<String>) -> (Plan, bool) {
        if value.trim() != "check" {
            return Self::parse_with(value, unread, builder);
        }
        if builder {
            return (Plan::default(), true);
        }
        (Plan { check: true, ..Self::parse("wasted", unread) }, false)
    }

    /// [`Plan::parse`]; with `builder` the preset `wasted` is left out, and
    /// said (the second value).
    fn parse_with(value: &str, unread: &mut Vec<String>, builder: bool) -> (Plan, bool) {
        let mut refused = false;
        let mut parts = Vec::new();
        for text in value.split(';').map(str::trim).filter(|t| !t.is_empty()) {
            let (from, list) = match text.strip_prefix('@').and_then(|t| t.split_once(':')) {
                Some((frame, list)) => match frame.trim().parse::<u64>() {
                    Ok(frame) => (frame, list),
                    Err(_) => {
                        unread.push(text.to_owned());
                        continue;
                    }
                },
                None if text.starts_with('@') => {
                    unread.push(text.to_owned());
                    continue;
                }
                None => (0, text),
            };
            let mut items = Vec::new();
            for item in list.split(',').map(str::trim).filter(|i| !i.is_empty()) {
                if item == "wasted" && builder {
                    refused = true;
                } else if item == "wasted" {
                    items.extend(WASTED.iter().map(|n| Item::Name(n.as_bytes().to_vec())));
                } else if (8..=16).contains(&item.len()) && item.bytes().all(|b| b.is_ascii_hexdigit()) {
                    items.push(Item::Hash(item.to_ascii_lowercase()));
                } else if item.len() >= 4 && item.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                    items.push(Item::Name(item.as_bytes().to_vec()));
                } else {
                    // (a name of under four letters would name half the title)
                    unread.push(item.to_owned());
                }
            }
            if items.is_empty() {
                continue;
            }
            if parts.len() == MOST {
                unread.push(text.to_owned());
                continue;
            }
            parts.push(Part { from, items });
        }
        (Plan { parts, check: false }, refused)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    /// Whether a pipeline that the parts `named` name is dropped at
    /// `frame`: one of them holds, and the plan is not `check`'s.
    pub(crate) fn drops(&self, named: u64, frame: u64) -> bool {
        !self.check && named & self.holding(frame) != 0
    }

    /// The parts that name a pipeline of these shaders (each by its hash and
    /// its container), one bit per part.
    pub(crate) fn naming<'a>(&self, shaders: impl Iterator<Item = (&'a str, &'a [u8])> + Clone) -> u64 {
        let mut mask = 0;
        for (k, part) in self.parts.iter().enumerate() {
            let named = part.items.iter().any(|item| {
                shaders.clone().any(|(hash, container)| match item {
                    Item::Name(name) => container.windows(name.len()).any(|w| w == &name[..]),
                    Item::Hash(start) => hash.starts_with(start.as_str()),
                })
            });
            if named {
                mask |= 1 << k;
            }
        }
        mask
    }

    /// The parts that hold at `frame`, one bit per part.
    pub(crate) fn holding(&self, frame: u64) -> u64 {
        self.parts
            .iter()
            .enumerate()
            .filter(|(_, part)| part.from <= frame)
            .fold(0, |mask, (k, _)| mask | 1 << k)
    }

    /// For the log: each part's first frame and item count.
    fn describe(&self) -> String {
        self.parts
            .iter()
            .map(|p| format!("from frame {}: {} names or hashes", p.from, p.items.len()))
            .collect::<Vec<_>>()
            .join("; ")
    }
}

/// The run's plan, if `VICTORY_SKIP_PASSES` names anything.
pub(crate) fn plan() -> Option<&'static Plan> {
    static PLAN: OnceLock<Plan> = OnceLock::new();
    let plan = PLAN.get_or_init(|| {
        let Ok(value) = std::env::var("VICTORY_SKIP_PASSES") else {
            return Plan::default();
        };
        let mut unread = Vec::new();
        let builder = std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1");
        let (plan, refused) = Plan::read(&value, builder, &mut unread);
        if !unread.is_empty() {
            tracing::warn!(?unread, "VICTORY_SKIP_PASSES: not read (a name of 4 letters or more, 8 to 16 hex digits, `wasted`, `@<frame>:` before a part, or `check` alone)");
        }
        if refused {
            tracing::warn!(
                "VICTORY_SKIP_PASSES: the preset `wasted` (and `check`) is refused while the ray-tracing structure builder is on \
                 (VICTORY_BVH_BUILDER=1): with structures built its vertex streams feed their bottom levels"
            );
        }
        if plan.check {
            CHECK_ON.store(true, std::sync::atomic::Ordering::Relaxed);
            tracing::info!(
                "VICTORY_SKIP_PASSES=check: nothing is dropped; the passes of the preset `wasted` are held against the frame \
                 (counts with the texture queue's lines)"
            );
        } else if !plan.is_empty() {
            tracing::warn!(
                "VICTORY_SKIP_PASSES: the title's passes named there are dropped ({}); what they would have written keeps what it held",
                plan.describe()
            );
        }
        plan
    });
    (!plan.is_empty()).then_some(plan)
}

/// Whether `VICTORY_SKIP_PASSES=check` is on (set when the plan is read).
static CHECK_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
thread_local! {
    /// A test's choice for `VICTORY_SKIP_PASSES=check`, for its thread only.
    pub(crate) static TEST_CHECK: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the check counts (`VICTORY_SKIP_PASSES=check`): asked at every
/// range a list brings up to date or declares written, so one load.
#[inline]
pub(crate) fn check_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_CHECK.get() {
        return on;
    }
    CHECK_ON.load(std::sync::atomic::Ordering::Relaxed)
}

/// `VICTORY_SKIP_PASSES=check`: what proves that leaving the preset's
/// passes out changes no picture, and what leaving them out would return.
///
/// The preset's passes write the ray-tracing structures' vertex streams.
/// Leaving them out is exact if nothing else reads those streams. So while
/// the check is on nothing is dropped, and:
/// - every range a named pass declares written ([`Check::wrote`]) is one
///   of the streams' ranges;
/// - every range a draw or dispatch of ANOTHER pipeline brings up to date
///   or declares written, through a table or a root argument, is held
///   against them ([`Check::read`]): one that meets a stream's range is
///   counted, and that count MUST BE 0;
/// - the pass that brings the buffer views shaders pick by index up to date
///   does so for all of them at once, so a use cannot be tied to one view:
///   the pipelines it ran for are listed, and how often it met a stream's
///   range is said, neither judged.
/// The bytes fetched back and brought in again for the streams' ranges are
/// the copy census's (`VICTORY_COPY_CENSUS=1`), which counts by copy.
#[derive(Default)]
pub(crate) struct Check {
    /// The streams' ranges, as (address, bytes), merged where they meet.
    streams: std::sync::Mutex<Vec<(u64, u64)>>,
    /// Draws and dispatches of named passes; writes they declared, and
    /// their bytes; ranges of other pipelines that met a stream's (MUST BE
    /// 0); ranges the pass for index-picked views met.
    counts: [std::sync::atomic::AtomicU64; 5],
    /// The pipelines the pass for index-picked buffer views ran for (by
    /// address, with their shaders as text; the first 64).
    pickers: std::sync::Mutex<std::collections::BTreeMap<usize, String>>,
}

impl Check {
    /// A named pass declares `[address, address + len)` written.
    fn wrote(&self, address: u64, len: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        self.counts[1].fetch_add(1, Relaxed);
        self.counts[2].fetch_add(len, Relaxed);
        let mut streams = self.streams.lock().unwrap_or_else(|e| e.into_inner());
        let (mut from, mut to) = (address, address.saturating_add(len));
        streams.retain(|&(a, l)| {
            let meets = a <= to && from <= a + l;
            if meets {
                (from, to) = (from.min(a), to.max(a + l));
            }
            !meets
        });
        streams.push((from, to - from));
    }

    /// Whether `[address, address + len)` holds a byte of a stream's range.
    fn meets(&self, address: u64, len: u64) -> bool {
        let streams = self.streams.lock().unwrap_or_else(|e| e.into_inner());
        streams.iter().any(|&(a, l)| address < a + l && a < address.saturating_add(len.max(1)))
    }

    /// A draw or dispatch of a pipeline that is not a named pass brings
    /// `[address, address + len)` up to date or declares it written:
    /// `picked` when it is the pass for index-picked views that does. True
    /// if the range met a stream's and counts against the skip.
    fn read(&self, picked: bool, address: u64, len: u64) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        if !self.meets(address, len) {
            return false;
        }
        self.counts[if picked { 4 } else { 3 }].fetch_add(1, Relaxed);
        !picked
    }

    /// The pass for index-picked buffer views runs for `pipeline`, which
    /// is not a named pass: listed (the first 64).
    fn picker(&self, pipeline: usize, shaders: impl FnOnce() -> String) {
        let mut pickers = self.pickers.lock().unwrap_or_else(|e| e.into_inner());
        if pickers.len() < 64 && !pickers.contains_key(&pipeline) {
            pickers.insert(pipeline, shaders());
        }
    }

    /// The counts, as in the field.
    fn counted(&self) -> [u64; 5] {
        std::array::from_fn(|i| self.counts[i].load(std::sync::atomic::Ordering::Relaxed))
    }
}

/// The run's check.
static CHECK: OnceLock<Check> = OnceLock::new();

fn check() -> &'static Check {
    CHECK.get_or_init(Check::default)
}

thread_local! {
    /// What this thread is making ready: nothing (0), a named pass (1) or a
    /// draw or dispatch of another pipeline (2), and that pipeline.
    static BINDING: std::cell::Cell<(u8, usize)> = const { std::cell::Cell::new((0, 0)) };
    /// Whether this thread is in the pass for index-picked buffer views.
    static PICKING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Until dropped: this thread makes a draw or dispatch ready ([`binding`]).
pub(crate) struct Binding((u8, usize));

impl Drop for Binding {
    fn drop(&mut self) {
        BINDING.set(self.0);
    }
}

/// With the check on: from here until the value is dropped this thread
/// makes a draw or dispatch of `pipeline` ready, a named pass (`named`) or
/// not. A named pass is counted. None with the check off.
pub(crate) fn binding(pipeline: usize, named: bool) -> Option<Binding> {
    if !check_on() {
        return None;
    }
    let before = BINDING.replace((if named { 1 } else { 2 }, pipeline));
    // (Once a draw: an indirect execution makes its draw ready inside its own.)
    if named && before.0 == 0 {
        check().counts[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    Some(Binding(before))
}

/// [`binding`] for the title's pipeline `this`: asked of the pipeline only
/// with the check on.
pub(crate) fn binding_of(this: crate::object::This) -> Option<Binding> {
    if !check_on() {
        return None;
    }
    binding(this as usize, crate::pipeline::pass_named(this))
}

/// Until dropped: this thread is in the pass for index-picked buffer views.
pub(crate) struct Picking(bool);

impl Drop for Picking {
    fn drop(&mut self) {
        PICKING.set(self.0);
    }
}

/// With the check on: the pass that brings index-picked buffer views up to
/// date is asked for by the draw or dispatch this thread makes ready, and
/// runs on this thread until the value is dropped. A pipeline that is not
/// a named pass is listed: it is one whose shaders pick buffer views by
/// index.
pub(crate) fn picking() -> Option<Picking> {
    if !check_on() {
        return None;
    }
    if let (2, pipeline) = BINDING.get() {
        check().picker(pipeline, || crate::pipeline::shaders_text(pipeline as crate::object::This));
    }
    Some(Picking(PICKING.replace(true)))
}

/// With the check on ([`check_on`]): a list is to bring `[address, address +
/// len)` of a title buffer up to date (`Shadow::refresh`).
pub(crate) fn brought(address: u64, len: u64) {
    let (kind, pipeline) = BINDING.get();
    if kind == 2 {
        met(pipeline, address, len, "brought up to date");
    }
}

/// With the check on: a list's shaders may write `[address, address + len)`
/// of a title buffer (`Shadow::gpu_writes`).
pub(crate) fn declared(address: u64, len: u64) {
    match BINDING.get() {
        (1, _) => check().wrote(address, len),
        (2, pipeline) => met(pipeline, address, len, "declared written"),
        _ => {}
    }
}

fn met(pipeline: usize, address: u64, len: u64, how: &'static str) {
    if check().read(PICKING.get(), address, len) {
        let so_far = check().counted()[3];
        if so_far <= 16 {
            tracing::warn!(
                frame = crate::queue::presented() + 1,
                address = format_args!("{address:#x}"),
                bytes = len,
                how,
                pipeline = crate::pipeline::shaders_text(pipeline as crate::object::This),
                so_far,
                "VICTORY_SKIP_PASSES=check: a pass outside the preset has a view over the vertex streams the preset's passes \
                 write: leaving those out would change what it reads (must not happen)"
            );
        }
    }
}

/// For tests: the run's counts ([`Check::counts`]).
#[cfg(test)]
pub(crate) fn counted() -> [u64; 5] {
    check().counted()
}

/// With the texture queue's lines, if `VICTORY_SKIP_PASSES=check` is on:
/// what the check counted since the start.
pub(crate) fn check_line() {
    if !check_on() {
        return;
    }
    let c = check();
    let [passes, declared, bytes, met, picked] = c.counted();
    let frames = crate::queue::presented().max(1) as f64;
    let streams: Vec<String> = c
        .streams
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|&(a, l)| format!("{a:#x}+{l:#x}"))
        .collect();
    let pickers = c.pickers.lock().unwrap_or_else(|e| e.into_inner());
    tracing::info!(
        "VICTORY_SKIP_PASSES=check, since the start: {passes} draws and dispatches of the preset's passes ({:.1} a frame), their \
         writes declared {declared} times ({:.1} MB a frame) over the ranges [{}]; views of OTHER pipelines over those ranges, \
         through tables and root arguments: {met} (MUST BE 0); the pass for buffer views picked by index ran for {} other \
         pipelines and met those ranges {picked} times (not judged): [{}]. Bytes fetched back and brought in again for the \
         ranges: the copy census (VICTORY_COPY_CENSUS=1)",
        passes as f64 / frames,
        bytes as f64 / (1u64 << 20) as f64 / frames,
        streams.join(", "),
        pickers.len(),
        pickers.values().take(12).cloned().collect::<Vec<_>>().join("; ")
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(value: &str) -> (Plan, Vec<String>) {
        let mut unread = Vec::new();
        let plan = Plan::parse(value, &mut unread);
        (plan, unread)
    }

    #[test]
    fn names_hashes_and_the_preset_are_read_and_the_rest_is_named() {
        let (plan, unread) = parse("CS_TraceShadowRays, 559D9F01,wasted,ab,@x:CS_Foo,not a name");
        assert_eq!(unread, ["ab", "@x:CS_Foo", "not a name"]);
        assert_eq!(plan.parts.len(), 1);
        let items = &plan.parts[0].items;
        assert_eq!(items[0], Item::Name(b"CS_TraceShadowRays".to_vec()));
        assert_eq!(items[1], Item::Hash("559d9f01".to_owned()));
        assert_eq!(items.len(), 2 + WASTED.len());
        assert!(parse("").0.is_empty() && parse(" ; ,").0.is_empty());
    }

    #[test]
    fn a_pipeline_is_named_by_a_name_in_a_container_or_by_the_start_of_a_hash() {
        let (plan, unread) = parse("CS_TraceShadowRays;@1200:0ea6fac3,CS_RayMiss;@1300:MS_VS_Other");
        assert!(unread.is_empty());
        let trace = [("559d9f0112345678", &b"....CS_TraceShadowRays_Checkerboard_0123abcd_Wrapped.."[..])];
        let denoise = [("0ea6fac3aaaaaaaa", &b"..CS_DenoiseShadowMaskLDSPacked_.."[..])];
        let pair = [("1111111111111111", &b"MS_VS_Draw"[..]), ("2222222222222222", &b"..PS_Thing CS_RayMiss_x"[..])];
        assert_eq!(plan.naming(trace.iter().copied()), 0b001);
        assert_eq!(plan.naming(denoise.iter().copied()), 0b010);
        // (any shader of a pipeline will do)
        assert_eq!(plan.naming(pair.iter().copied()), 0b010);
        assert_eq!(plan.naming([("3333333333333333", &b"CS_Other"[..])].into_iter()), 0);
    }

    #[test]
    fn a_part_holds_from_its_frame_on() {
        let (plan, _) = parse("CS_Always;@1200:CS_Later;@1300:CS_Last");
        assert_eq!(plan.holding(0), 0b001);
        assert_eq!(plan.holding(1199), 0b001);
        assert_eq!(plan.holding(1200), 0b011);
        assert_eq!(plan.holding(5000), 0b111);
    }

    #[test]
    fn parts_past_the_mask_are_not_taken() {
        let value: Vec<String> = (0..70).map(|k| format!("@{k}:CS_Pass{k}")).collect();
        let (plan, unread) = parse(&value.join(";"));
        assert_eq!(plan.parts.len(), MOST);
        assert_eq!(unread.len(), 6);
    }

    /// With the ray-tracing structure builder on the preset is refused, alone, in a list and as `check`
    /// (what else a list names still holds); with it off `check` names the preset's passes and drops none.
    #[test]
    fn the_preset_is_refused_with_the_builder_on_and_check_drops_nothing() {
        let read = |value: &str, builder: bool| {
            let mut unread = Vec::new();
            let (plan, refused) = Plan::read(value, builder, &mut unread);
            (plan, refused, unread)
        };
        let streams = [("0123456789abcdef", &b"..CSComputeSkinningDefaultVelocity_1c34db0a_Wrapped"[..])];
        let other = [("fedcba9876543210", &b"..CS_ScreenProbes_Inject_6bb493a3_Wrapped"[..])];
        // The builder off: the preset names its passes and drops them.
        let (plan, refused, unread) = read("wasted", false);
        assert!(!refused && unread.is_empty() && !plan.check);
        assert_eq!(plan.parts[0].items.len(), WASTED.len());
        let named = plan.naming(streams.iter().copied());
        assert_eq!((named, plan.naming(other.iter().copied())), (1, 0));
        assert!(plan.drops(named, 0) && !plan.drops(0, 0));
        // `check` alone: the same passes named, none dropped at any frame.
        let (check, refused, unread) = read(" check ", false);
        assert!(!refused && unread.is_empty() && check.check && !check.is_empty());
        assert_eq!(check.naming(streams.iter().copied()), named);
        assert!(!check.drops(named, 0) && !check.drops(named, 5000));
        // A part that holds later drops from its frame on.
        let (later, _, _) = read("@1200:wasted", false);
        assert!(!later.drops(1, 1199) && later.drops(1, 1200));
        // The builder on: refused.
        assert_eq!(read("wasted", true), (Plan::default(), true, vec![]));
        assert_eq!(read("check", true), (Plan::default(), true, vec![]));
        let (plan, refused, unread) = read("wasted,CS_TraceShadowRays;@1200:wasted", true);
        assert!(refused && unread.is_empty());
        assert_eq!(plan.parts.len(), 1);
        assert_eq!(plan.parts[0].items, [Item::Name(b"CS_TraceShadowRays".to_vec())]);
        assert_eq!(plan.naming(streams.iter().copied()), 0, "the streams' passes are not named");
        // And a list without the preset is read as ever.
        assert_eq!(read("CS_TraceShadowRays", true), (Plan::parse("CS_TraceShadowRays", &mut Vec::new()), false, vec![]));
    }

    /// `VICTORY_SKIP_PASSES=check`: a view of another pipeline over a byte of a range the preset's passes
    /// declared written counts against the skip; one beside the range does not; the pass for index-picked
    /// views is counted apart.
    #[test]
    fn a_view_of_another_pipeline_over_a_stream_counts_and_one_beside_it_does_not() {
        let c = Check::default();
        // Named passes declare their writes: two ranges, then one that joins the first.
        c.wrote(0x1000, 0x400);
        c.wrote(0x9000, 0x100);
        c.wrote(0x1200, 0x400);
        assert_eq!(*c.streams.lock().unwrap(), [(0x9000, 0x100), (0x1000, 0x600)]);
        // Over a stream's bytes, at its last byte, reaching its first byte: counted.
        assert!(c.read(false, 0x1100, 0x10));
        assert!(c.read(false, 0x15ff, 1));
        assert!(c.read(false, 0x800, 0x801));
        // Beside it on either side, and an empty range past the other's end: not.
        assert!(!c.read(false, 0x1600, 0x100));
        assert!(!c.read(false, 0x800, 0x800));
        assert!(!c.read(false, 0x9100, 0));
        assert_eq!(c.counted(), [0, 3, 0x400 + 0x100 + 0x400, 3, 0]);
        // The pass for index-picked views: counted apart, never against the skip, its pipelines listed once.
        assert!(!c.read(true, 0x1100, 0x10));
        assert!(!c.read(true, 0x4000, 0x10));
        c.picker(7, || "a pipeline".to_owned());
        c.picker(7, || unreachable!("listed once"));
        assert_eq!(c.counted()[3..], [3, 1]);
        assert_eq!(c.pickers.lock().unwrap().values().collect::<Vec<_>>(), ["a pipeline"]);
    }
}
