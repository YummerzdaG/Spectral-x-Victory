//! The host's side of copies in the card's memory
//! ([`crate::shadow::cards`], `VICTORY_CARD_BUFFERS=1`): our lists that
//! bring their card side up to date before a submission, compare what the
//! submission's shaders may have written after it, and fetch the pieces that
//! changed. Ported from fxceless/victory-port (GPL-3.0), its `host.rs`
//! `card_before` / `card_back`, without its relay and late-wait paths (this
//! host waits for every submission).

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Threading::{INFINITE, WaitForSingleObject};
use windows::core::Interface;

use super::{Host, fail, name, transition, uav_barrier};
use crate::shadow::{CARD_STATS, CardSpan, Shadow};

/// One of our lists: its allocator and the list (closed when idle).
type Ours = (ID3D12CommandAllocator, ID3D12GraphicsCommandList);

/// What the host keeps for copies in the card's own memory: our three lists
/// and the compare. Every submission is waited for before the next one is
/// prepared, so one of each is enough.
struct CardWork {
    /// Before a submission's lists: what changed on the copies' CPU side
    /// goes to their card side, and the pieces sent up are hashed again.
    sync: Ours,
    /// After them: the compare of the declared ranges' pieces with their
    /// hashes.
    check: Ours,
    /// After it ran: the pieces that differ come down.
    fetch: Ours,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// One dword per piece compared, set where the piece's hash changed: PC
    /// memory, mapped (buffer, mapping, bytes).
    differs: (ID3D12Resource, usize, u64),
    /// Where the pieces that differ are fetched to: PC memory, mapped.
    fetched: Option<(ID3D12Resource, usize, u64)>,
}

// SAFETY: D3D12 objects (free-threaded) and persistent mappings, used only
// under the submission lock.
unsafe impl Send for CardWork {}

static CARD_WORK: Mutex<Option<CardWork>> = Mutex::new(None);

/// The hash of a range's 64 KiB pieces (cut at multiples of 64 KiB of title
/// memory, as `Shadow::card_piece` cuts them), one thread per piece: with
/// `compare` 0 the hashes are stored; else `differs` gets a dword per piece,
/// 1 where the hash is not the one stored. The offsets are widened to 16
/// bytes; buffers are multiples of 64 KiB, and a piece flagged for a byte
/// just outside the range costs a fetch that finds nothing.
pub(crate) const CARD_COMPARE: &str = r#"
#define RS "RootConstants(num32BitConstants=6, b0), SRV(t0), UAV(u0), UAV(u1)"
cbuffer Span : register(b0) {
    uint first;    // the first piece
    uint skew;     // where the copy starts in its piece 0
    uint size;     // the copy's buffer, in bytes (a multiple of 64 KiB)
    uint pieces;
    uint out_at;   // the first piece's dword in `differs`, in bytes
    uint compare;  // 0: the hashes are stored; else compared with those stored
};
ByteAddressBuffer now : register(t0);
// 16 bytes per piece of the copy: the hash of its bytes when they were
// last sent up (or hashed whole, the first time).
RWByteAddressBuffer hashes : register(u0);
RWByteAddressBuffer differs : register(u1);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= pieces) return;
    uint piece = first + id.x;
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u;
    hi = (hi + 15u) & ~15u;
    uint4 h = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu);
    [loop]
    for (uint at = lo; at < hi; at += 16u) {
        h = (h ^ now.Load4(at)) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    if (compare != 0u) {
        differs.Store(out_at + id.x * 4u, any(h != hashes.Load4(piece * 16u)) ? 1u : 0u);
    } else {
        hashes.Store4(piece * 16u, h);
    }
}
"#;

/// The resource states our lists need of a copy's card side.
const COPY_DEST: u32 = 0x400;
const COPY_SOURCE: u32 = 0x800;
const NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
const UNORDERED_ACCESS: u32 = 0x8;

/// The state a read by our lists (`wanted`) uses of a buffer whose tracked
/// state is `state`: `state` itself if it is a read state holding `wanted`
/// (no barrier), else `wanted`.
fn read_state(state: u32, wanted: u32) -> u32 {
    if state != 0 && state & (UNORDERED_ACCESS | COPY_DEST) == 0 && state & wanted == wanted {
        state
    } else {
        wanted
    }
}

/// A barrier from `before` to `after` of `buffer`, if they differ.
fn moved(list: &ID3D12GraphicsCommandList, buffer: &ID3D12Resource, before: u32, after: u32) {
    if before != after {
        // SAFETY: an open list of ours; a live buffer.
        unsafe {
            list.ResourceBarrier(&[transition(
                buffer,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATES(after as i32),
            )]);
        }
    }
}

/// One declared range of a copy in the card's memory, in a submission.
pub(super) struct CardRange {
    shadow: Arc<Shadow>,
    span: CardSpan,
    /// Its first piece's dword in the compare's results.
    at: u32,
    /// Whether the card compares it; else every piece is fetched.
    compared: bool,
}

/// What a submission does for copies in the card's memory.
pub(super) struct CardPlan {
    ranges: Vec<CardRange>,
    /// The copies whose card side was brought up to date, alive until the
    /// submission has run.
    _synced: Vec<Arc<Shadow>>,
}

/// Since the last frame line: hash passes after ranges were sent up, the
/// pieces they hashed, and compare passes after the lists.
pub(crate) static CARD_PASSES: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Frames presented since the last [`log_card_line`].
static CARD_FRAMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Counts a presented frame for [`log_card_line`].
pub(super) fn count_frame() {
    CARD_FRAMES.fetch_add(1, Ordering::Relaxed);
}

/// The frame line's part for copies in the card's memory: per frame since
/// the last one.
pub(super) fn log_card_line() {
    let frames = CARD_FRAMES.swap(0, Ordering::Relaxed).max(1) as f64;
    let card = crate::shadow::card_stats();
    let [passes, pieces, compares] =
        [0, 1, 2].map(|i| CARD_PASSES[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let per_frame = |i: usize| card[i] as f64 / frames;
    tracing::info!(
        "host copies in the card's memory: {} copies {} MB, their hashes {} KB; per frame: {:.1} MB sent up in          {:.0} ranges, {passes:.0} hash passes over {pieces:.0} pieces, {compares:.0} compare passes over {:.0}          pieces, {:.0} pieces fetched ({:.1} MB) with {:.1} more waits for the card ({:.1} ms)",
        card[7],
        card[8] >> 20,
        card[9] >> 10,
        per_frame(0) / 1e6,
        per_frame(1),
        per_frame(2),
        per_frame(3),
        per_frame(4) / 1e6,
        per_frame(5),
        per_frame(6) / 1e3,
    );
}

impl Host {
    /// Whether the host has what copies in the card's memory need (our lists
    /// and the compare); made at the first ask. A copy goes to the card's
    /// memory only if it has.
    pub(crate) fn card_ready(&self) -> bool {
        static READY: OnceLock<bool> = OnceLock::new();
        *READY.get_or_init(|| match self.make_card_work() {
            Ok(work) => {
                *CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()) = Some(work);
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no host copies in the card's memory: the compare could not be made");
                false
            }
        })
    }

    fn make_card_work(&self) -> windows::core::Result<CardWork> {
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: the source and names live through the call; the out
        // pointer is ours.
        unsafe {
            D3DCompile(
                CARD_COMPARE.as_ptr().cast(),
                CARD_COMPARE.len(),
                windows::core::s!("card compare"),
                None,
                None,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
                0,
                0,
                &mut code,
                None,
            )?;
        }
        let code = code.ok_or_else(windows::core::Error::empty)?;
        let ours = |what: &'static str| -> windows::core::Result<Ours> {
            // SAFETY: plain object creation; the list is closed until used.
            unsafe {
                let allocator: ID3D12CommandAllocator = self
                    .device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                    0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    &allocator,
                    None,
                )?;
                name(&list, || what.into());
                list.Close()?;
                Ok((allocator, list))
            }
        };
        // A megabyte of results: 262,144 pieces, 16 GB of declared ranges in
        // one submission.
        const RESULTS: u64 = 1 << 20;
        let (differs, data) = self
            .shared_buffer(RESULTS)
            .ok_or_else(windows::core::Error::empty)?;
        name(&differs, || "card compare results".into());
        // SAFETY: the blob's own bytes; the root signature is inside the
        // shader.
        unsafe {
            let bytes = std::slice::from_raw_parts(
                code.GetBufferPointer().cast::<u8>(),
                code.GetBufferSize(),
            );
            let root: ID3D12RootSignature = self.device.CreateRootSignature(0, bytes)?;
            let pso: ID3D12PipelineState =
                self.device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: bytes.as_ptr().cast(),
                            BytecodeLength: bytes.len(),
                        },
                        ..Default::default()
                    })?;
            Ok(CardWork {
                sync: ours("card copies: send up")?,
                check: ours("card copies: compare")?,
                fetch: ours("card copies: fetch")?,
                root,
                pso,
                differs: (differs, data as usize, RESULTS),
                fetched: None,
            })
        }
    }

    /// Before a submission's lists run (and before their preludes move the
    /// copies' tracked states), for copies in the card's memory: what changed
    /// on their CPU side since the last submission goes to their card side,
    /// and the pieces sent up are hashed again (a list of ours, run now; the
    /// submission's lists follow it on the queue). `back` is what the
    /// submission's shaders may write. `None` if there is nothing to do.
    pub(super) fn card_before(&self, back: &[(Arc<Shadow>, usize, usize)]) -> Option<CardPlan> {
        // The ranges this submission's shaders may write, per copy.
        let mut declared: crate::shadow::CopyRanges = Vec::new();
        for (shadow, address, len) in back {
            if !shadow.carded() {
                continue;
            }
            let range = (*address, *address + *len);
            match declared.iter_mut().find(|(s, _)| Arc::ptr_eq(s, shadow)) {
                Some((_, ranges)) => ranges.push(range),
                None => declared.push((shadow.clone(), vec![range])),
            }
        }
        let mut dirty = crate::shadow::card_dirty();
        if declared.is_empty() && dirty.is_empty() {
            return None;
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let work = work.as_mut()?;
        // A copy whose shader writes are declared for the first time gets
        // its hashes, every piece.
        let mut whole: Vec<Arc<Shadow>> = Vec::new();
        for (shadow, _) in &declared {
            if shadow.card_make_hashes(|bytes| {
                let hashes = self.default_buffer(bytes)?;
                name(&hashes, || {
                    "title buffer on the card, hashes of its pieces".into()
                });
                Some(hashes)
            }) {
                whole.push(shadow.clone());
                if !dirty.iter().any(|(s, _)| Arc::ptr_eq(s, shadow)) {
                    dirty.push((shadow.clone(), Vec::new()));
                }
            }
        }
        if !dirty.is_empty() {
            let (allocator, list) = &work.sync;
            // SAFETY: the list's last run finished (it ran ahead of a
            // submission that was waited for); live buffers, and the ranges
            // lie in them.
            let recorded = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    list.SetComputeRootSignature(&work.root);
                    list.SetPipelineState(&work.pso);
                    list.SetComputeRootUnorderedAccessView(
                        3,
                        work.differs.0.GetGPUVirtualAddress(),
                    );
                    for (shadow, ranges) in &dirty {
                        let Some((staging, hashes, size)) = shadow.card_sides() else {
                            continue;
                        };
                        let state = shadow.state.load(Ordering::Relaxed);
                        let read = read_state(state, NON_PIXEL_SHADER_RESOURCE);
                        if !ranges.is_empty() {
                            moved(list, &shadow.buffer, state, COPY_DEST);
                            for &(a, b) in ranges {
                                list.CopyBufferRegion(
                                    &shadow.buffer,
                                    a as u64,
                                    staging,
                                    a as u64,
                                    (b - a) as u64,
                                );
                                CARD_STATS[0].fetch_add((b - a) as u64, Ordering::Relaxed);
                            }
                            CARD_STATS[1].fetch_add(ranges.len() as u64, Ordering::Relaxed);
                        }
                        let Some(hashes) = hashes else {
                            if !ranges.is_empty() {
                                moved(list, &shadow.buffer, COPY_DEST, state);
                            }
                            continue;
                        };
                        moved(
                            list,
                            &shadow.buffer,
                            if ranges.is_empty() { state } else { COPY_DEST },
                            read,
                        );
                        list.SetComputeRootShaderResourceView(
                            1,
                            shadow.buffer.GetGPUVirtualAddress(),
                        );
                        list.SetComputeRootUnorderedAccessView(2, hashes.GetGPUVirtualAddress());
                        let runs: Vec<CardSpan> = if whole.iter().any(|s| Arc::ptr_eq(s, shadow)) {
                            vec![shadow.card_run(0, usize::MAX)]
                        } else {
                            ranges.iter().map(|&(a, b)| shadow.card_run(a, b)).collect()
                        };
                        // Each piece once: two threads hashing one piece
                        // would race on its hash.
                        let runs = crate::shadow::joined_piece_runs(runs);
                        CARD_PASSES[0].fetch_add(runs.len() as u64, Ordering::Relaxed);
                        CARD_PASSES[1].fetch_add(
                            runs.iter().map(|r| u64::from(r.pieces)).sum::<u64>(),
                            Ordering::Relaxed,
                        );
                        for run in runs {
                            let constants = [run.first, run.skew, size as u32, run.pieces, 0, 0];
                            list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                            list.Dispatch(run.pieces.div_ceil(64), 1, 1);
                        }
                        moved(list, &shadow.buffer, read, state);
                    }
                    list.Close()?;
                    self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                    Ok(())
                })()
            };
            if let Err(e) = recorded {
                fail(format_args!(
                    "host copies in the card's memory could not be brought up to date ({e})"
                ));
            }
        }
        let mut plan = CardPlan {
            ranges: Vec::new(),
            _synced: dirty.into_iter().map(|(shadow, _)| shadow).collect(),
        };
        // Each byte once, as the copy-back joins the declared ranges.
        let mut at = 0u32;
        for (shadow, ranges) in declared {
            let hashed = shadow
                .card_sides()
                .is_some_and(|(_, hashes, _)| hashes.is_some());
            for (from, to) in crate::shadow::joined(ranges) {
                let Some(span) = shadow.card_span(from, to) else {
                    continue;
                };
                let compared = hashed && u64::from(at + span.pieces) * 4 <= work.differs.2;
                plan.ranges.push(CardRange {
                    shadow: shadow.clone(),
                    span,
                    at,
                    compared,
                });
                if compared {
                    at += span.pieces;
                }
            }
        }
        Some(plan)
    }

    /// After the preludes of a submission's lists (the copies' tracked states
    /// are those its last list leaves): the compare of the plan's declared
    /// ranges, to run right after the lists. `None` if nothing is compared.
    pub(super) fn card_check(&self, plan: &CardPlan) -> Option<ID3D12CommandList> {
        if !plan.ranges.iter().any(|r| r.compared) {
            return None;
        }
        let work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let work = work.as_ref()?;
        let (allocator, list) = &work.check;
        // SAFETY: the list's last run finished (its submission was waited
        // for); live buffers; the compare's own root signature.
        let recorded = unsafe {
            (|| -> windows::core::Result<ID3D12CommandList> {
                allocator.Reset()?;
                list.Reset(allocator, None)?;
                // What the submission's shaders wrote, first.
                list.ResourceBarrier(&[uav_barrier(None)]);
                list.SetComputeRootSignature(&work.root);
                list.SetPipelineState(&work.pso);
                list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                let mut i = 0;
                let ranges = &plan.ranges;
                while i < ranges.len() {
                    // The ranges of one copy, together.
                    let shadow = &ranges[i].shadow;
                    let mut end = i;
                    while end < ranges.len() && Arc::ptr_eq(&ranges[end].shadow, shadow) {
                        end += 1;
                    }
                    if let Some((_, Some(hashes), size)) = shadow.card_sides()
                        && ranges[i..end].iter().any(|r| r.compared)
                    {
                        let state = shadow.state.load(Ordering::Relaxed);
                        let read = read_state(state, NON_PIXEL_SHADER_RESOURCE);
                        moved(list, &shadow.buffer, state, read);
                        list.SetComputeRootShaderResourceView(
                            1,
                            shadow.buffer.GetGPUVirtualAddress(),
                        );
                        list.SetComputeRootUnorderedAccessView(2, hashes.GetGPUVirtualAddress());
                        for r in ranges[i..end].iter().filter(|r| r.compared) {
                            let constants = [
                                r.span.first,
                                r.span.skew,
                                size as u32,
                                r.span.pieces,
                                r.at * 4,
                                1,
                            ];
                            list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                            list.Dispatch(r.span.pieces.div_ceil(64), 1, 1);
                            CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
                        }
                        moved(list, &shadow.buffer, read, state);
                    }
                    i = end;
                }
                list.Close()?;
                list.cast()
            })()
        };
        match recorded {
            Ok(list) => Some(list),
            Err(e) => fail(format_args!(
                "the compare of host copies in the card's memory could not be recorded ({e})"
            )),
        }
    }

    /// After a submission ran (its compare too), for copies in the card's
    /// memory: the pieces of the declared ranges that the compare flagged
    /// (all of a range it did not compare) are fetched, with one more wait
    /// for the card, and what shaders wrote in them goes into title memory.
    /// `submitted` is the last value signalled on the fence. Returns the
    /// bytes written to title memory.
    pub(super) fn card_back(
        &self,
        plan: &CardPlan,
        submitted: &mut u64,
        woken: &mut crate::fence::Woken,
    ) -> u64 {
        if plan.ranges.is_empty() {
            return 0;
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return 0;
        };
        // SAFETY: the mapping of the results, which the compare (it has run)
        // wrote.
        let differs = unsafe {
            std::slice::from_raw_parts(work.differs.1 as *const u32, (work.differs.2 / 4) as usize)
        };
        // The pieces to fetch: the range, the offsets in its copy, and where
        // the bytes come down. Each piece once (joined ranges of one copy do
        // not share bytes, but two of them can share a piece).
        let mut seen = std::collections::HashSet::new();
        let mut pieces: Vec<(usize, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        for (i, r) in plan.ranges.iter().enumerate() {
            for p in 0..r.span.pieces {
                if r.compared && differs[(r.at + p) as usize] == 0 {
                    continue;
                }
                let (lo, hi) = r.shadow.card_piece(&r.span, p);
                if lo < hi && seen.insert((Arc::as_ptr(&r.shadow) as usize, lo, hi)) {
                    pieces.push((i, lo, hi, total));
                    total += (hi - lo) as u64;
                }
            }
            CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
        }
        if pieces.is_empty() {
            return 0;
        }
        if work.fetched.as_ref().is_none_or(|f| f.2 < total) {
            let size = total.next_multiple_of(16 << 20);
            work.fetched = self.shared_buffer(size).map(|(buffer, data)| {
                name(&buffer, || "card copies: fetched pieces".into());
                (buffer, data as usize, size)
            });
        }
        let Some((fetched, data, _)) = &work.fetched else {
            fail(format_args!(
                "no memory to fetch what shaders wrote to the card's memory ({total} bytes)"
            ));
        };
        let waiting = std::time::Instant::now();
        let (allocator, list) = &work.fetch;
        // SAFETY: the list's last run was waited for; live buffers; the fence
        // and event are ours, under the submission lock.
        let ran = unsafe {
            (|| -> windows::core::Result<()> {
                allocator.Reset()?;
                list.Reset(allocator, None)?;
                let mut states: Vec<(usize, u32, u32)> = Vec::new();
                for &(i, _, _, _) in &pieces {
                    let shadow = &plan.ranges[i].shadow;
                    let key = Arc::as_ptr(shadow) as usize;
                    if !states.iter().any(|s| s.0 == key) {
                        let state = shadow.state.load(Ordering::Relaxed);
                        let read = read_state(state, COPY_SOURCE);
                        moved(list, &shadow.buffer, state, read);
                        states.push((key, state, read));
                    }
                }
                for &(i, lo, hi, at) in &pieces {
                    list.CopyBufferRegion(
                        fetched,
                        at,
                        &plan.ranges[i].shadow.buffer,
                        lo as u64,
                        (hi - lo) as u64,
                    );
                }
                for (key, state, read) in states {
                    if let Some(r) = plan
                        .ranges
                        .iter()
                        .find(|r| Arc::as_ptr(&r.shadow) as usize == key)
                    {
                        moved(list, &r.shadow.buffer, read, state);
                    }
                }
                list.Close()?;
                self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                *submitted += 1;
                self.queue.Signal(&self.fence, *submitted)?;
                self.fence.SetEventOnCompletion(*submitted, self.event)?;
                WaitForSingleObject(self.event, INFINITE);
                Ok(())
            })()
        };
        if let Err(e) = ran {
            fail(format_args!(
                "what shaders wrote to the card's memory could not be fetched ({e})"
            ));
        }
        CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
        CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
        CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
        CARD_STATS[6].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
        let mut title = Vec::new();
        let mut written = 0u64;
        // Pages made equal to title memory, per range.
        let mut synced: Vec<Vec<usize>> = vec![Vec::new(); plan.ranges.len()];
        for &(i, lo, hi, at) in &pieces {
            let shadow = &plan.ranges[i].shadow;
            // SAFETY: the mapping of the fetched bytes, `total` of them; the
            // copy into it has run.
            let gpu =
                unsafe { std::slice::from_raw_parts((*data + at as usize) as *const u8, hi - lo) };
            let (bytes, same) = shadow.card_merge(lo, gpu, &mut title, woken);
            written += bytes as u64;
            // A piece is a title page (both 64 KiB, on the same lines).
            if same {
                synced[i].push(shadow.page_of(lo));
            }
        }
        for (r, synced) in plan.ranges.iter().zip(synced) {
            r.shadow
                .note_synced(r.span.from as usize, r.span.to as usize, synced);
        }
        written
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A buffer on the card with `bytes`, made through an upload copy.
    fn on_card(host: &Host, bytes: &[u8]) -> (ID3D12Resource, ID3D12Resource, *mut u8) {
        let size = bytes.len() as u64;
        let card = host.default_buffer(size).unwrap();
        let (staging, data) = host.shared_buffer(size).unwrap();
        // SAFETY: the mapping holds `size` bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), data, bytes.len()) };
        (card, staging, data)
    }

    /// Records `record` into a fresh list, runs it and waits for it.
    fn run(host: &Host, record: impl FnOnce(&ID3D12GraphicsCommandList)) {
        let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: plain object creation; our own fence and event under the
        // submission lock.
        unsafe {
            let allocator: ID3D12CommandAllocator = host
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap();
            let list: ID3D12GraphicsCommandList = host
                .device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .unwrap();
            record(&list);
            list.Close().unwrap();
            host.queue
                .ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            *submitted += 1;
            host.queue.Signal(&host.fence, *submitted).unwrap();
            host.fence
                .SetEventOnCompletion(*submitted, host.event)
                .unwrap();
            WaitForSingleObject(host.event, INFINITE);
        }
    }

    /// The hash on the card flags exactly the pieces whose bytes changed
    /// since they were hashed, whatever byte of a piece changed and wherever
    /// the copy starts in its first piece; a piece written back to its old
    /// bytes is not flagged.
    #[test]
    fn the_compare_on_the_card_flags_exactly_the_changed_pieces() {
        let Some(host) = crate::host::host() else {
            return;
        };
        if !host.card_ready() {
            return;
        }
        const PIECES: usize = 6;
        let size = PIECES * crate::shadow::PIECE;
        let bytes: Vec<u8> = (0..size).map(|i| (i * 7 + i / 4096) as u8).collect();
        let (card, staging, data) = on_card(host, &bytes);
        let hashes = host
            .default_buffer(crate::shadow::card_hash_bytes(size as u64))
            .unwrap();
        // Skew 0x1f00: the copy starts 0x1f00 into title piece 0, so it has
        // PIECES + 1 pieces, the first and last short.
        let skew = 0x1f00u32;
        let span = CardSpan {
            from: 0,
            to: size as u32,
            first: 0,
            pieces: PIECES as u32 + 1,
            skew,
        };
        // The compare's root signature and pipeline, outside the lock (the
        // submission lock is taken after it in `execute`, before it here),
        // with results of the test's own.
        let (root, pso) = {
            let work = CARD_WORK.lock().unwrap();
            let work = work.as_ref().unwrap();
            (work.root.clone(), work.pso.clone())
        };
        let (results, results_data) = host.shared_buffer(1 << 16).unwrap();
        // SAFETY: test buffers that live through the run; their mappings hold the offsets used.
        let pass = |list: &ID3D12GraphicsCommandList, compare: u32| unsafe {
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetComputeRootShaderResourceView(1, card.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(2, hashes.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(3, results.GetGPUVirtualAddress());
            let constants = [span.first, span.skew, size as u32, span.pieces, 0, compare];
            list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
            list.Dispatch(1, 1, 1);
        };
        // SAFETY: the mapping of the results, read after the runs that wrote
        // them.
        let differs = || unsafe {
            std::slice::from_raw_parts(results_data as *const u32, span.pieces as usize).to_vec()
        };
        // Up, then hashed.
        // SAFETY: test buffers that live through the run; their mappings hold the offsets used.
        run(host, |list| unsafe {
            list.CopyBufferRegion(&card, 0, &staging, 0, size as u64);
            list.ResourceBarrier(&[transition(
                &card,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
            pass(list, 0);
        });
        run(host, |list| pass(list, 1));
        assert_eq!(differs(), vec![0; span.pieces as usize], "nothing changed");
        // Change one byte in piece 0 (offset 5), the last byte of piece 2
        // (title piece lines are 0x10000 - skew + k * 0x10000), and one dword
        // in the last piece.
        let piece_end = |k: usize| (k + 1) * crate::shadow::PIECE - skew as usize;
        let changes = [5usize, piece_end(2) - 1, size - 4];
        let mut changed = bytes.clone();
        for &at in &changes {
            changed[at] ^= 0x5a;
        }
        // Piece 4: written, then back to its old bytes.
        let same = piece_end(3) + 100;
        // SAFETY: the mapping holds `size` bytes.
        unsafe { std::ptr::copy_nonoverlapping(changed.as_ptr(), data, size) };
        // SAFETY: test buffers that live through the run; their mappings hold the offsets used.
        run(host, |list| unsafe {
            list.CopyBufferRegion(&card, 0, &staging, 0, size as u64);
            list.ResourceBarrier(&[transition(
                &card,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
            pass(list, 1);
        });
        let mut want = vec![0u32; span.pieces as usize];
        for &at in &changes {
            want[(at + skew as usize) / crate::shadow::PIECE] = 1;
        }
        assert_eq!(differs(), want, "the pieces changed: {changes:?}");
        assert_eq!(want, [1, 0, 1, 0, 0, 0, 1]);
        // Hashed again: nothing differs; piece 4 changed and changed back.
        // SAFETY: test buffers that live through the run; their mappings hold the offsets used.
        run(host, |list| unsafe {
            list.ResourceBarrier(&[transition(
                &card,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
            pass(list, 0);
        });
        // SAFETY: test buffers that live through the run; their mappings hold the offsets used.
        unsafe {
            data.add(same).write(data.add(same).read() ^ 1);
        }
        // SAFETY: test buffers that live through the run; their mappings hold the offsets used.
        run(host, |list| unsafe {
            list.CopyBufferRegion(&card, 0, &staging, 0, size as u64)
        });
        // SAFETY: test buffers that live through the run; their mappings hold the offsets used.
        unsafe {
            data.add(same).write(data.add(same).read() ^ 1);
        }
        // SAFETY: test buffers that live through the run; their mappings hold the offsets used.
        run(host, |list| unsafe {
            list.CopyBufferRegion(&card, 0, &staging, 0, size as u64);
            list.ResourceBarrier(&[transition(
                &card,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
            pass(list, 1);
        });
        assert_eq!(
            differs(),
            vec![0; span.pieces as usize],
            "a piece back to its bytes is not flagged"
        );
    }

    /// Title memory the test owns: write-watched, `pages` 64 KiB pages.
    struct Title {
        base: usize,
    }

    impl Title {
        fn new(pages: usize) -> Title {
            use windows_sys::Win32::System::Memory::{
                MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
            };
            const MEM_WRITE_WATCH: u32 = 0x20_0000;
            // SAFETY: a new committed, write-watched allocation the test owns.
            let at = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    pages * crate::watch::PAGE,
                    MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                    PAGE_READWRITE,
                )
            };
            assert!(!at.is_null());
            Title { base: at as usize }
        }
    }

    impl Drop for Title {
        fn drop(&mut self) {
            use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
            // SAFETY: allocated with VirtualAlloc in `new`.
            unsafe { VirtualFree(self.base as *mut _, 0, MEM_RELEASE) };
        }
    }

    /// The card side's bytes of `shadow`, read back.
    fn card_bytes(host: &Host, shadow: &Shadow, len: usize) -> Vec<u8> {
        let (back, data) = host.shared_buffer(len as u64).unwrap();
        // SAFETY: test buffers that live through the run; their mappings hold the offsets used.
        run(host, |list| unsafe {
            list.CopyBufferRegion(&back, 0, &shadow.buffer, 0, len as u64)
        });
        // SAFETY: the mapping holds `len` bytes, written by the copy.
        unsafe { std::slice::from_raw_parts(data, len).to_vec() }
    }

    /// Through `Host::execute`: a submission's shader writes to a copy in the
    /// card's memory reach title memory, byte by byte, without touching what
    /// the title wrote beside them meanwhile, and the next submission brings
    /// the card side to where title memory is. A range declared written that
    /// shaders left alone changes nothing.
    #[test]
    fn shader_writes_to_a_card_copy_reach_title_memory() {
        let Some(host) = crate::host::host() else {
            return;
        };
        const PAGE: usize = crate::watch::PAGE;
        let title = Title::new(4);
        // The buffer starts 0x100 into a title page and is 3 pages long.
        let start = title.base + 0x100;
        let len = 3 * PAGE;
        let bytes: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
        // SAFETY: inside the test's allocation.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), start as *mut u8, len) };
        let Some(shadow) = Shadow::carded_for_test(start, len) else {
            return;
        };
        // What the "shader" writes: 8 bytes at offset PAGE + 0x40.
        let (upload, upload_data) = host.shared_buffer(1 << 16).unwrap();
        // SAFETY: the mapping holds 64 KiB.
        unsafe { upload_data.write_bytes(0xee, 8) };
        let wrote = PAGE + 0x40;
        // The title writes offset PAGE + 0x400 meanwhile (same piece), and
        // offset 0x10 (another piece, also declared).
        let beside = [PAGE + 0x400, 0x10];
        let list = host.new_list().unwrap();
        list.defer_refresh(&shadow, start, len);
        list.defer_gpu_write(&shadow, start, 2 * PAGE);
        for at in beside {
            // SAFETY: test buffers that live through the run; their mappings hold the offsets used.
            list.defer(start + at, 1, move || unsafe {
                ((start + at) as *mut u8).write(0x33)
            });
        }
        // SAFETY: an open list; live buffers.
        unsafe {
            list.list
                .CopyBufferRegion(&shadow.buffer, wrote as u64, &upload, 0, 8)
        };
        list.close();
        host.execute(&[&list]);
        // SAFETY: inside the test's allocation.
        let now = unsafe { std::slice::from_raw_parts(start as *const u8, len).to_vec() };
        let mut want = bytes.clone();
        want[wrote..wrote + 8].fill(0xee);
        for at in beside {
            want[at] = 0x33;
        }
        for (at, (n, w)) in now.iter().zip(&want).enumerate() {
            assert_eq!(n, w, "title byte {at:#x}");
        }
        // The next submission (nothing declared) sends the merged piece up:
        // the card side is title memory again.
        let refresh = host.new_list().unwrap();
        refresh.defer_refresh(&shadow, start, len);
        refresh.close();
        host.execute(&[&refresh]);
        assert!(
            card_bytes(host, &shadow, len) == want,
            "the card side after the merge"
        );
        // Declared again, written by nobody: title memory stays.
        let idle = host.new_list().unwrap();
        idle.defer_refresh(&shadow, start, len);
        idle.defer_gpu_write(&shadow, start, len);
        idle.close();
        host.execute(&[&idle]);
        // SAFETY: inside the test's allocation.
        let after = unsafe { std::slice::from_raw_parts(start as *const u8, len).to_vec() };
        assert!(after == want, "a declared range nobody wrote");
        assert!(shadow.nothing_pending());
    }
}
