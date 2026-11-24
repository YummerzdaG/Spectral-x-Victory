//! Host descriptor heaps behind the title's shader-visible heaps (decision
//! 0007, step 3). Translated shaders index the heaps directly at the
//! title's descriptor positions, so each host heap keeps the title heap's
//! order: slot `i` is made from what the title wrote at slot `i`, when it
//! writes it (view creation and descriptor copies) and again when a draw
//! reads it through a table and finds the slot changed.

use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{VIEW_TAG, View, view_at};
use crate::host::host;

pub(crate) struct HostHeap {
    pub(crate) heap: ID3D12DescriptorHeap,
    cpu: usize,
    step: u32,
    /// Slots mirroring the title's; view heaps have `dynamic` more.
    count: u32,
    /// Dynamic slots past `count` (none in sampler heaps): [`DYNAMIC`]
    /// where the host takes them, else [`MIN_DYNAMIC`].
    dynamic: u32,
    /// With shader breadcrumbs: the slot after the dynamic ones holds the
    /// breadcrumb buffer's UAV (see [`crate::breadcrumb`]).
    crumb: bool,
    sampler: bool,
    /// The record (view index and generation) each slot was last made from.
    made: Mutex<Vec<u64>>,
    /// The host resource each slot views, held while the slot does: shaders
    /// index heaps directly, so a slot the title has not rewritten since it
    /// released the resource may still be read, and a freed host resource
    /// read there is a GPU page fault (the console reads stale memory).
    kept: Mutex<Vec<Option<ID3D12Resource>>>,
    /// Dynamic slot allocator segregating single-slot (`n == 1`) from
    /// multi-slot table (`n > 1`) allocations until lists are reset.
    next: Mutex<DynamicPool>,
    /// Per-slot element byte stride (`u32`) for structured buffers whose
    /// stride shader analysis could not recover statically.
    strides: Option<StrideTable>,
    /// The acceleration-structure address each slot's view names, for the
    /// BVH window (`crate::bvh_window`): dword 0 the slot count, then two
    /// dwords per slot (0 for other views).
    bvh_as: Option<StrideTable>,
    /// Whether the heap's last slot (past the dynamic ones) views the BVH
    /// window's arena.
    bvh_arena: std::sync::atomic::AtomicBool,
}

struct StrideTable {
    _resource: ID3D12Resource,
    ptr: usize,
    gpu: u64,
    len: u32,
}

impl StrideTable {
    fn new(device: &ID3D12Device, len: u32) -> Option<Self> {
        let bytes = (u64::from(len) * 4).max(4);
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut resource: Option<ID3D12Resource> = None;
        let mut p = std::ptr::null_mut();
        // SAFETY: plain committed upload buffer creation and persistent CPU map.
        let gpu = unsafe {
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_UPLOAD,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut resource,
                )
                .ok()?;
            let res = resource.as_ref()?;
            res.Map(0, None, Some(&mut p)).ok()?;
            std::ptr::write_bytes(p.cast::<u8>(), 0, bytes as usize);
            res.GetGPUVirtualAddress()
        };
        Some(Self {
            _resource: resource?,
            ptr: p as usize,
            gpu,
            len,
        })
    }
}

/// Free-slot tracker separating top-down single-slot (`n == 1`) and bottom-up
/// multi-slot (`n > 1`) allocations inside the dynamic descriptor range.
struct DynamicPool {
    /// Bottom-up search cursor for multi-slot tables (`n > 1`).
    head: usize,
    /// Top-down search cursor for single-slot allocations (`n == 1`) so
    /// single-slot views do not fragment multi-slot table space.
    tail: usize,
    taken: Vec<bool>,
}

impl DynamicPool {
    fn new(cap: usize) -> Self {
        Self {
            head: 0,
            tail: cap,
            taken: vec![false; cap],
        }
    }

    fn alloc(&mut self, n: usize) -> Option<usize> {
        if n == 0 || n > self.taken.len() {
            return None;
        }
        let first = if n == 1 {
            let slot = free_single(&self.taken, self.tail)?;
            self.taken[slot] = true;
            self.tail = slot;
            slot
        } else {
            let first = free_table(&self.taken, self.head, n)?;
            self.taken[first..first + n].fill(true);
            self.head = (first + n) % self.taken.len();
            first
        };
        Some(first)
    }

    fn release(&mut self, at: u32, n: u32) {
        let cap = self.taken.len();
        let start = (at as usize).min(cap);
        let end = (at.saturating_add(n) as usize).min(cap);
        if start < end {
            self.taken[start..end].fill(false);
        }
    }
}

/// Host heaps' GPU ranges (start, bytes, bytes per slot, sampler), for
/// device-removed reports: a shader indexing a heap past its end faults.
static GPU_RANGES: Mutex<Vec<(u64, u64, u64, bool)>> = Mutex::new(Vec::new());

/// For device-removed reports: where host GPU address `va` lies against
/// the host descriptor heaps.
pub(crate) fn near_heaps(va: u64) -> String {
    let ranges = GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    for &(start, bytes, step, sampler) in ranges.iter() {
        let kind = if sampler { "sampler" } else { "view" };
        let place = if va < start {
            format!("{:#x} below", start - va)
        } else if va < start + bytes {
            format!("inside, slot {}", (va - start) / step)
        } else {
            format!(
                "{:#x} past its end (slot {})",
                va - start - bytes,
                (va - start) / step
            )
        };
        text.push_str(&format!("; {kind} heap {start:#x}+{bytes:#x}: {place}"));
    }
    text
}

/// The host's limit for shader-visible view heaps on resource binding
/// tiers 1 and 2; tier 3 hardware may take more.
const PORTABLE_VIEWS: u32 = 1_000_000;

/// The D3D12 limit for shader-visible sampler heaps, on every binding tier.
const PORTABLE_SAMPLERS: u32 = 2_048;

/// Slots past the title's in a view heap, for tables a draw needs made
/// afresh (constant buffers copied per draw). A list holds the slots it
/// took until it is reset (its submissions have run) or released.
/// 2^16 ran out seconds into the world (every world run on an RX 9070 XT,
/// each a device removal shortly after; #59).
const DYNAMIC: u32 = 1 << 18;

/// The dynamic slots of a heap whose host would not take [`DYNAMIC`] more
/// (a capped heap, NVIDIA): the title's slots keep their room first.
const MIN_DYNAMIC: u32 = 1 << 17;

impl HostHeap {
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Self> {
        let host = host()?;
        let kind = if sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        let make = |count: u32| -> windows::core::Result<ID3D12DescriptorHeap> {
            // SAFETY: plain heap creation.
            unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            }
        };
        // The larger dynamic range only where the host takes it on top of
        // every title slot; else the smaller one, and the cap after that.
        let (heap, count, extra) = if sampler {
            let supported = count.min(PORTABLE_SAMPLERS);
            if supported < count {
                tracing::warn!(
                    requested = count,
                    supported,
                    "host sampler heap capped; higher sampler slots are unavailable"
                );
            }
            match make(supported) {
                Ok(heap) => (heap, supported, 0),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "no host descriptor heap");
                    return None;
                }
            }
        } else if let Some(total) = count.checked_add(DYNAMIC)
            && let Ok(heap) = make(total)
        {
            (heap, count, DYNAMIC)
        } else if count.saturating_add(DYNAMIC) > PORTABLE_VIEWS
            && let Ok(heap) = make(PORTABLE_VIEWS)
        {
            // shortcut: title slots past `PORTABLE_VIEWS - DYNAMIC` are left
            // out ("title slot past the host heap" names the highest seen);
            // the full `DYNAMIC` range keeps draws from running out of
            // dynamic slots on 1M-capped hosts (#1496, #1548), which the title did at 2^17 while no title slot passed 869k.
            tracing::warn!(
                count,
                capped = PORTABLE_VIEWS - DYNAMIC,
                dynamic = DYNAMIC,
                "host view heap capped at {PORTABLE_VIEWS}"
            );
            (heap, PORTABLE_VIEWS - DYNAMIC, DYNAMIC)
        } else {
            match count.checked_add(MIN_DYNAMIC).map(make) {
                Some(Ok(heap)) => (heap, count, MIN_DYNAMIC),
                Some(Err(e)) => {
                    tracing::warn!(error = %e, count, sampler, "no host descriptor heap");
                    return None;
                }
                None => {
                    tracing::warn!(count, sampler, "descriptor heap count overflow");
                    return None;
                }
            }
        };
        // SAFETY: a live heap.
        let (cpu, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(kind),
            )
        };
        tracing::debug!(count, sampler, "host descriptor heap");
        // SAFETY: a live shader-visible heap.
        let gpu = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner()).push((
            gpu,
            u64::from(count + extra) * u64::from(step),
            u64::from(step),
            sampler,
        ));
        let strides = if sampler {
            None
        } else {
            StrideTable::new(&host.device, count + extra)
        };
        // With breadcrumbs the last of the dynamic slots is kept for the buffer's UAV.
        let crumb = u32::from(!sampler && crate::breadcrumb::enabled());
        let bvh_as = if sampler {
            None
        } else {
            StrideTable::new(&host.device, 2 * (count + extra) + 2)
        };
        if let Some(t) = &bvh_as {
            // SAFETY: a live mapped upload buffer of `t.len` dwords.
            unsafe { *(t.ptr as *mut u32) = count + extra };
        }
        // The heap's last slot views the BVH window's arena (fork), the one
        // before it the breadcrumb buffer's UAV when breadcrumbs are on
        // (#1081): neither is a dynamic one.
        let dynamic = extra.saturating_sub(u32::from(!sampler) + crumb);
        let h = HostHeap {
            heap,
            cpu,
            step,
            count,
            dynamic,
            crumb: crumb == 1,
            sampler,
            made: Mutex::new(vec![0; count as usize]),
            kept: Mutex::new(vec![None; (count + extra) as usize]),
            next: Mutex::new(DynamicPool::new(dynamic as usize)),
            strides,
            bvh_as,
            bvh_arena: std::sync::atomic::AtomicBool::new(false),
        };
        // A slot never written is undefined: shaders reading one (a slot
        // the title wrote in a way we do not know, or a table entry no
        // used-resource entry names) read a wild address. Every slot starts
        // null instead.
        let started = std::time::Instant::now();
        if let Err(e) = h.fill_null(kind, count + extra) {
            tracing::warn!(error = %e, "host descriptor heap not made null");
        }
        tracing::debug!(
            ms = started.elapsed().as_millis(),
            "host descriptor heap made null"
        );
        if let Some(at) = h.breadcrumb_slot() {
            crate::breadcrumb::describe(&host.device, h.cpu(at));
        }
        Some(h)
    }

    /// Makes the first `total` slots null: one null slot in a CPU-side heap,
    /// doubled by copies to a block, the block copied over the heap.
    fn fill_null(&self, kind: D3D12_DESCRIPTOR_HEAP_TYPE, total: u32) -> windows::core::Result<()> {
        const BLOCK: u32 = 1 << 16;
        let Some(host) = host() else { return Ok(()) };
        // SAFETY: plain heap creation and copies inside live heaps.
        unsafe {
            let block: ID3D12DescriptorHeap =
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: BLOCK,
                        ..Default::default()
                    })?;
            let start = block.GetCPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + (i * self.step) as usize,
            };
            if self.sampler {
                null_sampler(start);
            } else {
                null_view(start);
            }
            let mut filled = 1;
            while filled < BLOCK {
                let n = filled.min(BLOCK - filled);
                host.device
                    .CopyDescriptorsSimple(n, at(filled), start, kind);
                filled += n;
            }
            let mut done = 0;
            while done < total {
                let n = BLOCK.min(total - done);
                host.device
                    .CopyDescriptorsSimple(n, self.cpu(done), start, kind);
                done += n;
            }
        }
        Ok(())
    }

    /// A plain point sampler at slot `index`, for sampler slots without a
    /// view.
    fn null_sampler(&self, index: u32) {
        null_sampler(self.cpu(index));
    }
}

/// A sampler heap of our own (#1778), for the lists that set a root
/// signature whose sampler heap is indexed directly
/// (`SAMPLER_HEAP_DIRECTLY_INDEXED`) while the title binds no sampler heap:
/// D3D12 requires one to be bound first (the debug layer's id 1419), and
/// breaking that rule removes the device on NVIDIA. Slot 0 holds a point
/// sampler, so an indexed read of it returns something defined.
pub(crate) fn fallback_samplers() -> Option<&'static HostHeap> {
    static HEAP: std::sync::OnceLock<Option<HostHeap>> = std::sync::OnceLock::new();
    HEAP.get_or_init(|| {
        let heap = HostHeap::new(true, 1)?;
        null_sampler(heap.cpu(0));
        Some(heap)
    })
    .as_ref()
}

/// A plain point sampler at `at`.
fn null_sampler(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        ..Default::default()
    };
    // SAFETY: a slot of a sampler heap of ours.
    unsafe { host.device.CreateSampler(&desc, at) };
}

impl HostHeap {
    /// Whether this heap holds samplers rather than CBV/SRV/UAV views.
    pub(crate) fn is_sampler(&self) -> bool {
        self.sampler
    }

    /// Whether title slot `index` fits in the mirrored part of the host heap.
    pub(crate) fn in_range(&self, index: u32) -> bool {
        index < self.count
    }

    /// `n` consecutive free dynamic slots (view heaps only), taken until
    /// [`HostHeap::release`]: the first's index.
    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        let mut pool = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let Some(first) = pool.alloc(n as usize) else {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                let (free, longest) = free_space(&pool.taken);
                tracing::warn!(
                    n,
                    cap = pool.taken.len(),
                    free,
                    longest,
                    "no free dynamic descriptor slots: a table is not made"
                );
            });
            return None;
        };
        Some(self.count + first as u32)
    }

    /// The slot of the breadcrumb buffer's UAV, with breadcrumbs on.
    pub(crate) fn breadcrumb_slot(&self) -> Option<u32> {
        self.crumb.then_some(self.count + self.dynamic)
    }

    /// The title slots this heap has host slots for; fewer than the title's
    /// when the host caps its size.
    #[allow(dead_code)]
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// Gives back `n` dynamic slots from `first` (an index [`dynamic`]
    /// returned).
    ///
    /// [`dynamic`]: HostHeap::dynamic
    pub(crate) fn release(&self, first: u32, n: u32) {
        let Some(at) = first.checked_sub(self.count) else {
            return;
        };
        self.next
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .release(at, n);
    }

    /// Makes slot `index` (a dynamic one) from `view`; a null view if the
    /// host cannot.
    pub(crate) fn make_at(&self, index: u32, view: &View) {
        let kept = make(view, self.cpu(index));
        let ok = kept.is_some();
        if !ok {
            null_for(view, self.cpu(index));
        }
        self.keep(index, kept.flatten());
        self.set_stride(index, if ok { view_stride(view) } else { 0 });
        self.set_as(index, as_address(view));
    }

    /// Makes slot `index` read nothing: a null view, or a plain sampler.
    pub(crate) fn make_null(&self, index: u32) {
        if self.sampler {
            self.null_sampler(index);
        } else {
            null_view(self.cpu(index));
        }
        self.keep(index, None);
        self.set_stride(index, 0);
    }

    /// Slot `index` now views `resource` (or nothing of the host's).
    fn keep(&self, index: u32, resource: Option<ID3D12Resource>) {
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = kept.get_mut(index as usize) {
            // A running submission may still read the old resource through
            // this slot.
            if let Some(old) = std::mem::replace(slot, resource) {
                crate::host::retire(old);
            }
        }
    }

    fn set_stride(&self, index: u32, stride: u32) {
        if let Some(t) = &self.strides
            && index < t.len
        {
            // SAFETY: `t.ptr` points to a live mapped UPLOAD buffer of `t.len` dwords.
            unsafe { *(t.ptr as *mut u32).add(index as usize) = stride };
        }
        self.set_as(index, 0);
    }

    /// The acceleration-structure address slot `index`'s view names (0: none).
    fn set_as(&self, index: u32, address: u64) {
        if let Some(t) = &self.bvh_as
            && 2 * index + 3 < t.len
        {
            // SAFETY: as in `set_stride`; dwords 2 + 2 * index and the next.
            unsafe {
                let p = (t.ptr as *mut u32).add(2 + 2 * index as usize);
                *p = address as u32;
                *p.add(1) = (address >> 32) as u32;
            }
        }
    }

    /// GPU virtual address of the per-slot acceleration-structure address
    /// table.
    pub(crate) fn bvh_as_table_gpu(&self) -> Option<u64> {
        self.bvh_as.as_ref().map(|t| t.gpu)
    }

    /// The slot that views the BVH window's arena, the heap's last (after
    /// the breadcrumb UAV's, when breadcrumbs are on), made on first use
    /// (view heaps only).
    pub(crate) fn bvh_arena_slot(&self) -> Option<u32> {
        if self.sampler {
            return None;
        }
        let index = self.count + self.dynamic + u32::from(self.crumb);
        if !self.bvh_arena.load(std::sync::atomic::Ordering::Acquire) {
            if !crate::bvh_window::make_arena_view(self.cpu(index)) {
                return None;
            }
            self.bvh_arena.store(true, std::sync::atomic::Ordering::Release);
        }
        Some(index)
    }

    /// GPU virtual address of the per-slot element byte stride table.
    pub(crate) fn stride_table_gpu(&self) -> Option<u64> {
        self.strides.as_ref().map(|t| t.gpu)
    }

    /// Makes slot `index` a null constant buffer view (reads zeros).
    pub(crate) fn make_null_constant(&self, index: u32) {
        self.keep(index, None);
        let Some(host) = host() else { return };
        // SAFETY: a slot of our view heap; a null description makes a null CBV.
        unsafe { host.device.CreateConstantBufferView(None, self.cpu(index)) };
    }

    /// Makes slot `index` (a dynamic one) a constant buffer view of host
    /// memory (the list's own, which it holds).
    pub(crate) fn constant_at(&self, index: u32, gpu: u64, size: u32) {
        let Some(padded) = (gpu != 0 && size != 0)
            .then(|| size.checked_next_multiple_of(256))
            .flatten()
        else {
            self.make_null_constant(index);
            return;
        };
        self.keep(index, None);
        self.set_stride(index, 0);
        let Some(host) = host() else { return };
        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: gpu,
            SizeInBytes: padded,
        };
        // SAFETY: a slot of our heap; the memory is the caller's.
        unsafe {
            host.device
                .CreateConstantBufferView(Some(&desc), self.cpu(index))
        };
    }

    /// Makes slot `index` (a dynamic one) a shader resource view of `resource`.
    pub(crate) fn srv_at(
        &self,
        index: u32,
        resource: &ID3D12Resource,
        desc: &D3D12_SHADER_RESOURCE_VIEW_DESC,
    ) {
        let Some(host) = host() else { return };
        // SAFETY: a live resource and a slot of our heap.
        unsafe {
            host.device
                .CreateShaderResourceView(resource, Some(desc), self.cpu(index))
        };
        self.keep(index, Some(resource.clone()));
    }

    fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + index as usize * self.step as usize,
        }
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// if it changed since, and returns the view recorded there. Buffer
    /// views are made only for draws (`for_draw`), which also copy their
    /// data: a host copy of a buffer is made on first use.
    pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        if index >= self.count {
            // Diagnostic (NVIDIA heap cap): the highest title slot past the
            // host heap seen so far.
            static HIGHEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if HIGHEST.fetch_max(index, std::sync::atomic::Ordering::Relaxed) < index {
                tracing::warn!(
                    index,
                    count = self.count,
                    for_draw,
                    "title slot past the host heap"
                );
            }
            return None;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        // Generations start at 1, so a made slot's key is never 0.
        let key = u64::from(generation) << 32 | u64::from(i);
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
        let Some(view) = view else {
            // Not a view of ours (never written, or of a resource the
            // title released): nothing to read.
            if made[index as usize] != 0 {
                made[index as usize] = 0;
                self.make_null(index);
            }
            return None;
        };
        if made[index as usize] != key {
            let later = !for_draw && view.is_buffer();
            made[index as usize] = if later { 0 } else { key };
            let kept = if later {
                None
            } else {
                make(&view, self.cpu(index))
            };
            let ok = kept.is_some();
            if !ok && !self.sampler {
                null_for(&view, self.cpu(index));
            }
            self.keep(index, kept.flatten());
            self.set_stride(index, if ok { view_stride(&view) } else { 0 });
            self.set_as(index, as_address(&view));
        }
        Some(view)
    }

    /// The view host slot `index` was made from, in a few words, with the
    /// title and host addresses of a buffer view (diagnostics). "null" for
    /// a slot never made or left null.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_slot(&self, index: u32) -> Option<String> {
        let key = *self
            .made
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(index as usize)?;
        if key == 0 {
            return Some("null".into());
        }
        let view = view_at(key as u32, (key >> 32) as u32)?;
        let mut text: String = format!("{view:?}").chars().take(120).collect();
        if let Some((address, len)) = buffer_range(&view) {
            let host = crate::shadow::find(address, len.max(1)).map(|s| s.gpu(address));
            text.push_str(&format!(" title {address:#x}+{len:#x} host {host:#x?}"));
        }
        Some(text)
    }
}

/// Logs `what` the first time it happens.
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// The words of a shader view of a 1D texture or 1D array as the 2D view
/// of the host's copy (`resource::host_dimension`): same mips and slices,
/// plane 0. The 2D forms have `PlaneSlice` before the clamp (word 6 of a
/// 2D view, word 8 of a 2D array).
fn srv_words_2d(words: &mut [u32; 10]) {
    const TEXTURE1D: u32 = 2;
    const TEXTURE1DARRAY: u32 = 3;
    match words[1] {
        TEXTURE1D => {
            words[1] = D3D12_SRV_DIMENSION_TEXTURE2D.0 as u32;
            words[7] = words[6];
            words[6] = 0;
        }
        TEXTURE1DARRAY => {
            words[1] = D3D12_SRV_DIMENSION_TEXTURE2DARRAY.0 as u32;
            words[9] = words[8];
            words[8] = 0;
        }
        _ => {}
    }
}

/// [`srv_words_2d`] for unordered access views: the 2D forms add
/// `PlaneSlice` at their end.
fn uav_words_2d(words: &mut [u32; 10]) {
    const TEXTURE1D: u32 = 2;
    const TEXTURE1DARRAY: u32 = 3;
    match words[1] {
        TEXTURE1D => {
            words[1] = D3D12_UAV_DIMENSION_TEXTURE2D.0 as u32;
            words[3] = 0;
        }
        TEXTURE1DARRAY => {
            words[1] = D3D12_UAV_DIMENSION_TEXTURE2DARRAY.0 as u32;
            words[5] = 0;
        }
        _ => {}
    }
}

/// A view description from its words, with the format as the host has it.
fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    srv_words_2d(&mut words);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    }
}

pub(crate) fn srv_mips(
    texture: &ID3D12Resource,
    words: &[u32; 10],
) -> Option<std::ops::Range<u32>> {
    let count = crate::host::color_mip_count(texture)?;
    let desc = srv_desc(words);
    if desc.ViewDimension != D3D12_SRV_DIMENSION_TEXTURE2D {
        return None;
    }
    // SAFETY: the view dimension selects this union member.
    let view = unsafe { desc.Anonymous.Texture2D };
    let start = view.MostDetailedMip;
    let end = start.saturating_add(view.MipLevels).min(count);
    (view.PlaneSlice == 0 && start < end && (start != 0 || end != count)).then_some(start..end)
}

fn uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    uav_words_2d(&mut words);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>()
            .read_unaligned()
    }
}

/// A buffer view of title memory at `address` on its host copy: the first
/// element moves by the copy's offset.
/// Bytes per element of a buffer view.
fn element_size(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    }
}

/// The title memory a buffer shader or unordered access view reads: its
/// address and length.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (base, words): (u64, &[u32; 10]) = match view {
        View::Shader(r, Some(desc)) => (
            crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
            desc,
        ),
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            desc[..10].try_into().ok()?,
        ),
        View::Unordered(r, _, Some(desc)) => {
            let base = crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64;
            return unordered_range(base, desc);
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            return unordered_range(base, desc[..10].try_into().ok()?);
        }
        _ => return None,
    };
    let desc = srv_desc(words);
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

fn uav_element_size(desc: &D3D12_UNORDERED_ACCESS_VIEW_DESC) -> Option<u64> {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 {
        Some(u64::from(buffer.StructureByteStride))
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        Some(4)
    } else {
        crate::resource::element(desc.Format.0 as u32).map(|(bytes, _)| bytes)
    }
}

/// Element byte stride of `view` for the runtime stride table (`0` for
/// non-buffer views or descriptors without a known element size).
/// The address an acceleration-structure view (`D3D12_SRV_DIMENSION_
/// RAYTRACING_ACCELERATION_STRUCTURE`) names: its `Location`; 0 for others.
fn as_address(view: &View) -> u64 {
    match view {
        View::Shader(_, Some(d)) if d[1] == D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32 => {
            u64::from(d[4]) | u64::from(d[5]) << 32
        }
        _ => 0,
    }
}

fn view_stride(view: &View) -> u32 {
    let bytes = match view {
        View::Shader(_, Some(desc)) => element_size(&srv_desc(desc)),
        View::Placed(false, resource, desc) if resource[0] == 1 => desc[..10]
            .try_into()
            .ok()
            .map_or(0, |w: &[u32; 10]| element_size(&srv_desc(w))),
        View::Unordered(_, _, Some(desc)) => uav_element_size(&uav_desc(desc)).unwrap_or(0),
        View::Placed(true, resource, desc) if resource[0] == 1 => desc[..10]
            .try_into()
            .ok()
            .and_then(|w: &[u32; 10]| uav_element_size(&uav_desc(w)))
            .unwrap_or(0),
        _ => 0,
    };
    u32::try_from(bytes).unwrap_or(0)
}

/// [`buffer_range`] of an unordered access view of memory at `base`.
fn unordered_range(base: u64, words: &[u32; 10]) -> Option<(u64, u64)> {
    let desc = uav_desc(words);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let element = uav_element_size(&desc)?;
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// Whether a raw buffer view may start at element `first` (4 bytes each):
/// the host wants 16-byte aligned starts, the console only 4, and refuses
/// the call (removing the device) for the rest.
/// shortcut: a view the host refuses reads nothing (a null view); starting
/// it 16 bytes lower would need the shader to add the difference.
fn raw_start_fits(first: u64) -> bool {
    first.is_multiple_of(4)
}

/// If `view` is a buffer SRV whose offset in its shadow buffer is not a
/// multiple of its element stride (so `FirstElement` cannot address it on the
/// shared shadow buffer), returns `(title_src, byte_len, element_stride, desc)`
/// so the caller can copy the elements into an element-aligned scratch buffer.
pub(crate) fn unaligned_srv(
    view: &View,
) -> Option<(u64, u64, u64, D3D12_SHADER_RESOURCE_VIEW_DESC)> {
    let (address, len, words): (u64, u64, &[u32; 10]) = match view {
        View::Shader(r, Some(words)) => {
            if crate::resource::host_resource(*r as crate::object::This).is_some() {
                return None;
            }
            let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            (data as u64, len, words)
        }
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            u64::from(resource[4]) | u64::from(resource[5]) << 32,
            desc[..10].try_into().ok()?,
        ),
        _ => return None,
    };
    let mut desc = srv_desc(words);
    if desc.ViewDimension != D3D12_SRV_DIMENSION_BUFFER {
        return None;
    }
    let element = element_size(&desc);
    if element == 0 {
        return None;
    }
    let shadow = crate::shadow::find(address, len)?;
    if shadow.offset(address) % element == 0 {
        return None;
    }
    // SAFETY: checked ViewDimension == BUFFER.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    let first_bytes = buffer.FirstElement.checked_mul(element)?;
    let avail = len.saturating_sub(first_bytes);
    let max_elems = (avail / element).min(u64::from(u32::MAX)) as u32;
    if buffer.NumElements > max_elems {
        buffer.NumElements = max_elems;
    }
    let bytes = u64::from(buffer.NumElements) * element;
    if bytes == 0 {
        return None;
    }
    Some((address + first_bytes, bytes, element, desc))
}

/// The host resource a slot made by [`make`] views, if any.
type Kept = Option<ID3D12Resource>;

fn buffer_srv(
    address: u64,
    len: u64,
    mut desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<Kept> {
    let shadow = crate::shadow::find(address, len)?;
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    let offset = shadow.offset(address);
    if element == 0 || offset % element != 0 {
        once!(
            offset,
            element,
            "buffer view not on an element of its host copy"
        );
        return None;
    }
    buffer.FirstElement += offset / element;
    // A view past its host copy's end is an invalid call (the debug layer
    // removes the device; drivers may fault): none past the end, the rest
    // cut to fit.
    // SAFETY: a live buffer.
    let capacity = unsafe { shadow.buffer.GetDesc() }.Width / element;
    if buffer.FirstElement >= capacity {
        let first = buffer.FirstElement;
        once!(first, capacity, "buffer view past the end of its host copy");
        return None;
    }
    if buffer.FirstElement + u64::from(buffer.NumElements) > capacity {
        buffer.NumElements = (capacity - buffer.FirstElement) as u32;
    }
    // A view of no elements is an invalid call too (the title's own record
    // count can be 0): null, which reads 0 and drops writes.
    if buffer.NumElements == 0 {
        let first = buffer.FirstElement;
        once!(first, "buffer view of no elements");
        return None;
    }
    if buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 && !raw_start_fits(buffer.FirstElement) {
        let first = buffer.FirstElement;
        once!(first, "raw buffer view not on 16 bytes of its host copy");
        return None;
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateShaderResourceView(&shadow.buffer, Some(&desc), at)
    };
    Some(Some(shadow.buffer.clone()))
}

/// An unordered access view of title buffer memory at `address` (`len`
/// bytes) on its host copy, as [`buffer_srv`]; false if the copy cannot be
/// written by shaders (upload memory).
/// shortcut: what shaders write stays in the host copy; title memory (and
/// so the CPU, and copies run on the CPU) does not see it.
fn buffer_uav(
    address: u64,
    len: u64,
    mut desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<Kept> {
    let shadow = crate::shadow::find(address, len)?;
    // SAFETY: a live buffer.
    let flags = unsafe { shadow.buffer.GetDesc() }.Flags;
    if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
        once!("unordered access to a buffer whose host copy shaders cannot write");
        return None;
    }
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let offset = shadow.offset(address);
    if element == 0 || offset % element != 0 {
        once!(
            offset,
            element,
            "unordered buffer view not on an element of its host copy"
        );
        return None;
    }
    buffer.FirstElement += offset / element;
    // A view past its host copy's end is an invalid call (the debug layer
    // removes the device; drivers may fault): none past the end, the rest
    // cut to fit.
    // SAFETY: a live buffer.
    let capacity = unsafe { shadow.buffer.GetDesc() }.Width / element;
    if buffer.FirstElement >= capacity {
        let first = buffer.FirstElement;
        once!(first, capacity, "buffer view past the end of its host copy");
        return None;
    }
    if buffer.FirstElement + u64::from(buffer.NumElements) > capacity {
        buffer.NumElements = (capacity - buffer.FirstElement) as u32;
    }
    // A view of no elements is an invalid call too (the title's own record
    // count can be 0): null, which reads 0 and drops writes.
    if buffer.NumElements == 0 {
        let first = buffer.FirstElement;
        once!(first, "buffer view of no elements");
        return None;
    }
    if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 && !raw_start_fits(buffer.FirstElement) {
        let first = buffer.FirstElement;
        once!(
            first,
            "raw unordered buffer view not on 16 bytes of its host copy"
        );
        return None;
    }
    buffer.CounterOffsetInBytes = 0;
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device.CreateUnorderedAccessView(
            &shadow.buffer,
            None::<&ID3D12Resource>,
            Some(&desc),
            at,
        )
    };
    Some(Some(shadow.buffer.clone()))
}

/// Whether the host can make a shader (or unordered access) view of
/// `texture` in `format` (none: the texture's own). The console allows any
/// view; the host refuses (and removes the device for) views without the
/// resource's permission, of typed depth, and in another format than a
/// typed resource's. A view of a typed texture in another format of its
/// family takes the texture's format.
/// shortcut: such a view (sRGB of UNORM, say) reads without its
/// conversion; cast with castable formats if colors come out wrong.
fn fits(d: &D3D12_RESOURCE_DESC, mut format: Option<&mut DXGI_FORMAT>, unordered: bool) -> bool {
    use crate::resource::{DEPTH_FORMATS, family};
    let allowed = if unordered {
        d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
    } else {
        d.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0
    };
    let own = d.Format.0 as u32;
    if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        once!(
            unordered,
            format = own,
            flags = d.Flags.0,
            "view the host does not allow"
        );
        return false;
    }
    // Every family has more than one format, its typeless one first.
    let typeless = family(own) == own && family(own + 1) == own;
    if let Some(format) = format.as_deref_mut()
        && unordered
        && let Some(&(_, linear)) = crate::resource::SRGB
            .iter()
            .find(|&&(s, _)| s == format.0 as u32)
    {
        format.0 = linear as i32;
    }
    let view = format.as_ref().map_or(0, |f| f.0 as u32);
    if view == 0 {
        return !typeless;
    }
    // A packed 16-bit target made R8G8B8A8_UNORM on this GPU
    // (`resource::target_format`): views name the format it has.
    // A texture whose console format PC forbids as a render target or UAV
    // was substituted (`resource::target_format`): views name its host format.
    if view != own && crate::resource::target_format(view) == own {
        if let Some(format) = format {
            *format = d.Format;
        }
        return true;
    }
    if family(view) != family(own) {
        once!(view, own, "view format of another family");
        return false;
    }
    if let Some(format) = format
        && !typeless
    {
        *format = d.Format;
    }
    true
}

/// A shader view of a typeless depth texture names the readable aspect.
/// For a 2D view D3D12 also requires the plane index to match that format.
fn texture_srv_desc(
    resource: &D3D12_RESOURCE_DESC,
    words: &[u32; 10],
) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut view = srv_desc(words);
    if !resource
        .Flags
        .contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)
    {
        return view;
    }
    let (dsv, depth, stencil) = match resource.Format {
        DXGI_FORMAT_R32G8X24_TYPELESS => (
            DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
            DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
            Some(DXGI_FORMAT_X32_TYPELESS_G8X24_UINT),
        ),
        DXGI_FORMAT_R24G8_TYPELESS => (
            DXGI_FORMAT_D24_UNORM_S8_UINT,
            DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
            Some(DXGI_FORMAT_X24_TYPELESS_G8_UINT),
        ),
        DXGI_FORMAT_R32_TYPELESS => (DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R32_FLOAT, None),
        DXGI_FORMAT_R16_TYPELESS => (DXGI_FORMAT_D16_UNORM, DXGI_FORMAT_R16_UNORM, None),
        _ => return view,
    };
    let plane = if Some(view.Format) == stencil {
        1
    } else if [DXGI_FORMAT_UNKNOWN, resource.Format, dsv, depth].contains(&view.Format) {
        view.Format = depth;
        0
    } else {
        return view;
    };
    match view.ViewDimension {
        D3D12_SRV_DIMENSION_TEXTURE2D => view.Anonymous.Texture2D.PlaneSlice = plane,
        D3D12_SRV_DIMENSION_TEXTURE2DARRAY => view.Anonymous.Texture2DArray.PlaneSlice = plane,
        _ => {}
    }
    view
}

/// Makes the host descriptor for `view` at `at`: the host resource it
/// views, or `None` if it cannot.
fn make(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<Kept> {
    let host = host()?;
    let device = &host.device;
    match view {
        // make_at and the mirror path write a typed null for this view.
        View::Constant(0, _) => None,
        &View::Constant(address, size) => {
            if address == 0 || size == 0 {
                return None;
            }
            let padded = size.checked_next_multiple_of(256)?;
            let shadow = crate::shadow::find(address, u64::from(size))?;
            let gpu = shadow.gpu(address);
            if gpu % 256 != 0 {
                once!(
                    address = format_args!("{address:#x}"),
                    "constant buffer not 256-byte aligned on the host"
                );
                return None;
            }
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: gpu,
                SizeInBytes: padded,
            };
            // SAFETY: a slot of our heap; the range lies in the host copy.
            unsafe { device.CreateConstantBufferView(Some(&desc), at) };
            Some(Some(shadow.buffer.clone()))
        }
        View::Shader(resource, desc) => {
            let resource = *resource as crate::object::This;
            if let Some(texture) = crate::resource::host_resource(resource) {
                // SAFETY: a live host texture.
                let info = unsafe { texture.GetDesc() };
                let mut desc = desc.as_ref().map(|words| texture_srv_desc(&info, words));
                if !fits(&info, desc.as_mut().map(|d| &mut d.Format), false) {
                    return None;
                }
                // SAFETY: a live texture and a slot of our heap.
                unsafe {
                    device.CreateShaderResourceView(
                        texture,
                        desc.as_ref().map(std::ptr::from_ref),
                        at,
                    )
                };
                Some(Some(texture.clone()))
            } else if let (Some((data, len)), Some(desc)) =
                (crate::resource::buffer_bytes(resource), desc)
            {
                buffer_srv(data as u64, len, srv_desc(desc), at)
            } else {
                None
            }
        }
        View::Unordered(resource, _counter, desc) => {
            let resource = *resource as crate::object::This;
            let Some(texture) = crate::resource::host_resource(resource) else {
                return match (crate::resource::buffer_bytes(resource), desc) {
                    (Some((data, len)), Some(desc)) => {
                        buffer_uav(data as u64, len, uav_desc(desc), at)
                    }
                    _ => None,
                };
            };
            let mut desc = desc.as_ref().map(uav_desc);
            // SAFETY: a live host texture.
            let info = unsafe { texture.GetDesc() };
            if !fits(&info, desc.as_mut().map(|d| &mut d.Format), true) {
                return None;
            }
            // SAFETY: a live texture and a slot of our heap.
            unsafe {
                device.CreateUnorderedAccessView(
                    texture,
                    None::<&ID3D12Resource>,
                    desc.as_ref().map(std::ptr::from_ref),
                    at,
                )
            };
            Some(Some(texture.clone()))
        }
        View::Sampler(words) => {
            // SAFETY: 13 words in the host's layout.
            let desc = unsafe {
                std::ptr::from_ref(words)
                    .cast::<D3D12_SAMPLER_DESC>()
                    .read_unaligned()
            };
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(None)
        }
        View::ConsoleSampler(words) => {
            let desc = crate::sampler::console(words);
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(None)
        }
        View::Placed(unordered, resource, desc) => {
            if let Some(view) = placed_texture(view) {
                return make(&view, at);
            }
            const BUFFER: u32 = 1;
            if resource[0] != BUFFER {
                // shortcut: unordered access to a texture the title placed
                // itself is not mirrored; give it a resource as shader
                // views of such textures get when a dispatch writes one.
                once!(
                    dimension = resource[0],
                    "placed unordered texture view not mirrored"
                );
                return None;
            }
            // The resource description's width, after the alignment.
            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            if *unordered {
                buffer_uav(address, len, uav_desc(words), at)
            } else {
                buffer_srv(address, len, srv_desc(words), at)
            }
        }
    }
}

/// A shader view of a texture the title placed in memory itself, as a view
/// of the resource made for that memory (on first use).
pub(crate) fn placed_texture(view: &View) -> Option<View> {
    const BUFFER: u32 = 1;
    let View::Placed(false, resource, desc) = view else {
        return None;
    };
    if resource[0] == BUFFER {
        return None;
    }
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let texture = crate::resource::texture_at(address, resource)?;
    Some(View::Shader(texture as usize, desc[..10].try_into().ok()))
}

/// A null view of the kind `view` is, for a slot whose view the host
/// cannot make: unordered access (to a buffer or a 2D texture) or a shader
/// view. Writes to it are dropped, reads give zeros.
fn null_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    // Unordered views: whether a buffer, and the title's view dimension.
    let (buffer, dimension) = match view {
        View::Unordered(r, _, desc) => (
            is_buffer(r) || desc.is_some_and(|d| d[1] == 1),
            desc.map(|d| d[1]),
        ),
        View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
        // Shader views of buffers read nothing through a null buffer view:
        // a null 2D view where the shader expects a buffer is a mismatch
        // the hardware does not survive in general (GPU-based validation
        // reports it).
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            return null_buffer_view(at);
        }
        View::Placed(false, resource, _) if resource[0] == 1 => return null_buffer_view(at),
        // Textures: a null view of the title's dimension (1D, arrays, 3D,
        // cubes), not always 2D.
        View::Shader(_, Some(desc)) => return null_like(desc, at),
        View::Placed(false, _, desc) => {
            return null_like(desc[..10].try_into().unwrap_or(&[0; 10]), at);
        }
        View::Constant(..) => {
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            // SAFETY: a slot of our heap; a zero location makes a null view.
            return unsafe { host.device.CreateConstantBufferView(Some(&desc), at) };
        }
        _ => return null_view(at),
    };
    let desc = if buffer {
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            ..Default::default()
        }
    } else {
        null_uav_desc(dimension)
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device.CreateUnorderedAccessView(
            None::<&ID3D12Resource>,
            None::<&ID3D12Resource>,
            Some(&desc),
            at,
        )
    };
}

/// A null texture UAV of the title's view dimension (1D, 1D or 2D arrays,
/// 3D), 2D if it names none: a 2D null view where the shader writes a 3D
/// texture is a mismatch GPU-based validation reports (the world's wind
/// field, CS_CopyWindFieldBeforeUpdateWithSmooth, 2026-11-24).
fn null_uav_desc(dimension: Option<u32>) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    // 1D and 1D arrays as 2D ones, as the translation declares them
    // (`resource::host_dimension`).
    match dimension.map(|d| D3D12_UAV_DIMENSION(d as i32)) {
        Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY | D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE3D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                WSize: u32::MAX,
                ..Default::default()
            };
        }
        _ => {}
    }
    desc
}

/// A buffer view that reads zeros (raw, as translated shaders mostly read
/// buffers).
fn null_buffer_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                NumElements: 1,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A texture view that reads zeros with the dimension (and mip and array
/// counts) of the title's description `words`; 2D if it names none.
fn null_like(words: &[u32; 10], at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    const TEXTURES: std::ops::RangeInclusive<u32> = 2..=10;
    if !TEXTURES.contains(&words[1]) {
        return null_view(at);
    }
    let Some(host) = host() else { return };
    // One mip, one slice or cube, plane 0: fields a null view still checks.
    let mut w = [0u32; 10];
    w[1] = words[1];
    match words[1] {
        6 => {}
        7 => w[5] = 1,
        3 | 5 | 10 => (w[5], w[7]) = (1, 1),
        _ => w[5] = 1,
    }
    let mut desc = srv_desc(&w);
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A view that reads zeros, for slots whose view the host cannot make.
/// shortcut: slots with no view at all (kind unknown) get this null 2D
/// view; null buffer views there did not stop the world's low-address
/// page faults (2026-11-24, run w10), so they are not the cause.
fn null_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// Total free slots and the longest contiguous run in the dynamic pool.
fn free_space(taken: &[bool]) -> (usize, usize) {
    let mut free = 0;
    let mut longest = 0;
    for gap in taken.split(|&held| held) {
        free += gap.len();
        longest = longest.max(gap.len());
    }
    (free, longest)
}

/// Top-down scan from `cursor` for single-slot allocations (`n == 1`) so
/// per-view dynamic slots cluster away from bottom-up multi-slot tables.
fn free_single(taken: &[bool], cursor: usize) -> Option<usize> {
    let split = cursor.min(taken.len());
    (0..split)
        .rev()
        .chain((split..taken.len()).rev())
        .find(|&i| !taken[i])
}

/// First contiguous run of `n` free slots from `cursor`, wrapping from slot 0
/// without crossing the end of `taken`.
fn free_table(taken: &[bool], cursor: usize, n: usize) -> Option<usize> {
    let end = taken.len().checked_sub(n)? + 1;
    let split = cursor.min(end);
    for starts in [split..end, 0..split] {
        let mut first = starts.start;
        while first < starts.end {
            match taken[first..first + n].iter().position(|&held| held) {
                Some(offset) => first += offset + 1,
                None => return Some(first),
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A null texture UAV keeps the title's dimension (3D for the world's
    /// wind field), and is 2D when the title names none.
    #[test]
    fn null_uavs_keep_the_titles_dimension() {
        let d = null_uav_desc(Some(8));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE3D);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture3D.WSize }, u32::MAX);
        let d = null_uav_desc(Some(5));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE2DARRAY);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture2DArray.ArraySize }, 1);
        let dimension = |d| null_uav_desc(d).ViewDimension;
        // 1D and 1D arrays as the host's 2D copies of them.
        assert_eq!(dimension(Some(2)), D3D12_UAV_DIMENSION_TEXTURE2D);
        assert_eq!(dimension(Some(3)), D3D12_UAV_DIMENSION_TEXTURE2DARRAY);
        assert_eq!(dimension(Some(4)), D3D12_UAV_DIMENSION_TEXTURE2D);
        assert_eq!(dimension(None), D3D12_UAV_DIMENSION_TEXTURE2D);
        // Multisampled UAVs need a cap; they stay 2D.
        assert_eq!(dimension(Some(6)), D3D12_UAV_DIMENSION_TEXTURE2D);
    }

    /// The title's 1D shader views become 2D views of the same mips and
    /// slices, the clamp moved past `PlaneSlice` (0); 2D and buffer views
    /// are left as they are.
    #[test]
    fn one_d_shader_views_become_2d_views() {
        let clamp = 0.5f32.to_bits();
        // TEXTURE1D: mip 1, 3 levels, clamp.
        let d = srv_desc(&[28, 2, 0x1688, 0, 1, 3, clamp, 0, 0, 0]);
        assert_eq!(d.ViewDimension, D3D12_SRV_DIMENSION_TEXTURE2D);
        // SAFETY: the member the dimension names.
        let t = unsafe { d.Anonymous.Texture2D };
        assert_eq!((t.MostDetailedMip, t.MipLevels, t.PlaneSlice), (1, 3, 0));
        assert_eq!(t.ResourceMinLODClamp, 0.5);
        assert_eq!(d.Shader4ComponentMapping, 0x1688);
        // TEXTURE1DARRAY: mip 0, 1 level, slices 2..6, clamp.
        let d = srv_desc(&[28, 3, 0x1688, 0, 0, 1, 2, 4, clamp, 0]);
        assert_eq!(d.ViewDimension, D3D12_SRV_DIMENSION_TEXTURE2DARRAY);
        // SAFETY: the member the dimension names.
        let t = unsafe { d.Anonymous.Texture2DArray };
        assert_eq!((t.MipLevels, t.FirstArraySlice, t.ArraySize, t.PlaneSlice), (1, 2, 4, 0));
        assert_eq!(t.ResourceMinLODClamp, 0.5);
        // A 2D view and a buffer view keep their words.
        let d = srv_desc(&[28, 4, 0x1688, 0, 1, 3, 0, clamp, 0, 0]);
        assert_eq!(d.ViewDimension, D3D12_SRV_DIMENSION_TEXTURE2D);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture2D.ResourceMinLODClamp }, 0.5);
        let d = srv_desc(&[28, 1, 0x1688, 0, 7, 0, 9, 0, 0, 0]);
        assert_eq!(d.ViewDimension, D3D12_SRV_DIMENSION_BUFFER);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { (d.Anonymous.Buffer.FirstElement, d.Anonymous.Buffer.NumElements) }, (7, 9));
    }

    /// The title's 1D unordered access views become 2D ones, plane 0.
    #[test]
    fn one_d_unordered_views_become_2d_views() {
        let d = uav_desc(&[28, 2, 2, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE2D);
        // SAFETY: the member the dimension names.
        let t = unsafe { d.Anonymous.Texture2D };
        assert_eq!((t.MipSlice, t.PlaneSlice), (2, 0));
        let d = uav_desc(&[28, 3, 1, 3, 5, 0, 0, 0, 0, 0]);
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE2DARRAY);
        // SAFETY: the member the dimension names.
        let t = unsafe { d.Anonymous.Texture2DArray };
        assert_eq!((t.MipSlice, t.FirstArraySlice, t.ArraySize, t.PlaneSlice), (1, 3, 5, 0));
    }

    /// A 1D texture's host copy is a 2D texture one texel high, and a view
    /// the title made as 1D is accepted on it by the real device.
    #[cfg(windows)]
    #[test]
    fn one_d_texture_is_a_2d_host_texture_its_1d_view_fits() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        assert_eq!(crate::resource::host_dimension(2), 3);
        assert_eq!(crate::resource::host_dimension(3), 3);
        assert_eq!(crate::resource::host_dimension(4), 4);
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION(crate::resource::host_dimension(2) as i32),
            Width: 16,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R10G10B10A2_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: plain object creation into our out parameter.
        let made = unsafe {
            host.device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut texture,
            )
        };
        let (Ok(()), Some(texture)) = (made, texture) else {
            return; // the adapter refuses the format
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        // The title's TEXTURE1D view (format 24, all of its one level).
        let view = srv_desc(&[24, 2, 0x1688, 0, 0, u32::MAX, 0, 0, 0, 0]);
        // SAFETY: a live texture and a slot of our heap.
        unsafe { host.device.CreateShaderResourceView(&texture, Some(&view), heap.cpu(0)) };
        // SAFETY: a live device.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// A null 3D UAV made on the real device leaves it alive.
    #[test]
    fn null_3d_uav_is_accepted_by_the_device() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let view = View::Unordered(0, 0, Some([28, 8, 0, 0, 0, 0, 0, 0, 0, 0]));
        null_for(&view, heap.cpu(0));
        // SAFETY: a plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    #[test]
    fn depth_srv_uses_the_requested_aspect() {
        for (own, request, expected, plane) in [
            (19, 20, 21, 0),
            (19, 22, 22, 1),
            (44, 45, 46, 0),
            (44, 47, 47, 1),
            (44, 120, 47, 1),
            (44, 119, 46, 0),
            (39, 40, 41, 0),
            (53, 55, 56, 0),
            (19, 0, 21, 0),
            (44, 44, 46, 0),
        ] {
            let resource = D3D12_RESOURCE_DESC {
                Format: DXGI_FORMAT(own),
                Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                ..Default::default()
            };
            for dim in [
                D3D12_SRV_DIMENSION_TEXTURE2D,
                D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            ] {
                let mut words = [0; 10];
                words[0] = request;
                words[1] = dim.0 as u32;
                words[2] = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                words[4] = 2; // MostDetailedMip
                words[5] = 3; // MipLevels
                if dim == D3D12_SRV_DIMENSION_TEXTURE2DARRAY {
                    words[6] = 1; // FirstArraySlice
                    words[7] = 2; // ArraySize
                }
                let plane_word = if dim == D3D12_SRV_DIMENSION_TEXTURE2DARRAY {
                    8
                } else {
                    6
                };
                words[plane_word] = 1 - plane;
                let view = texture_srv_desc(&resource, &words);
                assert_eq!(view.Format.0, expected);
                // SAFETY: read the member selected by the input view dimension.
                unsafe {
                    if dim == D3D12_SRV_DIMENSION_TEXTURE2DARRAY {
                        let a = view.Anonymous.Texture2DArray;
                        assert_eq!(
                            (
                                a.MostDetailedMip,
                                a.MipLevels,
                                a.FirstArraySlice,
                                a.ArraySize,
                                a.PlaneSlice
                            ),
                            (2, 3, 1, 2, plane)
                        );
                    } else {
                        let a = view.Anonymous.Texture2D;
                        assert_eq!(
                            (a.MostDetailedMip, a.MipLevels, a.PlaneSlice),
                            (2, 3, plane)
                        );
                    }
                }
            }
        }
    }

    /// Zero-sized, null-address, and size-overflowing CBVs become valid null
    /// constant buffer views instead of panicking or binding `SizeInBytes = 0`
    /// with a non-null address.
    #[test]
    fn zero_sized_and_overflowing_cbvs_become_null_views() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let Some((buffer, _)) = host.upload_buffer(256) else {
            return;
        };
        // SAFETY: live upload buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        heap.constant_at(0, gpu, 0);
        heap.constant_at(1, 0, 256);
        heap.constant_at(2, gpu, u32::MAX - 15);
        heap.make_null_constant(3);

        let dummy = [0u8; 64];
        let addr = dummy.as_ptr() as u64;
        assert!(make(&View::Constant(0, 0), heap.cpu(0)).is_none());
        assert!(make(&View::Constant(0, 256), heap.cpu(1)).is_none());
        assert!(make(&View::Constant(addr, 0), heap.cpu(2)).is_none());
        assert!(make(&View::Constant(addr, u32::MAX - 15), heap.cpu(3)).is_none());
        // SAFETY: a plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// Dynamic slots stay taken until given back, and runs do not wrap.
    #[test]
    fn dynamic_slots_are_held_until_released() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let a = heap.dynamic(heap.dynamic - 100).unwrap();
        let b = heap.dynamic(60).unwrap();
        assert_eq!((a, b), (4, 4 + heap.dynamic - 100));
        // 40 left at the end: 50 do not fit until something is given back.
        assert_eq!(heap.dynamic(50), None);
        heap.release(a, 50);
        assert_eq!(heap.dynamic(50), Some(4));
        assert_eq!(heap.dynamic(40), Some(4 + heap.dynamic - 40));
    }

    #[test]
    #[ignore = "#974's slot positions are the old bottom-up allocator's; #949 (upstream-train) allocates single slots top-down, and its a_free_table_can_straddle_the_search_cursor covers runs across the cursor"]
    fn dynamic_search_can_find_a_run_across_the_cursor() {
        let Some(heap) = HostHeap::new(false, 4) else {
            eprintln!("no host descriptor heap; skipped");
            return;
        };
        let first = heap.dynamic(1).unwrap();
        let left = heap.dynamic(2).unwrap();
        let right = heap.dynamic(2).unwrap();
        let rest = heap.dynamic(heap.dynamic - 5).unwrap();
        assert_eq!((first, left, right, rest), (4, 5, 7, 9));

        // Reallocating the left half puts the cursor back in the middle.
        heap.release(left, 2);
        assert_eq!(heap.dynamic(2), Some(left));
        heap.release(left, 2);
        heap.release(right, 2);
        assert_eq!(heap.dynamic(4), Some(left));
        assert_eq!(heap.dynamic(1), None);

        // A free slot at each physical end does not form a two-slot range.
        heap.release(first, 1);
        let last = first + heap.dynamic - 1;
        heap.release(last, 1);
        assert_eq!(heap.dynamic(2), None);
    }

    #[test]
    fn free_space_counts_separate_runs_at_the_heap_ends() {
        assert_eq!(free_space(&[true; 8]), (0, 0));
        assert_eq!(free_space(&[false; 8]), (8, 8));
        let fragmented = [false, false, true, false, true, false, false, false];
        assert_eq!(free_space(&fragmented), (6, 3));
    }

    #[test]
    fn free_table_chooses_the_first_contiguous_fit_in_cursor_order() {
        for mask in 0u16..256 {
            let taken: [bool; 8] = std::array::from_fn(|slot| mask & (1 << slot) != 0);
            for cursor in 0..taken.len() {
                for n in 1..=taken.len() {
                    let expected = (cursor..taken.len()).chain(0..cursor).find(|&start| {
                        taken
                            .get(start..start + n)
                            .is_some_and(|table| table.iter().all(|&held| !held))
                    });
                    assert_eq!(
                        free_table(&taken, cursor, n),
                        expected,
                        "{mask:#x} {cursor} {n}"
                    );
                }
            }
        }
    }

    #[test]
    fn dynamic_pool_segregates_singles_and_tables_to_exhaustion_without_overlap() {
        let cap = 64usize;
        let mut pool = DynamicPool::new(cap);
        let mut held = vec![false; cap];
        let mark = |held: &mut [bool], first: usize, n: usize, used: bool| {
            for (offset, cell) in held[first..first + n].iter_mut().enumerate() {
                assert_ne!(
                    *cell, used,
                    "slot {} overlap or double-free",
                    first + offset
                );
                *cell = used;
            }
        };

        // 1-slot allocations start from the top; multi-slot tables from the bottom.
        let s0 = pool.alloc(1).unwrap();
        let s1 = pool.alloc(1).unwrap();
        assert_eq!((s0, s1), (cap - 1, cap - 2));
        mark(&mut held, s0, 1, true);
        mark(&mut held, s1, 1, true);

        let t0 = pool.alloc(13).unwrap();
        let t1 = pool.alloc(13).unwrap();
        assert_eq!((t0, t1), (0, 13));
        mark(&mut held, t0, 13, true);
        mark(&mut held, t1, 13, true);

        // Freeing single-slot holes leaves the contiguous middle range intact for tables.
        pool.release(s0 as u32, 1);
        mark(&mut held, s0, 1, false);
        let s2 = pool.alloc(1).unwrap();
        assert_eq!(s2, cap - 3);
        mark(&mut held, s2, 1, true);

        // Fill remaining contiguous table room cleanly up to the single-slot boundary,
        // leaving one boundary slot plus the released top slot for final singles.
        let t2 = pool.alloc(34).unwrap();
        assert_eq!(t2, 26);
        mark(&mut held, t2, 34, true);
        assert_eq!(pool.alloc(2), None, "only two isolated 1-slot holes remain");

        // Re-claiming the released top slot plus the 1-slot boundary fills every slot.
        let s3 = pool.alloc(1).unwrap();
        let s4 = pool.alloc(1).unwrap();
        assert_eq!(s3, cap - 4);
        assert_eq!(s4, cap - 1);
        mark(&mut held, s3, 1, true);
        mark(&mut held, s4, 1, true);
        assert_eq!(free_space(&held), (0, 0));
        assert_eq!(pool.alloc(1), None);
        assert_eq!(pool.alloc(2), None);

        // Releasing a multi-slot range and a single slot restores both allocation paths.
        pool.release(t1 as u32, 13);
        mark(&mut held, t1, 13, false);
        pool.release(s2 as u32, 1);
        mark(&mut held, s2, 1, false);
        assert_eq!(pool.alloc(1), Some(s2));
        mark(&mut held, s2, 1, true);
        assert_eq!(pool.alloc(13), Some(t1));
        mark(&mut held, t1, 13, true);
        assert_eq!(free_space(&held), (0, 0));
        assert_eq!(pool.taken, held);
    }

    #[test]
    fn a_free_table_can_straddle_the_search_cursor() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let cap = heap.dynamic;
        let left = heap.dynamic(4).unwrap();
        let right = heap.dynamic(5).unwrap();
        let tail = heap.dynamic(cap - 9).unwrap();

        heap.release(left, 4);
        assert_eq!(heap.dynamic(4), Some(left));
        heap.release(right, 5);
        heap.release(left, 4);
        assert_eq!(heap.dynamic(9), Some(left));
        assert_eq!(heap.dynamic(1), None, "the tail is still held");

        heap.release(tail, cap - 9);
        assert_eq!(heap.dynamic(cap - 9), Some(tail));
    }

    #[test]
    fn single_slot_allocations_do_not_fragment_multi_slot_tables() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let cap = heap.dynamic;
        let single_a = heap.dynamic(1).unwrap();
        let single_b = heap.dynamic(1).unwrap();
        assert_eq!(single_a, heap.count + cap - 1);
        assert_eq!(single_b, heap.count + cap - 2);

        let table_a = heap.dynamic(13).unwrap();
        let table_b = heap.dynamic(13).unwrap();
        assert_eq!(table_a, heap.count);
        assert_eq!(table_b, heap.count + 13);

        // Interleaved 1-slot churn stays at the top and leaves contiguous
        // multi-slot room at the bottom of the dynamic pool.
        let mut singles = vec![single_a, single_b];
        let mut tables = vec![table_a, table_b];
        for i in 0..32 {
            singles.push(heap.dynamic(1).unwrap());
            if i % 4 == 0 {
                tables.push(heap.dynamic(13).unwrap());
            }
        }
        for (i, slot) in singles.iter().enumerate() {
            if i % 2 == 0 {
                heap.release(*slot, 1);
            }
        }
        let big = cap / 2;
        let contig = heap.dynamic(big);
        assert!(contig.is_some(), "single-slot holes blocked multi-slot allocation");
        if let Some(first) = contig {
            heap.release(first, big);
        }
        for (i, slot) in singles.into_iter().enumerate() {
            if i % 2 != 0 {
                heap.release(slot, 1);
            }
        }
        for slot in tables {
            heap.release(slot, 13);
        }
    }

    #[test]
    fn capped_view_heap_uses_128k_min_dynamic() {
        const {
            assert!(MIN_DYNAMIC == 1 << 17);
            assert!(MIN_DYNAMIC < PORTABLE_VIEWS);
        }
        let Some(heap) = HostHeap::new(false, PORTABLE_VIEWS + 1) else {
            return;
        };
        // The fork's BVH-window slot (and the breadcrumb UAV, when on) come
        // off the dynamic range.
        let dynamic = heap.dynamic + 1 + u32::from(heap.crumb);
        assert!(
            dynamic == DYNAMIC
                || (dynamic == MIN_DYNAMIC && heap.count == PORTABLE_VIEWS - MIN_DYNAMIC)
        );
    }

    /// A placed structured buffer SRV whose offset in its shadow buffer is not
    /// a multiple of its stride is flagged for element-aligned copying.
    #[test]
    fn unaligned_buffer_srv_is_detected() {
        if host().is_none() {
            return; // no host GPU
        }
        let start = 0x7000_0000u64;
        let resource_id = 0xDEAD_BEEF_usize;
        crate::shadow::register(resource_id, start, 4096);

        let placed = |addr: u64, num_elements: u32, stride: u32| {
            let mut res = [0u32; 14];
            res[0] = 1; // BUFFER
            res[4] = num_elements * stride;
            let mut desc = [0u32; 16];
            desc[1] = 1; // D3D12_SRV_DIMENSION_BUFFER
            desc[2] = 5768; // default component mapping
            desc[6] = num_elements;
            desc[7] = stride;
            desc[10] = addr as u32;
            desc[11] = (addr >> 32) as u32;
            View::Placed(false, res, desc)
        };

        // Offset 112 is a multiple of stride 56 -> aligned on the shadow buffer.
        assert!(unaligned_srv(&placed(start + 112, 2, 56)).is_none());

        // Offset 16 is not a multiple of stride 56 -> must be copied aligned.
        let (src, bytes, align, desc) =
            unaligned_srv(&placed(start + 16, 2, 56)).expect("unaligned");
        assert_eq!((src, bytes, align), (start + 16, 112, 56));
        // SAFETY: checked BUFFER dimension.
        assert_eq!(unsafe { desc.Anonymous.Buffer.NumElements }, 2);

        crate::shadow::unregister(resource_id, start);
    }

    /// A title heap that hits `PORTABLE_VIEWS` keeps the full `DYNAMIC`
    /// range (`2^18` slots) rather than shrinking to `MIN_DYNAMIC`.
    #[test]
    fn capped_heap_keeps_full_dynamic_range() {
        let Some(heap) = HostHeap::new(false, PORTABLE_VIEWS) else {
            return; // no host GPU
        };
        // Less the fork's BVH-window slot and the breadcrumb UAV, when on.
        let reserved = 1 + u32::from(heap.crumb);
        assert_eq!(heap.dynamic + reserved, DYNAMIC);
        assert!(heap.count + heap.dynamic + reserved >= PORTABLE_VIEWS);
    }
}
