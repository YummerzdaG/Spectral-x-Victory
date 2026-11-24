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
    sampler: bool,
    /// The record (view index and generation) each slot was last made from.
    made: Mutex<Vec<u64>>,
    /// The host resource each slot views, held while the slot does: shaders
    /// index heaps directly, so a slot the title has not rewritten since it
    /// released the resource may still be read, and a freed host resource
    /// read there is a GPU page fault (the console reads stale memory).
    kept: Mutex<Vec<Option<ID3D12Resource>>>,
    /// Where the search for free dynamic slots starts, and which are taken
    /// (by lists not yet reset).
    next: Mutex<(u32, Vec<bool>)>,
    /// Per-slot element byte stride (`u32`) for structured buffers whose
    /// stride shader analysis could not recover statically.
    strides: Option<StrideTable>,
    /// The acceleration-structure address each slot's view names, for the
    /// BVH window (`crate::bvh_window`): dword 0 the slot count, then two
    /// dwords per slot (0 for other views).
    bvh_as: Option<StrideTable>,
    /// The console words of each slot's view (`SLOT_WORDS` dwords per slot,
    /// [`view_words`]), for programs reading a heap descriptor only as data.
    words: Option<StrideTable>,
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

/// Slots past the title's in a view heap, for tables a draw needs made
/// afresh (constant buffers copied per draw). A list holds the slots it
/// took until it is reset (its submissions have run) or released.
/// 2^16 ran out seconds into the world (every world run on an RX 9070 XT,
/// each a device removal shortly after; #59).
const DYNAMIC: u32 = 1 << 18;

/// The dynamic slots of a heap whose host would not take [`DYNAMIC`] more
/// (a capped heap, NVIDIA): the title's slots keep their room first.
const MIN_DYNAMIC: u32 = 1 << 16;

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
            match make(count) {
                Ok(heap) => (heap, count, 0),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "no host descriptor heap");
                    return None;
                }
            }
        } else if let Ok(heap) = make(count + DYNAMIC) {
            (heap, count, DYNAMIC)
        } else {
            match make(count + MIN_DYNAMIC) {
                Ok(heap) => (heap, count, MIN_DYNAMIC),
                Err(e) if count + MIN_DYNAMIC > PORTABLE_VIEWS => {
                    // shortcut: descriptors past the host's limit are left
                    // out; a title that reaches them needs remapping.
                    tracing::warn!(error = %e, count, "host view heap capped at {PORTABLE_VIEWS}");
                    (make(PORTABLE_VIEWS).ok()?, PORTABLE_VIEWS - MIN_DYNAMIC, MIN_DYNAMIC)
                }
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "no host descriptor heap");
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
        let bvh_as = if sampler {
            None
        } else {
            StrideTable::new(&host.device, 2 * (count + extra) + 2)
        };
        if let Some(t) = &bvh_as {
            // SAFETY: a live mapped upload buffer of `t.len` dwords.
            unsafe { *(t.ptr as *mut u32) = count + extra };
        }
        // A first row for the slot count (shaders check slots against it),
        // then one row per slot.
        let words = if sampler {
            None
        } else {
            StrideTable::new(&host.device, SLOT_WORDS * (count + extra + 1))
        };
        if let Some(t) = &words {
            // SAFETY: a live mapped upload buffer of `t.len` dwords.
            unsafe { *(t.ptr as *mut u32) = count + extra };
        }
        // The heap's last slot views the BVH window's arena: not a dynamic one.
        let dynamic = extra.saturating_sub(u32::from(!sampler));
        let h = HostHeap {
            heap,
            cpu,
            step,
            count,
            dynamic,
            sampler,
            made: Mutex::new(vec![0; count as usize]),
            kept: Mutex::new(vec![None; (count + extra) as usize]),
            next: Mutex::new((0, vec![false; dynamic as usize])),
            strides,
            bvh_as,
            words,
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
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let (next, taken) = &mut *guard;
        let n = n as usize;
        // Search from `next` on, then from the start.
        let starts = (*next as usize..self.dynamic as usize).chain(0..*next as usize);
        let mut run = 0;
        let mut found = None;
        let mut last = usize::MAX;
        for at in starts {
            // A run cannot wrap past the end.
            if at != last.wrapping_add(1) {
                run = 0;
            }
            last = at;
            run = if taken[at] { 0 } else { run + 1 };
            if run == n {
                found = Some(at + 1 - n);
                break;
            }
        }
        let Some(first) = found else {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(n, "no free dynamic descriptor slots: a table is not made")
            });
            return None;
        };
        taken[first..first + n].fill(true);
        *next = ((first + n) % self.dynamic as usize) as u32;
        Some(self.count + first as u32)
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
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let end = (at + n).min(self.dynamic) as usize;
        if let Some(slots) = guard.1.get_mut(at as usize..end) {
            slots.fill(false);
        }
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
        self.set_words(index, view_words(view));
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
        self.set_words(index, [0; SLOT_WORDS as usize]);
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

    /// Slot `index`'s console words ([`view_words`]).
    fn set_words(&self, index: u32, words: [u32; SLOT_WORDS as usize]) {
        if let Some(t) = &self.words
            && let Some(end) = index.checked_add(2).and_then(|n| n.checked_mul(SLOT_WORDS))
            && end <= t.len
        {
            // SAFETY: as in `set_stride`; row `index + 1` (after the count's).
            unsafe {
                let p = (t.ptr as *mut u32).add((SLOT_WORDS * (index + 1)) as usize);
                std::ptr::copy_nonoverlapping(words.as_ptr(), p, words.len());
            }
        }
    }

    /// GPU virtual address of the per-slot console words table.
    pub(crate) fn slot_words_gpu(&self) -> Option<u64> {
        self.words.as_ref().map(|t| t.gpu)
    }

    /// GPU virtual address of the per-slot acceleration-structure address
    /// table.
    pub(crate) fn bvh_as_table_gpu(&self) -> Option<u64> {
        self.bvh_as.as_ref().map(|t| t.gpu)
    }

    /// The slot that views the BVH window's arena, the heap's last, made
    /// on first use (view heaps only).
    pub(crate) fn bvh_arena_slot(&self) -> Option<u32> {
        if self.sampler {
            return None;
        }
        let index = self.count + self.dynamic;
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

    /// Makes slot `index` (a dynamic one) a constant buffer view of host
    /// memory (the list's own, which it holds).
    pub(crate) fn constant_at(&self, index: u32, gpu: u64, size: u32) {
        self.keep(index, None);
        self.set_stride(index, 0);
        self.set_words(index, buffer_words(0, size));
        let Some(host) = host() else { return };
        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: gpu,
            SizeInBytes: size.next_multiple_of(256),
        };
        // SAFETY: a slot of our heap; the memory is the caller's.
        unsafe {
            host.device
                .CreateConstantBufferView(Some(&desc), self.cpu(index))
        };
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
            self.set_words(index, view_words(&view));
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

/// A view description from its words, with the format as the host has it.
fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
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

/// Dwords per slot of the slot-words table (`SLOT_WORDS_SPACE`).
const SLOT_WORDS: u32 = 8;

/// GFX10 image types of the T# (dword 3 bits 28-31).
const IMAGE_1D: u32 = 8;
const IMAGE_2D: u32 = 9;
const IMAGE_3D: u32 = 10;
const IMAGE_CUBE: u32 = 11;
const IMAGE_1D_ARRAY: u32 = 12;
const IMAGE_2D_ARRAY: u32 = 13;

/// The words of a console image descriptor (T#) the host can know: width,
/// height, depth or layers, level count and type (`IMAGE_*`), as the
/// translator's static path builds them from a size query (dword 1 bits 30-31
/// and dword 2 bits 0-13 the width minus one, dword 2 bits 14-27 the height
/// minus one, dword 3 the swizzle XYZW, the last level and the type, dword 4
/// the depth or last layer). Address and format words stay zero.
pub(crate) fn image_words(
    ty: u32,
    width: u32,
    height: u32,
    depth: u32,
    levels: u32,
) -> [u32; SLOT_WORDS as usize] {
    let less = |x: u32| x.max(1) - 1;
    let (w, h) = (less(width), less(height));
    let mut words = [0; SLOT_WORDS as usize];
    words[1] = w << 30;
    words[2] = (w >> 2 & 0x3FFF) | (h & 0x3FFF) << 14;
    words[3] = 0xFAC | (less(levels) & 0xF) << 16 | ty << 28;
    words[4] = less(depth) & 0x1FFF;
    words
}

/// The words of a console buffer descriptor (V#) the host can know: the
/// stride (dword 1 bits 16-29) and the record count (dword 2: elements of a
/// structured or typed buffer, bytes of a raw one, as a size query gives).
pub(crate) fn buffer_words(stride: u32, records: u32) -> [u32; SLOT_WORDS as usize] {
    let mut words = [0; SLOT_WORDS as usize];
    words[1] = (stride & 0x3FFF) << 16;
    words[2] = records;
    words
}

/// The console words of the view a slot holds (zeros for samplers and
/// views the host cannot size): for programs that read a heap descriptor
/// only as data, which the host's descriptors cannot answer.
fn view_words(view: &View) -> [u32; SLOT_WORDS as usize] {
    let none = [0; SLOT_WORDS as usize];
    let buffer = |srv: Option<D3D12_SHADER_RESOURCE_VIEW_DESC>,
                  uav: Option<D3D12_UNORDERED_ACCESS_VIEW_DESC>| {
        let (elements, stride, raw) = match (srv, uav) {
            (Some(d), _) => {
                // SAFETY: a buffer view's union member.
                let b = unsafe { d.Anonymous.Buffer };
                (b.NumElements, b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0)
            }
            (_, Some(d)) => {
                // SAFETY: a buffer view's union member.
                let b = unsafe { d.Anonymous.Buffer };
                (b.NumElements, b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0)
            }
            _ => return none,
        };
        let records = if stride == 0 && raw {
            elements.saturating_mul(4)
        } else {
            elements
        };
        buffer_words(stride, records)
    };
    match view {
        &View::Constant(_, size) => buffer_words(0, size),
        View::Shader(resource, desc) => {
            let resource = *resource as crate::object::This;
            if let Some(texture) = crate::resource::host_resource(resource) {
                // SAFETY: a live host texture.
                let info = unsafe { texture.GetDesc() };
                let srv = desc.as_ref().map(|words| texture_srv_desc(&info, words));
                texture_words(&info, srv.as_ref(), None)
            } else if crate::resource::buffer_bytes(resource).is_some() {
                buffer(desc.as_ref().map(srv_desc), None)
            } else {
                none
            }
        }
        View::Unordered(resource, _, desc) => {
            let resource = *resource as crate::object::This;
            if let Some(texture) = crate::resource::host_resource(resource) {
                // SAFETY: a live host texture.
                let info = unsafe { texture.GetDesc() };
                let uav = desc.as_ref().map(uav_desc);
                texture_words(&info, None, Some(uav.as_ref()))
            } else if crate::resource::buffer_bytes(resource).is_some() {
                buffer(None, desc.as_ref().map(uav_desc))
            } else {
                none
            }
        }
        View::Placed(unordered, resource, desc) if resource[0] == 1 => {
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            if *unordered {
                buffer(None, Some(uav_desc(words)))
            } else {
                buffer(Some(srv_desc(words)), None)
            }
        }
        View::Placed(false, ..) => placed_texture(view).map_or(none, |v| view_words(&v)),
        _ => none,
    }
}

/// [`image_words`] of a texture view: a shader view (`srv`, none: the
/// resource's own), or with `uav` (`Some(None)`: the resource's own) an
/// unordered one, which views one level.
fn texture_words(
    info: &D3D12_RESOURCE_DESC,
    srv: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>,
    uav: Option<Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>>,
) -> [u32; SLOT_WORDS as usize] {
    let total = u32::from(info.MipLevels).max(1);
    let layers = u32::from(info.DepthOrArraySize).max(1);
    let size = |mip: u32| {
        let at = |x: u64| u32::try_from((x >> mip.min(63)).max(1)).unwrap_or(u32::MAX);
        (at(info.Width), (info.Height >> mip.min(31)).max(1), (layers >> mip.min(31)).max(1))
    };
    let three_d = info.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let one_d = info.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D;
    // The resource's own view: every layer, from level 0.
    let whole = |levels: u32| {
        let (w, h, depth) = size(0);
        if three_d {
            image_words(IMAGE_3D, w, h, depth, levels)
        } else if one_d && layers > 1 {
            image_words(IMAGE_1D_ARRAY, w, 1, layers, levels)
        } else if one_d {
            image_words(IMAGE_1D, w, 1, 1, levels)
        } else if layers > 1 {
            image_words(IMAGE_2D_ARRAY, w, h, layers, levels)
        } else {
            image_words(IMAGE_2D, w, h, 1, levels)
        }
    };
    let levels = |most: u32, count: u32| {
        if count == u32::MAX {
            total.saturating_sub(most).max(1)
        } else {
            count
        }
    };
    if let Some(uav) = uav {
        let Some(d) = uav else {
            return whole(1);
        };
        // SAFETY: the view dimension selects each union member.
        return unsafe {
            match d.ViewDimension {
                D3D12_UAV_DIMENSION_TEXTURE1D => {
                    let (w, ..) = size(d.Anonymous.Texture1D.MipSlice);
                    image_words(IMAGE_1D, w, 1, 1, 1)
                }
                D3D12_UAV_DIMENSION_TEXTURE1DARRAY => {
                    let v = d.Anonymous.Texture1DArray;
                    let (w, ..) = size(v.MipSlice);
                    image_words(IMAGE_1D_ARRAY, w, 1, v.ArraySize, 1)
                }
                D3D12_UAV_DIMENSION_TEXTURE2D => {
                    let (w, h, _) = size(d.Anonymous.Texture2D.MipSlice);
                    image_words(IMAGE_2D, w, h, 1, 1)
                }
                D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                    let v = d.Anonymous.Texture2DArray;
                    let (w, h, _) = size(v.MipSlice);
                    image_words(IMAGE_2D_ARRAY, w, h, v.ArraySize, 1)
                }
                D3D12_UAV_DIMENSION_TEXTURE3D => {
                    let v = d.Anonymous.Texture3D;
                    let (w, h, depth) = size(v.MipSlice);
                    let depth = if v.WSize == u32::MAX {
                        depth.saturating_sub(v.FirstWSlice)
                    } else {
                        v.WSize
                    };
                    image_words(IMAGE_3D, w, h, depth, 1)
                }
                _ => [0; SLOT_WORDS as usize],
            }
        };
    }
    let Some(d) = srv else {
        return whole(total);
    };
    // SAFETY: the view dimension selects each union member.
    unsafe {
        match d.ViewDimension {
            D3D12_SRV_DIMENSION_TEXTURE1D => {
                let v = d.Anonymous.Texture1D;
                let (w, ..) = size(v.MostDetailedMip);
                image_words(IMAGE_1D, w, 1, 1, levels(v.MostDetailedMip, v.MipLevels))
            }
            D3D12_SRV_DIMENSION_TEXTURE1DARRAY => {
                let v = d.Anonymous.Texture1DArray;
                let (w, ..) = size(v.MostDetailedMip);
                let n = levels(v.MostDetailedMip, v.MipLevels);
                image_words(IMAGE_1D_ARRAY, w, 1, v.ArraySize, n)
            }
            D3D12_SRV_DIMENSION_TEXTURE2D => {
                let v = d.Anonymous.Texture2D;
                let (w, h, _) = size(v.MostDetailedMip);
                image_words(IMAGE_2D, w, h, 1, levels(v.MostDetailedMip, v.MipLevels))
            }
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
                let v = d.Anonymous.Texture2DArray;
                let (w, h, _) = size(v.MostDetailedMip);
                let n = levels(v.MostDetailedMip, v.MipLevels);
                image_words(IMAGE_2D_ARRAY, w, h, v.ArraySize, n)
            }
            D3D12_SRV_DIMENSION_TEXTURE3D => {
                let v = d.Anonymous.Texture3D;
                let (w, h, depth) = size(v.MostDetailedMip);
                image_words(IMAGE_3D, w, h, depth, levels(v.MostDetailedMip, v.MipLevels))
            }
            D3D12_SRV_DIMENSION_TEXTURECUBE => {
                let v = d.Anonymous.TextureCube;
                let (w, h, _) = size(v.MostDetailedMip);
                image_words(IMAGE_CUBE, w, h, 1, levels(v.MostDetailedMip, v.MipLevels))
            }
            _ => [0; SLOT_WORDS as usize],
        }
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
        &View::Constant(address, size) => {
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
                SizeInBytes: size.next_multiple_of(256),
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
    match dimension.map(|d| D3D12_UAV_DIMENSION(d as i32)) {
        Some(D3D12_UAV_DIMENSION_TEXTURE1D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => {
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
        assert_eq!(dimension(Some(2)), D3D12_UAV_DIMENSION_TEXTURE1D);
        assert_eq!(dimension(Some(4)), D3D12_UAV_DIMENSION_TEXTURE2D);
        assert_eq!(dimension(None), D3D12_UAV_DIMENSION_TEXTURE2D);
        // Multisampled UAVs need a cap; they stay 2D.
        assert_eq!(dimension(Some(6)), D3D12_UAV_DIMENSION_TEXTURE2D);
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

    /// The slot-words table's T# holds what the translator's static path
    /// builds from a size query (`data_only_image_descriptor_reads_its_
    /// declared_kind`: an 8x4 one-level 2D image).
    #[test]
    fn slot_words_match_the_console_descriptors() {
        let w = super::image_words(super::IMAGE_2D, 8, 4, 1, 1);
        assert_eq!(w[3], 0x9000_0FAC, "type 9, one level, identity swizzle");
        assert_eq!(w[2], (7 >> 2) | 3 << 14, "width - 1 above bit 2, height - 1 at 14");
        assert_eq!(w[1], 3 << 30, "the low two bits of width - 1");
        assert_eq!((w[0], w[4], w[5], w[6], w[7]), (0, 0, 0, 0, 0));
        // A 3D image of 5 levels and depth 16; a 2D array of 6 layers.
        let w = super::image_words(super::IMAGE_3D, 1024, 512, 16, 5);
        assert_eq!(w[3], 0xA004_0FAC);
        assert_eq!(w[2], (1023 >> 2) | 511 << 14);
        assert_eq!(w[4], 15);
        assert_eq!(super::image_words(super::IMAGE_2D_ARRAY, 2, 2, 6, 1)[4], 5);
        // A structured buffer of 100 records of 48 bytes; a raw one of 64 bytes.
        let b = super::buffer_words(48, 100);
        assert_eq!((b[1], b[2], b[3]), (48 << 16, 100, 0));
        assert_eq!(super::buffer_words(0, 64)[2], 64);
    }
}
