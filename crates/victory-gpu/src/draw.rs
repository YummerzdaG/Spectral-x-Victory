//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::{ResourceType, RootType, UsedResource};

use crate::descriptor::View;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::{HostPipeline, UserDataBind};

/// A root argument as the title set it.
#[derive(Debug, Clone, Default)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view's GPU address.
    View(u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct VertexView {
    pub(crate) address: u64,
    pub(crate) size: u32,
    pub(crate) stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// The root data sent to the host for one stage of the current draw.
#[cfg(feature = "diagnostics")]
struct BoundUserData {
    values: Vec<u32>,
    rebuilt_tables: Vec<(u8, u32)>,
}

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    /// The title's graphics and compute root signatures.
    title_roots: [usize; 2],
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    /// (title texture, its view's description, the mips it writes); address 0 is a
    /// typed null RTV (#450), kept so a resumed list (#1023) binds the same slots.
    targets: Vec<(
        usize,
        Option<D3D12_RENDER_TARGET_VIEW_DESC>,
        Option<std::ops::Range<u32>>,
    )>,
    depth: Option<(usize, Option<D3D12_DEPTH_STENCIL_VIEW_DESC>)>,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: u32,
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    host_heaps: [usize; 2],
    /// Current depth bounds range (min, max).
    pub(crate) depth_bounds: (f32, f32),
    /// Tables made afresh in this list: (table, what it holds) → first
    /// dynamic slot.
    fresh_tables: std::collections::HashMap<(u64, u64), u32>,
    /// The dynamic slots the list holds (title heap, first, count), given
    /// back when the list is reset or released, or earlier when a heap runs
    /// short after the list ran (see [`crate::descriptor::lease`]).
    lease: std::sync::Arc<crate::descriptor::lease::Lease>,
    /// A fresh table of the stage being bound could not be made.
    table_failed: bool,
    /// The values sent to each stage for the next device-removed marker.
    #[cfg(feature = "diagnostics")]
    bound_user_data: Vec<BoundUserData>,
}

impl Drop for State {
    fn drop(&mut self) {
        for (heap, first, n) in self.lease.take() {
            crate::descriptor::release_dynamic(heap, first, n);
        }
    }
}

/// Draws recorded on the host GPU since the last frame line.
static DRAWN: AtomicU64 = AtomicU64::new(0);

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call.
pub(crate) fn take_dropped() -> u64 {
    DROPPED.swap(0, Ordering::Relaxed)
}
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

/// What [`State::snap`] noted for after its draw or dispatch.
#[cfg(feature = "diagnostics")]
struct Snapped {
    hash: String,
    writes: Vec<usize>,
    query: Option<u32>,
}

/// Whether the op log (`VICTORY_OP_LOG=1`) covers the frame being built:
/// one listed for capture.
#[cfg(feature = "diagnostics")]
fn op_log_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_OP_LOG").is_some_and(|v| v == "1"))
        && crate::capture::listed(crate::queue::presented() + 1)
}

/// Logs one op-log line (see [`State::op_log`]): clears and copies too.
#[cfg(feature = "diagnostics")]
pub(crate) fn op_note(text: impl FnOnce() -> String) {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    if !op_log_on() {
        return;
    }
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let frame = crate::queue::presented() + 1;
    tracing::info!("op {frame}.{n} {}", text());
}

/// Dispatches run on the host so far.
static DISPATCHED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

/// The host address of a root view: its buffer's host copy, or for a
/// constant buffer not 256-byte aligned there (the console needs 16) a
/// copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB,
/// other views as 1 MiB (both cut at their buffer's end).
fn root_view(list: &HostList, address: u64, srv: bool) -> Option<u64> {
    if address == 0 {
        return None;
    }
    let shadow = crate::shadow::find(address, 1)?;
    let len = root_view_len(&shadow, address, srv);
    let gpu = shadow.gpu(address);
    if srv || gpu % 256 == 0 {
        shadow.refresh(list, address, len);
        let wanted = if srv {
            (D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0) as u32
        } else {
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER.0 as u32
        };
        list.transition_buffer(&shadow, wanted);
        return Some(gpu);
    }
    let padded = len.next_multiple_of(256);
    let (gpu, to) = list.scratch(padded)?;
    list.defer_fill_padded(to, address as *const u8, len as usize, padded as usize);
    Some(gpu)
}

/// The bytes of title memory at `address` a root view binds (and shaders
/// may read: see [`State::root_view_bytes`]).
fn root_view_len(shadow: &crate::shadow::Shadow, address: u64, srv: bool) -> u64 {
    shadow
        .left(address)
        .min(if srv { 1 << 20 } else { 1 << 16 })
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

impl State {
    #[cfg(test)]
    pub(crate) fn current_pipeline(&self) -> This {
        self.pipeline as This
    }

    pub(crate) fn reset(&mut self, pipeline: This) {
        *self = State::default();
        self.pipeline = pipeline as usize;
    }

    /// The list's slots, to start and finish its submissions.
    pub(crate) fn lease(&self) -> &std::sync::Arc<crate::descriptor::lease::Lease> {
        &self.lease
    }

    /// `n` consecutive dynamic slots of `host` (the host heap of the title
    /// heap at address `key`), held by this list. When the heap has no room,
    /// the slots of the oldest list that already ran are taken back first,
    /// one list at a time, instead of dropping the draw.
    fn take_dynamic(
        &mut self,
        host: &crate::descriptor::host::HostHeap,
        key: usize,
        n: u32,
    ) -> Option<u32> {
        let mut reclaimed = false;
        loop {
            if let Some(first) = host.dynamic(n) {
                self.lease.add(key, first, n);
                return Some(first);
            }
            let more = crate::descriptor::lease::reclaim(key, |(heap, first, n)| {
                if heap == key {
                    host.release(first, n);
                } else {
                    crate::descriptor::release_dynamic(heap, first, n);
                }
            });
            if !more {
                return None;
            }
            if !reclaimed {
                reclaimed = true;
                once!("dynamic descriptor slots of lists that already ran are taken back");
            }
        }
    }

    /// Takes the dynamic descriptor slots this recording's lease holds, so a
    /// pending host list keeps them alive until its submission finishes
    /// (#1023; fork keeps the slots in the list's lease, #688).
    pub(crate) fn take_held_dynamic(&mut self) -> Vec<(usize, u32, u32)> {
        self.lease().take()
    }

    pub(crate) fn resume_on(&mut self, list: &HostList) {
        // The guest state spans the wait. A fresh native list has no bindings,
        // and descriptor leases before the split belong to the closed prefix.
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.fresh_tables.clear();
        if self.topology != 0 {
            self.set_topology(list, self.topology);
        }
        if !self.viewports.is_empty() {
            viewports(list, &self.viewports);
        }
        if !self.scissors.is_empty() {
            scissors(list, &self.scissors);
        }
        if self.blend.is_some() {
            blend_factor(list, self.blend.as_ref());
        }
        if self.stencil != 0 {
            stencil_ref(list, self.stencil);
        }
        if !self.targets.is_empty() || self.depth.is_some() {
            self.bind_targets(list);
        }
    }

    pub(crate) fn set_viewports(&mut self, list: &HostList, values: &[D3D12_VIEWPORT]) {
        self.viewports.clear();
        self.viewports.extend_from_slice(values);
        viewports(list, values);
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, values: &[RECT]) {
        self.scissors.clear();
        self.scissors.extend_from_slice(values);
        scissors(list, values);
    }

    pub(crate) fn set_blend(&mut self, list: &HostList, value: Option<&[f32; 4]>) {
        self.blend = value.copied();
        blend_factor(list, value);
    }

    pub(crate) fn set_stencil(&mut self, list: &HostList, value: u32) {
        self.stencil = value;
        stencil_ref(list, value);
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        self.topology = topology;
        let host = match topology {
            RECTANGLES => 4,
            t => crate::primitive::ExpandedTopology::from_console(t)
                .map_or(t, crate::primitive::ExpandedTopology::host_topology),
        };
        // SAFETY: an open list.
        unsafe {
            list.list
                .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
        };
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        self.heaps = [0; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                self.heaps[usize::from(samplers)] = h as usize;
            }
        }
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    pub(crate) fn set_root_signature(&mut self, compute: bool, signature: This) {
        let slot = &mut self.title_roots[usize::from(compute)];
        let signature = signature as usize;
        if *slot != signature {
            *slot = signature;
            self.roots(compute).clear();
        }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        set(self.roots(compute), slot, Root::Table(handle));
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        set(self.roots(compute), slot, Root::View(address));
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            set(roots, slot, Root::Constants(Vec::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            let end = offset as usize + values.len();
            if c.len() < end {
                c.resize(end, 0);
            }
            c[offset as usize..end].copy_from_slice(values);
        }
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        for (i, v) in views.iter().enumerate() {
            if let Some(slot) = self.vertex.get_mut(start as usize + i) {
                *slot = *v;
            }
        }
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        for slot in self.vertex.iter_mut().skip(start as usize).take(count as usize) {
            *slot = VertexView::default();
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        self.index = view.copied().unwrap_or_default();
    }

    /// Render targets and depth, set on the host list at once.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        self.targets.clear();
        for &h in handles {
            let Some(record) = crate::descriptor::rtv_record(h) else {
                once!(
                    handle = format_args!("{h:#x}"),
                    "render target without a recorded view"
                );
                continue;
            };
            if record.resource.is_null() {
                // A typed null RTV discards writes without changing the output slot.
                if let Some(desc) = record.desc() {
                    self.targets.push((0, Some(desc), None));
                }
                continue;
            }
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                once!(
                    resource = format_args!("{:#x}", record.resource as usize),
                    "render target without a host copy; the draw renders into it as nothing"
                );
                continue;
            };
            // A host copy that lost `ALLOW_RENDER_TARGET` (#1700: `resource::host_texture`
            // gives up what the host refuses) takes a typed null view, slot kept (#1613).
            if !crate::host::renders_to(texture) {
                once!(
                    resource = format_args!("{:#x}", record.resource as usize),
                    "render target the host cannot render to: a null view in its slot"
                );
                // A typed null view keeps the slot (#1613; the train binds
                // address 0 as one in `bind_targets`).
                let null = record.desc().unwrap_or(
                    windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC {
                        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
                        ViewDimension: windows::Win32::Graphics::Direct3D12::D3D12_RTV_DIMENSION_TEXTURE2D,
                        ..Default::default()
                    },
                );
                self.targets.push((0, Some(null), None));
                continue;
            }
            let desc = record.desc();
            let mips = crate::descriptor::rtv_mips(texture, desc.as_ref());
            self.targets.push((record.resource as usize, desc, mips));
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
        }
        self.depth = crate::descriptor::dsv_record(depth).and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            // A copy that lost `ALLOW_DEPTH_STENCIL` (#1700): the draw runs
            // without depth, and says so.
            // SAFETY: a live resource.
            if unsafe { texture.GetDesc() }.Flags.0
                & windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0
                == 0
            {
                once!(
                    resource = format_args!("{:#x}", record.resource as usize),
                    "depth target without the depth permission; the draw runs without depth"
                );
                return None;
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            Some((record.resource as usize, record.depth_desc()))
        });
        self.bind_targets(list);
    }

    fn bind_targets(&self, list: &HostList) {
        let Some(host) = crate::host::host() else {
            return;
        };
        // The host's CPU descriptor slots are a ring. Recreate the views from
        // their recorded descriptions instead of retaining handles across a wait.
        let rtvs: Vec<_> = self
            .targets
            .iter()
            .filter_map(|(address, desc, _)| {
                if *address == 0 {
                    // A typed null RTV keeps its output slot (#450).
                    return desc.as_ref().map(|d| host.rtv(None, Some(d)));
                }
                let texture = crate::resource::host_resource(*address as This)?;
                Some(host.rtv(Some(texture), desc.as_ref()))
            })
            .collect();
        let dsv = self.depth.as_ref().and_then(|(address, desc)| {
            let texture = crate::resource::host_resource(*address as This)?;
            Some(host.dsv(texture, desc.as_ref()))
        });
        // SAFETY: an open list; the views were just made.
        unsafe {
            list.list.OMSetRenderTargets(
                rtvs.len() as u32,
                (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(std::ptr::from_ref),
            )
        };
    }

    /// The bound view heap's breadcrumb entry, which shaders store loop
    /// counts through (see [`crate::breadcrumb`]).
    fn breadcrumb_slot(&self) -> u32 {
        let heap = self.heaps[0];
        (heap != 0)
            .then(|| crate::descriptor::heap(heap as This).host())
            .flatten()
            .and_then(|h| h.breadcrumb_slot())
            .unwrap_or(0)
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table outside the bound heaps"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            _ => {
                once!(
                    slot,
                    ?root,
                    "a shader reads a root argument the title did not set"
                );
                0
            }
        }
    }

    /// The bytes root view `slot` holds from its start, as [`root_view`]
    /// binds it. Shaders check their accesses against it: a root view has
    /// no bounds on the host, and an access past the memory it maps is a
    /// GPU page fault, which some hosts stall on until the driver resets
    /// the device. 0 for a root view the title did not set.
    fn root_view_bytes(&self, compute: bool, slot: u8, srv: bool) -> u32 {
        let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return 0;
        };
        let Some(shadow) = crate::shadow::find(address, 1) else {
            return 0;
        };
        u32::try_from(root_view_len(&shadow, address, srv)).unwrap_or(u32::MAX)
    }

    /// Table `slot` starts at a title slot the host heap does not have.
    fn past_host_heap(&self, compute: bool, slot: u8) -> bool {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return false;
        };
        self.heap_of(table)
            .and_then(|heap| Some((heap.host()?, heap.index(table)?)))
            .is_some_and(|(host, index)| index >= host.count())
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// Brings the host list up to date for a draw; false if the draw cannot
    /// run on the host.
    fn prepare(&mut self, list: &HostList, indexed: bool) -> bool {
        self.prepare_for(list, indexed, false)
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches.
    fn prepare_for(&mut self, list: &HostList, indexed: bool, mesh: bool) -> bool {
        #[cfg(windows)]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            return false;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        if p.compute || p.mesh != mesh {
            once!(
                mesh,
                "a draw or mesh dispatch with another kind of pipeline"
            );
            return false;
        }
        if !self.bind(list, p, false) {
            return false;
        }
        let l = &list.list;
        // Vertex buffers the input layout reads.
        let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
        let mut count = 0;
        for (slot, (view, &v)) in views.iter_mut().zip(&self.vertex).enumerate() {
            if p.slots & 1 << slot == 0 {
                continue;
            }
            count = slot + 1;
            if v.address == 0 || v.size == 0 {
                continue;
            }
            let Some(shadow) = crate::shadow::find(v.address, u64::from(v.size)) else {
                continue;
            };
            shadow.refresh(list, v.address, u64::from(v.size));
            list.transition_buffer(&shadow, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER.0 as u32);
            *view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size,
                StrideInBytes: v.stride,
            };
        }
        // SAFETY: an open list; the views name live host buffers.
        unsafe {
            if count > 0 {
                l.IASetVertexBuffers(0, Some(&views[..count]));
            }
        }
        if indexed {
            let v = self.index;
            let Some(shadow) = crate::shadow::find(v.address, u64::from(v.size)) else {
                return false;
            };
            shadow.refresh(list, v.address, u64::from(v.size));
            list.transition_buffer(&shadow, D3D12_RESOURCE_STATE_INDEX_BUFFER.0 as u32);
            let view = D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size,
                Format: DXGI_FORMAT(v.format as i32),
            };
            // SAFETY: an open list; the view names a live host buffer.
            unsafe { l.IASetIndexBuffer(Some(&view)) };
        }
        const RENDER_TARGET: u32 = 0x4;
        const DEPTH_WRITE: u32 = 0x10;
        for (resource, _, mips) in &self.targets {
            if *resource == 0 {
                continue;
            }
            crate::list::ensure_mips(list, *resource as This, RENDER_TARGET, mips.clone());
            #[cfg(feature = "diagnostics")]
            crate::producers::live_target(*resource);
        }
        if let Some((depth, _)) = self.depth {
            crate::list::ensure_state(list, depth as This, DEPTH_WRITE);
        }
        true
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a table it reads could
    /// not be made.
    /// Updates the host list's descriptor heaps whenever the resolved host COM
    /// heap pointers differ from what was last bound (avoiding pointer-reuse
    /// ABA if the title releases a heap and allocates another at the same
    /// address, since `list.keep` retains the previous host heap).
    fn sync_heaps(
        &mut self,
        list: &HostList,
        resolved: [Option<ID3D12DescriptorHeap>; 2],
    ) -> bool {
        let mut wanted = [0usize; 2];
        for (slot, heap) in wanted.iter_mut().zip(&resolved) {
            if let Some(h) = heap {
                *slot = h.as_raw() as usize;
            }
        }
        if self.host_heaps == wanted {
            return false;
        }
        let heaps: Vec<Option<ID3D12DescriptorHeap>> =
            resolved.into_iter().filter(Option::is_some).collect();
        heaps.iter().flatten().for_each(|h| list.keep(h));
        // SAFETY: an open list and shader-visible heaps.
        unsafe { list.list.SetDescriptorHeaps(&heaps) };
        self.host_heaps = wanted;
        self.host_roots = [0; 2];
        true
    }

    fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        let l = &list.list;
        #[cfg(feature = "diagnostics")]
        let record_bindings = crate::host::dred_on();
        #[cfg(feature = "diagnostics")]
        if record_bindings {
            self.bound_user_data.clear();
        }
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them.
        let mut resolved: [Option<ID3D12DescriptorHeap>; 2] = [None, None];
        for (slot, &h) in resolved.iter_mut().zip(&self.heaps) {
            if h != 0
                && let Some(host) = crate::descriptor::heap(h as This).host()
            {
                *slot = Some(host.heap.clone());
            }
        }
        // #1778: every root signature we make indexes its sampler heap
        // directly, so a list whose title binds no sampler heap (compute
        // reading views only) gets ours.
        if resolved[1].is_none()
            && let Some(h) = crate::descriptor::fallback_samplers()
        {
            resolved[1] = Some(h.heap.clone());
        }
        self.sync_heaps(list, resolved);
        let root = p.root.as_raw() as usize;
        if self.host_roots[usize::from(compute)] != root {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
            self.host_roots[usize::from(compute)] = root;
        }
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        if self.host_pipeline != p.pso.as_raw() as usize {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(&p.pso) };
            self.host_pipeline = p.pso.as_raw() as usize;
            list.used_pipeline(&p.name);
            // The title may release the pipeline before it submits the list.
            list.keep(&p.pso);
            list.keep(&p.root);
        }
        #[cfg(feature = "diagnostics")]
        crate::producers::set_reader(&p.name);
        if let Some((min, max)) = p.depth_bounds {
            self.depth_bounds = (min, max);
            depth_bounds(list, min, max);
        }
        for stage in &p.stages {
            let t = stage.translated();
            self.table_failed = false;
            let made = self.tables(list, &t.used, compute);
            if self.table_failed {
                static DROPPED_TABLES: AtomicU64 = AtomicU64::new(0);
                let n = DROPPED_TABLES.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::warn!(
                        dropped = n,
                        "a draw or dispatch dropped: no dynamic slots for its tables"
                    );
                }
                return false;
            }
            let mut values = Vec::new();
            if let Some(bind) = stage.user_data {
                let dwords = match bind {
                    UserDataBind::Constants { dwords, .. } | UserDataBind::Cbv { dwords, .. } => {
                        dwords
                    }
                };
                values.resize(dwords as usize, 0);
                for u in &t.host.user_data {
                    let fresh = made
                        .iter()
                        .find(|m| m.0 == u.slot && u.root == RootType::Table);
                    values[u.index as usize] = match fresh {
                        Some(&(_, offset)) => offset,
                        None if u.root == RootType::Descriptor => {
                            let srv = stage.root_srvs.iter().any(|r| r.0 == u.slot);
                            self.root_view_bytes(compute, u.slot, srv)
                        }
                        // The title's slots past a capped host heap have no
                        // host slot: a shader given that offset reads past
                        // the heap's end (garbage descriptors on NVIDIA; the
                        // device hangs, #71).
                        None if u.root == RootType::Table
                            && self.past_host_heap(compute, u.slot) =>
                        {
                            once!(
                                slot = u.slot,
                                "a draw or dispatch dropped: its table lies past the host heap"
                            );
                            return false;
                        }
                        None if u.root == victory_shader::emit::BREADCRUMB_ROOT => self.breadcrumb_slot(),
                        None => self.user_value(compute, u.slot, u.root, u.dword),
                    };
                }
                match bind {
                    UserDataBind::Constants { param, dwords } => {
                        // SAFETY: an open list; `values` covers the parameter.
                        unsafe {
                            if compute {
                                l.SetComputeRoot32BitConstants(
                                    param,
                                    dwords,
                                    values.as_ptr().cast(),
                                    0,
                                );
                            } else {
                                l.SetGraphicsRoot32BitConstants(
                                    param,
                                    dwords,
                                    values.as_ptr().cast(),
                                    0,
                                );
                            }
                        }
                    }
                    UserDataBind::Cbv { param, dwords } => {
                        let bytes = u64::from(dwords) * 4;
                        assert_eq!(values.len(), dwords as usize);
                        let Some((gpu, to)) = list.scratch(bytes) else {
                            once!("no scratch memory for spilled user-data CBV");
                            return false;
                        };
                        // SAFETY: `to` is mapped upload memory of at least
                        // `bytes` (rounded up to 256 bytes by `HostList::scratch`),
                        // written before the root CBV is bound on the list.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                values.as_ptr().cast::<u8>(),
                                to,
                                bytes as usize,
                            );
                        }
                        // SAFETY: an open list; `gpu` is a 256-byte-aligned
                        // address in the list's scratch upload buffer, kept
                        // alive until reset.
                        unsafe {
                            if compute {
                                l.SetComputeRootConstantBufferView(param, gpu);
                            } else {
                                l.SetGraphicsRootConstantBufferView(param, gpu);
                            }
                        }
                    }
                }
            }
            #[cfg(feature = "diagnostics")]
            if record_bindings {
                self.bound_user_data.push(BoundUserData {
                    values,
                    rebuilt_tables: made,
                });
            }
            for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                for &(slot, param) in views {
                    let gpu = match self.roots_ref(compute).get(usize::from(slot)) {
                        Some(Root::View(address)) => root_view(list, *address, srv),
                        _ => {
                            once!(slot, "a shader reads a root view the title did not set");
                            None
                        }
                    };
                    // Unset or null: a zeroed buffer, never an undefined root
                    // descriptor (#583).
                    let Some(gpu) = gpu.or_else(|| crate::host::host()?.null_root_view()) else {
                        continue;
                    };
                    // SAFETY: an open list; the address is in live memory.
                    unsafe {
                        match (compute, srv) {
                            (false, false) => l.SetGraphicsRootConstantBufferView(param, gpu),
                            (false, true) => l.SetGraphicsRootShaderResourceView(param, gpu),
                            (true, false) => l.SetComputeRootConstantBufferView(param, gpu),
                            (true, true) => l.SetComputeRootShaderResourceView(param, gpu),
                        }
                    }
                }
            }
            if let Some(param) = stage.stride_table {
                let gpu = (self.heaps[0] != 0)
                    .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
                    .flatten()
                    .and_then(|h| h.stride_table_gpu());
                if let Some(gpu) = gpu {
                    // SAFETY: an open list; the stride table buffer lives with the host heap.
                    unsafe {
                        if compute {
                            l.SetComputeRootShaderResourceView(param, gpu);
                        } else {
                            l.SetGraphicsRootShaderResourceView(param, gpu);
                        }
                    }
                } else {
                    once!("a shader reads the runtime stride table without a host view heap");
                }
            }
            if let Some(param) = stage.bvh_window {
                let tables = (self.heaps[0] != 0)
                    .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
                    .flatten()
                    .and_then(|h| crate::bvh_window::bind(list, h));
                let Some((table, addresses)) = tables else {
                    once!("a dispatch dropped: it reads the BVH window without a host view heap");
                    return false;
                };
                // SAFETY: an open list; both tables live while lists that bound them may run.
                unsafe {
                    if compute {
                        l.SetComputeRootShaderResourceView(param, table);
                        l.SetComputeRootShaderResourceView(param + 1, addresses);
                    } else {
                        l.SetGraphicsRootShaderResourceView(param, table);
                        l.SetGraphicsRootShaderResourceView(param + 1, addresses);
                    }
                }
            }
        }
        true
    }

    /// Runs a dispatch on the host.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32) {
        #[cfg(feature = "diagnostics")]
        let snapped = self.snap(list, true);
        let ran = self.dispatch_run(list, x, y, z);
        #[cfg(feature = "diagnostics")]
        self.snap_after(list, snapped);
        #[cfg(feature = "diagnostics")]
        self.op_log(&format!("dispatch {x}x{y}x{z}"), true, ran);
        #[cfg(not(feature = "diagnostics"))]
        let _ = ran;
    }

    fn dispatch_run(&mut self, list: &HostList, x: u32, y: u32, z: u32) -> bool {
        #[cfg(windows)]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_drop(self.pipeline as This);
                self.note_dropped_writes();
            }
            uav_barrier(list);
            return false;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "a dispatch without a host pipeline dropped"
            );
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_drop(self.pipeline as This);
                self.note_dropped_writes();
            }
            // (#1392) A dropped compute dispatch leaves the UAVs it would have
            // written without the barrier the next dispatch expects: a global
            // UAV barrier gives that dispatch a clean hazard slate.
            #[cfg(windows)]
            uav_barrier(list);
            return false;
        };
        if !p.compute {
            once!("a dispatch with a graphics pipeline");
            return false;
        }
        if !self.bind(list, p, true) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| self.op_text(format!("dispatch {x}x{y}x{z}"), true));
        // SAFETY: an open list with everything set.
        unsafe { list.list.Dispatch(x, y, z) };
        DISPATCHED.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then each stage's bound user data,
    /// descriptor table bases, root view addresses and known table entries.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        for (stage, bound) in p.stages.iter().zip(&self.bound_user_data) {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in &t.host.user_data {
                self.note_user_data(&mut text, compute, u, bound);
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs) {
                if let Some(Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = crate::shadow::find(*address, 1)
                        .map(|s| (s.gpu(*address), s.left(*address)));
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(text, " title tables {:?}", self.reads(compute));
        text
    }

    #[cfg(feature = "diagnostics")]
    fn note_user_data(
        &self,
        text: &mut String,
        compute: bool,
        data: &victory_shader::emit::UserData,
        bound: &BoundUserData,
    ) {
        use std::fmt::Write;
        let Some(&value) = bound.values.get(data.index as usize) else {
            return;
        };
        let _ = write!(text, " u{}={value:#x}", data.index);
        if data.root != RootType::Table {
            return;
        }
        if bound
            .rebuilt_tables
            .iter()
            .any(|&(slot, _)| slot == data.slot)
        {
            // Rebuilt tables use dynamic view slots, which have no mirror
            // record. The offset is in 32-byte console view descriptors.
            let _ = write!(text, " [rebuilt view table base {}]", value / 32);
            return;
        }
        let table = match self.roots_ref(compute).get(usize::from(data.slot)) {
            Some(Root::Table(handle)) => self
                .heap_of(*handle)
                .and_then(|heap| heap.index(*handle).map(|index| (heap, index))),
            _ => None,
        };
        if let Some((heap, index)) = table {
            let kind = if heap.samplers() { "sampler" } else { "view" };
            let _ = write!(text, " [{kind} table base {index}");
            if let Some(record) = heap.host().and_then(|h| h.describe_slot(index)) {
                let _ = write!(text, ": {record}");
            }
            text.push(']');
        } else {
            text.push_str(" [unbound table]");
        }
    }

    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        #[cfg(feature = "diagnostics")]
        let snapped = self.snap(list, false);
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        let ran = self.prepare_for(list, false, true)
            && match list.list.cast::<ID3D12GraphicsCommandList6>() {
                Ok(l6) => {
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| self.op_text(format!("mesh {x}"), false));
                    // SAFETY: an open list with everything set.
                    unsafe { l6.DispatchMesh(x, 1, 1) };
                    DRAWN.fetch_add(1, Ordering::Relaxed);
                    true
                }
                Err(_) => false,
            };
        #[cfg(feature = "diagnostics")]
        self.snap_after(list, snapped);
        #[cfg(feature = "diagnostics")]
        self.op_log("mesh", false, ran);
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
            #[cfg(feature = "diagnostics")]
            self.note_dropped_writes();
        }
    }

    /// Diagnostics (`VICTORY_PRODUCERS=1`): what the dropped draw or
    /// dispatch bound now would have written, for [`crate::producers`].
    #[cfg(feature = "diagnostics")]
    fn note_dropped_writes(&self) {
        if !crate::producers::on() {
            return;
        }
        let mut writer = String::new();
        for (stage, hash, used) in crate::pipeline::native_used(self.pipeline as This) {
            let compute = stage == "compute";
            if writer.is_empty() || stage == "pixel" || compute {
                writer = format!("{stage} {hash}");
            }
            for u in used
                .iter()
                .filter(|u| u.kind == ResourceType::Uav && u.root == RootType::Table)
            {
                let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                    continue;
                };
                let handle = table + u64::from(u.table_offset_dwords) * 4;
                if let Some(view) = crate::descriptor::view(handle) {
                    crate::producers::dropped_write(&format!("{stage} {hash}"), &view);
                }
            }
        }
        if !writer.starts_with("compute") {
            for &(t, _, _) in &self.targets {
                crate::producers::dropped_target(&writer, t);
            }
        }
    }

    /// Diagnostics (`VICTORY_OP_LOG=1`): in frames listed for capture, one
    /// line per draw, mesh dispatch or dispatch: whether it ran on the host,
    /// its shaders, and the title resources it renders to, writes and reads
    /// through its tables (as target dumps name them), to find which work
    /// should have filled a target a dump shows empty.
    #[cfg(feature = "diagnostics")]
    fn op_log(&self, kind: &str, compute: bool, ran: bool) {
        if ran && let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) {
            crate::capture::note_ran(&p.name);
        }
        if !op_log_on() {
            return;
        }
        let mut stages = Vec::new();
        let (mut writes, mut reads, mut mem) = (Vec::new(), Vec::new(), Vec::new());
        for (stage, hash, used) in crate::pipeline::native_used(self.pipeline as This) {
            stages.push(format!("{stage} {hash}"));
            for u in used.iter().filter(|u| u.root == RootType::Table) {
                let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                    reads.push(format!("s{}: unset", u.slot));
                    continue;
                };
                let handle = table + u64::from(u.table_offset_dwords) * 4;
                let view = crate::descriptor::view(handle);
                let placed = view.as_ref().and_then(crate::descriptor::host::placed_texture);
                // Where in title memory the view reads or writes: buffer
                // ranges, and textures' first byte.
                if let Some(v) = view.as_ref() {
                    let tag = format!("{hash}:{:?}@{}", u.kind, u.table_offset_dwords);
                    if let Some((at, len)) = crate::descriptor::host::buffer_range(v) {
                        mem.push(format!("{tag} buf {at:#x}+{len:#x}"));
                    } else if let Some(View::Shader(r, _) | View::Unordered(r, ..)) = placed.as_ref().or(Some(v))
                        && let Some((data, _)) = crate::resource::texture_memory(*r as This)
                    {
                        mem.push(format!("{tag} tex {r:#x} at {:#x}", data as usize));
                    }
                }
                match placed.as_ref().or(view.as_ref()) {
                    Some(View::Unordered(r, ..)) => writes.push(format!("{r:#x}")),
                    Some(View::Shader(r, _)) => {
                        if crate::resource::host_resource(*r as This).is_some_and(|t| {
                            // SAFETY: a live resource.
                            unsafe { t.GetDesc() }.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
                        }) {
                            reads.push(format!("{r:#x}"));
                        }
                    }
                    Some(View::Placed(true, ..)) => writes.push("placed".into()),
                    None if u.kind != ResourceType::Sampler => {
                        reads.push(format!("{:?} s{}+{}: none", u.kind, u.slot, u.table_offset_dwords));
                    }
                    _ => {}
                }
            }
        }
        let mut rts: Vec<String> = self.targets.iter().map(|t| format!("{:#x}", t.0)).collect();
        if let Some((depth, _)) = self.depth {
            rts.push(format!("depth {depth:#x}"));
        }
        op_note(|| {
            format!(
                "{kind} {} [{}] rt {rts:?} uav {writes:?} srv {reads:?} mem {mem:?}",
                if ran { "RAN" } else { "DROPPED" },
                stages.join(", ")
            )
        });
    }

    /// Diagnostics (`VICTORY_SNAP_AT`, see [`crate::capture::snap_hash`]):
    /// before a draw or dispatch running a named shader, copies of the
    /// textures it reads through its tables and of its targets.
    #[cfg(feature = "diagnostics")]
    fn snap(&self, list: &HostList, compute: bool) -> Option<Snapped> {
        if std::env::var_os("VICTORY_SNAP_AT").is_none() || !crate::capture::listed(crate::queue::presented() + 1) {
            return None;
        }
        let used = crate::pipeline::native_used(self.pipeline as This);
        let hashes: Vec<String> = used.iter().map(|(_, h, _)| h.to_ascii_lowercase()).collect();
        let hash = crate::capture::snap_hash(&hashes)?;
        let mut seen = Vec::new();
        let mut writes = Vec::new();
        for (_, _, used) in &used {
            for u in used
                .iter()
                .filter(|u| u.root == RootType::Table && matches!(u.kind, ResourceType::Srv | ResourceType::Uav))
            {
                let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                    continue;
                };
                let view = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4);
                if let Some((at, len)) = view.as_ref().and_then(crate::descriptor::host::buffer_range)
                    && len > 0
                    && len <= 256
                {
                    crate::capture::snapshot_buffer(list, &hash, at, len);
                    continue;
                }
                let placed = view.as_ref().and_then(crate::descriptor::host::placed_texture);
                if let Some(View::Unordered(r, ..)) = placed.as_ref().or(view.as_ref())
                    && *r != 0
                    && !writes.contains(r)
                {
                    writes.push(*r);
                }
                if let Some(View::Shader(r, _) | View::Unordered(r, ..)) = placed.as_ref().or(view.as_ref())
                    && *r != 0
                    && !seen.contains(r)
                {
                    seen.push(*r);
                }
            }
        }
        if !compute {
            for &t in self.targets.iter().map(|t| &t.0).chain(self.depth.as_ref().map(|d| &d.0)) {
                if !seen.contains(&t) {
                    seen.push(t);
                }
            }
            writes.extend(self.targets.iter().map(|t| t.0));
        }
        // `VICTORY_SNAP_TARGETS=1`: only what the pass writes, before and after.
        if std::env::var_os("VICTORY_SNAP_TARGETS").is_some() {
            seen.retain(|r| writes.contains(r));
        }
        for r in seen {
            crate::capture::snapshot(list, &hash, r as This);
        }
        let query = crate::capture::stats_begin(list, &hash);
        Some(Snapped { hash, writes, query })
    }

    /// After a draw or dispatch [`State::snap`] took a snapshot for: its
    /// pipeline statistics, and copies of what it wrote.
    #[cfg(feature = "diagnostics")]
    fn snap_after(&self, list: &HostList, snapped: Option<Snapped>) {
        let Some(s) = snapped else { return };
        if let Some(q) = s.query {
            crate::capture::stats_end(list, q);
        }
        let hash = format!("{}-after", s.hash);
        for r in s.writes {
            crate::capture::snapshot(list, &hash, r as This);
        }
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    fn table_entry(&self, list: &HostList, u: &UsedResource, compute: bool) {
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return;
        };
        if let Some(view) = host.mirror(index, handle, true) {
            readable(list, u, &view);
        }
    }

    /// The descriptors a shader reads through tables. Tables holding a
    /// constant buffer are made afresh for the draw in dynamic slots, with
    /// the constant data copied to upload memory when the list is
    /// submitted: the host wants constant buffers 256-byte aligned, the
    /// console only 16. Returns those tables' new byte offsets by root
    /// parameter; the other tables' slots are made from the title's.
    ///
    /// Within a list, the same table holding the same descriptors is made
    /// once: its constant data is copied at submission either way, and the
    /// big tables the world binds would otherwise take hundreds of slots per
    /// draw, wrapping the dynamic slots onto lists not yet submitted.
    fn tables(&mut self, list: &HostList, used: &[UsedResource], compute: bool) -> Vec<(u8, u32)> {
        let tables = |u: &&UsedResource| u.root == RootType::Table;
        let mut fresh: Vec<u8> = used
            .iter()
            .filter(tables)
            .filter(|u| {
                if u.kind == ResourceType::Cbv {
                    return true;
                }
                // On hosts whose shader-visible view heap is capped below the
                // title's (e.g. NVIDIA's 1,000,000-descriptor limit), any table
                // entry past the mirrored region must be remapped into dynamic
                // slots; otherwise the shader reads into the dynamic scratch
                // region or past the end of the host heap.
                let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot))
                else {
                    return false;
                };
                let handle = table + u64::from(u.table_offset_dwords) * 4;
                // #986: an unaligned structured buffer SRV is copied into
                // element-aligned scratch at submission: its table is made afresh.
                if u.kind == ResourceType::Srv
                    && crate::descriptor::view(handle)
                        .as_ref()
                        .and_then(crate::descriptor::host::unaligned_srv)
                        .is_some()
                {
                    return true;
                }
                let Some(heap) = self.heap_of(handle) else {
                    return false;
                };
                match (heap.host(), heap.index(handle)) {
                    (Some(host), Some(index)) => !host.is_sampler() && !host.in_range(index),
                    _ => false,
                }
            })
            .map(|u| u.slot)
            .collect();
        fresh.sort_unstable();
        fresh.dedup();
        for u in used.iter().filter(tables) {
            if !fresh.contains(&u.slot) {
                self.table_entry(list, u, compute);
            }
        }
        let mut made = Vec::new();
        for slot in fresh {
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            let entries: Vec<&UsedResource> = used
                .iter()
                .filter(tables)
                .filter(|u| u.slot == slot)
                .collect();
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            let Some(host) = heap.host() else {
                continue;
            };
            let n = entries
                .iter()
                .map(|u| u.table_offset_dwords / 8 + 1)
                .max()
                .unwrap_or(1);
            // The table and what its entries hold (record words).
            let key = {
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                for k in 0..n {
                    let at = table + u64::from(k) * 32;
                    // SAFETY: a descriptor slot in title memory.
                    unsafe { (at as *const [u32; 3]).read_unaligned() }.hash(&mut h);
                }
                (table, h.finish())
            };
            if let Some(&first) = self.fresh_tables.get(&key) {
                for u in entries.iter().filter(|u| u.kind != ResourceType::Cbv) {
                    let handle = table + u64::from(u.table_offset_dwords) * 4;
                    if let Some(view) = crate::descriptor::view(handle) {
                        readable(list, u, &view);
                    }
                }
                made.push((slot, first * 32));
                continue;
            }
            let Some(first) = self.take_dynamic(host, std::ptr::from_ref(heap) as usize, n) else {
                // Without its fresh table the shader would read the title's
                // slots, which for constant buffer tables hold no constant
                // view: a texture or null descriptor read as a buffer gives
                // a wild address on AMD and the device is removed (#59).
                // The draw or dispatch is dropped instead.
                self.table_failed = true;
                continue;
            };
            self.fresh_tables.insert(key, first);
            // The whole range: a shader may index past the entries its
            // used-resource list names (descriptor arrays).
            for k in 0..n {
                let index = first + k;
                let used = entries.iter().find(|u| u.table_offset_dwords / 8 == k);
                match crate::descriptor::view(table + u64::from(k) * 32) {
                    Some(View::Constant(address, size)) => {
                        let Some(padded) = (address != 0 && size != 0)
                            .then(|| size.checked_next_multiple_of(256))
                            .flatten()
                        else {
                            host.make_null_constant(index);
                            continue;
                        };
                        let Some((gpu, to)) = list.scratch(u64::from(padded)) else {
                            host.make_null_constant(index);
                            continue;
                        };
                        list.defer_fill_padded(
                            to,
                            address as *const u8,
                            size as usize,
                            padded as usize,
                        );
                        host.constant_at(index, gpu, padded);
                    }
                    Some(view) => {
                        if let Some((src, len, align, mut desc)) =
                            crate::descriptor::host::unaligned_srv(&view)
                        {
                            if let Some((buf, at, to)) = list.scratch_aligned(len, align) {
                                list.defer_fill(to, src as *const u8, len as usize);
                                desc.Anonymous.Buffer.FirstElement = at / align;
                                host.srv_at(index, &buf, &desc);
                            } else {
                                host.make_null(index);
                            }
                        } else {
                            host.make_at(index, &view);
                            if let Some(u) = used {
                                readable(list, u, &view);
                            }
                        }
                    }
                    None => {
                        host.make_null(index);
                        if used.is_some() {
                            once!(slot, "a table entry without a view");
                        }
                    }
                }
            }
            made.push((slot, first * 32));
        }
        made
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&(resource, _, _)| crate::resource::host_resource(resource as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < 256 {
            frame.push(line);
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        describe(crate::descriptor::view(handle).as_ref())
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        #[cfg(feature = "diagnostics")]
        let snapped = self.snap(list, false);
        let rects = self.topology == RECTANGLES;
        let expanded = crate::primitive::ExpandedTopology::from_console(self.topology);
        let mut ran = self.prepare(list, false) && (!rects || self.rectangles(list, vertices, first));
        if ran {
            // No early return: the diagnostics below see every draw (fork), and a
            // topology that fails to expand (#690) counts as dropped.
            if let Some(kind) = expanded {
                match self.expand_non_indexed(list, kind, vertices, first) {
                    Some((count, base)) => {
                        if count > 0 {
                            #[cfg(feature = "diagnostics")]
                            list.note_op(|| {
                                self.op_text(format!("draw {kind:?} {count}x{instances}"), false)
                            });
                            // SAFETY: an open list with expanded scratch index buffer bound.
                            unsafe {
                                list.list
                                    .DrawIndexedInstanced(count, instances, 0, base, first_instance)
                            };
                            DRAWN.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    None => ran = false,
                }
            } else {
                // Rectangles were expanded into their own vertex buffers (their
                // count checked to fit by `rectangles`).
                let (count, from) = if rects {
                    (expanded_vertices(vertices).unwrap_or(0), 0)
                } else {
                    (vertices, first)
                };
                #[cfg(feature = "diagnostics")]
                list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
                // SAFETY: an open list with everything set.
                unsafe {
                    list.list
                        .DrawInstanced(count, instances, from, first_instance)
                };
                DRAWN.fetch_add(1, Ordering::Relaxed);
            }
        }
        #[cfg(feature = "diagnostics")]
        self.snap_after(list, snapped);
        #[cfg(feature = "diagnostics")]
        self.op_log("draw", false, ran);
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
            #[cfg(feature = "diagnostics")]
            self.note_dropped_writes();
        }
    }

    /// Binds a synthesized scratch index buffer expanding a non-indexed
    /// console-only topology draw into a host triangle or line list.
    fn expand_non_indexed(
        &self,
        list: &HostList,
        kind: crate::primitive::ExpandedTopology,
        vertices: u32,
        first: u32,
    ) -> Option<(u32, i32)> {
        let out_count = kind.max_output_indices(vertices);
        if out_count == 0 {
            return Some((0, 0));
        }
        let strip_cut = crate::pipeline::host_pipeline(self.pipeline as This)
            .map_or(D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED, |p| p.strip_cut);
        let use_u16 = strip_cut == D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFF;
        if use_u16 {
            if vertices > u32::from(u16::MAX) {
                once!(
                    vertices,
                    "non-indexed console topology exceeds 16-bit strip-cut index range"
                );
                return None;
            }
            let base = i32::try_from(first).ok()?;
            let bytes = u64::from(out_count).checked_mul(2)?;
            let size_bytes = u32::try_from(bytes).ok()?;
            let (gpu, to) = list.scratch(bytes)?;
            // SAFETY: `to` points to `out_count` writable `u16` elements in scratch upload memory.
            let dst = unsafe { std::slice::from_raw_parts_mut(to.cast::<u16>(), out_count as usize) };
            kind.expand_non_indexed_u16(vertices, 0, dst);
            let view = D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: size_bytes,
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R16_UINT,
            };
            // SAFETY: an open list; the view names live scratch upload memory.
            unsafe { list.list.IASetIndexBuffer(Some(&view)) };
            return Some((out_count, base));
        }
        let (start, base) = match i32::try_from(first) {
            Ok(base) => (0u32, base),
            Err(_) => {
                first.checked_add(vertices)?;
                (first, 0)
            }
        };
        let bytes = u64::from(out_count).checked_mul(4)?;
        let size_bytes = u32::try_from(bytes).ok()?;
        let (gpu, to) = list.scratch(bytes)?;
        // SAFETY: `to` points to `out_count` writable `u32` elements in scratch upload memory.
        let dst = unsafe { std::slice::from_raw_parts_mut(to.cast::<u32>(), out_count as usize) };
        kind.expand_non_indexed_u32(vertices, start, dst);
        let view = D3D12_INDEX_BUFFER_VIEW {
            BufferLocation: gpu,
            SizeInBytes: size_bytes,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
        };
        // SAFETY: an open list; the view names live scratch upload memory.
        unsafe { list.list.IASetIndexBuffer(Some(&view)) };
        Some((out_count, base))
    }

    /// Binds a submission-filled scratch index buffer expanding an indexed
    /// console-only topology draw into a host triangle or line list, preserving
    /// index format (`R16_UINT`/`R32_UINT`) and strip-cut semantics.
    fn expand_indexed(
        &self,
        list: &HostList,
        kind: crate::primitive::ExpandedTopology,
        indices: u32,
        first: u32,
        base: i32,
    ) -> Option<u32> {
        const R32_UINT: u32 = 42;
        const R16_UINT: u32 = 57;
        let v = self.index;
        let is_u16 = match v.format {
            R16_UINT => true,
            R32_UINT => false,
            _ => {
                once!(format = v.format, "unsupported index format for console topology");
                return None;
            }
        };
        if v.address == 0 || v.size == 0 {
            return None;
        }
        let elem_bytes: u64 = if is_u16 { 2 } else { 4 };
        let avail = (u64::from(v.size) / elem_bytes).saturating_sub(u64::from(first));
        let count = u64::from(indices).min(avail) as u32;
        let max_out = kind.max_output_indices(count);
        if max_out == 0 {
            return Some(0);
        }
        let src_addr = v.address.checked_add(u64::from(first).checked_mul(elem_bytes)?)?;
        let src_bytes = usize::try_from(u64::from(count).checked_mul(elem_bytes)?).ok()?;
        let out_bytes = u64::from(max_out).checked_mul(elem_bytes)?;
        let out_bytes_u32 = u32::try_from(out_bytes).ok()?;
        let (gpu, to) = list.scratch(out_bytes)?;
        let strip_cut = crate::pipeline::host_pipeline(self.pipeline as This)
            .map_or(D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED, |p| p.strip_cut);
        let to_addr = to as usize;
        let fallback_pad = (-i64::from(base)).max(0) as u32;
        if is_u16 {
            let cut = (strip_cut == D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFF).then_some(u16::MAX);
            let pad = fallback_pad.min(u32::from(u16::MAX)) as u16;
            list.defer_host(move || {
                let mut src = vec![0u16; count as usize];
                crate::host::copy_mapped(
                    src.as_mut_ptr().cast::<u8>(),
                    src_addr as *const u8,
                    src_bytes,
                    false,
                );
                // SAFETY: `to_addr` points to `max_out` writable `u16` slots owned by this list.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(to_addr as *mut u16, max_out as usize)
                };
                kind.expand_indexed_u16(&src, cut, pad, dst);
            });
        } else {
            let cut =
                (strip_cut == D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFFFFFF).then_some(u32::MAX);
            list.defer_host(move || {
                let mut src = vec![0u32; count as usize];
                crate::host::copy_mapped(
                    src.as_mut_ptr().cast::<u8>(),
                    src_addr as *const u8,
                    src_bytes,
                    false,
                );
                // SAFETY: `to_addr` points to `max_out` writable `u32` slots owned by this list.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(to_addr as *mut u32, max_out as usize)
                };
                kind.expand_indexed_u32(&src, cut, fallback_pad, dst);
            });
        }
        let view = D3D12_INDEX_BUFFER_VIEW {
            BufferLocation: gpu,
            SizeInBytes: out_bytes_u32,
            Format: DXGI_FORMAT(v.format as i32),
        };
        // SAFETY: an open list; the view names live scratch upload memory.
        unsafe { list.list.IASetIndexBuffer(Some(&view)) };
        Some(max_out)
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&self, list: &HostList, count: u32, first: u32) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        // The draw runs `count / 3 * 6` vertices, a count the host takes in
        // 32 bits.
        if expanded_vertices(count).is_none() {
            once!(count, "too many rectangle vertices");
            return false;
        }
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let source = rect_source(first, count, v.stride, v.size)
                .filter(|_| v.address != 0)
                .map(|offset| v.address + offset)
                .filter(|&from| crate::shadow::find(from, rects * 3 * stride).is_some());
            let Some(from) = source else {
                once!(slot, "rectangle vertices outside their buffer");
                return false;
            };
            // The expanded vertices' view takes its size in 32 bits.
            let Ok(span) = u32::try_from(rects * 6 * stride) else {
                once!(slot, "rectangle vertices too many to expand");
                return false;
            };
            let Some((gpu, to)) = list.scratch(u64::from(span)) else {
                return false;
            };
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            list.defer_host(move || {
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded) and the scratch memory is the list's.
                let (src, dst) = unsafe {
                    (
                        std::slice::from_raw_parts(from as *const u8, n * 3 * stride),
                        std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride),
                    )
                };
                crate::primitive::expand_rects(src, dst, stride, &elements);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: span,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.IASetVertexBuffers(slot, Some(&[view])) };
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        #[cfg(feature = "diagnostics")]
        let snapped = self.snap(list, false);
        if self.topology == RECTANGLES {
            once!("indexed rectangles not drawn");
        }
        let expanded = crate::primitive::ExpandedTopology::from_console(self.topology);
        let mut ran = self.topology != RECTANGLES && self.prepare(list, expanded.is_none());
        if ran {
            // No early return: the diagnostics below see every draw (fork), and a
            // topology that fails to expand (#690) counts as dropped.
            if let Some(kind) = expanded {
                match self.expand_indexed(list, kind, indices, first, base) {
                    Some(count) => {
                        if count > 0 {
                            #[cfg(feature = "diagnostics")]
                            list.note_op(|| {
                                self.op_text(format!("indexed {kind:?} {count}x{instances}"), false)
                            });
                            // SAFETY: an open list with expanded scratch index buffer bound.
                            unsafe {
                                list.list
                                    .DrawIndexedInstanced(count, instances, 0, base, first_instance)
                            };
                            DRAWN.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    None => ran = false,
                }
            } else {
                #[cfg(feature = "diagnostics")]
                list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
                // SAFETY: an open list with everything set.
                unsafe {
                    list.list
                        .DrawIndexedInstanced(indices, instances, first, base, first_instance)
                };
                DRAWN.fetch_add(1, Ordering::Relaxed);
            }
        }
        #[cfg(feature = "diagnostics")]
        self.snap_after(list, snapped);
        #[cfg(feature = "diagnostics")]
        self.op_log("indexed", false, ran);
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
            #[cfg(feature = "diagnostics")]
            self.note_dropped_writes();
        }
    }
}

impl State {
    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        shape: (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        #[cfg(feature = "diagnostics")]
        let snapped = self.snap(list, shape.0 == 2);
        let ran = self.execute_indirect_run(list, shape, arguments, count);
        #[cfg(feature = "diagnostics")]
        self.snap_after(list, snapped);
        #[cfg(feature = "diagnostics")]
        self.op_log(&format!("indirect kind {} max {}", shape.0, shape.2), shape.0 == 2, ran);
        ran
    }

    fn execute_indirect_run(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        // Skip before the argument clamp can mutate the indirect buffer.
        #[cfg(windows)]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_drop(self.pipeline as This);
                self.note_dropped_writes();
            }
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        // A call with no host pipeline cannot run, and that is the common
        // case while the world builds its pipelines: #400 measures 1 400-1 750
        // indirect calls a frame dropped this way. Drop it here, before the
        // argument refresh and the clamp dispatch, which would otherwise copy
        // the arguments and dispatch a compute shader for records nothing
        // reads. Same order as the `is_skipped` check above, for the same
        // reason.
        if crate::pipeline::host_pipeline(self.pipeline as This).is_none() {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            why("no host pipeline");
            return false;
        }
        // #583: no records run nothing; the length never wraps.
        if max == 0 {
            return true;
        }
        let Some(len) = u64::from(stride).checked_mul(u64::from(max)) else {
            why("arguments overflow");
            return false;
        };
        if len == 0 {
            why("zero stride");
            return false;
        }
        let Some(args) = crate::shadow::find(arguments, len) else {
            why("arguments outside title buffers");
            return false;
        };
        let counter = match count {
            Some(at) => match crate::shadow::find(at, 4) {
                Some(s) => Some((s, at)),
                None => {
                    why("count outside title buffers");
                    return false;
                }
            },
            None => None,
        };
        if kind == INDEXED && self.topology == RECTANGLES {
            once!("indirect indexed rectangles not drawn");
            why("indexed rectangles not supported");
            return false;
        }
        if kind == DRAW && self.topology == RECTANGLES {
            let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
                #[cfg(feature = "diagnostics")]
                crate::pipeline::note_drop(self.pipeline as This);
                return false;
            };
            if p.compute || p.mesh {
                why(&format!(
                    "pipeline mismatch (compute {}, mesh {}, topology {})",
                    p.compute, p.mesh, self.topology
                ));
                return false;
            }
            let Some(signature) = host_signature(DRAW, 16) else {
                why("no host signature");
                return false;
            };
            if max == 0 {
                DRAWN.fetch_add(1, Ordering::Relaxed);
                return true;
            }
            let prepared = match crate::rectangles::expand(
                list,
                p,
                &self.vertex,
                (&args, arguments, stride, max),
                counter.as_ref().map(|(s, at)| (s, *at)),
            ) {
                Ok(p) => p,
                Err(reason) => {
                    why(reason);
                    return false;
                }
            };
            // The count, copied before binding the draw may move its title
            // buffer to unordered access (see `HostList::indirect_copy`).
            let count = match &counter {
                Some((s, at)) => {
                    list.transition_buffer(s, 0x200);
                    match list.indirect_copy(&s.buffer, s.offset(*at), 4) {
                        Some(copy) => Some(copy),
                        None => {
                            why("indirect rectangle count not copied");
                            return false;
                        }
                    }
                }
                None => None,
            };
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
            if !self.prepare(list, false) {
                why("prepare failed for indirect rectangles");
                return false;
            }
            prepared.before_draw(list);
            #[cfg(feature = "diagnostics")]
            list.note_op(|| {
                self.op_text(
                    format!("indirect rect draw max {max} at {arguments:#x}"),
                    false,
                )
            });
            // SAFETY: an open list with everything set; `prepared.args_buf` is
            // list-owned, `counter` is kept alive by refresh, signature cached.
            unsafe {
                list.list.ExecuteIndirect(
                    &signature,
                    max,
                    &prepared.args_buf,
                    0,
                    count.as_ref().map(|(b, _)| b),
                    count.as_ref().map_or(0, |&(_, at)| at),
                )
            };
            prepared.after_draw(list);
            DRAWN.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        let Some(signature) = matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
            .then(|| host_signature(kind, stride))
            .flatten()
        else {
            why("no host signature");
            return false;
        };
        args.refresh(list, arguments, len);
        if let Some((s, at)) = &counter {
            s.refresh(list, *at, 4);
            list.transition_buffer(s, 0x200);
        }
        // Bounded first: the clamp binds a compute pipeline of its own.
        if !crate::indirect::bound(list, &args, args.gpu(arguments), (kind, stride, max)) {
            why("not bounded (no clamp, or arguments not 4-byte aligned)");
            return false;
        }
        // The clamped arguments (and count), copied while the title buffer
        // can still be read: binding the draw may move that buffer to
        // unordered access for its own shaders (see `HostList::indirect_copy`).
        let Some((arg_buffer, arg_offset)) = list.indirect_copy(&args.buffer, args.offset(arguments), len)
        else {
            why("indirect arguments not copied");
            return false;
        };
        let count = match &counter {
            Some((s, at)) => match list.indirect_copy(&s.buffer, s.offset(*at), 4) {
                Some(copy) => Some(copy),
                None => {
                    why("indirect count not copied");
                    return false;
                }
            },
            None => None,
        };
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
        let ran = match kind {
            DRAW | INDEXED => self.prepare(list, kind == INDEXED),
            MESH => self.prepare_for(list, false, true),
            DISPATCH => match crate::pipeline::host_pipeline(self.pipeline as This) {
                Some(p) if p.compute => self.bind(list, p, true),
                _ => false,
            },
            _ => false,
        };
        if !ran {
            crate::indirect::done(list, &args);
            #[cfg(feature = "diagnostics")]
            match crate::pipeline::host_pipeline(self.pipeline as This) {
                None => {
                    crate::pipeline::note_drop(self.pipeline as This);
                    self.note_dropped_writes();
                }
                Some(p) => why(&format!(
                    "prepare failed (compute {}, mesh {})",
                    p.compute, p.mesh
                )),
            }
            return false;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            self.op_text(
                format!("indirect kind {kind} max {max} at {arguments:#x}"),
                kind == DISPATCH,
            )
        });
        // SAFETY: an open list with everything set; the buffers are host
        // copies the list keeps alive (refresh), the signature is cached.
        unsafe {
            list.list.ExecuteIndirect(
                &signature,
                max,
                &arg_buffer,
                arg_offset,
                count.as_ref().map(|(b, _)| b),
                count.as_ref().map_or(0, |&(_, at)| at),
            )
        };
        crate::indirect::done(list, &args);
        if kind == DISPATCH {
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
        } else {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        true
    }
}

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once.
fn host_signature(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    static MADE: std::sync::Mutex<Vec<((u32, u32), ID3D12CommandSignature)>> =
        std::sync::Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
        return Some(s.clone());
    }
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &argument,
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of one argument; no root arguments.
    let result = unsafe {
        crate::host::host()?.device.CreateCommandSignature(
            &desc,
            None::<&ID3D12RootSignature>,
            &mut signature,
        )
    };
    if let Err(e) = result {
        once!(error = %e, kind, stride, "host command signature refused");
        return None;
    }
    let signature = signature?;
    made.push(((kind, stride), signature.clone()));
    Some(signature)
}

/// Gets what a shader reads or writes through a view ready: buffer data
/// copied, textures moved to the state they need.
fn readable(list: &HostList, u: &UsedResource, view: &View) {
    #[cfg(feature = "diagnostics")]
    if u.kind == ResourceType::Uav {
        crate::producers::live_write(view);
    } else {
        crate::producers::read(view);
    }
    const SHADER_RESOURCE: u32 = 0x40 | 0x80;
    const UNORDERED_ACCESS: u32 = 0x8;
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    if let Some((address, len)) = crate::descriptor::host::buffer_range(view)
        && len > 0
        && let Some(shadow) = crate::shadow::find(address, len)
    {
        shadow.refresh(list, address, len);
        if u.kind == ResourceType::Uav {
            shadow.gpu_writes(list, address, len);
            list.transition_buffer(&shadow, UNORDERED_ACCESS);
        } else if u.kind == ResourceType::Cbv {
            list.transition_buffer(&shadow, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER.0 as u32);
        } else if u.kind == ResourceType::Srv {
            list.transition_buffer(&shadow, SHADER_RESOURCE);
        }
    }
    match (view, u.kind) {
        (View::Shader(resource, desc), ResourceType::Srv) => {
            let Some(t) = crate::resource::host_resource(*resource as This) else {
                return;
            };
            if crate::texture::title_written(t) {
                crate::texture::upload(list, *resource as This, t);
            }
            let mips = desc.as_ref().and_then(|d| crate::descriptor::host::srv_mips(t, d));
            crate::list::ensure_mips(list, *resource as This, SHADER_RESOURCE, mips);
            #[cfg(feature = "diagnostics")]
            {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                if d.Flags.0 & 7 == 0 {
                    tracing::debug!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            crate::list::ensure_state(list, *resource as This, UNORDERED_ACCESS);
        }
        _ => {}
    }
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_resource(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!(
                "{}x{} f{} flags {:#x}",
                d.Width, d.Height, d.Format.0, d.Flags.0
            )
        })
    };
    match view {
        None => "no view".into(),
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        // A buffer has no host texture: its title range, as for a shader view.
        Some(v @ View::Unordered(r, ..)) => texture(*r as This).map_or_else(
            || format!("uav buffer {:?}", crate::descriptor::host::buffer_range(v)),
            |t| format!("uav {t}"),
        ),
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16 && crate::texture::committed(*address as *const u8, 16) =>
        {
            // SAFETY: 16 committed bytes of title memory.
            let v = unsafe { (*address as *const [f32; 4]).read_unaligned() };
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// Emits a global UAV barrier on the host list.
///
/// A dropped compute dispatch skips `bind()`, so no `ensure_state` calls are
/// made for the UAVs it would have written. Without an explicit barrier the
/// next dispatch that reads those UAVs may see them in a stale resource state,
/// causing the GPU to fault with DXGI_ERROR_DEVICE_REMOVED (0x887A0006).
/// Emitting a null-resource UAV barrier forces all prior UAV writes (if any)
/// to complete and resets the hazard tracker before the next dispatch runs.
#[cfg(windows)]
fn uav_barrier(list: &HostList) {
    use windows::Win32::Graphics::Direct3D12::*;
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    };
    // SAFETY: an open list; the barrier names no specific resource (global
    // UAV barrier), so no lifetime concern.
    unsafe { list.list.ResourceBarrier(&[barrier]) };
}

/// Console rectangle list topology (expanded on vertex inputs in [`crate::primitive`]).
const RECTANGLES: u32 = 17;

/// The host vertices `vertices` rectangle-list vertices become (six per
/// rectangle), if the count fits in 32 bits.
fn expanded_vertices(vertices: u32) -> Option<u32> {
    (vertices / 3).checked_mul(6)
}

/// The byte offset of vertex `first` in a buffer of `size` bytes holding
/// `stride`-byte vertices, if vertices `first..first + count` all lie in
/// it. Computed wide: `first + count` and the byte offsets overflow 32
/// bits with the values a title may pass.
fn rect_source(first: u32, count: u32, stride: u32, size: u32) -> Option<u64> {
    let stride = u64::from(stride);
    let end = (u64::from(first) + u64::from(count)).checked_mul(stride)?;
    (stride != 0 && end <= u64::from(size)).then(|| u64::from(first) * stride)
}

#[cfg(test)]
mod tests {
    use super::{expanded_vertices, rect_source};

    #[test]
    fn rectangle_vertices_inside_their_buffer() {
        assert_eq!(rect_source(0, 3, 16, 48), Some(0));
        assert_eq!(rect_source(3, 3, 16, 96), Some(48));
        assert_eq!(rect_source(3, 3, 16, 95), None);
        assert_eq!(rect_source(0, 3, 0, 48), None);
    }

    /// `first + count` past 32 bits wrapped to a small count before, which
    /// passed the bounds check and read far outside the buffer.
    #[test]
    fn rectangle_bounds_do_not_wrap() {
        assert_eq!(rect_source(u32::MAX, 3, 16, u32::MAX), None);
        assert_eq!(rect_source(u32::MAX - 1, 3, 1, u32::MAX), None);
        assert_eq!(rect_source(u32::MAX, u32::MAX, u32::MAX, u32::MAX), None);
    }

    #[test]
    fn expanded_counts_fit_32_bits() {
        assert_eq!(expanded_vertices(3), Some(6));
        assert_eq!(expanded_vertices(7), Some(12));
        assert_eq!(expanded_vertices(u32::MAX / 6 * 3), Some(u32::MAX / 6 * 6));
        assert_eq!(expanded_vertices(u32::MAX), None);
    }
}

/// Fixed-function state, straight onto the host list.
pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetViewports(viewports) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetScissorRects(rects) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    // SAFETY: an open list.
    unsafe { list.list.OMSetBlendFactor(factor) };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    // SAFETY: an open list.
    unsafe { list.list.OMSetStencilRef(reference) };
}

#[cfg(all(test, feature = "diagnostics"))]
mod diag_tests {
    use super::*;

    #[test]
    fn typed_null_rtv_keeps_the_next_color_slot() {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::{D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, ID3DBlob};
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC,
        };
        use windows::core::s;

        struct Texture(This);

        impl Drop for Texture {
            fn drop(&mut self) {
                let release = crate::object::slot::<extern "system" fn(This) -> u32>(self.0, 0x10);
                release(self.0);
            }
        }

        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let device = &host.device;
        let list = host.new_list().expect("host command list");
        let l = &list.list;
        let format = DXGI_FORMAT_R8G8B8A8_UNORM;
        let source = r#"
            [RootSignature("RootFlags(ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT)")]
            float4 vs(uint id : SV_VertexID) : SV_Position {
                return float4(id == 2 ? 3 : -1, id == 1 ? -3 : 1, 0, 1);
            }
            struct Colors { float4 red : SV_Target0; float4 green : SV_Target1; };
            Colors ps() {
                Colors c;
                c.red = float4(1, 0, 0, 1);
                c.green = float4(0, 1, 0, 1);
                return c;
            }
        "#;
        let compile = |entry, target| {
            let mut code = None;
            // SAFETY: source and shader names are live, and code is our output pointer.
            unsafe {
                D3DCompile(
                    source.as_ptr().cast(),
                    source.len(),
                    s!("rtv-slot-test"),
                    None,
                    None,
                    entry,
                    target,
                    0,
                    0,
                    &mut code,
                    None,
                )
                .expect("compile fixture shader");
            }
            code.expect("fixture bytecode")
        };
        let vs = compile(s!("vs"), s!("vs_5_1"));
        let ps = compile(s!("ps"), s!("ps_5_1"));
        // SAFETY: compiled fixture shaders and their embedded root signature are live.
        let (root, pso): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            let bytecode = |blob: &ID3DBlob| D3D12_SHADER_BYTECODE {
                pShaderBytecode: blob.GetBufferPointer(),
                BytecodeLength: blob.GetBufferSize(),
            };
            let code = bytecode(&vs);
            let root = device
                .CreateRootSignature(
                    0,
                    std::slice::from_raw_parts(code.pShaderBytecode.cast(), code.BytecodeLength),
                )
                .expect("graphics root signature");
            let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: code,
                PS: bytecode(&ps),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 2,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            // D3D12 requires UNKNOWN in the PSO slot that binds a null RTV.
            desc.RTVFormats[1] = format;
            desc.BlendState.RenderTarget[0].RenderTargetWriteMask =
                D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
            let pso = device
                .CreateGraphicsPipelineState(&desc)
                .expect("graphics pipeline");
            (root, pso)
        };

        const SIDE: u32 = 4;
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(SIDE),
            Height: SIDE,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let mut target = std::ptr::null();
        let null = std::ptr::null();
        let iid = ID3D12Resource::IID;
        assert_eq!(
            crate::resource::create_committed(
                null,
                (&raw const heap).cast(),
                0,
                (&raw const desc).cast(),
                D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32,
                null.cast(),
                (&raw const iid).cast(),
                &mut target,
            ),
            crate::object::S_OK
        );
        let _target = Texture(target);
        let color = crate::resource::host_resource(target).expect("color target");
        let mut slots = [[0u64; 16]; 2];
        let handles = slots.each_mut().map(|slot| slot.as_mut_ptr() as u64);
        let null_desc = [
            format.0 as u32,
            D3D12_RTV_DIMENSION_TEXTURE2D.0 as u32,
            0,
            0,
            0,
            0,
        ];
        crate::descriptor::create_rtv(null, null, &null_desc, handles[0]);
        crate::descriptor::create_rtv(null, target, null.cast(), handles[1]);
        crate::list::ensure_state(&list, target, D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32);
        // SAFETY: open list, live target and graphics pipeline.
        unsafe {
            l.ClearRenderTargetView(host.rtv(Some(color), None), &[0.0, 0.0, 1.0, 1.0], None);
            l.SetGraphicsRootSignature(&root);
            l.SetPipelineState(&pso);
            l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        }
        viewports(
            &list,
            &[D3D12_VIEWPORT {
                Width: SIDE as f32,
                Height: SIDE as f32,
                MaxDepth: 1.0,
                ..Default::default()
            }],
        );
        scissors(
            &list,
            &[RECT {
                right: SIDE as i32,
                bottom: SIDE as i32,
                ..Default::default()
            }],
        );
        State::default().set_targets(&list, &handles, 0);
        // SAFETY: complete graphics state on the open list.
        unsafe { l.DrawInstanced(3, 1, 0, 0) };

        crate::list::ensure_state(&list, target, D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32);
        let (readback, footprint) =
            crate::capture::read_back(device, l, color).expect("color readback");
        list.close();
        host.execute(&[&list]);
        let mut mapped = std::ptr::null_mut();
        let mut pixels = Vec::new();
        // SAFETY: execution has completed and all pixels lie in the mapped footprint.
        unsafe {
            readback
                .Map(0, None, Some(&mut mapped))
                .expect("map readback");
            for y in 0..SIDE {
                for x in 0..SIDE {
                    let at = footprint.Offset as usize
                        + (y * footprint.Footprint.RowPitch + x * 4) as usize;
                    pixels.push(mapped.cast::<u8>().add(at).cast::<[u8; 4]>().read());
                }
            }
            readback.Unmap(0, None);
        }
        assert_eq!(pixels, [[0, 255, 0, 255]; (SIDE * SIDE) as usize]);
    }
}

#[cfg(test)]
mod tests_pr688 {
    use super::*;
    use crate::descriptor::host::HostHeap;

    /// The dynamic slots of an empty heap (and the heap left empty).
    fn capacity(heap: &HostHeap) -> u32 {
        let mut n = 0;
        while heap.dynamic(1).is_some() {
            n += 1;
        }
        heap.release(heap.count(), n);
        n
    }

    /// A heap with no room takes back the slots of a list that already ran,
    /// not of one that has not, and the list that lost them is refused.
    #[test]
    fn a_full_heap_takes_back_the_slots_of_a_list_that_ran() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let key = 0x2000_0001;
        let total = capacity(&heap);
        let chunk = 1000;
        let mut ran = State::default();
        let mut taken = 0;
        while ran.take_dynamic(&heap, key, chunk).is_some() {
            taken += chunk;
        }
        assert!(taken >= total - chunk, "the list filled the heap");
        // Nothing has run yet: nothing is given back and the draw is dropped.
        let mut other = State::default();
        assert_eq!(other.take_dynamic(&heap, key, chunk), None);
        assert!(!ran.lease().is_lost());
        // The list ran: its slots serve the next list, once.
        assert!(ran.lease().start());
        ran.lease().finish();
        assert!(other.take_dynamic(&heap, key, chunk).is_some());
        assert!(ran.lease().is_lost());
        assert!(
            !ran.lease().start(),
            "a list that lost its slots must not run"
        );
        // Everything of the first list is free again except what the other
        // list now holds, and nothing was given back twice.
        assert!(ran.lease().take().is_empty());
        assert_eq!(capacity_left(&heap), total - chunk);
        // Another request finds no finished list left and is dropped.
        let mut third = State::default();
        assert_eq!(third.take_dynamic(&heap, key, total), None);
    }

    /// Free slots of the heap now (taken and released again).
    fn capacity_left(heap: &HostHeap) -> u32 {
        capacity(heap)
    }

    /// A list that is running when another needs room keeps its slots; a
    /// list reset by the title gives back its own and is not taken twice.
    #[test]
    fn a_running_or_reset_list_is_not_taken_back() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let key = 0x2000_0002;
        let total = capacity(&heap);
        let mut running = State::default();
        let first = running.take_dynamic(&heap, key, total).unwrap();
        assert_eq!(first, heap.count());
        running.lease().finish();
        // Submitted again: it is running and cannot be taken back.
        assert!(running.lease().start());
        let mut other = State::default();
        assert_eq!(other.take_dynamic(&heap, key, 1), None);
        assert!(!running.lease().is_lost());
        // It ran: now it can, whole.
        running.lease().finish();
        assert_eq!(other.take_dynamic(&heap, key, 1), Some(heap.count()));
        assert!(running.lease().is_lost());
        // A lease reset by the title (its slots taken, as `Drop` does) is
        // skipped: nothing is held, so nothing is taken back.
        let mut reset = State::default();
        assert!(reset.take_dynamic(&heap, key, 1).is_some());
        reset.lease().finish();
        assert_eq!(reset.lease().take().len(), 1);
        let mut last = State::default();
        assert_eq!(last.take_dynamic(&heap, key, total), None);
        assert!(!reset.lease().is_lost());
    }
}

#[cfg(test)]
mod tests_pr644 {
    use super::*;
    use crate::pipeline::host::{
        Stage, fit_root_signature, root_signature, root_signature_cost, test_shader,
    };
    use victory_shader::emit::{HostShader, ROOT_CBV_SPACE, USER_DATA_SPACE, UserData};
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    use windows::core::s;

    #[test]
    fn spilled_user_data_cbv_executes_distinct_dispatches_on_host() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let _ = host.log_messages();

        let hlsl = r#"
            cbuffer UserData : register(b0, space0) { uint4 data[18]; };
            RWByteAddressBuffer out_buf : register(u0, space1);
            [numthreads(1, 1, 1)]
            void main() {
                uint dst = data[0].x;
                out_buf.Store(dst, data[7].w);
                out_buf.Store(dst + 4, data[17].w);
            }
        "#;
        let mut code: Option<ID3DBlob> = None;
        let mut errors: Option<ID3DBlob> = None;
        // SAFETY: `hlsl` and entry/target literals live for the call; output pointers are valid.
        let compiled = unsafe {
            D3DCompile(
                hlsl.as_ptr().cast(),
                hlsl.len(),
                s!("spilled_user_data_test"),
                None,
                None,
                s!("main"),
                s!("cs_5_1"),
                0,
                0,
                &mut code,
                Some(&mut errors),
            )
        };
        if let Err(e) = compiled {
            let msg = errors.map_or_else(String::new, |err| {
                // SAFETY: `err` is a live `ID3DBlob` returned by `D3DCompile`.
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        err.GetBufferPointer().cast::<u8>(),
                        err.GetBufferSize(),
                    )
                };
                String::from_utf8_lossy(bytes).into_owned()
            });
            panic!("D3DCompile failed: {e}: {msg}");
        }
        let code = code.expect("compiled shader blob");
        // SAFETY: `code` is a live `ID3DBlob` returned by `D3DCompile`.
        let dxil = unsafe {
            std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize())
                .to_vec()
        };

        let host_shader = HostShader {
            stride_table: false,
            bvh_window: false,
            stage: victory_shader::HwStage::Cs,
            dxil: dxil.clone(),
            user_data: vec![
                UserData {
                    index: 0,
                    slot: 0,
                    root: RootType::Constants,
                    dword: 0,
                },
                UserData {
                    index: 31,
                    slot: 0,
                    root: RootType::Constants,
                    dword: 31,
                },
                UserData {
                    index: 71,
                    slot: 0,
                    root: RootType::Constants,
                    dword: 71,
                },
            ],
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
        };
        assert_eq!(host_shader.user_data_dwords(), 72);

        let mut params = vec![
            D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: USER_DATA_SPACE,
                        Num32BitValues: 72,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                        ShaderRegister: 0,
                        RegisterSpace: ROOT_CBV_SPACE,
                        Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let mut stages = vec![Stage {
            stride_table: None,
            bvh_window: None,
            shader: test_shader("compute", host_shader),
            user_data: Some(UserDataBind::Constants {
                param: 0,
                dwords: 72,
            }),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
        }];

        assert!(root_signature(&host.device, &params, &[], true).is_err());
        let _ = host.log_messages();

        fit_root_signature(&mut params, &mut stages);
        assert_eq!(
            stages[0].user_data,
            Some(UserDataBind::Cbv {
                param: 0,
                dwords: 72
            })
        );
        assert_eq!(root_signature_cost(&params), 4);

        let (root, _) =
            root_signature(&host.device, &params, &[], true).expect("fitted root signature");
        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer the description never releases.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: dxil.as_ptr().cast(),
                BytecodeLength: dxil.len(),
            },
            ..Default::default()
        };
        // SAFETY: `pso_desc` points to live `root` and `dxil`.
        let pso =
            unsafe { host.device.CreateComputePipelineState(&pso_desc) }.expect("compute pipeline");

        let pipeline = HostPipeline {
            compute: true,
            mesh: false,
            pso,
            root,
            stages,
            slots: 0,
            inputs: Vec::new(),
            name: "spilled-user-data-test".to_owned(),
            strip_cut: windows::Win32::Graphics::Direct3D12::D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            depth_bounds: None,
        };

        let (out_buf, out_ptr) = host.shared_buffer(256).expect("shared buffer");
        // SAFETY: `out_ptr` is mapped for 256 bytes and not yet read by the GPU.
        unsafe { std::ptr::write_bytes(out_ptr, 0, 256) };
        // SAFETY: `out_buf` is a live buffer resource.
        let out_gpu = unsafe { out_buf.GetGPUVirtualAddress() };

        let list = host.new_list().expect("host list");
        // SAFETY: creating minimal shader-visible heaps required by root signatures
        // with `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED | SAMPLER_HEAP_DIRECTLY_INDEXED`.
        let (view_heap, sampler_heap) = unsafe {
            let views: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    ..Default::default()
                })
                .expect("view heap");
            let samplers: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    ..Default::default()
                })
                .expect("sampler heap");
            list.list
                .SetDescriptorHeaps(&[Some(views.clone()), Some(samplers.clone())]);
            (views, samplers)
        };
        let mut state = State::default();

        let make_vals = |dst: u32, d31: u32, d71: u32| {
            let mut v = vec![0u32; 72];
            v[0] = dst;
            v[31] = d31;
            v[71] = d71;
            v
        };

        // Dispatch 1: initial bind.
        let vals1 = make_vals(0, 0x1122_3344, 0xCAFE_BABE);
        state.set_constants(true, 0, &vals1, 0);
        assert!(state.bind(&list, &pipeline, true));
        // SAFETY: `list.list` is open and `out_gpu` is a live UAV buffer.
        unsafe {
            list.list.SetComputeRootUnorderedAccessView(1, out_gpu);
            list.list.Dispatch(1, 1, 1);
        }

        // Dispatch 2: dirty user-data values on the same pipeline.
        let vals2 = make_vals(8, 0x5566_7788, 0xDEAD_BEEF);
        state.set_constants(true, 0, &vals2, 0);
        assert!(state.bind(&list, &pipeline, true));
        // SAFETY: `list.list` is open and `out_gpu` is a live UAV buffer.
        unsafe {
            list.list.SetComputeRootUnorderedAccessView(1, out_gpu);
            list.list.Dispatch(1, 1, 1);
        }

        // Dispatch 3: rebind after pipeline/root switch.
        state.host_roots = [0; 2];
        state.host_pipeline = 0;
        let vals3 = make_vals(16, 0x99AA_BBCC, 0xFEED_FACE);
        state.set_constants(true, 0, &vals3, 0);
        assert!(state.bind(&list, &pipeline, true));
        // SAFETY: `list.list` is open and `out_gpu` is a live UAV buffer.
        unsafe {
            list.list.SetComputeRootUnorderedAccessView(1, out_gpu);
            list.list.Dispatch(1, 1, 1);
        }

        list.close();

        // Execute on a dedicated direct queue so `Host::execute` does not drain
        // `host.log_messages()` before our assertion.
        // SAFETY: plain D3D12 queue/fence/event setup and synchronous wait.
        unsafe {
            let queue: ID3D12CommandQueue = host
                .device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .expect("command queue");
            let fence: ID3D12Fence = host
                .device
                .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                .expect("fence");
            let event = CreateEventW(None, false, false, None).expect("event");
            let cmd_list: ID3D12CommandList = list.list.cast().expect("command list");
            queue.ExecuteCommandLists(&[Some(cmd_list)]);
            queue.Signal(&fence, 1).expect("signal");
            fence.SetEventOnCompletion(1, event).expect("set event");
            WaitForSingleObject(event, INFINITE);
            windows_sys::Win32::Foundation::CloseHandle(event.0);
        }

        assert_eq!(
            host.log_messages(),
            None,
            "D3D12 debug layer reported an error"
        );

        // SAFETY: the GPU fence has completed and `out_ptr` is 256 bytes of
        // mapped write-back memory.
        let readback = unsafe { std::slice::from_raw_parts(out_ptr.cast::<u32>(), 6) };
        assert_eq!(
            readback,
            &[
                0x1122_3344,
                0xCAFE_BABE,
                0x5566_7788,
                0xDEAD_BEEF,
                0x99AA_BBCC,
                0xFEED_FACE,
            ]
        );
        drop((view_heap, sampler_heap));
    }
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    if let Ok(list1) = list.list.cast::<ID3D12GraphicsCommandList1>() {
        // SAFETY: an open list.
        unsafe { list1.OMSetDepthBounds(min, max) };
    }
}

#[cfg(all(test, feature = "diagnostics"))]
mod tests_pr1233 {
    use super::*;
    use victory_shader::emit::UserData;

    #[test]
    fn breadcrumbs_distinguish_constants_rebuilt_tables_and_missing_tables() {
        let mut state = State::default();
        state.set_table(false, 1, 0x1000);
        let bound = BoundUserData {
            values: vec![0x1234, 0x8000, 0],
            rebuilt_tables: vec![(1, 0x8000)],
        };
        let mut text = String::new();
        for (index, root) in [
            (0, RootType::Constants),
            (1, RootType::Table),
            (2, RootType::Table),
        ] {
            let data = UserData {
                index,
                slot: index as u8,
                root,
                dword: 0,
            };
            state.note_user_data(&mut text, false, &data, &bound);
        }
        assert_eq!(
            text,
            " u0=0x1234 u1=0x8000 [rebuilt view table base 1024] u2=0x0 [unbound table]"
        );
    }
}

#[cfg(test)]
mod tests_pr1444 {
    use super::*;

    #[test]
    fn sync_heaps_detects_new_host_heap_at_same_title_address() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let list = host.new_list().expect("open host list");
        let make_heap = || -> ID3D12DescriptorHeap {
            let desc = D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 4,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            };
            // SAFETY: valid descriptor heap description on a live device.
            unsafe { host.device.CreateDescriptorHeap(&desc) }.expect("descriptor heap")
        };

        let heap1 = make_heap();
        let heap2 = make_heap();
        assert_ne!(heap1.as_raw(), heap2.as_raw());

        let mut state = State::default();
        // Same title heap pointer recorded across both bindings (simulating ABA reuse).
        state.heaps = [0x1000, 0];
        state.host_roots = [0xAAAA, 0xBBBB];

        assert!(state.sync_heaps(&list, [Some(heap1.clone()), None]));
        assert_eq!(state.host_heaps, [heap1.as_raw() as usize, 0]);
        assert_eq!(state.host_roots, [0, 0]);

        // Re-binding the exact same host heap is a no-op and preserves bound roots.
        state.host_roots = [0x1111, 0x2222];
        assert!(!state.sync_heaps(&list, [Some(heap1.clone()), None]));
        assert_eq!(state.host_roots, [0x1111, 0x2222]);

        // Re-binding a new host heap at the same title pointer triggers SetDescriptorHeaps
        // and clears cached host_roots.
        assert!(state.sync_heaps(&list, [Some(heap2.clone()), None]));
        assert_eq!(state.host_heaps, [heap2.as_raw() as usize, 0]);
        assert_eq!(state.host_roots, [0, 0]);
    }
}

#[cfg(test)]
mod tests_pr1448 {
    use super::*;

    #[test]
    fn changing_root_signatures_invalidates_only_the_matching_bindings() {
        let mut state = State::default();
        let first = std::ptr::without_provenance(1);
        let second = std::ptr::without_provenance(2);

        state.set_root_signature(false, first);
        state.set_root_signature(true, first);
        state.set_table(false, 0, 0x1000);
        state.set_view(false, 1, 0x2000);
        state.set_constants(false, 2, &[42], 0);
        state.set_constants(true, 0, &[7], 0);

        state.set_root_signature(false, first);
        assert!(matches!(&state.graphics[..], [
            Root::Table(0x1000), Root::View(0x2000), Root::Constants(values)
        ] if values == &[42]));

        state.set_root_signature(false, second);
        assert!(state.graphics.is_empty());
        assert!(matches!(&state.compute[..], [Root::Constants(values)] if values == &[7]));

        state.set_root_signature(true, std::ptr::null());
        assert!(state.compute.is_empty());
    }
}

#[cfg(test)]
mod tests_pr1629 {
    use super::*;
    use crate::object::{Iid, S_OK, guid, slot};
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    use windows::core::s;

    const VIEW_HEAP_IID: Iid = guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    );

    fn compile_compute(
        host: &crate::host::Host,
        source: &str,
    ) -> (ID3D12RootSignature, ID3D12PipelineState) {
        let mut code: Option<ID3DBlob> = None;
        let mut errors: Option<ID3DBlob> = None;
        // SAFETY: source and entry-point strings live through the call.
        let compiled = unsafe {
            D3DCompile(
                source.as_ptr().cast(),
                source.len(),
                s!("cbv_test"),
                None,
                None,
                s!("main"),
                s!("cs_5_1"),
                0,
                0,
                &mut code,
                Some(&mut errors),
            )
        };
        if let Err(e) = compiled {
            let text = errors
                .as_ref()
                .map(|b| {
                    // SAFETY: the compiler's own error blob.
                    let slice = unsafe {
                        std::slice::from_raw_parts(
                            b.GetBufferPointer().cast::<u8>(),
                            b.GetBufferSize(),
                        )
                    };
                    String::from_utf8_lossy(slice).into_owned()
                })
                .unwrap_or_default();
            panic!("test compute shader failed to compile ({e}): {text}");
        }
        let code = code.expect("compiled shader blob");
        // SAFETY: compiled DXBC blob containing its embedded root signature.
        unsafe {
            let bytes = std::slice::from_raw_parts(
                code.GetBufferPointer().cast::<u8>(),
                code.GetBufferSize(),
            );
            let root: ID3D12RootSignature = host
                .device
                .CreateRootSignature(0, bytes)
                .expect("test root signature");
            let pso = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: bytes.as_ptr().cast(),
                        BytecodeLength: bytes.len(),
                    },
                    ..Default::default()
                })
                .expect("test compute pso");
            (root, pso)
        }
    }

    /// A non-256-aligned table CBV zeroes its `[size..padded)` scratch tail
    /// across list resets (preventing stale scratch reads), while null,
    /// zero-sized, and overflowing CBVs bind null CBVs without allocating
    /// scratch.
    #[test]
    fn table_cbv_zeroes_scratch_padding_and_binds_null_cbvs_on_gpu() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU
        };
        const SOURCE: &str = r#"
#define RS "DescriptorTable(CBV(b0, numDescriptors=5)), UAV(u0)"
cbuffer Small : register(b0) { uint4 small_c[16]; };
cbuffer Null0 : register(b1) { uint4 null0_c[4]; };
cbuffer Null1 : register(b2) { uint4 null1_c[4]; };
cbuffer Null2 : register(b3) { uint4 null2_c[4]; };
cbuffer Null3 : register(b4) { uint4 null3_c[4]; };
RWByteAddressBuffer out_buf : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    for (uint i = 0; i < 16; ++i) {
        out_buf.Store4(i * 16, small_c[i]);
    }
    out_buf.Store4(256, null0_c[0]);
    out_buf.Store4(272, null1_c[0]);
    out_buf.Store4(288, null2_c[0]);
    out_buf.Store4(304, null3_c[0]);
}
"#;
        let (root, pso) = compile_compute(host, SOURCE);
        let list = host.new_list().expect("host command list");

        // Pass 1: poison the first 512 bytes of the list's scratch chunk, then
        // reset so the next recording reuses that exact memory.
        let (poison_gpu, poison_ptr) = list.scratch(512).expect("scratch poison");
        // SAFETY: mapped scratch chunk of at least 512 bytes.
        unsafe { poison_ptr.write_bytes(0xDE, 512) };
        list.close();
        host.execute(&[&list]);
        list.reset();

        // Create a shader-visible title view heap with 8 slots.
        #[repr(C)]
        struct ExtendedHeapDesc {
            kind: u32,
            count: u32,
            flags: u32,
            nodes: u32,
            placement_addr: u64,
            placement_size: u64,
        }
        let desc = ExtendedHeapDesc {
            kind: 0,
            count: 8,
            flags: 1,
            nodes: 0,
            placement_addr: 0,
            placement_size: 0,
        };
        let mut heap_this: This = std::ptr::null();
        assert_eq!(
            crate::descriptor::create_heap(
                std::ptr::null(),
                (&raw const desc).cast(),
                &VIEW_HEAP_IID,
                &mut heap_this,
            ),
            S_OK
        );
        let heap_start = crate::descriptor::heap(heap_this).start;

        // 32-byte (non-256-aligned) title constant payload.
        let title_data: [u32; 8] = [
            0x1122_0000,
            0x1122_0001,
            0x1122_0002,
            0x1122_0003,
            0x1122_0004,
            0x1122_0005,
            0x1122_0006,
            0x1122_0007,
        ];
        let addr = title_data.as_ptr() as u64;
        let (lo, hi) = (addr as u32, (addr >> 32) as u32);
        let cbvs = [
            [lo, hi, 32, 0],           // valid 32-byte CBV (padded to 256)
            [0, 0, 0, 0],              // explicit null CBV
            [lo, hi, 0, 0],            // zero-sized CBV
            [0, 0, 256, 0],            // zero-address CBV
            [lo, hi, u32::MAX - 15, 0], // overflowing 256-byte rounding
        ];
        for (k, cbv) in cbvs.iter().enumerate() {
            crate::descriptor::create_cbv(std::ptr::null(), cbv, heap_start + (k as u64) * 32);
        }

        let used: Vec<UsedResource> = (0..5u32)
            .map(|k| UsedResource {
                kind: ResourceType::Cbv,
                root: RootType::Table,
                table_offset_dwords: k * 8,
                lower_bound: k,
                stride: 8,
                dwords: 4,
                user_data: 0,
                slot: 0,
            })
            .collect();

        let (out_buf, out_ptr) = host.shared_buffer(512).expect("output buffer");
        // Pre-fill with a non-zero sentinel so zeros must come from the shader.
        // SAFETY: mapped 512-byte buffer.
        unsafe { out_ptr.write_bytes(0x77, 512) };
        // SAFETY: live D3D12 buffer.
        let out_gpu = unsafe { out_buf.GetGPUVirtualAddress() };

        {
            let mut state = State::default();
            state.set_heaps(&[heap_this]);
            state.set_table(true, 0, heap_start);
            let made = state.tables(&list, &used, true);
            assert!(!state.table_failed);
            assert_eq!(made.len(), 1);
            let first = made[0].1 / 32;

            // Only slot 0 should have consumed 256 bytes of scratch; the four
            // null/invalid CBVs must not allocate scratch.
            let (next_gpu, _) = list.scratch(256).expect("next scratch");
            assert_eq!(next_gpu, poison_gpu + 256);

            let host_heap = crate::descriptor::heap(heap_this)
                .host()
                .expect("host view heap");
            // SAFETY: open command list, live heap, root signature, PSO and buffer.
            unsafe {
                let step = host
                    .device
                    .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
                let mut table_gpu = host_heap.heap.GetGPUDescriptorHandleForHeapStart();
                table_gpu.ptr += u64::from(first) * u64::from(step);
                list.list.SetDescriptorHeaps(&[Some(host_heap.heap.clone())]);
                list.list.SetComputeRootSignature(&root);
                list.list.SetPipelineState(&pso);
                list.list.SetComputeRootDescriptorTable(0, table_gpu);
                list.list.SetComputeRootUnorderedAccessView(1, out_gpu);
                list.list.Dispatch(1, 1, 1);
            }
            list.close();
            host.execute(&[&list]);
        }

        // SAFETY: GPU execution has completed and `out_ptr` holds 80 dwords.
        let got = unsafe { std::slice::from_raw_parts(out_ptr.cast::<u32>(), 80) };
        assert_eq!(&got[..8], &title_data, "in-bounds CBV bytes must match title memory");
        assert!(
            got[8..64].iter().all(|&w| w == 0),
            "CBV padding bytes [32..256) must read as zero, got {:x?}",
            &got[8..16]
        );
        assert!(
            got[64..80].iter().all(|&w| w == 0),
            "null/zero-sized/overflowing CBVs must read as zero, got {:x?}",
            &got[64..80]
        );
        // SAFETY: plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());

        // Release the title heap after `state` has returned its dynamic slots.
        let _ = slot::<extern "system" fn(This) -> u32>(heap_this, 0x10)(heap_this);
    }

    /// An unaligned root CBV copied to scratch near the end of a title buffer
    /// zeroes its `[len..padded)` tail instead of exposing stale scratch bytes.
    #[test]
    fn unaligned_root_cbv_zeroes_scratch_padding_on_gpu() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU
        };
        const SOURCE: &str = r#"
#define RS "CBV(b0), UAV(u0)"
cbuffer RootC : register(b0) { uint4 root_c[16]; };
RWByteAddressBuffer out_buf : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    for (uint i = 0; i < 16; ++i) {
        out_buf.Store4(i * 16, root_c[i]);
    }
}
"#;
        let (root, pso) = compile_compute(host, SOURCE);
        let list = host.new_list().expect("host command list");

        // Pass 1: poison scratch[0..256) and reset.
        let (_, poison_ptr) = list.scratch(256).expect("scratch poison");
        // SAFETY: mapped scratch chunk of at least 256 bytes.
        unsafe { poison_ptr.write_bytes(0xCC, 256) };
        list.close();
        host.execute(&[&list]);
        list.reset();

        #[repr(align(256))]
        struct Aligned([u32; 16]);
        let mut backing = Aligned([0; 16]);
        for (i, w) in backing.0.iter_mut().enumerate() {
            *w = 0xAA55_0000 + i as u32;
        }
        let base = backing.0.as_ptr() as u64;
        let resource_id = (&raw const backing) as usize;
        // Register 64 bytes at `base`; binding `base + 16` gives a 16-byte
        // unaligned GPU address with `left == 48` bytes before buffer end.
        crate::shadow::register(resource_id, base, 64);
        struct Unregister(usize, u64);
        impl Drop for Unregister {
            fn drop(&mut self) {
                crate::shadow::unregister(self.0, self.1);
            }
        }
        let _guard = Unregister(resource_id, base);

        let root_gpu = root_view(&list, base + 16, false).expect("unaligned root cbv");
        let (out_buf, out_ptr) = host.shared_buffer(256).expect("output buffer");
        // SAFETY: mapped 256-byte buffer.
        unsafe { out_ptr.write_bytes(0x77, 256) };
        // SAFETY: live D3D12 buffer.
        let out_gpu = unsafe { out_buf.GetGPUVirtualAddress() };

        // SAFETY: open command list, live root signature, PSO and buffers.
        unsafe {
            list.list.SetComputeRootSignature(&root);
            list.list.SetPipelineState(&pso);
            list.list.SetComputeRootConstantBufferView(0, root_gpu);
            list.list.SetComputeRootUnorderedAccessView(1, out_gpu);
            list.list.Dispatch(1, 1, 1);
        }
        list.close();
        host.execute(&[&list]);

        // SAFETY: GPU execution has completed and `out_ptr` holds 64 dwords.
        let got = unsafe { std::slice::from_raw_parts(out_ptr.cast::<u32>(), 64) };
        assert_eq!(
            &got[..12],
            &backing.0[4..16],
            "in-bounds root CBV bytes must match title memory"
        );
        assert!(
            got[12..64].iter().all(|&w| w == 0),
            "root CBV scratch tail [48..256) must read as zero, got {:x?}",
            &got[12..20]
        );
        // SAFETY: plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }
}
