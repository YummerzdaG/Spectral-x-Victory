//! Command allocators and command lists.
//!
//! The title's inlined code writes packets into a list only while its put
//! pointer is below a limit, and calls the list's method otherwise. Our
//! lists keep the pointer and every limit at zero, so every command reaches
//! the table as a call.
//!
//! Each list records onto a host command list as its methods are called
//! (decision 0007); draw state lives in `crate::draw`. Methods not
//! written yet log once with their caller, so a run lists what to do next.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::{ffi::c_void, mem::offset_of};

use crate::object::{
    self, ALLOCATOR, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid,
};
use crate::queue::Written;
use crate::resource::PAGEABLE_IIDS;

const ALLOCATOR_IIDS: [Iid; 4] = [
    guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// The list interfaces up to `ID3D12GraphicsCommandList6` (the table has
/// all their slots): those whose ids are the same as on PC, the console's
/// own List5 and List6 (the title asks for List6), then the
/// device child's.
const LIST_IIDS: [Iid; 10] = [
    guid(
        0x7116d91c,
        0xe7e4,
        0x47ce,
        [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
    ),
    guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    ),
    guid(
        0x553103fb,
        0x1fe7,
        0x4557,
        [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7],
    ),
    guid(
        0x38c3e585,
        0xff17,
        0x412c,
        [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28],
    ),
    guid(
        0x6fda83a7,
        0xb84c,
        0x4e38,
        [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d],
    ),
    guid(
        0x8754318e,
        0xd3a9,
        0x4541,
        [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
    ),
    guid(
        0x55050859,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    guid(
        0xc3827890,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Allocator {
    object: Object,
    kind: u32,
}

/// The layout the title's inlined code reads.
#[repr(C)]
struct List {
    object: Object,
    kind: u32,
    /// The put pointer, then the plain, draw, API and unbiased API limits:
    /// all zero, so every inline check fails.
    put: [u64; 5],
    reserved: [u32; 64],
    /// State the inline code keeps for building packets; unused by us.
    graphics_root_headers: [u32; 128],
    compute_root_headers: [u32; 128],
    pipeline_shadow: [u32; 8],
    /// Newer titles' lists are larger: the title's state flush
    /// (title+0x32786) copies a pipeline's 32 bytes to +0x544..+0x564 and
    /// tests +0x548, so its layout runs past 0x560. Its size is unknown;
    /// this keeps our fields clear of whatever the title writes there.
    newer: [u32; 256],
    /// Ours, after the console layout: memory handed out by
    /// [`allocate_upload`], kept until the list is reset; the host list the
    /// calls record into (decision 0007), and the draw state the title set.
    uploads: std::sync::Mutex<Vec<Vec<u8>>>,
    /// Shared with submissions still to run (queues held back by a wait).
    #[cfg(windows)]
    host: std::sync::Mutex<Option<std::sync::Arc<crate::host::HostList>>>,
    #[cfg(windows)]
    state: std::sync::Mutex<crate::draw::State>,
    #[cfg(windows)]
    prefixes: std::sync::Mutex<Vec<Prefix>>,
    #[cfg(windows)]
    recorded: std::sync::atomic::AtomicBool,
}

#[cfg(windows)]
#[derive(Clone)]
pub(crate) struct Prefix {
    /// None for a leading wait or a wait immediately following another.
    pub list: Option<std::sync::Arc<crate::host::HostList>>,
    pub predicate: crate::fence::Predicate,
}
const _: () = assert!(offset_of!(List, put) == 0x18);
const _: () = assert!(offset_of!(List, pipeline_shadow) + 32 == 0x560);

#[cfg(windows)]
fn recycle_prefixes(prefixes: &mut Vec<Prefix>) {
    for prefix in prefixes.drain(..) {
        if let Some(segment) = prefix.list
            && let Ok(segment) = std::sync::Arc::try_unwrap(segment)
            && let Some(host) = crate::host::host()
        {
            host.recycle_list(segment);
        }
    }
}

#[cfg(windows)]
impl Drop for List {
    fn drop(&mut self) {
        recycle_prefixes(self.prefixes.get_mut().unwrap_or_else(|e| e.into_inner()));
        let uploads = std::mem::take(self.uploads.get_mut().unwrap_or_else(|e| e.into_inner()));
        if let Some(pending) = self
            .host
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            && std::sync::Arc::strong_count(pending) > 1
        {
            pending.keep_uploads(uploads);
            let dynamic = self
                .state
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .take_held_dynamic();
            pending.keep_dynamic(dynamic);
        }
    }
}

/// Runs `f` with the host list and draw state of a title list, if there
/// is a host GPU.
#[cfg(windows)]
fn with_state(this: This, f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State)) {
    let Some(list) = host_list(this) else { return };
    // SAFETY: the title passes one of our lists.
    let state = unsafe { &(*this.cast::<List>()).state };
    f(&list, &mut state.lock().unwrap_or_else(|e| e.into_inner()));
}

/// The dynamic descriptor slots of a title list, if there is a host GPU.
#[cfg(windows)]
pub(crate) fn lease(this: This) -> Option<std::sync::Arc<crate::descriptor::lease::Lease>> {
    host_list(this)?;
    // SAFETY: the title passes one of our lists.
    let state = unsafe { &(*this.cast::<List>()).state };
    let state = state.lock().unwrap_or_else(|e| e.into_inner());
    Some(state.lease().clone())
}

/// Before a list is submitted: false if the slots of its tables were taken
/// back after an earlier submission (a heap ran short, see
/// [`crate::descriptor::lease`]); it must not run again until it is reset.
/// Until [`finished`] its slots cannot be taken back.
#[cfg(windows)]
pub(crate) fn may_run(this: This) -> bool {
    lease(this).is_none_or(|lease| lease.start())
}

/// After a list ran: its slots may be taken back if a heap runs short.
#[cfg(windows)]
pub(crate) fn finished(this: This) {
    if let Some(lease) = lease(this) {
        lease.finish();
    }
}

/// Get the native list for recording, conservatively marking its segment nonempty.
#[cfg(windows)]
pub(crate) fn host_list(this: This) -> Option<std::sync::Arc<crate::host::HostList>> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    // Native commands can be recorded through this handle. A wait after
    // even an opaque native command must preserve the complete prefix.
    list.recorded
        .store(true, std::sync::atomic::Ordering::Relaxed);
    list.host.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

pub(crate) extern "system" fn create_allocator(
    _: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let allocator = Box::new(Allocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
    });
    object::hand_out(ALLOCATOR, allocator, iid, &ALLOCATOR_IIDS, out)
}

/// Lists start open, as in D3D12.
pub(crate) extern "system" fn create_list(
    _: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    new_list(kind, allocator, pipeline, iid, out)
}

/// The console's list creation: type, flags, node mask and barrier batch
/// size in a description.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ListDesc {
    kind: u32,
    flags: u32,
    nodes: u32,
    barrier_batch: u32,
}

pub(crate) extern "system" fn create_list_x(
    _: This,
    desc: *const ListDesc,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "console command list");
    new_list(desc.kind, allocator, pipeline, iid, out)
}

fn new_list(kind: u32, allocator: This, pipeline: This, iid: *const Iid, out: *mut This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(kind, "command list");
    let list = Box::new(List {
        object: if crate::device::newer() {
            Object::new(&NEWER_LIST_FUNCTIONS)
        } else {
            Object::new(&LIST_FUNCTIONS)
        },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        #[cfg(windows)]
        host: std::sync::Mutex::new(crate::host::host().and_then(|h| match h.acquire_list() {
            Ok(list) => Some(std::sync::Arc::new(list)),
            Err(e) => {
                tracing::warn!(error = %e, "no host command list");
                None
            }
        })),
        #[cfg(windows)]
        state: {
            let mut state = crate::draw::State::default();
            state.set_pipeline(pipeline);
            std::sync::Mutex::new(state)
        },
        #[cfg(windows)]
        prefixes: Default::default(),
        #[cfg(windows)]
        recorded: Default::default(),
    });
    #[cfg(not(windows))]
    let _ = pipeline;
    object::hand_out(LIST, list, iid, &LIST_IIDS, out)
}

extern "system" fn allocator_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ALLOCATOR_IIDS).then_some(this);
    object::answer(ALLOCATOR, iid, found, out)
}
extern "system" fn allocator_release(this: This) -> u32 {
    object::release_boxed::<Allocator>(this)
}
/// Nothing is recorded, so there is nothing to free.
extern "system" fn allocator_reset(_: This) -> HRESULT {
    S_OK
}

extern "system" fn list_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}
extern "system" fn list_release(this: This) -> u32 {
    object::release_boxed::<List>(this)
}
extern "system" fn list_type(this: This) -> u32 {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).kind }
}
extern "system" fn close(this: This) -> HRESULT {
    #[cfg(windows)]
    if let Some(host) = host_list(this) {
        host.close();
    }
    S_OK
}
extern "system" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    #[cfg(windows)]
    recycle_prefixes(&mut list.prefixes.lock().unwrap_or_else(|e| e.into_inner()));
    let uploads = std::mem::take(&mut *list.uploads.lock().unwrap_or_else(|e| e.into_inner()));
    // A submission of the list still to run (its queue waits for a fence)
    // keeps the host list, its upload memory and its dynamic descriptor
    // slots; recording goes on in a pooled or new list, open already.
    #[cfg(windows)]
    let (fresh, keep_pending) = {
        let mut host = list.host.lock().unwrap_or_else(|e| e.into_inner());
        match host.as_ref() {
            Some(pending) if std::sync::Arc::strong_count(pending) > 1 => {
                pending.keep_uploads(uploads);
                let dynamic = list
                    .state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take_held_dynamic();
                pending.keep_dynamic(dynamic);
                match crate::host::host().map(|h| h.acquire_list()) {
                    Some(Ok(new)) => {
                        *host = Some(std::sync::Arc::new(new));
                        (true, false)
                    }
                    _ => {
                        tracing::warn!("no new host list: a list to run is reset");
                        (false, true)
                    }
                }
            }
            _ => (false, false),
        }
    };
    #[cfg(windows)]
    with_state(this, |host, state| {
        if !fresh && !keep_pending {
            host.reset();
        }
        state.reset(pipeline);
    });
    #[cfg(windows)]
    list.recorded
        .store(false, std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(windows))]
    let _ = (this, pipeline);
    S_OK
}

/// A resource barrier as titles pass it: type, flags, then a resource and
/// either a subresource and two states (transition) or a second resource
/// (aliasing). The same layout as the host's.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Barrier {
    kind: u32,
    flags: u32,
    first: This,
    second: u64,
    last: u64,
}

/// The barrier on host resources, or `None` if it names a resource the host
/// GPU does not have (buffers so far).
#[cfg(windows)]
fn host_barrier(b: &Barrier) -> Option<Barrier> {
    use windows::core::Interface;
    let host = |r: This| crate::resource::host_resource(r).map(|h| h.as_raw().cast_const().cast());
    match b.kind {
        1 => Some(Barrier {
            first: if b.first.is_null() {
                b.first
            } else {
                host(b.first)?
            },
            second: if b.second == 0 {
                0
            } else {
                host(b.second as This)? as u64
            },
            ..*b
        }),
        2 => Some(Barrier {
            first: if b.first.is_null() {
                b.first
            } else {
                host(b.first)?
            },
            ..*b
        }),
        _ => None,
    }
}

/// An unordered access barrier on every resource: earlier shader writes
/// finish before later work reads or writes.
const UAV_BARRIER: Barrier = Barrier {
    kind: 2,
    flags: 0,
    first: std::ptr::null(),
    second: 0,
    last: 0,
};

/// Returns the console's barrier "actions" (none).
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && !barriers.is_null()
    {
        // SAFETY: the title passes `count` barriers.
        let barriers = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        use windows::core::Interface;
        let mut host = Vec::new();
        for b in barriers {
            if b.kind == 0 {
                // A split barrier transitions on its second half.
                const BEGIN_ONLY: u32 = 1;
                if b.flags & BEGIN_ONLY == 0 {
                    let state = crate::host::texture_state(b.last as u32);
                    list.transition(
                        b.first,
                        state,
                        color_mip(b.first, b.second as u32),
                        |texture, mip, before, after| {
                            host.push(Barrier {
                                kind: 0,
                                flags: 0,
                                first: texture.as_raw().cast_const().cast(),
                                second: u64::from(mip) | (u64::from(before) << 32),
                                last: u64::from(after),
                            });
                        },
                    );
                }
            } else if let Some(b) = host_barrier(b) {
                host.push(b);
            }
        }
        // Buffers have host copies, not resources the barrier can name:
        // a barrier on one waits for every shader write before it.
        if barriers.iter().any(|b| {
            b.kind != 1 && !b.first.is_null() && crate::resource::buffer_bytes(b.first).is_some()
        }) {
            host.push(UAV_BARRIER);
        }
        if !host.is_empty() {
            use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
            const _: () = assert!(size_of::<Barrier>() == size_of::<D3D12_RESOURCE_BARRIER>());
            // SAFETY: the same layout; borrowed resource pointers, never
            // released through this slice.
            let host = unsafe {
                std::slice::from_raw_parts(
                    host.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(),
                    host.len(),
                )
            };
            // SAFETY: an open list and live resources.
            unsafe { list.list.ResourceBarrier(host) };
        }
    }
    0
}

/// Moves a title texture's host copy to `state` in the list, if needed.
#[cfg(windows)]
pub(crate) fn ensure_state(list: &crate::host::HostList, resource: This, state: u32) {
    ensure_mips(list, resource, state, None);
}

/// The selected mip of a regular 2D color target. Other resources retain
/// the existing whole-resource tracking.
#[cfg(windows)]
fn color_mip(resource: This, mip: u32) -> Option<std::ops::Range<u32>> {
    if mip == u32::MAX {
        return None;
    }
    let texture = crate::resource::host_resource(resource)?;
    (mip < crate::host::color_mip_count(texture)?).then(|| mip..mip + 1)
}

#[cfg(windows)]
pub(crate) fn ensure_mips(
    list: &crate::host::HostList,
    resource: This,
    state: u32,
    mips: Option<std::ops::Range<u32>>,
) {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
    list.transition(resource, state, mips, |texture, mip, before, after| {
        let barrier = crate::host::transition_subresource(
            texture,
            mip,
            State(before as i32),
            State(after as i32),
        );
        // SAFETY: an open list and a live texture.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
    });
}

#[cfg(windows)]
const COPY_DEST: u32 = 0x400;
#[cfg(windows)]
const COPY_SOURCE: u32 = 0x800;

/// `len` bytes at `offset` of a title buffer, if they are inside it.
#[cfg(windows)]
fn buffer_range(buffer: This, offset: u64, len: u64) -> Option<*mut u8> {
    let (data, size) = crate::resource::buffer_bytes(buffer)?;
    let end = offset.checked_add(len)?;
    if end > size {
        tracing::warn!(offset, len, size, "copy outside its buffer");
        return None;
    }
    // SAFETY: inside the buffer, checked above.
    Some(unsafe { data.add(offset as usize) })
}

/// Copies `len` bytes between guest buffers: on the GPU when an earlier
/// command in `list` produced the source bytes on the GPU, else at submission
/// in host memory.
#[cfg(windows)]
fn copy_buffer_bytes(list: &crate::host::HostList, to: *mut u8, from: *const u8, len: u64) {
    let Ok(bytes) = usize::try_from(len) else {
        return;
    };
    if bytes == 0 {
        return;
    }
    let (dst_addr, src_addr) = (to as u64, from as u64);
    let src_range = src_addr as usize..(src_addr as usize).saturating_add(bytes);
    let gpu_src = list
        .written_shadow(std::iter::once(src_range))
        .and_then(|s| {
            let off = s.offset_for_range(src_addr, len)?;
            Some((s, off))
        });
    if let Some((src_shadow, src_off)) = gpu_src
        && let Some(dst_shadow) = crate::shadow::find(dst_addr, len)
        && let Some(dst_off) = dst_shadow.offset_for_range(dst_addr, len)
        && record_gpu_buffer_copy(list, &dst_shadow, dst_off, &src_shadow, src_off, len)
    {
        src_shadow.refresh(list, src_addr, len);
        dst_shadow.refresh(list, dst_addr, len);
        dst_shadow.gpu_writes(list, dst_addr, len);
        return;
    }
    list.defer_copy(to, from, bytes);
}

/// Records a GPU copy from `src` (in `UNORDERED_ACCESS`) into `dst`, leaving
/// any GPU-written `Shadow` buffer in `UNORDERED_ACCESS`.
#[cfg(windows)]
fn record_gpu_buffer_copy(
    list: &crate::host::HostList,
    dst: &std::sync::Arc<crate::shadow::Shadow>,
    dst_off: u64,
    src: &std::sync::Arc<crate::shadow::Shadow>,
    src_off: u64,
    len: u64,
) -> bool {
    use crate::host::transition;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    };

    if std::sync::Arc::ptr_eq(dst, src) {
        let Some((temp, _)) = crate::host::host().and_then(|h| h.shared_buffer(len)) else {
            return false;
        };
        list.keep(&temp);
        // SAFETY: open list; `src`/`dst` and `temp` stay alive through execution.
        unsafe {
            list.list.ResourceBarrier(&[transition(
                &src.buffer,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.list
                .CopyBufferRegion(&temp, 0, &src.buffer, src_off, len);
            list.list.ResourceBarrier(&[
                transition(
                    &src.buffer,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                ),
                transition(
                    &temp,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                ),
            ]);
            list.list
                .CopyBufferRegion(&dst.buffer, dst_off, &temp, 0, len);
            list.list.ResourceBarrier(&[transition(
                &dst.buffer,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
        return true;
    }

    let dst_was_uav = list.has_gpu_write(dst);
    // SAFETY: open list; `src` and `dst` are kept alive by `refresh`.
    unsafe {
        let mut before = vec![transition(
            &src.buffer,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )];
        if dst_was_uav {
            before.push(transition(
                &dst.buffer,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ));
        }
        list.list.ResourceBarrier(&before);
        list.list
            .CopyBufferRegion(&dst.buffer, dst_off, &src.buffer, src_off, len);
        list.list.ResourceBarrier(&[
            transition(
                &src.buffer,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
            transition(
                &dst.buffer,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
        ]);
    }
    true
}

/// Buffer to buffer: on the GPU after a same-list GPU write, else at submission.
extern "system" fn copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && let Some(to) = buffer_range(dst, dst_offset, len)
        && let Some(from) = buffer_range(src, src_offset, len)
    {
        copy_buffer_bytes(&list, to, from, len);
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_offset, src, src_offset, len);
}

extern "system" fn copy_resource(this: This, dst: This, src: This) {
    #[cfg(windows)]
    {
        let Some(list) = host_list(this) else {
            return;
        };
        if let (Some(to), Some(from)) = (
            crate::resource::host_resource(dst),
            crate::resource::host_resource(src),
        ) {
            if crate::resource::skip_mixed_packed_copy("CopyResource", to, from) {
                return;
            }
            if crate::texture::title_written(from) {
                crate::texture::upload(&list, src, from);
            }
            ensure_state(&list, dst, COPY_DEST);
            ensure_state(&list, src, COPY_SOURCE);
            crate::texture::host_written(dst);
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("copy resource {src:?} to {dst:?}"));
            #[cfg(feature = "diagnostics")]
            crate::draw::op_note(|| format!("copy resource {src:?} to {dst:?}"));
            // SAFETY: an open list and live textures.
            unsafe { list.list.CopyResource(to, from) };
        } else if let (Some((to, a)), Some((from, b))) = (
            crate::resource::buffer_bytes(dst),
            crate::resource::buffer_bytes(src),
        ) {
            copy_buffer_bytes(&list, to, from, a.min(b));
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, src);
}

extern "system" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    copy_resource(this, dst, src);
}

/// A copy location as titles pass it, laid out as the host's: a resource,
/// then a subresource index (type 0) or a placed footprint (type 1).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CopyLocation {
    resource: This,
    kind: u32,
    footprint: crate::resource::PlacedFootprint,
}

/// Whether a buffer-to-texture copy goes from a packed 16-bit footprint into
/// a target this GPU widened to `R8G8B8A8_UNORM`.
#[cfg(windows)]
fn widens_packed16(
    to: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    src: &CopyLocation,
) -> bool {
    // SAFETY: a live host resource.
    let dst_fmt = unsafe { to.GetDesc() }.Format.0 as u32;
    dst_fmt == crate::resource::RGBA8_UNORM
        && crate::resource::PACKED_16.contains(&crate::resource::pc_format(src.footprint.format))
}

/// Stages a buffer-to-texture `CopyTextureRegion` source into an upload buffer
/// filled at submission. When the destination was widened from a packed 16-bit
/// format to `R8G8B8A8_UNORM` on this GPU, the upload footprint is widened and
/// the texels are expanded on the CPU at submission.
#[cfg(windows)]
fn prepare_footprint_upload(
    list: &crate::host::HostList,
    to: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    src: CopyLocation,
) -> Option<(
    windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    CopyLocation,
    u64,
)> {
    use windows::core::Interface;
    let host = crate::host::host()?;
    let bytes = src.footprint.bytes()?;
    let data = buffer_range(src.resource, src.footprint.offset, bytes)?;
    let src_fmt = crate::resource::pc_format(src.footprint.format);
    let mut from = src;
    if widens_packed16(to, &src) {
        if src.footprint.width == 0 || src.footprint.height == 0 || src.footprint.depth == 0 {
            return None;
        }
        if u64::from(src.footprint.row_pitch) < u64::from(src.footprint.width) * 2 {
            tracing::warn!(
                footprint = ?src.footprint,
                "packed 16-bit copy footprint row pitch is smaller than a row"
            );
            return None;
        }
        let row_pitch = u64::from(src.footprint.width)
            .checked_mul(4)?
            .next_multiple_of(256);
        let widened = crate::resource::PlacedFootprint {
            offset: 0,
            format: crate::resource::RGBA8_UNORM,
            row_pitch: u32::try_from(row_pitch).ok()?,
            ..src.footprint
        };
        let dst_bytes = widened.bytes()?;
        let lines =
            usize::try_from(u64::from(src.footprint.height) * u64::from(src.footprint.depth))
                .ok()?;
        let (src_len, dst_len) = (
            usize::try_from(bytes).ok()?,
            usize::try_from(dst_bytes).ok()?,
        );
        let (buffer, staging) = list.upload(host, dst_bytes)?;
        let (width, src_pitch, dst_pitch) = (
            src.footprint.width as usize,
            src.footprint.row_pitch as usize,
            widened.row_pitch as usize,
        );
        let (src_at, dst_at) = (data as usize, staging as usize);
        list.defer_host(move || {
            let mut packed = vec![0u8; src_len];
            crate::host::copy_mapped(packed.as_mut_ptr(), src_at as *const u8, src_len, false);
            // SAFETY: `staging` is the persistent mapping of `buffer`, kept
            // alive in the list's `uploads` until the list is reset.
            let dst = unsafe { std::slice::from_raw_parts_mut(dst_at as *mut u8, dst_len) };
            crate::resource::expand_packed16_rows(
                src_fmt, width, lines, &packed, src_pitch, dst, dst_pitch,
            );
        });
        from.resource = buffer.as_raw().cast_const().cast();
        from.footprint = widened;
        return Some((buffer, from, dst_bytes));
    }
    let (buffer, staging) = list.upload(host, bytes)?;
    list.defer_copy(staging, data, bytes as usize);
    from.resource = buffer.as_raw().cast_const().cast();
    from.footprint.offset = 0;
    Some((buffer, from, bytes))
}

/// Selects the host buffer and offset for a placed texture copy source:
/// the GPU-written [`crate::shadow::Shadow`] buffer (rebased onto a 512-byte
/// aligned buffer on the GPU if `offset` is unaligned) when an earlier command
/// in `list` produced the read texels on the GPU, else an upload snapshot
/// filled from title memory at submission. Also returns any shadow buffer that
/// must be transitioned back to `UNORDERED_ACCESS` after `CopyTextureRegion`.
#[cfg(windows)]
fn placed_copy_source(
    list: &crate::host::HostList,
    resource: This,
    offset: u64,
    bytes: u64,
    read: &std::ops::Range<u64>,
    rows: impl Iterator<Item = std::ops::Range<u64>>,
) -> Option<(
    windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    u64,
    Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
)> {
    use crate::host::transition;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT,
    };

    let data = buffer_range(resource, offset, bytes)?;
    let address = data as u64;
    let read_address = address + read.start;
    let read_bytes = read.end - read.start;
    let absolute = |range: std::ops::Range<u64>| {
        (address + range.start) as usize..(address + range.end) as usize
    };
    let source = list
        .written_shadow(std::iter::once(absolute(read.clone())))
        .or_else(|| list.written_shadow(rows.map(absolute)))
        .and_then(|shadow| {
            let shadow_off = shadow.offset_for_range(address, bytes)?;
            Some((shadow, shadow_off))
        });
    let Some((shadow, shadow_off)) = source else {
        let (upload, staging) = list.upload(crate::host::host()?, bytes)?;
        // The list owns this mapped D3D12 upload buffer. Wine can report
        // its address as MEM_FREE, so use the host-upload path.
        list.defer_fill(staging, data, bytes as usize);
        return Some((upload, 0, None));
    };
    shadow.refresh(list, read_address, read_bytes);
    if shadow_off.is_multiple_of(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT.into()) {
        // SAFETY: open list; `shadow.buffer` is kept alive by `refresh`.
        unsafe {
            list.list.ResourceBarrier(&[transition(
                &shadow.buffer,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
        }
        return Some((
            shadow.buffer.clone(),
            shadow_off,
            Some(shadow.buffer.clone()),
        ));
    }
    // Rebase an unaligned placed offset onto a 512-byte aligned host buffer on
    // the GPU, preserving box-relative byte offsets inside the footprint.
    let (staging, _) = crate::host::host()?.shared_buffer(bytes)?;
    list.keep(&staging);
    // SAFETY: open list; both buffers are held by `list` and the range is inside both.
    unsafe {
        list.list.ResourceBarrier(&[transition(
            &shadow.buffer,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        list.list.CopyBufferRegion(
            &staging,
            read.start,
            &shadow.buffer,
            shadow_off + read.start,
            read_bytes,
        );
        list.list.ResourceBarrier(&[
            transition(
                &shadow.buffer,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
            transition(
                &staging,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ),
        ]);
    }
    Some((staging, 0, None))
}

/// Texture to texture on the GPU; placed buffer to texture from its host copy
/// after a same-list GPU write, or through an upload buffer filled at
/// submission. Texture to buffer (read back) is not done yet.
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_BOX, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_TEXTURE_COPY_LOCATION,
        };
        use windows::core::Interface;
        const FOOTPRINT: u32 = 1;
        // SAFETY: the title passes both locations (null is tolerated).
        let (Some(list), Some(&dst), Some(&src)) =
            (host_list(this), unsafe { dst.as_ref() }, unsafe {
                src.as_ref()
            })
        else {
            return;
        };
        let Some(to) = crate::resource::host_resource(dst.resource) else {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("texture to buffer copies not implemented"));
            return;
        };
        let mut from = src;
        let _buffer; // keeps the source alive while this call records it
        let mut restore_uav = None;
        #[cfg(feature = "diagnostics")]
        let mut read = None;
        // SAFETY: the title passes source box coordinates or null.
        let source_box = unsafe { source_box.as_ref() };
        if src.kind == FOOTPRINT {
            let Some(bytes) = src.footprint.bytes() else {
                return;
            };
            let (buffer, offset, read_span);
            if widens_packed16(to, &src) {
                // A packed 16-bit footprint into a widened target: expanded on
                // the CPU at submission (the GPU's writes are not read here).
                let Some((staging, staged, widened)) = prepare_footprint_upload(&list, to, src)
                else {
                    return;
                };
                from = staged;
                (buffer, offset, read_span) = (staging, 0, 0..widened);
            } else {
                let Some((span, rows)) = src.footprint.box_reads(source_box.copied()) else {
                    return;
                };
                let Some((source, at, restore)) = placed_copy_source(
                    &list,
                    src.resource,
                    src.footprint.offset,
                    bytes,
                    &span,
                    rows,
                ) else {
                    return;
                };
                from.resource = source.as_raw().cast_const().cast();
                from.footprint.offset = at;
                restore_uav = restore;
                (buffer, offset, read_span) = (source, at, span);
            }
            #[cfg(feature = "diagnostics")]
            {
                // SAFETY: a live buffer; the range is inside it.
                read = Some((
                    unsafe { buffer.GetGPUVirtualAddress() } + offset + read_span.start,
                    read_span.end - read_span.start,
                ));
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = bytes;
            _buffer = buffer;
        } else {
            let Some(texture) = crate::resource::host_resource(src.resource) else {
                return;
            };
            if crate::resource::skip_mixed_packed_copy("CopyTextureRegion", to, texture) {
                return;
            }
            if crate::texture::title_written(texture) {
                crate::texture::upload(&list, src.resource, texture);
            }
            ensure_state(&list, src.resource, COPY_SOURCE);
            from.resource = texture.as_raw().cast_const().cast();
        }
        ensure_state(&list, dst.resource, COPY_DEST);
        crate::texture::host_written(dst.resource);
        let mut to_location = dst;
        to_location.resource = to.as_raw().cast_const().cast();
        let host_box = source_box.map(|bounds| std::ptr::from_ref(bounds).cast::<D3D12_BOX>());
        #[cfg(feature = "diagnostics")]
        {
            let text = || {
                // SAFETY: a live texture; the box is the title's or null.
                let (d, b) = unsafe { (to.GetDesc(), host_box.map(|b| *b)) };
                format!(
                    "copy to {:?} {}x{} f{} sub/kind {} at {x},{y},{z} from {:?} kind {} footprint {:?} box {b:?}",
                    dst.resource,
                    d.Width,
                    d.Height,
                    d.Format.0,
                    dst.kind,
                    src.resource,
                    src.kind,
                    (src.kind == FOOTPRINT).then_some(src.footprint)
                )
            };
            crate::draw::op_note(text);
            match read {
                Some(range) => list.note_read(text, range),
                None => list.note_op(text),
            }
        }
        const _: () =
            assert!(size_of::<CopyLocation>() == size_of::<D3D12_TEXTURE_COPY_LOCATION>());
        // SAFETY: an open list; both locations in the host's layout, naming
        // live resources; the box is the title's (same layout).
        unsafe {
            list.list.CopyTextureRegion(
                (&raw const to_location).cast(),
                x,
                y,
                z,
                (&raw const from).cast(),
                host_box,
            );
            if let Some(ref shadow_buf) = restore_uav {
                list.list.ResourceBarrier(&[crate::host::transition(
                    shadow_buf,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
            }
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, x, y, z, src, source_box);
}

#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

extern "system" fn resolve(
    this: This,
    dst: This,
    dst_sub: u32,
    src: This,
    src_sub: u32,
    format: u32,
) {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && let (Some(to), Some(from)) = (
            crate::resource::host_resource(dst),
            crate::resource::host_resource(src),
        )
    {
        if crate::resource::skip_mixed_packed_copy("ResolveSubresource", to, from) {
            return;
        }
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOLVE_MODE_AVERAGE, D3D12_RESOURCE_DESC, ID3D12GraphicsCommandList1,
        };
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        use windows::core::Interface;
        const RESOLVE_DEST: u32 = 0x1000;
        const RESOLVE_SOURCE: u32 = 0x2000;
        ensure_state(&list, dst, RESOLVE_DEST);
        ensure_state(&list, src, RESOLVE_SOURCE);
        crate::texture::host_written(dst);
        let format = crate::resource::target_format(format);
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("resolve {src:?} to {dst:?} format {format}"));
        let extent = |d: D3D12_RESOURCE_DESC, subresource: u32| {
            // Mips are the low-order component of an array or plane subresource index.
            let mip = subresource % u32::from(d.MipLevels);
            ((d.Width >> mip).max(1), (d.Height >> mip).max(1))
        };
        // SAFETY: an open list and live textures; the region is inside both.
        unsafe {
            let (dst_width, dst_height) = extent(to.GetDesc(), dst_sub);
            let (src_width, src_height) = extent(from.GetDesc(), src_sub);
            let format = DXGI_FORMAT(format as i32);
            if (dst_width, dst_height) == (src_width, src_height) {
                list.list
                    .ResolveSubresource(to, dst_sub, from, src_sub, format);
            } else if let Ok(list1) = list.list.cast::<ID3D12GraphicsCommandList1>() {
                // The console clips a larger source to the destination.
                let rect = RECT {
                    left: 0,
                    top: 0,
                    right: dst_width.min(src_width) as i32,
                    bottom: dst_height.min(src_height) as i32,
                };
                list1.ResolveSubresourceRegion(
                    to,
                    dst_sub,
                    0,
                    0,
                    from,
                    src_sub,
                    Some(&rect),
                    format,
                    D3D12_RESOLVE_MODE_AVERAGE,
                );
            }
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_sub, src, src_sub, format);
}

#[repr(C)]
pub(crate) struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DiscardRegion {
    num_rects: u32,
    rects: *const Rect,
    first_subresource: u32,
    num_subresources: u32,
}

#[cfg(windows)]
const _: () = {
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D12::D3D12_DISCARD_REGION;
    assert!(size_of::<DiscardRegion>() == size_of::<D3D12_DISCARD_REGION>());
    assert!(align_of::<DiscardRegion>() == align_of::<D3D12_DISCARD_REGION>());
    assert!(size_of::<Rect>() == size_of::<RECT>());
    assert!(align_of::<Rect>() == align_of::<RECT>());
};

/// A non-null, aligned rectangle pointer must cover `num_rects` rectangles.
#[cfg(any(windows, test))]
unsafe fn valid_discard_region(
    region: Option<&DiscardRegion>,
    dimension: u32,
    mip_levels: u16,
    depth_or_array_size: u16,
    planes: u8,
    extent: [u64; 2],
) -> bool {
    const TEXTURE_2D: u32 = 3;
    const TEXTURE_3D: u32 = 4;
    let Some(region) = region else { return true };
    let mips = u64::from(mip_levels.max(1));
    let slices = if dimension == TEXTURE_3D {
        1
    } else {
        u64::from(depth_or_array_size.max(1))
    };
    let first = u64::from(region.first_subresource);
    let count = u64::from(region.num_subresources);
    if count == 0 || first + count > mips * slices * u64::from(planes) {
        return false;
    }
    if region.num_rects == 0 {
        return true;
    }
    let rects = region.num_rects as usize;
    // Rectangles apply to 2D subresources of the same dimensions. In a
    // contiguous range with multiple mips, adjacent subresources differ.
    if dimension != TEXTURE_2D
        || (mips > 1 && count > 1)
        || region.rects.is_null()
        || !region.rects.is_aligned()
        || rects > isize::MAX as usize / size_of::<Rect>()
    {
        return false;
    }
    let [width, height] =
        extent.map(|size| size.checked_shr((first % mips) as u32).unwrap_or(0).max(1));
    // SAFETY: the caller supplies the array, and its pointer and size were checked.
    unsafe { std::slice::from_raw_parts(region.rects, rects) }
        .iter()
        .all(|r| {
            r.left >= 0
                && r.top >= 0
                && r.left < r.right
                && r.top < r.bottom
                && r.right as u64 <= width
                && r.bottom as u64 <= height
        })
}

#[cfg(any(windows, test))]
fn discard_state_allowed(state: u32, flags: u32) -> bool {
    let required_flag = match state {
        0x4 => 0x1,  // RENDER_TARGET
        0x10 => 0x2, // DEPTH_WRITE / ALLOW_DEPTH_STENCIL
        0x8 => 0x4,  // UNORDERED_ACCESS
        _ => return false,
    };
    flags & required_flag != 0
}

extern "system" fn discard_resource(this: This, resource: This, region: *const DiscardRegion) {
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::*;
        let (Some(list), Some(copy)) = (host_list(this), crate::resource::host_copy(resource))
        else {
            return;
        };
        let Some(state) = list.tracked_texture_state(&copy) else {
            return;
        };
        // SAFETY: a live host texture.
        let desc = unsafe { copy.texture.GetDesc() };
        if !discard_state_allowed(state, desc.Flags.0 as u32) || !region.is_aligned() {
            return;
        }
        // SAFETY: the title passes a discard region or null.
        let region = unsafe { region.as_ref() };
        if let Some(region) = region {
            let Some(host) = crate::host::host() else {
                return;
            };
            let mut format = D3D12_FEATURE_DATA_FORMAT_INFO {
                Format: desc.Format,
                PlaneCount: 0,
            };
            // SAFETY: the feature data matches the requested query.
            if unsafe {
                host.device.CheckFeatureSupport(
                    D3D12_FEATURE_FORMAT_INFO,
                    (&raw mut format).cast(),
                    size_of::<D3D12_FEATURE_DATA_FORMAT_INFO>() as u32,
                )
            }
            .is_err()
            {
                return;
            }
            // SAFETY: the title supplies the rectangles described by the region.
            if !unsafe {
                valid_discard_region(
                    Some(region),
                    desc.Dimension.0 as u32,
                    desc.MipLevels,
                    desc.DepthOrArraySize,
                    format.PlaneCount,
                    [desc.Width, u64::from(desc.Height)],
                )
            } {
                return;
            }
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("discard resource {resource:?}"));
        // SAFETY: the list holds the texture in a compatible state. The
        // checked region and its rectangles have the host layout.
        unsafe {
            list.list
                .DiscardResource(&copy.texture, region.map(|r| std::ptr::from_ref(r).cast()))
        };
    }
    #[cfg(not(windows))]
    let _ = (this, resource, region);
}

extern "system" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    #[cfg(windows)]
    {
        let (Some(list), Some(record)) = (host_list(this), crate::descriptor::rtv_record(handle))
        else {
            return;
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource),
            crate::host::host(),
        ) else {
            return;
        };
        // SAFETY: the title passes four floats (null is tolerated).
        let Some(color) = (unsafe { color.as_ref() }) else {
            return;
        };
        let rects = (count > 0 && !rects.is_null()).then(|| {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        });
        #[cfg(feature = "diagnostics")]
        crate::draw::op_note(|| {
            format!("clear rtv {:#x} to {color:?} rects {count}", record.resource as usize)
        });
        const RENDER_TARGET: u32 = 0x4;
        if !crate::host::renders_to(texture) {
            // Its host copy was made without the render-target use (the
            // host refuses it for the format): no view, no barrier, no clear.
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    resource = format_args!("{:#x}", record.resource as usize),
                    "clear of a render target the host cannot render to: skipped"
                )
            });
            return;
        }
        let desc = record.desc();
        let rtv = host.rtv(Some(texture), desc.as_ref());
        ensure_mips(
            &list,
            record.resource,
            RENDER_TARGET,
            crate::descriptor::rtv_mips(texture, desc.as_ref()),
        );
        // SAFETY: an open list, a fresh view of a live texture.
        unsafe {
            list.list.ClearRenderTargetView(rtv, color, rects);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, handle, color, count, rects);
}

/// `ClearDepthStencilView(handle, flags, depth, stencil, count, rects)`;
/// flags: 1 depth, 2 stencil.
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::D3D12_CLEAR_FLAGS;
        let (Some(list), Some(record)) = (host_list(this), crate::descriptor::dsv_record(handle))
        else {
            return;
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource),
            crate::host::host(),
        ) else {
            return;
        };
        let rects = (count > 0 && !rects.is_null()).then(|| {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        });
        const DEPTH_WRITE: u32 = 0x10;
        ensure_state(&list, record.resource, DEPTH_WRITE);
        let dsv = host.dsv(texture, record.depth_desc().as_ref());
        // SAFETY: an open list, a fresh view of a live texture.
        unsafe {
            list.list.ClearDepthStencilView(
                dsv,
                D3D12_CLEAR_FLAGS(flags as i32 & 3),
                depth,
                stencil,
                rects,
            )
        };
    }
    #[cfg(not(windows))]
    let _ = (this, handle, flags, depth, stencil, count, rects);
}

/// `CopyMemoryToMemoryX(destination, source, size, flags)`: GPU addresses
/// are title memory, copied at submission like buffer copies (if mapped).
extern "system" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && dst != 0
        && src != 0
    {
        let len = len as usize;
        list.defer(dst as usize, len, move || {
            if crate::texture::committed(src as *const u8, len)
                && crate::texture::committed(dst as *const u8, len)
            {
                // SAFETY: both ranges are committed title memory.
                unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len) };
            }
        });
    }
    #[cfg(not(windows))]
    let _ = (this, dst, src, len);
}

/// `DriverHintX(feature, value)`: no hints for the host.
extern "system" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    0
}

/// `DispatchX(x, y, z, flags)`: a dispatch with console flags, which the
/// host has no use for (the ray-tracing builder dispatches this way).
extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, _flags: u32) {
    #[cfg(windows)]
    state::dispatch(this, x, y, z);
    #[cfg(not(windows))]
    {
        let _ = (this, x, y, z);
        count_dispatch();
    }
}

/// `BeginQuery`/`EndQuery(heap, type, index)`: an occlusion query marks the
/// host list between the two, so the draws in between are what it counts.
pub(crate) extern "system" fn query_begin(this: This, heap: This, kind: u32, index: u32) {
    mark(this, heap, kind, index, true);
}

pub(crate) extern "system" fn query_end(this: This, heap: This, kind: u32, index: u32) {
    mark(this, heap, kind, index, false);
}

fn mark(this: This, heap: This, kind: u32, index: u32, begin: bool) {
    const OCCLUSION: u32 = 0;
    const BINARY: u32 = 1;
    #[cfg(windows)]
    if matches!(kind, OCCLUSION | BINARY)
        && let Some(list) = host_list(this)
        && let Some((host, query)) = crate::query::host(heap)
    {
        // SAFETY: an open list and the quarter the heap was made with.
        unsafe {
            if begin {
                list.list.BeginQuery(&host, query, index);
            } else {
                list.list.EndQuery(&host, query, index);
            }
        }
        return;
    }
    let _ = (this, heap, kind, index, begin);
}

/// `ResolveQueryData(heap, type, first, count, buffer, offset)`: writes
/// each query's result into the buffer once the list has run. Occlusion
/// counts and binary occlusion are resolved on the host into a read-back
/// buffer, so the title reads what its draws actually passed; timestamps
/// (type 2) are the GPU clock then, and pipeline statistics are zero.
/// shortcut: no query of the other kinds runs on the host GPU; results
/// are plausible values, not measured ones (time spans come out as the
/// submission's length).
pub(crate) extern "system" fn resolve_queries(
    this: This,
    heap: This,
    kind: u32,
    first: u32,
    count: u32,
    buffer: This,
    offset: u64,
) {
    const OCCLUSION: u32 = 0;
    const BINARY: u32 = 1;
    const TIMESTAMP: u32 = 2;
    const PIPELINE_STATISTICS: u32 = 3;
    let Some((data, size)) = crate::resource::buffer_bytes(buffer) else {
        return;
    };
    // Occlusion results are one 64-bit count each.
    let measured = matches!(kind, OCCLUSION | BINARY)
        && offset
            .checked_add(u64::from(count) * 8)
            .is_some_and(|end| end <= size);
    #[cfg(windows)]
    if measured
        && let Some(list) = host_list(this)
        && let Some((host, query)) = crate::query::host(heap)
        && let Some(readback) =
            crate::host::host().and_then(|h| h.readback_buffer(u64::from(count.max(1)) * 8))
    {
        // SAFETY: an open list, our heap and a buffer made for exactly
        // these results, in the state a resolve needs.
        unsafe {
            list.list
                .ResolveQueryData(&host, query, first, count, &readback, 0);
        }
        let targets = (0..u64::from(count))
            .map(|i| (data as usize + (offset + i * 8) as usize, i * 8, 8usize))
            .collect();
        list.defer_resolve(readback, targets);
        return;
    }
    let _ = (this, heap, measured);
    let (what, bytes) = match kind {
        OCCLUSION => (Written::Value(1 << 20), 8),
        BINARY => (Written::Value(1), 8),
        TIMESTAMP => (Written::GpuTimestamp, 8),
        PIPELINE_STATISTICS => (Written::Value(0), 88),
        _ => (Written::Value(0), 16),
    };
    let Some(end) = offset.checked_add(u64::from(count) * bytes) else {
        return;
    };
    if end > size {
        return;
    }
    for i in 0..u64::from(count) {
        // Wider results are written as 8-byte pieces.
        for piece in 0..bytes / 8 {
            let what = if piece == 0 { what } else { Written::Value(0) };
            // SAFETY: inside the buffer, checked above.
            let at = unsafe { data.add((offset + i * bytes + piece * 8) as usize) };
            defer_write(this, at as u64, what, 8);
        }
    }
}

extern "system" fn set_predication(this: This, buffer: This, offset: u64, operation: u32) {
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::*;

        let Some(host) = host_list(this) else {
            return;
        };
        if buffer.is_null() {
            #[cfg(feature = "diagnostics")]
            host.note_op(|| "disable predication".into());
            // SAFETY: an open list; a null buffer disables predication.
            unsafe {
                host.list
                    .SetPredication(None, 0, D3D12_PREDICATION_OP_EQUAL_ZERO)
            };
            return;
        }
        let operation = match operation {
            0 => D3D12_PREDICATION_OP_EQUAL_ZERO,
            1 => D3D12_PREDICATION_OP_NOT_EQUAL_ZERO,
            _ => {
                tracing::debug!(operation, "invalid predication operation");
                return;
            }
        };
        if !offset.is_multiple_of(8) {
            tracing::debug!(offset, "unaligned predication offset");
            return;
        }
        let Some(data) = buffer_range(buffer, offset, 8) else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        host.note_op(|| format!("set predication {buffer:?}+{offset:#x} {operation:?}"));
        if let Some(resource) = crate::resource::host_resource(buffer) {
            ensure_state(&host, buffer, D3D12_RESOURCE_STATE_PREDICATION.0 as u32);
            // SAFETY: an open list and a live buffer with an aligned predicate.
            unsafe { host.list.SetPredication(Some(resource), offset, operation) };
        } else if let Some(device) = crate::host::host()
            && let Some((upload, mapped)) = host.upload(device, 8)
        {
            // Title buffers live in CPU memory. Take each predicate at its place
            // among deferred title writes. The list owns the upload, whose
            // GENERIC_READ state includes PREDICATION.
            host.defer_fill(mapped, data, 8);
            // SAFETY: the list retains the upload through execution.
            unsafe { host.list.SetPredication(Some(&upload), 0, operation) };
        }
    }
    #[cfg(not(windows))]
    let _ = (this, buffer, offset, operation);
}

#[cfg(windows)]
fn event_payload(data: *const c_void, size: u32) -> (Option<*const c_void>, u32) {
    if data.is_null() || size == 0 {
        (None, 0)
    } else {
        (Some(data), size)
    }
}

extern "system" fn set_marker(this: This, metadata: u32, data: *const c_void, size: u32) {
    #[cfg(windows)]
    if let Some(host) = host_list(this) {
        let (data, size) = event_payload(data, size);
        #[cfg(feature = "diagnostics")]
        host.note_op(|| format!("set marker metadata={metadata:#x} size={size}"));
        // SAFETY: an open list; the caller provides `size` bytes for this call.
        unsafe { host.list.SetMarker(metadata, data, size) };
    }
    #[cfg(not(windows))]
    let _ = (this, metadata, data, size);
}

extern "system" fn begin_event(this: This, metadata: u32, data: *const c_void, size: u32) {
    #[cfg(windows)]
    if let Some(host) = host_list(this) {
        let (data, size) = event_payload(data, size);
        #[cfg(feature = "diagnostics")]
        host.note_op(|| format!("begin event metadata={metadata:#x} size={size}"));
        // SAFETY: an open list; the caller provides `size` bytes for this call.
        unsafe { host.list.BeginEvent(metadata, data, size) };
    }
    #[cfg(not(windows))]
    let _ = (this, metadata, data, size);
}

extern "system" fn end_event(this: This) {
    #[cfg(windows)]
    if let Some(host) = host_list(this) {
        #[cfg(feature = "diagnostics")]
        host.note_op(|| "end event".into());
        // SAFETY: an open list; the caller pairs this with BeginEvent.
        unsafe { host.list.EndEvent() };
    }
    #[cfg(not(windows))]
    let _ = this;
}

/// IUnknown 3, object 4, device child 1, allocator 2.
static ALLOCATOR_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ALLOCATOR, 24>());
    f[0] = allocator_query as *const ();
    f[2] = allocator_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = allocator_reset as *const (); // 0x40
    f[9] = object::ignore as *const (); // 0x48 allocation callback
    Table(f)
};

extern "system" fn set_pipeline(this: This, pipeline: This) {
    crate::pipeline::bound(pipeline);
    #[cfg(windows)]
    with_state(this, |_, state| state.set_pipeline(pipeline));
    #[cfg(not(windows))]
    let _ = this;
}

/// Records a global UAV barrier on `this`'s host list so earlier shader
/// writes finish before later GPU work starts.
fn wait_for_shader_writes(this: This) {
    #[cfg(windows)]
    if let Some(list) = host_list(this) {
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
        // SAFETY: `Barrier` matches `D3D12_RESOURCE_BARRIER` in layout, and
        // `UAV_BARRIER` names no resource (`first` is null).
        let barrier =
            unsafe { std::mem::transmute::<Barrier, D3D12_RESOURCE_BARRIER>(UAV_BARRIER) };
        // SAFETY: `list.list` is an open host command list.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
    }
    #[cfg(not(windows))]
    let _ = this;
}

/// Pipeline syncs: waits for earlier work and cache flushes, at the top or
/// bottom of the pipe `(flags, control, address, size)`. Within a single
/// command list, earlier shader writes must finish before later dispatches
/// or draws read or write the same resources, so record a UAV barrier on
/// the host list.
extern "system" fn sync(this: This, _flags: u32, _control: u32, _address: u64, _size: u64) {
    wait_for_shader_writes(this);
}

/// Reset with console flags `(allocator, pipeline, flags)`; the flags only
/// tune the console's command memory.
extern "system" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    reset(this, allocator, pipeline)
}

/// Newer lists' 0x4a0 `(size, alignment) -> pointer`: memory the list
/// owns until it is reset, which the CPU writes and the GPU reads at the
/// same address; null on failure. the title's BVH builder puts
/// its instance descriptions there (and wrote through our old
/// `E_NOTIMPL` as a pointer).
extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Some(len) = usize::try_from(size)
        .ok()
        .and_then(|s| s.checked_add(align))
    else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let mut block = vec![0u8; len];
    let start = block.as_mut_ptr();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let at = unsafe { start.add(start.align_offset(align)) };
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    // Moving the vector keeps its heap block where it is.
    uploads
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(block);
    at
}

/// Draw state the host has no use for (root signatures: ours come with
/// the pipeline; depth bounds, depth order and shading rate hints): any
/// arguments, nothing returned.
extern "system" fn ignored_state(_: This) {}

/// The title's draw state (decision 0007, step 3), kept for its draws or
/// set on the host list at once. Without a host GPU these do nothing.
#[cfg(windows)]
mod state {
    use super::{List, This, with_state};
    use crate::draw::{IndexView, VertexView};
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

    /// `count` items at `items`, or none.
    fn items<'a, T>(items: *const T, count: u32) -> &'a [T] {
        if items.is_null() || count == 0 {
            return &[];
        }
        // SAFETY: the title passes `count` items.
        unsafe { std::slice::from_raw_parts(items, count as usize) }
    }

    pub(super) extern "system" fn topology(this: This, topology: u32) {
        with_state(this, |list, s| s.set_topology(list, topology));
    }
    pub(super) extern "system" fn viewports(
        this: This,
        count: u32,
        viewports: *const D3D12_VIEWPORT,
    ) {
        with_state(this, |list, state| {
            state.set_viewports(list, items(viewports, count))
        });
    }
    pub(super) extern "system" fn scissors(this: This, count: u32, rects: *const RECT) {
        with_state(this, |list, state| {
            state.set_scissors(list, items(rects, count))
        });
    }
    pub(super) extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
        with_state(this, |list, state| {
            // SAFETY: the title passes four floats or null.
            state.set_blend(list, unsafe { factor.as_ref() })
        });
    }
    pub(super) extern "system" fn stencil_ref(this: This, reference: u32) {
        with_state(this, |list, state| state.set_stencil(list, reference));
    }
    pub(super) extern "system" fn depth_bounds(this: This, min: f32, max: f32) {
        if this.is_null() {
            return;
        }
        // SAFETY: the title passes one of our lists.
        let list_ref = unsafe { &*this.cast::<List>() };
        if let Ok(mut state) = list_ref.state.lock() {
            state.depth_bounds = (min, max);
        }
        if let Some(list) = super::host_list(this) {
            crate::draw::depth_bounds(&list, min, max);
        }
    }
    pub(super) extern "system" fn heaps(this: This, count: u32, heaps: *const This) {
        with_state(this, |_, s| s.set_heaps(items(heaps, count)));
    }
    pub(super) extern "system" fn compute_root_signature(this: This, signature: This) {
        with_state(this, |_, s| s.set_root_signature(true, signature));
    }
    pub(super) extern "system" fn graphics_root_signature(this: This, signature: This) {
        with_state(this, |_, s| s.set_root_signature(false, signature));
    }
    pub(super) extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
        with_state(this, |_, s| s.set_table(true, slot, handle));
    }
    pub(super) extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
        with_state(this, |_, s| s.set_table(false, slot, handle));
    }
    pub(super) extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
        with_state(this, |_, s| s.set_constants(true, slot, &[value], offset));
    }
    pub(super) extern "system" fn graphics_constant(
        this: This,
        slot: u32,
        value: u32,
        offset: u32,
    ) {
        with_state(this, |_, s| s.set_constants(false, slot, &[value], offset));
    }
    pub(super) extern "system" fn compute_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        with_state(this, |_, s| {
            s.set_constants(true, slot, items(values, count), offset)
        });
    }
    pub(super) extern "system" fn graphics_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        with_state(this, |_, s| {
            s.set_constants(false, slot, items(values, count), offset)
        });
    }
    /// Root constant buffer, shader resource and unordered access views.
    pub(super) extern "system" fn compute_view(this: This, slot: u32, address: u64) {
        with_state(this, |_, s| s.set_view(true, slot, address));
    }
    pub(super) extern "system" fn graphics_view(this: This, slot: u32, address: u64) {
        with_state(this, |_, s| s.set_view(false, slot, address));
    }
    pub(super) extern "system" fn index_buffer(this: This, view: *const IndexView) {
        // SAFETY: the title passes a view or null.
        with_state(this, |_, s| s.set_index_buffer(unsafe { view.as_ref() }));
    }
    pub(super) extern "system" fn vertex_buffers(
        this: This,
        start: u32,
        count: u32,
        views: *const VertexView,
    ) {
        with_state(this, |_, s| {
            if views.is_null() {
                s.clear_vertex_buffers(start, count);
            } else {
                s.set_vertex_buffers(start, items(views, count));
            }
        });
    }
    /// `(count, handles, one range, depth)`: with one range, the handles
    /// follow the first at the render target view size (128 bytes).
    pub(super) extern "system" fn targets(
        this: This,
        count: u32,
        handles: *const u64,
        one_range: i32,
        depth: *const u64,
    ) {
        let handles: Vec<u64> = if one_range != 0 && !handles.is_null() {
            // SAFETY: the title passes the first handle.
            let first = unsafe { *handles };
            (0..u64::from(count)).map(|i| first + 128 * i).collect()
        } else {
            items(handles, count).to_vec()
        };
        // SAFETY: the title passes a handle or null.
        let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
        with_state(this, |list, s| s.set_targets(list, &handles, depth));
    }
    pub(super) extern "system" fn draw(
        this: This,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        super::count_draw();
        with_state(this, |list, s| {
            s.draw(list, vertices, instances, first, first_instance)
        });
    }
    pub(super) extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
        super::count_dispatch();
        with_state(this, |list, s| s.dispatch(list, x, y, z));
    }
    /// `DispatchMesh(x, y, z)` (the PC method of List6); the title's mesh
    /// programs take `x` groups only.
    pub(super) extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
        super::count_draw();
        if x == 0 || y == 0 || z == 0 {
            return;
        }
        if y * z != 1 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(x, y, z, "a mesh dispatch with y or z groups"));
        }
        with_state(this, |list, s| s.dispatch_mesh(list, x));
    }
    /// `DispatchMeshX(x, flags, indirect arguments, payload)`. With
    /// `indirect` set, the group counts are in GPU memory at that title
    /// address (console GPU addresses are title addresses): one mesh
    /// dispatch record, `x, y, z` (12 bytes), run as an indirect execution
    /// of one record like ExecuteIndirect's mesh signature, so earlier GPU
    /// work that wrote the counts is seen.
    /// shortcut: the record layout is assumed to be the mesh dispatch
    /// arguments the title's ExecuteIndirect signatures use, and `x` is
    /// ignored then; not yet checked against the title.
    pub(super) extern "system" fn dispatch_mesh_x(
        this: This,
        x: u32,
        _flags: u64,
        indirect: u64,
        _payload: u64,
    ) {
        const MESH: u32 = 10;
        const STRIDE: u32 = 12;
        super::count_draw();
        if indirect == 0 {
            if x != 0 {
                with_state(this, |list, s| s.dispatch_mesh(list, x));
            }
            return;
        }
        let mut ran = false;
        with_state(this, |list, s| {
            ran = s.execute_indirect(list, (MESH, STRIDE, 1), indirect, None);
        });
        if !ran {
            super::INDIRECT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::info!(
                    address = format!("{indirect:#x}"),
                    "an indirect mesh dispatch dropped (first time)"
                )
            });
        }
    }
    pub(super) extern "system" fn draw_indexed(
        this: This,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        super::count_draw();
        with_state(this, |list, s| {
            s.draw_indexed(list, indices, instances, first, base, first_instance)
        });
    }
}

/// Without a host GPU every draw state call is ignored.
#[cfg(not(windows))]
mod state {
    pub(super) use super::dispatch;
    pub(super) use super::draw;
    pub(super) use super::draw as draw_indexed;
    pub(super) use super::draw as dispatch_mesh;
    pub(super) use super::draw as dispatch_mesh_x;
    pub(super) use super::ignored_state as blend_factor;
    pub(super) use super::ignored_state as compute_constant;
    pub(super) use super::ignored_state as compute_constants;
    pub(super) use super::ignored_state as compute_root_signature;
    pub(super) use super::ignored_state as compute_table;
    pub(super) use super::ignored_state as compute_view;
    pub(super) use super::ignored_state as depth_bounds;
    pub(super) use super::ignored_state as graphics_constant;
    pub(super) use super::ignored_state as graphics_constants;
    pub(super) use super::ignored_state as graphics_root_signature;
    pub(super) use super::ignored_state as graphics_table;
    pub(super) use super::ignored_state as graphics_view;
    pub(super) use super::ignored_state as heaps;
    pub(super) use super::ignored_state as index_buffer;
    pub(super) use super::ignored_state as scissors;
    pub(super) use super::ignored_state as stencil_ref;
    pub(super) use super::ignored_state as targets;
    pub(super) use super::ignored_state as topology;
    pub(super) use super::ignored_state as vertex_buffers;
    pub(super) use super::ignored_state as viewports;
}

fn count_draw() {
    DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Draws of the kinds the host does not run yet (indirect, mesh), and
/// dispatches, counted per frame for the log.
/// shortcut: dropped until their shaders translate (decision 0007).
#[cfg(not(windows))]
extern "system" fn draw(_: This) {
    count_draw();
}

/// `ExecuteIndirect(signature, max count, arguments, offset, count buffer,
/// offset)`. the title's signatures (title+0x2479466, 2026-11-24)
/// hold one argument each: draw (stride 16), indexed draw (20), dispatch
/// (12), mesh dispatch (12), and the console's single-pass dispatch, type
/// 105 (stride 12: the three group counts; its flags live in the
/// signature, the title passes none), run as a plain dispatch. They run
/// through the host's indirect execution (`State::execute_indirect`).
/// shortcut: signatures that change root arguments are dropped (logged
/// once per signature).
extern "system" fn execute_indirect(
    this: This,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    count_draw();
    let Some((stride, args)) = crate::signature::layout(signature) else {
        return;
    };
    let address = crate::resource::buffer_bytes(arguments).map(|(p, _)| p as u64 + offset);
    let counter = crate::resource::buffer_bytes(count).map(|(p, _)| p as u64 + count_offset);
    let mut ran = false;
    #[cfg(windows)]
    if let ([[kind, ..]], Some(address)) = (args, address)
        && (count.is_null() || counter.is_some())
    {
        const DISPATCH: u32 = 2;
        const DISPATCH_SINGLE: u32 = 105;
        let kind = if *kind == DISPATCH_SINGLE {
            DISPATCH
        } else {
            *kind
        };
        with_state(this, |list, s| {
            ran = s.execute_indirect(list, (kind, stride, max), address, counter);
        });
    } else {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::pipeline::note_why(format!(
            "indirect signature {args:?}: arguments in a buffer {}, count in a buffer {}",
            address.is_some(),
            count.is_null() || counter.is_some()
        ));
    }
    if ran {
        return;
    }
    INDIRECT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&(signature as usize)) {
        seen.push(signature as usize);
        tracing::info!(
            stride,
            ?args,
            max,
            address = ?address.map(|a| format!("{a:#x}")),
            counted = !count.is_null(),
            "indirect execution dropped (first time for this signature)"
        );
    }
}

/// Indirect executions dropped since the last call.
pub(crate) fn take_indirect() -> u64 {
    INDIRECT.swap(0, std::sync::atomic::Ordering::Relaxed)
}
static INDIRECT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn count_dispatch() {
    DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}
#[cfg(not(windows))]
extern "system" fn dispatch(_: This) {
    count_dispatch();
}
static DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draws (any kind, mesh and indirect included) and compute dispatches
/// recorded since the last call.
pub(crate) fn take_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (DRAWS.swap(0, Relaxed), DISPATCHES.swap(0, Relaxed))
}

#[cfg(windows)]
pub(crate) fn prefixes(this: This) -> Vec<Prefix> {
    // SAFETY: submitted guest list, live for the duration of the call.
    let list = unsafe { &*this.cast::<List>() };
    list.prefixes
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// Wait32BitValueX masks the loaded dword, leaving the reference unchanged.
/// See AlanQiang0418's independent implementation in VIctory issue #700.
extern "system" fn wait32(
    this: This,
    address: u64,
    comparison: u32,
    reference: u32,
    mask: u32,
    flags: u32,
) {
    record_wait(
        this,
        address,
        comparison,
        u64::from(reference),
        crate::fence::Operand::Dword(mask),
        flags,
    );
}

extern "system" fn wait64(this: This, address: u64, comparison: u32, reference: u64, flags: u32) {
    record_wait(
        this,
        address,
        comparison,
        reference,
        crate::fence::Operand::Qword,
        flags,
    );
}

fn record_wait(
    this: This,
    address: u64,
    comparison: u32,
    reference: u64,
    operand: crate::fence::Operand,
    flags: u32,
) {
    #[cfg(windows)]
    {
        use std::sync::atomic::Ordering::Relaxed;
        if flags != 0 {
            static WARNED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, Relaxed) {
                tracing::warn!(
                    flags,
                    "GPU memory wait flags unimplemented; applying comparison"
                );
            }
        }
        if !(1..=8).contains(&comparison) {
            tracing::warn!(comparison, "unsupported GPU memory comparison");
            return;
        }
        if comparison == 8 {
            return; // ALWAYS is independent of memory at execution time.
        }
        if !crate::fence::memory_waits() {
            return;
        }
        if address == 0 || !address.is_multiple_of(operand.bytes() as u64) {
            tracing::warn!(address, "invalid GPU wait address");
            return;
        }
        // SAFETY: the guest records a list through its own method table.
        let list = unsafe { &*this.cast::<List>() };
        let prefix = if list.recorded.swap(false, Relaxed) {
            let mut current = list.host.lock().unwrap_or_else(|e| e.into_inner());
            let Some(previous) = current.as_ref() else {
                return;
            };
            let host = crate::host::host().expect("a native list has a host");
            let next = host
                .acquire_list()
                .unwrap_or_else(|e| crate::host::fail(format_args!("wait segment: {e}")));
            let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
            previous.close();
            previous.keep_dynamic(state.take_held_dynamic());
            state.resume_on(&next);
            current.replace(std::sync::Arc::new(next))
        } else {
            // Leading and adjacent predicates have no intervening native work.
            // Still enqueue each predicate: values may change before execution.
            None
        };
        list.prefixes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Prefix {
                list: prefix,
                predicate: crate::fence::Predicate {
                    address: address as usize,
                    operand,
                    comparison,
                    reference,
                },
            });
    }
    #[cfg(not(windows))]
    let _ = (this, address, comparison, reference, operand, flags);
}

/// An enhanced barrier group (`ID3D12GraphicsCommandList7::Barrier`):
/// barrier type (0 global, 1 texture, 2 buffer), barrier count, and
/// pointer to the barrier array.
#[repr(C)]
#[derive(Clone, Copy)]
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) struct BarrierGroup {
    kind: u32,
    count: u32,
    barriers: *const u8,
}

/// An enhanced texture barrier (`D3D12_TEXTURE_BARRIER`).
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct TextureBarrier {
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
    layout_before: u32,
    layout_after: u32,
    resource: This,
    subresources: [u32; 6],
    flags: u32,
    _pad: u32,
}

#[cfg(windows)]
const _: () = {
    use windows::Win32::Graphics::Direct3D12::{D3D12_BARRIER_GROUP, D3D12_TEXTURE_BARRIER};
    assert!(size_of::<BarrierGroup>() == size_of::<D3D12_BARRIER_GROUP>());
    assert!(size_of::<TextureBarrier>() == size_of::<D3D12_TEXTURE_BARRIER>());
    assert!(offset_of!(TextureBarrier, resource) == offset_of!(D3D12_TEXTURE_BARRIER, pResource));
};

/// Maps an enhanced barrier `D3D12_BARRIER_LAYOUT` value to the legacy host
/// `D3D12_RESOURCE_STATES` texture state bitmask, or `None` for `UNDEFINED`
/// and video-only layouts.
#[cfg_attr(not(windows), allow(dead_code))]
fn enhanced_layout_state(layout: u32) -> Option<u32> {
    Some(match layout {
        // COMMON / PRESENT and queue-specific COMMON
        0 | 18 | 24 | 30 => 0,
        // GENERIC_READ and queue-specific GENERIC_READ (texture bits only)
        1 | 19 | 25 => 0x40 | 0x80 | 0x800,
        // RENDER_TARGET
        2 => 0x4,
        // UNORDERED_ACCESS and queue-specific UNORDERED_ACCESS
        3 | 20 | 26 => 0x8,
        // DEPTH_STENCIL_WRITE
        4 => 0x10,
        // DEPTH_STENCIL_READ
        5 => 0x20,
        // SHADER_RESOURCE and queue-specific SHADER_RESOURCE
        6 | 21 | 27 => 0x40 | 0x80,
        // COPY_SOURCE and queue-specific COPY_SOURCE
        7 | 22 | 28 => 0x800,
        // COPY_DEST and queue-specific COPY_DEST
        8 | 23 | 29 => 0x400,
        // RESOLVE_SOURCE
        9 => 0x2000,
        // RESOLVE_DEST
        10 => 0x1000,
        // SHADING_RATE_SOURCE
        11 => 0x100_0000,
        // UNDEFINED (u32::MAX), video-only (12..=17), or unknown
        _ => return None,
    })
}

/// The enhanced barriers `(group count, groups)`: translates texture
/// layout transitions onto the host list's tracked texture states and
/// emits a global UAV barrier when shader UAV ordering or non-texture
/// groups require it.
extern "system" fn barrier_groups(this: This, count: u32, groups: *const BarrierGroup) {
    if count == 0 || groups.is_null() {
        return;
    }
    #[cfg(windows)]
    if let Some(list) = host_list(this) {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_0, D3D12_RESOURCE_BARRIER_FLAG_NONE,
            D3D12_RESOURCE_BARRIER_TYPE_UAV, D3D12_RESOURCE_STATES as State,
            D3D12_RESOURCE_UAV_BARRIER,
        };
        use windows::core::Interface;
        const TEXTURE: u32 = 1;
        const SYNC_SPLIT: u32 = 0x8000_0000;
        const ACCESS_UAV: u32 = 0x10;
        const STATE_UAV: u32 = 0x8;

        // SAFETY: the title passes `count` barrier groups.
        let groups = unsafe { std::slice::from_raw_parts(groups, count as usize) };
        let mut out: Vec<D3D12_RESOURCE_BARRIER> = Vec::new();
        let mut seen_transitions: Vec<usize> = Vec::new();
        // The barriers borrow their textures: keep them alive until recorded.
        let mut keep: Vec<windows::Win32::Graphics::Direct3D12::ID3D12Resource> = Vec::new();
        let mut need_global_uav = false;

        for g in groups {
            if g.kind == TEXTURE {
                if g.count == 0 || g.barriers.is_null() {
                    continue;
                }
                // SAFETY: a texture barrier group passes `g.count` `TextureBarrier` entries.
                let barriers = unsafe {
                    std::slice::from_raw_parts(
                        g.barriers.cast::<TextureBarrier>(),
                        g.count as usize,
                    )
                };
                for b in barriers {
                    if b.sync_after == SYNC_SPLIT || b.resource.is_null() {
                        continue;
                    }
                    let wanted = enhanced_layout_state(b.layout_after);
                    let mut emitted_transition = false;
                    if let Some(wanted) = wanted {
                        // The list's texture-state tracker (#559: per mip where
                        // tracked) records what this texture needs; batch those.
                        let mut recorded = Vec::new();
                        list.transition(b.resource, wanted, None, |texture, mip, before, after| {
                            recorded.push((texture.clone(), mip, before, after));
                        });
                        for (texture, mip, before, after) in recorded {
                            let tex_key = texture.as_raw() as usize;
                            if seen_transitions.contains(&tex_key) {
                                // SAFETY: an open list and live resources.
                                unsafe { list.list.ResourceBarrier(&out) };
                                out.clear();
                                seen_transitions.clear();
                            }
                            seen_transitions.push(tex_key);
                            out.push(crate::host::transition_subresource(
                                &texture,
                                mip,
                                State(before as i32),
                                State(after as i32),
                            ));
                            keep.push(texture);
                            emitted_transition = true;
                        }
                    }
                    if ((b.access_before | b.access_after) & ACCESS_UAV != 0)
                        || (wanted == Some(STATE_UAV) && !emitted_transition)
                    {
                        need_global_uav = true;
                    }
                }
            } else if g.count > 0 {
                need_global_uav = true;
            }
        }

        if need_global_uav {
            out.push(D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(None),
                    }),
                },
            });
        }
        if !out.is_empty() {
            // SAFETY: an open list and live resources.
            unsafe { list.list.ResourceBarrier(&out) };
        }
    }
    #[cfg(not(windows))]
    let _ = this;
}

/// The bottom-of-pipe value writes `(address, value, flush, flags)`, 32 and
/// 64 bits: done when the list has run, as the GPU would. Flag 1 writes the
/// GPU timestamp instead (64-bit form), flag 2 the system timestamp.
extern "system" fn write32(this: This, address: u64, value: u32, _flush: u32, _flags: u32) {
    defer_write(this, address, Written::Value(u64::from(value)), 4);
}
extern "system" fn write64(this: This, address: u64, value: u64, _flush: u32, flags: u32) {
    const GPU_TIMESTAMP: u32 = 1;
    const SYSTEM_TIMESTAMP: u32 = 2;
    let what = match flags {
        GPU_TIMESTAMP => Written::GpuTimestamp,
        SYSTEM_TIMESTAMP => Written::SystemTimestamp,
        _ => Written::Value(value),
    };
    defer_write(this, address, what, 8);
}

fn defer_write(this: This, address: u64, what: Written, bytes: usize) {
    if address == 0 {
        return;
    }
    #[cfg(windows)]
    if let Some(list) = host_list(this) {
        list.defer_write(address as *mut u8, what, bytes);
        return;
    }
    let _ = this;
    // Without a host GPU nothing runs later: write now (no lock held).
    what.write(address as *mut u8, bytes).run();
}

/// The list methods by their slot in older titles' lists (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, list 1, graphics list 96
/// (59 as on PC, then console ones), then versions 1-6 (6 + 1 + 1 + 11 + 3
/// + 13): 140 slots.
const METHODS: [(usize, *const ()); 56] = [
    (0, list_query as *const ()),
    (2, list_release as *const ()),
    (7, object::parent_device as *const ()),      // 0x38
    (8, list_type as *const ()),                  // 0x40
    (9, close as *const ()),                      // 0x48
    (10, reset as *const ()),                     // 0x50
    (12, state::draw as *const ()),               // 0x60 instanced
    (13, state::draw_indexed as *const ()),       // 0x68 indexed
    (14, state::dispatch as *const ()),           // 0x70
    (15, copy_buffer_region as *const ()),        // 0x78
    (16, copy_texture_region as *const ()),       // 0x80
    (17, copy_resource as *const ()),             // 0x88
    (19, resolve as *const ()),                   // 0x98
    (20, state::topology as *const ()),           // 0xa0
    (21, state::viewports as *const ()),          // 0xa8
    (22, state::scissors as *const ()),           // 0xb0
    (23, state::blend_factor as *const ()),       // 0xb8
    (24, state::stencil_ref as *const ()),        // 0xc0
    (25, set_pipeline as *const ()),              // 0xc8
    (26, barrier as *const ()),                   // 0xd0
    (32, state::heaps as *const ()),              // 0x100
    (33, state::compute_root_signature as *const ()), // 0x108 compute root signature
    (34, state::graphics_root_signature as *const ()), // 0x110 graphics root signature
    (35, state::compute_table as *const ()),      // 0x118
    (36, state::graphics_table as *const ()),     // 0x120
    (37, state::compute_constant as *const ()),   // 0x128
    (38, state::graphics_constant as *const ()),  // 0x130
    (39, state::compute_constants as *const ()),  // 0x138
    (40, state::graphics_constants as *const ()), // 0x140
    (41, state::compute_view as *const ()),       // 0x148 CBV
    (42, state::graphics_view as *const ()),      // 0x150 CBV
    (43, state::compute_view as *const ()),       // 0x158 SRV
    (44, state::graphics_view as *const ()),      // 0x160 SRV
    (45, state::compute_view as *const ()),       // 0x168 UAV
    (46, state::graphics_view as *const ()),      // 0x170 UAV
    (47, state::index_buffer as *const ()),       // 0x178
    (48, state::vertex_buffers as *const ()),     // 0x180
    (50, state::targets as *const ()),            // 0x190
    (51, clear_dsv as *const ()),                 // 0x198
    (52, clear_rtv as *const ()),                 // 0x1a0
    (55, discard_resource as *const ()),          // 0x1b8
    (56, set_marker as *const ()),                // 0x1c0
    (57, begin_event as *const ()),               // 0x1c8
    (58, end_event as *const ()),                 // 0x1d0
    (59, execute_indirect as *const ()),          // 0x1d8 indirect
    (60, copy_memory as *const ()),               // 0x1e0
    (68, state::depth_bounds as *const ()),       // 0x220 depth bounds
    (69, write32 as *const ()),                   // 0x228
    (70, write64 as *const ()),                   // 0x230
    (71, wait32 as *const ()),                    // 0x238, 32 bits
    (72, wait64 as *const ()),                    // 0x240, 64 bits
    (73, ignored_state as *const ()),             // 0x248 pixel shader depth order
    (83, copy_texture_region_x as *const ()),     // 0x298
    (84, copy_resource_x as *const ()),           // 0x2a0
    (124, ignored_state as *const ()),            // 0x3e0 shading rate
    (127, state::dispatch_mesh as *const ()),     // 0x3f8 mesh dispatch
];
/// The rest of [`METHODS`], kept apart only to stay readable.
const MORE_METHODS: [(usize, *const ()); 10] = [
    (28, query_begin as *const ()),            // 0xe0 BeginQuery
    (29, query_end as *const ()),              // 0xe8 EndQuery
    (30, resolve_queries as *const ()),        // 0xf0
    (31, set_predication as *const ()),        // 0xf8
    (78, dispatch_x as *const ()),             // 0x270
    (98, state::dispatch_mesh_x as *const ()), // 0x310
    (99, driver_hint as *const ()),            // 0x318
    // Pipeline syncs at the top and bottom of the pipe, 0x408 and 0x410.
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, reset_x as *const ()), // 0x448
];

/// Newer titles' lists have two more methods in the console part of the
/// base list, after the clears (0x198/0x1a0 as before) and before
/// ExecuteIndirect, which moved from 0x1d8 to 0x1e8: every slot from 0x1d8
/// on is two later (taken here as starting exactly at 0x1d8). Inferred from
/// the title's call shapes: ExecuteIndirect 0x1e8, bottom-of-pipe
/// writes 0x238/0x240, waits 0x248/0x250, depth bounds 0x230, shading rate
/// 0x3f0/0x400, syncs 0x418/0x420, ResetX 0x458 (asserts on failure).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 59 { slot + 2 } else { slot }
}

/// Methods only newer titles' lists have. 0x490: the enhanced barrier
/// `(group count, groups)`, with 16-byte groups `(type, count, barriers)`
/// and 40-byte buffer barriers (title+0x95e0 builds them). 0x470 `(u64)`,
/// called from the title's state flush with its result unused.
/// shortcut: 0x470's purpose is unknown; ignored until a title shows it
/// matters.
const NEWER_METHODS: [(usize, *const ()); 3] = [
    (142, ignored_state as *const ()),
    (146, barrier_groups as *const ()),
    (148, allocate_upload as *const ()),
];

const fn list_table(newer: bool) -> [*const (); 160] {
    let mut f = object::d3d12_object(object::missing_table::<LIST, 160>());
    let mut i = 0;
    while i < METHODS.len() + MORE_METHODS.len() {
        let (slot, method) = if i < METHODS.len() {
            METHODS[i]
        } else {
            MORE_METHODS[i - METHODS.len()]
        };
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    let mut i = 0;
    while newer && i < NEWER_METHODS.len() {
        f[NEWER_METHODS[i].0] = NEWER_METHODS[i].1;
        i += 1;
    }
    f
}

/// Every slot up to the limit exists and logs, for the methods newer
/// titles add.
static LIST_FUNCTIONS: Table<160> = Table(list_table(false));
static NEWER_LIST_FUNCTIONS: Table<160> = Table(list_table(true));

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    #[cfg(windows)]
    #[test]
    fn command_list_creation_keeps_the_initial_pipeline() {
        use windows::Win32::Graphics::Direct3D12::ID3D12PipelineState;
        use windows::core::Interface;

        let null = std::ptr::null();
        let iid = ID3D12PipelineState::IID;
        // SAFETY: ComputeHead contains only raw pointers and a byte count. No
        // shader is needed to verify which pipeline object the list remembers.
        let desc: crate::pipeline::ComputeHead = unsafe { std::mem::zeroed() };
        let mut pipeline = null;
        let mut allocator = null;
        assert_eq!(
            crate::pipeline::create_compute(null, &desc, (&raw const iid).cast(), &mut pipeline),
            S_OK
        );
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let desc = ListDesc {
            kind: 0,
            flags: 0,
            nodes: 0,
            barrier_batch: 0,
        };
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        let bound = |list: This| {
            // SAFETY: the test owns this live command list.
            unsafe { &*list.cast::<List>() }
                .state
                .lock()
                .unwrap()
                .current_pipeline()
        };
        let created_with = [false, true].map(|extended| {
            let mut list = null;
            let hr = if extended {
                create_list_x(null, &desc, allocator, pipeline, &LIST_IIDS[1], &mut list)
            } else {
                create_list(null, 0, 0, allocator, pipeline, &LIST_IIDS[1], &mut list)
            };
            assert_eq!(hr, S_OK);
            let initial = bound(list);
            if host_list(list).is_some() {
                assert_eq!(close(list), S_OK);
                assert_eq!(reset_x(list, allocator, null, 0), S_OK);
                assert_eq!(bound(list), null);
                assert_eq!(close(list), S_OK);
                assert_eq!(reset(list, allocator, pipeline), S_OK);
                assert_eq!(bound(list), pipeline);
            }
            assert_eq!(release(list), 0);
            initial
        });
        assert_eq!(release(allocator), 0);
        assert_eq!(release(pipeline), 0);
        assert_eq!(
            created_with,
            [pipeline, pipeline],
            "initial PSO for CreateCommandList and CreateCommandListX"
        );
    }

    type SetPredication = extern "system" fn(This, This, u64, u32);
    type Marker = extern "system" fn(This, u32, *const c_void, u32);
    type EndEvent = extern "system" fn(This);

    #[test]
    fn predication_and_marker_slots_are_stable() {
        let predication: SetPredication = set_predication;
        let marker: Marker = set_marker;
        let begin: Marker = begin_event;
        let end: EndEvent = end_event;
        for table in [&LIST_FUNCTIONS, &NEWER_LIST_FUNCTIONS] {
            let object = Object::new(table);
            assert_eq!(
                slot::<SetPredication>(&object, 0xf8) as *const (),
                predication as *const ()
            );
            assert_eq!(
                slot::<Marker>(&object, 0x1c0) as *const (),
                marker as *const ()
            );
            assert_eq!(
                slot::<Marker>(&object, 0x1c8) as *const (),
                begin as *const ()
            );
            assert_eq!(
                slot::<EndEvent>(&object, 0x1d0) as *const (),
                end as *const ()
            );
        }
    }

    #[cfg(windows)]
    #[test]
    fn set_predication_and_markers_execute_on_gpu() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC,
        };
        use windows::core::{IUnknown, Interface};

        let Some(device) = crate::host::host() else {
            assert!(
                std::env::var_os("VICTORY_D3D12_WARP").is_none(),
                "WARP unavailable"
            );
            eprintln!("skipping predication readback: no host D3D12 device");
            return;
        };
        let null = std::ptr::null();
        let (mut allocator, mut list, mut predicate) = (null, null, null);
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        assert_eq!(
            create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
            S_OK
        );
        let host = host_list(list).unwrap();
        let native = &host.list;
        let buf = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 16,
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
        let default_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        assert_eq!(
            crate::resource::create_committed(
                null,
                (&raw const default_heap).cast(),
                0,
                (&raw const buf).cast(),
                0,
                null.cast(),
                &PAGEABLE_IIDS[0],
                &mut predicate,
            ),
            S_OK
        );
        let (predicate_data, _) = crate::resource::buffer_bytes(predicate).unwrap();

        let create = |heap, desc: &D3D12_RESOURCE_DESC, state| -> ID3D12Resource {
            let properties = D3D12_HEAP_PROPERTIES {
                Type: heap,
                ..Default::default()
            };
            let mut resource = None;
            // SAFETY: valid resource and heap descriptions and an initialized out pointer.
            unsafe {
                device
                    .device
                    .CreateCommittedResource(
                        &properties,
                        D3D12_HEAP_FLAG_NONE,
                        desc,
                        state,
                        None,
                        &mut resource,
                    )
                    .unwrap();
            }
            resource.unwrap()
        };
        let target_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..buf
        };
        let target = create(
            D3D12_HEAP_TYPE_DEFAULT,
            &target_desc,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
        let dest = create(
            D3D12_HEAP_TYPE_DEFAULT,
            &D3D12_RESOURCE_DESC { Width: 48, ..buf },
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let readback = create(
            D3D12_HEAP_TYPE_READBACK,
            &D3D12_RESOURCE_DESC { Width: 512, ..buf },
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let (upload, upload_data) = device.upload_buffer(80).unwrap();
        // SAFETY: the mapped upload has room for all three byte patterns.
        unsafe {
            upload_data.write_bytes(0x11, 48);
            upload_data.add(48).write_bytes(0x22, 16);
            upload_data.add(64).write_bytes(0x33, 16);
        }

        let begin = slot::<Marker>(list, 0x1c8);
        let mark = slot::<Marker>(list, 0x1c0);
        let end = slot::<EndEvent>(list, 0x1d0);
        let predicate_at = slot::<SetPredication>(list, 0xf8);
        let label = b"predication test\0";
        begin(list, 1, label.as_ptr().cast(), label.len() as u32);
        mark(list, 1, label.as_ptr().cast(), label.len() as u32);
        end(list);
        begin(list, 0, null.cast(), 1);
        mark(list, 0, label.as_ptr().cast(), 0);
        mark(list, 0, null.cast(), 0);
        end(list);

        let rtv = device.rtv(Some(&target), None);
        // SAFETY: the list is open and all resources outlive its execution.
        // The texture copy locations borrow those resources without adding refs.
        unsafe {
            native.ClearRenderTargetView(rtv, &[1.0, 0.0, 0.0, 1.0], None);
            native.CopyBufferRegion(&dest, 0, &upload, 0, 48);

            predicate_at(list, predicate, 0, 0);
            predicate_at(list, predicate, 8, u32::MAX);
            predicate_at(list, predicate, 1, 0);
            native.CopyBufferRegion(&dest, 0, &upload, 48, 16);
            predicate_at(list, predicate, 8, 0);
            native.CopyBufferRegion(&dest, 16, &upload, 48, 16);
            predicate_at(list, predicate, 8, 1);
            predicate_at(list, null, 0, 0);
            native.CopyBufferRegion(&dest, 32, &upload, 64, 16);

            native.ResourceBarrier(&[
                crate::host::transition(
                    &dest,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                ),
                crate::host::transition(
                    &target,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                ),
            ]);
            native.CopyBufferRegion(&readback, 256, &dest, 0, 48);
            native.CopyTextureRegion(
                &D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&readback),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                Width: 1,
                                Height: 1,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                },
                0,
                0,
                0,
                &D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&target),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: 0,
                    },
                },
                None,
            );
        }

        // SAFETY: these two predicate values fit in the guest buffer. Write
        // after recording so only a submission-time fill observes them.
        unsafe { predicate_data.cast::<[u64; 2]>().write_unaligned([0, 1]) };
        host.close();
        device.execute(&[&host]);
        // SAFETY: execution has finished and the readback contains 512 bytes.
        unsafe {
            device.device.GetDeviceRemovedReason().unwrap();
            let mut mapped = std::ptr::null_mut();
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE { Begin: 0, End: 304 }),
                    Some(&mut mapped),
                )
                .unwrap();
            let bytes = std::slice::from_raw_parts(mapped.cast::<u8>(), 304);
            assert_eq!(&bytes[..4], &[255, 0, 0, 255]);
            assert_eq!(&bytes[256..272], &[0x11; 16], "zero skips the copy");
            assert_eq!(&bytes[272..288], &[0x22; 16], "one allows the copy");
            assert_eq!(&bytes[288..304], &[0x33; 16], "disabling allows the copy");
            readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        }

        fn release_native(object: impl Interface) -> u32 {
            // SAFETY: all COM vtables begin with IUnknown. Release consumes the owned reference.
            unsafe { (object.assume_vtable::<IUnknown>().Release)(object.into_raw()) }
        }
        let native = native.clone();
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
        assert_eq!(release(predicate), 0);
        assert_eq!(release_native(native), 0);
        for resource in [target, dest, readback, upload] {
            assert_eq!(release_native(resource), 0);
        }
    }

    #[test]
    fn discard_resource_slot_is_stable() {
        assert_eq!(LIST_FUNCTIONS.0[55], discard_resource as *const ());
        assert_eq!(NEWER_LIST_FUNCTIONS.0[55], discard_resource as *const ());
    }

    #[test]
    fn discard_region_validation() {
        let rect = Rect {
            left: 1,
            top: 1,
            right: 4,
            bottom: 4,
        };
        let valid = DiscardRegion {
            num_rects: 1,
            rects: &rect,
            first_subresource: 1,
            num_subresources: 1,
        };
        let whole_subresource = DiscardRegion {
            num_rects: 0,
            rects: std::ptr::null(),
            ..valid
        };
        let check = |region: Option<&DiscardRegion>, dimension, mips, slices, planes| {
            // SAFETY: each non-null rectangle pointer names one live rectangle.
            unsafe { valid_discard_region(region, dimension, mips, slices, planes, [8, 8]) }
        };
        assert!(check(None, 3, 2, 3, 1));
        assert!(check(Some(&valid), 3, 2, 3, 1));
        assert!(!check(Some(&valid), 2, 2, 3, 1)); // 1D subresources
        assert!(!check(Some(&valid), 4, 2, 3, 1)); // 3D subresources
        assert!(check(Some(&whole_subresource), 4, 2, 3, 1));
        assert!(check(Some(&whole_subresource), 3, 1, 1, 2)); // stencil plane
        assert!(!check(Some(&whole_subresource), 3, 1, 1, 1));

        for (first, count) in [(5, 2), (6, 1), (u32::MAX, 2), (1, u32::MAX), (1, 0)] {
            let bad_range = DiscardRegion {
                first_subresource: first,
                num_subresources: count,
                ..whole_subresource
            };
            assert!(!check(Some(&bad_range), 3, 2, 3, 1));
        }
        let last_slice = DiscardRegion {
            first_subresource: 5,
            ..whole_subresource
        };
        assert!(check(Some(&last_slice), 3, 2, 3, 1));
        assert!(!check(Some(&last_slice), 4, 2, 3, 1)); // depth is not an array size

        let null_rects = DiscardRegion {
            rects: std::ptr::null(),
            ..valid
        };
        assert!(!check(Some(&null_rects), 3, 2, 3, 1));
        let different_mips = DiscardRegion {
            num_subresources: 2,
            ..valid
        };
        assert!(!check(Some(&different_mips), 3, 2, 3, 1));
        assert!(check(Some(&different_mips), 3, 1, 3, 1));
        for right in [0, 1, 5] {
            let rect = Rect { right, ..rect };
            let bad_rect = DiscardRegion {
                rects: &rect,
                ..valid
            };
            assert!(!check(Some(&bad_rect), 3, 2, 3, 1));
        }
    }

    #[test]
    fn discard_requires_matching_state_and_flags() {
        for (state, flag) in [(0x4, 1), (0x10, 2), (0x8, 4)] {
            assert!(discard_state_allowed(state, flag));
            assert!(discard_state_allowed(state, flag | 0x20)); // simultaneous access
            assert!(!discard_state_allowed(state, 0x7 ^ flag));
            assert!(!discard_state_allowed(state | 0x80, flag));
        }
        for state in [0, 0x400, 0x80] {
            assert!(!discard_state_allowed(state, 0x7));
        }
    }

    #[cfg(windows)]
    #[test]
    fn discard_resource_executes_on_guest_queue() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows::Win32::Graphics::Dxgi::{
            CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1, IDXGIFactory4,
        };

        let Some(host) = crate::host::host() else {
            eprintln!("skipped live discard: no host D3D12 device");
            return;
        };
        // SAFETY: plain DXGI queries for the device the guest queue uses.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let adapter: IDXGIAdapter1 = factory
                .EnumAdapterByLuid(host.device.GetAdapterLuid())
                .unwrap();
            let desc = adapter.GetDesc1().unwrap();
            let name = String::from_utf16_lossy(&desc.Description);
            eprintln!("live discard adapter: {}", name.trim_end_matches('\0'));
        }

        let null = std::ptr::null();
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let resource_iid = guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let make_resource = |desc: D3D12_RESOURCE_DESC| {
            let mut resource = null;
            assert_eq!(
                crate::resource::create_committed(
                    null,
                    (&raw const heap).cast(),
                    0,
                    (&raw const desc).cast(),
                    0,
                    null.cast(),
                    &resource_iid,
                    &mut resource,
                ),
                S_OK
            );
            resource
        };
        let make_texture = |format, flags| {
            let resource = make_resource(D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 8,
                Height: 8,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: flags,
                ..Default::default()
            });
            assert!(
                crate::resource::host_resource(resource).is_some(),
                "missing host texture for {format:?}"
            );
            resource
        };
        let rt = make_texture(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        );
        let ds = make_texture(
            DXGI_FORMAT_D24_UNORM_S8_UINT,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        );
        let uav = make_texture(
            DXGI_FORMAT_R32_UINT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        );
        let srv = make_texture(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE);
        let buffer = make_resource(D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        });
        assert!(crate::resource::buffer_bytes(buffer).is_some());

        let (mut queue, mut allocator, mut list) = (null, null, null);
        let queue_iid = guid(
            0x0ec870a6,
            0x5d7e,
            0x4c22,
            [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
        );
        let queue_desc = [0_u32; 4];
        assert_eq!(
            crate::queue::create(null, queue_desc.as_ptr().cast(), &queue_iid, &mut queue),
            S_OK
        );
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        assert_eq!(
            create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
            S_OK
        );
        let held = host_list(list).unwrap();
        let host_list = &*held;
        let discard = slot::<extern "system" fn(This, This, *const DiscardRegion)>(list, 0x1b8);
        discard(list, null, null.cast());
        discard(list, buffer, null.cast());
        ensure_state(
            host_list,
            srv,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 as u32,
        );
        discard(list, srv, null.cast());
        discard(list, rt, null.cast()); // no state established by this list yet

        ensure_state(host_list, rt, D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32);
        discard(list, rt, null.cast());
        let rect = Rect {
            left: 1,
            top: 2,
            right: 5,
            bottom: 6,
        };
        discard(
            list,
            rt,
            &DiscardRegion {
                num_rects: 1,
                rects: &rect,
                first_subresource: 0,
                num_subresources: 1,
            },
        );
        let mut descriptor = [0_u64; 14];
        let handle = descriptor.as_mut_ptr() as u64;
        crate::descriptor::create_rtv(null, rt, std::ptr::null(), handle);
        let clear =
            slot::<extern "system" fn(This, u64, *const [f32; 4], u32, *const Rect)>(list, 0x1a0);
        clear(list, handle, &[0.25, 0.5, 0.75, 1.0], 0, std::ptr::null());

        ensure_state(host_list, ds, D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32);
        for first_subresource in [0, 1] {
            discard(
                list,
                ds,
                &DiscardRegion {
                    num_rects: 0,
                    rects: std::ptr::null(),
                    first_subresource,
                    num_subresources: 1,
                },
            );
        }
        ensure_state(
            host_list,
            uav,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32,
        );
        discard(list, uav, null.cast());

        assert_eq!(
            slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list),
            S_OK
        );
        assert_eq!(host.log_messages(), None);
        slot::<extern "system" fn(This, u32, *const This)>(queue, 0x50)(queue, 1, &list);
        // SAFETY: the guest queue waits for submission and the device is live.
        unsafe { host.device.GetDeviceRemovedReason().unwrap() };

        for object in [list, allocator, queue, rt, ds, uav, srv, buffer] {
            assert_eq!(
                slot::<extern "system" fn(This) -> u32>(object, 0x10)(object),
                0
            );
        }
    }

    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    #[ignore = "requires D3D12"]
    fn adjacent_waits_sample_at_execution_and_hold_after_queue_release() {
        use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
        let _host = crate::host::host().expect("D3D12 host");
        let null = std::ptr::null();
        let (queue, _) = crate::queue::test_queue();
        let (mut allocator, mut list) = (null, null);
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        assert_eq!(
            create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
            S_OK
        );
        // Read the high dword of a pair, aligned to four bytes.
        #[repr(align(8))]
        struct Pair([AtomicU32; 2]);
        let words = Pair([AtomicU32::new(u32::MAX), AtomicU32::new(0xab10)]);
        let at = words.0[1].as_ptr() as u64;
        let second = AtomicU64::new(1 << 63);
        let done = AtomicU64::new(0);
        type Wait32 = extern "system" fn(This, u64, u32, u32, u32, u32);
        // SAFETY: this list was created above and starts with its method table.
        let table = unsafe { *list.cast::<*const *const ()>() };
        let index = if table == NEWER_LIST_FUNCTIONS.0.as_ptr() {
            newer_slot(71)
        } else {
            71
        };
        slot::<Wait32>(list, index * 8)(list, at, 3, 0x10, 0xff, 0);
        wait64(list, second.as_ptr() as u64, 5, (1 << 63) - 1, 0);
        let waits = prefixes(list);
        assert_eq!(waits.len(), 2);
        assert!(waits.iter().all(|prefix| prefix.list.is_none()));
        write64(list, done.as_ptr() as u64, 1, 0, 0);
        assert_eq!(close(list), S_OK);
        words.0[1].store(0xab00, Ordering::Release);
        second.store(0, Ordering::Release);
        slot::<extern "system" fn(This, u32, *const This)>(queue, 0x50)(queue, 1, &list);
        assert_eq!(done.load(Ordering::Acquire), 0);
        for object in [list, allocator, queue] {
            slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
        }
        Written::Value(0xcd10).write(at as *mut u8, 4).run();
        assert_eq!(done.load(Ordering::Acquire), 0);
        Written::Value(1 << 63)
            .write(second.as_ptr().cast(), 8)
            .run();
        assert_eq!(done.load(Ordering::Acquire), 1);
    }

    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    #[ignore = "requires D3D12; set VICTORY_D3D12_WARP=1 for the software adapter"]
    fn wait64_orders_two_guest_queues() {
        for producer_first in [true, false] {
            wait_case(7, 0, 1, 2, producer_first, false, false);
        }
    }

    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    #[ignore = "requires D3D12; set VICTORY_D3D12_WARP=1 for the software adapter"]
    fn wait64_in_the_middle_preserves_prefix_and_compares_full_words() {
        let reference = 0x1_0000_0001;
        for producer_first in [true, false] {
            for separate_submit in [true, false] {
                // Equality must reject a larger word with identical low bits.
                wait_case(
                    3,
                    0x2_0000_0001,
                    reference,
                    reference,
                    producer_first,
                    true,
                    separate_submit,
                );
                // A greater low word alone is insufficient. Publishing a value
                // with bit 63 set must satisfy the unsigned comparison.
                wait_case(
                    7,
                    u64::from(u32::MAX),
                    reference,
                    1 << 63,
                    producer_first,
                    true,
                    separate_submit,
                );
            }
        }
    }

    #[cfg(all(windows, feature = "diagnostics"))]
    fn wait_case(
        cmp: u32,
        initial: u64,
        reference: u64,
        publish: u64,
        producer_first: bool,
        mid_list: bool,
        separate_submit: bool,
    ) {
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::time::{Duration, Instant};
        use windows::Win32::Graphics::Dxgi::{
            CreateDXGIFactory2, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIAdapter1, IDXGIFactory4,
        };
        let host = crate::host::host().expect("D3D12 host initialization failed");
        // SAFETY: query the DXGI adapter of the actual device used for submission.
        let desc = unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(Default::default()).unwrap();
            let adapter: IDXGIAdapter1 = factory
                .EnumAdapterByLuid(host.device.GetAdapterLuid())
                .unwrap();
            adapter.GetDesc1().unwrap()
        };
        let software = desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0;
        assert_eq!(software, std::env::var_os("VICTORY_D3D12_WARP").is_some());
        let name_len = desc
            .Description
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(desc.Description.len());
        eprintln!(
            "D3D12: {}",
            String::from_utf16_lossy(&desc.Description[..name_len])
        );
        type Write = extern "system" fn(This, u64, u64, u32, u32);
        type Wait = extern "system" fn(This, u64, u32, u64, u32);
        type CopyBytes = extern "system" fn(This, u64, u64, u64, u32);
        type Submit = extern "system" fn(This, u32, *const This);
        type Close = extern "system" fn(This) -> HRESULT;
        type Release = extern "system" fn(This) -> u32;
        let null = std::ptr::null();
        let make_pair = || {
            let (mut queue, mut allocator, mut list) = (null, null, null);
            // QueueDescX has four u32 fields. All zero selects a direct queue.
            let direct = [0u32; 4];
            assert_eq!(
                crate::queue::create_x(null, direct.as_ptr().cast(), &PAGEABLE_IIDS[0], &mut queue),
                S_OK
            );
            assert_eq!(
                create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
                S_OK
            );
            assert_eq!(
                create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
                S_OK
            );
            assert!(host_list(list).is_some(), "no host list");
            (queue, allocator, list)
        };
        let offset = |list: This, index: usize| {
            // SAFETY: our list starts with its method table.
            let table = unsafe { *list.cast::<*const *const ()>() };
            if table == NEWER_LIST_FUNCTIONS.0.as_ptr() {
                newer_slot(index) * 8
            } else {
                index * 8
            }
        };

        let producer = make_pair();
        let consumer = make_pair();
        let mut follower = null;
        assert_eq!(
            create_list(null, 0, 0, consumer.1, null, &LIST_IIDS[1], &mut follower),
            S_OK
        );
        const SENTINEL: u64 = 0xface_feed;
        let (mut payload, mut counter, mut result) = (0u64, initial, SENTINEL);
        let mut copied_marker = SENTINEL;
        let following = AtomicU64::new(0);
        let (source, source_ptr) = host.upload_buffer(8).unwrap();
        let (native_result, native_ptr) = host.shared_buffer(16).unwrap();
        // SAFETY: both resources are mapped here and outlive the final completion marker.
        unsafe {
            source_ptr.cast::<u64>().write(0x1234);
            native_ptr.write_bytes(0, 16);
        }
        let gpu_copy = |offset| {
            let segment = host_list(consumer.2).unwrap();
            // SAFETY: both buffers are live and contain the full 8-byte range.
            unsafe {
                segment
                    .list
                    .CopyBufferRegion(&native_result, offset, &source, 0, 8)
            };
        };
        let before = AtomicU64::new(0);
        let after = AtomicU64::new(0);
        let write = slot::<Write>(producer.2, offset(producer.2, 70));
        write(producer.2, (&raw mut payload) as u64, 0x5a55a11c, 0, 0);
        write(producer.2, (&raw mut counter) as u64, publish, 0, 0);
        let consumer_write = slot::<Write>(consumer.2, offset(consumer.2, 70));
        if mid_list {
            gpu_copy(0);
            consumer_write(consumer.2, before.as_ptr() as u64, 1, 0, 0);
        }
        let wait = slot::<Wait>(consumer.2, offset(consumer.2, 72));
        wait(consumer.2, (&raw mut counter) as u64, cmp, reference, 0);
        if mid_list {
            gpu_copy(8);
        }
        slot::<CopyBytes>(consumer.2, offset(consumer.2, 60))(
            consumer.2,
            (&raw mut result) as u64,
            (&raw mut payload) as u64,
            8,
            0,
        );
        consumer_write(consumer.2, after.as_ptr() as u64, 1, 0, 0);
        // This copy is performed during host preparation. Its input is written
        // only when the consumer's native suffix has completed.
        slot::<CopyBytes>(follower, offset(follower, 60))(
            follower,
            (&raw mut copied_marker) as u64,
            after.as_ptr() as u64,
            8,
            0,
        );
        slot::<Write>(follower, offset(follower, 70))(follower, following.as_ptr() as u64, 1, 0, 0);
        assert_eq!(slot::<Close>(follower, 0x48)(follower), S_OK);
        assert_eq!(slot::<Close>(producer.2, 0x48)(producer.2), S_OK);
        assert_eq!(slot::<Close>(consumer.2, 0x48)(consumer.2), S_OK);
        let submit = |queue, lists: &[This]| {
            slot::<Submit>(queue, 0x50)(queue, lists.len() as u32, lists.as_ptr());
        };
        let submit_consumer = || {
            if separate_submit {
                submit(consumer.0, &[consumer.2]);
                submit(consumer.0, &[follower]);
            } else {
                submit(consumer.0, &[consumer.2, follower]);
            }
        };
        let mut while_waiting = None;
        let mut native_before_signal = None;
        if producer_first {
            submit(producer.0, &[producer.2]);
            submit_consumer();
        } else {
            submit_consumer();
            // Both guest lists and all buffers remain live past completion.
            while_waiting = Some((
                before.load(Ordering::Acquire),
                result,
                after.load(Ordering::Acquire),
                following.load(Ordering::Acquire),
                copied_marker,
            ));
            if mid_list {
                // SAFETY: the producer has not been submitted; the prefix has finished.
                native_before_signal = Some(unsafe { native_ptr.cast::<[u64; 2]>().read() });
                // The original suffix must survive an immediate guest reset.
                assert_eq!(reset(consumer.2, consumer.1, null), S_OK);
            }
            submit(producer.0, &[producer.2]);
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        while following.load(Ordering::Acquire) != 1 {
            assert!(Instant::now() < deadline, "consumer did not finish");
            std::thread::yield_now();
        }
        slot::<Release>(follower, 0x10)(follower);
        for (queue, allocator, list) in [consumer, producer] {
            for object in [list, allocator, queue] {
                slot::<Release>(object, 0x10)(object);
            }
        }
        if mid_list {
            // SAFETY: the end-of-pipe marker above follows the native copy.
            assert_eq!(unsafe { native_ptr.cast::<[u64; 2]>().read() }, [0x1234; 2]);
        }
        if let Some(prefix) = native_before_signal {
            assert_eq!(prefix, [0x1234, 0]);
        }
        if let Some(snapshot) = while_waiting {
            assert_eq!(snapshot, (u64::from(mid_list), SENTINEL, 0, 0, SENTINEL));
        }
        assert_eq!(after.load(Ordering::Acquire), 1);
        assert_eq!(
            copied_marker, 1,
            "following list prepared before suffix completed"
        );
        assert_eq!((counter, payload), (publish, 0x5a55a11c));
        assert_eq!(result, payload, "producer_first={producer_first}");
    }

    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn deferred_copy_latches_a_wait_before_a_later_overwrite() {
        use crate::fence::{MemoryWait, Operand, Predicate};
        use crate::timeline::{Op, Timeline};
        use std::sync::Arc;
        use std::sync::atomic::{AtomicU64, Ordering};
        crate::host::host().expect("D3D12");
        for memory_to_memory in [false, true] {
            let (queue, _) = crate::queue::test_queue();
            let null = std::ptr::null();
            let (mut allocator, mut list) = (null, null);
            assert_eq!(
                create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
                S_OK
            );
            assert_eq!(
                create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
                S_OK
            );
            let word = AtomicU64::new(0);
            let first = AtomicU64::new(1);
            let second = AtomicU64::new(2);
            let consumer = Arc::new(Timeline::default());
            let (tx, rx) = std::sync::mpsc::channel();
            consumer.submit_batch([
                Op::Memory(MemoryWait::new(Predicate {
                    address: word.as_ptr() as usize,
                    operand: Operand::Qword,
                    comparison: 3,
                    reference: 1,
                })),
                Op::Run(Box::new(move || tx.send(()).unwrap())),
            ]);
            for src in [&first, &second] {
                if memory_to_memory {
                    copy_memory(list, word.as_ptr() as u64, src.as_ptr() as u64, 8, 0);
                } else {
                    host_list(list).unwrap().defer_copy(
                        word.as_ptr().cast(),
                        src.as_ptr().cast(),
                        8,
                    );
                }
            }
            assert_eq!(close(list), S_OK);
            slot::<extern "system" fn(This, u32, *const This)>(queue, 0x50)(queue, 1, &list);
            assert_eq!(word.load(Ordering::Acquire), 2);
            rx.recv_timeout(std::time::Duration::from_secs(2))
                .expect("copy lost EQ(1)");
            for o in [list, allocator, queue] {
                slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
            }
        }
    }

    #[test]
    fn every_inline_command_falls_back_to_the_table() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        let hr = create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list);
        assert_eq!(hr, S_OK);
        // What the title's inline draw checks: put < draw limit.
        // SAFETY: the list is 0x560 bytes.
        let (put, draw_limit, api_limit) = unsafe {
            let at = |o: usize| list.cast::<u8>().add(o).cast::<u64>().read();
            (at(0x18), at(0x28), at(0x30))
        };
        assert!(put >= draw_limit && put >= api_limit);
        // The console's ID3D12GraphicsCommandList6, as the title asks.
        let mut same = null;
        assert_eq!(list_query(list, &LIST_IIDS[7], &mut same), S_OK);
        assert_eq!(same, list);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x10)(list), 1);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x40)(list), 0);
        assert_eq!(
            slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list),
            S_OK
        );
        // List-owned upload memory: aligned, writable, gone at reset.
        let p = allocate_upload(list, 40, 0x100);
        assert!(!p.is_null() && (p as usize).is_multiple_of(0x100));
        // SAFETY: 40 bytes were handed out.
        unsafe { p.write_bytes(0xab, 40) };
        assert!(
            allocate_upload(list, 8, 0x30).is_null(),
            "not a power of two"
        );
        assert_eq!(reset(list, allocator, null), S_OK);
        // SAFETY: the list is ours.
        let uploads = unsafe { &(*list.cast::<List>()).uploads };
        assert!(uploads.lock().unwrap().is_empty());
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }

    /// An offset near `u64::MAX` must not overflow and write outside the
    /// query destination buffer.
    #[test]
    fn resolve_queries_rejects_overflowing_offset() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        assert_eq!(
            create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
            S_OK
        );
        let buffer = crate::resource::test_buffer(64);
        // Used to overflow `offset + count * 8` (panic in debug, wrap in release).
        resolve_queries(list, null, 0, 0, 2, buffer, u64::MAX - 8);
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        for object in [buffer, list, allocator] {
            assert_eq!(release(object), 0);
        }
    }

    fn new_newer_list(allocator: This) -> This {
        let mut out = std::ptr::null();
        let list = Box::new(List {
            object: Object::new(&NEWER_LIST_FUNCTIONS),
            kind: 0,
            put: [0; 5],
            reserved: [0; 64],
            graphics_root_headers: [0; 128],
            compute_root_headers: [0; 128],
            pipeline_shadow: [0; 8],
            newer: [0; 256],
            uploads: Default::default(),
            #[cfg(windows)]
            host: std::sync::Mutex::new(
                crate::host::host()
                    .and_then(|h| h.new_list().ok())
                    .map(std::sync::Arc::new),
            ),
            #[cfg(windows)]
            state: Default::default(),
            #[cfg(windows)]
            prefixes: Default::default(),
            #[cfg(windows)]
            recorded: Default::default(),
        });
        let hr = object::hand_out(LIST, list, &LIST_IIDS[1], &LIST_IIDS, &mut out);
        assert_eq!(hr, S_OK);
        let _ = allocator;
        out
    }

    #[test]
    fn enhanced_layout_mapping_and_abi() {
        assert_eq!(size_of::<BarrierGroup>(), 16);
        assert_eq!(size_of::<TextureBarrier>(), 64);

        let expected: &[(u32, Option<u32>)] = &[
            (0, Some(0)),
            (1, Some(0x40 | 0x80 | 0x800)),
            (2, Some(0x4)),
            (3, Some(0x8)),
            (4, Some(0x10)),
            (5, Some(0x20)),
            (6, Some(0x40 | 0x80)),
            (7, Some(0x800)),
            (8, Some(0x400)),
            (9, Some(0x2000)),
            (10, Some(0x1000)),
            (11, Some(0x100_0000)),
            (12, None),
            (13, None),
            (14, None),
            (15, None),
            (16, None),
            (17, None),
            (18, Some(0)),
            (19, Some(0x40 | 0x80 | 0x800)),
            (20, Some(0x8)),
            (21, Some(0x40 | 0x80)),
            (22, Some(0x800)),
            (23, Some(0x400)),
            (24, Some(0)),
            (25, Some(0x40 | 0x80 | 0x800)),
            (26, Some(0x8)),
            (27, Some(0x40 | 0x80)),
            (28, Some(0x800)),
            (29, Some(0x400)),
            (30, Some(0)),
            (31, None),
            (u32::MAX, None),
        ];
        for &(layout, state) in expected {
            assert_eq!(enhanced_layout_state(layout), state, "layout {layout}");
        }

        #[cfg(windows)]
        {
            use windows::Win32::Graphics::Direct3D12::*;
            assert_eq!(size_of::<BarrierGroup>(), size_of::<D3D12_BARRIER_GROUP>());
            assert_eq!(
                size_of::<TextureBarrier>(),
                size_of::<D3D12_TEXTURE_BARRIER>()
            );
            assert_eq!(
                offset_of!(TextureBarrier, resource),
                offset_of!(D3D12_TEXTURE_BARRIER, pResource)
            );
            let generic_read = (D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE
                | D3D12_RESOURCE_STATE_COPY_SOURCE)
                .0 as u32;
            let legacy: &[(D3D12_BARRIER_LAYOUT, Option<u32>)] = &[
                (
                    D3D12_BARRIER_LAYOUT_COMMON,
                    Some(D3D12_RESOURCE_STATE_COMMON.0 as u32),
                ),
                (
                    D3D12_BARRIER_LAYOUT_PRESENT,
                    Some(D3D12_RESOURCE_STATE_PRESENT.0 as u32),
                ),
                (
                    D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON,
                    Some(D3D12_RESOURCE_STATE_COMMON.0 as u32),
                ),
                (
                    D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON,
                    Some(D3D12_RESOURCE_STATE_COMMON.0 as u32),
                ),
                (
                    D3D12_BARRIER_LAYOUT_VIDEO_QUEUE_COMMON,
                    Some(D3D12_RESOURCE_STATE_COMMON.0 as u32),
                ),
                (D3D12_BARRIER_LAYOUT_GENERIC_READ, Some(generic_read)),
                (
                    D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ,
                    Some(generic_read),
                ),
                (
                    D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ,
                    Some(generic_read),
                ),
                (
                    D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                    Some(D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32),
                ),
                (
                    D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                    Some(D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32),
                ),
                (
                    D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS,
                    Some(D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32),
                ),
                (
                    D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS,
                    Some(D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32),
                ),
                (
                    D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
                    Some(D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32),
                ),
                (
                    D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ,
                    Some(D3D12_RESOURCE_STATE_DEPTH_READ.0 as u32),
                ),
                (
                    D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                    Some(D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE.0 as u32),
                ),
                (
                    D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE,
                    Some(D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE.0 as u32),
                ),
                (
                    D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE,
                    Some(D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE.0 as u32),
                ),
                (
                    D3D12_BARRIER_LAYOUT_COPY_SOURCE,
                    Some(D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32),
                ),
                (
                    D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_SOURCE,
                    Some(D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32),
                ),
                (
                    D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE,
                    Some(D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32),
                ),
                (
                    D3D12_BARRIER_LAYOUT_COPY_DEST,
                    Some(D3D12_RESOURCE_STATE_COPY_DEST.0 as u32),
                ),
                (
                    D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_DEST,
                    Some(D3D12_RESOURCE_STATE_COPY_DEST.0 as u32),
                ),
                (
                    D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST,
                    Some(D3D12_RESOURCE_STATE_COPY_DEST.0 as u32),
                ),
                (
                    D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE,
                    Some(D3D12_RESOURCE_STATE_RESOLVE_SOURCE.0 as u32),
                ),
                (
                    D3D12_BARRIER_LAYOUT_RESOLVE_DEST,
                    Some(D3D12_RESOURCE_STATE_RESOLVE_DEST.0 as u32),
                ),
                (
                    D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE,
                    Some(D3D12_RESOURCE_STATE_SHADING_RATE_SOURCE.0 as u32),
                ),
                (D3D12_BARRIER_LAYOUT_UNDEFINED, None),
                (D3D12_BARRIER_LAYOUT_VIDEO_DECODE_READ, None),
                (D3D12_BARRIER_LAYOUT_VIDEO_DECODE_WRITE, None),
                (D3D12_BARRIER_LAYOUT_VIDEO_PROCESS_READ, None),
                (D3D12_BARRIER_LAYOUT_VIDEO_PROCESS_WRITE, None),
                (D3D12_BARRIER_LAYOUT_VIDEO_ENCODE_READ, None),
                (D3D12_BARRIER_LAYOUT_VIDEO_ENCODE_WRITE, None),
            ];
            for &(layout, state) in legacy {
                assert_eq!(enhanced_layout_state(layout.0 as u32), state, "{layout:?}");
            }
        }

        // Null / zero-count / null-pointer groups are safe no-ops.
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let list = new_newer_list(allocator);
        type BarrierFn = extern "system" fn(This, u32, *const BarrierGroup);
        let call_barrier = slot::<BarrierFn>(list, 0x490);
        call_barrier(null, 1, std::ptr::null());
        call_barrier(list, 0, std::ptr::null());
        call_barrier(list, 1, std::ptr::null());
        let null_ptr_group = BarrierGroup {
            kind: 1,
            count: 2,
            barriers: std::ptr::null(),
        };
        let zero_count_group = BarrierGroup {
            kind: 1,
            count: 0,
            barriers: (&raw const null_ptr_group).cast(),
        };
        let null_tex_barrier = TextureBarrier {
            sync_before: 0,
            sync_after: 0,
            access_before: 0,
            access_after: 0,
            layout_before: 0,
            layout_after: 7,
            resource: null,
            subresources: [0; 6],
            flags: 0,
            _pad: 0,
        };
        let null_res_group = BarrierGroup {
            kind: 1,
            count: 1,
            barriers: (&raw const null_tex_barrier).cast(),
        };
        let groups = [null_ptr_group, zero_count_group, null_res_group];
        call_barrier(list, groups.len() as u32, groups.as_ptr());
        assert_eq!(
            slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list),
            S_OK
        );
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }

    #[cfg(windows)]
    #[test]
    fn enhanced_texture_barrier_transitions_and_propagates_across_lists() {
        use std::sync::{Arc, Mutex, atomic::Ordering};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC,
        };

        let Some(host) = crate::host::host() else {
            return;
        };
        // Clear any messages from earlier tests before capturing.
        let _ = host.log_messages();

        #[derive(Clone, Default)]
        struct ErrorCapture(Arc<Mutex<Vec<String>>>);

        impl tracing::Subscriber for ErrorCapture {
            fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
                *metadata.level() <= tracing::Level::WARN
            }
            fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
                tracing::span::Id::from_u64(1)
            }
            fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
            fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
            fn event(&self, event: &tracing::Event<'_>) {
                struct Visitor {
                    severity: Option<i64>,
                    message: Option<String>,
                }
                impl tracing::field::Visit for Visitor {
                    fn record_i64(&mut self, field: &tracing::field::Field, value: i64) {
                        if field.name() == "severity" {
                            self.severity = Some(value);
                        }
                    }
                    fn record_debug(
                        &mut self,
                        field: &tracing::field::Field,
                        value: &dyn std::fmt::Debug,
                    ) {
                        if field.name() == "message" {
                            self.message = Some(format!("{value:?}"));
                        }
                    }
                }
                let mut v = Visitor {
                    severity: None,
                    message: None,
                };
                event.record(&mut v);
                if let (Some(sev), Some(msg)) = (v.severity, v.message)
                    && msg.starts_with("D3D12:")
                    && sev <= i64::from(D3D12_MESSAGE_SEVERITY_ERROR.0)
                {
                    self.0.lock().unwrap().push(msg);
                }
            }
            fn enter(&self, _: &tracing::span::Id) {}
            fn exit(&self, _: &tracing::span::Id) {}
        }

        let errors = ErrorCapture::default();
        let subscriber = errors.clone();
        tracing::subscriber::with_default(subscriber, || {
            let null = std::ptr::null();
            let resource_iid = guid(
                0x696442be,
                0xa72e,
                0x4059,
                [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
            );
            let queue_iid = guid(
                0x0ec870a6,
                0x5d7e,
                0x4c22,
                [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
            );

            assert_eq!(size_of::<D3D12_HEAP_PROPERTIES>(), 20);
            assert_eq!(size_of::<D3D12_RESOURCE_DESC>(), 56);
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let tex_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Alignment: 0,
                Width: 4,
                Height: 4,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
                    | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            };
            let mut tex = null;
            assert_eq!(
                crate::resource::create_committed(
                    null,
                    (&raw const heap).cast(),
                    0,
                    (&raw const tex_desc).cast(),
                    0,
                    null.cast(),
                    &resource_iid,
                    &mut tex,
                ),
                S_OK
            );
            let host_tex = crate::resource::host_resource(tex).unwrap();

            let mut rtv_slot = [0u64; 16];
            let rtv = rtv_slot.as_mut_ptr() as u64;
            crate::descriptor::create_rtv(null, tex, null.cast(), rtv);

            let mut queue = null;
            let queue_desc = [0u32; 4];
            assert_eq!(
                crate::queue::create(null, queue_desc.as_ptr().cast(), &queue_iid, &mut queue),
                S_OK
            );

            let mut allocator1 = null;
            assert_eq!(
                create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator1),
                S_OK
            );
            let list1 = new_newer_list(allocator1);

            let readback_heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_READBACK,
                ..Default::default()
            };
            let readback_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 1024,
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
            let mut readback: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a 1 KiB readback buffer.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &readback_heap,
                        D3D12_HEAP_FLAG_NONE,
                        &readback_desc,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut readback,
                    )
                    .unwrap();
            }
            let readback = readback.unwrap();

            let record_copy_to_readback = |list: This| {
                let host_list = host_list(list).unwrap();
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(readback.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                Width: 4,
                                Height: 4,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(host_tex.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: 0,
                    },
                };
                // SAFETY: an open host list and live resources.
                unsafe { host_list.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None) };
            };

            let read_pixel = || -> [u8; 4] {
                let mut mapped = std::ptr::null_mut();
                let read_range = D3D12_RANGE { Begin: 0, End: 4 };
                let written_range = D3D12_RANGE { Begin: 0, End: 0 };
                // SAFETY: execution waited for completion; readback buffer is 1 KiB.
                unsafe {
                    readback
                        .Map(0, Some(&read_range), Some(&mut mapped))
                        .unwrap();
                    let pixel = *(mapped.cast::<[u8; 4]>());
                    readback.Unmap(0, Some(&written_range));
                    pixel
                }
            };

            type BarrierFn = extern "system" fn(This, u32, *const BarrierGroup);
            type ExecuteFn = extern "system" fn(This, u32, *const This);
            let execute = slot::<ExecuteFn>(queue, 0x50);
            let tex_barrier = |sync_before: D3D12_BARRIER_SYNC,
                               sync_after: D3D12_BARRIER_SYNC,
                               access_before: D3D12_BARRIER_ACCESS,
                               access_after: D3D12_BARRIER_ACCESS,
                               layout_before: D3D12_BARRIER_LAYOUT,
                               layout_after: D3D12_BARRIER_LAYOUT|
             -> TextureBarrier {
                TextureBarrier {
                    sync_before: sync_before.0 as u32,
                    sync_after: sync_after.0 as u32,
                    access_before: access_before.0 as u32,
                    access_after: access_after.0 as u32,
                    layout_before: layout_before.0 as u32,
                    layout_after: layout_after.0 as u32,
                    resource: tex,
                    subresources: [0xffff_ffff, 0, 0, 0, 0, 0],
                    flags: 0,
                    _pad: 0,
                }
            };

            let unorm = |c: [u8; 4]| c.map(|b| f32::from(b) / 255.0);

            // 1. Basic transition: RENDER_TARGET -> COPY_SOURCE without ensure_state.
            clear_rtv(list1, rtv, &unorm([64, 128, 191, 255]), 0, null.cast());
            let b1 = tex_barrier(
                D3D12_BARRIER_SYNC_RENDER_TARGET,
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_ACCESS_RENDER_TARGET,
                D3D12_BARRIER_ACCESS_COPY_SOURCE,
                D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                D3D12_BARRIER_LAYOUT_COPY_SOURCE,
            );
            let g1 = BarrierGroup {
                kind: D3D12_BARRIER_TYPE_TEXTURE.0 as u32,
                count: 1,
                barriers: (&raw const b1).cast(),
            };
            slot::<BarrierFn>(list1, 0x490)(list1, 1, &g1);
            record_copy_to_readback(list1);
            assert_eq!(close(list1), S_OK);
            execute(queue, 1, &list1);
            assert!(host.log_messages().is_none());
            assert!(errors.0.lock().unwrap().is_empty());
            assert_eq!(read_pixel(), [64, 128, 191, 255]);

            // 2. Split-begin skipped, split-end transitions.
            assert_eq!(reset(list1, allocator1, null), S_OK);
            clear_rtv(list1, rtv, &unorm([128, 64, 255, 255]), 0, null.cast());
            let b_split_begin = tex_barrier(
                D3D12_BARRIER_SYNC_RENDER_TARGET,
                D3D12_BARRIER_SYNC_SPLIT,
                D3D12_BARRIER_ACCESS_RENDER_TARGET,
                D3D12_BARRIER_ACCESS_NO_ACCESS,
                D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                D3D12_BARRIER_LAYOUT_COPY_SOURCE,
            );
            let g_split_begin = BarrierGroup {
                kind: D3D12_BARRIER_TYPE_TEXTURE.0 as u32,
                count: 1,
                barriers: (&raw const b_split_begin).cast(),
            };
            slot::<BarrierFn>(list1, 0x490)(list1, 1, &g_split_begin);
            // Must still be in RENDER_TARGET so a raw RTV clear succeeds cleanly.
            // SAFETY: an open host list and live texture in RENDER_TARGET.
            unsafe {
                host_list(list1).unwrap().list.ClearRenderTargetView(
                    host.rtv(Some(host_tex), None),
                    &unorm([255, 128, 64, 255]),
                    None,
                );
            }
            let b_split_end = tex_barrier(
                D3D12_BARRIER_SYNC_SPLIT,
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_ACCESS_NO_ACCESS,
                D3D12_BARRIER_ACCESS_COPY_SOURCE,
                D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                D3D12_BARRIER_LAYOUT_COPY_SOURCE,
            );
            let g_split_end = BarrierGroup {
                kind: D3D12_BARRIER_TYPE_TEXTURE.0 as u32,
                count: 1,
                barriers: (&raw const b_split_end).cast(),
            };
            slot::<BarrierFn>(list1, 0x490)(list1, 1, &g_split_end);
            record_copy_to_readback(list1);
            assert_eq!(close(list1), S_OK);
            execute(queue, 1, &list1);
            assert!(host.log_messages().is_none());
            assert!(errors.0.lock().unwrap().is_empty());
            assert_eq!(read_pixel(), [255, 128, 64, 255]);

            // 3. Duplicate-texture transitions in one Barrier() call + UAV ordering.
            assert_eq!(reset(list1, allocator1, null), S_OK);
            clear_rtv(list1, rtv, &unorm([0, 255, 128, 255]), 0, null.cast());
            let dup = [
                tex_barrier(
                    D3D12_BARRIER_SYNC_RENDER_TARGET,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_ACCESS_RENDER_TARGET,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                    D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                ),
                tex_barrier(
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                    D3D12_BARRIER_LAYOUT_COPY_SOURCE,
                ),
            ];
            let g_dup = BarrierGroup {
                kind: D3D12_BARRIER_TYPE_TEXTURE.0 as u32,
                count: dup.len() as u32,
                barriers: dup.as_ptr().cast(),
            };
            slot::<BarrierFn>(list1, 0x490)(list1, 1, &g_dup);
            record_copy_to_readback(list1);
            assert_eq!(close(list1), S_OK);
            execute(queue, 1, &list1);
            assert!(host.log_messages().is_none());
            assert!(errors.0.lock().unwrap().is_empty());
            assert_eq!(read_pixel(), [0, 255, 128, 255]);

            // 4. Cross-list propagation via HostList::prelude.
            assert_eq!(reset(list1, allocator1, null), S_OK);
            let mut allocator2 = null;
            assert_eq!(
                create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator2),
                S_OK
            );
            let list2 = new_newer_list(allocator2);

            clear_rtv(list1, rtv, &unorm([191, 64, 128, 255]), 0, null.cast());
            let b_to_srv = tex_barrier(
                D3D12_BARRIER_SYNC_RENDER_TARGET,
                D3D12_BARRIER_SYNC_ALL_SHADING,
                D3D12_BARRIER_ACCESS_RENDER_TARGET,
                D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            );
            let g_to_srv = BarrierGroup {
                kind: D3D12_BARRIER_TYPE_TEXTURE.0 as u32,
                count: 1,
                barriers: (&raw const b_to_srv).cast(),
            };
            slot::<BarrierFn>(list1, 0x490)(list1, 1, &g_to_srv);
            assert_eq!(close(list1), S_OK);
            execute(queue, 1, &list1);
            assert_eq!(
                crate::resource::host_copy(tex)
                    .unwrap()
                    .state
                    .load(Ordering::Relaxed),
                0x40 | 0x80
            );

            let b_to_copy = tex_barrier(
                D3D12_BARRIER_SYNC_ALL_SHADING,
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                D3D12_BARRIER_ACCESS_COPY_SOURCE,
                D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                D3D12_BARRIER_LAYOUT_COPY_SOURCE,
            );
            let g_to_copy = BarrierGroup {
                kind: D3D12_BARRIER_TYPE_TEXTURE.0 as u32,
                count: 1,
                barriers: (&raw const b_to_copy).cast(),
            };
            slot::<BarrierFn>(list2, 0x490)(list2, 1, &g_to_copy);
            record_copy_to_readback(list2);
            assert_eq!(close(list2), S_OK);
            execute(queue, 1, &list2);
            assert!(host.log_messages().is_none());
            assert_eq!(
                crate::resource::host_copy(tex)
                    .unwrap()
                    .state
                    .load(Ordering::Relaxed),
                0x800
            );
            assert!(errors.0.lock().unwrap().is_empty());
            assert_eq!(read_pixel(), [191, 64, 128, 255]);

            let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
            assert_eq!(release(list2), 0);
            assert_eq!(release(allocator2), 0);
            assert_eq!(release(list1), 0);
            assert_eq!(release(allocator1), 0);
            assert_eq!(release(queue), 0);
            assert_eq!(release(tex), 0);
        });
    }

    #[test]
    fn command_list_dispatches_depth_bounds() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        let hr = create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list);
        assert_eq!(hr, S_OK);
        let slot_offset = if crate::device::newer() { 70 * 8 } else { 68 * 8 };
        let set_depth_bounds = slot::<extern "system" fn(This, f32, f32)>(list, slot_offset);
        set_depth_bounds(list, 0.125, 0.875);
        #[cfg(windows)]
        {
            // SAFETY: the list is ours.
            let state = unsafe { &(*list.cast::<List>()).state };
            assert_eq!(state.lock().unwrap().depth_bounds, (0.125, 0.875));
        }
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }

    fn non_host_list(newer: bool) -> This {
        let table = if newer {
            &NEWER_LIST_FUNCTIONS
        } else {
            &LIST_FUNCTIONS
        };
        Box::into_raw(Box::new(List {
            object: Object::new(table),
            kind: 0,
            put: [0; 5],
            reserved: [0; 64],
            graphics_root_headers: [0; 128],
            compute_root_headers: [0; 128],
            pipeline_shadow: [0; 8],
            newer: [0; 256],
            uploads: Default::default(),
            #[cfg(windows)]
            host: std::sync::Mutex::new(None),
            #[cfg(windows)]
            state: Default::default(),
            #[cfg(windows)]
            prefixes: Default::default(),
            #[cfg(windows)]
            recorded: Default::default(),
        }))
        .cast()
    }

    #[test]
    fn sync_is_safe_on_null_and_non_host_lists() {
        type SyncFn = extern "system" fn(This, u32, u32, u64, u64);
        type BarrierGroupsFn = extern "system" fn(This, u32, *const u8);

        let base = list_table(false);
        assert_eq!(base[129], sync as *const ());
        assert_eq!(base[130], sync as *const ());
        let newer = list_table(true);
        assert_eq!(newer[131], sync as *const ());
        assert_eq!(newer[132], sync as *const ());
        assert_eq!(newer[146], barrier_groups as *const ());

        sync(std::ptr::null(), 1, 2, 0x1000, 64);
        barrier_groups(std::ptr::null(), 1, std::ptr::null());

        for (is_newer, slots) in [(false, [129usize, 130]), (true, [131usize, 132])] {
            let list = non_host_list(is_newer);
            for slot_index in slots {
                let offset = slot_index * size_of::<*const ()>();
                slot::<SyncFn>(list, offset)(list, 0, 0, 0, 0);
                slot::<SyncFn>(list, offset)(list, 0x3, 0x1, 0xdead_beef, 256);
            }
            if is_newer {
                let offset = 146 * size_of::<*const ()>();
                slot::<BarrierGroupsFn>(list, offset)(list, 0, std::ptr::null());
                slot::<BarrierGroupsFn>(list, offset)(list, 2, std::ptr::null());
            }
            assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x10)(list), 0);
        }
    }

    #[cfg(windows)]
    #[test]
    fn sync_orders_dependent_compute_uav_dispatches() {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_SHADER_BYTECODE, ID3D12PipelineState,
            ID3D12RootSignature,
        };
        use windows::core::s;

        let Some(host) = crate::host::host() else {
            return;
        };

        const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), UAV(u0), UAV(u1)"
cbuffer Params : register(b0) { uint count; uint stage; };
RWByteAddressBuffer buf_a : register(u0);
RWByteAddressBuffer buf_b : register(u1);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    if (stage == 0u) {
        uint v = id.x ^ 0xA5A50001u;
        for (uint k = 0u; k < 32u; ++k) {
            v = v * 1664525u + 1013904223u;
        }
        buf_a.Store(id.x * 4u, v);
    } else if (stage == 1u) {
        uint rev = count - 1u - id.x;
        uint v = buf_a.Load(rev * 4u);
        buf_b.Store(id.x * 4u, v + 1u);
    } else if (stage == 2u) {
        uint rev = count - 1u - id.x;
        uint v = buf_b.Load(rev * 4u);
        buf_a.Store(id.x * 4u, v * 3u);
    } else {
        uint rev = count - 1u - id.x;
        uint v = buf_a.Load(rev * 4u);
        buf_b.Store(id.x * 4u, v ^ 0x55AA55AAu);
    }
}
"#;

        let mut code: Option<ID3DBlob> = None;
        let mut errors: Option<ID3DBlob> = None;
        // SAFETY: valid static HLSL source and entry-point/target names.
        let compiled = unsafe {
            D3DCompile(
                SOURCE.as_ptr().cast(),
                SOURCE.len(),
                s!("sync_ordering_test"),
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
            let msg = errors
                .map(|b| {
                    // SAFETY: the compiler error blob owns its bytes.
                    let slice = unsafe {
                        std::slice::from_raw_parts(
                            b.GetBufferPointer().cast::<u8>(),
                            b.GetBufferSize(),
                        )
                    };
                    String::from_utf8_lossy(slice).into_owned()
                })
                .unwrap_or_default();
            panic!("D3DCompile failed ({e}): {msg}");
        }
        let code = code.expect("compiled shader blob");
        // SAFETY: `code` owns valid DXBC bytes containing an embedded root signature.
        let (root, pso): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            let bytes = std::slice::from_raw_parts(
                code.GetBufferPointer().cast::<u8>(),
                code.GetBufferSize(),
            );
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, bytes).unwrap();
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
                .unwrap();
            (root, pso)
        };

        const COUNT: u32 = 65_536;
        const GROUPS: u32 = COUNT / 64;
        let bytes = u64::from(COUNT) * 4;
        let (buf_a, ptr_a) = host.shared_buffer(bytes).expect("shared buffer A");
        let (buf_b, ptr_b) = host.shared_buffer(bytes).expect("shared buffer B");
        // SAFETY: `ptr_a` and `ptr_b` point to `bytes` mapped bytes each.
        unsafe {
            ptr_a.write_bytes(0, bytes as usize);
            ptr_b.write_bytes(0, bytes as usize);
        }
        // SAFETY: live D3D12 buffer resources.
        let (gpu_a, gpu_b) =
            unsafe { (buf_a.GetGPUVirtualAddress(), buf_b.GetGPUVirtualAddress()) };

        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        assert_eq!(
            create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
            S_OK
        );
        let hl = host_list(list).expect("host list present when host GPU exists");

        // `device::tests::newer_device_levels_are_the_same_device` may flip
        // `device::newer()` in parallel, so inspect this list's own vtable.
        // SAFETY: `list` starts with `Object` whose first pointer is its vtable.
        let is_newer = unsafe {
            std::ptr::eq(
                *list.cast::<*const *const ()>(),
                NEWER_LIST_FUNCTIONS.0.as_ptr(),
            )
        };
        let (top_slot, bottom_slot) = if is_newer {
            (newer_slot(129), newer_slot(130))
        } else {
            (129, 130)
        };

        type SyncFn = extern "system" fn(This, u32, u32, u64, u64);
        let sync_top = slot::<SyncFn>(list, top_slot * size_of::<*const ()>());
        let sync_bottom = slot::<SyncFn>(list, bottom_slot * size_of::<*const ()>());

        // SAFETY: `hl.list` is an open list and `root`, `pso`, `buf_a`, `buf_b` outlive execution.
        unsafe {
            hl.list.SetComputeRootSignature(&root);
            hl.list.SetPipelineState(&pso);
            hl.list.SetComputeRootUnorderedAccessView(1, gpu_a);
            hl.list.SetComputeRootUnorderedAccessView(2, gpu_b);

            let p0 = [COUNT, 0u32];
            hl.list
                .SetComputeRoot32BitConstants(0, 2, p0.as_ptr().cast(), 0);
            hl.list.Dispatch(GROUPS, 1, 1);

            sync_top(list, 0, 0, 0, 0);

            let p1 = [COUNT, 1u32];
            hl.list
                .SetComputeRoot32BitConstants(0, 2, p1.as_ptr().cast(), 0);
            hl.list.Dispatch(GROUPS, 1, 1);

            sync_bottom(list, 0x1, 0x2, 0x1000, 64);

            let p2 = [COUNT, 2u32];
            hl.list
                .SetComputeRoot32BitConstants(0, 2, p2.as_ptr().cast(), 0);
            hl.list.Dispatch(GROUPS, 1, 1);

            // `count == 0` is a no-op; `count > 0` orders pass 3 after pass 2.
            barrier_groups(list, 0, std::ptr::null());
            barrier_groups(list, 1, std::ptr::null());

            let p3 = [COUNT, 3u32];
            hl.list
                .SetComputeRoot32BitConstants(0, 2, p3.as_ptr().cast(), 0);
            hl.list.Dispatch(GROUPS, 1, 1);
        }

        assert_eq!(
            slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list),
            S_OK
        );
        host.execute(&[&hl]);

        // SAFETY: `host.execute` waited for GPU completion; both mappings cover `COUNT` u32s.
        let (out_a, out_b) = unsafe {
            (
                std::slice::from_raw_parts(ptr_a.cast::<u32>(), COUNT as usize),
                std::slice::from_raw_parts(ptr_b.cast::<u32>(), COUNT as usize),
            )
        };
        for i in 0..COUNT {
            let mut v = i ^ 0xA5A5_0001;
            for _ in 0..32 {
                v = v.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            }
            let expected_a = v.wrapping_add(1).wrapping_mul(3);
            assert_eq!(
                out_a[i as usize], expected_a,
                "ordering mismatch in buf_a at {i}"
            );

            let rev = COUNT - 1 - i;
            let mut v_rev = rev ^ 0xA5A5_0001;
            for _ in 0..32 {
                v_rev = v_rev.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            }
            let expected_b = v_rev.wrapping_add(1).wrapping_mul(3) ^ 0x55AA_55AA;
            assert_eq!(
                out_b[i as usize], expected_b,
                "ordering mismatch in buf_b at {i}"
            );
        }

        assert_eq!(reset(list, allocator, null), S_OK);
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }

    /// Resetting or dropping a list whose submission is held behind a fence
    /// wait keeps its upload blocks alive until the submission runs, and
    /// recycles the detached host list back into the host's pool.
    #[cfg(windows)]
    #[test]
    fn pending_list_reset_and_drop_keep_uploads_and_recycle_host_list() {
        use windows::core::Interface;

        let Some(host) = crate::host::host() else {
            return;
        };
        type Sync = extern "system" fn(This, This, u64) -> HRESULT;
        type Execute = extern "system" fn(This, u32, *const This);
        let null = std::ptr::null();
        let (waits, sig_slot) = crate::queue::test_queue();
        let wait = slot::<Sync>(waits, sig_slot + 8);
        let signal = slot::<Sync>(waits, sig_slot);
        let execute = slot::<Execute>(waits, 0x50);
        let completed = |f: This| slot::<extern "system" fn(This) -> u64>(f, 0x40)(f);
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);

        let fence_iid = &crate::fence::FENCE_IIDS[0];
        let (mut ready, mut done) = (null, null);
        assert_eq!(
            crate::fence::create(null, 0, 0, fence_iid, &mut ready),
            S_OK
        );
        assert_eq!(crate::fence::create(null, 0, 0, fence_iid, &mut done), S_OK);

        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        assert_eq!(
            create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
            S_OK
        );

        // Hold the queue, record a copy from list upload memory, submit, then
        // reset the list while its submission is still waiting.
        assert_eq!(wait(waits, ready, 1), S_OK);
        let src1 = allocate_upload(list, 64, 16);
        assert!(!src1.is_null());
        // SAFETY: 64 bytes handed out above.
        unsafe { src1.write_bytes(0x3c, 64) };
        let mut dst1 = [0u8; 64];
        copy_memory(list, dst1.as_mut_ptr() as u64, src1 as u64, 64, 0);
        assert_eq!(close(list), S_OK);
        let raw1 = host_list(list).unwrap().list.as_raw() as usize;
        execute(waits, 1, &list);
        assert_eq!(signal(waits, done, 1), S_OK);
        assert_eq!(reset(list, allocator, null), S_OK);
        let raw2 = host_list(list).unwrap().list.as_raw() as usize;
        assert_ne!(raw2, raw1, "reset must detach from the pending host list");
        assert_eq!(dst1, [0u8; 64]);

        let reused_before = host.reused_lists();
        assert_eq!(crate::fence::signal(ready, 1), S_OK);
        assert_eq!(completed(done), 1);
        assert_eq!(dst1, [0x3c; 64], "kept upload memory reached the copy");

        // Now hold behind ready == 2: reset `list` again (reusing a pooled
        // host list) and also drop a second list while its submission waits.
        assert_eq!(wait(waits, ready, 2), S_OK);
        assert_eq!(close(list), S_OK);
        execute(waits, 1, &list);
        assert_eq!(reset(list, allocator, null), S_OK);
        assert!(
            host.reused_lists() > reused_before,
            "detached host list should be recycled from the pool"
        );

        let mut list2 = null;
        assert_eq!(
            create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list2),
            S_OK
        );
        let src2 = allocate_upload(list2, 64, 16);
        assert!(!src2.is_null());
        // SAFETY: 64 bytes handed out above.
        unsafe { src2.write_bytes(0x5a, 64) };
        let mut dst2 = [0u8; 64];
        copy_memory(list2, dst2.as_mut_ptr() as u64, src2 as u64, 64, 0);
        assert_eq!(close(list2), S_OK);
        execute(waits, 1, &list2);
        assert_eq!(signal(waits, done, 2), S_OK);
        // Drop `list2` while its submission is still held back.
        assert_eq!(release(list2), 0);
        assert_eq!(dst2, [0u8; 64]);

        assert_eq!(crate::fence::signal(ready, 2), S_OK);
        assert_eq!(completed(done), 2);
        assert_eq!(
            dst2, [0x5a; 64],
            "dropping a pending list must keep its upload memory until run"
        );

        for object in [list, allocator, waits, ready, done] {
            assert_eq!(release(object), 0);
        }
    }

    #[cfg(windows)]
    mod placed_copy_gpu {
        use super::*;
        use std::sync::atomic::{AtomicU32, Ordering};
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows::Win32::Graphics::Dxgi::*;
        use windows::core::{Interface, PCSTR, s};

        const WIDTH: usize = 4;
        const HEIGHT: usize = 4;
        const ROW_PITCH: usize = 256;
        const ALIGNED_OFFSET: usize = 512;
        const UNALIGNED_OFFSET: usize = 516;
        const FOOTPRINT_BYTES: usize = (HEIGHT - 1) * ROW_PITCH + WIDTH * 4;
        const FORMAT: DXGI_FORMAT = DXGI_FORMAT_R8G8B8A8_UNORM;

        static DEBUG_ERRORS: AtomicU32 = AtomicU32::new(0);

        unsafe extern "system" fn count_debug_errors(
            _: D3D12_MESSAGE_CATEGORY,
            severity: D3D12_MESSAGE_SEVERITY,
            id: D3D12_MESSAGE_ID,
            desc: PCSTR,
            _: *mut std::ffi::c_void,
        ) {
            if severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0
                && id != D3D12_MESSAGE_ID_CREATEPIPELINELIBRARY_INVALIDLIBRARYBLOB
            {
                DEBUG_ERRORS.fetch_add(1, Ordering::Relaxed);
                // SAFETY: D3D12 supplies a valid NUL-terminated string during the callback.
                let text = unsafe { desc.to_string() }.unwrap_or_default();
                eprintln!("D3D12 debug error (id={}): {text}", id.0);
            }
        }

        struct DebugGuard(Option<(ID3D12InfoQueue1, u32)>);
        impl Drop for DebugGuard {
            fn drop(&mut self) {
                if let Some((ref queue, cookie)) = self.0 {
                    // SAFETY: cookie was registered on `queue`.
                    let _ = unsafe { queue.UnregisterMessageCallback(cookie) };
                }
            }
        }

        fn attach_debug(device: &ID3D12Device, tag: &str) -> DebugGuard {
            DEBUG_ERRORS.store(0, Ordering::Relaxed);
            // SAFETY: plain DXGI adapter query for logging the active test backend.
            if let Ok(desc) = unsafe {
                CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
                    .and_then(|f| f.EnumAdapterByLuid::<IDXGIAdapter1>(device.GetAdapterLuid()))
                    .and_then(|a| a.GetDesc1())
            } {
                eprintln!(
                    "{tag} adapter: {} ({:04x}:{:04x}, flags={:#x})",
                    String::from_utf16_lossy(&desc.Description).trim_end_matches('\0'),
                    desc.VendorId,
                    desc.DeviceId,
                    desc.Flags
                );
            }
            DebugGuard(device.cast::<ID3D12InfoQueue1>().ok().and_then(|queue| {
                let mut cookie = 0;
                // SAFETY: static callback function, unregistered on drop.
                unsafe {
                    queue.RegisterMessageCallback(
                        Some(count_debug_errors),
                        D3D12_MESSAGE_CALLBACK_FLAG_NONE,
                        std::ptr::null_mut(),
                        &mut cookie,
                    )
                }
                .ok()
                .map(|()| (queue, cookie))
            }))
        }

        struct Held(This);
        impl Drop for Held {
            fn drop(&mut self) {
                slot::<extern "system" fn(This) -> u32>(self.0, 0x10)(self.0);
            }
        }

        fn make_resource(desc: D3D12_RESOURCE_DESC) -> Held {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let iid = ID3D12Resource::IID;
            let mut out = std::ptr::null();
            assert_eq!(
                crate::resource::create_committed(
                    std::ptr::null(),
                    (&raw const heap).cast(),
                    0,
                    (&raw const desc).cast(),
                    D3D12_RESOURCE_STATE_COMMON.0 as u32,
                    std::ptr::null(),
                    (&raw const iid).cast(),
                    &mut out,
                ),
                S_OK
            );
            Held(out)
        }

        fn make_texture() -> Held {
            make_resource(D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: WIDTH as u64,
                Height: HEIGHT as u32,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: FORMAT,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            })
        }

        fn make_buffer(initial: &[u8]) -> Held {
            let res = make_resource(D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: initial.len() as u64,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            });
            let (ptr, size) = crate::resource::buffer_bytes(res.0).unwrap();
            assert_eq!(size, initial.len() as u64);
            // SAFETY: freshly created committed guest buffer of `initial.len()` bytes.
            unsafe { std::ptr::copy_nonoverlapping(initial.as_ptr(), ptr, initial.len()) };
            res
        }

        fn make_guest_list() -> (Held, Held) {
            let null = std::ptr::null();
            let mut alloc = null;
            assert_eq!(
                create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut alloc),
                S_OK
            );
            let alloc = Held(alloc);
            let mut list = null;
            assert_eq!(
                create_list(null, 0, 0, alloc.0, null, &LIST_IIDS[1], &mut list),
                S_OK
            );
            (Held(list), alloc)
        }

        fn pattern(tag: u8) -> [[u8; 4]; WIDTH * HEIGHT] {
            std::array::from_fn(|idx| {
                let (x, y) = ((idx % WIDTH) as u8, (idx / WIDTH) as u8);
                [
                    tag,
                    11u8.wrapping_add(x * 23),
                    19u8.wrapping_add(y * 31),
                    255,
                ]
            })
        }

        fn placed_bytes(tag: u8, offset: usize) -> Vec<u8> {
            let mut buf = vec![0x5a; offset + FOOTPRINT_BYTES];
            for (idx, px) in pattern(tag).into_iter().enumerate() {
                let at = offset + (idx / WIDTH) * ROW_PITCH + (idx % WIDTH) * 4;
                buf[at..at + 4].copy_from_slice(&px);
            }
            buf
        }

        fn writer_pso(device: &ID3D12Device) -> (ID3D12RootSignature, ID3D12PipelineState) {
            const HLSL: &str = r#"
                cbuffer Params : register(b0) { uint dst_byte_offset; uint word_count; }
                ByteAddressBuffer src_words : register(t0);
                RWByteAddressBuffer dst_words : register(u0);
                [RootSignature("RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)")]
                [numthreads(64, 1, 1)]
                void main(uint3 tid : SV_DispatchThreadID) {
                    if (tid.x < word_count) {
                        uint off = tid.x * 4;
                        dst_words.Store(dst_byte_offset + off, src_words.Load(off));
                    }
                }
            "#;
            let mut blob: Option<ID3DBlob> = None;
            // SAFETY: static HLSL source and valid output blob pointer.
            unsafe {
                D3DCompile(
                    HLSL.as_ptr().cast(),
                    HLSL.len(),
                    s!("placed_writer"),
                    None,
                    None,
                    s!("main"),
                    s!("cs_5_1"),
                    0,
                    0,
                    &mut blob,
                    None,
                )
            }
            .expect("compile synthetic placed writer shader");
            let blob = blob.unwrap();
            // SAFETY: compiled DXBC blob embeds the root signature.
            unsafe {
                let code = std::slice::from_raw_parts(
                    blob.GetBufferPointer().cast::<u8>(),
                    blob.GetBufferSize(),
                );
                let root: ID3D12RootSignature = device.CreateRootSignature(0, code).unwrap();
                let pso = device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: code.as_ptr().cast(),
                            BytecodeLength: code.len(),
                        },
                        ..Default::default()
                    })
                    .unwrap();
                (root, pso)
            }
        }

        fn dispatch_uav_write(
            recorded: &crate::host::HostList,
            (root, pso): &(ID3D12RootSignature, ID3D12PipelineState),
            (dst_buf, byte_offset): (&Held, usize),
            upload_src: &ID3D12Resource,
            write_len: usize,
        ) {
            assert_eq!(write_len % 4, 0);
            let (data, buffer_size) = crate::resource::buffer_bytes(dst_buf.0).unwrap();
            let buffer_base = data as u64;
            let shadow = crate::shadow::find(buffer_base, buffer_size).unwrap();
            recorded.keep(root);
            recorded.keep(pso);
            recorded.keep(upload_src);
            shadow.refresh(recorded, buffer_base, buffer_size);
            shadow.gpu_writes(recorded, buffer_base + byte_offset as u64, write_len as u64);
            let words = (write_len / 4) as u32;
            let params = [byte_offset as u32, words];
            // SAFETY: open command list; root views point into live buffers.
            unsafe {
                recorded.list.SetComputeRootSignature(root);
                recorded.list.SetPipelineState(pso);
                recorded
                    .list
                    .SetComputeRoot32BitConstants(0, 2, params.as_ptr().cast(), 0);
                recorded
                    .list
                    .SetComputeRootShaderResourceView(1, upload_src.GetGPUVirtualAddress());
                recorded
                    .list
                    .SetComputeRootUnorderedAccessView(2, shadow.gpu(buffer_base));
                recorded.list.Dispatch(words.div_ceil(64), 1, 1);
                recorded.list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                            pResource: std::mem::ManuallyDrop::new(None),
                        }),
                    },
                }]);
            }
        }

        fn record_placed_copy(
            list: &Held,
            dst_tex: &Held,
            src_buf: &Held,
            offset: usize,
            [dst_x, dst_y]: [u32; 2],
            src_box: Option<&[u32; 6]>,
        ) {
            let native_fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: offset as u64,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: FORMAT,
                    Width: WIDTH as u32,
                    Height: HEIGHT as u32,
                    Depth: 1,
                    RowPitch: ROW_PITCH as u32,
                },
            };
            // SAFETY: `PlacedFootprint` matches `D3D12_PLACED_SUBRESOURCE_FOOTPRINT` layout.
            let footprint = unsafe {
                std::mem::transmute::<
                    D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
                    crate::resource::PlacedFootprint,
                >(native_fp)
            };
            let src = CopyLocation {
                resource: src_buf.0,
                kind: 1,
                footprint,
            };
            let dst = CopyLocation {
                resource: dst_tex.0,
                kind: 0,
                // SAFETY: all-zero selects subresource index 0.
                footprint: unsafe { std::mem::zeroed() },
            };
            type CopyFn = extern "system" fn(
                This,
                *const CopyLocation,
                u32,
                u32,
                u32,
                *const CopyLocation,
                *const [u32; 6],
            );
            slot::<CopyFn>(list.0, 0x80)(
                list.0,
                &dst,
                dst_x,
                dst_y,
                0,
                &src,
                src_box.map_or(std::ptr::null(), std::ptr::from_ref),
            );
        }

        fn record_texture_readback(
            host: &crate::host::Host,
            recorded: &crate::host::HostList,
            tex: &Held,
        ) -> ID3D12Resource {
            ensure_state(recorded, tex.0, D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32);
            let host_tex = crate::resource::host_resource(tex.0).unwrap();
            let mut rb: Option<ID3D12Resource> = None;
            // SAFETY: plain readback buffer creation and texture-to-buffer copy recording.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES {
                            Type: D3D12_HEAP_TYPE_READBACK,
                            ..Default::default()
                        },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: FOOTPRINT_BYTES as u64,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            SampleDesc: DXGI_SAMPLE_DESC {
                                Count: 1,
                                Quality: 0,
                            },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            ..Default::default()
                        },
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut rb,
                    )
                    .unwrap();
                let rb = rb.unwrap();
                let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&rb),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: FORMAT,
                                Width: WIDTH as u32,
                                Height: HEIGHT as u32,
                                Depth: 1,
                                RowPitch: ROW_PITCH as u32,
                            },
                        },
                    },
                };
                let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(host_tex),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: 0,
                    },
                };
                recorded
                    .list
                    .CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
                rb
            }
        }

        fn read_pixels(rb: &ID3D12Resource) -> [[u8; 4]; WIDTH * HEIGHT] {
            let mut ptr = std::ptr::null_mut();
            // SAFETY: GPU work completed; `rb` holds `FOOTPRINT_BYTES` bytes.
            unsafe {
                rb.Map(0, None, Some(&mut ptr)).unwrap();
                let out = std::array::from_fn(|idx| {
                    let at = (idx / WIDTH) * ROW_PITCH + (idx % WIDTH) * 4;
                    ptr.cast::<u8>().add(at).cast::<[u8; 4]>().read_unaligned()
                });
                rb.Unmap(0, None);
                out
            }
        }

        #[test]
        fn placed_copy_reads_same_list_gpu_writes_and_preserves_cpu_snapshots() {
            let Some(host) = crate::host::host() else {
                return;
            };
            let _dbg = attach_debug(&host.device, "placed_copy_full");
            let writer = writer_pso(&host.device);

            // 1. Direct same-list Compute UAV write -> CopyTextureRegion at both
            //    512-byte aligned and 516-byte unaligned offsets, including replay.
            let (upload, mapped) = host.upload_buffer(FOOTPRINT_BYTES as u64).unwrap();
            for offset in [ALIGNED_OFFSET, UNALIGNED_OFFSET] {
                let src = make_buffer(&placed_bytes(17, offset));
                let (data, size) = crate::resource::buffer_bytes(src.0).unwrap();
                let dst = make_texture();
                let (list, _alloc) = make_guest_list();
                let held = host_list(list.0).unwrap();
                let recorded = &*held;

                dispatch_uav_write(recorded, &writer, (&src, offset), &upload, FOOTPRINT_BYTES);
                record_placed_copy(&list, &dst, &src, offset, [0, 0], None);
                let rb = record_texture_readback(host, recorded, &dst);
                assert_eq!(close(list.0), S_OK);

                for tag in [198u8, 223u8] {
                    let fresh = placed_bytes(tag, offset);
                    // SAFETY: `mapped` holds `FOOTPRINT_BYTES` bytes and idle between executes.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            fresh[offset..].as_ptr(),
                            mapped,
                            FOOTPRINT_BYTES,
                        );
                    }
                    host.execute(&[recorded]);
                    assert_eq!(
                        read_pixels(&rb),
                        pattern(tag),
                        "UAV offset={offset} tag={tag}"
                    );
                    // SAFETY: synchronous execution completed; guest buffer remains live.
                    let guest_after = unsafe { std::slice::from_raw_parts(data, size as usize) };
                    assert_eq!(guest_after, fresh.as_slice());
                }
            }

            // 2. Chained same-list Compute UAV -> guest CopyBufferRegion -> CopyTextureRegion,
            //    plus two ordered CPU CopyBufferRegion snapshots in the same list.
            let uav_intermediate = make_buffer(&placed_bytes(10, ALIGNED_OFFSET));
            let placed_src = make_buffer(&placed_bytes(20, UNALIGNED_OFFSET));
            let cpu_snap_a = make_buffer(&placed_bytes(41, ALIGNED_OFFSET));
            let cpu_snap_b = make_buffer(&placed_bytes(73, ALIGNED_OFFSET));
            let chained_fresh = placed_bytes(165, ALIGNED_OFFSET);
            // SAFETY: `mapped` holds `FOOTPRINT_BYTES` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    chained_fresh[ALIGNED_OFFSET..].as_ptr(),
                    mapped,
                    FOOTPRINT_BYTES,
                );
            }

            let tex_chained = make_texture();
            let tex_cpu_a = make_texture();
            let tex_cpu_b = make_texture();
            let (list, _alloc) = make_guest_list();
            let held = host_list(list.0).unwrap();
            let recorded = &*held;

            dispatch_uav_write(
                recorded,
                &writer,
                (&uav_intermediate, ALIGNED_OFFSET),
                &upload,
                FOOTPRINT_BYTES,
            );
            copy_buffer_region(
                list.0,
                placed_src.0,
                UNALIGNED_OFFSET as u64,
                uav_intermediate.0,
                ALIGNED_OFFSET as u64,
                FOOTPRINT_BYTES as u64,
            );
            record_placed_copy(
                &list,
                &tex_chained,
                &placed_src,
                UNALIGNED_OFFSET,
                [0, 0],
                None,
            );

            // Subsequent CPU buffer copies into `uav_intermediate` must revert to
            // ordered submission-time CPU snapshots.
            let full_len = (ALIGNED_OFFSET + FOOTPRINT_BYTES) as u64;
            copy_buffer_region(list.0, uav_intermediate.0, 0, cpu_snap_a.0, 0, full_len);
            record_placed_copy(
                &list,
                &tex_cpu_a,
                &uav_intermediate,
                ALIGNED_OFFSET,
                [0, 0],
                None,
            );
            copy_buffer_region(list.0, uav_intermediate.0, 0, cpu_snap_b.0, 0, full_len);
            record_placed_copy(
                &list,
                &tex_cpu_b,
                &uav_intermediate,
                ALIGNED_OFFSET,
                [0, 0],
                None,
            );

            let rb_chained = record_texture_readback(host, recorded, &tex_chained);
            let rb_cpu_a = record_texture_readback(host, recorded, &tex_cpu_a);
            let rb_cpu_b = record_texture_readback(host, recorded, &tex_cpu_b);
            assert_eq!(close(list.0), S_OK);
            host.execute(&[recorded]);

            assert_eq!(read_pixels(&rb_chained), pattern(165));
            assert_eq!(read_pixels(&rb_cpu_a), pattern(41));
            assert_eq!(read_pixels(&rb_cpu_b), pattern(73));
            assert_eq!(DEBUG_ERRORS.load(Ordering::Relaxed), 0);
        }

        #[test]
        fn placed_boxed_copy_reads_gpu_writes_and_rebases_subregions() {
            let Some(host) = crate::host::host() else {
                return;
            };
            let _dbg = attach_debug(&host.device, "placed_copy_boxed");
            let writer = writer_pso(&host.device);
            let seed_buf = make_buffer(&placed_bytes(57, ALIGNED_OFFSET));

            // Case A: single-row box [0, 0, 0, 2, 1, 1] at aligned offset 512,
            //         8-byte GPU write covering only the 2 boxed pixels.
            // Case B: nonzero-origin box [1, 2, 0, 3, 3, 1] at unaligned offset 516,
            //         copied to destination (0, 2) via GPU rebase.
            for (offset, src_box, dst_xy, tag) in [
                (ALIGNED_OFFSET, [0, 0, 0, 2, 1, 1], [0, 0], 181u8),
                (UNALIGNED_OFFSET, [1, 2, 0, 3, 3, 1], [0, 2], 204u8),
            ] {
                let [left, top, _, right, bottom, _] = src_box.map(|v| v as usize);
                let span_begin = offset + top * ROW_PITCH + left * 4;
                let span_end = offset + (bottom - 1) * ROW_PITCH + right * 4;
                let span_len = span_end - span_begin;

                let old = placed_bytes(17, offset);
                let fresh = placed_bytes(tag, offset);
                let src = make_buffer(&old);
                let dst = make_texture();
                let (upload, mapped) = host.upload_buffer(span_len as u64).unwrap();
                // SAFETY: `mapped` holds `span_len` bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        fresh[span_begin..span_end].as_ptr(),
                        mapped,
                        span_len,
                    );
                }

                let (list, _alloc) = make_guest_list();
                let held = host_list(list.0).unwrap();
                let recorded = &*held;
                record_placed_copy(&list, &dst, &seed_buf, ALIGNED_OFFSET, [0, 0], None);
                dispatch_uav_write(recorded, &writer, (&src, span_begin), &upload, span_len);
                record_placed_copy(&list, &dst, &src, offset, dst_xy, Some(&src_box));
                let rb = record_texture_readback(host, recorded, &dst);
                assert_eq!(close(list.0), S_OK);
                host.execute(&[recorded]);

                let got = read_pixels(&rb);
                let expected = pattern(tag);
                let seed = pattern(57);
                let [dx, dy] = dst_xy.map(|v| v as usize);
                let (bw, bh) = (right - left, bottom - top);
                for (i, px) in got.into_iter().enumerate() {
                    let (x, y) = (i % WIDTH, i / WIDTH);
                    if (dx..dx + bw).contains(&x) && (dy..dy + bh).contains(&y) {
                        let sx = left + (x - dx);
                        let sy = top + (y - dy);
                        assert_eq!(px, expected[sy * WIDTH + sx]);
                    } else {
                        assert_eq!(px, seed[i]);
                    }
                }
            }

            // Case C: two pitched rows [1, 1, 0, 3, 3, 1] at unaligned offset 516
            //         written by two separate 8-byte GPU dispatches (leaving the
            //         row-pitch gap untouched) plus a 4-byte partial GPU overwrite
            //         of the first pixel in row 1.
            let src_box = [1u32, 1, 0, 3, 3, 1];
            let src = make_buffer(&placed_bytes(17, UNALIGNED_OFFSET));
            let dst = make_texture();
            let row1_fresh = placed_bytes(140, UNALIGNED_OFFSET);
            let row2_fresh = placed_bytes(190, UNALIGNED_OFFSET);
            let override_px = [250u8, 12, 34, 255];

            let r1_off = UNALIGNED_OFFSET + ROW_PITCH + 4;
            let r2_off = UNALIGNED_OFFSET + 2 * ROW_PITCH + 4;
            let (up1, m1) = host.upload_buffer(8).unwrap();
            let (up2, m2) = host.upload_buffer(8).unwrap();
            let (up_ov, m_ov) = host.upload_buffer(4).unwrap();
            // SAFETY: each upload buffer fits its 8-byte or 4-byte payload.
            unsafe {
                std::ptr::copy_nonoverlapping(row1_fresh[r1_off..r1_off + 8].as_ptr(), m1, 8);
                std::ptr::copy_nonoverlapping(row2_fresh[r2_off..r2_off + 8].as_ptr(), m2, 8);
                std::ptr::copy_nonoverlapping(override_px.as_ptr(), m_ov, 4);
            }

            let (list, _alloc) = make_guest_list();
            let held = host_list(list.0).unwrap();
            let recorded = &*held;
            record_placed_copy(&list, &dst, &seed_buf, ALIGNED_OFFSET, [0, 0], None);
            dispatch_uav_write(recorded, &writer, (&src, r1_off), &up1, 8);
            dispatch_uav_write(recorded, &writer, (&src, r2_off), &up2, 8);
            dispatch_uav_write(recorded, &writer, (&src, r1_off), &up_ov, 4);
            record_placed_copy(&list, &dst, &src, UNALIGNED_OFFSET, [2, 0], Some(&src_box));
            let rb = record_texture_readback(host, recorded, &dst);
            assert_eq!(close(list.0), S_OK);
            host.execute(&[recorded]);

            let got = read_pixels(&rb);
            let p140 = pattern(140);
            let p190 = pattern(190);
            let seed = pattern(57);
            assert_eq!(got[2], override_px);
            assert_eq!(got[3], p140[WIDTH + 2]);
            assert_eq!(got[WIDTH + 2], p190[2 * WIDTH + 1]);
            assert_eq!(got[WIDTH + 3], p190[2 * WIDTH + 2]);
            assert_eq!(got[0], seed[0]);
            assert_eq!(got[3 * WIDTH], seed[3 * WIDTH]);
            assert_eq!(DEBUG_ERRORS.load(Ordering::Relaxed), 0);
        }
    }
}
