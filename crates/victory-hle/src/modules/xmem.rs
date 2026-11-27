//! `xmem.dll`: console memory, served from host memory. The GPU side works
//! from CPU addresses (unified memory), so memory types and bandwidth
//! classes change nothing here; what constrains addresses (alignment,
//! 2 MiB pages, address-bit limits) is honoured.
#![allow(non_snake_case)]
// Title code calls these through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc, dealloc};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_COMMITMENT_LIMIT, HANDLE, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_EXTENDED_PARAMETER,
    MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE,
    MEM_RESERVE_PLACEHOLDER, MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile3,
    MemExtendedParameterAddressRequirements, PAGE_NOACCESS, PAGE_READWRITE, SEC_COMMIT,
    SEC_RESERVE, UnmapViewOfFile2, VirtualAlloc, VirtualAlloc2, VirtualFree, VirtualQueryEx,
};
use windows_sys::Win32::System::ProcessStatus::{
    K32GetPerformanceInfo, K32GetProcessMemoryInfo, K32QueryWorkingSetEx, PERFORMANCE_INFORMATION,
    PROCESS_MEMORY_COUNTERS, PSAPI_WORKING_SET_EX_INFORMATION,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;
use windows_sys::core::BOOL;

use crate::{HleModule, hle_export};

const MIB: usize = 1 << 20;

/// Whether we run under Wine (its ntdll exports `wine_get_version`).
pub(crate) fn on_wine() -> bool {
    static WINE: LazyLock<bool> = LazyLock::new(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: plain lookups in ntdll, always loaded.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
        }
    });
    *WINE
}

/// Standard memory the title has handed to the system.
static TRANSFERRED: AtomicUsize = AtomicUsize::new(0);

// Console additions to the host's flags.
/// 2 MiB pages; the host reads this bit as large pages, which need a
/// privilege.
const PAGES_2M: u32 = 0x2000_0000;
/// With `PAGES_2M`: 64 KiB pages; the host reads it as AWE memory.
const PAGES_64K_BIT: u32 = 0x40_0000;
const PAGES_64K: u32 = PAGES_2M | PAGES_64K_BIT;
/// The host's protection constants and `PAGE_GUARD`. Above them the console
/// adds GPU access bits (0x800-0x40000). Write-combining and uncached are
/// dropped too: our GPU side reads this memory through the CPU.
const HOST_PROTECTION: u32 = 0x1ff;
/// XMem flags of memory both processors reach: all of ours.
const GRAPHICS: u64 = 3;
/// XMem flag bit of 32-bit graphics memory.
const ADDRESS_32BIT: u64 = 4;
/// The host's write watching (not in windows-sys' memory module).
const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// The addresses XMem `flags` allow, first and last: the low 4 GiB for
/// 32-bit memory; else from 4 GiB (kept for 32-bit requests, which the
/// title's big pools would otherwise crowd out) up to 46 down to 40 bits
/// from the field at bit 12, or 40 bits without one: the console keeps
/// title memory there, and its ray-tracing structures must be (
/// the title's BVH builder refuses one above; the title asks for its GPU heap
/// with no field). Decision 0001.
fn address_range(flags: u64) -> (usize, usize) {
    let bits = match (flags & ADDRESS_32BIT, flags >> 12 & 7) {
        (0, 0) => 40,
        (0, field) => 47 - field,
        _ => return (0, u32::MAX as usize),
    };
    (1 << 32, (1 << bits) - 1)
}

pub extern "system" fn XMemVirtualAlloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
) -> *mut c_void {
    // (`VICTORY_SOFT_VIEWS`) The host acts on what it has mapped there: views in the books alone are made real
    // first.
    if !base.is_null() {
        soft::title_asks(base as usize, size);
    }
    virtual_alloc(
        base,
        size,
        kind,
        flags,
        protect,
        victory_gpu::title_memory_committed,
    )
}

fn virtual_alloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
    on_commit: impl FnOnce(usize, usize),
) -> *mut c_void {
    let (lowest, highest) = address_range(flags);
    let asked_protect = protect;
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: lowest as *mut c_void,
        HighestEndingAddress: highest as *mut c_void,
        Alignment: if kind & (PAGES_2M | PAGES_64K_BIT) == PAGES_2M {
            2 * MIB
        } else {
            0
        },
    };
    let mut protect = match protect & HOST_PROTECTION {
        0 => PAGE_NOACCESS,
        p => p,
    };
    // A reservation of 64 KiB pages takes physical pages later
    // (`XMemMapPhysicalPages`); on the host only a placeholder can.
    // shortcut: committing part of such a reservation later would fail
    // (the title's 23 calls never do); replace that part of the
    // placeholder then.
    let placeholder = kind & PAGES_64K == PAGES_64K && kind & MEM_COMMIT == 0;
    if placeholder {
        if kind & MEM_REPLACE_PLACEHOLDER != 0 {
            // Part of a placeholder the title split: it stays one.
            return base;
        }
        protect = PAGE_NOACCESS;
    }
    let mut kind = kind & !(PAGES_2M | PAGES_64K_BIT);
    if placeholder {
        kind |= MEM_RESERVE | MEM_RESERVE_PLACEHOLDER;
    }
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // Address requirements apply to reservations at an address of our choice.
    let constrained = base.is_null();
    if constrained {
        kind |= MEM_RESERVE;
        // The GPU side copies only the pages the title wrote since its last
        // copy (`victory_gpu`, decision 0007); placeholders cannot be
        // watched (their physical-page views are copied whole).
        if kind & MEM_RESERVE_PLACEHOLDER == 0 {
            kind |= MEM_WRITE_WATCH;
        }
    }
    // SAFETY: the title's own arguments, cleaned of console bits; the
    // parameter points at `requirements`, which outlives the call.
    let at = unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            base,
            size,
            kind,
            protect,
            if constrained {
                &mut parameter
            } else {
                std::ptr::null_mut()
            },
            constrained.into(),
        )
    };
    if base.is_null() {
        // With VICTORY_SKIP_WC_BACK / _COMPARE: what the title asked for.
        victory_gpu::title_memory_reserved(at as usize, size, asked_protect);
        tracing::debug!(
            size,
            kind = format_args!("{kind:#x}"),
            flags = format_args!("{flags:#x}"),
            at = format_args!("{at:p}"),
            "XMemVirtualAlloc"
        );
    }
    // Memory committed for the title: the GPU side's notes that blocks there
    // are uncommitted go (`VICTORY_ABSENT_ONCE`).
    if !at.is_null() && kind & MEM_COMMIT != 0 {
        // Windows rounds a fixed commit's address down to a page. The
        // caller's last byte can be in the next 64 KiB watch block.
        let start = if base.is_null() { at } else { base };
        on_commit(start as usize, size);
    }
    at
}

/// `MEMORY_BASIC_INFORMATION` (the console's first 0x30 bytes are the
/// same), then the XMem flags and tag.
#[repr(C)]
pub struct BasicInformation {
    host: MEMORY_BASIC_INFORMATION,
    flags: u64,
    tag_code: u32,
    tag: [u8; 4],
}

// shortcut: every committed page reports graphics memory and no tag, since
// all of it is GPU-reachable here (the title's BVH builder, the
// only caller, wants graphics memory); remember the flags of
// `XMemVirtualAlloc` regions if a title tells CPU-only memory apart.
pub extern "system" fn XMemVirtualQuery(
    process: HANDLE,
    address: *const c_void,
    out: *mut BasicInformation,
) -> BOOL {
    let size = size_of::<MEMORY_BASIC_INFORMATION>();
    // (`VICTORY_SOFT_VIEWS`) The host answers of what it has mapped: a view in the books alone is made real
    // first.
    soft::title_asks(address as usize, 1);
    // SAFETY: the title passes room for the whole structure; the host
    // fails on a null one.
    unsafe {
        if VirtualQueryEx(process, address, out.cast(), size) == 0 {
            return 0;
        }
        let info = &mut *out;
        info.flags = if info.host.State == MEM_COMMIT {
            GRAPHICS
        } else {
            0
        };
        info.tag_code = 0;
        info.tag = [0; 4];
    }
    1
}

// `XMemAlloc` attributes: alignment as log2 (5 bits at 24, 4 bytes and up
// from 2), then the memory type, then bit 33: a 32-bit address.
const ALIGNMENT_SHIFT: u64 = 24;
const ALLOC_32BIT: u64 = 1 << 33;
/// Our block header: the block's size and alignment, just below the
/// pointer handed out.
const HEADER: usize = 2 * size_of::<usize>();

fn layout(size: usize, attributes: u64) -> Option<Layout> {
    // An alignment of at least 16 leaves room for the header.
    let align = 1usize << (attributes >> ALIGNMENT_SHIFT & 0x1f).max(4);
    Layout::from_size_align(size.checked_add(align)?, align).ok()
}

type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
type FreeRoutine = extern "system" fn(*mut c_void, u64);

/// The allocation and free routines the title's exe exports as
/// `__XMemAllocationHooks__` (the title does): `XMemAlloc` and
/// `XMemFree` call them, for the title's own calls and its middleware's;
/// the `…Default` exports do not.
fn hooks() -> [usize; 2] {
    static AT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let at = match AT.get() {
        Some(&at) => at,
        // Looked up once the title is mapped, which is before it runs.
        None => match crate::runtime::main_image() {
            Some(base) => *AT.get_or_init(|| {
                use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
                // SAFETY: a mapped image and a NUL-terminated name.
                let at = unsafe {
                    GetProcAddress(base as _, c"__XMemAllocationHooks__".as_ptr().cast())
                }
                .map_or(0, |f| f as usize);
                tracing::info!(found = at != 0, "xmem allocation hooks");
                at
            }),
            None => 0,
        },
    };
    if at == 0 {
        return [0; 2];
    }
    // SAFETY: the export is two routine pointers.
    unsafe { (at as *const [usize; 2]).read() }
}

/// The title's general allocator, for middleware too: its hook if it has
/// one, else [`XMemAllocDefault`].
pub extern "system" fn XMemAlloc(size: usize, attributes: u64) -> *mut c_void {
    match hooks()[0] {
        0 => XMemAllocDefault(size, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let alloc: AllocRoutine = unsafe { std::mem::transmute(hook) };
            alloc(size, attributes)
        }
    }
}

/// See [`XMemAlloc`].
pub extern "system" fn XMemFree(address: *mut c_void, attributes: u64) {
    match hooks()[1] {
        0 => XMemFreeDefault(address, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let free: FreeRoutine = unsafe { std::mem::transmute(hook) };
            free(address, attributes)
        }
    }
}

/// The system allocator behind [`XMemAlloc`].
pub extern "system" fn XMemAllocDefault(size: usize, attributes: u64) -> *mut c_void {
    if attributes & ALLOC_32BIT != 0 {
        return XMemVirtualAlloc(
            std::ptr::null_mut(),
            size,
            MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | ADDRESS_32BIT,
            PAGE_READWRITE,
        );
    }
    let Some(layout) = layout(size, attributes) else {
        return std::ptr::null_mut();
    };
    // shortcut: the host heap's addresses lie above 2^40, unlike the
    // console's; nothing seen builds ray-tracing structures in this memory
    // (the title uses its GPU heap). Sub-allocate from a
    // reservation below 2^40 if one does.
    // SAFETY: the layout has a non-zero size.
    let block = unsafe { alloc(layout) };
    if block.is_null() {
        return block.cast();
    }
    // SAFETY: the block holds the alignment (at least the header) and then
    // `size` bytes.
    unsafe {
        let user = block.add(layout.align());
        user.sub(HEADER)
            .cast::<[usize; 2]>()
            .write([layout.size(), layout.align()]);
        user.cast()
    }
}

/// Frees what [`XMemAllocDefault`] returned, given the same attributes.
pub extern "system" fn XMemFreeDefault(address: *mut c_void, attributes: u64) {
    if address.is_null() {
        return;
    }
    // SAFETY: the address came from `XMemAlloc` with these attributes: a
    // whole reservation, or a header-prefixed block.
    unsafe {
        if attributes & ALLOC_32BIT != 0 {
            VirtualFree(address, 0, MEM_RELEASE);
            return;
        }
        let user = address.cast::<u8>();
        let [size, align] = user.sub(HEADER).cast::<[usize; 2]>().read();
        dealloc(
            user.sub(align),
            Layout::from_size_align_unchecked(size, align),
        );
    }
}

/// A retail console has no tools memory.
pub extern "system" fn XMemIsToolsMemAvailable() -> BOOL {
    0
}

// Physical pages: on the console, 64 KiB frames a title maps into its own
// reservations, at more than one address if it likes. Here each allocation
// is a pagefile-backed section, its pages are 64 KiB slices of it, and a
// mapping is a view of consecutive slices in place of a host placeholder.

const PAGE: usize = 64 << 10;

/// A section: its handle, and the address of our standing view of all of
/// it once one was asked for (0: the host refused it).
struct Section(HANDLE, std::sync::OnceLock<usize>);

// SAFETY: a section handle may be used from any thread.
unsafe impl Send for Section {}
// SAFETY: as above.
unsafe impl Sync for Section {}

impl Drop for Section {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::UnmapViewOfFile;
        if let Some(&at) = self.1.get()
            && at != 0
        {
            // SAFETY: our standing view.
            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut c_void }) };
        }
        // SAFETY: our handle; views keep the section alive on their own.
        unsafe { CloseHandle(self.0) };
    }
}

/// `VICTORY_STANDING_VIEWS=1` (off by default): what we write into physical
/// pages ourselves (DirectStorage destinations) goes through one view of
/// the whole section that stays mapped, not through a view mapped for the
/// write and unmapped after it. While the title streams, every such write
/// on each of the storage workers mapped, committed and unmapped a view per
/// run of pages (an unmapping flushes every core), beside the title's own
/// 1,000 to 8,000 remappings a frame of the same sections, and each of
/// these calls took 0.05 to 0.56 ms there against 0.003 to 0.01 ms in a
/// quiet process (lod-streaming 11-25).
fn standing_views() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STANDING_VIEWS").is_some_and(|v| v == "1"))
}

impl Section {
    /// Our standing view of the whole section, mapped at the first asking:
    /// its address, or `None` if the host refused it. Its pages are
    /// reserved until committed ([`commit`]), as in any view.
    fn standing(&self) -> Option<usize> {
        use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile};
        let at = *self.1.get_or_init(|| {
            // SAFETY: a view of all of a section we own, ours until the
            // section goes.
            let at = unsafe { MapViewOfFile(self.0, FILE_MAP_WRITE, 0, 0, 0) };
            if at.Value.is_null() {
                tracing::warn!(error = %std::io::Error::last_os_error(), "no standing view of a section of physical pages");
            }
            at.Value as usize
        });
        (at != 0).then_some(at)
    }

    /// `n` committed pages from `slice` on in the standing view: their
    /// address, if [`standing_views`] is on and the host gives them.
    fn standing_pages(slice: &Slice, n: usize) -> Option<usize> {
        if !standing_views() {
            return None;
        }
        let at = slice.section.standing()? + slice.index * PAGE;
        commit(at, n * PAGE).then_some(at)
    }
}

/// Where a page lives, or what a view starts with: a section and a page
/// index in it.
#[derive(Clone)]
struct Slice {
    section: Arc<Section>,
    index: usize,
}

impl Slice {
    /// The key in `Physical::shown` of the page `k` pages after this one.
    fn key(&self, k: usize) -> (usize, usize) {
        (Arc::as_ptr(&self.section) as usize, self.index + k)
    }
}

#[derive(Default)]
struct Physical {
    next_page: usize,
    pages: HashMap<usize, Slice>,
    /// Mapped views by address: their length and what they show.
    views: BTreeMap<usize, (usize, Slice)>,
    /// Where each page shows: by its section and its index there, the
    /// address of that page in every view that shows it now ([`shown_at`];
    /// as upstream's c75fdba keeps it). The title maps pages where the
    /// card reads them and has them filled afterwards by DirectStorage,
    /// which writes through views of our own.
    shown: HashMap<(usize, usize), Vec<usize>>,
    /// The views the card's page copies mapped, by address
    /// (`VICTORY_REMAP_TOUCHED=1`: counted apart).
    by_card: std::collections::HashSet<usize>,
}

static PHYSICAL: LazyLock<Mutex<Physical>> = LazyLock::new(|| {
    Mutex::new(Physical {
        // Page numbers are opaque to titles; 0 stays unused.
        next_page: 0x10_0000,
        ..Default::default()
    })
});

/// `VICTORY_PAGE_LOOKUP_APART=1` (off by default): the storage workers' two
/// looks at the page table (the section slice of a page number, in `runs`;
/// where a page is shown, in `written`) are answered from copies under
/// locks of their own ([`PAGES`], [`SHOWN`]). The page table's own lock is
/// held by the title's remapping across its system calls, 0.1 to 0.5 ms
/// each and thousands a frame while it streams, and the workers stood
/// behind it (lod-streaming 11-25: 12 workers "busy" with 0.2 reading; 0.62
/// workers a sample waiting in `runs` and `written`).
fn lookup_apart() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PAGE_LOOKUP_APART").is_some_and(|v| v == "1"))
}

/// [`Physical::pages`] again, for readers that must not wait for a
/// remapping ([`lookup_apart`]); written with the page table held.
static PAGES: LazyLock<std::sync::RwLock<HashMap<usize, Slice>>> = LazyLock::new(Default::default);

/// [`Physical::shown`] again, likewise; held only for the change itself.
static SHOWN: LazyLock<Mutex<HashMap<(usize, usize), Vec<usize>>>> = LazyLock::new(Default::default);

fn physical() -> MutexGuard<'static, Physical> {
    PHYSICAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// `count` is in and out (pages wanted, pages given); all or nothing here.
pub extern "system" fn XMemAllocatePhysicalPages(
    flags: u64,
    count: *mut usize,
    pages: *mut usize,
) -> BOOL {
    if count.is_null() || pages.is_null() {
        return 0;
    }
    // SAFETY: checked non-null.
    let n = unsafe { *count };
    let Some(_) = n.checked_mul(PAGE).filter(|&s| s > 0) else {
        return 0;
    };
    // Pagefile-backed sections of `size` bytes together, their pages
    // committed when first mapped or written (`commit`): the title asks for
    // 6.1 GiB at once, which a busy host often cannot commit (error 1450).
    //
    // Not one section for the whole request but one per `section_pages()`
    // pages (`VICTORY_SECTION_MB=2`: 2 MiB; unset or 0: one section, as before). Why:
    // the title maps these pages a 64 KiB view at a time, so one section
    // came to have views by the hundred thousand. Windows' worker that
    // gathers physical memory into large pages (MiRebuildLargePages) trades
    // such a section's pages one by one, looks through all of the section's
    // views for each (MiViewMayContainPage) and holds the section meanwhile;
    // every map and unmap of any of its pages waits for it. A kernel trace
    // while the title streamed (RTX 4070 Ti, Ryzen 7 5800X, 2026-11-25): the
    // worker 93 % of a core in exactly that, 806 of the title's map and
    // unmap calls blocked for 2.6 s out of 4, 2.06 s of it released by that
    // worker; frames of half a second and more. With small sections a trade
    // looks through a few dozen views and holds only its own section.
    let per = section_pages().unwrap_or(n).max(1);
    let mut sections: Vec<(Arc<Section>, usize)> = Vec::with_capacity(n.div_ceil(per));
    let mut left = n;
    while left > 0 {
        let pages_here = left.min(per);
        let bytes = pages_here * PAGE;
        // SAFETY: plain section creation.
        let handle = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                // Under Wine a committed section is a sparse file, free until
                // touched, and committing a reserved one page by page costs a
                // wineserver request each that scans every range committed so
                // far: commit it whole there.
                PAGE_READWRITE | if on_wine() { SEC_COMMIT } else { SEC_RESERVE },
                (bytes as u64 >> 32) as u32,
                bytes as u32,
                std::ptr::null(),
            )
        };
        if handle.is_null() {
            let error = std::io::Error::last_os_error();
            tracing::warn!(n, %error, "XMemAllocatePhysicalPages failed");
            // All or nothing: the sections made so far close as they drop.
            // SAFETY: checked non-null.
            unsafe { count.write(0) };
            return 0;
        }
        // For the GPU side's in-place census: only a committed section can
        // be opened as a host heap.
        victory_gpu::title_memory_section(handle as usize, bytes as u64, on_wine());
        sections.push((Arc::new(Section(handle, std::sync::OnceLock::new())), pages_here));
        left -= pages_here;
    }
    tracing::debug!(
        n,
        sections = sections.len(),
        flags = format_args!("{flags:#x}"),
        "XMemAllocatePhysicalPages"
    );
    let mut physical = physical();
    let first = physical.next_page;
    physical.next_page += n * FRAMES;
    let mut apart = PAGES.write().unwrap_or_else(|e| e.into_inner());
    let mut k = 0;
    for (section, pages_here) in sections {
        for index in 0..pages_here {
            let slice = Slice {
                section: section.clone(),
                index,
            };
            let number = first + k * FRAMES;
            apart.insert(number, slice.clone());
            physical.pages.insert(number, slice);
            // SAFETY: the title passes room for `n` page numbers.
            unsafe { pages.add(k).write(number) };
            k += 1;
        }
    }
    1
}

/// How many 64 KiB pages a section of physical pages holds at most
/// (`VICTORY_SECTION_MB`; unset or 0: `None`, one section for each request
/// however large, as before; the author's default is 2, ours is off until
/// a run here shows it pays).
fn section_pages() -> Option<usize> {
    static PAGES: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *PAGES.get_or_init(|| {
        let mb = std::env::var("VICTORY_SECTION_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
        let pages = (mb << 20) / PAGE;
        tracing::info!(
            "physical pages: {} (VICTORY_SECTION_MB)",
            if pages == 0 { "one section for each request".to_string() } else { format!("sections of {mb} MiB") }
        );
        (pages > 0).then_some(pages)
    })
}

/// Page numbers count 4 KiB frames, so a 64 KiB page's is a multiple of
/// 16: the title keeps them as 21-bit `number >> 4` and rebuilds
/// them with `<< 4` (128 GiB of pages at most).
const FRAMES: usize = PAGE >> 12;

/// Pages still mapped stay readable through their views until unmapped.
pub extern "system" fn XMemFreePhysicalPages(n: usize, pages: *const usize) -> BOOL {
    if pages.is_null() {
        return 0;
    }
    let mut physical = physical();
    let mut apart = PAGES.write().unwrap_or_else(|e| e.into_inner());
    for i in 0..n {
        // SAFETY: the title passes `n` page numbers.
        let page = unsafe { *pages.add(i) };
        physical.pages.remove(&page);
        apart.remove(&page);
    }
    1
}

/// A view of our own on consecutive slices of one section, committed and
/// writable, unmapped when dropped.
struct View {
    at: MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
}

impl View {
    /// Maps `n` slices from `slice` on.
    fn map(slice: &Slice, n: usize) -> Option<View> {
        use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile};
        let (offset, len) = ((slice.index * PAGE) as u64, n * PAGE);
        // SAFETY: slices of a section we own; the view is ours until dropped.
        let at = unsafe {
            MapViewOfFile(
                slice.section.0,
                FILE_MAP_WRITE,
                (offset >> 32) as u32,
                offset as u32,
                len,
            )
        };
        if at.Value.is_null() {
            return None;
        }
        let view = View { at, len };
        commit(at.Value as usize, len).then_some(view)
    }

    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: the view holds `len` committed read-write bytes, ours
        // alone while `self` lives (other views of the slices only alias
        // them, as the console's do).
        unsafe { std::slice::from_raw_parts_mut(self.at.Value.cast(), self.len) }
    }
}

impl Drop for View {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::UnmapViewOfFile;
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(self.at) };
    }
}

/// The pages behind bytes `[offset, offset + len)` of `pages` (64 KiB
/// each), as runs of consecutive slices of one section: each run's first
/// slice and its length in pages. One look at the page table, which the
/// title's own mapping calls share with every DirectStorage worker. `None`
/// if a page is unknown or `pages` ends early.
fn runs(pages: &[usize], offset: usize, len: usize) -> Option<Vec<(Slice, usize)>> {
    let end = offset.checked_add(len)?;
    let pages = pages.get(offset / PAGE..end.div_ceil(PAGE))?;
    let (table, apart);
    let known: &HashMap<usize, Slice> = if lookup_apart() {
        apart = PAGES.read().unwrap_or_else(|e| e.into_inner());
        &apart
    } else {
        table = physical();
        &table.pages
    };
    let mut runs: Vec<(Slice, usize)> = Vec::new();
    for page in pages {
        let slice = known.get(page)?;
        match runs.last_mut() {
            Some((first, n))
                if Arc::ptr_eq(&first.section, &slice.section)
                    && slice.index == first.index + *n =>
            {
                *n += 1;
            }
            _ => runs.push((slice.clone(), 1)),
        }
    }
    Some(runs)
}

/// Whether every page under `[offset, offset + len)` is known (a write that
/// fails with them known is a host failure).
pub(crate) fn pages_known(pages: &[usize], offset: usize, len: usize) -> bool {
    runs(pages, offset, len).is_some()
}

/// Copies `data` into physical pages, from `offset` bytes into the first,
/// whether or not they are mapped anywhere (DirectStorage destinations).
/// One view per run of consecutive pages, not one per page: each view
/// costs a map, a commit and an unmap (which flushes every core's TLB).
/// False if a page is unknown or the host fails.
pub(crate) fn write_physical(pages: &[usize], offset: usize, data: &[u8]) -> bool {
    let Some(runs) = runs(pages, offset, data.len()) else {
        return false;
    };
    let (mut within, mut done) = (offset % PAGE, 0);
    for (slice, n) in &runs {
        let k = (n * PAGE - within).min(data.len() - done);
        if let Some(at) = Section::standing_pages(slice, *n) {
            // SAFETY: `n` committed read-write pages of our standing view;
            // `within + k` lies inside them.
            unsafe { std::ptr::copy_nonoverlapping(data[done..done + k].as_ptr(), (at + within) as *mut u8, k) };
        } else {
            let Some(mut view) = View::map(slice, *n) else {
                return false;
            };
            victory_gpu::remap_part(23, 1);
            view.bytes()[within..within + k].copy_from_slice(&data[done..done + k]);
        }
        (within, done) = (0, done + k);
        written(slice, *n);
    }
    true
}

/// After writes into `n` pages from `slice` on through a view of our own:
/// where the title sees those pages, the GPU side has to copy them again (it
/// does not see such writes).
fn written(slice: &Slice, n: usize) {
    let mut shown: Vec<usize> = if lookup_apart() {
        let shown = SHOWN.lock().unwrap_or_else(|e| e.into_inner());
        (0..n).filter_map(|k| shown.get(&slice.key(k))).flatten().copied().collect()
    } else {
        let physical = physical();
        (0..n)
            .filter_map(|k| physical.shown.get(&slice.key(k)))
            .flatten()
            .copied()
            .collect()
    };
    shown.sort_unstable();
    for run in shown.chunk_by(|a, b| a + PAGE == *b) {
        victory_gpu::kernel_will_write(run[0], run.len() * PAGE);
    }
}

/// Bytes `[offset, offset + len)` of physical pages, writable in place
/// until dropped: DirectStorage decodes into it instead of a buffer it
/// would then copy.
pub(crate) struct PageWindow {
    /// The view mapped for this window, unless it lies in the section's
    /// standing view.
    _view: Option<View>,
    /// The window's pages: address and count.
    at: usize,
    pages: usize,
    within: usize,
    len: usize,
    slice: Slice,
}

impl Drop for PageWindow {
    fn drop(&mut self) {
        written(&self.slice, self.pages);
    }
}

impl PageWindow {
    pub(crate) fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: `pages` committed read-write pages at `at` (a view held
        // by `self._view`, or the section's standing one), ours to write
        // while `self` lives; `within + len` lies inside them.
        unsafe { std::slice::from_raw_parts_mut((self.at + self.within) as *mut u8, self.len) }
    }
}

/// A window on bytes `[offset, offset + len)` of `pages` when they are
/// consecutive pages of one allocation (how titles usually hand them out);
/// `None` otherwise (pages of several allocations, out of order, or
/// unknown, or a host failure), which `write_physical` then handles or
/// reports.
pub(crate) fn page_window(pages: &[usize], offset: usize, len: usize) -> Option<PageWindow> {
    let runs = runs(pages, offset, len)?;
    let [(slice, n)] = runs.as_slice() else {
        return None;
    };
    let (view, at) = match Section::standing_pages(slice, *n) {
        Some(at) => (None, at),
        None => {
            let view = View::map(slice, *n)?;
            victory_gpu::remap_part(23, 1);
            let at = view.at.Value as usize;
            (Some(view), at)
        }
    };
    Some(PageWindow {
        _view: view,
        at,
        pages: *n,
        within: offset % PAGE,
        len,
        slice: slice.clone(),
    })
}

/// The title addresses that show bytes `[offset, offset + len)` of `pages`
/// now, byte for byte, as runs (address, bytes) in address order: a write
/// to the pages through a view of our own ([`page_window`],
/// [`write_physical`]) lands there too, and nothing that watches those
/// addresses sees it (the GPU side's guards fault only on a write at the
/// guarded address itself). Empty if no view shows them. Byte for byte,
/// not by whole pages: the title packs several small textures into one
/// page and fills each with a request of its own.
pub(crate) fn shown_at(pages: &[usize], offset: usize, len: usize) -> Vec<(usize, usize)> {
    let Some(end) = offset.checked_add(len) else {
        return Vec::new();
    };
    let first = offset / PAGE;
    let Some(touched) = pages.get(first..end.div_ceil(PAGE)) else {
        return Vec::new();
    };
    let mut pieces: Vec<(usize, usize)> = Vec::new();
    {
        let physical = physical();
        for (i, page) in touched.iter().enumerate() {
            let Some(addresses) = physical.pages.get(page).and_then(|slice| physical.shown.get(&slice.key(0))) else {
                continue;
            };
            // The bytes of this page that the write covers.
            let lo = if i == 0 { offset % PAGE } else { 0 };
            let hi = (end - (first + i) * PAGE).min(PAGE);
            pieces.extend(addresses.iter().map(|&at| (at + lo, hi - lo)));
        }
    }
    pieces.sort_unstable();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (at, bytes) in pieces {
        match runs.last_mut() {
            Some((start, n)) if *start + *n == at => *n += bytes,
            _ => runs.push((at, bytes)),
        }
    }
    runs
}

/// Bytes `[offset, offset + len)` of `pages` have been written through a
/// view of our own: the GPU side is told at every title address that
/// shows them (`victory_gpu::title_memory_written`; what it does with it
/// is `VICTORY_PAGE_WRITES`' to say, and it counts either way). Call when
/// the bytes are there, and without the page table's lock ([`shown_at`]
/// takes and leaves it).
pub(crate) fn pages_written(pages: &[usize], offset: usize, len: usize) {
    for (at, bytes) in shown_at(pages, offset, len) {
        victory_gpu::title_memory_written(at, bytes, true);
    }
}

/// Maps `n` pages at `address`, in place of what is mapped there; null
/// `pages` unmaps. Returns `address`, or null if a page or the host fails.
pub extern "system" fn XMemMapPhysicalPages(
    address: *mut c_void,
    n: usize,
    pages: *const usize,
) -> *mut c_void {
    // (`VICTORY_SOFT_VIEWS`: the call timed for its line; first, so that the line is said with no lock held.)
    let _timed = soft::Timed::title();
    let mut physical = victory_gpu::remap_timed(0, physical);
    // Until the pages are mapped again: `unmap` takes whole views away and
    // maps what stays of them again, and a mapped view is a reservation
    // until it is committed. A read of title memory in place must not fall
    // into that gap (`victory_gpu::title_memory_remapping`).
    let _changing = victory_gpu::title_memory_remapping();
    victory_gpu::remap_part(17, 1);
    map_pages(&mut physical, address, n, pages)
}

/// [`XMemMapPhysicalPages`] with both locks held by the caller.
fn map_pages(physical: &mut Physical, address: *mut c_void, n: usize, pages: *const usize) -> *mut c_void {
    let base = address as usize;
    if remap_lean() && !pages.is_null() && n > 0 {
        // SAFETY: the title passes `n` page numbers.
        let asked = unsafe { std::slice::from_raw_parts(pages, n) };
        let as_it_is = asked.iter().enumerate().all(|(k, page)| {
            physical.pages.get(page).is_some_and(|s| page_at(physical, base + k * PAGE) == Some(s.key(0)))
        });
        if as_it_is {
            victory_gpu::remap_part(20, n as u64);
            return address;
        }
    }
    unmap(physical, base, n * PAGE);
    if pages.is_null() {
        return address;
    }
    // SAFETY: the title passes `n` page numbers.
    let pages = unsafe { std::slice::from_raw_parts(pages, n) };
    let mut i = 0;
    while i < n {
        let Some(first) = physical.pages.get(&pages[i]).cloned() else {
            tracing::warn!(page = pages[i], "XMemMapPhysicalPages: unknown page");
            return std::ptr::null_mut();
        };
        // One view per run of consecutive slices of one section.
        let run = 1 + pages[i + 1..]
            .iter()
            .zip(1..)
            .take_while(|&(page, k)| {
                physical.pages.get(page).is_some_and(|s| {
                    Arc::ptr_eq(&s.section, &first.section) && s.index == first.index + k
                })
            })
            .count();
        if !map(physical, base + i * PAGE, run * PAGE, first) {
            return std::ptr::null_mut();
        }
        i += run;
    }
    address
}

/// `VICTORY_REMAP_LEAN=1` (off by default): less work for the system per
/// remapping. A page asked for at an address that already shows it is left
/// as it is (no unmapping, no mapping), and the placeholder is split only
/// when mapping into it fails (after one page's view is unmapped the
/// placeholder left is that page's, and the split call does nothing but
/// cost a call). While the title streams it remaps 1,000 to 8,000 pages a
/// frame, and each unmapping or mapping costs 0.05 to 0.56 ms in the system
/// (lod-streaming 11-25: 400 to 2,100 ms a frame in the club cutscene).
fn remap_lean() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REMAP_LEAN").is_some_and(|v| v == "1"))
}

/// The page `address` shows now, as [`Physical::shown`] names it.
fn page_at(physical: &Physical, address: usize) -> Option<(usize, usize)> {
    physical
        .views
        .range(..=address)
        .next_back()
        .filter(|(base, (size, _))| address < **base + *size)
        .map(|(base, (_, slice))| slice.key((address - base) / PAGE))
}

/// `VICTORY_REMAP_TOUCHED=1` (diagnostics, off by default): at each view's
/// unmapping, whether any page of it was ever touched is asked of the
/// system and counted, apart for the views the card's page copies mapped. A
/// view nothing touched could have gone unmapped all along.
fn remap_touched() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REMAP_TOUCHED").is_some_and(|v| v == "1"))
}

/// Whether a page of the view `[at, at + size)` is in the working set (it
/// was touched since it was mapped); only the first 16 pages are asked.
fn touched(at: usize, size: usize) -> bool {
    let mut pages = [PSAPI_WORKING_SET_EX_INFORMATION {
        VirtualAddress: std::ptr::null_mut(),
        // SAFETY: plain data.
        VirtualAttributes: unsafe { std::mem::zeroed() },
    }; 16];
    let n = (size / 4096).clamp(1, pages.len());
    for (k, page) in pages.iter_mut().enumerate().take(n) {
        page.VirtualAddress = (at + k * 4096) as *mut c_void;
    }
    // SAFETY: a buffer of `n` entries for our own process.
    let ok = unsafe {
        K32QueryWorkingSetEx(
            GetCurrentProcess(),
            pages.as_mut_ptr().cast(),
            (n * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
        )
    };
    // SAFETY: the union's flags, written by the query.
    ok != 0 && pages[..n].iter().any(|p| unsafe { p.VirtualAttributes.Flags } & 1 != 0)
}

/// `VICTORY_SCATTER_ONE_LOCK=1` (off by default): a scatter call takes the
/// page table and the remapping lock once for all its pages, not once per
/// page; texture refreshes read in place wait for each taking of the
/// remapping lock (lod-streaming 11-25).
fn scatter_one_lock() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SCATTER_ONE_LOCK").is_some_and(|v| v == "1"))
}

/// One page at each address; null `pages`, or a page number 0, unmaps
/// (the title passes 0 for addresses to clear).
pub extern "system" fn XMemMapPhysicalPagesScatter(
    addresses: *const *mut c_void,
    n: usize,
    pages: *const usize,
) -> BOOL {
    if addresses.is_null() {
        return 0;
    }
    let _timed = soft::Timed::title();
    victory_gpu::remap_part(18, 1);
    let mut held =
        scatter_one_lock().then(|| (victory_gpu::remap_timed(0, physical), victory_gpu::title_memory_remapping()));
    for i in 0..n {
        // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
        let (address, page) = unsafe {
            (
                *addresses.add(i),
                if pages.is_null() || *pages.add(i) == 0 {
                    std::ptr::null()
                } else {
                    pages.add(i)
                },
            )
        };
        let mapped = match held.as_mut() {
            Some((physical, _)) => map_pages(physical, address, 1, page),
            None => XMemMapPhysicalPages(address, 1, page),
        };
        if mapped.is_null() {
            return 0;
        }
    }
    1
}

/// Maps the physical pages shown at `[from, from + len)` at `to` as well,
/// in place of what `to` shows; `from` 0 unmaps. The GPU's page-mapping
/// copies (`victory_gpu`, queue `CopyPageMappingsBatchX`):
/// the title maps pages into a pool view, then has the GPU map them into its tiled
/// heap. Page by page; false if a source page is not mapped physical memory.
///
/// `VICTORY_SOFT_VIEWS=copies`: such a view is kept in the books alone ([`soft`]) and mapped only when
/// something touches it; `verify`: mapped as ever, and noted as one that would be kept.
pub fn map_alias(to: u64, from: u64, len: u64) -> bool {
    // (First: the line is said when it drops, with no lock held.)
    let _timed = soft::Timed::copies();
    let (to, from, len) = (to as usize, from as usize, len as usize);
    let mut physical = victory_gpu::remap_timed(0, physical);
    // As in `XMemMapPhysicalPages`: no read in place meets the gap.
    let _changing = victory_gpu::title_memory_remapping();
    victory_gpu::remap_part(19, 1);
    let lean = remap_lean() && from != 0;
    if !lean {
        unmap(&mut physical, to, len);
    }
    for k in (0..len).step_by(PAGE) {
        if from == 0 {
            break;
        }
        let at = from + k;
        let Some(slice) = physical
            .views
            .range(..=at)
            .next_back()
            .filter(|(base, (size, _))| at < *base + size)
            .map(|(base, (_, s))| Slice {
                index: s.index + (at - base) / PAGE,
                section: s.section.clone(),
            })
        else {
            if lean {
                // As without the switch: nothing of the range stays mapped
                // past a page that has no source.
                unmap(&mut physical, to + k, len - k);
            }
            return false;
        };
        if lean {
            if page_at(&physical, to + k) == Some(slice.key(0)) {
                victory_gpu::remap_part(20, 1);
                continue;
            }
            unmap(&mut physical, to + k, PAGE);
        }
        // (`VICTORY_SOFT_VIEWS=copies`) Kept in the books alone: no call to the host.
        if soft::keep(&mut physical, to + k, &slice) {
            physical.by_card.insert(to + k);
            continue;
        }
        let would = (soft::mode() == soft::VERIFY).then(|| slice.clone());
        if !map(&mut physical, to + k, PAGE, slice) {
            return false;
        }
        if let Some(slice) = would {
            soft::would(to + k, &slice);
        }
        physical.by_card.insert(to + k);
    }
    true
}

/// Maps `slice` and the slices after it over `[base, base + len)`, which
/// must lie in one placeholder.
fn map(physical: &mut Physical, base: usize, len: usize, slice: Slice) -> bool {
    use victory_gpu::framelog::{T, add};
    let started = std::time::Instant::now();
    // SAFETY: splits the placeholder around the range (failing harmlessly
    // when the range is the whole placeholder), then maps the section
    // there; both act only on placeholders.
    let mapping = std::time::Instant::now();
    let split = || {
        let splitting = std::time::Instant::now();
        // SAFETY: acts only on a placeholder; fails harmlessly when the
        // range is the whole placeholder.
        unsafe {
            VirtualFree(
                base as *mut c_void,
                len,
                MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
            )
        };
        victory_gpu::remap_part(21, splitting.elapsed().as_nanos() as u64);
        victory_gpu::remap_part(22, 1);
    };
    let map_view = || {
        // SAFETY: maps the section into a placeholder of exactly the range.
        unsafe {
            MapViewOfFile3(
                slice.section.0,
                GetCurrentProcess(),
                base as *const c_void,
                (slice.index * PAGE) as u64,
                len,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        }
    };
    let view = if remap_lean() {
        // The placeholder is often the range already (a view of the same
        // size was unmapped there): split only if mapping fails.
        let view = map_view();
        if view.Value as usize == base {
            view
        } else {
            split();
            map_view()
        }
    } else {
        split();
        map_view()
    };
    victory_gpu::remap_part(2, mapping.elapsed().as_nanos() as u64);
    victory_gpu::remap_part(15, 1);
    victory_gpu::remap_part(16, len as u64);
    if view.Value as usize != base {
        tracing::warn!(
            address = format_args!("{base:#x}"),
            len,
            error = %std::io::Error::last_os_error(),
            "mapping physical pages failed (not a placeholder?)"
        );
        return false;
    }
    let mapped = std::time::Instant::now();
    add(T::RemapMapUs, (mapped - started).as_micros() as u64);
    if !victory_gpu::remap_timed(3, || commit(base, len)) {
        // SAFETY: the view just mapped, back to a placeholder.
        unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) };
        return false;
    }
    let committed = std::time::Instant::now();
    add(T::RemapCommitUs, (committed - mapped).as_micros() as u64);
    // New contents, read-write: the GPU side's copies no longer guard it.
    victory_gpu::title_memory_remapped(base, len);
    // What the range shows now, for the GPU side's in-place census.
    victory_gpu::title_memory_view(base, len, slice.section.0 as usize, (slice.index * PAGE) as u64);
    add(T::RemapNotesUs, committed.elapsed().as_micros() as u64);
    {
        let mut apart = SHOWN.lock().unwrap_or_else(|e| e.into_inner());
        for k in 0..len.div_ceil(PAGE) {
            physical.shown.entry(slice.key(k)).or_default().push(base + k * PAGE);
            apart.entry(slice.key(k)).or_default().push(base + k * PAGE);
        }
    }
    physical.views.insert(base, (len, slice));
    true
}

/// Commits the section pages a view shows (once per page, whichever view).
fn commit(base: usize, len: usize) -> bool {
    if on_wine() {
        return true; // sections are committed whole there
    }
    // SAFETY: `[base, base + len)` is a view of a reserved section.
    if !unsafe { VirtualAlloc(base as *const c_void, len, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
        return true;
    }
    let error = std::io::Error::last_os_error();
    if error.raw_os_error() == Some(ERROR_COMMITMENT_LIMIT as i32) {
        let mut info = PERFORMANCE_INFORMATION {
            cb: size_of::<PERFORMANCE_INFORMATION>() as u32,
            ..Default::default()
        };
        // SAFETY: the buffer and size describe a writable PERFORMANCE_INFORMATION.
        let queried = unsafe { K32GetPerformanceInfo(&mut info, info.cb) } != 0;
        victory_loader::log_crash(&commit_limit_message(len, &error, queried.then_some(&info)));
    } else {
        tracing::warn!(len, %error, "committing physical pages failed");
    }
    false
}

fn commit_limit_message(
    len: usize,
    error: &std::io::Error,
    info: Option<&PERFORMANCE_INFORMATION>,
) -> String {
    let mut message = format!(
        "VIctory: Windows commit limit reached while committing {len} bytes of physical pages: {error}.\n"
    );
    if let Some(info) = info {
        use std::fmt::Write;

        let committed = info.CommitTotal * info.PageSize / MIB;
        let limit = info.CommitLimit * info.PageSize / MIB;
        let _ = writeln!(
            message,
            "System commit: {committed} MiB of {limit} MiB in use."
        );
    }
    message.push_str(
        "Close other applications or increase the Windows paging file size, then retry.\n",
    );
    message
}

/// Returns `[base, base + len)` to placeholders; views reaching past it
/// are mapped again outside it.
fn unmap(physical: &mut Physical, base: usize, len: usize) {
    // No bytes: no view to return. The search below would still find the
    // view holding `base` and cut it in two there, and its range of views
    // starting inside would run backwards (which `BTreeMap` panics on).
    if len == 0 {
        return;
    }
    let end = base + len;
    // Views do not overlap: the one holding `base`, then those starting
    // inside (the GPU's page mappings make one view per page).
    let first = physical
        .views
        .range(..=base)
        .next_back()
        .filter(|(at, (size, _))| *at + size > base)
        .map(|(at, _)| *at);
    let hit: Vec<usize> = first
        .into_iter()
        .chain(physical.views.range(base + 1..end).map(|(at, _)| *at))
        .collect();
    for at in hit {
        let Some((size, slice)) = physical.views.remove(&at) else {
            continue;
        };
        {
            let mut apart = SHOWN.lock().unwrap_or_else(|e| e.into_inner());
            for k in 0..size.div_ceil(PAGE) {
                for table in [&mut physical.shown, &mut *apart] {
                    if let std::collections::hash_map::Entry::Occupied(mut o) = table.entry(slice.key(k)) {
                        o.get_mut().retain(|&shown| shown != at + k * PAGE);
                        if o.get().is_empty() {
                            o.remove();
                        }
                    }
                }
            }
        }
        use victory_gpu::framelog::{T, add};
        let started = std::time::Instant::now();
        // (`VICTORY_SOFT_VIEWS`) A view in the books alone leaves them here, before the word below, and has
        // nothing mapped to take away: no call to the host, and none counted.
        let mapped = soft::take(at) != Some(false);
        victory_gpu::title_memory_remapped(at, size);
        let card = physical.by_card.remove(&at);
        if mapped {
            victory_gpu::remap_part(12, 1);
            victory_gpu::remap_part(13, size as u64);
            if remap_touched() {
                let asking = std::time::Instant::now();
                let part = 24 + 2 * usize::from(card) + usize::from(touched(at, size));
                victory_gpu::remap_part(part, 1);
                victory_gpu::remap_part(28, asking.elapsed().as_nanos() as u64);
            }
        }
        if at < base || at + size > end {
            victory_gpu::remap_part(14, 1);
        }
        let unmapping = std::time::Instant::now();
        let noted = std::time::Instant::now();
        add(T::RemapNotesUs, (noted - started).as_micros() as u64);
        if mapped {
            // SAFETY: a view we mapped; it becomes a placeholder again.
            unsafe {
                UnmapViewOfFile2(
                    GetCurrentProcess(),
                    MEMORY_MAPPED_VIEW_ADDRESS {
                        Value: at as *mut c_void,
                    },
                    MEM_PRESERVE_PLACEHOLDER,
                )
            };
            victory_gpu::remap_part(1, unmapping.elapsed().as_nanos() as u64);
            add(T::RemapUnmapUs, noted.elapsed().as_micros() as u64);
        }
        // What of the view lies outside the range asked for is mapped
        // again below: the whole view went for it.
        let outside = base.saturating_sub(at) + (at + size).saturating_sub(end);
        if outside != 0 {
            add(T::RemapCuts, 1);
            add(T::RemapCutBytes, outside as u64);
        }
        if at < base {
            map(physical, at, base - at, slice.clone());
        }
        if at + size > end {
            let index = slice.index + (end - at) / PAGE;
            map(physical, end, at + size - end, Slice { index, ..slice });
        }
    }
}

/// `VICTORY_SOFT_VIEWS` (off by default): the views of the GPU's page-mapping copies ([`map_alias`]: the
/// title's `CopyPageMappingsBatchX`) kept in our books alone.
///
/// After Op-lite / scarlett-local, victory-scarlett `scarlett-fox` bc264a4 (GPL-3.0-or-later), ported by hand
/// to this tree (which has no batch form, no table of holes and a guard side of its own: what differs is said
/// where it differs, here and in `victory_gpu`'s `watch`).
///
/// The title's GPU view of its streaming pool is never touched by its CPU, and each view of it cost a
/// `MapViewOfFile3` (with a split and a commit) and later an `UnmapViewOfFile2`, each behind the kernel's
/// address-space lock: in the opening's flashback 400 to 800 views made and as many let go a frame, some
/// hundred times what play does, and the frame rate follows that count run by run.
///
/// - `copies` (or `1`): such a view of one page is noted in [`Physical`], [`SHOWN`] and told to the GPU side
///   as mapped, exactly as [`map`] does, and the host maps nothing: it keeps the placeholder it has there.
///   Taking the view away calls nothing either. Only a page of a section that has a standing view
///   ([`Section::standing`]) is kept so; another is mapped as before (counted). The page is committed: the
///   slice comes from a view in [`Physical::views`], and a view is recorded there only once all its pages are
///   committed ([`map`]) or by [`keep`] from such a one. The GPU side reads such a view from its pages
///   ([`read`]), guards it in its books, and has it made real ([`make_real`]) before anything that does not
///   fault (our writes, the kernel's, the title's questions to the host about it); anything that faults (the
///   title's CPU, a direct read of ours) has it made real in the GPU side's fault case, and the access is made
///   again. `keep` calls the host for nothing; `make_real` maps, and cuts the page's own placeholder out of a
///   larger one only if mapping fails.
/// - `verify`: every such view is mapped as before (no change at all) and recorded as one that would be kept;
///   our reads of it are compared with what the books would have given, and our writes and the kernel's that
///   would have made one real are counted.
///
/// Nothing here waits for a mapping call. [`BOOKS`] is held only for its own map's changes, a copy out of the
/// standing view into host memory and the one `MapViewOfFile3` of a view made real; nothing that holds it
/// takes another lock or calls the GPU side but to clear a bit. Lock order where both are held: [`PHYSICAL`],
/// the remapping lock, the GPU side's guards, then [`BOOKS`].
///
/// The line, every five seconds: "soft views (VICTORY_SOFT_VIEWS=...) ...", with the counts that must be 0.
mod soft {
    use std::collections::{BTreeMap, HashSet};
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::{LazyLock, RwLock};

    use windows_sys::Win32::System::Memory::{
        MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MapViewOfFile3, PAGE_READONLY, PAGE_READWRITE,
        VirtualFree, VirtualProtect,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    use super::{PAGE, Physical, SHOWN, Slice};

    pub(super) const OFF: u8 = 0;
    pub(super) const COPIES: u8 = 1;
    pub(super) const VERIFY: u8 = 2;

    #[cfg(test)]
    thread_local! {
        /// (Tests) The mode on this thread, in the process's place.
        static TEST_MODE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
    }

    fn hooks() -> victory_gpu::SoftViews {
        victory_gpu::SoftViews { read, make_real, holds, verify }
    }

    /// (Tests) This thread keeps views as `mode` says, with the hooks set.
    #[cfg(test)]
    pub(super) fn test_mode(mode: u8) {
        static HOOKS: std::sync::Once = std::sync::Once::new();
        HOOKS.call_once(|| victory_gpu::use_soft_views(hooks()));
        TEST_MODE.with(|m| m.set(Some(mode)));
    }

    pub(super) fn mode() -> u8 {
        #[cfg(test)]
        if let Some(mode) = TEST_MODE.with(std::cell::Cell::get) {
            return mode;
        }
        static MODE: LazyLock<u8> = LazyLock::new(|| {
            let mode = match std::env::var("VICTORY_SOFT_VIEWS").as_deref().map(str::trim) {
                Ok("copies" | "1") => COPIES,
                Ok("verify") => VERIFY,
                _ => OFF,
            };
            if mode != OFF {
                victory_gpu::use_soft_views(hooks());
                tracing::info!(
                    mode = if mode == COPIES { "copies" } else { "verify" },
                    "VICTORY_SOFT_VIEWS: the views of the GPU's page-mapping copies are kept in the books alone until \
                     something touches them (verify: mapped as ever, and what the books would have read compared)"
                );
            }
            mode
        });
        *MODE
    }

    #[derive(Default)]
    struct Books {
        /// Views in the books alone, of one page each, by address: what they show.
        soft: BTreeMap<usize, Slice>,
        /// Views that were and were made real (mapped: ours to let go as any view).
        made: HashSet<usize>,
        /// (verify) Views mapped as before that would be in the books.
        would: BTreeMap<usize, Slice>,
    }

    static BOOKS: LazyLock<RwLock<Books>> = LazyLock::new(Default::default);

    fn books() -> std::sync::RwLockReadGuard<'static, Books> {
        BOOKS.read().unwrap_or_else(|e| e.into_inner())
    }

    fn books_mut() -> std::sync::RwLockWriteGuard<'static, Books> {
        BOOKS.write().unwrap_or_else(|e| e.into_inner())
    }

    /// Since the last line ([`line`]).
    static N: [AtomicU64; 20] = [const { AtomicU64::new(0) }; 20];
    const KEPT: usize = 0;
    const GONE_SOFT: usize = 1;
    /// ..6: by `victory_gpu::SOFT_BY_*`.
    const REAL_BY: usize = 2;
    const MAPS_SPARED: usize = 6;
    const UNMAPS_SPARED: usize = 7;
    const NOT_KEPT: usize = 8;
    const MAKE_FAILED: usize = 9;
    const COPY_CALLS: usize = 10;
    const COPY_NS: usize = 11;
    const COPY_LONGEST: usize = 12;
    const TITLE_CALLS: usize = 13;
    const TITLE_NS: usize = 14;
    const TITLE_LONGEST: usize = 15;
    const WOULD: usize = 16;
    const SPLITS: usize = 17;
    const GONE_REAL: usize = 18;
    /// (verify) Pages that differed at one look and were the same a millisecond on.
    const ONCE: usize = 19;
    /// Views in the books now (not since the last line).
    static NOW: AtomicU64 = AtomicU64::new(0);
    /// Views that could not be made real, since the start (must be 0).
    static FAILED: AtomicU64 = AtomicU64::new(0);

    fn count(what: usize, n: u64) {
        N[what].fetch_add(n, Relaxed);
    }

    /// `[base, base + PAGE)` to show `slice`, kept in the books alone if it can be (`copies`): noted as [`super::map`]
    /// notes a view it mapped, with no call to the host. Whether it was; if not, the caller maps it as before.
    pub(super) fn keep(physical: &mut Physical, base: usize, slice: &Slice) -> bool {
        if mode() != COPIES {
            return false;
        }
        // The books read its bytes through the section's standing view.
        if slice.section.standing().is_none() {
            count(NOT_KEPT, 1);
            return false;
        }
        // The GPU side's word for it, in the place of `title_memory_remapped`: known there as a view in the books
        // from the moment it is in them (under the guards' lock), and only then are its tables told of new
        // contents.
        victory_gpu::soft_view_noted(base, PAGE, &|| {
            books_mut().soft.insert(base, slice.clone());
        });
        NOW.fetch_add(1, Relaxed);
        // From here on as `map`, after its calls to the host.
        victory_gpu::title_memory_view(base, PAGE, slice.section.0 as usize, (slice.index * PAGE) as u64);
        {
            let mut apart = SHOWN.lock().unwrap_or_else(|e| e.into_inner());
            physical.shown.entry(slice.key(0)).or_default().push(base);
            apart.entry(slice.key(0)).or_default().push(base);
        }
        physical.views.insert(base, (PAGE, slice.clone()));
        count(KEPT, 1);
        count(MAPS_SPARED, 1);
        true
    }

    /// (verify) `[base, base + PAGE)` was mapped as before and would have been kept.
    pub(super) fn would(base: usize, slice: &Slice) {
        if mode() != VERIFY || slice.section.standing().is_none() {
            return;
        }
        books_mut().would.insert(base, slice.clone());
        victory_gpu::soft_view_would(base, PAGE, true);
        count(WOULD, 1);
    }

    /// The view at `at` is being taken away: `Some(false)` if it was in the books alone (nothing is mapped
    /// there, nothing to unmap), `Some(true)` if it was and was made real (or, verify, would have been),
    /// `None` if it is none of ours here.
    pub(super) fn take(at: usize) -> Option<bool> {
        if mode() == OFF {
            return None;
        }
        let mut b = books_mut();
        if b.soft.remove(&at).is_some() {
            drop(b);
            NOW.fetch_sub(1, Relaxed);
            victory_gpu::soft_view_gone(at, PAGE);
            count(GONE_SOFT, 1);
            count(UNMAPS_SPARED, 1);
            return Some(false);
        }
        if b.made.remove(&at) {
            drop(b);
            victory_gpu::soft_view_gone(at, PAGE);
            count(GONE_REAL, 1);
            return Some(true);
        }
        if b.would.remove(&at).is_some() {
            drop(b);
            victory_gpu::soft_view_would(at, PAGE, false);
            return Some(true);
        }
        None
    }

    /// `victory_gpu::SoftViews::read`: the bytes of the view in the books that holds `at`, from `at` to its end
    /// or `len` bytes, copied to `to` (host memory); or how far it is to the next such view.
    pub(super) fn read(at: usize, to: *mut u8, len: usize) -> (bool, usize) {
        let b = books();
        if let Some((&base, slice)) = b.soft.range(..=at).next_back()
            && at < base + PAGE
        {
            let n = (base + PAGE - at).min(len);
            if let Some(window) = slice.section.standing() {
                // SAFETY: committed bytes of the section's standing view, which the slice held in the books
                // keeps mapped; `to` has room for `len` bytes of host memory.
                unsafe {
                    std::ptr::copy_nonoverlapping((window + slice.index * PAGE + (at - base)) as *const u8, to, n);
                }
                return (true, n);
            }
        }
        let next = b.soft.range(at.saturating_add(1)..).next().map(|(&base, _)| base);
        (false, next.map_or(len, |next| (next - at).min(len)))
    }

    /// `victory_gpu::SoftViews::holds`: whether a view in the books overlaps `[at, at + len)`.
    pub(super) fn holds(at: usize, len: usize) -> bool {
        let end = at.saturating_add(len.max(1));
        books().soft.range(at.saturating_sub(PAGE - 1)..end).next().is_some()
    }

    /// `victory_gpu::SoftViews::make_real`: every view in the books that overlaps `[at, at + len)` is mapped,
    /// read-only where `read_only` says so of its block. Never logs (it may run in the fault case): what
    /// fails is counted for [`line`].
    fn make_real(at: usize, len: usize, read_only: &dyn Fn(usize) -> bool, by: u8) -> bool {
        let end = at.saturating_add(len.max(1));
        let mut b = books_mut();
        let mut any = false;
        // One view after the other, the lowest first.
        let mut from = at.saturating_sub(PAGE - 1);
        loop {
            let Some((base, slice)) = b.soft.range(from..end).next().map(|(&base, slice)| (base, slice.clone())) else {
                break;
            };
            from = base + 1;
            // Mapped read-write and then made read-only where asked: a view mapped read-only could never be
            // opened again.
            let read_only = read_only(base / PAGE);
            let map = || {
                // SAFETY: the section over a placeholder of exactly the page; acts only on a placeholder.
                unsafe {
                    MapViewOfFile3(
                        slice.section.0,
                        GetCurrentProcess(),
                        base as *const c_void,
                        (slice.index * PAGE) as u64,
                        PAGE,
                        MEM_REPLACE_PLACEHOLDER,
                        PAGE_READWRITE,
                        std::ptr::null_mut(),
                        0,
                    )
                }
                .Value as usize
                    == base
            };
            let mut mapped = map();
            if !mapped {
                // The placeholder there is larger than the page (nothing was cut when the view was kept): the
                // page's own is cut out of it, and the mapping asked for once more.
                // SAFETY: acts only on a placeholder; fails harmlessly on one that is the page's own.
                if unsafe { VirtualFree(base as *mut c_void, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) } != 0 {
                    count(SPLITS, 1);
                }
                mapped = map();
            }
            if !mapped {
                count(MAKE_FAILED, 1);
                FAILED.fetch_add(1, Relaxed);
                continue;
            }
            if read_only {
                let mut old = 0;
                // SAFETY: the view just mapped; only its protection changes.
                if unsafe { VirtualProtect(base as *const c_void, PAGE, PAGE_READONLY, &mut old) } == 0 {
                    count(MAKE_FAILED, 1);
                    FAILED.fetch_add(1, Relaxed);
                }
            }
            b.soft.remove(&base);
            b.made.insert(base);
            NOW.fetch_sub(1, Relaxed);
            victory_gpu::soft_view_real(base, PAGE);
            count(REAL_BY + usize::from(by.min(3)), 1);
            any = true;
        }
        any
    }

    /// `victory_gpu::SoftViews::verify`: each view of `[at, at + len)` that would be in the books, its page as
    /// mapped against the same page in the standing view: (the same, differing). A page that differs is looked
    /// at once more, a millisecond on, before it counts: DirectStorage fills pool pages through views of our
    /// own while this compares (counted apart, [`ONCE`]).
    pub(super) fn verify(at: usize, len: usize) -> (u64, u64) {
        let end = at.saturating_add(len);
        let b = books();
        let (mut same, mut differ) = (0, 0);
        for (&base, slice) in b.would.range(at.saturating_sub(PAGE - 1)..end) {
            let Some(window) = slice.section.standing() else { continue };
            let look = || {
                // SAFETY: a view mapped for real (its unmapping waits for the books: `take`), and the same
                // page, committed, in the section's standing view.
                unsafe {
                    (
                        std::slice::from_raw_parts(base as *const u8, PAGE),
                        std::slice::from_raw_parts((window + slice.index * PAGE) as *const u8, PAGE),
                    )
                }
            };
            let (here, there) = look();
            if here == there {
                same += 1;
                continue;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
            let (here, there) = look();
            if here == there {
                count(ONCE, 1);
                same += 1;
                continue;
            }
            differ += 1;
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Relaxed) < 20 {
                let k = here.iter().zip(there).position(|(a, b)| a != b).unwrap_or(0);
                tracing::warn!(
                    view = format_args!("{base:#x}"),
                    section = format_args!("{:#x}", slice.section.0 as usize),
                    page = slice.index,
                    first_byte = k,
                    "soft views (VICTORY_SOFT_VIEWS=verify): a view's bytes differ from what the books read, at two \
                     looks a millisecond apart (must not be)"
                );
            }
        }
        (same, differ)
    }

    /// The title asks the host about `[at, at + len)` (a question, an allocation at an address): views in the
    /// books there are made real first.
    pub(super) fn title_asks(at: usize, len: usize) {
        if mode() == COPIES {
            victory_gpu::soft_make_real(at, len, victory_gpu::SOFT_BY_TITLE_CALL);
        }
    }

    thread_local! {
        static DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }

    /// Times a mapping call, the outermost on its thread, while it lives (counted with the switch set, `verify`
    /// too: the two runs compare), and has the line said when it is over.
    pub(super) struct Timed(Option<(std::time::Instant, usize)>);

    impl Timed {
        pub(super) fn copies() -> Timed {
            Timed::begin(COPY_CALLS)
        }

        pub(super) fn title() -> Timed {
            Timed::begin(TITLE_CALLS)
        }

        fn begin(kind: usize) -> Timed {
            if mode() == OFF {
                return Timed(None);
            }
            let outer = DEPTH.with(|d| {
                d.set(d.get() + 1);
                d.get() == 1
            });
            Timed(outer.then(|| (std::time::Instant::now(), kind)))
        }
    }

    impl Drop for Timed {
        fn drop(&mut self) {
            if mode() == OFF {
                return;
            }
            DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
            let Some((began, kind)) = self.0 else { return };
            let ns = began.elapsed().as_nanos() as u64;
            count(kind, 1);
            count(kind + 1, ns);
            N[kind + 2].fetch_max(ns, Relaxed);
            line();
        }
    }

    /// The line, every five seconds (said from a mapping call's end, with no lock held).
    fn line() {
        static LAST: AtomicU64 = AtomicU64::new(0);
        static START: LazyLock<std::time::Instant> = LazyLock::new(std::time::Instant::now);
        let now = START.elapsed().as_millis() as u64;
        let last = LAST.load(Relaxed);
        if now < last + 5000 || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
            return;
        }
        let n: Vec<u64> = N.iter().map(|n| n.swap(0, Relaxed)).collect();
        let g = victory_gpu::soft_view_counts();
        let [missed, differing] = victory_gpu::soft_view_totals();
        let ms = |ns: u64| ns as f64 / 1e6;
        tracing::info!(
            "soft views (VICTORY_SOFT_VIEWS={}), last {:.1} s: kept soft {} (in the books now {}), let go untouched {}, let go \
             after made real {}; made real by a fault of the title's or a host library's code {}, by a fault of our own code \
             {}, by our writes {}, by title calls {}; map calls spared {}, unmap calls spared {}, placeholders cut {}, not \
             kept (no standing view) {}; time in the mapping calls: copies {} calls {:.1} ms (longest {:.1} ms), title's \
             own {} calls {:.1} ms (longest {:.1} ms); reads from the books {} ({} KiB); guarded in the books {} here, {} \
             as another view; made real read-only for want of the guards' lock {}, of them opened by a write {}; MUST BE \
             0: made real FAILED {} (since the start {}), views the books hold MET AND NOT SERVED from them {} (since the \
             start {}); verify: views that would be kept {}, our reads of them {} ({} KiB), pages compared the same {}, \
             differed once and the same a millisecond on {}, DIFFERING {} (since the start {}, must be 0), our writes and \
             the kernel's that would make one real {}",
            match mode() {
                COPIES => "copies",
                _ => "verify",
            },
            (now - last) as f64 / 1e3,
            n[KEPT],
            NOW.load(Relaxed),
            n[GONE_SOFT],
            n[GONE_REAL],
            n[REAL_BY],
            n[REAL_BY + 1],
            n[REAL_BY + 2],
            n[REAL_BY + 3],
            n[MAPS_SPARED],
            n[UNMAPS_SPARED],
            n[SPLITS],
            n[NOT_KEPT],
            n[COPY_CALLS],
            ms(n[COPY_NS]),
            ms(n[COPY_LONGEST]),
            n[TITLE_CALLS],
            ms(n[TITLE_NS]),
            ms(n[TITLE_LONGEST]),
            g[0],
            g[1] >> 10,
            g[2],
            g[3],
            g[4],
            g[5],
            n[MAKE_FAILED],
            FAILED.load(Relaxed),
            g[11],
            missed,
            n[WOULD],
            g[6],
            g[7] >> 10,
            g[8],
            n[ONCE],
            g[9],
            differing,
            g[10]
        );
    }

    #[cfg(test)]
    pub(super) fn soft_now(at: usize) -> bool {
        books().soft.contains_key(&at)
    }

    #[cfg(test)]
    pub(super) fn made_now(at: usize) -> bool {
        books().made.contains(&at)
    }

    /// (Tests) The books say the view at `base`, mapped as before, would show `slice`.
    #[cfg(test)]
    pub(super) fn test_would(base: usize, slice: &Slice) {
        books_mut().would.insert(base, slice.clone());
    }

    /// (Tests) Views that could not be made real, since the start.
    #[cfg(test)]
    pub(super) fn failed() -> u64 {
        FAILED.load(Relaxed)
    }
}

/// The oldest layout we know; newer titles pass other flag values (Minecraft
/// 0x20000001) and read the same leading fields.
#[repr(C)]
#[derive(Debug, Default)]
pub struct WorkingSet {
    pub title_limit: usize,
    pub title_used: usize,
    pub tools_limit: usize,
    pub tools_used: usize,
    pub stack_used: u32,
    pub physical_pages: u32,
    pub gpu_optimal_limit: usize,
    pub gpu_optimal_used: usize,
    pub tools_gpu_optimal_limit: usize,
    pub tools_gpu_optimal_used: usize,
    pub kernel_pool_used: u32,
    pub kernel_pool_limit: u32,
}

/// The title's budget and our process's commit as what it uses. No tools
/// memory: a retail console.
// shortcut: all fields are filled whatever the flags ask for, and use is
// not split by bandwidth class (GPU-optimal use reads 0); track
// allocations per class if a title budgets from that field.
pub extern "system" fn XMemGetWorkingSetStatistics(_which: u32, out: *mut WorkingSet) -> BOOL {
    if out.is_null() {
        return 0;
    }
    let mut counters = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
    let (gpu_optimal, standard) = victory_gpu::console::current().title_memory();
    let mut stats = WorkingSet {
        title_limit: gpu_optimal + standard - TRANSFERRED.load(Ordering::Relaxed),
        title_used: counters.PagefileUsage,
        gpu_optimal_limit: gpu_optimal,
        ..Default::default()
    };
    // Diagnostics of the Series S start (fps-next 11-25), off unless set:
    // `VICTORY_WS_USED_MB` reports that many MB as used instead of the
    // process's commit, `VICTORY_WS_GPU_OPTIMAL_MB` that GPU-optimal limit
    // (Series S gives 0 now).
    let mb = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<usize>().ok()).map(|v| v << 20);
    if let Some(used) = mb("VICTORY_WS_USED_MB") {
        stats.title_used = used;
    }
    if let Some(limit) = mb("VICTORY_WS_GPU_OPTIMAL_MB") {
        stats.gpu_optimal_limit = limit;
    }
    // What the title is told, logged at the first asking and at every
    // 1,024th: "used" is all the process has committed, the layer's own
    // memory and the card's included (27 GB in run 60's gameplay against a
    // limit of 13.5 GB). A title that budgets its streaming from these two
    // figures believes it is far over its limit.
    // shortcut: the figure is not yet the title's own memory alone (its
    // heaps and the pages it mapped); count those if this line shows the
    // title asking.
    static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let asked = ASKED.fetch_add(1, Ordering::Relaxed);
    if asked < 8 || asked.is_multiple_of(1024) {
        tracing::info!(
            asked = asked + 1,
            which = _which,
            limit_mb = stats.title_limit >> 20,
            used_mb = stats.title_used >> 20,
            gpu_optimal_limit_mb = stats.gpu_optimal_limit >> 20,
            "the title asks how much memory it uses"
        );
    }
    // SAFETY: checked non-null; the title passes room for the structure.
    unsafe { out.write(stats) };
    1
}

/// Hands title memory (standard, in 2 MiB pages) to the system. The other
/// transfers involve tools memory, which a retail console has none of.
pub extern "system" fn XMemTransferMemory(kind: u32, size: usize) -> BOOL {
    const TITLE_TO_SYSTEM: u32 = 0;
    tracing::info!(kind, size, "XMemTransferMemory");
    if size == 0 {
        return 1;
    }
    let Some(size) = size.checked_next_multiple_of(2 * MIB) else {
        return 0;
    };
    let standard = victory_gpu::console::current().title_memory().1;
    let moved = kind == TITLE_TO_SYSTEM
        && TRANSFERRED
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |t| {
                t.checked_add(size).filter(|&t| t <= standard)
            })
            .is_ok();
    moved.into()
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "xmem",
        dlls: &["xmem.dll"],
        exports: vec![
            hle_export!(XMemAlloc),
            hle_export!(XMemFree),
            hle_export!(XMemAllocDefault),
            hle_export!(XMemFreeDefault),
            hle_export!(XMemIsToolsMemAvailable),
            hle_export!(XMemAllocatePhysicalPages),
            hle_export!(XMemFreePhysicalPages),
            hle_export!(XMemMapPhysicalPages),
            hle_export!(XMemMapPhysicalPagesScatter),
            hle_export!(XMemVirtualAlloc),
            hle_export!(XMemVirtualQuery),
            hle_export!(XMemGetWorkingSetStatistics),
            hle_export!(XMemTransferMemory),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commit_notifications_cover_both_blocks_of_an_unaligned_request() {
        let reservation = XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            MEM_RESERVE,
            0,
            PAGE_NOACCESS,
        );
        assert!(!reservation.is_null());
        let first = reservation as usize;
        let boundary = first + PAGE;
        let mut notified = None;
        let at = virtual_alloc(
            (boundary - 1) as _,
            2,
            MEM_COMMIT,
            0,
            PAGE_READWRITE,
            |start, size| {
                notified = Some(start..start + size);
            },
        );
        assert!(!at.is_null());
        assert!((at as usize) < boundary - 1);
        assert_eq!(query((boundary - 1) as _).host.State, MEM_COMMIT);
        assert_eq!(query(boundary as _).host.State, MEM_COMMIT);
        // SAFETY: this test owns the entire reservation.
        assert_ne!(unsafe { VirtualFree(reservation, 0, MEM_RELEASE) }, 0);
        let range = notified.expect("a successful commit notifies the GPU watch");
        assert_eq!(
            range.start / PAGE..range.end.div_ceil(PAGE),
            first / PAGE..first / PAGE + 2
        );
    }

    #[test]
    fn commit_notification_uses_the_chosen_address_for_a_null_request() {
        let mut notified = None;
        let at = virtual_alloc(
            std::ptr::null_mut(),
            PAGE,
            MEM_COMMIT,
            0,
            PAGE_READWRITE,
            |start, size| {
                notified = Some((start, size));
            },
        );
        assert!(!at.is_null());
        // SAFETY: this test owns the entire reservation.
        assert_ne!(unsafe { VirtualFree(at, 0, MEM_RELEASE) }, 0);
        assert_eq!(notified, Some((at as usize, PAGE)));
    }

    fn query(address: *const c_void) -> BasicInformation {
        // SAFETY: plain data; zero is a valid value.
        let mut info: BasicInformation = unsafe { std::mem::zeroed() };
        // SAFETY: a pseudo handle needs no closing.
        let process = unsafe { GetCurrentProcess() };
        assert_eq!(XMemVirtualQuery(process, address, &mut info), 1);
        info
    }

    #[test]
    fn alloc_honours_alignment_and_frees() {
        for (field, align) in [(0, 16), (4, 16), (0xc, 4096), (0x10, 64 * 1024)] {
            let attributes = field << ALIGNMENT_SHIFT | 1 << 29; // a graphics type
            let p = XMemAlloc(100, attributes);
            assert!(!p.is_null());
            assert_eq!(p as usize % align, 0, "field {field:#x}");
            // SAFETY: 100 bytes were allocated.
            unsafe { p.cast::<u8>().write_bytes(0xab, 100) };
            XMemFree(p, attributes);
        }
        let p = XMemAlloc(4096, ALLOC_32BIT);
        assert!(!p.is_null() && (p as usize) < 1 << 32);
        XMemFree(p, ALLOC_32BIT);
    }

    #[test]
    fn virtual_alloc_meets_console_constraints() {
        const GPU_READ_WRITE: u32 = 0x2000;
        let p = XMemVirtualAlloc(
            std::ptr::null_mut(),
            4 * MIB,
            PAGES_2M | MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | 7 << 12, // 40-bit addresses
            PAGE_READWRITE | GPU_READ_WRITE,
        );
        assert!(!p.is_null());
        assert_eq!(p as usize % (2 * MIB), 0);
        assert!((p as usize) < 1 << 40);
        let info = query(p);
        assert_eq!(info.host.State, MEM_COMMIT);
        assert_eq!(info.host.Protect, PAGE_READWRITE);
        assert_eq!(info.flags & GRAPHICS, GRAPHICS);
        // Write-watched, for the GPU side's copies.
        let (mut found, mut count, mut granularity) = ([0usize; 4], 4, 0);
        // SAFETY: room for `count` addresses.
        let watched = unsafe {
            windows_sys::Win32::System::Memory::GetWriteWatch(
                0,
                p,
                4 * MIB,
                found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        };
        assert_eq!(watched, 0);
        // SAFETY: our own reservation.
        assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
        assert_eq!(query(p).flags, 0);
        // No address field: above the 32-bit range and below 2^40, where
        // the console keeps it.
        let p = XMemVirtualAlloc(
            std::ptr::null_mut(),
            16 << 30,
            MEM_RESERVE,
            GRAPHICS,
            PAGE_NOACCESS,
        );
        assert!(!p.is_null() && (p as usize) >= 1 << 32, "{p:p}");
        assert!((p as usize) + (16 << 30) <= 1 << 40, "{p:p}");
        // SAFETY: our own reservation.
        assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn transfers_shrink_the_title_budget() {
        let mut before = WorkingSet::default();
        assert_eq!(XMemGetWorkingSetStatistics(0x2000_0001, &mut before), 1);
        assert!(before.title_used > 0);
        assert_eq!(XMemTransferMemory(0, 128 * MIB - 1), 1);
        assert_eq!(XMemTransferMemory(2, MIB), 0, "no tools memory");
        let standard = victory_gpu::console::current().title_memory().1;
        assert_eq!(XMemTransferMemory(0, standard), 0, "over budget");
        let mut after = WorkingSet::default();
        XMemGetWorkingSetStatistics(0x2000_0001, &mut after);
        assert_eq!(before.title_limit - after.title_limit, 128 * MIB);
    }

    #[test]
    fn statistics_have_the_console_layout() {
        assert_eq!(size_of::<WorkingSet>(), 0x50);
        assert_eq!(size_of::<BasicInformation>(), 0x40);
        assert_eq!(std::mem::offset_of!(WorkingSet, gpu_optimal_limit), 0x28);
    }

    #[test]
    fn commit_limit_report_includes_request_and_system_commit() {
        let error = std::io::Error::from_raw_os_error(ERROR_COMMITMENT_LIMIT as i32);
        let info = PERFORMANCE_INFORMATION {
            CommitTotal: 512,
            CommitLimit: 768,
            PageSize: 4096,
            ..Default::default()
        };
        let report = commit_limit_message(4 * MIB, &error, Some(&info));
        assert!(report.contains("4194304 bytes"));
        assert!(report.contains("2 MiB of 3 MiB in use"));
        let fallback = commit_limit_message(4 * MIB, &error, None);
        for report in [&report, &fallback] {
            assert!(report.contains("os error 1455"));
            assert!(report.contains("Windows paging file size"));
        }
        assert!(!fallback.contains("System commit:"));
    }

    #[test]
    fn physical_pages_map_alias_and_unmap() {
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        assert_eq!(n, 3);
        // Packed into 21 bits as `number >> 4`, as the title keeps them.
        for p in pages {
            assert_eq!((p >> 4 & 0x1f_ffff) << 4, p);
        }
        // Reservations of 64 KiB pages, as titles make them for mapping.
        let reserve = || {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                3 * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            )
        };
        let (a, b) = (reserve(), reserve());
        assert!(!a.is_null() && !b.is_null());
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE);
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);

        // The same page at a second address shows the same bytes.
        assert_eq!(
            XMemMapPhysicalPages(at(b, 1), 1, pages[2..].as_ptr()),
            at(b, 1)
        );
        // SAFETY: both pages are mapped read-write.
        unsafe {
            at(a, 2).cast::<u8>().write(7);
            assert_eq!(at(b, 1).cast::<u8>().read(), 7);
            a.cast::<u8>().write(1);
        }
        // Writes into pages (DirectStorage's) show through their views.
        assert!(write_physical(&pages[2..], 1, &[9]));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { at(b, 1).cast::<u8>().add(1).read() }, 9);

        // Unmapping the middle page keeps its neighbours.
        assert_eq!(
            XMemMapPhysicalPages(at(a, 1), 1, std::ptr::null()),
            at(a, 1)
        );
        assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(query(at(a, 2)).host.State, MEM_COMMIT);
        // SAFETY: still mapped.
        assert_eq!(unsafe { at(a, 2).cast::<u8>().read() }, 7);

        // A scattered page lands in the hole.
        let addresses = [at(a, 1)];
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, pages.as_ptr()),
            1
        );
        // SAFETY: page 0 is now mapped at both `a` and `a + PAGE`.
        assert_eq!(unsafe { at(a, 1).cast::<u8>().read() }, 1);
        // Page number 0 unmaps.
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, [0usize].as_ptr()),
            1
        );
        assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
        // The GPU's page-mapping copy: what `a + 2 pages` shows, at `b`.
        assert!(map_alias(b as u64, at(a, 2) as u64, PAGE as u64));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { b.cast::<u8>().read() }, 7);
        assert!(map_alias(b as u64, 0, PAGE as u64));
        assert_eq!(query(b).host.State, MEM_RESERVE);
        assert!(!map_alias(b as u64, at(a, 1) as u64, PAGE as u64));
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
        assert_eq!(XMemIsToolsMemAvailable(), 0);
    }

    /// The host's own answer about `address` (a question of the title's makes a view in the books real).
    fn host_state(address: *const c_void) -> u32 {
        // SAFETY: plain data; zero is a valid value.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        assert_ne!(unsafe { windows_sys::Win32::System::Memory::VirtualQuery(address, &mut info, size_of_val(&info)) }, 0);
        info.State
    }

    /// (`VICTORY_SOFT_VIEWS=copies`) A page-mapping copy's view kept in the books alone: the host has its
    /// placeholder there and maps nothing; the books read its page's bytes; a touch makes it real (the access
    /// made again), cutting the page's own placeholder out of the reservation only then, and so does a question
    /// of the title's; let go untouched it calls the host for nothing, and a view of the title's takes the place.
    #[test]
    fn views_of_the_copies_are_kept_in_the_books_alone() {
        soft::test_mode(soft::COPIES);
        let pages = allocate(2);
        let reserve =
            |pages: usize| XMemVirtualAlloc(std::ptr::null_mut(), pages * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        let (pool, gpu) = (reserve(2), reserve(3));
        assert!(!pool.is_null() && !gpu.is_null());
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE);
        assert_eq!(XMemMapPhysicalPages(pool, 2, pages.as_ptr()), pool);
        // SAFETY: mapped read-write.
        unsafe {
            pool.cast::<u8>().add(5).write(0x55);
            at(pool, 1).cast::<u8>().add(7).write(0x77);
        }
        // Two pages at the GPU view, the last two of its three.
        assert!(map_alias(at(gpu, 1) as u64, pool as u64, 2 * PAGE as u64));
        for k in [1, 2] {
            assert!(soft::soft_now(at(gpu, k) as usize), "page {k} in the books");
            assert_eq!(host_state(at(gpu, k)), MEM_RESERVE, "page {k}: nothing mapped");
        }
        // The books read what the pages hold, from inside one view to the next.
        let mut out = vec![0u8; PAGE];
        let from = at(gpu, 1) as usize + PAGE / 2;
        assert_eq!(soft::read(from, out.as_mut_ptr(), PAGE), (true, PAGE / 2));
        assert_eq!(soft::read(from + PAGE / 2, out[PAGE / 2..].as_mut_ptr(), PAGE / 2), (true, PAGE / 2));
        assert_eq!(out[PAGE / 2 + 7], 0x77);
        // Before the views: no view there, up to the first.
        assert_eq!(soft::read(gpu as usize, out.as_mut_ptr(), 2 * PAGE), (false, PAGE));
        assert!(soft::holds(gpu as usize, PAGE + 1) && !soft::holds(gpu as usize, PAGE));
        // The page shown as the title would see it, in our records.
        assert!(shown_at(&pages[..1], 0, PAGE).contains(&(at(gpu, 1) as usize, PAGE)));
        // A touch: made real (the GPU side's fault case) and read again.
        // SAFETY: the view in the books is made real by the read's fault.
        assert_eq!(unsafe { at(gpu, 1).cast::<u8>().add(5).read_volatile() }, 0x55);
        assert!(soft::made_now(at(gpu, 1) as usize) && !soft::soft_now(at(gpu, 1) as usize));
        assert_eq!(host_state(at(gpu, 1)), MEM_COMMIT);
        // (Its placeholder was cut out of the reservation for it: the pages beside it are as they were.)
        assert_eq!(host_state(gpu), MEM_RESERVE);
        assert!(soft::soft_now(at(gpu, 2) as usize));
        assert_eq!(host_state(at(gpu, 2)), MEM_RESERVE);
        // Read-write: nothing guards it.
        // SAFETY: mapped read-write now.
        unsafe { at(gpu, 1).cast::<u8>().add(6).write_volatile(0x66) };
        // SAFETY: the same page in the pool view.
        assert_eq!(unsafe { pool.cast::<u8>().add(6).read() }, 0x66);
        // A question of the title's makes the other real first.
        assert_eq!(query(at(gpu, 2)).host.State, MEM_COMMIT);
        assert!(soft::made_now(at(gpu, 2) as usize));
        // Let go (made real: unmapped as any view).
        assert!(map_alias(at(gpu, 1) as u64, 0, 2 * PAGE as u64));
        for k in [1, 2] {
            assert!(!soft::made_now(at(gpu, k) as usize) && !soft::soft_now(at(gpu, k) as usize));
            assert_eq!(host_state(at(gpu, k)), MEM_RESERVE);
        }
        // Kept again, and let go untouched: no call to the host, and a view of the title's then takes the place.
        assert!(map_alias(gpu as u64, at(pool, 1) as u64, PAGE as u64));
        assert!(soft::soft_now(gpu as usize));
        assert!(map_alias(gpu as u64, 0, PAGE as u64));
        assert!(!soft::soft_now(gpu as usize));
        assert_eq!(XMemMapPhysicalPages(gpu, 1, pages[1..].as_ptr()), gpu);
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { gpu.cast::<u8>().add(7).read() }, 0x77);
        // A view of the title's over one in the books takes its place.
        assert!(map_alias(at(gpu, 1) as u64, pool as u64, PAGE as u64));
        assert!(soft::soft_now(at(gpu, 1) as usize));
        assert_eq!(XMemMapPhysicalPages(at(gpu, 1), 1, pages[..1].as_ptr()), at(gpu, 1));
        assert!(!soft::soft_now(at(gpu, 1) as usize));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { at(gpu, 1).cast::<u8>().add(5).read() }, 0x55);
        // A copy of a copy: what a view in the books shows is kept at another address as well.
        assert!(map_alias(at(gpu, 2) as u64, pool as u64, PAGE as u64));
        assert_eq!(XMemMapPhysicalPages(at(gpu, 1), 1, std::ptr::null()), at(gpu, 1));
        assert!(map_alias(at(gpu, 1) as u64, at(gpu, 2) as u64, PAGE as u64));
        assert!(soft::soft_now(at(gpu, 1) as usize) && soft::soft_now(at(gpu, 2) as usize));
        assert_eq!(soft::read(at(gpu, 1) as usize + 5, out.as_mut_ptr(), 2), (true, 2));
        assert_eq!(out[..2], [0x55, 0x66]);
        assert_eq!(soft::failed(), 0, "no view that could not be made real");
        assert_eq!(XMemMapPhysicalPages(gpu, 3, std::ptr::null()), gpu);
        assert!(!soft::soft_now(at(gpu, 1) as usize) && !soft::soft_now(at(gpu, 2) as usize));
        assert_eq!(XMemMapPhysicalPages(pool, 2, std::ptr::null()), pool);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
        soft::test_mode(soft::OFF);
    }

    /// (`VICTORY_SOFT_VIEWS=copies`) A write of ours into the pages a view in the books shows (DirectStorage's,
    /// through a view of our own) leaves the view in the books, which read the new bytes; a write that goes
    /// through its address (the kernel's, for a file read) has it made real first.
    #[test]
    fn a_write_into_pages_leaves_their_view_in_the_books() {
        soft::test_mode(soft::COPIES);
        let pages = allocate(1);
        let reserve = || XMemVirtualAlloc(std::ptr::null_mut(), PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        let (pool, gpu) = (reserve(), reserve());
        assert!(!pool.is_null() && !gpu.is_null());
        assert_eq!(XMemMapPhysicalPages(pool, 1, pages.as_ptr()), pool);
        assert!(map_alias(gpu as u64, pool as u64, PAGE as u64));
        assert!(soft::soft_now(gpu as usize));
        assert!(write_physical(&pages, 3, &[0xab, 0xcd]));
        pages_written(&pages, 3, 2);
        assert!(soft::soft_now(gpu as usize), "still in the books");
        assert_eq!(host_state(gpu), MEM_RESERVE);
        let mut out = [0u8; 2];
        assert_eq!(soft::read(gpu as usize + 3, out.as_mut_ptr(), 2), (true, 2));
        assert_eq!(out, [0xab, 0xcd]);
        victory_gpu::kernel_will_write_through(gpu as usize + 100, 16);
        assert!(soft::made_now(gpu as usize));
        assert_eq!(host_state(gpu), MEM_COMMIT);
        // SAFETY: mapped read-write now.
        assert_eq!(unsafe { gpu.cast::<u8>().add(4).read() }, 0xcd);
        assert_eq!(XMemMapPhysicalPages(gpu, 1, std::ptr::null()), gpu);
        assert_eq!(XMemMapPhysicalPages(pool, 1, std::ptr::null()), pool);
        assert_eq!(XMemFreePhysicalPages(1, pages.as_ptr()), 1);
        soft::test_mode(soft::OFF);
    }

    /// (`VICTORY_SOFT_VIEWS=verify`) The copies' views are mapped as before and recorded as views that would be
    /// kept: the books read the same bytes; and a page that is made to differ is found.
    #[test]
    fn verify_maps_as_before_and_finds_a_page_that_differs() {
        soft::test_mode(soft::VERIFY);
        let pages = allocate(2);
        let reserve =
            |pages: usize| XMemVirtualAlloc(std::ptr::null_mut(), pages * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        let (pool, gpu) = (reserve(2), reserve(1));
        assert!(!pool.is_null() && !gpu.is_null());
        assert_eq!(XMemMapPhysicalPages(pool, 2, pages.as_ptr()), pool);
        // SAFETY: mapped read-write.
        unsafe {
            pool.cast::<u8>().add(9).write(0x99);
            pool.cast::<u8>().add(PAGE + 9).write(0x11);
        }
        assert!(map_alias(gpu as u64, pool as u64, PAGE as u64));
        assert_eq!(host_state(gpu), MEM_COMMIT, "mapped as before");
        assert!(!soft::soft_now(gpu as usize));
        assert_eq!(soft::verify(gpu as usize, PAGE), (1, 0));
        // Made to differ: the books are told that the view shows the pool's other page.
        let other = physical().pages.get(&pages[1]).cloned().expect("known page");
        soft::test_would(gpu as usize, &other);
        assert_eq!(soft::verify(gpu as usize, PAGE), (0, 1));
        // Forgotten with the view.
        assert!(map_alias(gpu as u64, 0, PAGE as u64));
        assert_eq!(soft::verify(gpu as usize, PAGE), (0, 0));
        assert_eq!(host_state(gpu), MEM_RESERVE);
        assert_eq!(XMemMapPhysicalPages(pool, 2, std::ptr::null()), pool);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
        soft::test_mode(soft::OFF);
    }

    /// A thread that reads a mapped page in place, as the GPU side reads a
    /// texture, never meets the moment in which the runtime has taken the
    /// page's view away to map it again: mapping the same pages at the same
    /// address unmaps the view and maps a new one, and without the lock the
    /// reader faults on a page "reserved, never committed" (the crashes of
    /// runs 71 and 74).
    #[test]
    fn a_read_in_place_never_meets_the_gap_of_a_remapping() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            3 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        // SAFETY: mapped read-write.
        unsafe { a.cast::<u8>().write(1) };
        let first = a as usize;
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let reader = {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let mut reads = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    let _reading = victory_gpu::title_memory_reading();
                    // SAFETY: the page is mapped whenever no change of
                    // mapping is under way, and none is while `_reading`
                    // is held.
                    assert_eq!(unsafe { (first as *const u8).read_volatile() }, 1);
                    reads += 1;
                }
                reads
            })
        };
        for _ in 0..2000 {
            // The same pages at the same address: the view goes and comes
            // back, with the same bytes.
            assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        }
        stop.store(true, Ordering::Relaxed);
        assert!(reader.join().expect("the reader never faulted") > 0);
        assert_eq!(XMemMapPhysicalPages(a, 3, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[test]
    fn mapping_no_pages_changes_nothing() {
        let pages = allocate(2);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 2, pages.as_ptr()), a);
        // SAFETY: both pages are mapped read-write.
        unsafe { a.cast::<u8>().write(5) };
        let second = a.wrapping_byte_add(PAGE);

        // A count of 0 at the start of a view, inside it and past it: with
        // pages, without (an unmap), and as the GPU's page-mapping copy.
        for at in [a, second, a.wrapping_byte_add(2 * PAGE)] {
            assert_eq!(XMemMapPhysicalPages(at, 0, pages.as_ptr()), at);
            assert_eq!(XMemMapPhysicalPages(at, 0, std::ptr::null()), at);
            assert!(map_alias(at as u64, a as u64, 0));
            assert!(map_alias(at as u64, 0, 0));
        }

        // The view is still the one view it was.
        let view = physical().views.get(&(a as usize)).map(|v| v.0);
        assert_eq!(view, Some(2 * PAGE));
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(query(second).host.State, MEM_COMMIT);
        // SAFETY: still mapped.
        assert_eq!(unsafe { a.cast::<u8>().read() }, 5);

        // A count of 1 still unmaps that page alone.
        assert_eq!(XMemMapPhysicalPages(second, 1, std::ptr::null()), second);
        assert_eq!(query(second).host.State, MEM_RESERVE);
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(XMemMapPhysicalPages(a, 1, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    /// `n` pages of one new allocation.
    fn allocate(n: usize) -> Vec<usize> {
        let (mut pages, mut given) = (vec![0; n], n);
        assert_eq!(
            XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
            1
        );
        assert_eq!(given, n);
        pages
    }

    /// The bytes of one page, through a view of our own.
    fn page_bytes(page: usize) -> Vec<u8> {
        let slice = physical().pages.get(&page).cloned().expect("known page");
        View::map(&slice, 1).expect("mapped").bytes().to_vec()
    }

    #[test]
    fn runs_group_consecutive_pages_of_one_allocation() {
        let (a, b) = (allocate(3), allocate(1));
        let lengths = |pages: &[usize], offset, len| {
            runs(pages, offset, len).map(|r| r.iter().map(|&(_, n)| n).collect::<Vec<_>>())
        };
        assert_eq!(lengths(&a, 0, 3 * PAGE), Some(vec![3]));
        // Only the pages the bytes reach.
        assert_eq!(lengths(&a, PAGE + 5, 10), Some(vec![1]));
        assert_eq!(lengths(&a, PAGE - 1, 2), Some(vec![2]));
        assert_eq!(lengths(&a, 0, 0), Some(vec![]));
        // Out of order, or across allocations: one run each.
        assert_eq!(
            lengths(&[a[0], a[2], a[1]], 0, 3 * PAGE),
            Some(vec![1, 1, 1])
        );
        assert_eq!(lengths(&[a[1], a[2], b[0]], 0, 3 * PAGE), Some(vec![2, 1]));
        // A slice that follows on in another section starts a run.
        assert_eq!(lengths(&[b[0], a[1]], 0, 2 * PAGE), Some(vec![1, 1]));
        // Too few pages for the bytes, or an unknown one.
        assert_eq!(lengths(&a, 0, 3 * PAGE + 1), None);
        assert_eq!(lengths(&[a[0], 0x10], 0, 2 * PAGE), None);
        assert_eq!(lengths(&a, usize::MAX, 2), None);
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn writes_cross_runs_and_allocations() {
        let (a, b) = (allocate(2), allocate(1));
        let pages = [a[0], a[1], b[0]];
        let data: Vec<u8> = (0..2 * PAGE + 64).map(|i| (i * 7 % 251) as u8).collect();
        let offset = PAGE - 32;
        // Past the third page: the second run is too short.
        assert!(!write_physical(&pages, offset, &data));
        assert!(write_physical(&pages, offset, &data[..2 * PAGE]));
        let seen: Vec<u8> = pages.iter().flat_map(|&p| page_bytes(p)).collect();
        assert!(seen[..offset].iter().all(|&b| b == 0), "before the offset");
        assert_eq!(seen[offset..offset + 2 * PAGE], data[..2 * PAGE]);
        assert!(seen[offset + 2 * PAGE..].iter().all(|&b| b == 0), "after");
        assert!(
            !write_physical(&[a[0], 0x10], 0, &data[..PAGE + 1]),
            "unknown page"
        );
        assert_eq!(XMemFreePhysicalPages(2, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    /// Pages know where they are shown, as views come, are cut and go.
    #[test]
    fn pages_know_where_they_are_shown() {
        let (mut count, mut pages) = (4usize, [0usize; 4]);
        assert_eq!(XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()), 1);
        let kind = MEM_RESERVE | PAGES_64K;
        let base = XMemVirtualAlloc(std::ptr::null_mut(), 8 * PAGE, kind, 3, PAGE_READWRITE);
        assert!(!base.is_null());
        let at = base as usize;
        let shown = |page: usize| {
            let physical = physical();
            let key = physical.pages[&page].key(0);
            let mut shown = physical.shown.get(&key).cloned().unwrap_or_default();
            shown.sort_unstable();
            shown
        };
        assert_eq!(XMemMapPhysicalPages(base, 4, pages.as_ptr()), base);
        assert_eq!(shown(pages[2]), [at + 2 * PAGE]);
        // Shown twice; the first view cut in two.
        let second = (at + 5 * PAGE) as *mut c_void;
        assert_eq!(XMemMapPhysicalPages(second, 1, &pages[2]), second);
        assert_eq!(shown(pages[2]), [at + 2 * PAGE, at + 5 * PAGE]);
        let gone = (at + 2 * PAGE) as *mut c_void;
        XMemMapPhysicalPages(gone, 1, std::ptr::null());
        assert_eq!(shown(pages[2]), [at + 5 * PAGE]);
        assert_eq!(shown(pages[1]), [at + PAGE]);
        assert_eq!(shown(pages[3]), [at + 3 * PAGE]);
        XMemMapPhysicalPages(base, 8, std::ptr::null());
        assert!(pages.iter().all(|&p| shown(p).is_empty()));
    }

    /// Pages say where the title has them mapped, byte for byte (after
    /// fork PR #571's test; its runs are whole pages).
    #[test]
    fn pages_say_where_they_are_mapped() {
        let pages = allocate(3);
        let reserve = |n: usize| {
            let at = XMemVirtualAlloc(std::ptr::null_mut(), n * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
            assert!(!at.is_null());
            at
        };
        // `b` keeps a page unmapped at either end, so that no run at `b`
        // ever touches one at `a`, wherever the host puts the two.
        let (a, b) = (reserve(3), reserve(4));
        assert!(shown_at(&pages, 0, 3 * PAGE).is_empty(), "mapped nowhere");
        // All three at `a`; the last two at `b`, from its second page on.
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        let second = b.wrapping_byte_add(PAGE);
        assert_eq!(XMemMapPhysicalPages(second, 2, pages[1..].as_ptr()), second);
        let (a, second) = (a as usize, second as usize);
        let sorted = |mut runs: Vec<(usize, usize)>| {
            runs.sort_unstable();
            runs
        };
        assert_eq!(shown_at(&pages, 0, PAGE), vec![(a, PAGE)]);
        // A request for part of a page names those bytes alone.
        assert_eq!(shown_at(&pages, 0x4000, 0x3000), vec![(a + 0x4000, 0x3000)]);
        // Across two pages, shown at two addresses each: one run at each.
        assert_eq!(
            shown_at(&pages, PAGE + 1, PAGE),
            sorted(vec![(a + PAGE + 1, PAGE), (second + 1, PAGE)])
        );
        // A page unmapped in the middle of a view: the rest still shows.
        let middle = (a + PAGE) as *mut c_void;
        assert_eq!(XMemMapPhysicalPages(middle, 1, std::ptr::null()), middle);
        assert_eq!(
            shown_at(&pages, 0, 3 * PAGE),
            sorted(vec![(a, PAGE), (a + 2 * PAGE, PAGE), (second, 2 * PAGE)])
        );
        // Too few pages for the bytes: nothing (the write fails too).
        assert!(shown_at(&pages, 0, 3 * PAGE + 1).is_empty());
        for (at, n) in [(a, 3), (second, 2)] {
            let at = at as *mut c_void;
            assert_eq!(XMemMapPhysicalPages(at, n, std::ptr::null()), at);
        }
        assert!(shown_at(&pages, 0, 3 * PAGE).is_empty());
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[test]
    fn page_windows_cover_one_run_in_place() {
        let (a, b) = (allocate(3), allocate(1));
        let mut window = page_window(&a, PAGE + 3, PAGE).expect("one run");
        assert_eq!(window.bytes().len(), PAGE);
        window.bytes().fill(0x5a);
        drop(window);
        let (second, third) = (page_bytes(a[1]), page_bytes(a[2]));
        assert!(second[..3].iter().all(|&b| b == 0));
        assert!(second[3..].iter().all(|&b| b == 0x5a));
        assert!(third[..3].iter().all(|&b| b == 0x5a));
        assert!(third[3..].iter().all(|&b| b == 0));
        // Several runs, or an unknown page: no window.
        assert!(page_window(&[a[0], b[0]], 0, PAGE + 1).is_none());
        assert!(page_window(&[a[1], a[0]], 0, PAGE + 1).is_none());
        assert!(page_window(&[0x10], 0, 1).is_none());
        // One page of several is still one run.
        assert!(page_window(&[a[0], b[0]], 0, PAGE).is_some());
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }
}
