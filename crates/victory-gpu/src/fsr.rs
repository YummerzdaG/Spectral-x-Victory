//! AMD FidelityFX on the host GPU in place of the title's console upscaler.
//!
//! With a folder named (`VICTORY_FFX_DIR`) that holds AMD's PC loader and
//! upscaler for D3D12 (`amd_fidelityfx_loader_dx12.dll` and
//! `amd_fidelityfx_upscaler_dx12.dll`: the public FidelityFX SDK's
//! `Kits/FidelityFX/signedbin`, or a game that ships them), the title's five
//! FidelityFX calls are answered by that loader. The console's FidelityFX API
//! has the PC API's structure layouts, so the title's descriptions go to it
//! as they are, with the console objects swapped for the host's: the console
//! backend description for the D3D12 one on the host device, the command
//! list for the host list behind the title's, and every texture for its host
//! copy, moved to the state the upscaler reads (inputs) or writes (output).
//! The PC upscaler leaves them in those states.
//!
//! Why: the console upscaler's own shaders are not translated here, so a
//! title that upscales with it (a Series S renders 1280x720 and upscales to
//! 1920x1080) presents a black scene.
//!
//! The hand-off is PastiiJay/klbf-lab's (GPL-3.0; its
//! `crates/victory-gpu/src/ffx.rs`), taken by hand. Left out: its bilinear
//! mode and its R9G9B9E5 pack (this tree's host copy of the upscale output is
//! the 16-bit float stand-in of `resource::target_format`, which the upscaler
//! writes directly; an output that cannot be written is refused here).
//! Nothing of AMD's is linked, shipped or committed.

use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
use windows::core::{Interface, PCSTR, PCWSTR};

use crate::object::This;

type ReturnCode = u32;
const OK: ReturnCode = 0;
const ERROR: ReturnCode = 1;
const ERROR_PARAMETER: ReturnCode = 6;

/// `ffxApiHeader`: a description's type and the next in its chain.
#[repr(C)]
pub struct Header {
    kind: u64,
    next: *mut Header,
}

const CREATE_UPSCALE: u64 = 0x0001_0000;
const DISPATCH_UPSCALE: u64 = 0x0001_0001;
const QUERY_GET_VERSIONS: u64 = 4;
const QUERY_PROVIDER_VERSION: u64 = 6;
/// The console's backend description; the device is at +0x10, as in the
/// PC's D3D12 one.
const CONSOLE_BACKEND: u64 = 0x0100_0002;
const BACKEND_DX12: u64 = 2;

/// `ffxCreateBackendDX12Desc`.
#[repr(C)]
struct BackendDx12 {
    header: Header,
    device: *mut c_void,
}

impl BackendDx12 {
    fn new(device: *mut c_void) -> Self {
        BackendDx12 {
            header: Header {
                kind: BACKEND_DX12,
                next: std::ptr::null_mut(),
            },
            device,
        }
    }
}

/// `ffxCreateContextDescUpscale`.
#[repr(C)]
#[derive(Clone, Copy)]
struct CreateUpscale {
    kind: u64,
    next: *mut Header,
    flags: u32,
    max_render: [u32; 2],
    max_upscale: [u32; 2],
    message: *const c_void,
}
const _: () = assert!(size_of::<CreateUpscale>() == 48);

/// `FfxApiResource`: the resource, its description (type, format, width,
/// height, depth, mips, flags, usage), its state.
#[repr(C)]
#[derive(Clone, Copy)]
struct Resource {
    resource: *mut c_void,
    description: [u32; 8],
    state: u32,
}
const _: () = assert!(size_of::<Resource>() == 48);

/// `ffxDispatchDescUpscale`.
#[repr(C)]
#[derive(Clone, Copy)]
struct DispatchUpscale {
    kind: u64,
    next: *mut Header,
    command_list: *mut c_void,
    /// Colour, depth, motion vectors, exposure, reactive, transparency and
    /// composition, output.
    resources: [Resource; 7],
    jitter: [f32; 2],
    motion_vector_scale: [f32; 2],
    render_size: [u32; 2],
    upscale_size: [u32; 2],
    sharpening: bool,
    sharpness: f32,
    frame_time_delta: f32,
    pre_exposure: f32,
    reset: bool,
    camera: [f32; 4],
    flags: u32,
}
const _: () = assert!(size_of::<DispatchUpscale>() == 432);
const COLOR: usize = 0;
const OUTPUT: usize = 6;

/// `ffxQueryDescGetVersions`.
#[repr(C)]
#[derive(Clone, Copy)]
struct GetVersions {
    kind: u64,
    next: *mut Header,
    create_kind: u64,
    device: *mut c_void,
    count: *mut u64,
    ids: *mut u64,
    names: *mut *const i8,
}

/// `FfxApiResourceState` bits and the host states they stand for.
const FFX_UNORDERED_ACCESS: u32 = 1 << 1;
const FFX_COMPUTE_READ: u32 = 1 << 2;
const HOST_UNORDERED_ACCESS: u32 = 0x8;
const HOST_NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;

type Farproc = unsafe extern "system" fn() -> isize;
type Create = unsafe extern "C" fn(*mut *mut c_void, *mut Header, *const c_void) -> ReturnCode;
type Destroy = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> ReturnCode;
type Configure = unsafe extern "C" fn(*mut *mut c_void, *const Header) -> ReturnCode;
type Query = unsafe extern "C" fn(*mut *mut c_void, *mut Header) -> ReturnCode;
type Dispatch = unsafe extern "C" fn(*mut *mut c_void, *const Header) -> ReturnCode;

struct Api {
    create: Create,
    destroy: Destroy,
    configure: Configure,
    query: Query,
    dispatch: Dispatch,
}

/// The folder with AMD's loader, set before the title starts.
static DIR: Mutex<Option<PathBuf>> = Mutex::new(None);

/// The title's FidelityFX calls go to AMD's PC loader in `dir`.
pub fn use_dir(dir: PathBuf) {
    *DIR.lock().unwrap_or_else(|e| e.into_inner()) = Some(dir);
}

fn wide(path: &std::path::Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    path.as_os_str().encode_wide().chain(Some(0)).collect()
}

/// AMD's loader, loaded on first use. The upscaler it picks is loaded by
/// full path first, so the loader finds it without a change to the DLL
/// search path.
fn api() -> Option<&'static Api> {
    static API: OnceLock<Option<Api>> = OnceLock::new();
    API.get_or_init(|| {
        let dir = DIR.lock().unwrap_or_else(|e| e.into_inner()).clone()?;
        let load = |name: &str| {
            let path = wide(&dir.join(name));
            // SAFETY: a NUL-terminated path.
            unsafe { LoadLibraryW(PCWSTR(path.as_ptr())) }.ok()
        };
        let upscaler = load("amd_fidelityfx_upscaler_dx12.dll").is_some();
        let Some(loader) = load("amd_fidelityfx_loader_dx12.dll") else {
            tracing::error!(dir = %dir.display(), "FidelityFX on the host: amd_fidelityfx_loader_dx12.dll not found in VICTORY_FFX_DIR");
            return None;
        };
        let get = |name: &[u8]| {
            // SAFETY: a loaded module and a NUL-terminated name.
            unsafe { GetProcAddress(loader, PCSTR(name.as_ptr())) }
        };
        // SAFETY: the loader's exports, of these types (`ffx_api.h`).
        let api = unsafe {
            Api {
                create: std::mem::transmute::<Farproc, Create>(get(b"ffxCreateContext\0")?),
                destroy: std::mem::transmute::<Farproc, Destroy>(get(b"ffxDestroyContext\0")?),
                configure: std::mem::transmute::<Farproc, Configure>(get(b"ffxConfigure\0")?),
                query: std::mem::transmute::<Farproc, Query>(get(b"ffxQuery\0")?),
                dispatch: std::mem::transmute::<Farproc, Dispatch>(get(b"ffxDispatch\0")?),
            }
        };
        tracing::info!(dir = %dir.display(), upscaler, "FidelityFX on the host: AMD's loader is ready");
        Some(api)
    })
    .as_ref()
}

fn host_device() -> Option<*mut c_void> {
    crate::host::host().map(|h| h.device.as_raw())
}

/// Logs a description type the first time a call sees it.
fn note(call: &'static str, kind: u64) {
    static SEEN: Mutex<Vec<(&'static str, u64)>> = Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&(call, kind)) {
        seen.push((call, kind));
        tracing::info!("FidelityFX on the host: {call} with description type {kind:#x}");
    }
}

/// The upscale description in a chain that also holds the console backend
/// description, the one this module stands in for.
///
/// # Safety
///
/// `h` is null or the start of a chain of valid descriptions.
unsafe fn upscale_in(mut h: *const Header) -> Option<CreateUpscale> {
    let (mut upscale, mut backend) = (None, false);
    while !h.is_null() {
        // SAFETY: the caller's chain.
        let kind = unsafe { (*h).kind };
        match kind {
            // SAFETY: a description of this type.
            CREATE_UPSCALE => upscale = Some(unsafe { *h.cast::<CreateUpscale>() }),
            CONSOLE_BACKEND => backend = true,
            _ => note("create", kind),
        }
        // SAFETY: as above.
        h = unsafe { (*h).next };
    }
    upscale.filter(|_| backend)
}

/// `ffxCreateContext`: the title's upscale description with the D3D12
/// backend on the host device in place of the console's.
///
/// # Safety
///
/// The arguments are the title's for the FidelityFX call of this name: a
/// context pointer it owns and a chain of valid descriptions (or null).
pub unsafe fn create(context: *mut *mut c_void, desc: *mut c_void) -> ReturnCode {
    let (Some(api), Some(device)) = (api(), host_device()) else {
        return ERROR;
    };
    if context.is_null() || desc.is_null() {
        return ERROR_PARAMETER;
    }
    // SAFETY: the title's chain of descriptions.
    let Some(mut upscale) = (unsafe { upscale_in(desc.cast()) }) else {
        return ERROR_PARAMETER;
    };
    // The console's version and provider descriptions name console builds:
    // they are left out, and the PC loader picks the newest upscaler the
    // host GPU runs.
    let mut dx12 = BackendDx12::new(device);
    upscale.next = (&raw mut dx12).cast();
    // SAFETY: the loader's call with a chain that outlives it.
    let result = unsafe { (api.create)(context, (&raw mut upscale).cast(), std::ptr::null()) };
    tracing::info!(
        render = ?upscale.max_render,
        upscale = ?upscale.max_upscale,
        flags = format_args!("{:#x}", upscale.flags),
        result,
        provider = provider_name(context),
        "FidelityFX on the host: upscale context"
    );
    result
}

/// The upscaler version the loader chose for a context, for the log.
fn provider_name(context: *mut *mut c_void) -> String {
    #[repr(C)]
    struct ProviderVersion {
        kind: u64,
        next: *mut Header,
        id: u64,
        name: *const i8,
    }
    let Some(api) = api() else {
        return String::new();
    };
    // SAFETY: the context pointer the title passed, checked for null.
    if context.is_null() || unsafe { (*context).is_null() } {
        return String::new();
    }
    let mut q = ProviderVersion {
        kind: QUERY_PROVIDER_VERSION,
        next: std::ptr::null_mut(),
        id: 0,
        name: std::ptr::null(),
    };
    // SAFETY: a context the loader created.
    if unsafe { (api.query)(context, (&raw mut q).cast()) } != OK || q.name.is_null() {
        return String::new();
    }
    // SAFETY: the loader's NUL-terminated name.
    unsafe { std::ffi::CStr::from_ptr(q.name) }.to_string_lossy().into_owned()
}

/// `ffxDestroyContext`.
///
/// # Safety
///
/// The arguments are the title's for the FidelityFX call of this name: a
/// context pointer it owns and a chain of valid descriptions (or null).
pub unsafe fn destroy(context: *mut *mut c_void) -> ReturnCode {
    let Some(api) = api() else { return ERROR };
    // SAFETY: a context this module created.
    unsafe { (api.destroy)(context, std::ptr::null()) }
}

/// `ffxConfigure`: passed on as the title made it.
///
/// # Safety
///
/// The arguments are the title's for the FidelityFX call of this name: a
/// context pointer it owns and a chain of valid descriptions (or null).
pub unsafe fn configure(context: *mut *mut c_void, desc: *const c_void) -> ReturnCode {
    let Some(api) = api() else { return ERROR };
    if !desc.is_null() {
        // SAFETY: the title's description.
        note("configure", unsafe { (*desc.cast::<Header>()).kind });
    }
    // SAFETY: passed on as the title made it.
    unsafe { (api.configure)(context, desc.cast()) }
}

/// `ffxQuery`: passed on; a query without a context learns the backend from
/// the D3D12 description chained on for the call.
///
/// # Safety
///
/// The arguments are the title's for the FidelityFX call of this name: a
/// context pointer it owns and a chain of valid descriptions (or null).
pub unsafe fn query(context: *mut *mut c_void, desc: *mut c_void) -> ReturnCode {
    let (Some(api), Some(device)) = (api(), host_device()) else {
        return ERROR;
    };
    if desc.is_null() {
        return ERROR_PARAMETER;
    }
    let desc: *mut Header = desc.cast();
    // SAFETY: the title's description.
    let kind = unsafe { (*desc).kind };
    note("query", kind);
    if kind == QUERY_GET_VERSIONS {
        // It names the device to enumerate for: the host's.
        // SAFETY: a description of this type.
        let mut q = unsafe { *desc.cast::<GetVersions>() };
        q.device = device;
        // SAFETY: the loader's call; the title's output arrays stay its own.
        return unsafe { (api.query)(context, (&raw mut q).cast()) };
    }
    // SAFETY: a null context pointer or one this module filled.
    let contextless = context.is_null() || unsafe { (*context).is_null() };
    if !contextless {
        // SAFETY: passed on with the PC context.
        return unsafe { (api.query)(context, desc) };
    }
    let mut dx12 = BackendDx12::new(device);
    let mut last = desc;
    // SAFETY: the title's chain.
    while !unsafe { (*last).next }.is_null() {
        // SAFETY: as above.
        last = unsafe { (*last).next };
    }
    // SAFETY: the chain's end, restored before returning.
    unsafe { (*last).next = (&raw mut dx12).cast() };
    // SAFETY: the title's description with the backend chained for the call.
    let result = unsafe { (api.query)(context, desc) };
    // SAFETY: the chain's end again, as the title made it.
    unsafe { (*last).next = std::ptr::null_mut() };
    result
}

/// `ffxDispatch`: the upscale recorded on the host list behind the title's,
/// from and into the host copies of the title's textures.
///
/// # Safety
///
/// The arguments are the title's for the FidelityFX call of this name: a
/// context pointer it owns and a chain of valid descriptions (or null).
pub unsafe fn dispatch(context: *mut *mut c_void, desc: *const c_void) -> ReturnCode {
    let Some(api) = api() else { return ERROR };
    if context.is_null() || desc.is_null() {
        return ERROR_PARAMETER;
    }
    // SAFETY: the title's description.
    let kind = unsafe { (*desc.cast::<Header>()).kind };
    if kind != DISPATCH_UPSCALE {
        note("dispatch", kind);
        return ERROR_PARAMETER;
    }
    // SAFETY: a description of this type.
    let mut d = unsafe { *desc.cast::<DispatchUpscale>() };
    let title_list = d.command_list as This;
    let Some(list) = crate::list::host_list(title_list) else {
        return ERROR_PARAMETER;
    };
    let output = d.resources[OUTPUT].resource as This;
    let input = d.resources[COLOR].resource as This;
    let Some(destination) = crate::resource::host_resource(output) else {
        missing_texture(OUTPUT);
        return ERROR_PARAMETER;
    };
    if crate::host::legal_state(destination, HOST_UNORDERED_ACCESS) != HOST_UNORDERED_ACCESS {
        static REPORTED: std::sync::Once = std::sync::Once::new();
        // SAFETY: a live host texture.
        let d3d = unsafe { destination.GetDesc() };
        REPORTED.call_once(|| {
            tracing::warn!(format = d3d.Format.0, flags = d3d.Flags.0, size = ?d.upscale_size, "FidelityFX on the host: the output's host copy takes no unordered access; nothing is upscaled");
        });
        return ERROR_PARAMETER;
    }
    for (i, r) in d.resources.iter_mut().enumerate() {
        if r.resource.is_null() {
            continue;
        }
        let title = r.resource as This;
        let Some(texture) = crate::resource::host_resource(title) else {
            missing_texture(i);
            r.resource = std::ptr::null_mut();
            continue;
        };
        let (wanted, ffx) = if i == OUTPUT {
            (HOST_UNORDERED_ACCESS, FFX_UNORDERED_ACCESS)
        } else {
            (HOST_NON_PIXEL_SHADER_RESOURCE, FFX_COMPUTE_READ)
        };
        crate::list::ensure_state(list, title, wanted);
        if crate::host::legal_state(texture, wanted) != wanted {
            static REPORTED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
            if REPORTED.fetch_or(1 << i, std::sync::atomic::Ordering::Relaxed) & (1 << i) == 0 {
                tracing::warn!(slot = i, wanted, "FidelityFX on the host: a host texture cannot take the upscaler's state");
            }
        }
        // An R9G9B9E5 texture the host made as 16-bit float RGBA
        // (`resource::target_format`) is announced as what it really is.
        const FFX_R16G16B16A16_FLOAT: u32 = 4;
        const FFX_R9G9B9E5_SHAREDEXP: u32 = 29;
        const DXGI_R16G16B16A16_FLOAT: i32 = 10;
        // SAFETY: a live host texture.
        let host_format = unsafe { texture.GetDesc() }.Format.0;
        if r.description[1] == FFX_R9G9B9E5_SHAREDEXP && host_format == DXGI_R16G16B16A16_FLOAT {
            r.description[1] = FFX_R16G16B16A16_FLOAT;
        }
        r.resource = texture.as_raw();
        r.state = ffx;
    }
    if d.resources[COLOR].resource.is_null() || d.resources[OUTPUT].resource.is_null() {
        return ERROR_PARAMETER;
    }
    d.command_list = list.list.as_raw();
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("FidelityFX upscale {:?} to {:?} on the host", d.render_size, d.upscale_size));
    // SAFETY: the loader's call on an open host list with live textures.
    let result = unsafe { (api.dispatch)(context, (&raw const d).cast()) };
    if result == OK {
        // Its contents are on the host now, not in title memory.
        crate::texture::host_written(output);
        #[cfg(feature = "diagnostics")]
        {
            crate::capture::note_target(input);
            crate::capture::note_target(output);
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = input;
    // The upscaler bound its own heaps, root signature and pipeline.
    crate::list::forget_host_bindings(title_list);
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| {
        // SAFETY: a live host texture.
        let format = unsafe { destination.GetDesc() }.Format.0;
        tracing::info!(render = ?d.render_size, upscale = ?d.upscale_size, result, format, "FidelityFX on the host: first upscale recorded");
    });
    result
}

/// Warns once per slot of an upscale resource without a host texture.
fn missing_texture(slot: usize) {
    use std::sync::atomic::{AtomicU8, Ordering};
    static REPORTED: AtomicU8 = AtomicU8::new(0);
    let bit = 1 << slot;
    if REPORTED.fetch_or(bit, Ordering::Relaxed) & bit == 0 {
        tracing::warn!(slot, "FidelityFX on the host: an upscale resource without a host texture");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn create_takes_the_upscale_description_only_beside_the_console_backend() {
        let mut backend = Header {
            kind: CONSOLE_BACKEND,
            next: std::ptr::null_mut(),
        };
        let backend = &raw mut backend;
        // The version description the title chains in between.
        let mut version = Header {
            kind: 0x1_000b,
            next: backend,
        };
        let upscale = CreateUpscale {
            kind: CREATE_UPSCALE,
            next: &raw mut version,
            flags: 0x29,
            max_render: [1280, 720],
            max_upscale: [1920, 1080],
            message: std::ptr::null(),
        };
        let chain = (&raw const upscale).cast::<Header>();
        // SAFETY: a chain of our own descriptions, alive for the calls.
        let found = unsafe { upscale_in(chain) }.expect("the upscale description");
        assert_eq!(
            (found.flags, found.max_render, found.max_upscale),
            (0x29, [1280, 720], [1920, 1080])
        );
        // A PC backend is someone else's chain: not ours to answer.
        // SAFETY: our own description, still alive.
        unsafe { (*backend).kind = BACKEND_DX12 };
        // SAFETY: as above.
        assert!(unsafe { upscale_in(chain) }.is_none());
        // SAFETY: an empty chain.
        assert!(unsafe { upscale_in(std::ptr::null()) }.is_none());
    }

    #[test]
    fn dispatch_layout_matches_the_sdk() {
        assert_eq!(std::mem::offset_of!(DispatchUpscale, resources), 24);
        assert_eq!(std::mem::offset_of!(DispatchUpscale, jitter), 360);
        assert_eq!(std::mem::offset_of!(DispatchUpscale, render_size), 376);
        assert_eq!(std::mem::offset_of!(DispatchUpscale, reset), 408);
        assert_eq!(std::mem::offset_of!(DispatchUpscale, flags), 428);
    }
}
