//! The title's upscaler: AMD FidelityFX through its public API
//! (`ffxCreateContext`, `ffxQuery`, `ffxDispatch`, `ffxDestroyContext`;
//! the title imports them from `amd_fidelityfx_loader_xbox.dll`,
//! which loads `amd_fidelityfx_upscaler_xbox.dll` and forwards to it).
//!
//! Only installed when wanted (a trace, a render scale or another upscaler):
//! then we answer for the loader and forward each call to the upscaler DLL
//! ourselves, logging the descriptor chains, and can change the render size
//! the title is told for a quality mode. Without it the title's own loader
//! runs, untouched.
//!
//! Descriptors are chains of `{ u64 type; next }` headers (FidelityFX SDK
//! `ffx_api.h`, MIT); the layouts below are the upscale effect's
//! (`ffx_upscale.h`) on x64.
#![allow(non_snake_case, clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use crate::{HleModule, hle_export};

pub const LOADER: &str = "amd_fidelityfx_loader_xbox.dll";
pub const PROVIDER: &str = "amd_fidelityfx_upscaler_xbox.dll";

type ReturnCode = u32;
const RETURN_OK: ReturnCode = 0;
const RETURN_NO_PROVIDER: ReturnCode = 4;

const CREATE_UPSCALE: u64 = 0x0001_0000;
const DISPATCH_UPSCALE: u64 = 0x0001_0001;
const QUERY_UPSCALE_RATIO: u64 = 0x0001_0002;
const QUERY_RENDER_RESOLUTION: u64 = 0x0001_0003;
const QUERY_JITTER_PHASE_COUNT: u64 = 0x0001_0004;
const QUERY_JITTER_OFFSET: u64 = 0x0001_0005;

static INSTALLED: AtomicBool = AtomicBool::new(false);
static TRACE: AtomicBool = AtomicBool::new(false);
/// `f32` bits of the render scale; 0 = the title's own choice.
static RENDER_SCALE: AtomicU32 = AtomicU32::new(0);
/// Every call goes to AMD's PC FidelityFX on the host (`victory_gpu::fsr`),
/// none to the title's console upscaler.
static HOST_FSR: AtomicBool = AtomicBool::new(false);
/// Upscale dispatches go to DLSS (until one fails, then FSR again).
static DLSS: AtomicBool = AtomicBool::new(false);
/// The DLSS feature the title's upscale context asks for.
static DLSS_CREATE: std::sync::Mutex<Option<victory_gpu::dlss::Create>> =
    std::sync::Mutex::new(None);

/// Answer for the title's FidelityFX loader. Must be called before the
/// title's imports are bound (the module table is built once).
pub fn install(trace: bool, render_scale: Option<f32>) {
    INSTALLED.store(true, Ordering::Relaxed);
    TRACE.store(trace, Ordering::Relaxed);
    RENDER_SCALE.store(render_scale.map_or(0, f32::to_bits), Ordering::Relaxed);
}

/// Hands upscale dispatches to DLSS: `dll` is the user's `nvngx_dlss.dll`,
/// `data` NGX's folder for logs. Call with [`install`].
pub fn use_dlss(dll: Option<std::path::PathBuf>, data: std::path::PathBuf) {
    victory_gpu::dlss::configure(dll, data);
    DLSS.store(true, Ordering::Relaxed);
}

/// Hands the title's FidelityFX calls to AMD's PC loader in `dir` (a folder
/// with `amd_fidelityfx_loader_dx12.dll` and its upscaler). Call with
/// [`install`]; not together with [`use_dlss`].
pub fn use_host_fsr(dir: std::path::PathBuf) {
    victory_gpu::fsr::use_dir(dir);
    HOST_FSR.store(true, Ordering::Relaxed);
}

fn host_fsr() -> bool {
    HOST_FSR.load(Ordering::Relaxed)
}

pub fn installed() -> bool {
    INSTALLED.load(Ordering::Relaxed)
}

fn trace() -> bool {
    TRACE.load(Ordering::Relaxed)
}

fn render_scale() -> Option<f32> {
    let bits = RENDER_SCALE.load(Ordering::Relaxed);
    (bits != 0).then(|| f32::from_bits(bits))
}

/// `round(size * scale)`, at least 1, never above `size`.
pub fn scaled(size: u32, scale: f32) -> u32 {
    ((size as f32 * scale).round() as u32).clamp(1, size.max(1))
}

#[repr(C)]
pub struct Header {
    kind: u64,
    next: *const Header,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Size {
    width: u32,
    height: u32,
}

#[repr(C)]
struct CreateUpscale {
    header: Header,
    flags: u32,
    max_render: Size,
    max_upscale: Size,
    message: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ResourceDescription {
    kind: u32,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    mips: u32,
    flags: u32,
    usage: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Resource {
    resource: *const c_void,
    description: ResourceDescription,
    state: u32,
}

#[repr(C)]
struct DispatchUpscale {
    header: Header,
    command_list: *const c_void,
    color: Resource,
    depth: Resource,
    motion_vectors: Resource,
    exposure: Resource,
    reactive: Resource,
    transparency: Resource,
    output: Resource,
    jitter: [f32; 2],
    motion_vector_scale: [f32; 2],
    render_size: Size,
    upscale_size: Size,
    sharpening: u8,
    sharpness: f32,
    frame_time_delta: f32,
    pre_exposure: f32,
    reset: u8,
    camera_near: f32,
    camera_far: f32,
    camera_fov_vertical: f32,
    meters_per_unit: f32,
    flags: u32,
}

const _: () = assert!(size_of::<CreateUpscale>() == 48);
const _: () = assert!(size_of::<Resource>() == 48);
const _: () = assert!(std::mem::offset_of!(DispatchUpscale, jitter) == 360);
const _: () = assert!(std::mem::offset_of!(DispatchUpscale, flags) == 428);

#[repr(C)]
struct QueryRenderResolution {
    header: Header,
    display_width: u32,
    display_height: u32,
    quality: u32,
    out_width: *mut u32,
    out_height: *mut u32,
}

#[repr(C)]
struct QueryUpscaleRatio {
    header: Header,
    quality: u32,
    out_ratio: *mut f32,
}

type Context = *mut c_void;
type Create = extern "system" fn(*mut Context, *mut Header, *const c_void) -> ReturnCode;
type Destroy = extern "system" fn(*mut Context, *const c_void) -> ReturnCode;
type Configure = extern "system" fn(*mut Context, *const Header) -> ReturnCode;
type Query = extern "system" fn(*mut Context, *mut Header) -> ReturnCode;
type Dispatch = extern "system" fn(*mut Context, *const Header) -> ReturnCode;

struct Provider {
    create: Create,
    destroy: Destroy,
    configure: Option<Configure>,
    query: Query,
    dispatch: Dispatch,
}

/// The upscaler DLL's functions, mapped on first use.
fn provider() -> Option<&'static Provider> {
    static PROVIDER_FNS: OnceLock<Option<Provider>> = OnceLock::new();
    PROVIDER_FNS
        .get_or_init(|| {
            let base = match crate::runtime::load_title_dll(PROVIDER) {
                Ok(Some(base)) => base,
                Ok(None) => {
                    tracing::warn!(dll = PROVIDER, "FidelityFX: the title has no upscaler DLL");
                    return None;
                }
                Err(error) => {
                    tracing::error!(dll = PROVIDER, %error, "FidelityFX: mapping the upscaler failed");
                    return None;
                }
            };
            let find = |name: &std::ffi::CStr| {
                let f = super::kernel::GetProcAddress(base as *mut c_void, name.as_ptr().cast());
                (!f.is_null()).then_some(f)
            };
            // SAFETY: the DLL's exports have the FidelityFX API's signatures.
            unsafe {
                let provider = Provider {
                    create: std::mem::transmute::<*mut c_void, Create>(find(c"ffxCreateContext")?),
                    destroy: std::mem::transmute::<*mut c_void, Destroy>(find(c"ffxDestroyContext")?),
                    configure: find(c"ffxConfigure")
                        .map(|f| std::mem::transmute::<*mut c_void, Configure>(f)),
                    query: std::mem::transmute::<*mut c_void, Query>(find(c"ffxQuery")?),
                    dispatch: std::mem::transmute::<*mut c_void, Dispatch>(find(c"ffxDispatch")?),
                };
                tracing::info!(dll = PROVIDER, base = format_args!("{base:#x}"), "FidelityFX: forwarding to the upscaler");
                Some(provider)
            }
        })
        .as_ref()
}

/// The chain's types, for the log.
fn kinds(mut desc: *const Header) -> String {
    let mut out = Vec::new();
    // SAFETY: the title's chain of headers, null-terminated; bounded.
    while let Some(h) = unsafe { desc.as_ref() } {
        out.push(format!("{:#x}", h.kind));
        desc = h.next;
        if out.len() >= 16 {
            break;
        }
    }
    out.join(" > ")
}

fn describe(r: &Resource) -> String {
    if r.resource.is_null() {
        return "none".into();
    }
    let d = r.description;
    format!(
        "{:p} {}x{}x{} fmt {} type {} mips {} usage {:#x} state {:#x}",
        r.resource, d.width, d.height, d.depth, d.format, d.kind, d.mips, d.usage, r.state
    )
}

pub extern "system" fn ffxCreateContext(
    context: *mut Context,
    desc: *mut Header,
    memory: *const c_void,
) -> ReturnCode {
    if host_fsr() {
        // SAFETY: the title's arguments, passed on.
        return unsafe { victory_gpu::fsr::create(context, desc.cast()) };
    }
    let Some(p) = provider() else {
        return RETURN_NO_PROVIDER;
    };
    // SAFETY: the title's descriptor chain.
    if let Some(h) = unsafe { desc.as_mut() }
        && h.kind == CREATE_UPSCALE
    {
        // SAFETY: an upscale create descriptor has this layout.
        let c = unsafe { &mut *desc.cast::<CreateUpscale>() };
        tracing::info!(
            chain = kinds(desc),
            flags = format_args!("{:#x}", c.flags),
            max_render = format_args!("{}x{}", c.max_render.width, c.max_render.height),
            max_upscale = format_args!("{}x{}", c.max_upscale.width, c.max_upscale.height),
            "FidelityFX: create upscale context"
        );
        // A larger render scale than the title planned needs room.
        if render_scale().is_some() {
            c.max_render = c.max_upscale;
        }
        *DLSS_CREATE.lock().unwrap_or_else(|e| e.into_inner()) = Some(victory_gpu::dlss::Create {
            render: (c.max_render.width, c.max_render.height),
            output: (c.max_upscale.width, c.max_upscale.height),
            flags: victory_gpu::dlss::flags_from_fsr(c.flags),
        });
    } else {
        tracing::info!(chain = kinds(desc), "FidelityFX: create context");
    }
    let code = (p.create)(context, desc, memory);
    tracing::info!(code, "FidelityFX: context created");
    code
}

pub extern "system" fn ffxDestroyContext(context: *mut Context, memory: *const c_void) -> ReturnCode {
    if host_fsr() {
        // SAFETY: the title's arguments, passed on.
        return unsafe { victory_gpu::fsr::destroy(context) };
    }
    let Some(p) = provider() else {
        return RETURN_NO_PROVIDER;
    };
    tracing::info!("FidelityFX: destroy context");
    if DLSS.load(Ordering::Relaxed) {
        victory_gpu::dlss::release_title_feature();
    }
    (p.destroy)(context, memory)
}

pub extern "system" fn ffxConfigure(context: *mut Context, desc: *const Header) -> ReturnCode {
    if host_fsr() {
        // SAFETY: the title's arguments, passed on.
        return unsafe { victory_gpu::fsr::configure(context, desc.cast()) };
    }
    let Some(p) = provider() else {
        return RETURN_NO_PROVIDER;
    };
    if trace() {
        tracing::info!(chain = kinds(desc), "FidelityFX: configure");
    }
    p.configure.map_or(RETURN_NO_PROVIDER, |f| f(context, desc))
}

pub extern "system" fn ffxQuery(context: *mut Context, desc: *mut Header) -> ReturnCode {
    if host_fsr() {
        // SAFETY: the title's arguments, passed on.
        return unsafe { victory_gpu::fsr::query(context, desc.cast()) };
    }
    static JITTER_LOGGED: AtomicU32 = AtomicU32::new(0);
    let Some(p) = provider() else {
        return RETURN_NO_PROVIDER;
    };
    let code = (p.query)(context, desc);
    // SAFETY: the title's descriptor; its out pointers are the title's.
    let Some(h) = (unsafe { desc.as_ref() }) else {
        return code;
    };
    match h.kind {
        // SAFETY: each query type's layout; out pointers are the title's.
        QUERY_RENDER_RESOLUTION => unsafe {
            let q = &*desc.cast::<QueryRenderResolution>();
            let (w, h) = (q.out_width.as_mut(), q.out_height.as_mut());
            let title = (w.as_deref().copied(), h.as_deref().copied());
            if let (Some(scale), Some(w), Some(h)) = (render_scale(), w, h)
                && code == RETURN_OK
            {
                *w = scaled(q.display_width, scale);
                *h = scaled(q.display_height, scale);
            }
            tracing::info!(
                display = format_args!("{}x{}", q.display_width, q.display_height),
                quality = q.quality,
                title = ?title,
                now = ?(q.out_width.as_ref().copied(), q.out_height.as_ref().copied()),
                code,
                "FidelityFX: render size for a quality mode"
            );
        },
        // SAFETY: as above.
        QUERY_UPSCALE_RATIO => unsafe {
            let q = &*desc.cast::<QueryUpscaleRatio>();
            if let (Some(scale), Some(r)) = (render_scale(), q.out_ratio.as_mut())
                && code == RETURN_OK
            {
                *r = 1.0 / scale;
            }
            tracing::info!(
                quality = q.quality,
                ratio = ?q.out_ratio.as_ref().copied(),
                code,
                "FidelityFX: upscale ratio for a quality mode"
            );
        },
        QUERY_JITTER_PHASE_COUNT | QUERY_JITTER_OFFSET => {
            if trace() && JITTER_LOGGED.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::info!(kind = format_args!("{:#x}", h.kind), code, "FidelityFX: jitter query");
            }
        }
        _ => tracing::info!(chain = kinds(desc), code, "FidelityFX: query"),
    }
    code
}

pub extern "system" fn ffxDispatch(context: *mut Context, desc: *const Header) -> ReturnCode {
    if host_fsr() {
        // SAFETY: the title's arguments, passed on.
        return unsafe { victory_gpu::fsr::dispatch(context, desc.cast()) };
    }
    static COUNT: AtomicU64 = AtomicU64::new(0);
    static LAST_SIZE: AtomicU64 = AtomicU64::new(0);
    let Some(p) = provider() else {
        return RETURN_NO_PROVIDER;
    };
    // SAFETY: the title's descriptor chain.
    if let Some(h) = unsafe { desc.as_ref() } {
        let n = COUNT.fetch_add(1, Ordering::Relaxed);
        if h.kind == DISPATCH_UPSCALE {
            // SAFETY: an upscale dispatch descriptor has this layout.
            let d = unsafe { &*desc.cast::<DispatchUpscale>() };
            let size = (u64::from(d.render_size.width) << 32) | u64::from(d.render_size.height);
            let changed = LAST_SIZE.swap(size, Ordering::Relaxed) != size;
            if changed || (trace() && (n < 4 || n.is_power_of_two())) {
                tracing::info!(
                    n,
                    render = format_args!("{}x{}", d.render_size.width, d.render_size.height),
                    upscale = format_args!("{}x{}", d.upscale_size.width, d.upscale_size.height),
                    jitter = ?d.jitter,
                    mv_scale = ?d.motion_vector_scale,
                    reset = d.reset,
                    sharpen = ?(d.sharpening, d.sharpness),
                    frame_ms = d.frame_time_delta,
                    pre_exposure = d.pre_exposure,
                    camera = ?(d.camera_near, d.camera_far, d.camera_fov_vertical, d.meters_per_unit),
                    flags = format_args!("{:#x}", d.flags),
                    chain = kinds(desc),
                    "FidelityFX: upscale"
                );
            }
            if trace() && n < 2 {
                for (name, r) in [
                    ("color", &d.color),
                    ("depth", &d.depth),
                    ("motion vectors", &d.motion_vectors),
                    ("exposure", &d.exposure),
                    ("reactive", &d.reactive),
                    ("transparency", &d.transparency),
                    ("output", &d.output),
                ] {
                    tracing::info!(input = name, "FidelityFX:   {}", describe(r));
                }
                tracing::info!(list = ?d.command_list, "FidelityFX:   command list");
            }
            if DLSS.load(Ordering::Relaxed) && dlss(d, n) {
                return RETURN_OK;
            }
        } else if trace() && n < 64 {
            tracing::info!(chain = kinds(desc), "FidelityFX: dispatch");
        }
    }
    (p.dispatch)(context, desc)
}

/// DLSS in place of FSR for one upscale dispatch; false: FSR runs (DLSS
/// is then off for the rest of the run).
fn dlss(d: &DispatchUpscale, n: u64) -> bool {
    let Some(create) = *DLSS_CREATE.lock().unwrap_or_else(|e| e.into_inner()) else {
        DLSS.store(false, Ordering::Relaxed);
        tracing::warn!("DLSS: an upscale dispatch before any upscale context; FSR runs");
        return false;
    };
    // `VICTORY_DLSS_JITTER=-1` flips the jitter if the image swims.
    static JITTER_SIGN: OnceLock<f32> = OnceLock::new();
    let sign = *JITTER_SIGN.get_or_init(|| {
        std::env::var("VICTORY_DLSS_JITTER")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .unwrap_or(1.0)
    });
    let u = victory_gpu::dlss::TitleUpscale {
        color: d.color.resource,
        depth: d.depth.resource,
        motion_vectors: d.motion_vectors.resource,
        exposure: d.exposure.resource,
        reactive: d.reactive.resource,
        output: d.output.resource,
        jitter: [d.jitter[0] * sign, d.jitter[1] * sign],
        mv_scale: d.motion_vector_scale,
        render: (d.render_size.width, d.render_size.height),
        reset: d.reset != 0,
        frame_ms: d.frame_time_delta,
        pre_exposure: d.pre_exposure,
    };
    match victory_gpu::dlss::upscale_title(d.command_list, create, &u) {
        Ok(()) => {
            if n == 0 || n.is_power_of_two() {
                tracing::info!(n, render = ?u.render, "DLSS: upscaled in place of FSR");
            }
            true
        }
        Err(error) => {
            DLSS.store(false, Ordering::Relaxed);
            tracing::warn!(%error, "DLSS: not used; the title's FSR runs");
            false
        }
    }
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "ffx",
        dlls: &[LOADER],
        exports: vec![
            hle_export!(ffxCreateContext),
            hle_export!(ffxDestroyContext),
            hle_export!(ffxConfigure),
            hle_export!(ffxQuery),
            hle_export!(ffxDispatch),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaled_sizes() {
        assert_eq!(scaled(3840, 2.0 / 3.0), 2560);
        assert_eq!(scaled(2160, 2.0 / 3.0), 1440);
        assert_eq!(scaled(3840, 0.5), 1920);
        assert_eq!(scaled(3840, 1.0), 3840);
        assert_eq!(scaled(1, 0.25), 1);
    }

    #[test]
    fn dispatch_layout_matches_the_sdk() {
        assert_eq!(std::mem::offset_of!(DispatchUpscale, color), 24);
        assert_eq!(std::mem::offset_of!(DispatchUpscale, output), 312);
        assert_eq!(std::mem::offset_of!(DispatchUpscale, render_size), 376);
        assert_eq!(std::mem::offset_of!(DispatchUpscale, reset), 408);
        assert_eq!(size_of::<DispatchUpscale>(), 432);
        assert_eq!(std::mem::offset_of!(QueryRenderResolution, out_width), 32);
    }
}
