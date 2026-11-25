//! NVIDIA DLSS super resolution on the host GPU, for titles that upscale
//! with AMD FidelityFX (`victory-hle`'s `ffx` module hands over the inputs).
//!
//! Nothing of NVIDIA's is linked or shipped: the driver's NGX runtime
//! (`_nvngx.dll`, beside the loaded NVIDIA D3D12 driver) is loaded at run
//! time and called through its exported C entry points; the DLSS feature
//! DLL (`nvngx_dlss.dll`) is one the user already has (`[graphics].dlss_dll`),
//! loaded before NGX looks for it. The declarations below are only the names
//! and values this file uses.
//!
//! NGX's parameter block is a C++ object with virtual setters and getters;
//! MSVC lays overloaded virtual functions out in reverse order of
//! declaration, which [`Ngx::check_parameters`] verifies on the real object
//! before anything is created.

// NGX takes parameter names as plain byte strings; the literals stay readable.
#![allow(clippy::manual_c_str_literals)]

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{Interface, PCWSTR};

type NgxResult = u32;
const FEATURE_SUPER_SAMPLING: u32 = 1;
/// The NGX API version these declarations follow (1.5).
const API_VERSION: u32 = 0x15;
/// An application id for NGX's per-application data (logs, settings).
const APPLICATION_ID: u64 = 0x0056_4943_544f_5259; // "VICTORY"

fn failed(r: NgxResult) -> bool {
    r & 0xFFF0_0000 == 0xBAD0_0000
}

fn describe(r: NgxResult) -> String {
    let what = match r & 0xFFFF {
        _ if !failed(r) => "success",
        1 => "feature not supported",
        2 => "platform error",
        3 => "feature already exists",
        4 => "feature not found (no usable nvngx_dlss.dll)",
        5 => "invalid parameter",
        6 => "scratch buffer too small",
        7 => "not initialized",
        8 => "unsupported input format",
        9 => "a resource lacks UAV access",
        10 => "missing input",
        11 => "unable to initialize the feature",
        12 => "driver or DLL out of date",
        13 => "out of GPU memory",
        14 => "unsupported format",
        15 => "cannot write the application data path",
        16 => "unsupported parameter",
        17 => "denied",
        18 => "not implemented",
        _ => "failure",
    };
    format!("{what} ({r:#x})")
}

/// NGX's parameter block: a C++ object, its vtable first.
#[repr(C)]
struct Parameters {
    vtable: *const ParameterMethods,
}

type Name = *const u8;

/// The virtual methods, in MSVC's order (each overload group reversed).
#[repr(C)]
struct ParameterMethods {
    set_pointer: extern "system" fn(*mut Parameters, Name, *mut c_void),
    set_d3d12: extern "system" fn(*mut Parameters, Name, *mut c_void),
    set_d3d11: extern "system" fn(*mut Parameters, Name, *mut c_void),
    set_i32: extern "system" fn(*mut Parameters, Name, i32),
    set_u32: extern "system" fn(*mut Parameters, Name, u32),
    set_f64: extern "system" fn(*mut Parameters, Name, f64),
    set_f32: extern "system" fn(*mut Parameters, Name, f32),
    set_u64: extern "system" fn(*mut Parameters, Name, u64),
    get_pointer: extern "system" fn(*const Parameters, Name, *mut *mut c_void) -> NgxResult,
    get_d3d12: extern "system" fn(*const Parameters, Name, *mut *mut c_void) -> NgxResult,
    get_d3d11: extern "system" fn(*const Parameters, Name, *mut *mut c_void) -> NgxResult,
    get_i32: extern "system" fn(*const Parameters, Name, *mut i32) -> NgxResult,
    get_u32: extern "system" fn(*const Parameters, Name, *mut u32) -> NgxResult,
    get_f64: extern "system" fn(*const Parameters, Name, *mut f64) -> NgxResult,
    get_f32: extern "system" fn(*const Parameters, Name, *mut f32) -> NgxResult,
    get_u64: extern "system" fn(*const Parameters, Name, *mut u64) -> NgxResult,
    reset: extern "system" fn(*mut Parameters),
}

/// A parameter block NGX allocated; names are NUL-terminated literals.
struct Block(*mut Parameters);

// SAFETY: NGX parameter blocks are plain property bags; we use each from one
// thread at a time (behind a lock).
unsafe impl Send for Block {}

impl Block {
    fn methods(&self) -> &ParameterMethods {
        // SAFETY: a live block from NGX; its vtable outlives it.
        unsafe { &*(*self.0).vtable }
    }
    fn u32(&self, name: &[u8], v: u32) {
        (self.methods().set_u32)(self.0, name.as_ptr(), v);
    }
    fn i32(&self, name: &[u8], v: i32) {
        (self.methods().set_i32)(self.0, name.as_ptr(), v);
    }
    fn f32(&self, name: &[u8], v: f32) {
        (self.methods().set_f32)(self.0, name.as_ptr(), v);
    }
    fn resource(&self, name: &[u8], r: Option<&ID3D12Resource>) {
        let raw = r.map_or(std::ptr::null_mut(), |r| r.as_raw());
        (self.methods().set_d3d12)(self.0, name.as_ptr(), raw);
    }
    fn get_i32(&self, name: &[u8]) -> Option<i32> {
        let mut v = 0;
        let r = (self.methods().get_i32)(self.0, name.as_ptr(), &mut v);
        (!failed(r)).then_some(v)
    }
}

type Init = extern "system" fn(u64, PCWSTR, *mut c_void, u32) -> NgxResult;
type Shutdown = extern "system" fn(*mut c_void) -> NgxResult;
type GetParameters = extern "system" fn(*mut *mut Parameters) -> NgxResult;
type DestroyParameters = extern "system" fn(*mut Parameters) -> NgxResult;
type CreateFeature =
    extern "system" fn(*mut c_void, u32, *mut Parameters, *mut *mut c_void) -> NgxResult;
type EvaluateFeature =
    extern "system" fn(*mut c_void, *const c_void, *const Parameters, *const c_void) -> NgxResult;
type ReleaseFeature = extern "system" fn(*mut c_void) -> NgxResult;

/// The NGX runtime, initialised for one device.
pub struct Ngx {
    core: PathBuf,
    capabilities: GetParameters,
    allocate: GetParameters,
    destroy: DestroyParameters,
    create: CreateFeature,
    evaluate: EvaluateFeature,
    release: ReleaseFeature,
    _shutdown: Shutdown,
    _device: ID3D12Device,
}

// SAFETY: NGX's entry points are callable from any thread; the device is a
// free-threaded D3D12 object.
unsafe impl Send for Ngx {}
// SAFETY: as above; nothing in `Ngx` changes after it is made.
unsafe impl Sync for Ngx {}

fn wide(s: &std::ffi::OsStr) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    s.encode_wide().chain(Some(0)).collect()
}

/// Where the NGX runtime is: `VICTORY_NGX_CORE`, else beside the NVIDIA D3D12
/// driver this process loaded, else the driver store.
fn find_core() -> Option<PathBuf> {
    use windows::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
    if let Some(p) = std::env::var_os("VICTORY_NGX_CORE").filter(|p| !p.is_empty()) {
        return Some(PathBuf::from(p));
    }
    for driver in ["nvwgf2umx.dll", "nvldumdx.dll"] {
        let name = wide(std::ffi::OsStr::new(driver));
        // SAFETY: a NUL-terminated name; no reference is taken.
        let Ok(module) = (unsafe { GetModuleHandleW(PCWSTR(name.as_ptr())) }) else {
            continue;
        };
        let mut path = [0u16; 1024];
        // SAFETY: our buffer and its length.
        let len = unsafe { GetModuleFileNameW(Some(module), &mut path) } as usize;
        let path = PathBuf::from(String::from_utf16_lossy(&path[..len]));
        if let Some(core) = path.parent().map(|d| d.join("_nvngx.dll"))
            && core.is_file()
        {
            return Some(core);
        }
    }
    let store = Path::new(&std::env::var_os("SystemRoot")?).join(r"System32\DriverStore\FileRepository");
    std::fs::read_dir(store)
        .ok()?
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().starts_with("nv_dispi.inf_amd64_"))
        .map(|e| e.path().join("_nvngx.dll"))
        .filter(|p| p.is_file())
        .max_by_key(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok())
}

/// NGX looks for the feature DLL in the application's folder (the folder
/// of this process's executable) and its own update folders; the path list
/// of NVIDIA's static library is not part of the exported API. So the
/// user's copy is put beside the executable (a build folder, never the
/// repository) unless a file of the same size is already there.
fn stage_feature_dll(dll: &Path) -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let target = exe
        .parent()
        .ok_or("the executable has no folder")?
        .join("nvngx_dlss.dll");
    let size = |p: &Path| std::fs::metadata(p).map(|m| m.len()).ok();
    let source = size(dll).ok_or_else(|| format!("{} does not exist", dll.display()))?;
    if size(&target) == Some(source) {
        return Ok(());
    }
    std::fs::copy(dll, &target)
        .map_err(|e| format!("copying {} to {}: {e}", dll.display(), target.display()))?;
    tracing::info!(from = %dll.display(), to = %target.display(), "DLSS: feature DLL placed beside the executable");
    Ok(())
}

impl Ngx {
    /// Loads the runtime, checks its parameter layout and initialises it
    /// for `device`; `dlss_dll` is put where NGX looks for it first.
    pub fn new(device: &ID3D12Device, dlss_dll: Option<&Path>, data: &Path) -> Result<Ngx, String> {
        use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
        if let Some(dll) = dlss_dll {
            stage_feature_dll(dll)?;
        }
        let core = find_core().ok_or("no NVIDIA NGX runtime (_nvngx.dll) found")?;
        let name = wide(core.as_os_str());
        // SAFETY: a NUL-terminated path; the module stays loaded.
        let module = unsafe { LoadLibraryW(PCWSTR(name.as_ptr())) }
            .map_err(|e| format!("loading {}: {e}", core.display()))?;
        let find = |f: &[u8]| {
            // SAFETY: a NUL-terminated export name of a loaded module.
            unsafe { GetProcAddress(module, windows::core::PCSTR(f.as_ptr())) }
                .ok_or_else(|| format!("{} lacks {}", core.display(), String::from_utf8_lossy(&f[..f.len() - 1])))
        };
        // SAFETY: the runtime's exports have these C signatures.
        #[allow(clippy::missing_transmute_annotations)]
        let ngx = unsafe {
            use std::mem::transmute as t;
            let init: Init = t(find(b"NVSDK_NGX_D3D12_Init\0")?);
            let ngx = Ngx {
                capabilities: t(find(b"NVSDK_NGX_D3D12_GetCapabilityParameters\0")?),
                allocate: t(find(b"NVSDK_NGX_D3D12_AllocateParameters\0")?),
                destroy: t(find(b"NVSDK_NGX_D3D12_DestroyParameters\0")?),
                create: t(find(b"NVSDK_NGX_D3D12_CreateFeature\0")?),
                evaluate: t(find(b"NVSDK_NGX_D3D12_EvaluateFeature\0")?),
                release: t(find(b"NVSDK_NGX_D3D12_ReleaseFeature\0")?),
                _shutdown: t(find(b"NVSDK_NGX_D3D12_Shutdown1\0")?),
                core: core.clone(),
                _device: device.clone(),
            };
            let _ = std::fs::create_dir_all(data);
            let data = wide(data.as_os_str());
            let r = init(APPLICATION_ID, PCWSTR(data.as_ptr()), device.as_raw(), API_VERSION);
            if failed(r) {
                return Err(format!("NGX initialisation: {}", describe(r)));
            }
            ngx
        };
        ngx.check_parameters()?;
        let caps = ngx.capabilities_block()?;
        let available = caps.get_i32(b"SuperSampling.Available\0").unwrap_or(0);
        let init = caps.get_i32(b"SuperSampling.FeatureInitResult\0");
        let driver = caps.get_i32(b"SuperSampling.NeedsUpdatedDriver\0").unwrap_or(0);
        if available == 0 {
            return Err(format!(
                "DLSS is not available here (feature init {:?}, needs a newer driver: {})",
                init.map(|r| describe(r as u32)),
                driver != 0
            ));
        }
        tracing::info!(core = %ngx.core.display(), "DLSS: NGX runtime ready");
        Ok(ngx)
    }

    fn capabilities_block(&self) -> Result<Block, String> {
        let mut p = std::ptr::null_mut();
        let r = (self.capabilities)(&mut p);
        if failed(r) || p.is_null() {
            return Err(format!("NGX capability parameters: {}", describe(r)));
        }
        Ok(Block(p))
    }

    fn block(&self) -> Result<Block, String> {
        let mut p = std::ptr::null_mut();
        let r = (self.allocate)(&mut p);
        if failed(r) || p.is_null() {
            return Err(format!("NGX parameters: {}", describe(r)));
        }
        Ok(Block(p))
    }

    /// Our method order matches the object: a float and a 64-bit value come
    /// back as set (with another order they would land in other overloads).
    fn check_parameters(&self) -> Result<(), String> {
        let b = self.block()?;
        let m = b.methods();
        (m.set_f32)(b.0, b"Victory.Check.F\0".as_ptr(), 1.5);
        (m.set_u64)(b.0, b"Victory.Check.U\0".as_ptr(), (1 << 40) + 3);
        (m.set_u32)(b.0, b"Victory.Check.I\0".as_ptr(), 7);
        let (mut f, mut u, mut i) = (0f32, 0u64, 0u32);
        let ok = !failed((m.get_f32)(b.0, b"Victory.Check.F\0".as_ptr(), &mut f))
            && !failed((m.get_u64)(b.0, b"Victory.Check.U\0".as_ptr(), &mut u))
            && !failed((m.get_u32)(b.0, b"Victory.Check.I\0".as_ptr(), &mut i));
        (m.reset)(b.0);
        (self.destroy)(b.0);
        if ok && f == 1.5 && u == (1 << 40) + 3 && i == 7 {
            Ok(())
        } else {
            Err(format!("NGX parameter layout not as expected (read {f}, {u}, {i})"))
        }
    }

    /// Creates the DLSS feature, recording its setup on `list`.
    pub fn create(&self, list: &ID3D12GraphicsCommandList, c: &Create) -> Result<Feature, String> {
        let b = self.block()?;
        b.u32(b"Width\0", c.render.0);
        b.u32(b"Height\0", c.render.1);
        b.u32(b"OutWidth\0", c.output.0);
        b.u32(b"OutHeight\0", c.output.1);
        b.i32(b"PerfQualityValue\0", c.quality());
        b.i32(b"DLSS.Feature.Create.Flags\0", c.flags as i32);
        b.i32(b"DLSS.Enable.Output.Subrects\0", 0);
        b.u32(b"CreationNodeMask\0", 1);
        b.u32(b"VisibilityNodeMask\0", 1);
        let mut handle = std::ptr::null_mut();
        let r = (self.create)(list.as_raw(), FEATURE_SUPER_SAMPLING, b.0, &mut handle);
        if failed(r) || handle.is_null() {
            (self.destroy)(b.0);
            return Err(format!("creating DLSS {}x{} -> {}x{}: {}", c.render.0, c.render.1, c.output.0, c.output.1, describe(r)));
        }
        tracing::info!(
            render = format_args!("{}x{}", c.render.0, c.render.1),
            output = format_args!("{}x{}", c.output.0, c.output.1),
            flags = format_args!("{:#x}", c.flags),
            quality = c.quality(),
            "DLSS: feature created"
        );
        Ok(Feature {
            handle,
            parameters: b,
            create: *c,
        })
    }

    /// Records one DLSS evaluation on `list`. Inputs must be in a shader
    /// resource state and the output in UNORDERED_ACCESS.
    pub fn evaluate(
        &self,
        list: &ID3D12GraphicsCommandList,
        f: &Feature,
        e: &Evaluate<'_>,
    ) -> Result<(), String> {
        let b = &f.parameters;
        b.resource(b"Color\0", Some(e.color));
        b.resource(b"Output\0", Some(e.output));
        b.resource(b"Depth\0", Some(e.depth));
        b.resource(b"MotionVectors\0", Some(e.motion_vectors));
        b.resource(b"ExposureTexture\0", e.exposure);
        b.resource(b"DLSS.Input.Bias.Current.Color.Mask\0", e.reactive);
        b.f32(b"Jitter.Offset.X\0", e.jitter[0]);
        b.f32(b"Jitter.Offset.Y\0", e.jitter[1]);
        b.f32(b"MV.Scale.X\0", if e.mv_scale[0] == 0.0 { 1.0 } else { e.mv_scale[0] });
        b.f32(b"MV.Scale.Y\0", if e.mv_scale[1] == 0.0 { 1.0 } else { e.mv_scale[1] });
        b.i32(b"Reset\0", i32::from(e.reset));
        b.f32(b"Sharpness\0", 0.0);
        b.u32(b"DLSS.Render.Subrect.Dimensions.Width\0", e.render.0);
        b.u32(b"DLSS.Render.Subrect.Dimensions.Height\0", e.render.1);
        b.f32(b"DLSS.Pre.Exposure\0", if e.pre_exposure > 0.0 { e.pre_exposure } else { 1.0 });
        b.f32(b"DLSS.Exposure.Scale\0", 1.0);
        b.f32(b"FrameTimeDeltaInMsec\0", e.frame_ms);
        let r = (self.evaluate)(list.as_raw(), f.handle, b.0, std::ptr::null());
        if failed(r) {
            return Err(format!("evaluating DLSS: {}", describe(r)));
        }
        Ok(())
    }

    pub fn release(&self, f: Feature) {
        (self.release)(f.handle);
        (self.destroy)(f.parameters.0);
    }
}

/// What a DLSS feature is made for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Create {
    /// The largest render size.
    pub render: (u32, u32),
    pub output: (u32, u32),
    /// `DLSS.Feature.Create.Flags` (see [`flags_from_fsr`]).
    pub flags: u32,
}

impl Create {
    /// The NGX quality mode nearest the ratio (it only picks DLSS's preset;
    /// the sizes are ours).
    fn quality(&self) -> i32 {
        let ratio = self.output.0 as f32 / self.render.0.max(1) as f32;
        match ratio {
            r if r <= 1.01 => 5, // DLAA
            r if r <= 1.55 => 2, // quality
            r if r <= 1.75 => 1, // balanced
            r if r <= 2.05 => 0, // performance
            _ => 3,              // ultra performance
        }
    }
}

/// DLSS create flags for an FSR upscale context's flags.
pub fn flags_from_fsr(fsr: u32) -> u32 {
    const FSR_HDR: u32 = 1 << 0;
    const FSR_DISPLAY_RES_MV: u32 = 1 << 1;
    const FSR_MV_JITTERED: u32 = 1 << 2;
    const FSR_DEPTH_INVERTED: u32 = 1 << 3;
    const FSR_AUTO_EXPOSURE: u32 = 1 << 5;
    let mut dlss = 0;
    if fsr & FSR_HDR != 0 {
        dlss |= 1 << 0;
    }
    if fsr & FSR_DISPLAY_RES_MV == 0 {
        dlss |= 1 << 1; // MVLowRes: motion vectors at render size
    }
    if fsr & FSR_MV_JITTERED != 0 {
        dlss |= 1 << 2;
    }
    if fsr & FSR_DEPTH_INVERTED != 0 {
        dlss |= 1 << 3;
    }
    if fsr & FSR_AUTO_EXPOSURE != 0 {
        dlss |= 1 << 6;
    }
    dlss
}

/// One frame's inputs, as host resources.
pub struct Evaluate<'a> {
    pub color: &'a ID3D12Resource,
    pub depth: &'a ID3D12Resource,
    pub motion_vectors: &'a ID3D12Resource,
    pub exposure: Option<&'a ID3D12Resource>,
    pub reactive: Option<&'a ID3D12Resource>,
    pub output: &'a ID3D12Resource,
    /// Pixels, as the projection was offset.
    pub jitter: [f32; 2],
    /// Multiplies the motion vectors into pixels.
    pub mv_scale: [f32; 2],
    pub render: (u32, u32),
    pub reset: bool,
    pub frame_ms: f32,
    pub pre_exposure: f32,
}

/// A DLSS feature and the parameter block its evaluations reuse.
pub struct Feature {
    handle: *mut c_void,
    parameters: Block,
    pub create: Create,
}

// SAFETY: used behind a lock, one evaluation at a time.
unsafe impl Send for Feature {}

// --- The title's side: FidelityFX inputs as title objects. ---

/// Where `[graphics].dlss_dll` points and where NGX keeps its data.
static SETUP: Mutex<(Option<PathBuf>, Option<PathBuf>)> = Mutex::new((None, None));
static NGX: OnceLock<Result<Ngx, String>> = OnceLock::new();
static FEATURE: Mutex<Option<Feature>> = Mutex::new(None);

/// Set before the title starts.
pub fn configure(dlss_dll: Option<PathBuf>, data: PathBuf) {
    *SETUP.lock().unwrap_or_else(|e| e.into_inner()) = (dlss_dll, Some(data));
}

fn ngx() -> Result<&'static Ngx, String> {
    NGX.get_or_init(|| {
        let host = crate::host::host().ok_or("no host GPU")?;
        let (dll, data) = SETUP.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let data = data.unwrap_or_else(|| std::env::temp_dir().join("victory-ngx"));
        Ngx::new(&host.device, dll.as_deref(), &data)
    })
    .as_ref()
    .map_err(Clone::clone)
}

/// An FSR upscale dispatch, as title objects (`*const c_void` = the
/// title's resource objects; null where FSR got none).
pub struct TitleUpscale {
    pub color: *const c_void,
    pub depth: *const c_void,
    pub motion_vectors: *const c_void,
    pub exposure: *const c_void,
    pub reactive: *const c_void,
    pub output: *const c_void,
    pub jitter: [f32; 2],
    pub mv_scale: [f32; 2],
    pub render: (u32, u32),
    pub reset: bool,
    pub frame_ms: f32,
    pub pre_exposure: f32,
}

const SHADER_RESOURCE: u32 = 0x40 | 0x80;
const UNORDERED_ACCESS: u32 = 0x8;

/// Records DLSS in place of an FSR upscale on the title's list `list`.
/// `Err` leaves the list as it was (the caller runs FSR instead).
pub fn upscale_title(list: *const c_void, create: Create, u: &TitleUpscale) -> Result<(), String> {
    let ngx = ngx()?;
    let host_list = crate::list::host_list(list.cast()).ok_or("not a title list we record")?;
    let copy = |r: *const c_void| {
        (!r.is_null())
            .then(|| crate::resource::host_copy(r.cast()))
            .flatten()
    };
    let color = copy(u.color).ok_or("no host copy of the color input")?;
    let depth = copy(u.depth).ok_or("no host copy of the depth input")?;
    let motion = copy(u.motion_vectors).ok_or("no host copy of the motion vectors")?;
    let output = copy(u.output).ok_or("no host copy of the output")?;
    let exposure = copy(u.exposure);
    let reactive = copy(u.reactive);
    // SAFETY: a live host texture.
    let out_desc = unsafe { output.texture.GetDesc() };
    if !out_desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) {
        return Err("the output's host copy has no UAV access".into());
    }
    let mut feature = FEATURE.lock().unwrap_or_else(|e| e.into_inner());
    if feature.as_ref().is_some_and(|f| f.create != create)
        && let Some(old) = feature.take()
    {
        ngx.release(old);
    }
    if feature.is_none() {
        *feature = Some(ngx.create(&host_list.list, &create)?);
    }
    let f = feature.as_ref().ok_or("no feature")?;

    // The list's state tracker gives each texture's state before this use;
    // a first use in the list is set by the submission prelude.
    let mut barriers = Vec::new();
    for (r, state) in [
        (u.color, SHADER_RESOURCE),
        (u.depth, SHADER_RESOURCE),
        (u.motion_vectors, SHADER_RESOURCE),
        (u.exposure, SHADER_RESOURCE),
        (u.reactive, SHADER_RESOURCE),
        (u.output, UNORDERED_ACCESS),
    ] {
        if !r.is_null()
            && let Some((texture, before)) = host_list.transition(r.cast(), state)
        {
            let after = crate::host::legal_state(texture, state);
            barriers.push(crate::host::transition(
                texture,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATES(after as i32),
            ));
        }
    }
    // SAFETY: an open host list; the barriers name live host copies, which
    // the list holds until it is reset.
    unsafe {
        if !barriers.is_empty() {
            host_list.list.ResourceBarrier(&barriers);
        }
    }
    let e = Evaluate {
        color: &color.texture,
        depth: &depth.texture,
        motion_vectors: &motion.texture,
        exposure: exposure.as_ref().map(|c| &c.texture),
        reactive: reactive.as_ref().map(|c| &c.texture),
        output: &output.texture,
        jitter: u.jitter,
        mv_scale: u.mv_scale,
        render: u.render,
        reset: u.reset,
        frame_ms: u.frame_ms,
        pre_exposure: u.pre_exposure,
    };
    let result = ngx.evaluate(&host_list.list, f, &e);
    if result.is_ok() {
        // The output's contents are on the host now, not in title memory.
        crate::texture::host_written(u.output.cast());
        #[cfg(feature = "diagnostics")]
        {
            crate::capture::note_target(u.color.cast());
            crate::capture::note_target(u.output.cast());
        }
    }
    // NGX bound its own heaps, root signature and pipeline: the next draw or
    // dispatch binds the title's again.
    crate::list::forget_host_bindings(list.cast());
    result
}

/// Drops the feature (the title destroyed its upscale context).
pub fn release_title_feature() {
    if let (Some(Ok(ngx)), Some(f)) = (
        NGX.get(),
        FEATURE.lock().unwrap_or_else(|e| e.into_inner()).take(),
    ) {
        ngx.release(f);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fsr_flags_map_to_dlss() {
        // The title's: HDR | depth inverted | auto exposure, render-size MVs.
        assert_eq!(flags_from_fsr(0x29), 0x1 | 0x2 | 0x8 | 0x40);
        assert_eq!(flags_from_fsr(0x2), 0);
        assert_eq!(flags_from_fsr(0x6), 0x4);
    }

    #[test]
    fn quality_from_ratio() {
        let c = |r: (u32, u32), o: (u32, u32)| Create { render: r, output: o, flags: 0 }.quality();
        assert_eq!(c((1280, 720), (1920, 1080)), 2);
        assert_eq!(c((1920, 1080), (3840, 2160)), 0);
        assert_eq!(c((3840, 2160), (3840, 2160)), 5);
        assert_eq!(c((1280, 720), (3840, 2160)), 3);
    }
}
