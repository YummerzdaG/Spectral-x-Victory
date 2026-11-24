//! The host GPU: one D3D12 device and direct queue (decision 0007), and a
//! window to present on.
//!
//! shortcut: every submission is waited for, so CPU and GPU never overlap;
//! overlap them with per-submission fences once more than clears run.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::{DXGI_STATUS_OCCLUDED, E_FAIL, HANDLE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{
    D3D_FEATURE_LEVEL_12_0, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, ID3DBlob,
};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::Foundation::WAIT_TIMEOUT;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{HRESULT, Interface, PCSTR, PCWSTR, s, w};

/// Resource states without the console's own bits (compression hints from
/// bit 25 up), which the host rejects.
pub(crate) fn pc_state(state: u32) -> u32 {
    state & 0x01ff_ffff
}

/// A console state as a host texture state: PC bits only, and none of the
/// buffer-only ones the console allows on textures (vertex, constant and
/// index buffer, stream out, indirect arguments, as in "generic read").
pub(crate) fn texture_state(state: u32) -> u32 {
    const BUFFER_ONLY: u32 = 0x1 | 0x2 | 0x100 | 0x200;
    pc_state(state) & !BUFFER_ONLY
}

/// Render target views live only until their command is recorded, so a
/// ring of host descriptors is enough.
const RTV_RING: u32 = 1024;
/// Maximum number of detached host lists kept for reuse after pending resets.
const LIST_POOL_CAP: usize = 64;

pub(crate) struct Host {
    pub(crate) device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    /// The last value signalled on `fence`, behind the submission lock.
    submitted: Mutex<u64>,
    event: HANDLE,
    rtvs: ID3D12DescriptorHeap,
    rtv_size: u32,
    /// A ring of depth views, used as `rtvs`.
    dsvs: ID3D12DescriptorHeap,
    dsv_size: u32,
    next_dsv: AtomicU32,
    /// With `VICTORY_D3D12_DEBUG` set (diagnostics builds): the debug
    /// layer's messages.
    messages: Option<ID3D12InfoQueue>,
    next_rtv: AtomicU32,
    presenter: Mutex<Option<Presenter>>,
    /// A zeroed 64 KiB buffer bound where a root CBV/SRV is unset or null
    /// (#583), so a bound root signature never leaves one undefined.
    null_root: OnceLock<Option<(ID3D12Resource, u64)>>,
    /// Detached host lists whose submissions finished, ready to reuse.
    free_lists: Mutex<Vec<HostList>>,
    #[cfg(test)]
    reused_lists: std::sync::atomic::AtomicU64,
}

// SAFETY: D3D12 devices, queues, fences and descriptor heaps are
// free-threaded; the event handle is only waited on under `submitted`.
unsafe impl Send for Host {}
// SAFETY: as above.
unsafe impl Sync for Host {}

/// Time spent in submissions since the last frame-rate line, in
/// microseconds: preparing them on the CPU (title memory copies, texture
/// detiling), then waiting for the GPU.
/// Host objects the title let go of while a submission may still use them
/// (a texture its descriptors name, a descriptor slot's old resource), by
/// the submission count they wait for. The title's descriptor writes and
/// releases reach the host at once, from its own threads, while the host
/// runs a submission for most of a second in the world: freeing there was
/// a GPU page fault on the freed texture (DXGI_ERROR_DEVICE_HUNG,
/// 2026-11-24, RX 7600).
static RETIRED: Mutex<Vec<(u64, Retired)>> = Mutex::new(Vec::new());
/// Submissions started and finished (waited for).
static STARTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FINISHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A retired object, dropped on whatever thread finishes the submission.
struct Retired(#[allow(dead_code)] Box<dyn std::any::Any>);
// SAFETY: what is retired is D3D12 objects (free-threaded) and the
// reference-counted wrappers holding them, dropped once.
unsafe impl Send for Retired {}

/// Drops `object` once every submission running now has finished: at once
/// if none is.
pub(crate) fn retire<T: 'static>(object: T) {
    let started = STARTED.load(Ordering::Acquire);
    if started <= FINISHED.load(Ordering::Acquire) {
        drop(object);
        return;
    }
    RETIRED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((started, Retired(Box::new(object))));
}

/// Drops what waited for submissions up to `finished`.
fn bury(finished: u64) {
    let done: Vec<(u64, Retired)> = {
        let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        if retired.is_empty() {
            return;
        }
        let (done, keep) = std::mem::take(&mut *retired).into_iter().partition(|(at, _)| *at <= finished);
        *retired = keep;
        done
    };
    drop(done);
}

static SUBMISSION_US: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// After submissions: shader-written ranges compared and copied back into
/// title memory (microseconds, bytes that differed), since the last
/// frame-rate line.
static COPY_BACK: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// Of the preparing: title memory copies (microseconds, bytes) and texture
/// refreshes (microseconds, bytes hashed), since the last frame-rate line.
pub(crate) static PREPARING: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// What the runtime does when the host GPU fails for good: report it like a
/// crash and end the run. The console has no such state, and carrying on
/// draws nothing at seconds per frame.
static ON_FAILURE: OnceLock<fn(&str) -> !> = OnceLock::new();

/// The first host-device error, retained so the CLI can stop before a title
/// starts issuing commands that can never be drawn.
static HOST_ERROR: OnceLock<Option<String>> = OnceLock::new();

/// Sets what a host GPU failure does (the runtime's crash report).
pub fn on_failure(report: fn(&str) -> !) {
    let _ = ON_FAILURE.set(report);
}

/// Ends the run on a host GPU failure: what failed, the removal reason and
/// the debug layer's first error, if any (`VICTORY_D3D12_DEBUG=1` in a
/// diagnostics build names the command).
pub(crate) fn fail(what: std::fmt::Arguments) -> ! {
    let mut text = what.to_string();
    if let Some(host) = host() {
        // SAFETY: a plain query.
        if let Err(e) = unsafe { host.device.GetDeviceRemovedReason() } {
            text.push_str(&format!("; device removed: {e}"));
            if let Some(crumbs) = crate::breadcrumb::report() {
                text.push_str(&format!("; {crumbs}"));
            }
        }
        match host.log_messages() {
            Some(first) => text.push_str(&format!("; debug layer: {first}")),
            None if host.messages.is_none() => text.push_str(
                "; a diagnostics build with VICTORY_D3D12_DEBUG=1 names the command",
            ),
            None => {}
        }
    }
    tracing::error!("{text}");
    match ON_FAILURE.get() {
        Some(report) => report(&text),
        None => std::process::abort(),
    }
}

/// How a wait for a submission ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Waited {
    /// The host signalled the submission's fence.
    Done,
    /// The device was removed while the submission ran.
    Removed,
    /// Neither after [`STALL_SECS`]: the GPU has faulted or hung and the
    /// host has not said so.
    Stalled,
}

/// How long one wait for a submission lasts before the device is asked
/// whether it is still there.
const WAIT_SLICE_MS: u32 = 250;

/// A submission still running after this many seconds is said so, and again
/// each time that time has doubled.
const LONG_WAIT_SECS: u64 = 10;

/// A submission still running after this many seconds is given up. A host
/// whose GPU faults may neither finish the work nor report the device
/// removed: vkd3d-proton waits on the driver without an end unless
/// `VKD3D_CONFIG=fault` or `breadcrumbs` is set, and says itself that such
/// a wait of over 5 s is a lost device. Windows resets a device whose
/// submission runs for about 2 s. The title ends its own run when its main
/// thread has waited 30 s for the render thread, which a submission that
/// never finishes brings about; this is below that, so the run ends with
/// our report of the cause and not with the title's.
const STALL_SECS: u64 = 25;

/// Waits for a submission: `signalled` waits one slice ([`WAIT_SLICE_MS`])
/// for its fence and says whether it came. Between slices `removed` asks
/// the device whether it was removed, because a host that loses its device
/// need not signal the fences of the work it dropped (vkd3d-proton after a
/// GPU fault does not), and a wait without an end then holds the title's
/// submit thread until the title ends the run, with no report of ours.
/// `long` is told the seconds waited so far, at [`LONG_WAIT_SECS`] and each
/// doubling of it; at [`STALL_SECS`] the wait is given up.
fn wait_for_submission(
    mut signalled: impl FnMut() -> bool,
    mut removed: impl FnMut() -> bool,
    mut long: impl FnMut(u64),
) -> Waited {
    let mut slices = 0u64;
    let mut report_at = LONG_WAIT_SECS;
    loop {
        if signalled() {
            return Waited::Done;
        }
        if removed() {
            return Waited::Removed;
        }
        slices += 1;
        let secs = slices * u64::from(WAIT_SLICE_MS) / 1000;
        if secs >= STALL_SECS {
            return Waited::Stalled;
        }
        if secs >= report_at {
            long(secs);
            report_at *= 2;
        }
    }
}

/// The host GPU, created on first use; `None` without one (a run then
/// behaves as before: nothing executes).
pub(crate) fn host() -> Option<&'static Host> {
    static HOST: OnceLock<Option<Host>> = OnceLock::new();
    HOST.get_or_init(|| match create() {
        Ok(host) => Some(host),
        Err(e) => {
            let _ = HOST_ERROR.set(Some(e.to_string()));
            tracing::warn!(error = %e, "no host D3D12 device; command lists will not run");
            None
        }
    })
    .as_ref()
}

/// Verifies that the host device is usable before starting a title.
pub fn ensure_ready() -> Result<(), String> {
    if host().is_some() {
        Ok(())
    } else {
        Err(HOST_ERROR
            .get()
            .and_then(Clone::clone)
            .unwrap_or_else(|| "host D3D12 device is unavailable".to_owned()))
    }
}

fn create() -> windows::core::Result<Host> {
    // SAFETY: plain D3D12 object creation with valid descriptions.
    unsafe {
        // The debug layer only in builds with diagnostics.
        let debug =
            cfg!(feature = "diagnostics") && std::env::var_os("VICTORY_D3D12_DEBUG").is_some();
        if debug {
            let mut layer: Option<ID3D12Debug> = None;
            match D3D12GetDebugInterface(&mut layer) {
                Ok(()) => layer.iter().for_each(|l| l.EnableDebugLayer()),
                Err(e) => tracing::warn!(error = %e, "no D3D12 debug layer"),
            }
            // GPU-based validation (`VICTORY_D3D12_GBV`): out-of-range
            // descriptor heap indices and the like become messages naming
            // the command instead of page faults. Without state tracking
            // (directly indexed textures are not transitioned).
            if std::env::var_os("VICTORY_D3D12_GBV").is_some()
                && let Some(l) = &layer
            {
                if let Ok(d1) = l.cast::<ID3D12Debug1>() {
                    d1.SetEnableGPUBasedValidation(true);
                }
                if let Ok(d2) = l.cast::<ID3D12Debug2>() {
                    d2.SetGPUBasedValidationFlags(
                        D3D12_GPU_BASED_VALIDATION_FLAGS_DISABLE_STATE_TRACKING,
                    );
                }
                tracing::info!("GPU-based validation on");
            }
        }
        // Diagnostics: device-removed data (the command that faulted, the
        // faulting address), read when the device is removed.
        if dred_on() {
            let mut dred: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
            if D3D12GetDebugInterface(&mut dred).is_ok()
                && let Some(dred) = dred
            {
                dred.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                dred.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
            }
        }
        let mut device: Option<ID3D12Device> = None;
        let mut selected_adapter_name = String::new();
        let mut selected_vram_mb = 0;
        // Diagnostics: the software adapter, on which a shader's wild access
        // is an access violation in this process (a crash report with the
        // address and instruction) instead of a GPU fault and driver reset.
        if cfg!(feature = "diagnostics") && std::env::var_os("VICTORY_D3D12_WARP").is_some() {
            let adapter = warp_adapter()?;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)?;
            tracing::info!("host device on the software adapter (WARP)");
        } else if let Some((adapter, name)) = high_performance_adapter() {
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)?;
            tracing::info!(adapter = %name, "host device");
        } else {
            // Find high-performance discrete GPU if available.
            let mut best_adapter: Option<(IDXGIAdapter1, String, usize)> = None;
            if let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)) {
                let mut i = 0;
                while let Ok(adapter) = factory.EnumAdapters1(i) {
                    if let Ok(desc) = adapter.GetDesc1()
                        && (desc.Flags as i32 & DXGI_ADAPTER_FLAG_SOFTWARE.0) == 0
                    {
                        let name = String::from_utf16_lossy(&desc.Description)
                            .trim_matches('\0')
                            .to_owned();
                        let vram = desc.DedicatedVideoMemory;
                        if best_adapter.as_ref().map_or(true, |(_, _, best_vram)| vram > *best_vram) {
                            best_adapter = Some((adapter, name, vram));
                        }
                    }
                    i += 1;
                }
            }
            if let Some((adapter, name, vram)) = best_adapter {
                selected_adapter_name = name;
                selected_vram_mb = vram / (1024 * 1024);
                let _ = D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device);
            }
            if device.is_none() {
                D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device)?;
            }
            // Whether a GPU hang ends the run or freezes the PC (#1054).
            crate::tdr::log();
        }
        let device = device.ok_or_else(windows::core::Error::empty)?;
        let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
            HighestShaderModel: D3D_SHADER_MODEL_6_6,
        };
        let shader_model_ok = device
            .CheckFeatureSupport(
                D3D12_FEATURE_SHADER_MODEL,
                (&raw mut model).cast(),
                size_of_val(&model) as u32,
            )
            .is_ok()
            && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
        if !shader_model_ok {
            return Err(windows::core::Error::new(
                E_FAIL,
                format!(
                    "host D3D12 runtime lacks shader model 6.6 (reports {:#x}); \
                     on Windows 10 build victory with `--features agility` and run \
                     `cargo xtask agility`",
                    model.HighestShaderModel.0
                ),
            ));
        }
        let messages = debug
            .then(|| device.cast::<ID3D12InfoQueue>().ok())
            .flatten();
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let event = CreateEventW(None, false, false, None)?;
        let rtvs: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })?;
        let rtv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        let dsvs: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })?;
        let dsv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
        if !selected_adapter_name.is_empty() {
            tracing::info!(gpu = %selected_adapter_name, vram_mb = selected_vram_mb, "host D3D12 device ready");
        } else {
            tracing::info!("host D3D12 device ready");
        }
        Ok(Host {
            device,
            queue,
            fence,
            submitted: Mutex::new(0),
            event,
            rtvs,
            rtv_size,
            dsvs,
            dsv_size,
            next_dsv: AtomicU32::new(0),
            messages,
            next_rtv: AtomicU32::new(0),
            presenter: Mutex::new(None),
            null_root: OnceLock::new(),
            free_lists: Mutex::default(),
            #[cfg(test)]
            reused_lists: std::sync::atomic::AtomicU64::new(0),
        })
    }
}

/// The first hardware adapter, in high-performance order, that makes a D3D12
/// device, with its name. A laptop's default adapter (the one a null adapter
/// means) is its integrated GPU unless the user set a per-app preference in
/// Windows; this picks the discrete one. None when DXGI cannot order them.
fn high_performance_adapter() -> Option<(IDXGIAdapter1, String)> {
    // SAFETY: plain DXGI adapter queries; the probe device is dropped.
    unsafe {
        let factory: IDXGIFactory6 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
        (0..)
            .map_while(|i| {
                factory
                    .EnumAdapterByGpuPreference::<IDXGIAdapter1>(
                        i,
                        DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                    )
                    .ok()
            })
            .find_map(|adapter| {
                let desc = adapter.GetDesc1().ok()?;
                if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
                    return None;
                }
                let mut probe: Option<ID3D12Device> = None;
                D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut probe).ok()?;
                let name = String::from_utf16_lossy(&desc.Description);
                Some((adapter, name.trim_end_matches('\0').to_owned()))
            })
    }
}

/// DXGI may return hardware for `EnumWarpAdapter` (notably under Proton).
/// Reject it before creating a device in diagnostics' software-only mode.
fn warp_adapter() -> windows::core::Result<IDXGIAdapter> {
    // SAFETY: plain DXGI adapter queries.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
        let adapter: IDXGIAdapter = factory.EnumWarpAdapter()?;
        let desc = adapter.cast::<IDXGIAdapter1>()?.GetDesc1()?;
        if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
            tracing::warn!(
                vendor = format_args!("{:#x}", desc.VendorId),
                flags = format_args!("{:#x}", desc.Flags),
                "DXGI did not identify the WARP adapter as software; refusing device"
            );
            return Err(windows::core::Error::from_hresult(
                windows::Win32::Foundation::E_FAIL,
            ));
        }
        Ok(adapter)
    }
}

#[cfg(test)]
mod tests {
    /// A submission's wait ends when its fence comes, or when the device is
    /// gone and the fence never will.
    #[test]
    fn a_wait_for_a_submission_ends_when_the_device_is_removed() {
        use super::{LONG_WAIT_SECS, STALL_SECS, WAIT_SLICE_MS, Waited, wait_for_submission};
        let slices_per_sec = 1000 / u64::from(WAIT_SLICE_MS);
        // The fence comes in the third slice: the device is asked twice.
        let (mut waits, mut asked) = (0, 0);
        let done = wait_for_submission(
            || {
                waits += 1;
                waits == 3
            },
            || {
                asked += 1;
                false
            },
            |_| panic!("not a long wait"),
        );
        assert_eq!((done, waits, asked), (Waited::Done, 3, 2));
        // The fence never comes and the device is removed in the fifth slice.
        let mut asked = 0;
        let lost = wait_for_submission(
            || false,
            || {
                asked += 1;
                asked == 5
            },
            |_| panic!("not a long wait"),
        );
        assert_eq!((lost, asked), (Waited::Removed, 5));
        // A fence signalled together with the removal is a finished wait:
        // the caller's check after the submission reports the removal.
        assert_eq!(wait_for_submission(|| true, || true, |_| ()), Waited::Done);
        // A long submission on a live device is waited for, and said so at
        // 10 s and 20 s.
        let (mut waits, mut said) = (0, Vec::new());
        let done = wait_for_submission(
            || {
                waits += 1;
                waits > 22 * slices_per_sec
            },
            || false,
            |secs| said.push(secs),
        );
        assert_eq!(done, Waited::Done);
        assert_eq!(said, [LONG_WAIT_SECS, 2 * LONG_WAIT_SECS]);
        // One that neither finishes nor loses its device is given up, after
        // every slice of the time allowed and no sooner.
        let mut waits = 0;
        let stalled = wait_for_submission(
            || {
                waits += 1;
                false
            },
            || false,
            |_| (),
        );
        assert_eq!((stalled, waits), (Waited::Stalled, STALL_SECS * slices_per_sec));
    }

    use super::*;

    #[test]
    fn present_result_distinguishes_occlusion_from_success_and_failure() {
        assert!(present_result(HRESULT(0)).unwrap());
        assert!(!present_result(DXGI_STATUS_OCCLUDED).unwrap());
        assert_eq!(
            present_result(DXGI_ERROR_DEVICE_REMOVED).unwrap_err().code(),
            DXGI_ERROR_DEVICE_REMOVED
        );
    }

    #[test]
    fn high_performance_adapter_is_hardware() {
        // Without a D3D12 GPU (a CI runner) there is none to pick.
        let Some((adapter, name)) = high_performance_adapter() else {
            return;
        };
        eprintln!("high-performance adapter: {name}");
        // SAFETY: plain DXGI adapter query.
        let desc = unsafe { adapter.GetDesc1().unwrap() };
        assert_eq!(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32, 0);
    }

    #[test]
    fn warp_adapter_accepts_only_software() {
        // This probes DXGI without creating a D3D12 device or running a title.
        // SAFETY: plain DXGI adapter queries.
        let raw = unsafe {
            let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            else {
                return;
            };
            factory.EnumWarpAdapter::<IDXGIAdapter>()
        };
        let Ok(raw) = raw else { return };
        // SAFETY: EnumWarpAdapter returns a DXGI adapter, which implements
        // IDXGIAdapter1; `raw` owns that interface.
        let desc = unsafe { raw.cast::<IDXGIAdapter1>().unwrap().GetDesc1().unwrap() };
        eprintln!(
            "EnumWarpAdapter: vendor={:#x}, flags={:#x}",
            desc.VendorId, desc.Flags
        );
        assert_eq!(
            warp_adapter().is_ok(),
            desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0,
        );
    }
}

/// A host command list and its allocator, always used together.
pub(crate) struct HostList {
    allocator: ID3D12CommandAllocator,
    pub(crate) list: ID3D12GraphicsCommandList,
    /// Work for submission time, in recorded order.
    deferred: Mutex<Deferred>,
    /// Upload memory for data the list's draws make (expanded vertices),
    /// reused after a reset.
    scratch: Mutex<Scratch>,
    /// GPU-copyable memory that indirect arguments and counts are copied
    /// into before `ExecuteIndirect`, reused after a reset (see
    /// [`HostList::indirect_copy`]).
    indirect: Mutex<IndirectArena>,
    /// Host texture states the list assumes, by host copy: at its start and
    /// at its end. Lists are recorded on many threads and run in submission
    /// order, so the transitions from a texture's real state are made at
    /// submission, in `prelude`. Holding the copies keeps every texture the
    /// list names alive until it is reset, even if the title releases the
    /// resource first.
    states: Mutex<States>,
    /// Host buffer states the list assumes, by host copy.
    buffer_states: Mutex<BufferStates>,
    /// The list that runs those transitions just before this one.
    prelude: (ID3D12CommandAllocator, ID3D12GraphicsCommandList),
    /// Memory handed out for the list's recording, kept until it is finished
    /// when the title reset or dropped the list while a submission of it was
    /// still to run.
    kept_uploads: Mutex<Vec<Vec<u8>>>,
    /// Dynamic descriptor slots kept alongside `kept_uploads` until the pending
    /// submission completes.
    kept_dynamic: Mutex<Vec<(usize, u32, u32)>>,
    /// The pipelines the list binds, for reports of slow submissions.
    pipelines: Mutex<std::collections::BTreeSet<String>>,
    /// The work its indirect executions may still do (`indirect`): a
    /// shader-writable word, zeroed when the list is submitted.
    budget: OnceLock<Option<(ID3D12Resource, usize)>>,
    /// GPU-writable scratch for indirect rectangle expansion (`rectangles`):
    /// expanded vertices, rewritten draw arguments and per-draw atomic
    /// counters, reused across draws and across resets.
    rect_scratch: Mutex<RectScratch>,
    /// The texts of the markers `note_op` set, in order (for device-removed
    /// data without marker texts), with the host GPU range a copy reads.
    #[cfg(feature = "diagnostics")]
    notes: Mutex<Vec<Note>>,
    /// With `VICTORY_GPU_TIMING`: a GPU timestamp before each noted command
    /// and at the end, and where they are read back.
    #[cfg(feature = "diagnostics")]
    stamps: OnceLock<Option<(ID3D12QueryHeap, ID3D12Resource)>>,
}

impl Drop for HostList {
    fn drop(&mut self) {
        self.release_kept();
    }
}

// SAFETY: D3D12 lists and allocators may be used from any thread, one at
// a time: the title records a list on one thread at a time, and a
// submission runs it after its recording ended (a reset while one is to
// run moves recording to a new list). The rest is locked.
unsafe impl Send for HostList {}
// SAFETY: as above.
unsafe impl Sync for HostList {}

/// Timestamps per list (diagnostics); commands past them are not timed.
#[cfg(feature = "diagnostics")]
const STAMPS: u32 = 4096;

/// A marker's text and the host range its command reads (diagnostics).
#[cfg(feature = "diagnostics")]
type Note = (String, Option<(u64, u64)>);

type States = std::collections::HashMap<usize, TrackedTexture>;

struct TrackedTexture {
    first: u32,
    last: u32,
    copy: std::sync::Arc<crate::resource::HostTexture>,
    /// Subresources temporarily in a different state from `last`.
    mips: std::collections::BTreeMap<u32, u32>,
}

impl TrackedTexture {
    fn unify(&mut self, mut record: impl FnMut(&ID3D12Resource, u32, u32, u32)) {
        for (mip, before) in std::mem::take(&mut self.mips) {
            record(&self.copy.texture, mip, before, self.last);
        }
    }
}

type BufferStates = std::collections::HashMap<
    usize,
    (u32, u32, std::sync::Arc<crate::shadow::Shadow>),
>;

/// Whether device-removed data is on (`VICTORY_D3D12_DRED`, diagnostics
/// builds).
pub(crate) fn dred_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_D3D12_DRED").is_some()
    })
}

/// Whether each list of a submission runs and is timed on its own, slow
/// ones logged with their commands (`VICTORY_GPU_TIMING`, diagnostics
/// builds; the commands are noted with `VICTORY_D3D12_DRED` on).
#[cfg(feature = "diagnostics")]
fn timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GPU_TIMING").is_some())
}

/// Names a host object for the device-removed report, which names the
/// allocations a page fault hit (only with device-removed data on).
pub(crate) fn name(object: &impl Interface, text: impl FnOnce() -> String) {
    if dred_on()
        && let Ok(object) = object.cast::<ID3D12Object>()
    {
        // SAFETY: a plain call on a live object.
        let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text())) };
    }
}

/// Upload chunks handed out front to back: the chunks, the one in use and
/// the bytes used in it.
#[derive(Default)]
struct Scratch {
    chunks: Vec<(ID3D12Resource, usize, u64)>,
    current: usize,
    used: u64,
}

// SAFETY: the chunk pointers are persistent mappings of upload buffers.
unsafe impl Send for Scratch {}

const SCRATCH_CHUNK: u64 = 4 << 20;

/// List-owned buffers indirect arguments are copied into, with the state
/// each chunk is left in (recorded order is execution order within a list,
/// and a chunk keeps its last state across a reset).
#[derive(Default)]
struct IndirectArena {
    chunks: Vec<(ID3D12Resource, D3D12_RESOURCE_STATES)>,
    current: usize,
    used: u64,
}

const INDIRECT_CHUNK: u64 = 1 << 20;
/// Per-list GPU-writable buffers for indirect rectangle expansion
/// (`crate::rectangles`): one vertex scratch buffer (reused per draw after
/// its VB -> UAV barrier), one rewritten-arguments buffer (grown if a draw
/// has more records), and chunks of 4-byte atomic counters zeroed before
/// submission.
#[derive(Default)]
struct RectScratch {
    vertices: Option<ID3D12Resource>,
    args: Option<(ID3D12Resource, u64)>,
    counters: Vec<(ID3D12Resource, usize, u64)>,
    counter_chunk: usize,
    counter_used: u32,
}

// SAFETY: D3D12 resources are free-threaded; the counter pointers are
// persistent mappings written only before submission.
unsafe impl Send for RectScratch {}

/// Counters per chunk (4 KiB = 1024 words).
const RECT_COUNTER_CHUNK: u32 = 1024;
/// Initial rewritten-arguments buffer size (64 KiB = 4096 draw records).
const RECT_ARGS_MIN: u64 = 64 << 10;

/// One piece of submission-time work, in recorded order.
enum Step {
    /// A copy into title memory (destination, source, bytes): the title's
    /// buffer copies, which later refreshes must see.
    Copy(usize, usize, usize),
    /// A copy of title memory into the list's own upload memory, with any
    /// trailing padding up to `padded` bytes zeroed.
    Fill {
        dst: usize,
        src: usize,
        len: usize,
        padded: usize,
    },
    /// Brings a range (address, bytes) of a buffer's host copy up to date:
    /// once per submission, whichever lists ask, until a `Copy` or `Run`
    /// intervenes.
    Refresh(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Work that may write title memory.
    Run(usize, usize, Box<dyn Fn() + Send>),
    /// Work that writes host memory only.
    Host(Box<dyn Fn() + Send>),
    /// Shaders write a range (address, bytes) of a buffer's host copy.
    GpuWrite(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Brings a texture's staging buffer up to date: once per submission,
    /// whichever lists sample it, until a `Copy` or `Run` intervenes.
    Texture(std::sync::Arc<crate::texture::Staging>),
}

/// A piece of a query result: the title's address, the offset it has in
/// the read-back buffer, and its width.
type Target = (usize, u64, usize);

/// What a list does on the CPU when it is submitted: copies between host
/// memory regions (title buffers, upload buffers and buffer copies), and
/// the upload buffers its GPU commands read, kept until the list is reset.
#[derive(Default)]
struct Deferred {
    /// Destination, source, bytes.
    copies: Vec<Step>,
    uploads: Vec<ID3D12Resource>,
    /// Host objects the list's commands name (pipelines, root signatures,
    /// descriptor heaps): the title may release its objects before it
    /// submits the list.
    kept: Vec<windows::core::IUnknown>,
    /// Buffer ranges refreshed since the last title copy (host copy,
    /// address, bytes): refreshing them again would find the same bytes.
    refreshed: std::collections::HashSet<(usize, usize, usize)>,
    /// Textures whose contents the list brings up to date.
    textures: std::collections::HashSet<usize>,
    /// Bottom-of-pipe writes, done once the list has run: address, what,
    /// bytes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
    /// Query results the list resolved into a read-back buffer, written to
    /// the title's memory once the list has run: the buffer, then each
    /// (destination, offset in the buffer, bytes).
    resolves: Vec<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, Vec<Target>)>,
    /// Whether a step zeroes the indirect-work budget.
    budget_zeroed: bool,
}

/// The title writes a breadcrumb through a null pointer
/// (`mov dword ptr [0], 0x4d8bd421`) after its watchdog fires: the console
/// keeps a null page. The PC keeps none, and no allocator places memory at
/// zero, so the write faulted and killed the run. Reserves a low page and
/// rewrites each such instruction's absolute address to it.
///
/// Call before the title runs; returns how many instructions were pointed
/// elsewhere (0 when the page or the image could not be had).
pub fn redirect_null_write(image: usize, size: usize) -> usize {
    // SAFETY: a plain low reservation and a read/write of the mapped image.
    unsafe {
        use windows_sys::Win32::System::Memory::{
            PAGE_READWRITE, MEM_RESERVE, MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualAlloc,
            VirtualProtect, VirtualQuery, MEM_COMMIT as _,
        };
        // A whole 64 KiB: some breadcrumbs write small offsets like `[4]`.
        let page = VirtualAlloc(
            0x1_0000 as *const core::ffi::c_void,
            0x1_0000,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        );
        let at = page as usize;
        if at == 0 || at > 0x4000_0000 {
            return 0;
        }
        // `mov dword ptr ds:0, imm32`: opcode, SIB, then the absolute address.
        const OPCODE: [u8; 3] = [0xC7, 0x04, 0x25];
        let base = image as *const u8;
        let end = base.add(size);
        let mut patched = 0usize;
        let mut cursor = base;
        let mut old = 0u32;
        while cursor < end {
            let mut info = MEMORY_BASIC_INFORMATION::default();
            let got = VirtualQuery(
                cursor.cast(),
                &mut info,
                core::mem::size_of_val(&info),
            );
            if got == 0 {
                break;
            }
            let region = info.RegionSize;
            let readable = info.State == MEM_COMMIT
                && info.Protect & 0x01 == 0
                && info.Protect & 0x100 == 0;
            if readable {
                let bytes = core::slice::from_raw_parts(cursor, region);
                let mut i = 0;
                while i + OPCODE.len() <= bytes.len() {
                    if bytes[i..i + OPCODE.len()] == OPCODE {
                        let here = cursor.add(i + 3);
                        let was = u32::from_le_bytes([
                            *bytes.get(i + 3).unwrap_or(&0),
                            *bytes.get(i + 4).unwrap_or(&0),
                            *bytes.get(i + 5).unwrap_or(&0),
                            *bytes.get(i + 6).unwrap_or(&0),
                        ]);
                        if was < 0x1_0000 {
                            let mut back = 0u32;
                            let page = (here as usize & !0xFFF) as *const core::ffi::c_void;
                            // Four bytes may straddle two pages.
                            let span =
                                if (here as usize & 0xFFF) > 0xFFC { 0x2_000 } else { 0x1_000 };
                            if VirtualProtect(page, span, 0x40, &mut old) != 0 {
                                (here as *mut u8).copy_from_nonoverlapping(
                                    ((at as u32).wrapping_add(was)).to_le_bytes().as_ptr(),
                                    4,
                                );
                                VirtualProtect(page, span, old, &mut back);
                                patched += 1;
                            }
                            i += OPCODE.len();
                            continue;
                        }
                    }
                    i += 1;
                }
            }
            cursor = cursor.add(region);
        }
        if patched > 0 {
            use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
            FlushInstructionCache(-1isize as *mut core::ffi::c_void, base.cast(), size);
        }
        patched
    }
}

impl Host {
    /// Whether the host runs mesh shaders at shader model 6.6 (translated
    /// mesh shaders need both); logged once.
    pub(crate) fn mesh_shaders(&self) -> bool {
        static MESH: OnceLock<bool> = OnceLock::new();
        *MESH.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
                HighestShaderModel: D3D_SHADER_MODEL_6_6,
            };
            // SAFETY: each query writes its own structure of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS7,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
                    && self
                        .device
                        .CheckFeatureSupport(
                            D3D12_FEATURE_SHADER_MODEL,
                            (&raw mut model).cast(),
                            size_of_val(&model) as u32,
                        )
                        .is_ok()
            };
            let mesh = ok
                && options.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED
                && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
            tracing::info!(mesh, "host mesh shader support");
            mesh
        })
    }

    /// The wave sizes the host runs (D3D12 options 1), which translated
    /// compute shaders that declare the console's wave size must fit;
    /// logged once. Unknown (the query fails): any.
    pub(crate) fn target(&self) -> victory_shader::emit::Target {
        static TARGET: OnceLock<victory_shader::emit::Target> = OnceLock::new();
        *TARGET.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
            // SAFETY: the query writes the structure of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS1,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let target = if ok && options.WaveOps.as_bool() && options.WaveLaneCountMin > 0 {
                victory_shader::emit::Target {
                    lanes_min: options.WaveLaneCountMin,
                    lanes_max: options.WaveLaneCountMax,
                }
            } else {
                victory_shader::emit::Target::ANY
            };
            tracing::info!(
                lanes_min = target.lanes_min,
                lanes_max = target.lanes_max,
                "host wave sizes"
            );
            if !target.runs(64) {
                tracing::warn!(
                    "the host has no 64-lane waves: console wave64 compute programs that read                      other lanes do not translate, and their dispatches are dropped"
                );
            }
            target
        })
    }

    /// A recycled host list (reset and open), or a new one when the pool is
    /// empty.
    pub(crate) fn acquire_list(&self) -> windows::core::Result<HostList> {
        let pooled = self
            .free_lists
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop();
        if let Some(list) = pooled {
            #[cfg(test)]
            self.reused_lists.fetch_add(1, Ordering::Relaxed);
            list.reset();
            return Ok(list);
        }
        self.new_list()
    }

    #[cfg(test)]
    pub(crate) fn reused_lists(&self) -> u64 {
        self.reused_lists.load(Ordering::Relaxed)
    }

    /// Returns a finished, unreferenced host list to the pool up to
    /// [`LIST_POOL_CAP`], releasing any kept upload blocks and dynamic slots
    /// immediately.
    pub(crate) fn recycle_list(&self, list: HostList) {
        list.release_kept();
        let mut pool = self.free_lists.lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() < LIST_POOL_CAP {
            pool.push(list);
        }
    }

    /// A new list, open for recording.
    pub(crate) fn new_list(&self) -> windows::core::Result<HostList> {
        // SAFETY: plain object creation.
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
            name(&list, || "host command list".into());
            let prelude_allocator: ID3D12CommandAllocator = self
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let prelude: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &prelude_allocator,
                None,
            )?;
            name(&prelude, || "host prelude command list".into());
            prelude.Close()?;
            Ok(HostList {
                allocator,
                list,
                deferred: Mutex::default(),
                scratch: Mutex::default(),
                indirect: Mutex::default(),
                states: Mutex::default(),
                buffer_states: Mutex::default(),
                prelude: (prelude_allocator, prelude),
                kept_uploads: Mutex::default(),
                kept_dynamic: Mutex::default(),
                pipelines: Mutex::default(),
                budget: OnceLock::new(),
                rect_scratch: Mutex::default(),
                #[cfg(feature = "diagnostics")]
                notes: Mutex::default(),
                #[cfg(feature = "diagnostics")]
                stamps: OnceLock::new(),
            })
        }
    }

    /// Runs closed lists and waits for them.
    pub(crate) fn execute(&self, runs: &[&HostList]) {
        // One submission at a time from preparation to copy-back: snapshots
        // and the ranges shaders write are per host copy, not per submission.
        let mut submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let this_submission = STARTED.fetch_add(1, Ordering::AcqRel) + 1;
        crate::breadcrumb::clear();
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::Submissions, 1);
        let mut lists: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(2 * runs.len());
        // Where each run's lists start in `lists`.
        let mut firsts = Vec::with_capacity(runs.len());
        let mut woken = crate::fence::Woken::default();
        let back = {
            let mut batch = Batch::default();
            for list in runs {
                list.run_deferred(&mut batch, &mut woken);
                firsts.push(lists.len());
                if let Some(prelude) = list.prelude() {
                    lists.push(Some(prelude));
                }
                lists.push(list.list.cast().ok());
            }
            batch.flush();
            batch.copy_back
        };
        let prepared = std::time::Instant::now();
        // Slicing: each list (prelude + list) submitted on its own with fence sync.
        // This resets the Windows WDDM 2.0-second TDR watchdog between lists,
        // preventing DXGI_ERROR_DEVICE_RESET / HUNG on large submissions.
        let groups: Vec<&[Option<ID3D12CommandList>]> = firsts
            .iter()
            .zip(firsts.iter().skip(1).chain([&lists.len()]))
            .map(|(&a, &b)| &lists[a..b])
            .collect();
        for (i, group) in groups.iter().enumerate() {
            *submitted += 1;
            let mut ended = Waited::Done;
            let list_started = std::time::Instant::now();
            // SAFETY: closed lists; the fence and event are ours.
            unsafe {
                self.queue.ExecuteCommandLists(group);
                let waited = self
                    .queue
                    .Signal(&self.fence, *submitted)
                    .and_then(|()| self.fence.SetEventOnCompletion(*submitted, self.event));
                match waited {
                    Ok(()) => {
                        ended = wait_for_submission(
                            || WaitForSingleObject(self.event, WAIT_SLICE_MS) != WAIT_TIMEOUT,
                            || self.device.GetDeviceRemovedReason().is_err(),
                            |secs| {
                                tracing::warn!(secs, lists = runs.len(), "host submission still on the GPU");
                            },
                        );
                    }
                    Err(e) => tracing::warn!(error = %e, "host submission not waited for"),
                }
            }
            match ended {
                Waited::Done => {}
                // Nothing more runs on a removed device; reported below.
                Waited::Removed => break,
                Waited::Stalled => fail(format_args!(
                    "host GPU has not finished a submission of {} lists in {STALL_SECS} s and reports \
                     no removal: the GPU has most likely faulted or hung (on Linux the kernel log \
                     names a fault){}",
                    runs.len(),
                    last_notes(runs)
                )),
            }
            #[cfg(feature = "diagnostics")]
            if list_started.elapsed() > std::time::Duration::from_millis(50) {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                let commands = runs[i].notes.lock().unwrap_or_else(|e| e.into_inner()).len();
                tracing::warn!(ms = list_started.elapsed().as_millis(), commands, "slow host list");
                for (ms, op) in runs[i].slowest(frequency, 6) {
                    tracing::warn!("slow list command, {ms:.1} ms: {op}");
                }
            }
            // SAFETY: a plain query - check device removal immediately after each list.
            if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                fail(format_args!(
                    "host GPU device removed during list {i} of {} (submission of {} lists){}{}",
                    groups.len(),
                    runs.len(),
                    self.removal_data(runs),
                    last_notes(runs)
                ));
            }
            let _ = (i, list_started);
        }
        let _ = &firsts;
        FINISHED.store(this_submission, Ordering::Release);
        bury(this_submission);
        let gpu = prepared.elapsed();
        SUBMISSION_US[0].fetch_add((prepared - started).as_micros() as u64, Ordering::Relaxed);
        SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
        // The host resets a device whose submission runs for about 2 s.
        if gpu > std::time::Duration::from_millis(250) {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            tracing::warn!(ms = gpu.as_millis(), lists = runs.len(), ?pipelines, "slow host submission");
        }
        // SAFETY: a plain query.
        if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            fail(format_args!(
                "host GPU device removed after a submission of {} lists{}{}",
                runs.len(),
                self.removal_data(runs),
                last_notes(runs)
            ));
        }
        // What shaders wrote goes back before the bottom-of-pipe writes,
        // which tell the title the GPU is done.
        let copying = std::time::Instant::now();
        if !back.is_empty() {
            let mut title = vec![0; crate::watch::PAGE];
            for (shadow, address, len) in &back {
                let written = shadow.copy_back(*address, *len, &mut title, &mut woken);
                COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            }
        }
        COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
        // Queues these writes release run their work once no lock is held:
        // it submits lists itself (this lock, the lists' `deferred`).
        for list in runs {
            // Query results first: a bottom-of-pipe write may name the same
            // memory (a buffer the title both resolves into and advances).
            for (readback, targets) in &list.deferred().resolves {
                let mut data = std::ptr::null_mut();
                let end = targets
                    .iter()
                    .map(|&(_, offset, bytes)| offset + bytes as u64)
                    .max()
                    .unwrap_or(0);
                let range = D3D12_RANGE {
                    Begin: 0,
                    End: end as usize,
                };
                // SAFETY: a read-back buffer the finished list resolved
                // into; `end` is inside it (the resolve checked the
                // title's own buffer, and the buffer was made that size).
                if unsafe { readback.Map(0, Some(&range), Some(&mut data)) }.is_err() {
                    continue;
                }
                for &(at, offset, bytes) in targets {
                    // SAFETY: reading a u64 at a checked offset of the
                    // mapped buffer, and writing into title memory.
                    unsafe {
                        let value =
                            std::ptr::read_unaligned(data.add(offset as usize).cast::<u64>());
                        if bytes == 4 {
                            (at as *mut u32).write_unaligned(value as u32);
                        } else {
                            (at as *mut u64).write_unaligned(value);
                        }
                    }
                }
                // SAFETY: the same buffer, unmapped once.
                unsafe { readback.Unmap(0, None) };
            }
            for &(at, what, bytes) in &list.deferred().writes {
                woken.add(what.write(at as *mut u8, bytes));
            }
        }
        self.log_messages();
        drop(submitted);
        woken.run();
    }

    /// With `VICTORY_D3D12_DRED`: the faulting address and the allocations
    /// it lies in (by the names we give them) or the title memory copy just
    /// below it; for each list that did not finish, the command it stopped
    /// at and what the draws and dispatches in flight there run (or, in
    /// lists that never started, the pipelines they bind).
    fn removal_data(&self, runs: &[&HostList]) -> String {
        let Ok(dred) = self.device.cast::<ID3D12DeviceRemovedExtendedData1>() else {
            return String::new();
        };
        let mut text = String::new();
        let mut fault_va = None;
        // SAFETY: the outputs are the runtime's, valid while the device
        // lives; nodes are walked as linked, histories have their counts.
        unsafe {
            if let Ok(fault) = dred.GetPageFaultAllocationOutput1()
                && fault.PageFaultVA != 0
            {
                let va = fault.PageFaultVA;
                fault_va = Some(va);
                text.push_str(&format!("; page fault at {va:#x}"));
                for (what, head) in [
                    ("inside", fault.pHeadExistingAllocationNode),
                    ("inside freed", fault.pHeadRecentFreedAllocationNode),
                ] {
                    let mut names = Vec::new();
                    let mut node = head;
                    while let Some(n) = node.as_ref()
                        && names.len() < 8
                    {
                        let name = if n.ObjectNameW.is_null() {
                            "unnamed".to_owned()
                        } else {
                            n.ObjectNameW.to_string().unwrap_or_default()
                        };
                        names.push(format!("{name} (type {})", n.AllocationType.0));
                        node = n.pNext;
                    }
                    if !names.is_empty() {
                        text.push_str(&format!("; {what} {names:?}"));
                    }
                }
                text.push_str(&crate::shadow::near(va));
                text.push_str(&crate::descriptor::host::near_heaps(va));
            }
            // The plain output: the extended one (with marker texts) came
            // back without stopped lists on this host.
            let crumbs = match dred.GetAutoBreadcrumbsOutput() {
                Ok(crumbs) => crumbs,
                Err(e) => {
                    text.push_str(&format!("; no breadcrumbs ({e})"));
                    return text;
                }
            };
            // Every list's progress (done/count), in the runtime's order.
            let mut progress = Vec::new();
            let mut node = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = node.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                let ours = p.pCommandList.as_ref().map(|l| l.as_raw());
                let index = runs.iter().position(|r| {
                    Some(r.list.as_raw()) == ours || Some(r.prelude.1.as_raw()) == ours
                });
                progress.push(format!("{done}/{} {index:?}", p.BreadcrumbCount));
                node = p.pNext;
            }
            text.push_str(&format!("; breadcrumbs (done/count, list) {progress:?}"));
            let mut plain = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = plain.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                if done < p.BreadcrumbCount && !p.pCommandHistory.is_null() {
                    let history =
                        std::slice::from_raw_parts(p.pCommandHistory, p.BreadcrumbCount as usize);
                    text.push_str(&format!(
                        "; a list stopped at command {done} of {} (op {})",
                        p.BreadcrumbCount, history[done as usize].0
                    ));
                    let list = p.pCommandList.as_ref().map(|l| l.as_raw());
                    let run = runs.iter().find(|r| {
                        Some(r.list.as_raw()) == list || Some(r.prelude.1.as_raw()) == list
                    });
                    // The k-th marker command is the k-th note.
                    #[cfg(feature = "diagnostics")]
                    let markers: Vec<(u32, String)> = run.map_or_else(Vec::new, |r| {
                        let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
                        history
                            .iter()
                            .enumerate()
                            .filter(|(_, op)| **op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
                            .zip(notes.iter())
                            .map(|((at, _), (note, range))| {
                                let place = fault_va.zip(*range).map(|(va, r)| fault_in(va, r));
                                (at as u32, format!("{note}{}", place.unwrap_or_default()))
                            })
                            .collect()
                    });
                    #[cfg(not(feature = "diagnostics"))]
                    let markers: Vec<(u32, String)> = Vec::new();
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = fault_va;
                    if done > 0 {
                        text.push_str(&in_flight(history, &markers, done as usize));
                    } else if let Some(r) = run {
                        let pipelines = r.pipelines.lock().unwrap_or_else(|e| e.into_inner());
                        text.push_str(&format!(", its pipelines {pipelines:?}"));
                    }
                }
                plain = p.pNext;
            }
        }
        text
    }

    /// Moves the debug layer's messages into our log; returns the first
    /// error among them.
    pub(crate) fn log_messages(&self) -> Option<String> {
        let Some(queue) = &self.messages else {
            return None;
        };
        let mut first_error = None;
        // SAFETY: each message is read into a buffer of the size the queue
        // reports, then the queue is emptied.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut size = 0;
                if queue.GetMessage(i, None, &mut size).is_err() || size == 0 {
                    continue;
                }
                let mut buffer = vec![0u64; size.div_ceil(8)];
                let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(message), &mut size).is_ok() {
                    let m = &*message;
                    let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
                    let text = String::from_utf8_lossy(text);
                    let text = text.trim_end_matches('\0');
                    tracing::warn!(id = m.ID.0, severity = m.Severity.0, "D3D12: {text}");
                    if m.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 && first_error.is_none() {
                        first_error = Some(text.to_owned());
                    }
                }
            }
            queue.ClearStoredMessages();
        }
        first_error
    }

    /// A host render target view, valid until it is recorded.
    pub(crate) fn rtv(
        &self,
        resource: Option<&ID3D12Resource>,
        desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_rtv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        // SAFETY: a slot of our heap and a live resource or a typed null view.
        unsafe {
            let mut handle = self.rtvs.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (slot * self.rtv_size) as usize;
            self.device
                .CreateRenderTargetView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }

    /// A null render target view, for a slot the title binds a texture the
    /// host cannot render to (its copy was made without that use): draws
    /// write nothing there, and the other targets keep their slots.
    pub(crate) fn null_rtv(&self) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_rtv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        let desc = D3D12_RENDER_TARGET_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            let mut handle = self.rtvs.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (slot * self.rtv_size) as usize;
            self.device.CreateRenderTargetView(None, Some(&desc), handle);
            handle
        }
    }

    /// A host depth view of `resource`, valid until it is recorded.
    pub(crate) fn dsv(
        &self,
        resource: &ID3D12Resource,
        desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_dsv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        // SAFETY: a slot of our heap and a live resource.
        unsafe {
            let mut handle = self.dsvs.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (slot * self.dsv_size) as usize;
            self.device
                .CreateDepthStencilView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }
}

impl HostList {
    /// Keeps `blocks` (memory handed out for the recording) until the list
    /// finishes executing and is recycled or dropped.
    pub(crate) fn keep_uploads(&self, blocks: Vec<Vec<u8>>) {
        if !blocks.is_empty() {
            self.kept_uploads
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .extend(blocks);
        }
    }

    /// Keeps dynamic descriptor slots alive until this host list finishes
    /// executing and is recycled or dropped.
    pub(crate) fn keep_dynamic(&self, slots: Vec<(usize, u32, u32)>) {
        if !slots.is_empty() {
            self.kept_dynamic
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .extend(slots);
        }
    }

    /// Frees kept upload blocks and returns kept dynamic descriptor slots.
    fn release_kept(&self) {
        self.kept_uploads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        let dynamic =
            std::mem::take(&mut *self.kept_dynamic.lock().unwrap_or_else(|e| e.into_inner()));
        for (heap, first, n) in dynamic {
            crate::descriptor::release_dynamic(heap, first, n);
        }
    }

    /// The timestamp heap and its read-back buffer (diagnostics, timing on).
    #[cfg(feature = "diagnostics")]
    fn stamps(&self) -> Option<&(ID3D12QueryHeap, ID3D12Resource)> {
        if !timing() {
            return None;
        }
        self.stamps
            .get_or_init(|| {
                let device = &host()?.device;
                let mut heap: Option<ID3D12QueryHeap> = None;
                let mut back: Option<ID3D12Resource> = None;
                let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(STAMPS) * 8,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                // SAFETY: plain object creation.
                unsafe {
                    device
                        .CreateQueryHeap(
                            &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: STAMPS, NodeMask: 0 },
                            &mut heap,
                        )
                        .ok()?;
                    device
                        .CreateCommittedResource(
                            &readback,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut back,
                        )
                        .ok()?;
                }
                Some((heap?, back?))
            })
            .as_ref()
    }

    /// The noted commands that took longest on the GPU, longest first, as
    /// (milliseconds, text) (diagnostics, timing on, after the list ran).
    #[cfg(feature = "diagnostics")]
    fn slowest(&self, frequency: u64, n: usize) -> Vec<(f64, String)> {
        let notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        let (Some((_, back)), count) = (self.stamps(), notes.len().min(STAMPS as usize - 1)) else {
            return Vec::new();
        };
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: (count + 1) * 8 };
        // SAFETY: a read-back buffer the finished list resolved into.
        let stamps: Vec<u64> = unsafe {
            if back.Map(0, Some(&range), Some(&mut data)).is_err() {
                return Vec::new();
            }
            let s = std::slice::from_raw_parts(data.cast::<u64>(), count + 1).to_vec();
            back.Unmap(0, None);
            s
        };
        let mut times: Vec<(f64, String)> = (0..count)
            .map(|i| {
                let ticks = stamps[i + 1].saturating_sub(stamps[i]);
                (ticks as f64 * 1e3 / frequency.max(1) as f64, notes[i].0.chars().take(300).collect())
            })
            .collect();
        times.sort_by(|a, b| b.0.total_cmp(&a.0));
        times.truncate(n);
        times
    }

    pub(crate) fn close(&self) {
        // The submission prelude and presentation use one state per texture.
        let mut barriers = Vec::new();
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        for state in states.values_mut() {
            state.unify(|texture, mip, before, after| {
                barriers.push(transition_subresource(
                    texture,
                    mip,
                    D3D12_RESOURCE_STATES(before as i32),
                    D3D12_RESOURCE_STATES(after as i32),
                ));
            });
        }
        drop(states);
        if !barriers.is_empty() {
            // SAFETY: an open list and resources held by the tracker.
            unsafe { self.list.ResourceBarrier(&barriers) };
        }
        #[cfg(feature = "diagnostics")]
        if let Some((heap, back)) = self.stamps() {
            let count = (self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32).min(STAMPS - 1);
            // SAFETY: an open list, our heap and read-back buffer.
            unsafe {
                self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, count);
                self.list.ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, back, 0);
            }
        }
        // SAFETY: our list.
        if let Err(e) = unsafe { self.list.Close() } {
            fail(format_args!(
                "a host command list did not close ({e}): a command recorded into it was invalid"
            ));
        }
    }

    /// Only after the list's last submission finished (every one is waited
    /// for).
    pub(crate) fn reset(&self) {
        self.release_kept();
        *self.deferred() = Deferred::default();
        self.states.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.buffer_states.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clear();
        #[cfg(feature = "diagnostics")]
        self.notes.lock().unwrap_or_else(|e| e.into_inner()).clear();
        {
            let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            (scratch.current, scratch.used) = (0, 0);
        }
        {
            let mut indirect = self.indirect.lock().unwrap_or_else(|e| e.into_inner());
            (indirect.current, indirect.used) = (0, 0);
            let mut rect = self.rect_scratch.lock().unwrap_or_else(|e| e.into_inner());
            (rect.counter_chunk, rect.counter_used) = (0, 0);
        }
        // SAFETY: the list is not executing.
        let reset = unsafe {
            self.allocator
                .Reset()
                .and_then(|()| self.list.Reset(&self.allocator, None))
        };
        if let Err(e) = reset {
            fail(format_args!("a host command list did not reset ({e})"));
        }
    }

    /// Records the state changes required by a texture use. The first use
    /// sets the uniform state chosen by the submission prelude.
    pub(crate) fn transition(
        &self,
        resource: crate::object::This,
        wanted: u32,
        mips: Option<std::ops::Range<u32>>,
        mut record: impl FnMut(&ID3D12Resource, u32, u32, u32),
    ) {
        let Some(copy) = crate::resource::host_copy(resource) else {
            return;
        };
        let wanted = legal_state(&copy.texture, wanted);
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let state = states
            .entry(std::sync::Arc::as_ptr(&copy) as usize)
            .or_insert_with(|| TrackedTexture {
                first: wanted,
                last: wanted,
                copy,
                mips: Default::default(),
            });
        if let Some(mips) = mips {
            for mip in mips {
                let before = if wanted == state.last {
                    state.mips.remove(&mip)
                } else {
                    state.mips.insert(mip, wanted)
                }
                .unwrap_or(state.last);
                if before != wanted {
                    record(&state.copy.texture, mip, before, wanted);
                }
            }
        } else {
            state.unify(&mut record);
            let before = std::mem::replace(&mut state.last, wanted);
            if before != wanted {
                record(
                    &state.copy.texture,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    before,
                    wanted,
                );
            }
        }
    }

    /// Transitions a title buffer's host copy to `wanted` resource state in this list.
    pub(crate) fn transition_buffer(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        wanted: u32,
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const BUFFER_GENERIC_READ: u32 = 0x1 | 0x2 | 0x40 | 0x80 | 0x200 | 0x800; // 0xAC3
        let target = if wanted == UNORDERED_ACCESS {
            UNORDERED_ACCESS
        } else {
            BUFFER_GENERIC_READ
        };

        let mut states = self.buffer_states.lock().unwrap_or_else(|e| e.into_inner());
        match states.entry(std::sync::Arc::as_ptr(shadow) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((target, target, shadow.clone()));
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, target);
                if before != target {
                    let barrier = transition(
                        &shadow.buffer,
                        D3D12_RESOURCE_STATES(before as i32),
                        D3D12_RESOURCE_STATES(target as i32),
                    );
                    // SAFETY: an open command list; shadow.buffer is live.
                    unsafe {
                        self.list.ResourceBarrier(&[barrier]);
                    }
                } else if target == UNORDERED_ACCESS {
                    let barrier = uav_barrier(Some(&shadow.buffer));
                    unsafe {
                        self.list.ResourceBarrier(&[barrier]);
                    }
                }
            }
        }
    }

    /// The current state established by this list. A texture the list has
    /// never used can arrive in a different state at submission.
    pub(crate) fn tracked_texture_state(
        &self,
        copy: &std::sync::Arc<crate::resource::HostTexture>,
    ) -> Option<u32> {
        self.states
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(std::sync::Arc::as_ptr(copy) as usize))
            .map(|t| t.last)
    }

    /// At submission: the list that moves each texture this list uses from
    /// its real state to the one the list starts with; the textures' real
    /// states become those the list ends with.
    fn prelude(&self) -> Option<ID3D12CommandList> {
        let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let mut barriers: Vec<D3D12_RESOURCE_BARRIER> = states
            .values()
            .filter_map(|state| {
                let real = state.copy.state.swap(state.last, Ordering::Relaxed);
                (real != state.first).then(|| {
                    transition(
                        &state.copy.texture,
                        D3D12_RESOURCE_STATES(real as i32),
                        D3D12_RESOURCE_STATES(state.first as i32),
                    )
                })
            })
            .collect();
        let buffer_states = self.buffer_states.lock().unwrap_or_else(|e| e.into_inner());
        let buffer_barriers = buffer_states
            .values()
            .filter_map(|(first, last, shadow)| {
                let real = shadow.state.swap(*last, Ordering::Relaxed);
                (real != *first).then(|| {
                    transition(
                        &shadow.buffer,
                        D3D12_RESOURCE_STATES(real as i32),
                        D3D12_RESOURCE_STATES(*first as i32),
                    )
                })
            });
        barriers.extend(buffer_barriers);
        if barriers.is_empty() {
            return None;
        }
        let (allocator, list) = &self.prelude;
        // SAFETY: the prelude is not executing (every submission is waited
        // for); the textures are live.
        let recorded = unsafe {
            allocator.Reset().and_then(|()| {
                list.Reset(allocator, None)?;
                list.ResourceBarrier(&barriers);
                list.Close()
            })
        };
        if let Err(e) = recorded {
            fail(format_args!("a host state prelude did not record ({e})"));
        }
        list.cast().ok()
    }

    /// Notes what the command about to be recorded does, as a marker
    /// command whose text the list keeps (diagnostics, with device-removed
    /// data on): the report pairs the breadcrumbs' marker commands with the
    /// texts in order and names the commands a fault stopped among.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_op(&self, what: impl FnOnce() -> String) {
        self.note(what, None);
    }

    /// As [`HostList::note_op`], for a copy that reads the host GPU range
    /// `(address, bytes)`: the report places the faulting address in it.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_read(&self, what: impl FnOnce() -> String, range: (u64, u64)) {
        self.note(what, Some(range));
    }

    #[cfg(feature = "diagnostics")]
    fn note(&self, what: impl FnOnce() -> String, range: Option<(u64, u64)>) {
        if dred_on() {
            let at = self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32;
            if let Some((heap, _)) = self.stamps() && at < STAMPS - 1 {
                // SAFETY: an open list and our query heap.
                unsafe { self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
            }
            let what = what();
            let text: Vec<u16> = what.encode_utf16().chain([0]).collect();
            const UNICODE: u32 = 0;
            // SAFETY: an open list; the marker is copied when recorded.
            unsafe {
                self.list.SetMarker(UNICODE, Some(text.as_ptr().cast()), 2 * text.len() as u32)
            };
            self.notes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((what, range));
        }
    }

    /// Notes a pipeline the list binds.
    pub(crate) fn used_pipeline(&self, name: &str) {
        let mut pipelines = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        if !pipelines.contains(name) {
            pipelines.insert(name.to_owned());
        }
    }

    fn deferred(&self) -> std::sync::MutexGuard<'_, Deferred> {
        self.deferred.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Copies `len` bytes from `src` to `dst` when the list is submitted.
    pub(crate) fn defer_copy(&self, dst: *mut u8, src: *const u8, len: usize) {
        let mut deferred = self.deferred();
        deferred
            .copies
            .push(Step::Copy(dst as usize, src as usize, len));
        deferred.refreshed.clear();
    }

    /// Copies `len` bytes of title memory at `src` into the list's upload
    /// memory at `dst` when the list is submitted.
    pub(crate) fn defer_fill(&self, dst: *mut u8, src: *const u8, len: usize) {
        self.defer_fill_padded(dst, src, len, len);
    }

    /// Copies `len` bytes of title memory at `src` into the list's upload
    /// memory at `dst` when the list is submitted, and zeroes any trailing
    /// padding bytes up to `padded`.
    pub(crate) fn defer_fill_padded(
        &self,
        dst: *mut u8,
        src: *const u8,
        len: usize,
        padded: usize,
    ) {
        self.deferred().copies.push(Step::Fill {
            dst: dst as usize,
            src: src as usize,
            len,
            padded: padded.max(len),
        });
    }

    /// Brings `[address, address + len)` of a buffer's host copy up to date
    /// when the list is submitted (once per range until a title copy
    /// intervenes), keeping the copy alive until the list is reset.
    pub(crate) fn defer_refresh(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        if deferred.refreshed.insert(key) {
            deferred
                .copies
                .push(Step::Refresh(shadow.clone(), address, len));
        }
    }

    /// Shaders of the list write `[address, address + len)` of a buffer's
    /// host copy: copied back into title memory once the list has run.
    pub(crate) fn defer_gpu_write(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        self.deferred()
            .copies
            .push(Step::GpuWrite(shadow.clone(), address, len));
    }

    /// Whether this list has already recorded a GPU write into `shadow`.
    pub(crate) fn has_gpu_write(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>) -> bool {
        self.deferred().copies.iter().any(|step| {
            matches!(step, Step::GpuWrite(other, _, size) if *size > 0 && std::sync::Arc::ptr_eq(shadow, other))
        })
    }

    /// The host copy when every byte in `ranges` has its latest contents
    /// written on the GPU into the same [`crate::shadow::Shadow`], with no
    /// intervening CPU write. Deferred CPU writes keep their upload snapshots.
    pub(crate) fn written_shadow(
        &self,
        ranges: impl IntoIterator<Item = std::ops::Range<usize>>,
    ) -> Option<std::sync::Arc<crate::shadow::Shadow>> {
        let mut uncovered: Vec<(usize, usize)> = ranges
            .into_iter()
            .filter(|r| r.start < r.end)
            .map(|r| (r.start, r.end))
            .collect();
        if uncovered.is_empty() {
            return None;
        }
        let deferred = self.deferred();
        let mut chosen: Option<&std::sync::Arc<crate::shadow::Shadow>> = None;
        for step in deferred.copies.iter().rev() {
            match step {
                Step::GpuWrite(shadow, at, size) if *size > 0 => {
                    let (w0, w1) = (*at, at.saturating_add(*size));
                    if !uncovered.iter().any(|&(a, b)| w0 < b && a < w1) {
                        continue;
                    }
                    match chosen {
                        Some(prev) if !std::sync::Arc::ptr_eq(prev, shadow) => return None,
                        None => chosen = Some(shadow),
                        Some(_) => {}
                    }
                    let mut next = Vec::with_capacity(uncovered.len() + 1);
                    for (a, b) in uncovered {
                        if w1 <= a || b <= w0 {
                            next.push((a, b));
                        } else {
                            if a < w0 {
                                next.push((a, w0));
                            }
                            if w1 < b {
                                next.push((w1, b));
                            }
                        }
                    }
                    uncovered = next;
                    if uncovered.is_empty() {
                        return Some(shadow.clone());
                    }
                }
                Step::Copy(dst, _, size) if *size > 0 => {
                    let (c0, c1) = (*dst, dst.saturating_add(*size));
                    if uncovered.iter().any(|&(a, b)| c0 < b && a < c1) {
                        return None;
                    }
                }
                // Deferred CPU work writes its title range (address, bytes).
                Step::Run(dst, size, _) => {
                    let (c0, c1) = (*dst, dst.saturating_add(*size));
                    if uncovered.iter().any(|&(a, b)| c0 < b && a < c1) {
                        return None;
                    }
                }
                _ => {}
            }
        }
        None
    }

    /// Stores `what` (`bytes` of it) at `dst` once the list has run.
    pub(crate) fn defer_write(&self, dst: *mut u8, what: crate::queue::Written, bytes: usize) {
        self.deferred().writes.push((dst as usize, what, bytes));
    }

    /// Records that the list resolved query results into `readback`, and
    /// that each (destination, offset, bytes) of `targets` is written from
    /// it once the list has run. The buffer is kept until the list is
    /// reset, because its contents are only valid after the wait.
    pub(crate) fn defer_resolve(
        &self,
        readback: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        targets: Vec<Target>,
    ) {
        self.deferred().resolves.push((readback, targets));
    }

    /// A mapped upload buffer of `size` bytes, alive until the list is
    /// reset.
    ///
    /// shortcut: one buffer per copy; pool them once uploads are frequent.
    pub(crate) fn upload(&self, host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let (buffer, data) = host.upload_buffer(size)?;
        name(&buffer, || format!("list upload {size:#x}"));
        self.deferred().uploads.push(buffer.clone());
        Some((buffer, data))
    }

    /// `len` bytes of upload memory (256-byte aligned) until the list is
    /// reset: the host GPU address and the CPU pointer.
    pub(crate) fn scratch(&self, len: u64) -> Option<(u64, *mut u8)> {
        let (_, at, gpu, data) = self.scratch_in(len.max(1).next_multiple_of(256), 256)?;
        Some((gpu + at, data))
    }

    /// `len` bytes of upload memory aligned to `align` until the list is
    /// reset: the host resource, byte offset within it, and CPU pointer.
    pub(crate) fn scratch_aligned(
        &self,
        len: u64,
        align: u64,
    ) -> Option<(ID3D12Resource, u64, *mut u8)> {
        let (buf, at, _, data) = self.scratch_in(len.max(1), align.max(1))?;
        Some((buf, at, data))
    }

    fn scratch_in(&self, len: u64, align: u64) -> Option<(ID3D12Resource, u64, u64, *mut u8)> {
        let host = host()?;
        let mut s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        if len > SCRATCH_CHUNK {
            let (buffer, data) = host.upload_buffer(len)?;
            name(&buffer, || format!("list scratch {len:#x}"));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            self.deferred().uploads.push(buffer.clone());
            return Some((buffer, 0, gpu, data));
        }
        let at = s.used.next_multiple_of(align);
        if at + len > SCRATCH_CHUNK && s.current < s.chunks.len() {
            (s.current, s.used) = (s.current + 1, 0);
        }
        if s.current == s.chunks.len() {
            let (buffer, data) = host.upload_buffer(SCRATCH_CHUNK)?;
            name(&buffer, || "list scratch".into());
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            s.chunks.push((buffer, data as usize, gpu));
            s.used = 0;
        }
        let buffer = s.chunks[s.current].0.clone();
        let (_, data, gpu) = s.chunks[s.current];
        let at = s.used.next_multiple_of(align);
        s.used = at + len;
        Some((buffer, at, gpu, (data + at as usize) as *mut u8))
    }

    /// Records a copy of `len` bytes at `offset` in `source` (a buffer in a
    /// state copies may read) into list-owned memory, left as indirect
    /// arguments: the buffer and offset `ExecuteIndirect` reads them at.
    ///
    /// The console reads indirect arguments from memory its shaders also
    /// write; a host buffer cannot be in the indirect-argument and
    /// unordered-access states at once, and a title buffer holding the
    /// arguments of a draw whose shaders write the same buffer (one large
    /// pool) would be read as arguments in the wrong state (the debug layer
    /// reports it; NVIDIA may read garbage or hang). A copy taken right
    /// after the clamp leaves the title buffer to the draw's own shaders.
    pub(crate) fn indirect_copy(
        &self,
        source: &ID3D12Resource,
        offset: u64,
        len: u64,
    ) -> Option<(ID3D12Resource, u64)> {
        let host = host()?;
        let len = len.max(4).next_multiple_of(16);
        if len > INDIRECT_CHUNK {
            return None;
        }
        let mut a = self.indirect.lock().unwrap_or_else(|e| e.into_inner());
        if a.used + len > INDIRECT_CHUNK {
            (a.current, a.used) = (a.current + 1, 0);
        }
        if a.current == a.chunks.len() {
            let (buffer, _) = host.shared_buffer(INDIRECT_CHUNK)?;
            name(&buffer, || "list indirect arguments".into());
            a.chunks.push((buffer, D3D12_RESOURCE_STATE_COMMON));
        }
        let at = a.used;
        a.used += len;
        let i = a.current;
        let (buffer, state) = a.chunks[i].clone();
        // SAFETY: an open list; live buffers; `at + len` lies in the chunk.
        unsafe {
            if state != D3D12_RESOURCE_STATE_COPY_DEST {
                self.list
                    .ResourceBarrier(&[transition(&buffer, state, D3D12_RESOURCE_STATE_COPY_DEST)]);
            }
            self.list.CopyBufferRegion(&buffer, at, source, offset, len.min(
                // SAFETY: a live buffer.
                source.GetDesc().Width.saturating_sub(offset),
            ));
            self.list.ResourceBarrier(&[transition(
                &buffer,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            )]);
        }
        a.chunks[i].1 = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
        Some((buffer, at))
    }

    /// The host address of the list's indirect-work budget, zeroed at each
    /// submission of the list from the first use after a reset on.
    pub(crate) fn budget(&self) -> Option<u64> {
        let (buffer, data) = self
            .budget
            .get_or_init(|| {
                let (b, d) = host()?.shared_buffer(256)?;
                Some((b, d as usize))
            })
            .as_ref()?;
        let mut deferred = self.deferred();
        if !deferred.budget_zeroed {
            deferred.budget_zeroed = true;
            let at = *data;
            // SAFETY: the list's own mapped word, written before it runs.
            deferred
                .copies
                .push(Step::Host(Box::new(move || unsafe { (at as *mut u32).write_volatile(0) })));
        }
        // SAFETY: a live buffer.
        Some(unsafe { buffer.GetGPUVirtualAddress() })
    }

    /// The list's GPU-writable scratch buffer for expanded indirect
    /// rectangle vertices (`capacity` bytes), created on first use.
    pub(crate) fn rect_vertices(&self, capacity: u64) -> Option<ID3D12Resource> {
        let mut rect = self.rect_scratch.lock().unwrap_or_else(|e| e.into_inner());
        if rect.vertices.is_none() {
            let buffer = host()?.default_buffer(capacity)?;
            name(&buffer, || format!("rect scratch {capacity:#x}"));
            rect.vertices = Some(buffer);
        }
        rect.vertices.clone()
    }

    /// A GPU-writable buffer of at least `bytes` for rewritten indirect
    /// draw arguments, kept alive until the list is reset.
    pub(crate) fn rect_args(&self, bytes: u64) -> Option<ID3D12Resource> {
        let want = bytes.max(RECT_ARGS_MIN).next_multiple_of(256);
        let mut rect = self.rect_scratch.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((buf, len)) = &rect.args
            && *len >= want
        {
            return Some(buf.clone());
        }
        let buffer = host()?.default_buffer(want)?;
        name(&buffer, || format!("rect args {want:#x}"));
        let old = rect.args.replace((buffer.clone(), want));
        drop(rect);
        if let Some((old, _)) = old {
            self.keep(&old);
        }
        Some(buffer)
    }

    /// The host GPU address of a 4-byte atomic counter for one indirect
    /// rectangle draw, zeroed at each submission before the list runs.
    pub(crate) fn rect_counter(&self) -> Option<u64> {
        let mut rect = self.rect_scratch.lock().unwrap_or_else(|e| e.into_inner());
        if rect.counter_used == RECT_COUNTER_CHUNK {
            rect.counter_chunk += 1;
            rect.counter_used = 0;
        }
        if rect.counter_chunk == rect.counters.len() {
            let bytes = u64::from(RECT_COUNTER_CHUNK) * 4;
            let (buffer, data) = host()?.shared_buffer(bytes)?;
            name(&buffer, || "rect counters".into());
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            rect.counters.push((buffer, data as usize, gpu));
            rect.counter_used = 0;
        }
        let (_, data, gpu) = rect.counters[rect.counter_chunk];
        let slot = rect.counter_used;
        rect.counter_used += 1;
        drop(rect);
        if slot == 0 {
            let bytes = RECT_COUNTER_CHUNK as usize * 4;
            // SAFETY: the list's own mapped chunk, zeroed before it runs.
            self.defer_host(move || unsafe {
                std::ptr::write_bytes(data as *mut u8, 0, bytes);
            });
        }
        Some(gpu + u64::from(slot) * 4)
    }

    /// Keeps `object` alive until the list is reset.
    pub(crate) fn keep(&self, object: &impl Interface) {
        if let Ok(object) = object.cast::<windows::core::IUnknown>() {
            self.deferred().kept.push(object);
        }
    }

    /// Whether this is the first time since the reset that the list asks
    /// about `key` (a texture to bring up to date).
    pub(crate) fn first_use(&self, key: usize) -> bool {
        self.deferred().textures.insert(key)
    }

    /// Runs `work` when the list is submitted, in order with its copies.
    /// `work` may write title memory (refreshes after it copy again).
    pub(crate) fn defer(&self, dst: usize, len: usize, work: impl Fn() + Send + 'static) {
        self.deferred()
            .copies
            .push(Step::Run(dst, len, Box::new(work)));
        self.deferred().refreshed.clear();
    }

    /// As [`HostList::defer`], for work that writes only host memory.
    pub(crate) fn defer_host(&self, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work)));
    }

    /// Brings a texture's staging buffer up to date when the list is
    /// submitted, keeping it alive until the list is reset.
    pub(crate) fn defer_texture(&self, staging: std::sync::Arc<crate::texture::Staging>) {
        self.deferred().copies.push(Step::Texture(staging));
    }

    /// Runs the list's submission-time steps; refreshes go into `batch`
    /// (the title's big buffers, a 174 MB one among them, are read by most
    /// lists of a submission, through many ranges).
    fn run_deferred(&self, batch: &mut Batch, woken: &mut crate::fence::Woken) {
        #[cfg(feature = "diagnostics")]
        use crate::copystat::{C, add};
        for step in &self.deferred().copies {
            let started = std::time::Instant::now();
            let copied = match step {
                &Step::Copy(dst, src, len) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Copies, 1);
                        add(C::CopyBytes, len as u64);
                    }
                    batch.title_written();
                    woken.add(crate::fence::write_and_collect(dst, len, || {
                        copy_mapped(dst as *mut u8, src as *const u8, len, true);
                    }));
                    len
                }
                &Step::Fill {
                    dst,
                    src,
                    len,
                    padded,
                } => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Copies, 1);
                        add(C::CopyBytes, len as u64);
                    }
                    copy_mapped(dst as *mut u8, src as *const u8, len, false);
                    if padded > len {
                        // SAFETY: `dst` is the list's mapped upload memory of
                        // at least `padded` bytes.
                        unsafe { (dst as *mut u8).add(len).write_bytes(0, padded - len) };
                    }
                    len
                }
                Step::Refresh(shadow, address, len) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Refreshes, 1);
                        add(C::RefreshBytes, *len as u64);
                    }
                    batch.add(shadow, *address, *len);
                    continue;
                }
                Step::Run(_, _, work) | Step::Host(work) => {
                    if let Step::Run(dst, len, _) = step {
                        batch.title_written();
                        woken.add(crate::fence::write_and_collect(*dst, *len, work));
                    } else {
                        // Host work may read buffer copies: their pending
                        // refreshes first (a GPU write no longer flushes them
                        // all, #1472).
                        batch.flush();
                        work();
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Runs, 1);
                        add(C::RunUs, started.elapsed().as_micros() as u64);
                    }
                    continue;
                }
                Step::GpuWrite(shadow, address, len) => {
                    batch.gpu_write(shadow, *address, *len);
                    continue;
                }
                Step::Texture(staging) => {
                    if batch.texture_due(staging) {
                        staging.refresh();
                    }
                    continue;
                }
            };
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
        }
    }
}

/// A submission's refreshes not done yet, per buffer copy, merged where
/// they share or touch a 64 KiB page: done before a step that writes title
/// memory or gives a range to shaders, and before the lists run. Ranges
/// pages apart stay apart: one range covering a big buffer's low and high
/// ends would have its untouched middle checked (and its stale pages
/// copied) too.
///
/// Also the textures brought up to date in the submission so far: most
/// lists of a world submission sample the same textures, and a texture in
/// physical-page memory is hashed whole each time it is checked. Checked
/// once, it is checked again only after a step that writes title memory.
#[derive(Default)]
struct Batch {
    /// Per copy, `[from, to)` ranges in the order they came.
    refreshes: Vec<(std::sync::Arc<crate::shadow::Shadow>, Ranges)>,
    /// Where each shadow sits in `refreshes`, by `Arc::as_ptr`. A world
    /// submission records tens of thousands of refreshes over a few hundred
    /// buffers; looking a buffer up by scanning the vector made that
    /// quadratic, and this is the hot path of a frame's preparation.
    refresh_index: std::collections::HashMap<usize, usize>,
    /// Staging buffers (by address) refreshed since the last title write.
    textures: std::collections::HashSet<usize>,
    /// Write ranges already declared in this submission (shadow identity, address, bytes).
    write_ranges: std::collections::HashSet<(usize, usize, usize)>,
    /// The same ranges, holding the shadows in first-declaration order for copy-back.
    copy_back: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
}

/// `[from, to)` ranges of title memory.
type Ranges = Vec<(usize, usize)>;

/// Sorts `[from, to)` ranges and merges those whose `page`-sized pages
/// overlap or touch; empty ranges go.
fn coalesce_ranges(ranges: &mut Ranges, page: usize) {
    ranges.retain(|&(from, to)| from < to);
    ranges.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for &(from, to) in ranges.iter() {
        match merged.last_mut() {
            Some((_, end)) if from / page <= end.div_ceil(page) => *end = (*end).max(to),
            _ => merged.push((from, to)),
        }
    }
    *ranges = merged;
}

impl Batch {
    fn add(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        if len == 0 {
            return;
        }
        let range = (address, address.saturating_add(len));
        // By pointer, not a scan over every buffer the submission touched
        // (#1556): 33-35 k refreshes a world frame.
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        if let Some(&at) = self.refresh_index.get(&key) {
            self.refreshes[at].1.push(range);
            return;
        }
        // The vector holds a clone of the shadow, so the allocation this key
        // names stays alive until the entry is drained; addresses are not
        // reused under it.
        self.refresh_index.insert(key, self.refreshes.len());
        self.refreshes.push((shadow.clone(), vec![range]));
    }

    /// Whether `staging` is still to be refreshed in this submission (and
    /// notes it refreshed).
    fn texture_due<T>(&mut self, staging: &std::sync::Arc<T>) -> bool {
        self.textures.insert(std::sync::Arc::as_ptr(staging) as *const () as usize)
    }

    fn gpu_write(
        &mut self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        // Even a repeated declaration comes after the preceding refreshes
        // of what it writes; other ranges and shadows stay queued (#1472).
        self.flush_overlapping(shadow, address, len);
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        if self.write_ranges.insert(key) {
            shadow.writing(address, len);
            self.copy_back.push((shadow.clone(), address, len));
        }
    }

    /// Before a step that writes title memory: pending refreshes are done
    /// first, and textures are checked again after it.
    fn title_written(&mut self) {
        self.flush();
        self.textures.clear();
    }

    /// Does the pending refreshes of `shadow` that overlap `address..address
    /// + len`; the rest stay queued and keep coalescing.
    fn flush_overlapping(
        &mut self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let end = address.saturating_add(len);
        for (queued, ranges) in &mut self.refreshes {
            if !std::sync::Arc::ptr_eq(queued, shadow) {
                continue;
            }
            coalesce_ranges(ranges, crate::watch::PAGE);
            let (now, later): (Ranges, Ranges) = std::mem::take(ranges)
                .into_iter()
                .partition(|&(from, to)| from < end && address < to);
            *ranges = later;
            for (from, to) in now {
                Self::flush_one(queued, from, to);
            }
        }
        self.refreshes.retain(|(_, ranges)| !ranges.is_empty());
        // Positions moved: index them again.
        self.refresh_index = self
            .refreshes
            .iter()
            .enumerate()
            .map(|(at, (queued, _))| (std::sync::Arc::as_ptr(queued) as usize, at))
            .collect();
    }

    fn flush_one(shadow: &crate::shadow::Shadow, from: usize, to: usize) {
        let started = std::time::Instant::now();
        let copied = shadow.update(from, to - from);
        let us = started.elapsed().as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::range(from, to - from, us, 0);
        PREPARING[0].fetch_add(us, Ordering::Relaxed);
        PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
    }

    fn flush(&mut self) {
        self.refresh_index.clear();
        for (shadow, mut ranges) in self.refreshes.drain(..) {
            coalesce_ranges(&mut ranges, crate::watch::PAGE);
            for (from, to) in ranges {
                Self::flush_one(&shadow, from, to);
            }
        }
    }
}

/// Copies title memory at submission. The ranges were checked against their
/// resources when recorded, but the title may since have unmapped pages of
/// them (tiled memory, page mappings), which read as zeros here; a title
/// destination (`title_dst`) that is not all mapped is left alone.
///
/// The source is read through the kernel (`ReadProcessMemory`), which
/// reports an unmapped page instead of faulting. Asking `VirtualQuery` first
/// cost about 2 ms per copy in the title's big pools (it walks the page
/// tables to the region's end), which made copies run at 100-200 MB/s.
pub(crate) fn copy_mapped(dst: *mut u8, src: *const u8, len: usize, title_dst: bool) {
    #[cfg(feature = "diagnostics")]
    match crate::copystat::mode() {
        1 => {
            // SAFETY: timing only: the caller vouches for the source.
            unsafe { std::ptr::copy(src, dst, len) };
            return;
        }
        2 => return,
        _ => {}
    }
    if len == 0 {
        return;
    }
    if title_dst {
        // The kernel writes the destination: it must not be guarded.
        crate::watch::writing(dst as usize, len);
    }
    #[cfg(feature = "diagnostics")]
    let moved = std::time::Instant::now();
    let whole = read(src, dst, len);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::MoveUs, moved.elapsed().as_micros() as u64);
    if whole {
        return;
    }
    // The kernel reports an unmapped destination as it does a source, so
    // `VirtualQuery` (which walks page tables to the region's end, ~1 ms a
    // copy in the title's pools, ~100 ms per world frame) is asked only
    // after a failure: a destination not all mapped is left alone.
    if title_dst && !crate::texture::committed(dst, len) {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::Fallbacks, 1);
    // Something is unmapped: page by page (64 KiB, then 4 KiB in a piece
    // that fails), zeros for what cannot be read.
    for_pieces(src as usize, len, 64 << 10, |at, n| {
        let to = dst.wrapping_add(at - src as usize);
        if !read(at as *const u8, to, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                let to = dst.wrapping_add(at - src as usize);
                if !read(at as *const u8, to, n) {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
                    if title_dst {
                        // A committed title page may be read-only, or may
                        // have been unmapped since the check above. Let the
                        // kernel check it again instead of faulting here.
                        const ZERO: [u8; 4096] = [0; 4096];
                        read(ZERO.as_ptr(), to, n);
                    } else {
                        // SAFETY: the host destination is mapped writable.
                        unsafe { to.write_bytes(0, n) };
                    }
                }
            });
        }
    });
}

/// Reads title memory at `src` into `dst`; false if a page of it is not
/// readable.
pub(crate) fn read_into(src: *const u8, dst: &mut [u8]) -> bool {
    read(src, dst.as_mut_ptr(), dst.len())
}

/// Copies `len` bytes from `src` to `dst` unless a source page is not
/// readable.
fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut done = 0;
    // SAFETY: the destination is mapped writable memory of `len` bytes; the
    // kernel checks the source.
    unsafe {
        ReadProcessMemory(GetCurrentProcess(), src.cast(), dst.cast(), len, &mut done) != 0
            && done == len
    }
}

/// `NtWriteVirtualMemory`, looked up once. `WriteProcessMemory` asks the
/// kernel about the destination's region first (to flush the instruction
/// cache of executable memory), which in the title's big pools walks page
/// tables for about 2 ms a call: the copy back after a world submission
/// spent over a second there. The system call itself writes the same bytes
/// and reports a page it cannot write the same way.
fn nt_write_virtual_memory() -> Option<NtWrite> {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    static CALL: std::sync::OnceLock<Option<NtWrite>> = std::sync::OnceLock::new();
    *CALL.get_or_init(|| {
        // SAFETY: ntdll is always loaded; the symbol has this signature.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            let f = GetProcAddress(ntdll, c"NtWriteVirtualMemory".as_ptr().cast())?;
            Some(std::mem::transmute::<unsafe extern "system" fn() -> isize, NtWrite>(f))
        }
    })
}

type NtWrite = unsafe extern "system" fn(
    process: isize,
    base: *mut core::ffi::c_void,
    buffer: *const core::ffi::c_void,
    len: usize,
    written: *mut usize,
) -> i32;

/// Copies host memory into title memory after a submission (what shaders
/// wrote), leaving pages that are not mapped alone.
pub(crate) fn write_mapped(dst: *mut u8, src: *const u8, len: usize) {
    use windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let nt = nt_write_virtual_memory();
    let write = |at: usize, n: usize| {
        let from = src.wrapping_add(at - dst as usize);
        let mut done = 0;
        // SAFETY: the source is our mapped host copy; the kernel checks the
        // destination.
        unsafe {
            match nt {
                // STATUS_SUCCESS only: a partial copy is a failure here too.
                Some(call) => {
                    call(GetCurrentProcess() as isize, at as _, from.cast(), n, &mut done) == 0
                }
                None => {
                    WriteProcessMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done)
                        != 0
                }
            }
        }
    };
    if len == 0 || write(dst as usize, len) {
        return;
    }
    for_pieces(dst as usize, len, 64 << 10, |at, n| {
        if !write(at, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                write(at, n);
            });
        }
    });
}

/// Calls `f` with the pieces of `[start, start + len)` cut at multiples of
/// `step`.
fn for_pieces(start: usize, len: usize, step: usize, mut f: impl FnMut(usize, usize)) {
    let end = start + len;
    let mut at = start;
    while at < end {
        let next = ((at / step + 1) * step).min(end);
        f(at, next - at);
        at = next;
    }
}

#[cfg(test)]
mod protected_title_copy {
    #[test]
    fn unreadable_source_still_zeroes_a_writable_title_destination() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree,
        };
        const LEN: usize = 4096;
        // SAFETY: a private committed page that the kernel cannot read.
        let source = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                LEN,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_NOACCESS,
            )
        };
        assert!(!source.is_null());
        let mut destination = [0x5a; LEN];
        super::copy_mapped(destination.as_mut_ptr(), source.cast(), LEN, true);
        assert_eq!(destination, [0; LEN]);
        // SAFETY: release the reservation created above.
        assert_ne!(unsafe { VirtualFree(source, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn copy_to_readonly_title_memory_does_not_fault() {
        const CHILD: &str = "VICTORY_TEST_READONLY_COPY_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "host::protected_title_copy::copy_to_readonly_title_memory_does_not_fault",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "child exited {:?}: {}",
                output.status.code(),
                String::from_utf8_lossy(&output.stdout)
            );
            return;
        }
        use windows_sys::Win32::System::Diagnostics::Debug::{SEM_NOGPFAULTERRORBOX, SetErrorMode};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc,
            VirtualFree, VirtualProtect,
        };
        // SAFETY: suppress an interactive crash dialog in this isolated test process.
        unsafe { SetErrorMode(SEM_NOGPFAULTERRORBOX) };
        const LEN: usize = 4096;
        // SAFETY: allocate our own page, initialize it, then make it read-only.
        let page = unsafe {
            let page = VirtualAlloc(
                std::ptr::null(),
                LEN,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
            .cast::<u8>();
            assert!(!page.is_null());
            page.write_bytes(0x5a, LEN);
            let mut old = 0;
            assert_ne!(VirtualProtect(page.cast(), LEN, PAGE_READONLY, &mut old), 0);
            page
        };
        let source = [0x33; LEN];
        super::copy_mapped(page, source.as_ptr(), LEN, true);
        // SAFETY: the page remains committed and readable throughout the test.
        let contents = unsafe { std::slice::from_raw_parts(page, LEN) };
        assert!(contents.iter().all(|&v| v == 0x5a));
        // SAFETY: release the reservation created above.
        assert_ne!(unsafe { VirtualFree(page.cast(), 0, MEM_RELEASE) }, 0);
    }
}

impl Host {
    /// A buffer in the upload heap, mapped for writing.
    pub(crate) fn upload_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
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
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of an upload buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                tracing::warn!(error = %e, size, "no upload buffer");
                None
            }
        }
    }

    /// A buffer in the read-back heap, not mapped: what the GPU resolved
    /// into it is read after the submission that filled it has finished.
    pub(crate) fn readback_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(8),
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
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a read-back buffer; nothing maps it
        // until the submission that resolved into it has finished.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => buffer,
            Err(e) => {
                tracing::warn!(error = %e, size, "no read-back buffer");
                None
            }
        }
    }
}

/// The swap chain formats a presented texture can be copied into: its own
/// family's.
fn swap_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format.0 {
        27..=32 => DXGI_FORMAT_R8G8B8A8_UNORM,
        87 | 90 | 91 => DXGI_FORMAT_B8G8R8A8_UNORM,
        23..=25 => DXGI_FORMAT_R10G10B10A2_UNORM,
        9..=14 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => return None,
    })
}

const BUFFERS: u32 = 2;
const MAX_PLANES: u32 = 8;

/// Built-in fullscreen-triangle compositor for multi-plane `PresentX` calls
/// (e.g. Series S presenting a 1080p scene plane with a 4K UI overlay plane).
struct Compositor {
    format: DXGI_FORMAT,
    root: ID3D12RootSignature,
    opaque: ID3D12PipelineState,
    overlay: ID3D12PipelineState,
    rtv_heap: ID3D12DescriptorHeap,
    srv_heap: ID3D12DescriptorHeap,
    srv_stride: u32,
}

impl Compositor {
    fn new(device: &ID3D12Device, format: DXGI_FORMAT) -> windows::core::Result<Self> {
        const SOURCE: &str = r#"
            #define RS "DescriptorTable(SRV(t0), visibility=SHADER_VISIBILITY_PIXEL), \
                        StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, \
                            addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP, \
                            visibility=SHADER_VISIBILITY_PIXEL)"
            Texture2D tex : register(t0);
            SamplerState smp : register(s0);
            [RootSignature(RS)]
            void vs(uint id : SV_VertexID, out float4 pos : SV_Position, out float2 uv : TEXCOORD) {
                uv = float2((id << 1) & 2, id & 2);
                pos = float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
            }
            [RootSignature(RS)]
            float4 ps(float4 pos : SV_Position, float2 uv : TEXCOORD) : SV_Target {
                return tex.Sample(smp, uv);
            }
        "#;
        let compile = |entry: PCSTR, target: PCSTR| -> windows::core::Result<ID3DBlob> {
            let mut code: Option<ID3DBlob> = None;
            let mut errors: Option<ID3DBlob> = None;
            // SAFETY: static source and entry/target strings; out pointers ours.
            let res = unsafe {
                D3DCompile(
                    SOURCE.as_ptr().cast(),
                    SOURCE.len(),
                    s!("present_composite"),
                    None,
                    None,
                    entry,
                    target,
                    0,
                    0,
                    &mut code,
                    Some(&mut errors),
                )
            };
            if let Err(e) = res {
                if let Some(errors) = errors {
                    // SAFETY: the blob's own bytes.
                    let text = unsafe {
                        std::slice::from_raw_parts(
                            errors.GetBufferPointer().cast::<u8>(),
                            errors.GetBufferSize(),
                        )
                    };
                    tracing::warn!("present compositor: {}", String::from_utf8_lossy(text));
                }
                return Err(e);
            }
            code.ok_or_else(windows::core::Error::empty)
        };
        let vs = compile(s!("vs"), s!("vs_5_1"))?;
        let ps = compile(s!("ps"), s!("ps_5_1"))?;
        // SAFETY: compiled shader blobs live through PSO creation.
        unsafe {
            let vs_bytes =
                std::slice::from_raw_parts(vs.GetBufferPointer().cast::<u8>(), vs.GetBufferSize());
            let ps_bytes =
                std::slice::from_raw_parts(ps.GetBufferPointer().cast::<u8>(), ps.GetBufferSize());
            let root: ID3D12RootSignature = device.CreateRootSignature(0, vs_bytes)?;
            let make_pso = |blend: bool| -> windows::core::Result<ID3D12PipelineState> {
                let mut rt_blend = D3D12_RENDER_TARGET_BLEND_DESC {
                    RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
                    ..Default::default()
                };
                if blend {
                    rt_blend.BlendEnable = true.into();
                    rt_blend.SrcBlend = D3D12_BLEND_ONE;
                    rt_blend.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
                    rt_blend.BlendOp = D3D12_BLEND_OP_ADD;
                    rt_blend.SrcBlendAlpha = D3D12_BLEND_ONE;
                    rt_blend.DestBlendAlpha = D3D12_BLEND_INV_SRC_ALPHA;
                    rt_blend.BlendOpAlpha = D3D12_BLEND_OP_ADD;
                }
                let mut blend_desc = D3D12_BLEND_DESC::default();
                blend_desc.RenderTarget[0] = rt_blend;
                let mut rtv_formats = [DXGI_FORMAT_UNKNOWN; 8];
                rtv_formats[0] = format;
                let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
                    VS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: vs_bytes.as_ptr().cast(),
                        BytecodeLength: vs_bytes.len(),
                    },
                    PS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: ps_bytes.as_ptr().cast(),
                        BytecodeLength: ps_bytes.len(),
                    },
                    BlendState: blend_desc,
                    SampleMask: u32::MAX,
                    RasterizerState: D3D12_RASTERIZER_DESC {
                        FillMode: D3D12_FILL_MODE_SOLID,
                        CullMode: D3D12_CULL_MODE_NONE,
                        DepthClipEnable: false.into(),
                        ..Default::default()
                    },
                    PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                    NumRenderTargets: 1,
                    RTVFormats: rtv_formats,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    ..Default::default()
                };
                let pso = device.CreateGraphicsPipelineState(&desc);
                let _ = std::mem::ManuallyDrop::into_inner(desc.pRootSignature);
                pso
            };
            let opaque = make_pso(false)?;
            let overlay = make_pso(true)?;
            let rtv_heap: ID3D12DescriptorHeap =
                device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                })?;
            let srv_heap: ID3D12DescriptorHeap =
                device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: MAX_PLANES,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })?;
            let srv_stride =
                device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            Ok(Compositor {
                format,
                root,
                opaque,
                overlay,
                rtv_heap,
                srv_heap,
                srv_stride,
            })
        }
    }
}

struct Presenter {
    swap_chain: IDXGISwapChain3,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    copy: HostList,
    hwnd: HWND,
    meter: Meter,
    compositor: Option<Compositor>,
    #[cfg(feature = "diagnostics")]
    probe_readback: Option<ID3D12Resource>,
    last_present_error: Option<HRESULT>,
}

/// A successful DXGI status may still mean nothing was presented.
fn present_result(status: HRESULT) -> windows::core::Result<bool> {
    status.ok()?;
    Ok(status != DXGI_STATUS_OCCLUDED)
}

/// The frame rate, shown in the window's caption every second and logged
/// every few seconds.
struct Meter {
    since: std::time::Instant,
    frames: u32,
    #[cfg(feature = "diagnostics")]
    copy_stats_frames: u64,
    drawn: u64,
    logged: std::time::Instant,
    /// The caption the window had, once read.
    caption: Option<Vec<u16>>,
}

impl Meter {
    fn new() -> Self {
        #[cfg(feature = "diagnostics")]
        crate::profile::start();
        let now = std::time::Instant::now();
        Meter {
            since: now,
            frames: 0,
            #[cfg(feature = "diagnostics")]
            copy_stats_frames: 0,
            drawn: crate::draw::drawn(),
            logged: now,
            caption: None,
        }
    }

    /// Counts a presented frame.
    fn frame(&mut self, hwnd: HWND) {
        #[cfg(feature = "diagnostics")]
        tracing::debug!(target: "victory_gpu::frame", token = crate::frame::current(), "present");
        self.frames += 1;
        #[cfg(feature = "diagnostics")]
        {
            self.copy_stats_frames += 1;
        }
        let elapsed = self.since.elapsed();
        if elapsed < std::time::Duration::from_secs(1) {
            return;
        }
        let drawn = crate::draw::drawn();
        let frames = f64::from(self.frames);
        let fps = frames / elapsed.as_secs_f64();
        let ms = elapsed.as_secs_f64() * 1000.0 / frames;
        let draws = (drawn - self.drawn) as f64 / frames;
        (self.since, self.frames, self.drawn) = (std::time::Instant::now(), 0, drawn);
        // Of a frame, ms preparing submissions and ms waiting for the GPU.
        let [cpu, gpu] = [0, 1].map(|i| {
            SUBMISSION_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames
        });
        let [copy_ms, copy_mb, texture_ms, texture_mb] = [0, 1, 2, 3].map(|i| {
            let scale = if i % 2 == 0 { 1e3 } else { 1e6 };
            PREPARING[i].swap(0, Ordering::Relaxed) as f64 / scale / frames
        });
        let [back_ms, back_mb] = [0, 1].map(|i| {
            COPY_BACK[i].swap(0, Ordering::Relaxed) as f64 / [1e3, 1e6][i] / frames
        });
        let dropped = crate::draw::take_dropped() as f64 / frames;
        let indirect = crate::list::take_indirect() as f64 / frames;
        // Over the same frames as the counts above.
        #[cfg(feature = "diagnostics")]
        let drops = crate::pipeline::take_drops();
        if self.logged.elapsed() >= std::time::Duration::from_secs(5) {
            self.logged = std::time::Instant::now();
            tracing::info!(
                "{fps:.1} fps, {ms:.1} ms/frame ({cpu:.1} preparing: copies {copy_ms:.1} ms \
                 {copy_mb:.1} MB, textures {texture_ms:.1} ms {texture_mb:.1} MB; {gpu:.1} on the \
                 GPU; {back_ms:.1} copying back {back_mb:.1} MB), {draws:.0} draws/frame, \
                 dropped {dropped:.0} without a host pipeline ({making} being made) and \
                 {indirect:.0} indirect",
                making = crate::pipeline::making()
            );
            #[cfg(feature = "diagnostics")]
            {
                crate::copystat::log(std::mem::take(&mut self.copy_stats_frames) as f64);
                for (why, n) in drops.iter().take(40) {
                    tracing::info!(
                        "dropped {:.1}/frame without a host pipeline: {why}",
                        *n as f64 / frames
                    );
                }
            }
        }
        if self.caption.is_none() {
            // The window's own text, read without a message.
            let mut buffer = vec![0u16; 512];
            // SAFETY: a window handle and a buffer of that length.
            let n = unsafe { InternalGetWindowText(hwnd, &mut buffer) };
            buffer.truncate(n.max(0) as usize);
            self.caption = Some(buffer);
        }
        let Some(caption) = &self.caption else { return };
        let text = format!(" | VIctory {fps:.0} fps {ms:.1} ms/frame {draws:.0} draws/frame");
        let mut text: Vec<u16> = caption.iter().copied().chain(text.encode_utf16()).collect();
        text.push(0);
        // Setting the text waits for the window's thread (a title thread,
        // which may not pump for a while), so a thread of ours does it and
        // presenting never waits; it takes the newest text when free.
        static PENDING: Mutex<Option<(usize, Vec<u16>)>> = Mutex::new(None);
        static SETTER: std::sync::Once = std::sync::Once::new();
        *PENDING.lock().unwrap_or_else(|e| e.into_inner()) = Some((hwnd.0 as usize, text));
        SETTER.call_once(|| {
            let _ = std::thread::Builder::new()
                .name("victory-caption".into())
                .spawn(|| {
                    loop {
                        let next = PENDING.lock().unwrap_or_else(|e| e.into_inner()).take();
                        match next {
                            // SAFETY: a window handle and a NUL-terminated text.
                            Some((hwnd, text)) => unsafe {
                                let _ = SetWindowTextW(HWND(hwnd as *mut _), PCWSTR(text.as_ptr()));
                            },
                            None => std::thread::sleep(std::time::Duration::from_millis(100)),
                        }
                    }
                });
        });
    }
}

impl Host {
    /// Shows one or more `planes` (each a live host texture and its current
    /// host state, kept in that state), compositing planes 1.. on top of
    /// plane 0 when multiple planes are presented, as frame `frame` (saved if
    /// captures are on). `None` if nothing was shown; else, in diagnostics
    /// builds, whether the frame was black.
    pub(crate) fn present(&self, planes: &[(&ID3D12Resource, u32)], frame: u64) -> Option<bool> {
        let &(primary, _) = planes.first()?;
        // SAFETY: live resources.
        let primary_desc = unsafe { primary.GetDesc() };
        let Some(format) = swap_format(primary_desc.Format) else {
            tracing::warn!(format = primary_desc.Format.0, "cannot present this format");
            return None;
        };
        let (mut width, mut height) = (primary_desc.Width as u32, primary_desc.Height);
        for &(tex, _) in &planes[1..] {
            // SAFETY: live resource.
            let d = unsafe { tex.GetDesc() };
            width = width.max(d.Width as u32);
            height = height.max(d.Height);
        }
        let mut presenter = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        if presenter.is_none() {
            *presenter = match self.presenter(width, height, format) {
                Ok(p) => Some(p),
                Err(e) => {
                    tracing::warn!(error = %e, "no swap chain");
                    return None;
                }
            };
        }
        let p = presenter.as_mut()?;
        if (p.width, p.height, p.format) != (width, height, format) {
            // SAFETY: no back buffer is held; every submission was waited for.
            let resized = unsafe {
                p.swap_chain
                    .ResizeBuffers(BUFFERS, width, height, format, DXGI_SWAP_CHAIN_FLAG(0))
            };
            match resized {
                Ok(()) => (p.width, p.height, p.format) = (width, height, format),
                Err(e) => {
                    tracing::warn!(error = %e, width, height, "swap chain not resized");
                    return None;
                }
            }
        }
        // SAFETY: our swap chain, list and live source textures.
        unsafe {
            let index = p.swap_chain.GetCurrentBackBufferIndex();
            let Ok(back) = p.swap_chain.GetBuffer::<ID3D12Resource>(index) else {
                return None;
            };
            p.copy.reset();
            let list = &p.copy.list;
            let (capture, probe) = if planes.len() == 1 {
                let (texture, state) = planes[0];
                let state = D3D12_RESOURCE_STATES(state as i32);
                let mut before = Vec::with_capacity(2);
                if state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                    before.push(transition(texture, state, D3D12_RESOURCE_STATE_COPY_SOURCE));
                }
                before.push(transition(
                    &back,
                    D3D12_RESOURCE_STATE_PRESENT,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                ));
                list.ResourceBarrier(&before);
                list.CopyResource(&back, texture);
                #[cfg(feature = "diagnostics")]
                let capture = crate::capture::wanted(frame)
                    .then(|| crate::capture::read_back(&self.device, list, texture))
                    .flatten();
                #[cfg(feature = "diagnostics")]
                let probe = crate::capture::probe(&self.device, list, texture, &mut p.probe_readback);
                #[cfg(not(feature = "diagnostics"))]
                let (capture, probe) = {
                    let _ = frame;
                    (None::<()>, None::<()>)
                };
                let mut after = Vec::with_capacity(2);
                if state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                    after.push(transition(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, state));
                }
                after.push(transition(
                    &back,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_PRESENT,
                ));
                list.ResourceBarrier(&after);
                (capture, probe)
            } else {
                if p.compositor.as_ref().is_none_or(|c| c.format != format) {
                    match Compositor::new(&self.device, format) {
                        Ok(c) => p.compositor = Some(c),
                        Err(e) => {
                            tracing::warn!(error = %e, "no present compositor");
                            return None;
                        }
                    }
                }
                let comp = p.compositor.as_ref()?;
                let rtv = comp.rtv_heap.GetCPUDescriptorHandleForHeapStart();
                self.device.CreateRenderTargetView(
                    &back,
                    Some(&D3D12_RENDER_TARGET_VIEW_DESC {
                        Format: format,
                        ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
                        Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_RTV {
                                MipSlice: 0,
                                PlaneSlice: 0,
                            },
                        },
                    }),
                    rtv,
                );
                let srv_cpu_base = comp.srv_heap.GetCPUDescriptorHandleForHeapStart();
                let srv_gpu_base = comp.srv_heap.GetGPUDescriptorHandleForHeapStart();
                let count = planes.len().min(MAX_PLANES as usize);
                let mut before = Vec::with_capacity(count + 1);
                for (i, &(tex, state)) in planes[..count].iter().enumerate() {
                    let d = tex.GetDesc();
                    let srv_fmt = swap_format(d.Format).unwrap_or(d.Format);
                    let handle = D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: srv_cpu_base.ptr + i * comp.srv_stride as usize,
                    };
                    self.device.CreateShaderResourceView(
                        tex,
                        Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                            Format: srv_fmt,
                            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                Texture2D: D3D12_TEX2D_SRV {
                                    MostDetailedMip: 0,
                                    MipLevels: 1,
                                    PlaneSlice: 0,
                                    ResourceMinLODClamp: 0.0,
                                },
                            },
                        }),
                        handle,
                    );
                    let state = D3D12_RESOURCE_STATES(state as i32);
                    if state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        before.push(transition(
                            tex,
                            state,
                            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                        ));
                    }
                }
                before.push(transition(
                    &back,
                    D3D12_RESOURCE_STATE_PRESENT,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                ));
                list.ResourceBarrier(&before);
                list.SetDescriptorHeaps(&[Some(comp.srv_heap.clone())]);
                list.SetGraphicsRootSignature(&comp.root);
                list.RSSetViewports(&[D3D12_VIEWPORT {
                    TopLeftX: 0.0,
                    TopLeftY: 0.0,
                    Width: width as f32,
                    Height: height as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]);
                list.RSSetScissorRects(&[RECT {
                    left: 0,
                    top: 0,
                    right: width as i32,
                    bottom: height as i32,
                }]);
                list.OMSetRenderTargets(1, Some(&rtv), false, None);
                list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                for i in 0..count {
                    list.SetPipelineState(if i == 0 { &comp.opaque } else { &comp.overlay });
                    list.SetGraphicsRootDescriptorTable(
                        0,
                        D3D12_GPU_DESCRIPTOR_HANDLE {
                            ptr: srv_gpu_base.ptr + (i as u64) * u64::from(comp.srv_stride),
                        },
                    );
                    list.DrawInstanced(3, 1, 0, 0);
                }
                #[cfg(feature = "diagnostics")]
                let (capture, probe) = {
                    list.ResourceBarrier(&[transition(
                        &back,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )]);
                    let capture = crate::capture::wanted(frame)
                        .then(|| crate::capture::read_back(&self.device, list, &back))
                        .flatten();
                    let probe = crate::capture::probe(&self.device, list, &back, &mut p.probe_readback);
                    list.ResourceBarrier(&[transition(
                        &back,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_PRESENT,
                    )]);
                    (capture, probe)
                };
                #[cfg(not(feature = "diagnostics"))]
                let (capture, probe) = {
                    let _ = frame;
                    list.ResourceBarrier(&[transition(
                        &back,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        D3D12_RESOURCE_STATE_PRESENT,
                    )]);
                    (None::<()>, None::<()>)
                };
                let mut after = Vec::with_capacity(count);
                for &(tex, state) in &planes[..count] {
                    let state = D3D12_RESOURCE_STATES(state as i32);
                    if state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        after.push(transition(
                            tex,
                            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                            state,
                        ));
                    }
                }
                if !after.is_empty() {
                    list.ResourceBarrier(&after);
                }
                (capture, probe)
            };
            p.copy.close();
            self.execute(&[&p.copy]);
            #[cfg(feature = "diagnostics")]
            if let Some((buffer, footprint)) = capture {
                crate::capture::save_read_back(frame, &buffer, &footprint);
            }
            let status = p.swap_chain.Present(0, DXGI_PRESENT(0));
            match present_result(status) {
                Ok(shown) => {
                    p.last_present_error = None;
                    if !shown {
                        return None;
                    }
                }
                Err(error) => {
                    if self.device.GetDeviceRemovedReason().is_err() {
                        fail(format_args!(
                            "host GPU device removed during Present: {error}{}{}",
                            self.removal_data(&[&p.copy]),
                            last_notes(&[&p.copy])
                        ));
                    }
                    if p.last_present_error.replace(status) != Some(status) {
                        tracing::warn!(%error, frame, "swap chain present failed");
                    }
                    return None;
                }
            }
            p.meter.frame(p.hwnd);
            #[cfg(feature = "diagnostics")]
            return Some(probe.is_some_and(crate::capture::black));
            #[cfg(not(feature = "diagnostics"))]
            {
                let _ = (capture, probe);
                Some(false)
            }
        }
    }

    fn presenter(
        &self,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> windows::core::Result<Presenter> {
        let hwnd = match title_window() {
            Some(hwnd) => hwnd,
            None => window(width, height)?,
        };
        // SAFETY: plain object creation for our window.
        unsafe {
            let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: width,
                Height: height,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: BUFFERS,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                ..Default::default()
            };
            let swap_chain = factory
                .CreateSwapChainForHwnd(&self.queue, hwnd, &desc, None, None)?
                .cast::<IDXGISwapChain3>()?;
            let copy = self.new_list()?;
            copy.close();
            tracing::info!(width, height, format = format.0, "presenting to a window");
            Ok(Presenter {
                swap_chain,
                width,
                height,
                format,
                copy,
                hwnd,
                meter: Meter::new(),
                compositor: None,
                #[cfg(feature = "diagnostics")]
                probe_readback: None,
                last_present_error: None,
            })
        }
    }
}

/// A visible top-level window of this process: the one the title made, if
/// it made one.
fn title_window() -> Option<HWND> {
    extern "system" fn visit(hwnd: HWND, found: LPARAM) -> windows::core::BOOL {
        let mut process = 0;
        // SAFETY: a window handle from the enumeration; `found` is ours.
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut process));
            if process == windows::Win32::System::Threading::GetCurrentProcessId()
                && IsWindowVisible(hwnd).as_bool()
            {
                *(found.0 as *mut Option<HWND>) = Some(hwnd);
                return false.into();
            }
        }
        true.into()
    }
    let mut found: Option<HWND> = None;
    // SAFETY: the callback only writes `found`, which outlives the call.
    let _ = unsafe { EnumWindows(Some(visit), LPARAM(&raw mut found as isize)) };
    found
}

/// `state` without the bits the host texture's flags forbid: the console
/// lets the title name states its own resources allow (unordered access on
/// a depth target, whose host copy cannot have both).
pub(crate) fn legal_state(texture: &ID3D12Resource, state: u32) -> u32 {
    // SAFETY: a plain query.
    legal_for(unsafe { texture.GetDesc() }.Flags.0 as u32, state)
}

/// Whether the host copy of a texture can be a render target: not when the
/// host refused that use for its format and the copy was made without it.
pub(crate) fn renders_to(texture: &ID3D12Resource) -> bool {
    // SAFETY: a plain query.
    let flags = unsafe { texture.GetDesc() }.Flags;
    flags.0 & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 != 0
}

/// [`legal_state`] for a texture with resource flags `flags`.
pub(crate) fn legal_for(flags: u32, state: u32) -> u32 {
    // (flag, set or clear forbids, state bits): render target, unordered
    // access, depth, denied shader resource.
    const FORBIDDEN: [(u32, bool, u32); 4] = [
        (0x1, false, 0x4),
        (0x4, false, 0x8),
        (0x2, false, 0x10 | 0x20),
        (0x8, true, 0x40 | 0x80),
    ];
    FORBIDDEN
        .iter()
        .filter(|&&(flag, deny, _)| (flags & flag != 0) == deny)
        .fold(state, |s, &(_, _, bits)| s & !bits)
}

impl Host {
    /// A buffer in system memory that the CPU maps (write-back, so reading
    /// it is fast too) and shaders read and write: for host copies of title
    /// memory that shaders write, which upload memory cannot be. Starts in
    /// the common state (buffers move out of it implicitly).
    /// The GPU address of the zeroed buffer for unset or null root CBVs and
    /// SRVs (64 KiB, 256-byte aligned) (#583).
    pub(crate) fn null_root_view(&self) -> Option<u64> {
        self.null_root
            .get_or_init(|| {
                let (buffer, data) = self.shared_buffer(1 << 16)?;
                name(&buffer, || "null root view".into());
                // SAFETY: `shared_buffer(1 << 16)` maps 64 KiB.
                unsafe {
                    data.write_bytes(0, 1 << 16);
                    Some((buffer.clone(), buffer.GetGPUVirtualAddress()))
                }
            })
            .as_ref()
            .map(|(_, gpu)| *gpu)
    }

    pub(crate) fn shared_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                tracing::warn!(error = %e, size, "no shared buffer");
                None
            }
        }
    }

    /// A GPU-only default-heap buffer that shaders can write (unordered
    /// access). Starts in the common state.
    pub(crate) fn default_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a default-heap buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => buffer,
            Err(e) => {
                tracing::warn!(error = %e, size, "no default buffer");
                None
            }
        }
    }
}

/// For adapters without device-removed data (the software one): the last
/// commands each list of the failed submission noted (diagnostics, with
/// `VICTORY_D3D12_DRED`).
fn last_notes(runs: &[&HostList]) -> String {
    #[cfg(feature = "diagnostics")]
    {
        let mut text = String::new();
        for (i, r) in runs.iter().enumerate() {
            let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
            for (n, _) in notes.iter().rev().take(6).rev() {
                text.push_str(&format!("; list {i} of {}, of its {}: {n}", runs.len(), notes.len()));
            }
        }
        text
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = runs;
        String::new()
    }
}

/// Where the faulting address `va` lies against a range `(start, bytes)` a
/// command reads (diagnostics).
#[cfg(feature = "diagnostics")]
fn fault_in(va: u64, (start, bytes): (u64, u64)) -> String {
    let end = start + bytes;
    if va < start {
        format!(" (fault {:#x} below its source)", start - va)
    } else if va < end {
        format!(" (fault at source +{:#x})", va - start)
    } else {
        format!(" (fault {:#x} past its source's end)", va - end)
    }
}

/// The commands that may have been running where a list stopped at
/// command `done`: those between the barriers around it (work between
/// barriers overlaps on the GPU), by kind, and what the markers just
/// before them say (`HostList::note_op`: diagnostics builds with
/// device-removed data on).
fn in_flight(history: &[D3D12_AUTO_BREADCRUMB_OP], markers: &[(u32, String)], done: usize) -> String {
    let barrier = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER;
    let from = history[..done].iter().rposition(barrier).map_or(0, |b| b + 1);
    let to = history[done..]
        .iter()
        .position(barrier)
        .map_or(history.len(), |b| (done + b).max(done + 1));
    let mut text = format!(", commands {from}..{to} between its barriers:");
    let mut shown = 0;
    for i in from..to {
        let op = history[i];
        if op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER || shown == 12 {
            continue;
        }
        shown += 1;
        let marker = i
            .checked_sub(1)
            .filter(|&m| history[m] == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
            .and_then(|m| markers.iter().find(|(at, _)| *at as usize == m))
            .map_or("no marker", |(_, s)| s.as_str());
        text.push_str(&format!("; command {i} (op {}): {marker}", op.0));
    }
    text
}

pub(crate) fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    transition_subresource(
        resource,
        D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        before,
        after,
    )
}

/// Mip indices directly address the first plane of these color targets.
pub(crate) fn color_mip_count(texture: &ID3D12Resource) -> Option<u32> {
    // SAFETY: the host texture is live.
    let desc = unsafe { texture.GetDesc() };
    (desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.DepthOrArraySize == 1
        && desc.MipLevels > 1
        && desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET))
    .then_some(u32::from(desc.MipLevels))
}

pub(crate) fn transition_subresource(
    resource: &ID3D12Resource,
    subresource: u32,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: subresource,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

pub(crate) fn uav_barrier(resource: Option<&ID3D12Resource>) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(resource.cloned()),
            }),
        },
    }
}

/// A window of the given client size, owned by its own message thread.
fn window(width: u32, height: u32) -> windows::core::Result<HWND> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("victory-window".into())
        .spawn(move || {
            let made = make_window(width, height);
            let ok = made.is_ok();
            let _ = sender.send(made.map(|h| h.0 as usize));
            if ok {
                pump();
            }
        })
        .map_err(|_| windows::core::Error::empty())?;
    let hwnd = receiver
        .recv()
        .map_err(|_| windows::core::Error::empty())??;
    Ok(HWND(hwnd as *mut _))
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // SAFETY: the default handling for our window.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

fn make_window(width: u32, height: u32) -> windows::core::Result<HWND> {
    const CLASS: PCWSTR = w!("VIctory");
    // SAFETY: registers our class once and creates a window of it.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let class = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(window_proc),
            hInstance: instance.into(),
            lpszClassName: CLASS,
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            ..Default::default()
        };
        RegisterClassExW(&class);
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        };
        AdjustWindowRect(&mut rect, WS_OVERLAPPEDWINDOW, false)?;
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            CLASS,
            w!("VIctory"),
            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            rect.right - rect.left,
            rect.bottom - rect.top,
            None,
            None,
            Some(instance.into()),
            None,
        )
    }
}

fn pump() {
    let mut message = MSG::default();
    // SAFETY: the standard message loop of this thread's window.
    unsafe {
        while GetMessageW(&mut message, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}

#[cfg(test)]
mod batch {   // Batch::texture_due lives here; `mod tests` is already taken at the top of this file
    use super::{Batch, coalesce_ranges};
    use std::sync::Arc;

    const PAGE: usize = crate::watch::PAGE;

    fn coalesced(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
        coalesce_ranges(&mut ranges, PAGE);
        ranges
    }

    #[test]
    fn empty_ranges_are_dropped() {
        assert_eq!(coalesced(vec![]), []);
        assert_eq!(coalesced(vec![(5, 5), (PAGE, PAGE)]), []);
        assert_eq!(coalesced(vec![(10, 10), (20, 30)]), [(20, 30)]);
    }

    #[test]
    fn ranges_in_one_page_merge() {
        assert_eq!(coalesced(vec![(100, 200), (10, 20), (150, 400)]), [(10, 400)]);
        // Nested and repeated.
        assert_eq!(coalesced(vec![(0, PAGE), (8, 16), (0, PAGE)]), [(0, PAGE)]);
    }

    #[test]
    fn ranges_in_touching_pages_merge() {
        // Ends in page 0, starts in page 1.
        assert_eq!(coalesced(vec![(PAGE + 8, PAGE + 16), (0, 8)]), [(0, PAGE + 16)]);
        // Ends exactly at page 1's start, starts in page 1.
        assert_eq!(coalesced(vec![(0, PAGE), (PAGE + 100, 2 * PAGE)]), [(0, 2 * PAGE)]);
        // A chain of ranges each in the page after the last.
        let chain: Vec<_> = (0..8).map(|p| (p * PAGE + 10, p * PAGE + 20)).collect();
        assert_eq!(coalesced(chain), [(10, 7 * PAGE + 20)]);
    }

    #[test]
    fn ranges_pages_apart_stay_apart() {
        // A whole untouched page between them.
        assert_eq!(coalesced(vec![(2 * PAGE, 2 * PAGE + 1), (0, 1)]), [(0, 1), (2 * PAGE, 2 * PAGE + 1)]);
        // The low and high ends of a 256 MiB buffer.
        let (low, high) = (1 << 30, (1 << 30) + (256 << 20) - 64);
        assert_eq!(
            coalesced(vec![(high, high + 64), (low, low + 64), (low + 32, low + 128)]),
            [(low, low + 128), (high, high + 64)]
        );
    }

    #[test]
    fn ranges_at_the_top_of_the_address_space_do_not_overflow() {
        let top = usize::MAX;
        assert_eq!(coalesced(vec![(top - 8, top), (top - 100, top - 50)]), [(top - 100, top)]);
    }
    /// Merging a submission's refreshes per buffer: the vector scan this
    /// replaced against the index that does it now. Stand-in buffers of one
    /// word each - the comparison is a pointer either way, so the shape is
    /// the real one. Run with
    /// `cargo test --release -p victory-gpu -- --ignored --nocapture refresh_merge`.
    #[test]
    #[ignore = "timing; run with --ignored --nocapture"]
    fn refresh_merge_scan_vs_index() {
        const REFRESHES: usize = 33_000;
        println!();
        for buffers_count in [50usize, 250, 1000] {
        let buffers: Vec<Arc<u32>> = (0..buffers_count as u32).map(Arc::new).collect();
        let plan: Vec<(usize, usize, usize)> = (0..REFRESHES)
            .map(|i| (i % buffers_count, (i * 64) % (1 << 20), 4096))
            .collect();
        let mut best_scan = u128::MAX;
        let mut best_index = u128::MAX;
        for _ in 0..7 {
            let t = std::time::Instant::now();
            let mut v: Vec<(Arc<u32>, usize, usize)> = Vec::new();
            for &(b, a, l) in &plan {
                match v.iter_mut().find(|(s, ..)| Arc::ptr_eq(s, &buffers[b])) {
                    Some((_, from, to)) => (*from, *to) = ((*from).min(a), (*to).max(a + l)),
                    None => v.push((buffers[b].clone(), a, a + l)),
                }
            }
            best_scan = best_scan.min(t.elapsed().as_nanos());
            std::hint::black_box(&v);

            let t = std::time::Instant::now();
            let mut w: Vec<(Arc<u32>, usize, usize)> = Vec::new();
            let mut ix: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
            for &(b, a, l) in &plan {
                let key = Arc::as_ptr(&buffers[b]) as usize;
                if let Some(&at) = ix.get(&key) {
                    let (_, from, to) = &mut w[at];
                    (*from, *to) = ((*from).min(a), (*to).max(a + l));
                    continue;
                }
                ix.insert(key, w.len());
                w.push((buffers[b].clone(), a, a + l));
            }
            best_index = best_index.min(t.elapsed().as_nanos());
            std::hint::black_box(&w);
        }
        println!(
            "{REFRESHES} refreshes over {buffers_count} buffers (best of 7): scan {:.2} ms, index {:.2} ms, {:.1}x",
            best_scan as f64 / 1e6,
            best_index as f64 / 1e6,
            best_scan as f64 / best_index as f64
        );
        }
        println!();
    }


    #[test]
    fn a_texture_is_checked_once_per_submission() {
        let mut batch = Batch::default();
        let (a, b) = (Arc::new([0u8; 16]), Arc::new([0u8; 16]));
        // The first list sampling each texture checks it ...
        assert!(batch.texture_due(&a));
        assert!(batch.texture_due(&b));
        // ... later lists of the same submission do not.
        assert!(!batch.texture_due(&a));
        assert!(!batch.texture_due(&a.clone()));
        assert!(!batch.texture_due(&b));
    }

    #[test]
    fn title_writes_make_textures_due_again() {
        let mut batch = Batch::default();
        let a = Arc::new(1u32);
        assert!(batch.texture_due(&a));
        assert!(!batch.texture_due(&a));
        // A copy into title memory or work that may write it may have
        // changed the texture's memory.
        batch.title_written();
        assert!(batch.texture_due(&a));
        assert!(!batch.texture_due(&a));
        // A fresh submission starts over.
        let mut next = Batch::default();
        assert!(next.texture_due(&a));
    }

    /// The hashing a submission does for textures in physical-page memory,
    /// with every list checking the textures it samples (before) and with
    /// each checked once (after). Run with
    /// `cargo test --release -p victory-gpu -- --ignored --nocapture texture_checks`.
    #[test]
    #[ignore = "benchmark"]
    fn texture_checks_per_submission() {
        const TEXTURES: usize = 48;
        const SIZE: usize = 4 << 20;
        const LISTS: usize = 12;
        let textures: Vec<Arc<Vec<u8>>> = (0..TEXTURES)
            .map(|t| Arc::new((0..SIZE).map(|i| (i * 31 + t) as u8).collect()))
            .collect();
        let submit = |dedupe: bool| {
            let mut batch = Batch::default();
            let mut hashed = 0usize;
            let started = std::time::Instant::now();
            for _ in 0..LISTS {
                for t in &textures {
                    if !dedupe || batch.texture_due(t) {
                        std::hint::black_box(blake3::hash(t));
                        hashed += 1;
                    }
                }
            }
            (started.elapsed(), hashed)
        };
        submit(false); // warm up
        let (before, n_before) = submit(false);
        let (after, n_after) = submit(true);
        assert_eq!((n_before, n_after), (TEXTURES * LISTS, TEXTURES));
        println!(
            "{LISTS} lists sampling {TEXTURES} textures of {} MiB: \
             before {n_before} hashes in {before:?}, after {n_after} in {after:?} ({:.1}x)",
            SIZE >> 20,
            before.as_secs_f64() / after.as_secs_f64()
        );
    }

    #[test]
    fn gpu_write_flushes_only_overlapping_shadow_refreshes() {
        use crate::watch::PAGE;

        let Some(host) = super::host() else {
            return;
        };
        let read_host = |res: &super::ID3D12Resource, offset: usize, len: usize| -> Vec<u8> {
            let mut ptr = std::ptr::null_mut();
            // SAFETY: CPU-visible shared buffer; paired `Map`/`Unmap` leaves `Shadow`'s map alive.
            unsafe {
                res.Map(0, None, Some(&mut ptr)).unwrap();
                let out = std::slice::from_raw_parts(ptr.cast::<u8>().add(offset), len).to_vec();
                res.Unmap(0, None);
                out
            }
        };

        // Use plain heap buffers (not `MEM_WRITE_WATCH`) so this test never leaves
        // write-watch journal state at freed virtual addresses for later tests.
        let mut mem_a = vec![0u8; 2 * PAGE];
        let mut mem_b = vec![0u8; 2 * PAGE];
        mem_a[..256].fill(0xAA);
        mem_b[..256].fill(0xBB);
        mem_b[PAGE..PAGE + 256].fill(0xCC);
        let addr_a = mem_a.as_ptr() as u64;
        let addr_b = mem_b.as_ptr() as u64;
        let res_a = addr_a as usize ^ 0x5500_0001;
        let res_b = addr_b as usize ^ 0x5500_0002;
        crate::shadow::register(res_a, addr_a, (2 * PAGE) as u64);
        crate::shadow::register(res_b, addr_b, (2 * PAGE) as u64);
        let shadow_a = crate::shadow::find(addr_a, (2 * PAGE) as u64).expect("shadow_a");
        let shadow_b = crate::shadow::find(addr_b, (2 * PAGE) as u64).expect("shadow_b");

        let list1 = host.new_list().unwrap();
        shadow_a.refresh(&list1, addr_a, 256);
        // Zero-length and disjoint `Step::GpuWrite` on `shadow_a` keep its refresh queued.
        shadow_a.gpu_writes(&list1, addr_a, 0);
        shadow_a.gpu_writes(&list1, addr_a + PAGE as u64, 256);
        list1.close();

        let mut batch = Batch::default();
        list1.run_deferred(&mut batch, &mut crate::fence::Woken::default());
        assert_eq!(batch.refreshes.len(), 1);
        assert!(Arc::ptr_eq(&batch.refreshes[0].0, &shadow_a));

        // Overlapping `Step::GpuWrite` on `shadow_a` flushes ONLY `shadow_a` immediately,
        // leaving `shadow_b` queued so later refreshes coalesce across it.
        let list2 = host.new_list().unwrap();
        shadow_b.refresh(&list2, addr_b, 256);
        shadow_a.gpu_writes(&list2, addr_a, 256);
        shadow_b.refresh(&list2, addr_b + PAGE as u64, 256);
        list2.close();

        list2.run_deferred(&mut batch, &mut crate::fence::Woken::default());
        assert_eq!(read_host(&shadow_a.buffer, 0, 256), vec![0xAAu8; 256]);
        assert_eq!(batch.refreshes.len(), 1);
        assert!(Arc::ptr_eq(&batch.refreshes[0].0, &shadow_b));
        // Its two ranges coalesce into one copy at the flush.
        let mut ranges = batch.refreshes[0].1.clone();
        coalesce_ranges(&mut ranges, PAGE);
        assert_eq!(ranges, vec![(addr_b as usize, addr_b as usize + PAGE + 256)]);

        // Non-overlapping `Step::GpuWrite` on `shadow_b` leaves `shadow_b` queued too.
        let list3 = host.new_list().unwrap();
        shadow_b.gpu_writes(&list3, addr_b + PAGE as u64 + 512, 64);
        list3.close();
        list3.run_deferred(&mut batch, &mut crate::fence::Woken::default());
        assert_eq!(batch.refreshes.len(), 1);

        batch.flush();
        assert!(batch.refreshes.is_empty());
        assert_eq!(read_host(&shadow_b.buffer, 0, 256), vec![0xBBu8; 256]);
        assert_eq!(read_host(&shadow_b.buffer, PAGE, 256), vec![0xCCu8; 256]);

        let (mut title, mut woken) = (vec![0; PAGE], crate::fence::Woken::default());
        assert_eq!(shadow_a.copy_back(addr_a as usize, 0, &mut title, &mut woken), 0);
        assert_eq!(shadow_a.copy_back(addr_a as usize, 256, &mut title, &mut woken), 0);
        assert_eq!(shadow_a.copy_back(addr_a as usize + PAGE, 256, &mut title, &mut woken), 0);
        assert_eq!(shadow_b.copy_back(addr_b as usize + PAGE + 512, 64, &mut title, &mut woken), 0);
        drop(shadow_a);
        drop(shadow_b);
        crate::shadow::unregister(res_a, addr_a);
        crate::shadow::unregister(res_b, addr_b);
    }
}

#[cfg(test)]
mod title_memory_io {
    use super::{copy_mapped, write_mapped};
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    const PAGE: usize = 4096;

    /// Two committed pages followed by one reserved (not committed) page.
    fn region() -> *mut u8 {
        // SAFETY: a fresh reservation of ours, of which two pages are committed.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), 3 * PAGE, MEM_RESERVE, PAGE_READWRITE);
            assert!(!base.is_null());
            let committed = VirtualAlloc(base, 2 * PAGE, MEM_COMMIT, PAGE_READWRITE);
            assert!(!committed.is_null());
            base.cast()
        }
    }

    fn release(base: *mut u8) {
        // SAFETY: the reservation made by `region`.
        unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) };
    }

    #[test]
    fn write_mapped_writes_mapped_pages_and_skips_the_rest() {
        let base = region();
        let data = vec![0xabu8; 3 * PAGE];
        // The third page is not committed: its piece is skipped, the others land.
        write_mapped(base, data.as_ptr(), 3 * PAGE);
        // SAFETY: the two committed pages of `region`.
        let written = unsafe { std::slice::from_raw_parts(base, 2 * PAGE) };
        assert!(written.iter().all(|&b| b == 0xab));
        release(base);
    }

    #[test]
    fn copy_into_title_memory_that_is_not_all_mapped_is_left_alone() {
        let base = region();
        let from = vec![0x5au8; 3 * PAGE];
        copy_mapped(base, from.as_ptr(), 3 * PAGE, true);
        // A whole copy into mapped memory works without asking the system first.
        copy_mapped(base, from.as_ptr(), 2 * PAGE, true);
        // SAFETY: the two committed pages of `region`.
        let now = unsafe { std::slice::from_raw_parts(base, 2 * PAGE) };
        assert!(now.iter().all(|&b| b == 0x5a));
        release(base);
    }
}
