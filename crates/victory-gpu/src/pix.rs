//! `VICTORY_PIX_CAPTURE=<frame>[,<frames>]` (diagnostics builds): a GPU
//! capture by PIX on Windows of that frame (the numbers of
//! `VICTORY_CAPTURE_FRAMES`) and up to three after it, asked for from
//! inside the process, so the run starts as it always does (its queue, its
//! settings, its log) and nothing has to launch or attach to it.
//!
//! PIX's capturer has to be in the process before the device is made:
//! [`load`] puts `WinPixGpuCapturer.dll` there (from `VICTORY_PIX_DIR`, else
//! the newest folder under `C:\Program Files\Microsoft PIX`). At the frame
//! before the one named its `CaptureNextFrame` is called, which is what
//! `PIXGpuCaptureNextFrames` of `pix3.h` does. The capture goes to
//! `VICTORY_PIX_FILE`, else `pix-frame-<n>.wpix` in the `VICTORY_CAPTURE`
//! folder (the current one without it); `pixtool open-capture` reads it.
//! With `VICTORY_D3D12_DRED=1` every command has a marker that names it.
//!
//! Off unless set: nothing is loaded and nothing changes.

use std::path::PathBuf;
use std::sync::OnceLock;

use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

/// `CaptureNextFrame(file, frames)` of the capturer.
type CaptureNextFrame = unsafe extern "system" fn(*const u16, u32) -> i32;

struct Plan {
    frame: u64,
    frames: u32,
    file: PathBuf,
    capture: CaptureNextFrame,
}

static PLAN: OnceLock<Option<Plan>> = OnceLock::new();

fn wide(text: &std::ffi::OsStr) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    text.encode_wide().chain([0]).collect()
}

/// PIX's folder: `VICTORY_PIX_DIR`, else the last by name of the folders
/// under `C:\Program Files\Microsoft PIX` that hold the capturer.
fn folder() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("VICTORY_PIX_DIR") {
        return Some(PathBuf::from(dir));
    }
    let mut found: Vec<PathBuf> = std::fs::read_dir(r"C:\Program Files\Microsoft PIX")
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.join("WinPixGpuCapturer.dll").is_file())
        .collect();
    found.sort();
    found.pop()
}

/// What `VICTORY_PIX_CAPTURE` asks for: the frame and how many (1 to 4:
/// a capture holds everything its frames read).
fn asked(value: &str) -> Option<(u64, u32)> {
    let mut parts = value.split(',').map(str::trim);
    let frame: u64 = parts.next()?.parse().ok().filter(|f| *f >= 2)?;
    let frames = match parts.next() {
        Some(n) => n.parse().ok().filter(|n| (1..=4).contains(n))?,
        None => 1,
    };
    parts.next().is_none().then_some((frame, frames))
}

/// Before the device is made: the capturer, if a capture is asked for.
pub(crate) fn load() {
    PLAN.get_or_init(|| {
        let value = std::env::var("VICTORY_PIX_CAPTURE").ok()?;
        let Some((frame, frames)) = asked(&value) else {
            tracing::warn!(value, "VICTORY_PIX_CAPTURE: expected <frame>[,<frames 1-4>]; no capture");
            return None;
        };
        let Some(dll) = folder().map(|f| f.join("WinPixGpuCapturer.dll")) else {
            tracing::warn!("VICTORY_PIX_CAPTURE: no PIX folder with WinPixGpuCapturer.dll (VICTORY_PIX_DIR names one); no capture");
            return None;
        };
        // SAFETY: a library load by full path; the name is terminated.
        let module = unsafe { LoadLibraryW(wide(dll.as_os_str()).as_ptr()) };
        if module.is_null() {
            tracing::warn!(dll = %dll.display(), error = %std::io::Error::last_os_error(), "VICTORY_PIX_CAPTURE: the capturer did not load; no capture");
            return None;
        }
        // SAFETY: a lookup in the module just loaded; the name is terminated.
        let Some(entry) = (unsafe { GetProcAddress(module, c"CaptureNextFrame".as_ptr().cast()) }) else {
            tracing::warn!(dll = %dll.display(), "VICTORY_PIX_CAPTURE: the capturer has no CaptureNextFrame; no capture");
            return None;
        };
        // SAFETY: the entry's signature as pix3.h calls it (`PIXGpuCaptureNextFrames`).
        let capture: CaptureNextFrame = unsafe { std::mem::transmute(entry) };
        let file = std::env::var_os("VICTORY_PIX_FILE").map(PathBuf::from).unwrap_or_else(|| {
            let folder = std::env::var_os("VICTORY_CAPTURE").map(PathBuf::from).unwrap_or_default();
            folder.join(format!("pix-frame-{frame}.wpix"))
        });
        tracing::warn!(
            frame,
            frames,
            dll = %dll.display(),
            file = %file.display(),
            "VICTORY_PIX_CAPTURE: PIX's GPU capturer is in the process (it wraps every D3D12 call: the run is slower)"
        );
        Some(Plan { frame, frames, file, capture })
    });
}

/// After a present: `frame` frames are shown. Asks for the capture when the
/// next one is the frame named.
pub(crate) fn presented(frame: u64) {
    let Some(Some(plan)) = PLAN.get() else {
        return;
    };
    if frame + 1 != plan.frame {
        return;
    }
    let file = wide(plan.file.as_os_str());
    // SAFETY: the capturer's entry with a terminated file name that lives through the call.
    let hr = unsafe { (plan.capture)(file.as_ptr(), plan.frames) };
    tracing::warn!(
        result = format!("{hr:#010x}"),
        frame = plan.frame,
        frames = plan.frames,
        file = %plan.file.display(),
        "VICTORY_PIX_CAPTURE: capture asked for"
    );
}

#[cfg(test)]
mod tests {
    use super::asked;

    #[test]
    fn a_frame_and_up_to_four_frames_are_read() {
        assert_eq!(asked("1300"), Some((1300, 1)));
        assert_eq!(asked(" 1300 , 2 "), Some((1300, 2)));
        assert_eq!(asked("1300,0"), None);
        assert_eq!(asked("1300,5"), None);
        assert_eq!(asked("1"), None);
        assert_eq!(asked("x"), None);
        assert_eq!(asked("1300,2,3"), None);
    }
}
