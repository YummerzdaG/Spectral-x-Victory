//! The PC display settings the user chose (`[graphics]` in victory.toml):
//! the display mode the title is told about, vsync, and how the window is
//! shown. Set before the title starts; read by presentation and the DXGI
//! output.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};

/// The console's own output: 3840x2160.
pub const CONSOLE_OUTPUT: (u32, u32) = (3840, 2160);

static OUTPUT: AtomicU64 = AtomicU64::new(pack(CONSOLE_OUTPUT));
static OUTPUT_CHOSEN: AtomicBool = AtomicBool::new(false);
static VSYNC: AtomicBool = AtomicBool::new(false);
static WINDOW: AtomicU8 = AtomicU8::new(Window::Windowed as u8);

const fn pack((w, h): (u32, u32)) -> u64 {
    ((w as u64) << 32) | h as u64
}

/// The display mode size the title sees in the output's mode list.
pub fn set_output(size: (u32, u32)) {
    OUTPUT.store(pack(size), Ordering::Relaxed);
    OUTPUT_CHOSEN.store(true, Ordering::Relaxed);
}

/// The output size the user chose, if any.
pub fn chosen_output() -> Option<(u32, u32)> {
    OUTPUT_CHOSEN.load(Ordering::Relaxed).then(output)
}

pub fn output() -> (u32, u32) {
    let v = OUTPUT.load(Ordering::Relaxed);
    ((v >> 32) as u32, v as u32)
}

/// Present on the display's vertical blank (no tearing).
pub fn set_vsync(on: bool) {
    VSYNC.store(on, Ordering::Relaxed);
}

pub fn vsync() -> bool {
    VSYNC.load(Ordering::Relaxed)
}

/// How the title's window is shown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Window {
    /// Framed, shrunk to the work area if larger.
    Windowed = 0,
    /// Frameless, covering the monitor.
    Borderless = 1,
}

pub fn set_window(window: Window) {
    WINDOW.store(window as u8, Ordering::Relaxed);
}

pub fn window() -> Window {
    match WINDOW.load(Ordering::Relaxed) {
        1 => Window::Borderless,
        _ => Window::Windowed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The settings are process-wide and other tests (the DXGI mode list)
    // read them, so this one does not change them.
    #[test]
    fn output_packs_both_sizes() {
        let v = pack((2560, 1440));
        assert_eq!(((v >> 32) as u32, v as u32), (2560, 1440));
        assert_eq!(output(), CONSOLE_OUTPUT);
    }
}
