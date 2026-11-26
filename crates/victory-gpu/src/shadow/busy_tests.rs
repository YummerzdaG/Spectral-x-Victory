//! Title writes under ranges that shaders of the same submission are
//! declared to write (proneonn/Vertex 1567b6ffbc's first two tests, after
//! Marvisak/VIctory ed0dbfd's).

use super::*;

/// Write-watched memory, as the runtime's GPU memory is; kept for the process.
fn pool(bytes: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    const MEM_WRITE_WATCH: u32 = 0x20_0000;
    // SAFETY: fresh memory.
    let at = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) };
    assert!(!at.is_null());
    at as usize
}

fn store(at: usize, byte: u8) {
    // SAFETY: a byte of a pool of ours.
    unsafe { (at as *mut u8).write_volatile(byte) }
}

fn load(at: usize) -> u8 {
    // SAFETY: a byte of a pool of ours.
    unsafe { (at as *const u8).read_volatile() }
}

/// The byte of the copy's CPU side for title address `at`.
fn held(copy: &Shadow, at: usize) -> u8 {
    // SAFETY: inside the copy's mapping.
    unsafe { copy.data.add(at - copy.start as usize).read_volatile() }
}

#[test]
fn title_writes_under_a_busy_range_reach_the_copy_and_stay() {
    if crate::host::host().is_none() || !busy_merge() {
        return;
    }
    let len = 2 * PAGE;
    let p = pool(len);
    register(p, p as u64, len as u64);
    let copy = find(p as u64, len as u64).unwrap();
    assert!(!copy.carded(), "a small buffer's copy is in the PC's memory");
    copy.update(p, len);
    // An earlier list declares all of it as written by shaders.
    copy.writing(p, len);
    store(p + PAGE + 20, 0x55);
    copy.update(p + PAGE + 16, 16);
    assert_eq!(held(&copy, p + PAGE + 20), 0x55, "the title's write reaches the copy");
    take_snapshots();
    // The shaders run: one byte written. The title writes meanwhile.
    // SAFETY: inside the copy's mapping.
    unsafe { copy.data.add(10).write_volatile(0xaa) };
    store(p + PAGE + 20, 0x66);
    copy.copy_back(p, len);
    copy.copy_back_done(&[(p, p + len)]);
    assert_eq!(load(p + 10), 0xaa, "the shader's write goes back");
    assert_eq!(load(p + PAGE + 20), 0x66, "the title's later write stays");
    unregister(p, p as u64);
}

/// A copy in the card's memory: what was merged into its CPU side has to
/// go to the card as well.
#[test]
fn title_writes_under_a_busy_range_go_to_the_card() {
    if crate::host::host().is_none() || !busy_merge() {
        return;
    }
    let len = 64 << 20;
    let p = pool(len);
    register(p, p as u64, len as u64);
    let copy = find(p as u64, len as u64).unwrap();
    if copy.carded() {
        copy.update(p, len);
        copy.card.as_ref().unwrap().dirty.lock().unwrap().clear();
        copy.writing(p, len);
        store(p + 5 * PAGE + 20, 0x55);
        copy.update(p + 5 * PAGE, 4096);
        assert_eq!(held(&copy, p + 5 * PAGE + 20), 0x55);
        let dirty = copy.card.as_ref().unwrap().dirty.lock().unwrap().clone();
        assert!(dirty.iter().any(|&(a, e)| a <= 5 * PAGE + 20 && e > 5 * PAGE + 20), "{dirty:?}");
        copy.copy_back_done(&[(p, p + len)]);
    }
    unregister(p, p as u64);
}
