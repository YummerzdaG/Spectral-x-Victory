//! The BVH window's host side (PORTPort/DESIGN_raytracing.md, stage 2):
//! the title memory that holds acceleration structures, as translated
//! ray-tracing programs read it by address (`victory_shader`'s
//! `emit::lower::window`).
//!
//! The builder thunks (victory-hle `bvhlog`) register every structure the
//! title builds, rehydrates or copies, sized by its header. Its bytes are
//! copied from title memory into the arena, one CPU-visible buffer, when
//! the list that made the structure is submitted. Each host view heap views
//! the arena at one reserved slot; a range table (title start, bytes, arena
//! offset) tells programs where each structure is. A structure registered
//! again (a top level rebuilt each frame, a refit) is copied again; a new
//! one over an old one's title memory replaces it.
//!
//! shortcut: the arena is a ring: a new structure takes the room after the
//! last one, and structures it overlaps are dropped (read as zeros until
//! registered again). shortcut: the copy runs at submission while earlier
//! submissions may still read the same arena bytes (a structure refit in
//! place can be read half old, half new); the builder of stage 3 writes on
//! the GPU in order instead.
//!
//! `VICTORY_BVH_WINDOW=0` turns it off: programs that need the window are
//! then refused, as before the window existed. `VICTORY_BVH_WINDOW_MB` sets
//! the arena's size (default 512).

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::host::{HostList, host};

/// Whether the window is on (`VICTORY_BVH_WINDOW`, default on).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_BVH_WINDOW").map_or(true, |v| v != "0"))
}

/// The most entries the translated lookup searches (2^STEPS - 1 besides the
/// sentinel).
const MAX_ENTRIES: usize = (1 << victory_shader::emit::BVH_WINDOW_STEPS) - 1;

/// The largest structure taken (the title's largest asks for 25.7 MB).
const MAX_STRUCTURE: u64 = 64 << 20;

struct Arena {
    buffer: ID3D12Resource,
    data: *mut u8,
    len: u32,
}

// SAFETY: the mapping is written at submission under the registry's
// ordering (one submitting thread), the buffer itself is free-threaded.
unsafe impl Send for Arena {}
// SAFETY: as above.
unsafe impl Sync for Arena {}

fn arena() -> Option<&'static Arena> {
    static ARENA: OnceLock<Option<Arena>> = OnceLock::new();
    ARENA
        .get_or_init(|| {
            let mb: u64 = std::env::var("VICTORY_BVH_WINDOW_MB")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(512)
                .clamp(16, 4000);
            let len = mb << 20;
            let (buffer, data) = host()?.shared_buffer(len)?;
            crate::host::name(&buffer, || format!("BVH window arena {mb} MiB"));
            // SAFETY: the mapping covers `len` bytes.
            unsafe { data.write_bytes(0, len as usize) };
            tracing::info!(target: "bvh", mb, "BVH window arena");
            Some(Arena {
                buffer,
                data,
                len: len as u32,
            })
        })
        .as_ref()
}

/// A structure's place: title bytes and arena offset.
#[derive(Clone, Copy)]
struct Entry {
    len: u64,
    at: u32,
}

#[derive(Default)]
struct Registry {
    /// By title start.
    entries: BTreeMap<u64, Entry>,
    /// Where the next structure goes in the arena.
    next: u32,
    /// Bumped on every change; the table made for it.
    version: u64,
    table: Option<(u64, Table)>,
    registered: u64,
    dropped: u64,
}

/// A range table made for one registry version and arena slot.
struct Table {
    buffer: ID3D12Resource,
    gpu: u64,
    slot: u32,
}

impl Registry {
    /// Places the title range `[start, start + len)` in an arena of
    /// `arena_len` bytes: its offset. Older structures over the same title
    /// memory, or over the arena room it takes, are dropped; the same range
    /// again keeps its room.
    fn insert(&mut self, start: u64, len: u64, arena_len: u32) -> u32 {
        let len32 = len as u32;
        let end = start + len;
        // Entries never overlap, so their ends are in order too.
        let over: Vec<u64> = self
            .entries
            .range(..end)
            .rev()
            .take_while(|(s, e)| **s + e.len > start)
            .map(|(s, _)| *s)
            .collect();
        if let [only] = over[..]
            && only == start
            && self.entries[&start].len == len
        {
            // Rebuilt or refit in place: the same arena room.
            return self.entries[&start].at;
        }
        for s in over {
            self.entries.remove(&s);
        }
        let mut at = self.next.next_multiple_of(256);
        if u64::from(at) + len > u64::from(arena_len) {
            at = 0;
        }
        // Arena room the new structure takes: structures there are dropped.
        let (lo, hi) = (at, at + len32);
        let before = self.entries.len();
        self.entries.retain(|_, e| e.at + e.len as u32 <= lo || e.at >= hi);
        self.dropped += (before - self.entries.len()) as u64;
        if self.entries.len() >= MAX_ENTRIES {
            // The oldest: the first in arena order after the new one.
            if let Some((&s, _)) = self.entries.iter().min_by_key(|(_, e)| e.at.wrapping_sub(hi)) {
                self.entries.remove(&s);
                self.dropped += 1;
            }
        }
        self.next = hi;
        self.entries.insert(start, Entry { len, at });
        at
    }
}

static REGISTRY: Mutex<Option<Registry>> = Mutex::new(None);

fn registry<R>(f: impl FnOnce(&mut Registry) -> R) -> R {
    let mut r = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
    f(r.get_or_insert_with(Registry::default))
}

/// The title range `[start, start + len)` and the title bytes to copy there
/// from `source` (the same address, or a copy's source).
fn place(list: &HostList, start: u64, len: u64, source: u64) {
    let Some(a) = arena() else { return };
    if len == 0 || len > MAX_STRUCTURE || len > u64::from(a.len) || start >> 40 != 0 {
        return;
    }
    // The fill reads through the kernel at submission (unmapped pages read
    // as zeros); asking VirtualQuery here would cost milliseconds a
    // structure in the title's big pools.
    registry(|r| {
        let at = r.insert(start, len, a.len);
        r.version += 1;
        r.registered += 1;
        if r.registered.is_power_of_two() && r.registered >= 16 {
            tracing::info!(
                target: "bvh",
                registered = r.registered,
                live = r.entries.len(),
                dropped = r.dropped,
                "BVH window structures"
            );
        }
        // SAFETY: `at + len` lies in the arena's mapping.
        let dst = unsafe { a.data.add(at as usize) };
        list.defer_fill(dst, source as *const u8, len as usize);
    });
}

/// `XboxBvh4Header` fields of the structure at `va`: its title range
/// (the parent table may come first), if the header is one.
pub(crate) fn header_range(va: u64) -> Option<(u64, u64)> {
    let mut h = [0u8; 64];
    if va == 0 || va % 256 != 0 || va >> 47 != 0 || !crate::host::read_into(va as *const u8, &mut h) {
        return None;
    }
    let word = |k: usize| u32::from_le_bytes(h[4 * k..4 * k + 4].try_into().unwrap());
    let (flags, nodes, parents) = (word(0), word(1), word(14) as i32);
    // XDXR version 6 (the title's), and a size.
    if flags & 0xFF != 6 || nodes == 0 {
        return None;
    }
    let end = va + 64 * (u64::from(nodes) + 1);
    let start = if parents < 0 {
        va.checked_sub(u64::from(parents.unsigned_abs()))? & !255
    } else {
        va
    };
    Some((start, end - start))
}

/// The structure the builder writes over `[start, start + len)` (at the
/// list's submission, before this copy).
pub(crate) fn place_range(list: &HostList, start: u64, len: u64) {
    if enabled() {
        place(list, start, len, start);
    }
}

/// The title built, refit or rehydrated the structure whose header is at
/// `va`, in `list`.
pub fn made(list: *mut u8, va: u64) -> bool {
    if !enabled() {
        return false;
    }
    let Some(hl) = crate::list::host_list(list as crate::object::This) else {
        return false;
    };
    match header_range(va) {
        Some((start, len)) => {
            place(&hl, start, len, start);
            true
        }
        None => false,
    }
}

/// The title copied the structure at `src` to `dst` in `list`.
pub fn copied(list: *mut u8, dst: u64, src: u64) -> bool {
    if !enabled() {
        return false;
    }
    let Some(hl) = crate::list::host_list(list as crate::object::This) else {
        return false;
    };
    match header_range(src) {
        Some((start, len)) => {
            let ahead = src - start;
            let Some(to) = dst.checked_sub(ahead) else {
                return false;
            };
            place(&hl, to, len, start);
            true
        }
        None => false,
    }
}

/// The range table for the current registry, held by `list` (so it lives
/// while lists that bound it may run): its host GPU address.
fn table(list: &HostList, arena_slot: u32) -> Option<u64> {
    registry(|r| {
        if let Some((v, kept)) = &r.table
            && *v == r.version
            && kept.slot == arena_slot
        {
            list.keep(&kept.buffer);
            return Some(kept.gpu);
        }
        let n = r.entries.len() + 1;
        let mut words = vec![0u32; 4 + 4 * n];
        words[0] = n as u32;
        words[1] = arena_slot;
        // Entry 0, the sentinel, stays all zeros.
        for (k, (&start, e)) in r.entries.iter().enumerate() {
            let at = 4 * (k + 2);
            words[at..at + 4].copy_from_slice(&[
                start as u32,
                (start >> 32) as u32,
                e.len as u32,
                e.at,
            ]);
        }
        let bytes = (words.len() * 4) as u64;
        let (buffer, data) = host()?.upload_buffer(bytes)?;
        crate::host::name(&buffer, || format!("BVH window table v{}", r.version));
        // SAFETY: the mapping holds `bytes`.
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), data, bytes as usize) };
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        list.keep(&buffer);
        if let Some((_, old)) = r.table.replace((
            r.version,
            Table {
                buffer,
                gpu,
                slot: arena_slot,
            },
        )) {
            crate::host::retire(old.buffer);
        }
        Some(gpu)
    })
}

/// Makes `at` a raw view of the whole arena.
pub(crate) fn make_arena_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) -> bool {
    let (Some(a), Some(h)) = (arena(), host()) else {
        return false;
    };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: 0,
                NumElements: a.len / 4,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
            },
        },
    };
    // SAFETY: a slot of a live heap and a live buffer.
    unsafe { h.device.CreateShaderResourceView(&a.buffer, Some(&desc), at) };
    true
}

/// For a dispatch of a program that reads the window with view heap `heap`
/// bound: the host GPU addresses of the range table and the heap's
/// acceleration-structure address table.
pub(crate) fn bind(list: &HostList, heap: &crate::descriptor::host::HostHeap) -> Option<(u64, u64)> {
    let slot = heap.bvh_arena_slot()?;
    Some((table(list, slot)?, heap.bvh_as_table_gpu()?))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arena_of(r: &Registry) -> Vec<(u64, u64, u32)> {
        r.entries.iter().map(|(&s, e)| (s, e.len, e.at)).collect()
    }

    #[test]
    fn structures_take_arena_room_in_turn_and_keep_it_when_rebuilt() {
        let mut r = Registry::default();
        assert_eq!(r.insert(0xD5_0000_0000, 0x1000, 0x10000), 0);
        assert_eq!(r.insert(0x7_0000_0100, 0x180, 0x10000), 0x1000);
        // The next one starts on 256 bytes.
        assert_eq!(r.insert(0x7_0001_0000, 0x100, 0x10000), 0x1200);
        // The same range again (a top level rebuilt each frame): same room.
        assert_eq!(r.insert(0xD5_0000_0000, 0x1000, 0x10000), 0);
        assert_eq!(r.entries.len(), 3);
    }

    #[test]
    fn a_structure_over_older_ones_replaces_them() {
        let mut r = Registry::default();
        r.insert(0x1000, 0x100, 0x10000);
        r.insert(0x1100, 0x100, 0x10000);
        r.insert(0x1300, 0x100, 0x10000);
        // Covers the second and touches the first's last byte.
        let at = r.insert(0x10FF & !0xFF, 0x200, 0x10000);
        assert_eq!(at, 0x300);
        assert_eq!(arena_of(&r), vec![(0x1000, 0x200, 0x300), (0x1300, 0x100, 0x200)]);
        // Another size at the same start is a new structure.
        let at = r.insert(0x1300, 0x80, 0x10000);
        assert_eq!(at, 0x500);
        assert_eq!(arena_of(&r), vec![(0x1000, 0x200, 0x300), (0x1300, 0x80, 0x500)]);
    }

    #[test]
    fn the_arena_wraps_and_drops_what_it_overwrites() {
        let mut r = Registry::default();
        for k in 0..4u64 {
            assert_eq!(r.insert(0x10_0000 * (k + 1), 0x400, 0x1000), (k * 0x400) as u32);
        }
        // No room left: back to the start, over the oldest.
        assert_eq!(r.insert(0x50_0000, 0x500, 0x1000), 0);
        assert_eq!(
            arena_of(&r),
            vec![(0x30_0000, 0x400, 0x800), (0x40_0000, 0x400, 0xC00), (0x50_0000, 0x500, 0)]
        );
        assert_eq!(r.dropped, 2);
    }

    #[test]
    fn a_header_gives_the_structure_s_range_with_its_parent_table() {
        let mut memory = vec![0u8; 0x1000];
        let va = (memory.as_mut_ptr() as u64 + 0x400) & !255;
        let at = (va - memory.as_ptr() as u64) as usize;
        let mut header = |flags: u32, nodes: u32, parents: i32| {
            memory[at..at + 4].copy_from_slice(&flags.to_le_bytes());
            memory[at + 4..at + 8].copy_from_slice(&nodes.to_le_bytes());
            memory[at + 56..at + 60].copy_from_slice(&parents.to_le_bytes());
            header_range(va)
        };
        // 3 nodes after the header, parents 0x80 bytes before it.
        assert_eq!(header(0x8000_0006, 3, -0x80), Some((va - 0x100, 0x200)));
        assert_eq!(header(0x0000_0006, 3, 0x40), Some((va, 0x100)));
        // Not an XDXR version 6 header, or empty.
        assert_eq!(header(0x8000_0005, 3, 0), None);
        assert_eq!(header(0x8000_0006, 0, 0), None);
        assert_eq!(header_range(va + 4), None);
    }
}
