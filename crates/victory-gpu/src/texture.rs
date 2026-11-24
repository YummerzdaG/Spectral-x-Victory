//! Texture contents the title writes itself (decision 0007, "Texture
//! memory"): streamed pages, layout-library copies, movie frames, glyph
//! atlases. Such a texture lives in console memory in its tiled layout;
//! before a submission samples its host copy, the memory is detiled into a
//! staging buffer when its content changed, and the staging buffer is
//! copied into the host texture.
//!
//! "Changed" means a page of the memory was written since the last detiling
//! ([`crate::watch`]), in write-watched memory; in physical-page views,
//! which cannot be watched, a content hash of the whole memory at every
//! submission that samples it. A repeatedly changing texture bypasses the
//! hash for a short burst of full refreshes, then resumes checking.
//!
//! shortcut: a change detiles the whole texture, not the pages written.
//! Only textures read through descriptor tables are brought up to date
//! (directly indexed views are not known per draw); plane 0 is uploaded
//! (every mip and array slice), depth and stencil planes are not.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::{HostList, host};
use crate::object::This;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A texture's upload state: the staging buffer laid out as the host
/// texture's subresources, and what was last detiled.
pub(crate) struct Staging {
    buffer: ID3D12Resource,
    /// Its bytes.
    size: u64,
    data: *mut u8,
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    layout: victory_formats::texture::Layout,
    /// Mips per array slice.
    mips: u32,
    memory: *const u8,
    /// Original packed 16-bit format (86 or 115) when the host texture was
    /// widened to R8G8B8A8_UNORM, so detiled 2-byte texels expand into the
    /// 4-byte staging buffer.
    widened_from: Option<u32>,
    last: Mutex<Last>,
}

/// What a texture's staging buffer holds: its last observed write-watch
/// state or an unwatched snapshot.
#[derive(Default)]
struct Last {
    unwatched: Unwatched,
    asked: u64,
}

const CHANGES_BEFORE_BYPASS: u8 = 4;
const BYPASS_REFRESHES: u8 = 8;

/// Repeatedly rewritten textures, such as movie frames, gain nothing from
/// hashing each upload. Periodically check again in case the texture settles.
#[derive(Default)]
struct Unwatched {
    hash: Option<blake3::Hash>,
    changes: u8,
    bypass_left: u8,
}

#[derive(Debug, PartialEq, Eq)]
enum UnwatchedUpdate {
    Reuse,
    HashedDetile,
    UnhashedDetile,
}

impl Unwatched {
    fn update(&mut self, tiled: &[u8]) -> UnwatchedUpdate {
        if self.bypass_left != 0 {
            self.bypass_left -= 1;
            // Staging will contain unmeasured data, regardless of the old digest.
            self.hash = None;
            return UnwatchedUpdate::UnhashedDetile;
        }
        let hash = blake3::hash(tiled);
        let previous = self.hash.replace(hash);
        if previous == Some(hash) {
            self.changes = 0;
            return UnwatchedUpdate::Reuse;
        }
        if previous.is_some() {
            self.changes += 1;
            if self.changes == CHANGES_BEFORE_BYPASS {
                self.changes = 0;
                self.bypass_left = BYPASS_REFRESHES;
            }
        }
        UnwatchedUpdate::HashedDetile
    }
}

/// Room to read a watched texture's memory into, shared by all textures (a
/// buffer each would hold the sum of their sizes for good). Kept, already
/// touched, so refreshing does not fault its pages in again.
static SCRATCH: Mutex<Vec<u8>> = Mutex::new(Vec::new());

// SAFETY: the staging mapping is written only at submission, under
// `last`'s lock; the title memory is only read.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}

static STAGING: Mutex<Option<HashMap<usize, Arc<Staging>>>> = Mutex::new(None);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HostWrite {
    /// Write-watched memory: the write-watch asking when the host copy happened.
    Watched { start: usize, end: usize, asked: u64 },
    /// Non-watched memory (physical-page view): content hash at the host copy.
    Hashed {
        memory: usize,
        size: usize,
        hash: Option<blake3::Hash>,
    },
    /// Layout unknown or unsupported: keep host contents until released.
    Fixed,
}

/// Textures the host GPU wrote by a copy or resolve: their contents stay on
/// the host until the title writes their memory again.
static HOST_WRITTEN: Mutex<Option<HashMap<usize, HostWrite>>> = Mutex::new(None);

fn host_write_state(memory: *const u8, size: usize) -> HostWrite {
    let start = memory as usize;
    if let Some((now, _)) = crate::watch::writes(start, start + size, false) {
        return HostWrite::Watched {
            start,
            end: start + size,
            asked: now,
        };
    }
    let hash = committed(memory, size).then(|| {
        // SAFETY: committed memory of the texture's layout size.
        let tiled = unsafe { std::slice::from_raw_parts(memory, size) };
        blake3::hash(tiled)
    });
    HostWrite::Hashed {
        memory: start,
        size,
        hash,
    }
}

/// Whether `resource`'s host copy is still newer than its title memory.
fn still_host_written(resource: usize) -> bool {
    let state = HOST_WRITTEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|map| map.get(&resource).copied());
    let Some(state) = state else {
        return false;
    };
    let unchanged = match state {
        HostWrite::Fixed => true,
        HostWrite::Watched { start, end, asked } => crate::watch::writes(start, end, false)
            .is_none_or(|(_, written)| written.iter().all(|&(_, w)| w <= asked)),
        HostWrite::Hashed { memory, size, hash } => {
            if !committed(memory as *const u8, size) {
                true
            } else {
                // SAFETY: committed memory of the texture's layout size.
                let tiled = unsafe { std::slice::from_raw_parts(memory as *const u8, size) };
                hash == Some(blake3::hash(tiled))
            }
        }
    };
    if !unchanged {
        let mut map = HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(map) = map.as_mut()
            && map.get(&resource) == Some(&state)
        {
            map.remove(&resource);
        }
    }
    unchanged
}

/// A host copy or resolve writes `resource`.
pub(crate) fn host_written(resource: This) {
    if crate::resource::host_resource(resource).is_some_and(|t| !title_written(t)) {
        return;
    }
    let state = crate::resource::texture_memory(resource)
        .and_then(|(memory, desc)| {
            let layout = crate::resource::texture_layout(&desc)?.planes[0]
                .layout
                .clone();
            (!layout.desc.swizzle.xor()).then(|| host_write_state(memory, layout.size as usize))
        })
        .unwrap_or(HostWrite::Fixed);
    let mut map = HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    map.get_or_insert_with(HashMap::new)
        .insert(resource as usize, state);
}

/// The title released a resource.
pub(crate) fn forget(resource: usize) {
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = map.as_mut() {
        map.remove(&resource);
    }
    let mut host_written = HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(host_written) = host_written.as_mut() {
        host_written.remove(&resource);
    }
}

/// Whether `resource`'s host copy takes its contents from title memory:
/// a texture the host GPU does not render to or write.
pub(crate) fn title_written(texture: &ID3D12Resource) -> bool {
    const TARGET_DEPTH_UNORDERED: i32 = 0x7;
    // SAFETY: a live resource.
    unsafe { texture.GetDesc() }.Flags.0 & TARGET_DEPTH_UNORDERED == 0
}

/// Records, once per list, the copy of `resource`'s staging buffer into
/// its host copy, and the detiling that refreshes the staging buffer at
/// submission if the memory changed. Leaves the texture in the copy
/// destination state.
pub(crate) fn upload(list: &HostList, resource: This, texture: &ID3D12Resource) {
    if !list.first_use(resource as usize) || still_host_written(resource as usize) {
        return;
    }
    let Some(staging) = staging(resource, texture) else {
        return;
    };
    const COPY_DEST: u32 = 0x400;
    crate::list::ensure_state(list, resource, COPY_DEST);
    // The staging buffer lives as long as `staging`, which the deferred
    // refresh below holds until the list is reset.
    for (i, footprint) in staging.footprints.iter().enumerate() {
        #[cfg(feature = "diagnostics")]
        {
            let f = footprint.Footprint;
            // SAFETY: live resources.
            let (gpu, d) = unsafe { (staging.buffer.GetGPUVirtualAddress(), texture.GetDesc()) };
            let len = footprint_len(footprint, staging.rows[i], staging.size);
            list.note_read(
                || {
                    format!(
                        "texture upload {resource:?} ({}x{}x{} f{} mips {}) sub {i} of {} from staging {gpu:#x}+{:#x}: offset {:#x} {}x{}x{} pitch {}",
                        d.Width,
                        d.Height,
                        d.DepthOrArraySize,
                        d.Format.0,
                        d.MipLevels,
                        staging.footprints.len(),
                        staging.size,
                        footprint.Offset,
                        f.Width,
                        f.Height,
                        f.Depth,
                        f.RowPitch
                    )
                },
                (gpu + footprint.Offset, len),
            );
        }
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: i as u32,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(&staging.buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: *footprint,
            },
        };
        // SAFETY: an open list; both locations name live resources.
        unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
    // Once per submission however many of its lists sample the texture.
    list.defer_texture(staging);
}

/// GetCopyableFootprints may end the buffer at the last row's active bytes.
fn footprint_len(
    footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    rows: u32,
    buffer_size: u64,
) -> u64 {
    let f = footprint.Footprint;
    let pitched = u64::from(f.RowPitch) * u64::from(rows) * u64::from(f.Depth);
    pitched.min(buffer_size - footprint.Offset)
}

impl Staging {
    /// Detiles the texture memory into the staging buffer if it changed
    /// since the last time (and is mapped at all).
    pub(crate) fn refresh(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        let started = std::time::Instant::now();
        let read = self.refresh_now();
        let preparing = &crate::host::PREPARING;
        preparing[2].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        preparing[3].fetch_add(read as u64, Relaxed);
    }

    /// Returns the bytes of title memory read.
    fn refresh_now(&self) -> usize {
        let size = self.layout.size as usize;
        let start = self.memory as usize;
        let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        let last = &mut *last;
        if let Some((now, written)) = crate::watch::writes(start, start + size, false) {
            if last.asked != 0 && written.iter().all(|&(_, w)| w <= last.asked) {
                return 0;
            }
            // Read through the copy, which stands unmapped pages: memory of
            // big pools is too slow to ask page by page.
            let mut read = SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
            let more = size.saturating_sub(read.len());
            if read.try_reserve_exact(more).is_err() {
                // The texture stays as it was (and still asks to be
                // detiled): a failed allocation must not end the process.
                once!(size, "no room to read a texture's memory; not uploaded");
                return 0;
            }
            last.asked = now;
            last.unwatched = Unwatched::default();
            read.resize(size, 0);
            crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false);
            self.detile(&read);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexWatched, size as u64);
            return size;
        }
        if !committed(self.memory, size) {
            #[cfg(feature = "diagnostics")]
            tracing::debug!(
                memory = ?self.memory,
                size,
                desc = ?self.layout.desc,
                "a sampled texture's memory is not committed"
            );
            return 0;
        }
        // SAFETY: committed memory of the texture's layout size.
        let tiled = unsafe { std::slice::from_raw_parts(self.memory, size) };
        // The next watched upload must establish a fresh watch epoch.
        last.asked = 0;
        let update = last.unwatched.update(tiled);
        #[cfg(feature = "diagnostics")]
        if update != UnwatchedUpdate::UnhashedDetile {
            crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
        }
        if update != UnwatchedUpdate::Reuse {
            self.detile(tiled);
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                let counter = if update == UnwatchedUpdate::UnhashedDetile {
                    C::TexBypassed
                } else {
                    C::TexChanged
                };
                add(counter, size as u64);
            }
        }
        size
    }

    /// Detiles `tiled` (the texture's memory) into the staging buffer.
    fn detile(&self, tiled: &[u8]) {
        #[cfg(feature = "diagnostics")]
        if tracing::enabled!(tracing::Level::DEBUG) && tiled.iter().all(|&b| b == 0) {
            tracing::debug!(
                memory = ?self.memory,
                desc = ?self.layout.desc,
                "a sampled texture's memory is all zero (not streamed yet, or a failed BCPack read)"
            );
        }
        let mut packed = Vec::new();
        for (i, (footprint, &rows)) in self.footprints.iter().zip(&self.rows).enumerate() {
            let (mip, slice) = (i as u32 % self.mips, i as u32 / self.mips);
            let f = footprint.Footprint;
            let pitch = f.RowPitch as usize;
            let lines = rows as usize * f.Depth as usize;
            let len = if self.widened_from.is_some() && lines > 0 {
                // The last subresource allocation stops at the last row's used bytes.
                pitch * (lines - 1) + f.Width as usize * 4
            } else {
                pitch * lines
            };
            // #601: never past the staging buffer's end.
            let len = len.min(footprint_len(footprint, rows, self.size) as usize);
            // SAFETY: the subresource's part of the mapped staging buffer.
            let linear = unsafe {
                std::slice::from_raw_parts_mut(self.data.add(footprint.Offset as usize), len)
            };
            if let Err(e) = detile_subresource(
                &self.layout,
                tiled,
                mip,
                slice,
                linear,
                pitch,
                rows as usize,
                f.Depth as usize,
                self.widened_from,
                &mut packed,
            ) {
                tracing::warn!(?e, mip, slice, "texture not detiled");
                return;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn detile_subresource(
    layout: &victory_formats::texture::Layout,
    tiled: &[u8],
    mip: u32,
    slice: u32,
    linear: &mut [u8],
    row_pitch: usize,
    rows: usize,
    depth: usize,
    widened_from: Option<u32>,
    packed: &mut Vec<u8>,
) -> Result<(), victory_formats::texture::Error> {
    let Some(packed_format) = widened_from else {
        return layout.detile(tiled, mip, slice, linear, row_pitch, row_pitch * rows);
    };
    let width = layout
        .mips
        .get(mip as usize)
        .map_or(0, |m| m.width as usize);
    let packed_pitch = width * 2;
    let packed_plane = packed_pitch * rows;
    packed.resize(packed_plane * depth, 0);
    layout.detile(tiled, mip, slice, packed, packed_pitch, packed_plane)?;
    crate::resource::expand_packed16_rows(
        packed_format,
        width,
        rows * depth,
        packed,
        packed_pitch,
        linear,
        row_pitch,
    );
    Ok(())
}

/// Whether `[at, at + len)` is committed memory (streamed textures may be
/// unmapped until their pages arrive).
pub(crate) fn committed(at: *const u8, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut p = at as usize;
    let end = p + len;
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        if n == 0 || info.State != MEM_COMMIT {
            return false;
        }
        p = info.BaseAddress as usize + info.RegionSize;
    }
    true
}

/// The staging state of a title texture, made on first use.
fn staging(resource: This, texture: &ID3D12Resource) -> Option<Arc<Staging>> {
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    if let Some(s) = map.get(&(resource as usize)) {
        return Some(s.clone());
    }
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let Some(layout) = crate::resource::texture_layout(&desc).map(|t| t.planes[0].layout.clone())
    else {
        once!(
            ?desc,
            "texture contents without a console layout not uploaded"
        );
        return None;
    };
    if layout.desc.swizzle.xor() {
        once!(?desc, "texture contents in an XOR mode not uploaded");
        return None;
    }
    let host = host()?;
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let title_format = crate::resource::pc_format(desc.format);
    let widened_from = (d.Format.0 as u32 == crate::resource::RGBA8_UNORM
        && crate::resource::PACKED_16.contains(&title_format))
    .then_some(title_format);
    let count = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        u32::from(d.MipLevels)
    } else {
        u32::from(d.MipLevels) * u32::from(d.DepthOrArraySize)
    };
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut rows = vec![0u32; count as usize];
    let mut total = 0;
    // SAFETY: outputs for `count` subresources.
    unsafe {
        host.device.GetCopyableFootprints(
            &d,
            0,
            count,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        );
    }
    let (buffer, data) = host.upload_buffer(total)?;
    crate::host::name(&buffer, || {
        format!(
            "staging of {resource:?} {}x{}x{} f{}",
            d.Width, d.Height, d.DepthOrArraySize, d.Format.0
        )
    });
    tracing::debug!(?desc, total, "texture contents uploaded from title memory");
    let s = Arc::new(Staging {
        buffer,
        size: total,
        data,
        footprints,
        rows,
        layout,
        mips: u32::from(d.MipLevels),
        memory,
        widened_from,
        last: Mutex::default(),
    });
    map.insert(resource as usize, s.clone());
    Some(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::UnwatchedUpdate::*;
    use victory_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};

    #[test]
    fn detile_widened_packed16_expands_into_rgba8_staging() {
        for format in crate::resource::PACKED_16 {
            let desc = TextureDesc {
                dimension: Dimension::Tex2d,
                width: 17,
                height: 9,
                depth_or_array: 1,
                mips: 2,
                format,
                samples: 1,
                swizzle: Swizzle::SW_4KB_S,
            };
            let tex = Texture::new(&desc).unwrap();
            let layout = &tex.planes[0].layout;
            let mut tiled = vec![0u8; layout.size as usize];
            let mut expected_mips = Vec::new();

            for mip in 0..2u32 {
                let m = layout.mips[mip as usize];
                let row_bytes = m.width as usize * 2;
                let mut src_mip = vec![0u8; row_bytes * m.height as usize];
                for y in 0..m.height as usize {
                    for x in 0..m.width as usize {
                        let px = ((mip as u16 + 1) * 0x1111)
                            .wrapping_add((y as u16) * 0x0103 + x as u16);
                        let at = y * row_bytes + x * 2;
                        src_mip[at..at + 2].copy_from_slice(&px.to_le_bytes());
                    }
                }
                layout
                    .tile(&mut tiled, mip, 0, &src_mip, row_bytes, src_mip.len())
                    .unwrap();
                expected_mips.push(src_mip);
            }

            let mut packed = Vec::new();
            for (mip, src_mip) in expected_mips.iter().enumerate() {
                let m = layout.mips[mip];
                let width = m.width as usize;
                let rows = m.height as usize;
                let row_pitch = (width * 4).next_multiple_of(256);
                let exact_len = row_pitch * (rows - 1) + width * 4;
                let mut staging = vec![0x5au8; exact_len];
                detile_subresource(
                    layout,
                    &tiled,
                    mip as u32,
                    0,
                    &mut staging,
                    row_pitch,
                    rows,
                    1,
                    Some(format),
                    &mut packed,
                )
                .unwrap();
                for y in 0..rows {
                    let mut expected = vec![0u8; width * 4];
                    crate::resource::expand_packed16(
                        format,
                        &src_mip[y * width * 2..][..width * 2],
                        &mut expected,
                    );
                    assert_eq!(
                        &staging[y * row_pitch..][..width * 4],
                        &expected[..],
                        "format {format} mip {mip} row {y}"
                    );
                }
            }
        }
    }

    #[test]
    fn continuously_rewritten_texture_resumes_hash_checks_after_a_bounded_burst() {
        let mut state = Unwatched::default();
        for value in 0..=CHANGES_BEFORE_BYPASS {
            assert_eq!(state.update(&[value]), HashedDetile);
        }
        for _ in 0..BYPASS_REFRESHES {
            assert_eq!(state.update(&[0xff]), UnhashedDetile);
        }
        let old_content = [CHANGES_BEFORE_BYPASS];
        // A digest from before the burst cannot describe the current staging bytes.
        assert_eq!(state.update(&old_content), HashedDetile);
        assert_eq!(state.update(&old_content), Reuse);
    }

    #[test]
    fn unchanged_snapshot_interrupts_the_streak() {
        let mut state = Unwatched::default();
        for value in 0..=CHANGES_BEFORE_BYPASS + BYPASS_REFRESHES {
            assert_eq!(state.update(&[value]), HashedDetile);
            assert_eq!(state.update(&[value]), Reuse);
        }
    }

    #[test]
    fn upload_slice_stops_at_the_end_of_the_buffer() {
        // 10x6 RGBA8 with two mips. Mip 1 has three 20-byte rows at pitch 256.
        let mip = |offset, width, height| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: offset,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Width: width,
                Height: height,
                Depth: 1,
                RowPitch: 256,
                ..Default::default()
            },
        };
        let total = 1536 + 2 * 256 + 20;
        assert_eq!(footprint_len(&mip(0, 10, 6), 6, total), 1536);
        assert_eq!(footprint_len(&mip(1536, 5, 3), 3, total), 532);
    }

    #[test]
    fn host_written_clears_after_write_watched_memory_is_written() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let len = crate::watch::PAGE;
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let ptr = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                len,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as *mut u8;
        assert!(!ptr.is_null());
        let key = ptr as usize;
        let state = host_write_state(ptr, len);
        assert!(matches!(state, HostWrite::Watched { .. }));
        {
            let mut map = HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
            map.get_or_insert_with(HashMap::new).insert(key, state);
        }
        assert!(still_host_written(key), "untouched memory stays host-written");
        // SAFETY: committed page of ours.
        unsafe { ptr.write(0x42) };
        assert!(
            !still_host_written(key),
            "writing title memory clears host-written state"
        );
        assert!(!still_host_written(key));
        forget(key);
        // SAFETY: our allocation.
        unsafe { VirtualFree(ptr.cast(), 0, MEM_RELEASE) };
    }

    #[test]
    fn host_written_clears_after_non_watched_memory_changes() {
        let mut buf = vec![0x11u8; 256];
        let key = buf.as_ptr() as usize;
        let state = host_write_state(buf.as_ptr(), buf.len());
        assert!(matches!(state, HostWrite::Hashed { hash: Some(_), .. }));
        {
            let mut map = HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
            map.get_or_insert_with(HashMap::new).insert(key, state);
        }
        assert!(still_host_written(key), "unchanged bytes stay host-written");
        buf[0] = 0x22;
        assert!(
            !still_host_written(key),
            "changed title bytes clear host-written state"
        );
        assert!(!still_host_written(key));
        forget(key);
    }
}
