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

/// Textures the host GPU wrote by a copy or resolve: their contents are on
/// the host, not in title memory, which stays as it was.
static HOST_WRITTEN: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);

/// A host copy or resolve writes `resource`.
pub(crate) fn host_written(resource: This) {
    let mut set = HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    set.get_or_insert_with(Default::default)
        .insert(resource as usize);
}

/// The title released a resource.
pub(crate) fn forget(resource: usize) {
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = map.as_mut() {
        map.remove(&resource);
    }
    let mut set = HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(set) = set.as_mut() {
        set.remove(&resource);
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
    let host_written = HOST_WRITTEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&(resource as usize)));
    // shortcut: a texture the host copied into keeps the host's contents
    // even if the title later writes its memory too.
    if host_written || !list.first_use(resource as usize) {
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

/// The copy buffer of one placed view [`alias`] keeps up to date: the
/// written texture's subresource footprints and the view texture's, which
/// lie at the same offsets.
struct Through {
    buffer: ID3D12Resource,
    parts: Vec<(D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
}

// SAFETY: a device-local buffer only lists record copies with.
unsafe impl Send for Through {}
// SAFETY: as above.
unsafe impl Sync for Through {}

/// The copy buffers of [`alias`], by the placed view's texture.
static THROUGH: Mutex<Option<HashMap<usize, Arc<Through>>>> = Mutex::new(None);

/// At most this many subresources (levels times layers) are copied.
const ALIAS_PARTS: u32 = 54;

/// Brings `placed`, the texture of a view the title placed in the memory
/// of `source` in another format (`crate::resource::alias_of`), up to date
/// with what the host wrote to `source`: every level and layer's texels are
/// copied as they are, through a buffer (the host copies between two
/// formats of one texel width in no other way). Recorded the first time the
/// list reads the view and again whenever the list moved `source` to
/// another state since (wrote it, or read it itself). Leaves `placed` in
/// the copy destination state. False if the copy cannot be made: the caller
/// fills the texture from title memory, as before.
/// Ported from fxceless/victory-port (GPL-3.0) `texture::alias`.
pub(crate) fn alias(list: &HostList, placed: This, source: This) -> bool {
    const TARGET_OR_UNORDERED: u32 = 0x4 | 0x8;
    const COPY_DEST: u32 = 0x400;
    const COPY_SOURCE: u32 = 0x800;
    let (Some(to), Some(from)) = (
        crate::resource::host_resource(placed),
        crate::resource::host_resource(source),
    ) else {
        return false;
    };
    let Some(host) = host() else { return false };
    let through = {
        let mut map = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
        let map = map.get_or_insert_with(HashMap::new);
        if let Some(through) = map.get(&(placed as usize)) {
            through.clone()
        } else {
            // SAFETY: live textures.
            let (of_from, of_to) = unsafe { (from.GetDesc(), to.GetDesc()) };
            // Levels times layers (a volume's slices are one part).
            let count = |d: &D3D12_RESOURCE_DESC| {
                let layers = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                    1
                } else {
                    u32::from(d.DepthOrArraySize)
                };
                u32::from(d.MipLevels) * layers
            };
            let parts = count(&of_from);
            if parts == 0 || parts > ALIAS_PARTS || parts != count(&of_to) {
                return false;
            }
            let mut rows =
                [(); 2].map(|()| vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); parts as usize]);
            let mut bytes = [0u64; 2];
            // SAFETY: plain queries; the out pointers hold `parts` layouts each.
            unsafe {
                host.device.GetCopyableFootprints(
                    &of_from,
                    0,
                    parts,
                    0,
                    Some(rows[0].as_mut_ptr()),
                    None,
                    None,
                    Some(&mut bytes[0]),
                );
                host.device.GetCopyableFootprints(
                    &of_to,
                    0,
                    parts,
                    0,
                    Some(rows[1].as_mut_ptr()),
                    None,
                    None,
                    Some(&mut bytes[1]),
                );
            }
            let alike = rows[0].iter().zip(&rows[1]).all(|(a, b)| {
                let (fa, fb) = (a.Footprint, b.Footprint);
                a.Offset == b.Offset
                    && (fa.Width, fa.Height, fa.Depth, fa.RowPitch)
                        == (fb.Width, fb.Height, fb.Depth, fb.RowPitch)
            });
            if bytes[0] == 0 || bytes[0] != bytes[1] || !alike {
                return false;
            }
            let Some(buffer) = host.default_buffer(bytes[0]) else {
                return false;
            };
            crate::host::name(&buffer, || {
                format!(
                    "alias copy {}x{} f{} to f{}",
                    of_from.Width, of_from.Height, of_from.Format.0, of_to.Format.0
                )
            });
            tracing::info!(
                view = ?placed,
                texture = ?source,
                width = of_from.Width,
                height = of_from.Height,
                parts,
                written_as = of_from.Format.0,
                read_as = of_to.Format.0,
                "a view placed in the memory of a texture the host writes, in another format: read from that texture by a copy on the host"
            );
            let [of_written, of_read] = rows;
            let through = Arc::new(Through {
                buffer,
                parts: of_written.into_iter().zip(of_read).collect(),
            });
            map.insert(placed as usize, through.clone());
            through
        }
    };
    let first = list.first_use(placed as usize);
    // The source's first use in the list records no barrier (its prelude
    // brings it to the state); a use in another way since the last copy
    // shows as a change of state.
    let mut before: Option<u32> = None;
    list.transition(source, COPY_SOURCE, None, |texture, mip, was, now| {
        let barrier = crate::host::transition_subresource(
            texture,
            mip,
            D3D12_RESOURCE_STATES(was as i32),
            D3D12_RESOURCE_STATES(now as i32),
        );
        // SAFETY: an open list and a live texture.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
        before = Some(before.unwrap_or(0) | was);
    });
    if !first && before.is_none() {
        return true;
    }
    crate::list::ensure_state(list, placed, COPY_DEST);
    let part = |texture: &ID3D12Resource, index: usize| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index as u32,
        },
    };
    let rows = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(&through.buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, read, written) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    #[cfg(feature = "diagnostics")]
    crate::draw::op_note(|| format!("alias copy of {source:?} into {placed:?}"));
    // SAFETY: an open list and live resources; the buffer is as big as the
    // footprints and rests in the common state between copies.
    unsafe {
        list.list
            .ResourceBarrier(&[crate::host::transition(&through.buffer, common, written)]);
        for (index, (of_written, _)) in through.parts.iter().enumerate() {
            list.list
                .CopyTextureRegion(&rows(of_written), 0, 0, 0, &part(from, index), None);
        }
        list.list
            .ResourceBarrier(&[crate::host::transition(&through.buffer, written, read)]);
        for (index, (_, of_read)) in through.parts.iter().enumerate() {
            list.list
                .CopyTextureRegion(&part(to, index), 0, 0, 0, &rows(of_read), None);
        }
        list.list
            .ResourceBarrier(&[crate::host::transition(&through.buffer, read, common)]);
    }
    list.keep(&through.buffer);
    // A draw that also writes the source needs it in that state again; the
    // next read of the alias then copies once more, as it must after a write.
    if let Some(before) = before
        && before & TARGET_OR_UNORDERED != 0
    {
        crate::list::ensure_state(list, source, before & TARGET_OR_UNORDERED);
    }
    true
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
}
