//! Presented frames written to PNG files, to see what reaches the screen:
//! with `VICTORY_CAPTURE=<folder>`, every frame whose number is a power of
//! two (the frames the log reports) is saved as `frame-<n>.png`, at half
//! size. Only in builds with diagnostics.

use std::path::PathBuf;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// The folder frames go to, if capturing.
pub(crate) fn folder() -> Option<&'static PathBuf> {
    static FOLDER: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    FOLDER
        .get_or_init(|| std::env::var_os("VICTORY_CAPTURE").map(PathBuf::from))
        .as_ref()
}

/// Frames listed in `VICTORY_CAPTURE_FRAMES` (comma-separated): saved
/// too, and their draws traced at debug level.
pub(crate) fn listed(n: u64) -> bool {
    static LIST: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        let list = std::env::var("VICTORY_CAPTURE_FRAMES").unwrap_or_default();
        list.split(',')
            .filter_map(|f| f.trim().parse().ok())
            .collect()
    })
    .contains(&n)
        || n == NEXT_BUSY.load(std::sync::atomic::Ordering::Relaxed)
}

/// `VICTORY_CAPTURE_BUSY=<draws>[,<count>[,<from>[,<settled>]]]`: the frame
/// after one that ran more than `<draws>` draws and dispatches on the host is
/// listed too (as if named in `VICTORY_CAPTURE_FRAMES`), up to `<count>`
/// times (default 2), every 8th frame, from frame `<from>` on (default 0)
/// and, with `<settled>` 1, only while no host pipeline is being made: the
/// world, whose frame numbers vary run to run, and whose first frames drop
/// the draws whose pipelines are still being made.
static NEXT_BUSY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// At the present of `frame`, after `ran` host draws and dispatches since
/// the last present: lists a later frame if `VICTORY_CAPTURE_BUSY` says so.
pub(crate) fn note_busy(frame: u64, ran: u64) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static SETTING: std::sync::OnceLock<Option<(u64, u64, u64, bool)>> = std::sync::OnceLock::new();
    static DONE: AtomicU64 = AtomicU64::new(0);
    static LAST: AtomicU64 = AtomicU64::new(0);
    let Some((draws, count, from, settled)) = *SETTING.get_or_init(|| {
        let v = std::env::var("VICTORY_CAPTURE_BUSY").ok()?;
        let mut it = v.split(',').map(|x| x.trim().parse::<u64>().ok());
        Some((
            it.next()??,
            it.next().flatten().unwrap_or(2),
            it.next().flatten().unwrap_or(0),
            it.next().flatten().is_some_and(|s| s != 0),
        ))
    }) else {
        return;
    };
    if ran > draws
        && frame >= from
        && (!settled || crate::pipeline::making() == 0)
        && DONE.load(Relaxed) < count
        && frame >= LAST.load(Relaxed) + 8
        && NEXT_BUSY.load(Relaxed) <= frame
    {
        NEXT_BUSY.store(frame + 1, Relaxed);
        LAST.store(frame + 1, Relaxed);
        DONE.fetch_add(1, Relaxed);
        tracing::info!(
            frame = frame + 1,
            ran,
            "VICTORY_CAPTURE_BUSY: capturing the next frame"
        );
    }
}

/// `VICTORY_CAPTURE_AFTER=<hash>[,<count>[,<skip>]]`: a draw or dispatch whose host
/// pipeline runs shader `<hash>` lists the frame after the one being built
/// (as `VICTORY_CAPTURE_BUSY` does), up to `<count>` times (default 3),
/// 8 frames apart: frames that surely run a pass (lighting, say), whatever
/// their number in this run.
pub(crate) fn note_ran(pipeline_name: &str) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static SETTING: std::sync::OnceLock<Option<(String, u64, u64)>> = std::sync::OnceLock::new();
    static DONE: AtomicU64 = AtomicU64::new(0);
    static LAST: AtomicU64 = AtomicU64::new(0);
    static FIRST: AtomicU64 = AtomicU64::new(0);
    let Some((hash, count, skip)) = SETTING.get_or_init(|| {
        let v = std::env::var("VICTORY_CAPTURE_AFTER").ok()?;
        let mut it = v.split(',');
        let hash = it.next()?.trim().to_ascii_lowercase();
        let mut num = || it.next().and_then(|c| c.trim().parse().ok());
        let count = num().unwrap_or(3);
        Some((hash, count, num().unwrap_or(0)))
    }) else {
        return;
    };
    if DONE.load(Relaxed) >= *count || !pipeline_name.contains(hash.as_str()) {
        return;
    }
    // `,<skip>`: only from `<skip>` frames after the shader first ran.
    let now = crate::queue::presented();
    let first = match FIRST.compare_exchange(0, now.max(1), Relaxed, Relaxed) {
        Ok(_) => now.max(1),
        Err(f) => f,
    };
    if now < first + skip {
        return;
    }
    let next = crate::queue::presented() + 2;
    if next >= LAST.load(Relaxed) + 8 && NEXT_BUSY.load(Relaxed) < next {
        NEXT_BUSY.store(next, Relaxed);
        LAST.store(next, Relaxed);
        DONE.fetch_add(1, Relaxed);
        tracing::info!(frame = next, hash = %hash, "VICTORY_CAPTURE_AFTER: capturing a frame");
    }
}

/// Whether frame `n` is saved.
pub(crate) fn wanted(n: u64) -> bool {
    folder().is_some() && (n.is_power_of_two() || listed(n))
}

/// Saves 8-bit RGBA or BGRA rows (`pitch` bytes apart) as frame `n`.
pub(crate) fn save(n: u64, width: u32, height: u32, pitch: usize, bgra: bool, rows: &[u8]) {
    save_as(&format!("frame-{n}"), width, height, pitch, bgra, rows);
}

/// Saves 8-bit RGBA or BGRA rows as `<name>.png`, at half size.
fn save_as(name: &str, width: u32, height: u32, pitch: usize, bgra: bool, rows: &[u8]) {
    let Some(folder) = folder() else { return };
    let (w, h) = ((width / 2).max(1), (height / 2).max(1));
    // Filter byte 0 per row, then RGB of every other pixel of every other row.
    let mut raw = Vec::with_capacity((w as usize * 3 + 1) * h as usize);
    for y in 0..h as usize {
        raw.push(0);
        let row = &rows[(2 * y).min(height as usize - 1) * pitch..];
        for x in 0..w as usize {
            let p = &row[(2 * x).min(width as usize - 1) * 4..][..3];
            if bgra {
                raw.extend([p[2], p[1], p[0]]);
            } else {
                raw.extend_from_slice(p);
            }
        }
    }
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = Vec::new();
    header.extend(w.to_be_bytes());
    header.extend(h.to_be_bytes());
    header.extend([8, 2, 0, 0, 0]); // 8-bit RGB
    chunk(&mut png, b"IHDR", &header);
    chunk(
        &mut png,
        b"IDAT",
        &miniz_oxide::deflate::compress_to_vec_zlib(&raw, 3),
    );
    chunk(&mut png, b"IEND", &[]);
    let path = folder.join(format!("{name}.png"));
    match std::fs::write(&path, png) {
        Ok(()) => tracing::info!(path = %path.display(), "frame saved"),
        Err(e) => tracing::warn!(error = %e, path = %path.display(), "frame not saved"),
    }
}

fn chunk(png: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    png.extend((data.len() as u32).to_be_bytes());
    let start = png.len();
    png.extend(kind);
    png.extend(data);
    let crc = crc32(&png[start..]);
    png.extend(crc.to_be_bytes());
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

/// Records a copy of `texture` (in the copy-source state) into a
/// readback buffer.
pub(crate) fn read_back(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
) -> Option<(ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)> {
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut total = 0;
    // SAFETY: a live texture; outputs for one subresource.
    unsafe {
        let desc = texture.GetDesc();
        device.GetCopyableFootprints(
            &desc,
            0,
            1,
            0,
            Some(&mut footprint),
            None,
            None,
            Some(&mut total),
        );
    }
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: total,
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
    // SAFETY: plain creation; an open list; locations naming live resources.
    unsafe {
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
            .ok()?;
        let buffer = buffer?;
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&buffer),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: footprint,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(texture),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        Some((buffer, footprint))
    }
}

/// Saves a frame read back by [`read_back`] (8-bit color only).
pub(crate) fn save_read_back(
    frame: u64,
    buffer: &ID3D12Resource,
    footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) {
    let f = footprint.Footprint;
    let bgra = match f.Format {
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => false,
        DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => true,
        other => {
            tracing::warn!(format = other.0, "frame not saved: not 8-bit color");
            return;
        }
    };
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy finished (every submission is waited for); the
    // mapping spans the footprint's rows.
    unsafe {
        if buffer.Map(0, None, Some(&mut data)).is_err() {
            return;
        }
        // The readback starts at offset zero. Its last row can end before a full pitch.
        let len = buffer.GetDesc().Width as usize;
        let rows = std::slice::from_raw_parts(data.cast::<u8>(), len);
        save(frame, f.Width, f.Height, f.RowPitch as usize, bgra, rows);
        buffer.Unmap(0, None);
    }
}

/// With `VICTORY_DUMP_TARGETS` set: title textures the frames listed in
/// `VICTORY_CAPTURE_FRAMES` render to or write, in first-use order, saved
/// at that frame's present as `frame-<n>-<i>-<resource>-<w>x<h>-f<format>.png`
/// (what each holds at the end of the frame; formats normalized to show
/// structure: floats scaled by their largest value, depth by its range).
/// The host copies are held: the title may release a target before the
/// frame is presented.
static TARGETS: std::sync::Mutex<Vec<(usize, std::sync::Arc<crate::resource::HostTexture>)>> =
    std::sync::Mutex::new(Vec::new());

fn dump_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| folder().is_some() && std::env::var_os("VICTORY_DUMP_TARGETS").is_some())
}

/// `VICTORY_SHOW_TARGET=<n>`: every frame shows the `n`th texture it
/// rendered to or wrote (first-use order, the `<i>` of a target dump's file
/// names) instead of what the title presents; frames with fewer targets show
/// the title's own picture. `VICTORY_SHOW_TARGET=busiest`: the displayable
/// target (8-bit, 10-bit or 16-bit float colour, 16:9, at least 1280 wide) bound
/// most often (render-target binds and UAV uses, not draws), usually a G-buffer layer
/// in a world frame. Only textures the swap chain copy can take (single-sampled 2D,
/// one mip level, one array slice) are shown, in either mode. A debugging
/// view: it shows a buffer as it is (a G-buffer layer unlit, say), not a
/// finished picture.
#[derive(Clone, Copy)]
pub(crate) enum Show {
    Index(usize),
    Busiest,
}

pub(crate) fn show_index() -> Option<Show> {
    static N: std::sync::OnceLock<Option<Show>> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        let v = std::env::var("VICTORY_SHOW_TARGET").ok()?;
        let v = v.trim();
        let show = if v.eq_ignore_ascii_case("busiest") {
            Show::Busiest
        } else {
            Show::Index(v.parse().ok()?)
        };
        tracing::warn!(
            target = v,
            "VICTORY_SHOW_TARGET: showing a render target instead of the title's picture"
        );
        Some(show)
    })
}

/// Binds (render-target binds and UAV uses) of each noted target this frame
/// (show mode `busiest`); not draws.
static HITS: std::sync::Mutex<Vec<(usize, u32)>> = std::sync::Mutex::new(Vec::new());

/// At the present of `frame` in show mode: the noted target to show, if the
/// frame has one. Clears the frame's list unless a dump still needs it.
pub(crate) fn shown(frame: u64) -> Option<std::sync::Arc<crate::resource::HostTexture>> {
    let show = show_index()?;
    let mut targets = TARGETS.lock().unwrap_or_else(|e| e.into_inner());
    let mut hits = HITS.lock().unwrap_or_else(|e| e.into_inner());
    if frame.is_power_of_two() && frame >= 256 {
        let list: Vec<String> = targets
            .iter()
            .enumerate()
            .map(|(i, (r, c))| {
                // SAFETY: a live resource.
                let d = unsafe { c.texture.GetDesc() };
                let n = hits.iter().find(|h| h.0 == *r).map_or(0, |h| h.1);
                format!("{i}: {}x{} f{} ({n} binds)", d.Width, d.Height, d.Format.0)
            })
            .collect();
        tracing::info!(frame, ?list, "VICTORY_SHOW_TARGET: this frame's targets");
    }
    let pick = match show {
        Show::Index(n) => targets
            .get(n)
            .filter(|(_, c)| {
                // SAFETY: a live resource.
                presentable(&unsafe { c.texture.GetDesc() })
            })
            .map(|(_, c)| c.clone()),
        Show::Busiest => targets
            .iter()
            .filter(|(_, c)| {
                // SAFETY: a live resource.
                let d = unsafe { c.texture.GetDesc() };
                presentable(&d)
                    && d.Width >= 1280
                    // Screen-shaped (16:9): not a shadow map, which is bound more often.
                    && d.Width * 9 == u64::from(d.Height) * 16
                    && matches!(d.Format.0, 9..=14 | 23..=25 | 27..=32 | 87 | 90 | 91)
            })
            .max_by_key(|(r, _)| hits.iter().find(|h| h.0 == *r).map_or(0, |h| h.1))
            .map(|(_, c)| c.clone()),
    };
    if !(dump_on() && listed(frame)) {
        targets.clear();
    }
    hits.clear();
    pick
}

/// Checks the resource shape required by the swap-chain copy.
fn presentable(d: &D3D12_RESOURCE_DESC) -> bool {
    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && d.MipLevels == 1
        && d.DepthOrArraySize == 1
        && d.SampleDesc.Count == 1
}

/// Notes a title texture the frame being built renders to or writes.
pub(crate) fn note_target(resource: crate::object::This) {
    if resource.is_null() {
        return;
    }
    let dumping = dump_on() && listed(crate::queue::presented() + 1);
    if !dumping && show_index().is_none() {
        return;
    }
    if show_index().is_some() {
        let mut hits = HITS.lock().unwrap_or_else(|e| e.into_inner());
        match hits.iter_mut().find(|h| h.0 == resource as usize) {
            Some(h) => h.1 += 1,
            None => hits.push((resource as usize, 1)),
        }
    }
    let mut targets = TARGETS.lock().unwrap_or_else(|e| e.into_inner());
    if !targets.iter().any(|&(r, _)| r == resource as usize)
        && let Some(copy) = crate::resource::host_copy(resource)
    {
        targets.push((resource as usize, copy));
    }
}

/// `VICTORY_SNAP_AT=<shader hash>,...`: in frames listed for capture, the
/// textures a draw or dispatch running one of those shaders reads (and the
/// targets it renders to) are copied just before it runs, and saved at the
/// frame's present as `snap-<frame>-<n>-<hash>-<resource>-<w>x<h>-f<format>.png`
/// (scaled as target dumps are). Target dumps show a texture at the end of
/// the frame, after the title may have cleared it for the next one; a
/// snapshot shows what the pass actually got.
pub(crate) fn snap_hash(hashes: &[String]) -> Option<String> {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let list = LIST.get_or_init(|| {
        std::env::var("VICTORY_SNAP_AT")
            .unwrap_or_default()
            .split(',')
            .map(|h| h.trim().to_ascii_lowercase())
            .filter(|h| !h.is_empty())
            .collect()
    });
    if list.is_empty() || folder().is_none() || !snap_frame() {
        return None;
    }
    // The first run of each named shader in the frame only.
    let hash = hashes.iter().find(|h| list.contains(h))?;
    let mut done = SNAPPED.lock().unwrap_or_else(|e| e.into_inner());
    if done.contains(hash) {
        return None;
    }
    done.push(hash.clone());
    let frame = crate::queue::presented() + 1;
    if !listed(frame)
        && let Some((gap, _)) = snap_every()
    {
        // The next frame `VICTORY_SNAP_EVERY` allows (the others of this
        // frame's named shaders still get theirs: SNAPPED is per frame).
        let next = NEXT_SNAP.load(std::sync::atomic::Ordering::Relaxed);
        if next <= frame {
            NEXT_SNAP.store(frame + gap, std::sync::atomic::Ordering::Relaxed);
            SNAP_FRAME.store(frame, std::sync::atomic::Ordering::Relaxed);
        }
    }
    Some(hash.clone())
}

/// `VICTORY_SNAP_EVERY=<gap>[,<from>]`: [`snap_hash`]'s passes are copied in
/// any frame from frame `<from>` on, at most once every `<gap>` frames (not
/// only in frames listed for capture), for passes that run in some frames
/// only; saved at that frame's present.
fn snap_every() -> Option<(u64, u64)> {
    static EVERY: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        let v = std::env::var("VICTORY_SNAP_EVERY").ok()?;
        let mut it = v.split(',').map(|x| x.trim().parse::<u64>().ok());
        Some((it.next()??.max(1), it.next().flatten().unwrap_or(0)))
    })
}
static NEXT_SNAP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The frame a `VICTORY_SNAP_EVERY` snapshot is being taken in.
static SNAP_FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the frame being built takes snapshots: listed for capture, or
/// allowed by `VICTORY_SNAP_EVERY`.
pub(crate) fn snap_frame() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let frame = crate::queue::presented() + 1;
    listed(frame)
        || snap_every().is_some_and(|(_, from)| {
            frame >= from && (NEXT_SNAP.load(Relaxed) <= frame || SNAP_FRAME.load(Relaxed) == frame)
        })
}

/// At every present: saves snapshots taken outside listed frames.
pub(crate) fn save_pending(frame: u64) {
    if listed(frame) {
        return;
    }
    let any = !SNAPS.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
        || !BUF_SNAPS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty();
    if any {
        save_snaps();
    } else {
        SNAPPED.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

/// The shaders [`snap_hash`] took a snapshot for since the last present.
static SNAPPED: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

type Snap = (String, ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT);
static SNAPS: std::sync::Mutex<Vec<Snap>> = std::sync::Mutex::new(Vec::new());

/// Records a copy of title texture `resource` as it is now on `list`, for
/// [`snap_hash`]'s pass running shader `hash`.
pub(crate) fn snapshot(list: &crate::host::HostList, hash: &str, resource: crate::object::This) {
    const COPY_SOURCE: u32 = 0x800;
    let Some(host) = crate::host::host() else {
        return;
    };
    let Some(texture) = crate::resource::host_resource(resource) else {
        return;
    };
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    if d.SampleDesc.Count > 1 || d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D {
        return;
    }
    let mut snaps = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
    if snaps.len() >= 64 {
        return;
    }
    // To the copy source and back: the op after the snapshot reads the
    // texture in the state it was bound in.
    let mut before = None;
    list.transition(resource, COPY_SOURCE, None, |t, sub, b, a| {
        before.get_or_insert(b);
        let barrier = crate::host::transition_subresource(
            t,
            sub,
            D3D12_RESOURCE_STATES(b as i32),
            D3D12_RESOURCE_STATES(a as i32),
        );
        // SAFETY: an open list and a live texture.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
    });
    let read = read_back(&host.device, &list.list, texture);
    if let Some(b) = before {
        crate::list::ensure_state(list, resource, b);
    }
    let Some((buffer, footprint)) = read else {
        return;
    };
    list.keep(&buffer);
    let name = format!(
        "snap-{}-{:02}-{hash}-{resource:?}-{}x{}-f{}",
        crate::queue::presented() + 1,
        snaps.len(),
        d.Width,
        d.Height,
        d.Format.0
    );
    tracing::info!(name, "snapshot recorded");
    snaps.push((name, buffer, footprint));
}

/// Pipeline statistics around the passes [`snap_hash`] names: a query heap
/// and its readback buffer, made once, and the passes queried this frame.
struct Stats {
    heap: ID3D12QueryHeap,
    readback: ID3D12Resource,
    names: Vec<String>,
}
// SAFETY: D3D12 objects are free-threaded; access goes through the mutex.
unsafe impl Send for Stats {}
static STATS: std::sync::Mutex<Option<Stats>> = std::sync::Mutex::new(None);
const STATS_MAX: u32 = 64;
const STATS_SIZE: u64 = size_of::<D3D12_QUERY_DATA_PIPELINE_STATISTICS>() as u64;

/// Starts a pipeline statistics query on `list` for pass `hash`.
pub(crate) fn stats_begin(list: &crate::host::HostList, hash: &str) -> Option<u32> {
    let host = crate::host::host()?;
    let mut stats = STATS.lock().unwrap_or_else(|e| e.into_inner());
    if stats.is_none() {
        let desc = D3D12_QUERY_HEAP_DESC {
            Type: D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS,
            Count: STATS_MAX,
            NodeMask: 0,
        };
        let mut heap: Option<ID3D12QueryHeap> = None;
        let rdesc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: STATS_SIZE * u64::from(STATS_MAX),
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
        let props = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            host.device.CreateQueryHeap(&desc, &mut heap).ok()?;
            host.device
                .CreateCommittedResource(
                    &props,
                    D3D12_HEAP_FLAG_NONE,
                    &rdesc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .ok()?;
        }
        *stats = Some(Stats {
            heap: heap?,
            readback: readback?,
            names: Vec::new(),
        });
    }
    let s = stats.as_mut()?;
    let i = s.names.len() as u32;
    if i >= STATS_MAX {
        return None;
    }
    s.names.push(hash.to_owned());
    // SAFETY: an open list and a live query heap.
    unsafe {
        list.list
            .BeginQuery(&s.heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, i)
    };
    Some(i)
}

/// Ends query `i` of [`stats_begin`] and resolves it into the readback buffer.
pub(crate) fn stats_end(list: &crate::host::HostList, i: u32) {
    let stats = STATS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = stats.as_ref() else { return };
    // SAFETY: an open list, a live heap and buffer; the slot was begun on it.
    unsafe {
        list.list
            .EndQuery(&s.heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, i);
        list.list.ResolveQueryData(
            &s.heap,
            D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            i,
            1,
            &s.readback,
            u64::from(i) * STATS_SIZE,
        );
    }
}

/// At a present: logs the statistics queried this frame.
fn save_stats() {
    let mut stats = STATS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = stats.as_mut() else { return };
    let names = std::mem::take(&mut s.names);
    if names.is_empty() {
        return;
    }
    let mut data = std::ptr::null_mut();
    // SAFETY: every submission has run; the buffer holds STATS_MAX records.
    unsafe {
        if s.readback.Map(0, None, Some(&mut data)).is_err() {
            return;
        }
        let records = std::slice::from_raw_parts(
            data.cast::<D3D12_QUERY_DATA_PIPELINE_STATISTICS>(),
            STATS_MAX as usize,
        );
        for (name, r) in names.iter().zip(records) {
            tracing::info!(
                pass = name,
                ia_prims = r.IAPrimitives,
                vs = r.VSInvocations,
                clip_in = r.CInvocations,
                clip_out = r.CPrimitives,
                ps = r.PSInvocations,
                cs = r.CSInvocations,
                "pipeline statistics"
            );
        }
        s.readback.Unmap(0, None);
    }
}

type BufSnap = (String, ID3D12Resource, usize);
static BUF_SNAPS: std::sync::Mutex<Vec<BufSnap>> = std::sync::Mutex::new(Vec::new());

/// As [`snapshot`], for a small buffer view (`len` bytes of title memory
/// at `address`): its host copy just before the pass runs is logged as
/// floats at the present, next to what title memory held when the pass was
/// recorded.
pub(crate) fn snapshot_buffer(list: &crate::host::HostList, hash: &str, address: u64, len: u64) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let len = len.min(256);
    let Some(shadow) = crate::shadow::find(address, len) else {
        return;
    };
    let floats = |b: &[u8]| -> Vec<f32> {
        b.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    // SAFETY: the range lies in a title buffer (found above).
    let title = unsafe { std::slice::from_raw_parts(address as *const u8, len as usize) };
    let name = format!(
        "bufsnap-{}-{hash}-{address:#x}+{len:#x}",
        crate::queue::presented() + 1
    );
    tracing::info!(name, title = ?floats(title), "buffer snapshot: title memory at record time");
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 256,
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
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: plain creation; an open list naming live buffers.
    unsafe {
        if host
            .device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
            .is_err()
        {
            return;
        }
        let Some(buffer) = buffer else { return };
        list.transition_buffer(&shadow, 0x800);
        list.list
            .CopyBufferRegion(&buffer, 0, &shadow.buffer, shadow.offset(address), len);
        list.keep(&buffer);
        BUF_SNAPS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((name, buffer, len as usize));
    }
}

/// At a present: saves the snapshots recorded since the last one.
fn save_snaps() {
    save_stats();
    for (name, buffer, len) in
        std::mem::take(&mut *BUF_SNAPS.lock().unwrap_or_else(|e| e.into_inner()))
    {
        let mut data = std::ptr::null_mut();
        // SAFETY: every submission has run; the buffer holds `len` bytes.
        unsafe {
            if buffer.Map(0, None, Some(&mut data)).is_err() {
                continue;
            }
            let b = std::slice::from_raw_parts(data.cast::<u8>(), len);
            let host: Vec<f32> = b
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            tracing::info!(name, ?host, "buffer snapshot: host copy as the pass ran");
            buffer.Unmap(0, None);
        }
    }
    let snaps = std::mem::take(&mut *SNAPS.lock().unwrap_or_else(|e| e.into_inner()));
    SNAPPED.lock().unwrap_or_else(|e| e.into_inner()).clear();
    for (name, buffer, footprint) in snaps {
        let f = footprint.Footprint;
        let mut data = std::ptr::null_mut();
        // SAFETY: every submission has run; the mapping spans the footprint's rows.
        unsafe {
            if buffer.Map(0, None, Some(&mut data)).is_err() {
                continue;
            }
            let pitch = f.RowPitch as usize;
            let rows = std::slice::from_raw_parts(data.cast::<u8>(), pitch * f.Height as usize);
            match to_rgba(
                f.Format.0 as u32,
                f.Width as usize,
                f.Height as usize,
                pitch,
                rows,
            ) {
                Some(rgba) => save_as(&name, f.Width, f.Height, f.Width as usize * 4, false, &rgba),
                None => tracing::info!(format = f.Format.0, name, "snapshot not saved: format"),
            }
            buffer.Unmap(0, None);
        }
    }
}

/// At the present of frame `frame`: saves the noted targets.
pub(crate) fn dump_targets(frame: u64) {
    save_snaps();
    use std::sync::atomic::Ordering::Relaxed;
    let targets = std::mem::take(&mut *TARGETS.lock().unwrap_or_else(|e| e.into_inner()));
    let Some(host) = crate::host::host() else {
        return;
    };
    for (i, (resource, copy)) in targets.iter().enumerate() {
        let texture = &copy.texture;
        // SAFETY: a live resource.
        let d = unsafe { texture.GetDesc() };
        if d.SampleDesc.Count > 1 || d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D {
            continue;
        }
        // Every submission has run; the dump's list moves it there and back.
        let state = copy.state.load(Relaxed);
        dump_one(
            host,
            texture,
            state,
            frame,
            i,
            *resource as crate::object::This,
            &d,
        );
    }
}

fn dump_one(
    host: &crate::host::Host,
    texture: &ID3D12Resource,
    state: u32,
    frame: u64,
    i: usize,
    resource: crate::object::This,
    d: &D3D12_RESOURCE_DESC,
) {
    let Ok(list) = host.new_list() else { return };
    let state = D3D12_RESOURCE_STATES(crate::host::legal_state(texture, state) as i32);
    let copy = D3D12_RESOURCE_STATE_COPY_SOURCE;
    // SAFETY: an open list of ours and a live texture.
    let read = unsafe {
        if state != copy {
            list.list
                .ResourceBarrier(&[crate::host::transition(texture, state, copy)]);
        }
        let read = read_back(&host.device, &list.list, texture);
        if state != copy {
            list.list
                .ResourceBarrier(&[crate::host::transition(texture, copy, state)]);
        }
        read
    };
    list.close();
    host.execute(&[&list]);
    let Some((buffer, footprint)) = read else {
        return;
    };
    let f = footprint.Footprint;
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy finished; the mapping spans the footprint's rows.
    unsafe {
        if buffer.Map(0, None, Some(&mut data)).is_err() {
            return;
        }
        let pitch = f.RowPitch as usize;
        let rows = std::slice::from_raw_parts(data.cast::<u8>(), buffer.GetDesc().Width as usize);
        if let Some(rgba) = to_rgba(
            f.Format.0 as u32,
            f.Width as usize,
            f.Height as usize,
            pitch,
            rows,
        ) {
            let name = format!(
                "frame-{frame}-{i:02}-{resource:?}-{}x{}-f{}",
                d.Width, d.Height, d.Format.0
            );
            save_as(&name, f.Width, f.Height, f.Width as usize * 4, false, &rgba);
        } else {
            tracing::info!(format = f.Format.0, ?resource, "target not dumped: format");
        }
        buffer.Unmap(0, None);
    }
}

fn half(h: u16) -> f32 {
    let (sign, exp, man) = (
        (h >> 15) as u32,
        ((h >> 10) & 0x1f) as i32,
        (h & 0x3ff) as f32,
    );
    let v = match exp {
        0 => man * 2f32.powi(-24),
        31 => f32::INFINITY,
        e => (1.0 + man / 1024.0) * 2f32.powi(e - 15),
    };
    if sign == 1 { -v } else { v }
}

/// A float packed in `bits` with a 5-bit exponent and `man` mantissa bits
/// (the 11- and 10-bit floats of R11G11B10).
fn small_float(bits: u32, man: u32) -> f32 {
    let (exp, m) = ((bits >> man) & 0x1f, (bits & ((1 << man) - 1)) as f32);
    match exp {
        0 => m / (1 << man) as f32 * 2f32.powi(-14),
        31 => f32::INFINITY,
        e => (1.0 + m / (1 << man) as f32) * 2f32.powi(e as i32 - 15),
    }
}

/// Rows of a host format as 8-bit RGBA: 8-bit color as is, everything else
/// as channel values scaled so the largest finite one is white (single
/// channels: lowest black, highest white, as grey). `None` for formats not
/// handled.
fn to_rgba(format: u32, w: usize, h: usize, pitch: usize, rows: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(w * h * 4);
    let px = |x: usize, y: usize, n: usize| &rows[y * pitch + x * n..][..n];
    let u16_at = |b: &[u8], i: usize| u16::from_le_bytes([b[2 * i], b[2 * i + 1]]);
    let u32_at =
        |b: &[u8], i: usize| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap_or([0; 4]));
    // Channel values as floats, then scaled.
    type Decode = Box<dyn Fn(&[u8]) -> [f32; 3]>;
    let (n, decode): (usize, Decode) = match format {
        27..=32 => {
            for y in 0..h {
                for x in 0..w {
                    let p = px(x, y, 4);
                    out.extend([p[0], p[1], p[2], 255]);
                }
            }
            return Some(out);
        }
        // B8G8R8A8 and B8G8R8X8 (89 is R10G10B10_XR_BIAS_A2, below).
        87 | 88 | 90..=93 => {
            for y in 0..h {
                for x in 0..w {
                    let p = px(x, y, 4);
                    out.extend([p[2], p[1], p[0], 255]);
                }
            }
            return Some(out);
        }
        23..=25 | 89 => (
            4,
            Box::new(move |b| {
                let v = u32_at(b, 0);
                [
                    (v & 0x3ff) as f32,
                    (v >> 10 & 0x3ff) as f32,
                    (v >> 20 & 0x3ff) as f32,
                ]
            }),
        ),
        26 => (
            4,
            Box::new(move |b| {
                let v = u32_at(b, 0);
                [
                    small_float(v & 0x7ff, 6),
                    small_float(v >> 11 & 0x7ff, 6),
                    small_float(v >> 22, 5),
                ]
            }),
        ),
        9..=10 => (
            8,
            Box::new(move |b| [half(u16_at(b, 0)), half(u16_at(b, 1)), half(u16_at(b, 2))]),
        ),
        11..=14 => (
            8,
            Box::new(move |b| [0, 1, 2].map(|i| f32::from(u16_at(b, i)))),
        ),
        33..=34 => (
            4,
            Box::new(move |b| [half(u16_at(b, 0)), half(u16_at(b, 1)), 0.0]),
        ),
        1..=2 => (
            16,
            Box::new(move |b| [0, 1, 2].map(|i| f32::from_bits(u32_at(b, i)))),
        ),
        15..=16 => (
            8,
            Box::new(move |b| {
                [
                    f32::from_bits(u32_at(b, 0)),
                    f32::from_bits(u32_at(b, 1)),
                    0.0,
                ]
            }),
        ),
        35..=38 => (
            4,
            Box::new(move |b| [f32::from(u16_at(b, 0)), f32::from(u16_at(b, 1)), 0.0]),
        ),
        48..=52 => (
            2,
            Box::new(move |b| [f32::from(b[0]), f32::from(b[1]), 0.0]),
        ),
        // Single channels (and depth planes): shown as grey.
        39..=43 => (4, Box::new(move |b| [f32::from_bits(u32_at(b, 0)); 3])),
        19..=22 => (8, Box::new(move |b| [f32::from_bits(u32_at(b, 0)); 3])),
        44..=47 => (4, Box::new(move |b| [(u32_at(b, 0) & 0xff_ffff) as f32; 3])),
        53..=54 => (2, Box::new(move |b| [half(u16_at(b, 0)); 3])),
        55..=59 => (2, Box::new(move |b| [f32::from(u16_at(b, 0)); 3])),
        60..=65 => (1, Box::new(move |b| [f32::from(b[0]); 3])),
        _ => return None,
    };
    let values: Vec<[f32; 3]> = (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .map(|(x, y)| decode(px(x, y, n)))
        .collect();
    // Tiny targets (exposure, luminance): their values, as floats.
    if w * h <= 16 && matches!(format, 1..=2 | 9..=11 | 15..=16 | 26 | 33..=34 | 39..=41 | 53..=54)
    {
        let raw: Vec<[f32; 4]> = (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .map(|(x, y)| {
                let b = px(x, y, n);
                match format {
                    1..=2 => [0, 1, 2, 3].map(|i| f32::from_bits(u32_at(b, i))),
                    9..=11 => [0, 1, 2, 3].map(|i| half(u16_at(b, i))),
                    _ => {
                        let v = decode(b);
                        [v[0], v[1], v[2], 0.0]
                    }
                }
            })
            .collect();
        tracing::info!(format, ?raw, "tiny target values");
    }
    let grey = matches!(format, 19..=22 | 39..=47 | 53..=65);
    let finite = values.iter().flatten().copied().filter(|v| v.is_finite());
    let (low, high) = if grey {
        finite.fold((f32::MAX, f32::MIN), |(l, h), v| (l.min(v), h.max(v)))
    } else {
        (0.0, finite.fold(0.0f32, f32::max))
    };
    let range = (high - low).max(1e-20);
    tracing::info!(format, low, high, "target values");
    for v in values {
        let c = v.map(|c| (((c - low) / range).clamp(0.0, 1.0) * 255.0) as u8);
        out.extend([c[0], c[1], c[2], 255]);
    }
    Some(out)
}

/// Pixels per side of the grid [`probe`] reads.
const GRID: u32 = 4;
/// Bytes between the grid's pixels in the readback buffer (placement
/// alignment).
const SLOT: u64 = 512;

/// Records copies of a grid of pixels of `texture` (8-bit color, in the
/// copy-source state) into a readback buffer, to tell black frames.
/// The presenter keeps `readback` across frames and waits for each copy
/// before reading it or recording the next probe.
pub(crate) fn probe<'a>(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
    readback: &'a mut Option<ID3D12Resource>,
) -> Option<&'a ID3D12Resource> {
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    if !matches!(d.Format.0, 27..=29 | 87 | 90 | 91) {
        return None;
    }
    if readback.is_none() {
        *readback = new_probe_buffer(device);
    }
    let buffer = readback.as_ref()?;
    // SAFETY: an open list and locations naming live resources.
    unsafe {
        for i in 0..GRID * GRID {
            let (x, y) = (
                (2 * (i % GRID) + 1) * d.Width as u32 / (2 * GRID),
                (2 * (i / GRID) + 1) * d.Height / (2 * GRID),
            );
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(buffer),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: SLOT * u64::from(i),
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: d.Format,
                            Width: 1,
                            Height: 1,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            let pixel = D3D12_BOX {
                left: x,
                top: y,
                front: 0,
                right: x + 1,
                bottom: y + 1,
                back: 1,
            };
            list.CopyTextureRegion(&to, 0, 0, 0, &from, Some(&pixel));
        }
    }
    Some(buffer)
}

fn new_probe_buffer(device: &ID3D12Device) -> Option<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: SLOT * u64::from(GRID * GRID),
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
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: a plain readback buffer in the copy-destination state.
    unsafe {
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
            .ok()?;
    }
    buffer
}

/// Whether every pixel [`probe`] read is (near) black.
pub(crate) fn black(buffer: &ID3D12Resource) -> bool {
    let mut data = std::ptr::null_mut();
    // SAFETY: the copies finished (every submission is waited for).
    unsafe {
        if buffer.Map(0, None, Some(&mut data)).is_err() {
            return false;
        }
        let bytes =
            std::slice::from_raw_parts(data.cast::<u8>(), (SLOT * u64::from(GRID * GRID)) as usize);
        let level = bytes
            .chunks(SLOT as usize)
            .flat_map(|pixel| pixel[..3].iter().copied())
            .max()
            .unwrap_or(0);
        buffer.Unmap(0, None);
        let mut levels = LEVELS.lock().unwrap_or_else(|e| e.into_inner());
        if levels.len() == 12 {
            levels.pop_front();
        }
        levels.push_back(level);
        level < 8
    }
}

/// The brightest probed channel of the last frames, oldest first: a fade
/// darkens over several, a glitch drops at once.
static LEVELS: std::sync::Mutex<std::collections::VecDeque<u8>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());

pub(crate) fn recent_levels() -> Vec<u8> {
    let levels = LEVELS.lock().unwrap_or_else(|e| e.into_inner());
    levels.iter().copied().collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn crc_matches_the_png_check_value() {
        assert_eq!(super::crc32(b"IEND"), 0xae42_6082);
    }

    #[test]
    fn swap_copy_requires_one_single_sampled_2d_subresource() {
        let mut d = super::D3D12_RESOURCE_DESC {
            Dimension: super::D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            MipLevels: 1,
            DepthOrArraySize: 1,
            SampleDesc: super::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        };
        assert!(super::presentable(&d));
        d.MipLevels = 4;
        assert!(!super::presentable(&d));
        d.MipLevels = 1;
        d.DepthOrArraySize = 2;
        assert!(!super::presentable(&d));
        d.DepthOrArraySize = 1;
        d.SampleDesc.Count = 4;
        assert!(!super::presentable(&d));
        d.SampleDesc.Count = 1;
        d.Dimension = super::D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        assert!(!super::presentable(&d));
    }

    /// R16G16B16A16_UNORM is integers, not half floats; 89 is 10:10:10:2,
    /// not B8G8R8A8.
    #[test]
    fn unorm16_and_xr_bias_targets_decode_as_their_formats() {
        // Red 0x8000 (a half-float -0), green 0x4000, blue 0.
        let unorm16 = [0x00, 0x80, 0x00, 0x40, 0, 0, 0xff, 0xff];
        assert_eq!(
            super::to_rgba(11, 1, 1, 8, &unorm16),
            Some(vec![255, 127, 0, 255])
        );
        // Red 0x3ff, green 0x1ff, blue 0, alpha 3.
        let xr = (0x3ffu32 | 0x1ff << 10 | 3 << 30).to_le_bytes();
        assert_eq!(
            super::to_rgba(89, 1, 1, 4, &xr),
            Some(vec![255, 127, 0, 255])
        );
        // B8G8R8A8 still swaps to RGBA.
        assert_eq!(
            super::to_rgba(87, 1, 1, 4, &[1, 2, 3, 4]),
            Some(vec![3, 2, 1, 255])
        );
    }
}
