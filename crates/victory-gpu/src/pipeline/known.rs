//! Every pipeline the title has ever created, kept on disk
//! (`VICTORY_PIPELINE_BOOK=1`), and their host pipelines made ahead of a run
//! (`victory make-pipelines`), so that a draw that asks for one finds it
//! made: in the files a run loads from (`super::ahead`, with
//! `VICTORY_SAMPLER_ORDER=1`), and in the driver's own cache on disk.
//!
//! The title creates 84,000 pipelines while it loads and draws with some
//! 2,000 of them; which ones is known from earlier runs (`library`), and
//! those are made during loading. One met for the first time (a place never
//! seen, or everything after a change of the translator or of the driver) is
//! compiled when a draw wants it. Making all of them in the running title
//! (`VICTORY_EARLY_ALL=1`) ended it inside the driver's compiler; made here,
//! a compiler that crashes or hangs ends a child process, costs that pipeline
//! alone and is named in `warm-bad.txt`. What a run leaves out or is told
//! not to build (`super::make::never_made`) is not made here either.
//!
//! A pipeline made again for the target formats bound at its draw
//! (`super::make::for_formats`) is written down like one the title created:
//! its formats are known only at that draw.
//!
//! Two files beside the library, both only ever added to (a torn end is cut
//! off): `known-shaders.bin` (stage, hash, length, container) and
//! `known-pipelines.bin` (length, then the key, the shaders' stages and
//! hashes, and the graphics state). They hold the title's own code: they stay
//! in the cache folder.

use std::collections::{HashMap, HashSet};
use std::ffi::CString;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::PCSTR;

use super::Shader;
use super::host::{GraphicsState, HostPipeline};

const SHADERS: &str = "known-shaders.bin";
const PIPELINES: &str = "known-pipelines.bin";
/// Stages by their number in the files.
const STAGES: [&str; 8] =
    ["vertex", "pixel", "domain", "hull", "geometry", "compute", "amplification", "mesh"];

/// `VICTORY_PIPELINE_BOOK=1`: the pipelines the title creates are kept.
fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_BOOK").is_some_and(|v| v == "1"))
}

struct Book {
    dir: PathBuf,
    keys: HashSet<[u8; 16]>,
    shaders: HashSet<[u8; 32]>,
    /// Not yet written: shaders, then pipelines.
    new: [Vec<u8>; 2],
    added: usize,
}

static BOOK: OnceLock<Option<Mutex<Book>>> = OnceLock::new();

fn book() -> Option<&'static Mutex<Book>> {
    BOOK.get_or_init(|| {
        let dir = super::library::folder().filter(|_| on())?;
        std::fs::create_dir_all(&dir).ok()?;
        let mut keys = HashSet::new();
        let mut shaders = HashSet::new();
        let ends = [
            walk_shaders(&dir, |_, hash, _, _| {
                shaders.insert(hash);
            }),
            walk_pipelines(&dir, |_, bytes| {
                keys.extend(bytes.first_chunk::<16>().copied());
            }),
        ];
        for (file, end) in [SHADERS, PIPELINES].iter().zip(ends) {
            let path = dir.join(file);
            if std::fs::metadata(&path).is_ok_and(|m| m.len() > end)
                && let Ok(f) = std::fs::OpenOptions::new().write(true).open(&path)
            {
                let _ = f.set_len(end);
            }
        }
        tracing::info!(pipelines = keys.len(), shaders = shaders.len(), "title pipelines known from earlier runs");
        let spawned = std::thread::Builder::new().name("victory-known".into()).spawn(|| {
            loop {
                std::thread::sleep(std::time::Duration::from_secs(2));
                flush();
            }
        });
        spawned.ok()?;
        Some(Mutex::new(Book { dir, keys, shaders, new: Default::default(), added: 0 }))
    })
    .as_ref()
}

/// The title created a pipeline (or a draw had one made again for the
/// formats bound, `super::make::for_formats`).
pub(super) fn note(key: &str, shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) {
    let Some(book) = book() else { return };
    let mut id = [0u8; 16];
    for (at, b) in id.iter_mut().enumerate() {
        *b = key.get(2 * at..2 * at + 2).and_then(|x| u8::from_str_radix(x, 16).ok()).unwrap_or(0);
    }
    let mut book = book.lock().unwrap_or_else(|e| e.into_inner());
    if shaders.is_empty() || !book.keys.insert(id) {
        return;
    }
    for s in shaders {
        if book.shaders.insert(s.full) {
            let new = &mut book.new[0];
            new.push(stage_number(s.stage));
            new.extend(s.full);
            new.extend((s.container.len() as u32).to_le_bytes());
            new.extend(&s.container);
        }
    }
    let entry = entry(id, shaders, graphics);
    book.new[1].extend((entry.len() as u32).to_le_bytes());
    book.new[1].extend(entry);
    book.added += 1;
}

fn stage_number(stage: &str) -> u8 {
    STAGES.iter().position(|&x| x == stage).unwrap_or(0) as u8
}

/// A pipeline as `known-pipelines.bin` holds it ([`parse`] reads it back):
/// its key, its shaders' stages and hashes, and its graphics state if it has
/// one.
fn entry(id: [u8; 16], shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) -> Vec<u8> {
    let mut entry = id.to_vec();
    entry.push(shaders.len() as u8);
    for s in shaders {
        entry.push(stage_number(s.stage));
        entry.extend(s.full);
    }
    entry.push(u8::from(graphics.is_some()));
    if let Some(g) = graphics {
        g.put(&mut entry);
    }
    entry
}

/// Writes what was noted.
fn flush() {
    let Some(Some(book)) = BOOK.get() else { return };
    let (dir, new, added) = {
        let mut book = book.lock().unwrap_or_else(|e| e.into_inner());
        if book.added == 0 {
            return;
        }
        (book.dir.clone(), std::mem::take(&mut book.new), std::mem::take(&mut book.added))
    };
    for (file, bytes) in [SHADERS, PIPELINES].iter().zip(&new) {
        let written = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join(file))
            .and_then(|mut f| f.write_all(bytes));
        if let Err(e) = written {
            tracing::warn!(error = %e, file, "title pipelines not written down");
            return;
        }
    }
    tracing::info!(pipelines = added, "title pipelines written down");
}

/// Calls `f` with each container's stage, hash, place and length; where the
/// last whole one ends.
fn walk_shaders(dir: &Path, mut f: impl FnMut(u8, [u8; 32], u64, u32)) -> u64 {
    let Ok(file) = std::fs::File::open(dir.join(SHADERS)) else { return 0 };
    let len = file.metadata().map_or(0, |m| m.len());
    let mut file = std::io::BufReader::new(file);
    let mut at = 0;
    let mut head = [0u8; 37];
    while file.read_exact(&mut head).is_ok() {
        let size = u32::from_le_bytes([head[33], head[34], head[35], head[36]]);
        if at + 37 + u64::from(size) > len || file.seek_relative(i64::from(size)).is_err() {
            break;
        }
        let mut hash = [0; 32];
        hash.copy_from_slice(&head[1..33]);
        f(head[0], hash, at + 37, size);
        at += 37 + u64::from(size);
    }
    at
}

/// Calls `f` with each pipeline's number and entry; where the last whole one
/// ends.
fn walk_pipelines(dir: &Path, mut f: impl FnMut(usize, &[u8])) -> u64 {
    let bytes = std::fs::read(dir.join(PIPELINES)).unwrap_or_default();
    let (mut at, mut n) = (0, 0);
    while let Some(head) = bytes.get(at..at + 4) {
        let size = u32::from_le_bytes([head[0], head[1], head[2], head[3]]) as usize;
        let Some(entry) = bytes.get(at + 4..at + 4 + size) else { break };
        f(n, entry);
        (at, n) = (at + 4 + size, n + 1);
    }
    at as u64
}

/// How many pipelines are known in `dir`.
pub fn count(dir: &Path) -> usize {
    let mut n = 0;
    walk_pipelines(dir, |_, _| n += 1);
    n
}

/// The key of each pipeline known in `dir`, as the early list has it.
pub fn keys(dir: &Path) -> Vec<String> {
    let mut all = Vec::new();
    walk_pipelines(dir, |_, e| {
        all.push(e.get(..16).unwrap_or_default().iter().map(|b| format!("{b:02x}")).collect());
    });
    all
}

/// What pipelines made ahead depend on besides the title's: the translator
/// with its settings, the driver, and with `VICTORY_SAMPLER_ORDER=1` the
/// kept order of static sampler states (its generation is part of every
/// library name). The host is opened first: what the device says is part of
/// the translator's settings.
pub fn fingerprint() -> String {
    let host = crate::host::host();
    crate::descriptor::host::probe_view_limit();
    let mut h = blake3::Hasher::new();
    h.update(&crate::shader_cache::translation());
    if let Some(host) = host {
        h.update(&host.driver().to_le_bytes());
        crate::sampler_order::start(&host.device);
    }
    h.update(crate::sampler_order::salt().as_bytes());
    h.finalize().to_hex()[..16].to_owned()
}

/// For `victory make-pipelines`, in every process of it and before anything
/// else: the translations of earlier runs are in `shaders`, the kept order
/// of static sampler states in `pipelines`, and what this process makes
/// stays out of the runs' library and early list (`library::make_ahead`).
pub fn use_caches(pipelines: PathBuf, shaders: PathBuf) {
    crate::shader_cache::use_shader_cache(shaders);
    super::library::make_ahead();
    super::library::use_pipeline_cache(pipelines);
}

/// Whether what `victory make-pipelines` makes is kept in files a run loads
/// from (`super::ahead`): only under the kept order of static sampler states
/// (`VICTORY_SAMPLER_ORDER=1`), since each such pipeline is stored by one
/// process and loaded by another. Otherwise it is the driver's own cache
/// that keeps it.
pub fn keeps() -> bool {
    crate::sampler_order::on()
}

/// Where the files of pipelines made ahead go, and the first number free
/// there.
pub fn files() -> Option<(PathBuf, u32)> {
    let dir = super::ahead::folder()?;
    let next = super::ahead::next_number(&dir);
    Some((dir, next))
}

/// Before the processes that make pipelines start, in the one that starts
/// them: every static sampler state the shaders of `dir`'s book bring is
/// listed in the kept order (`crate::sampler_order`), in the book's order.
/// Processes that each added states as they met them would each number them
/// their own way; with the list whole they all take it as it is
/// ([`take_sampler_states_as_listed`]). The translations are read on
/// `threads` threads; the states are listed on this one. How many shaders
/// were read, and the states listed before and now.
pub fn list_sampler_states(dir: &Path, threads: usize) -> (usize, usize, usize) {
    let Some(host) = crate::host::host().filter(|_| crate::sampler_order::on()) else {
        return (0, 0, 0);
    };
    crate::descriptor::host::probe_view_limit();
    crate::sampler_order::start(&host.device);
    let before = crate::sampler_order::listed();
    let mut places = Vec::new();
    walk_shaders(dir, |_, _, at, len| places.push((at, len)));
    let states: Vec<OnceLock<Vec<D3D12_STATIC_SAMPLER_DESC>>> = places.iter().map(|_| OnceLock::new()).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads.clamp(1, 64).min(places.len()) {
            s.spawn(|| {
                let Ok(mut file) = std::fs::File::open(dir.join(SHADERS)) else { return };
                loop {
                    let n = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let (Some(&(at, len)), Some(slot)) = (places.get(n), states.get(n)) else { return };
                    let mut container = vec![0; len as usize];
                    if file.seek(SeekFrom::Start(at)).is_err() || file.read_exact(&mut container).is_err() {
                        continue;
                    }
                    if let Ok(shader) = crate::shader_cache::host_shader(&container) {
                        let _ = slot.set(
                            shader
                                .static_samplers
                                .iter()
                                .map(|s| super::host::static_sampler(s, 0, D3D12_SHADER_VISIBILITY_ALL))
                                .collect(),
                        );
                    }
                }
            });
        }
    });
    for states in states.iter().filter_map(OnceLock::get) {
        crate::sampler_order::register(&host.device, states);
    }
    (places.len(), before, crate::sampler_order::listed())
}

/// In a process that makes pipelines beside others: the kept order of static
/// sampler states is taken as listed ([`list_sampler_states`] ran before).
/// A pipeline that brings a state not listed is not made and counted
/// ([`unlisted`]).
pub fn take_sampler_states_as_listed() {
    crate::sampler_order::take_as_listed();
}

/// Pipelines not made because they brought a static sampler state the list
/// did not hold ([`take_sampler_states_as_listed`]); none is expected.
pub fn unlisted() -> u64 {
    crate::sampler_order::unlisted()
}

/// At the end of a process that makes pipelines: those it made, written as
/// file `number` of the folder [`files`] gave. How many, and the bytes.
pub fn keep(number: u32) -> std::io::Result<(usize, usize)> {
    let dir = super::ahead::folder().ok_or_else(|| std::io::Error::other("no pipeline cache folder"))?;
    super::library::keep_ahead(&dir, number)
}

/// What came of a pipeline [`make`] was at.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Came {
    /// It has a host pipeline.
    Made,
    /// The host or the translator refused it (as in a run).
    Refused,
    /// A run never makes it (`super::make::never_made`): not asked of the driver.
    LeftOut,
}

/// Makes the host pipelines of those of `which` (numbers in the file). They
/// stay in this process's library ([`keep`] writes them out) and in the
/// driver's cache on disk. `each` is told the number before, and what came
/// of it after, with the milliseconds it took.
pub fn make(dir: &Path, which: &[usize], mut each: impl FnMut(usize, Option<(f64, Came)>)) {
    // The host first, as in a run: what the device says is part of the
    // translations' key.
    let _ = crate::host::host();
    crate::descriptor::host::probe_view_limit();
    let mut places = HashMap::new();
    walk_shaders(dir, |stage, hash, at, len| {
        places.insert(hash, (stage, at, len));
    });
    let Ok(mut file) = std::fs::File::open(dir.join(SHADERS)) else { return };
    let wanted: HashSet<usize> = which.iter().copied().collect();
    let mut entries = HashMap::new();
    walk_pipelines(dir, |n, bytes| {
        if wanted.contains(&n) {
            entries.insert(n, bytes.to_vec());
        }
    });
    let mut read = |hash: &[u8; 32]| {
        let &(_, at, len) = places.get(hash)?;
        let mut bytes = vec![0; len as usize];
        file.seek(SeekFrom::Start(at)).ok()?;
        file.read_exact(&mut bytes).ok()?;
        Some(bytes)
    };
    for n in which {
        let Some(entry) = entries.get(n) else { continue };
        each(*n, None);
        let began = std::time::Instant::now();
        let came = match parse(entry, &mut read) {
            Some((shaders, _)) if super::make::never_made(&shaders) => Came::LeftOut,
            Some((shaders, g)) if HostPipeline::new(&shaders, g.as_deref()).is_some() => Came::Made,
            _ => Came::Refused,
        };
        each(*n, Some((began.elapsed().as_secs_f64() * 1e3, came)));
    }
}

#[allow(clippy::type_complexity)]
fn parse(
    entry: &[u8],
    read: &mut impl FnMut(&[u8; 32]) -> Option<Vec<u8>>,
) -> Option<(Vec<Arc<Shader>>, Option<Box<GraphicsState>>)> {
    let mut rest = entry.get(16..)?;
    let (&count, after) = rest.split_first()?;
    rest = after;
    let mut shaders = Vec::new();
    for _ in 0..count {
        let (head, after) = rest.split_first_chunk::<33>()?;
        rest = after;
        let mut hash = [0; 32];
        hash.copy_from_slice(&head[1..]);
        shaders.push(super::shader(STAGES.get(usize::from(head[0]))?, &read(&hash)?));
    }
    let (&graphics, rest) = rest.split_first()?;
    let g = match graphics {
        0 => None,
        _ => Some(Box::new(GraphicsState::get(rest)?)),
    };
    Some((shaders, g))
}

/// Calls `$f` with each number of a graphics state but its input elements',
/// as a place of 32 bits, in one order.
macro_rules! numbers {
    ($g:expr, $f:ident) => {{
        $f!($g.blend.AlphaToCoverageEnable.0);
        $f!($g.blend.IndependentBlendEnable.0);
        for t in &mut $g.blend.RenderTarget {
            $f!(t.BlendEnable.0);
            $f!(t.LogicOpEnable.0);
            $f!(t.SrcBlend.0);
            $f!(t.DestBlend.0);
            $f!(t.BlendOp.0);
            $f!(t.SrcBlendAlpha.0);
            $f!(t.DestBlendAlpha.0);
            $f!(t.BlendOpAlpha.0);
            $f!(t.LogicOp.0);
            $f!(t.RenderTargetWriteMask);
        }
        $f!($g.sample_mask);
        $f!($g.rasterizer.FillMode.0);
        $f!($g.rasterizer.CullMode.0);
        $f!($g.rasterizer.FrontCounterClockwise.0);
        $f!($g.rasterizer.DepthBias);
        $f!($g.rasterizer.DepthClipEnable.0);
        $f!($g.rasterizer.MultisampleEnable.0);
        $f!($g.rasterizer.AntialiasedLineEnable.0);
        $f!($g.rasterizer.ForcedSampleCount);
        $f!($g.rasterizer.ConservativeRaster.0);
        $f!($g.depth.DepthEnable.0);
        $f!($g.depth.DepthWriteMask.0);
        $f!($g.depth.DepthFunc.0);
        $f!($g.depth.StencilEnable.0);
        $f!($g.depth.StencilReadMask);
        $f!($g.depth.StencilWriteMask);
        for face in [&mut $g.depth.FrontFace, &mut $g.depth.BackFace] {
            $f!(face.StencilFailOp.0);
            $f!(face.StencilDepthFailOp.0);
            $f!(face.StencilPassOp.0);
            $f!(face.StencilFunc.0);
        }
        $f!($g.strip_cut.0);
        $f!($g.topology.0);
        $f!($g.targets.NumRenderTargets);
        for format in &mut $g.targets.RTFormats {
            $f!(format.0);
        }
        $f!($g.depth_format.0);
        $f!($g.samples.Count);
        $f!($g.samples.Quality);
    }};
}

impl GraphicsState {
    /// The state as bytes.
    fn put(&self, out: &mut Vec<u8>) {
        out.push(u8::from(self.depth_bounds));
        for f in [self.rasterizer.DepthBiasClamp, self.rasterizer.SlopeScaledDepthBias] {
            out.extend(f.to_le_bytes());
        }
        let mut plain = GraphicsState {
            blend: self.blend,
            sample_mask: self.sample_mask,
            rasterizer: self.rasterizer,
            depth: self.depth,
            strip_cut: self.strip_cut,
            topology: self.topology,
            targets: self.targets,
            depth_format: self.depth_format,
            samples: self.samples,
            ..Default::default()
        };
        macro_rules! write {
            ($x:expr) => {
                out.extend(($x as u32).to_le_bytes())
            };
        }
        numbers!(plain, write);
        out.push(self.inputs.len() as u8);
        for (e, name) in self.inputs.iter().zip(&self.names) {
            let name = name.as_bytes();
            out.push(name.len() as u8);
            out.extend(name);
            for v in [
                e.SemanticIndex,
                e.Format.0 as u32,
                e.InputSlot,
                e.AlignedByteOffset,
                e.InputSlotClass.0 as u32,
                e.InstanceDataStepRate,
            ] {
                out.extend(v.to_le_bytes());
            }
        }
    }

    fn get(bytes: &[u8]) -> Option<GraphicsState> {
        let mut g = GraphicsState::default();
        let (&bounds, mut rest) = bytes.split_first()?;
        g.depth_bounds = bounds != 0;
        let mut next = || {
            let (head, after) = rest.split_first_chunk::<4>()?;
            rest = after;
            Some(u32::from_le_bytes(*head))
        };
        g.rasterizer.DepthBiasClamp = f32::from_bits(next()?);
        g.rasterizer.SlopeScaledDepthBias = f32::from_bits(next()?);
        macro_rules! read {
            ($x:expr) => {
                $x = next()? as _
            };
        }
        numbers!(g, read);
        let (&count, mut rest) = rest.split_first()?;
        let mut elements = Vec::new();
        for _ in 0..count {
            let (&len, after) = rest.split_first()?;
            let (name, after) = after.split_at_checked(usize::from(len))?;
            let (numbers, after) = after.split_first_chunk::<24>()?;
            rest = after;
            let mut v = [0u32; 6];
            for (v, b) in v.iter_mut().zip(numbers.chunks_exact(4)) {
                *v = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
            elements.push((CString::new(name).ok()?, v));
        }
        g.names = elements.iter().map(|e| e.0.clone()).collect();
        g.inputs = g
            .names
            .iter()
            .zip(&elements)
            .map(|(name, (_, v))| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                SemanticIndex: v[0],
                Format: DXGI_FORMAT(v[1] as i32),
                InputSlot: v[2],
                AlignedByteOffset: v[3],
                InputSlotClass: D3D12_INPUT_CLASSIFICATION(v[4] as i32),
                InstanceDataStepRate: v[5],
            })
            .collect();
        Some(g)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_state_comes_back_as_it_was() {
        let mut g = GraphicsState { sample_mask: 7, depth_bounds: true, ..Default::default() };
        g.rasterizer.DepthBias = -3;
        g.rasterizer.SlopeScaledDepthBias = 1.25;
        g.blend.RenderTarget[3].RenderTargetWriteMask = 5;
        g.depth.StencilReadMask = 9;
        g.targets.NumRenderTargets = 2;
        g.targets.RTFormats[1] = DXGI_FORMAT_R8_UNORM;
        g.depth_format = DXGI_FORMAT_D32_FLOAT;
        g.names = vec![CString::new("POSITION").unwrap(), CString::new("T").unwrap()];
        g.inputs = g
            .names
            .iter()
            .enumerate()
            .map(|(n, name)| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                SemanticIndex: n as u32,
                Format: DXGI_FORMAT_R32G32_FLOAT,
                InputSlot: 2,
                AlignedByteOffset: D3D12_APPEND_ALIGNED_ELEMENT,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                InstanceDataStepRate: 4,
            })
            .collect();
        let mut bytes = Vec::new();
        g.put(&mut bytes);
        let back = GraphicsState::get(&bytes).expect("whole");
        assert_eq!(back.describe(), g.describe());
        assert!(GraphicsState::get(&bytes[..bytes.len() - 1]).is_none());
        assert!(GraphicsState::get(&bytes[..9]).is_none());
    }

    /// A pipeline made again for the formats bound at its draw is written
    /// down whole: read back, it is the same shaders with the state for
    /// those formats, which is what `victory make-pipelines` then makes.
    #[test]
    fn a_pipeline_for_bound_formats_is_written_down() {
        let vs = super::super::shader("vertex", b"a vertex container of the book's test");
        let ms = super::super::shader("mesh", b"a mesh container of the book's test");
        let ps = super::super::shader("pixel", b"a pixel container of the book's test");
        // The title declares format 24 for its one target; a draw binds 26.
        let title = GraphicsState::declaring(24);
        let bound = [26, 0, 0, 0, 0, 0, 0, 0, 0];
        let variant = title.with_formats(&bound);
        assert_ne!(variant.describe(), title.describe());
        for first in [&vs, &ms] {
            let written = entry([7; 16], &[first.clone(), ps.clone()], Some(&variant));
            assert_eq!(written[..16], [7; 16]);
            let asked = std::cell::RefCell::new(Vec::new());
            let mut read = |hash: &[u8; 32]| {
                asked.borrow_mut().push(*hash);
                [first, &ps].into_iter().find(|s| s.full == *hash).map(|s| s.container.clone())
            };
            let (shaders, g) = parse(&written, &mut read).expect("whole");
            assert_eq!(*asked.borrow(), [first.full, ps.full]);
            // (Containers are shared by content: the very same shaders.)
            assert!(Arc::ptr_eq(&shaders[0], first) && Arc::ptr_eq(&shaders[1], &ps));
            let g = g.expect("a graphics state");
            assert_eq!(g.describe(), variant.describe());
            assert_eq!(g.formats(), bound);
            // A torn entry, or a container the book does not have: nothing.
            assert!(parse(&written[..written.len() - 1], &mut read).is_none());
            assert!(parse(&written, &mut |_: &[u8; 32]| None).is_none());
        }
        // A compute pipeline has no state.
        let cs = super::super::shader("compute", b"a compute container of the book's test");
        let written = entry([9; 16], std::slice::from_ref(&cs), None);
        let (shaders, g) = parse(&written, &mut |_: &[u8; 32]| Some(cs.container.clone())).expect("whole");
        assert!(g.is_none() && shaders.len() == 1 && shaders[0].stage == "compute");
    }

    #[test]
    fn a_torn_end_is_not_read() {
        let dir = std::env::temp_dir().join(format!("victory-known-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut bytes = Vec::new();
        for n in 0..3u8 {
            bytes.extend(20u32.to_le_bytes());
            bytes.extend([n; 20]);
        }
        std::fs::write(dir.join(PIPELINES), &bytes[..bytes.len() - 5]).unwrap();
        assert_eq!(count(&dir), 2);
        assert_eq!(keys(&dir)[1], "01".repeat(16));
        assert_eq!(walk_pipelines(&dir, |_, _| ()), 48);
        let mut shader = vec![5u8];
        shader.extend([9; 32]);
        shader.extend(4u32.to_le_bytes());
        shader.extend([1, 2, 3, 4]);
        let one = shader.len() as u64;
        shader.extend_from_slice(&shader.clone()[..20]);
        std::fs::write(dir.join(SHADERS), &shader).unwrap();
        let mut seen = Vec::new();
        assert_eq!(walk_shaders(&dir, |stage, hash, at, len| seen.push((stage, hash[0], at, len))), one);
        assert_eq!(seen, [(5, 9, 37, 4)]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
