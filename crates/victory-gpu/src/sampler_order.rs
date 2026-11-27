//! One order for the host's static sampler states, kept beside the pipeline
//! library (`VICTORY_SAMPLER_ORDER=1`; lod-streaming, 11-26).
//!
//! The NVIDIA D3D12 driver numbers each distinct static sampler state (filter,
//! address modes, LOD range, border, comparison: not register, space or
//! visibility) in the order a process first makes a root signature holding
//! it, and a pipeline loaded from an `ID3D12PipelineLibrary` keeps the
//! numbers of the process that stored it. In a run that meets the states in
//! another order such a pipeline samples through another state: the title's
//! flashback lens (pixel 5510a9fd27ceb4b1) read its clamped curve through
//! the wrap twin of its sampler and blurred her face (the "oval"); a fresh
//! compile of the same pipeline was right. `examples/static_sampler_library.rs`
//! shows it outside the game: store with (wrap, clamp) made, load with
//! (clamp, wrap) made, the clamp pipeline samples wrap.
//!
//! So here every state is met first in one order: the states listed in
//! `static-samplers.txt` are registered (a root signature of ours holding
//! each, kept for the process) before any title root signature, and a state
//! not listed yet is appended and registered before the root signature that
//! brings it ([`register`]). The library is then a file of its own,
//! `host-pipelines.ordered.bin`, and its names carry the list's generation
//! ([`salt`]): a pipeline stored by a run under another order (any library
//! from before, or a list that was lost and begun again) is never loaded.
//! Off by default; the library and names are then as before.
//!
//! The processes of `victory make-pipelines` run side by side on one list.
//! Each adding states as it met them, they would each number them their own
//! way, so the one that starts them lists every state first
//! (`pipeline::known::list_sampler_states`) and they take the list as it is
//! ([`take_as_listed`]): a root signature that brings a state not listed is
//! not made there ([`register`] says so), and the pipeline with it.

use std::collections::HashSet;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

const FILE: &str = "static-samplers.txt";
const HEADER: &str = "victory static sampler order 1";

/// `VICTORY_SAMPLER_ORDER=1`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SAMPLER_ORDER").is_some_and(|v| v == "1"))
}

/// A static sampler's state: what the driver tells states apart by.
type Key = [u32; 10];

fn key(s: &D3D12_STATIC_SAMPLER_DESC) -> Key {
    [
        s.Filter.0 as u32,
        s.AddressU.0 as u32,
        s.AddressV.0 as u32,
        s.AddressW.0 as u32,
        s.MipLODBias.to_bits(),
        s.MaxAnisotropy,
        s.ComparisonFunc.0 as u32,
        s.BorderColor.0 as u32,
        s.MinLOD.to_bits(),
        s.MaxLOD.to_bits(),
    ]
}

fn desc(k: &Key) -> D3D12_STATIC_SAMPLER_DESC {
    D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER(k[0] as i32),
        AddressU: D3D12_TEXTURE_ADDRESS_MODE(k[1] as i32),
        AddressV: D3D12_TEXTURE_ADDRESS_MODE(k[2] as i32),
        AddressW: D3D12_TEXTURE_ADDRESS_MODE(k[3] as i32),
        MipLODBias: f32::from_bits(k[4]),
        MaxAnisotropy: k[5],
        ComparisonFunc: D3D12_COMPARISON_FUNC(k[6] as i32),
        BorderColor: D3D12_STATIC_BORDER_COLOR(k[7] as i32),
        MinLOD: f32::from_bits(k[8]),
        MaxLOD: f32::from_bits(k[9]),
        ShaderRegister: 0,
        RegisterSpace: 0,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

struct Order {
    known: HashSet<Key>,
    /// The list's file (none without a pipeline cache: the order then holds
    /// for this run only, and there is no library to keep it for).
    file: Option<PathBuf>,
    generation: String,
    /// Our root signatures, one a state: the driver's numbers stay while
    /// they live.
    kept: Vec<ID3D12RootSignature>,
}

static ORDER: Mutex<Option<Order>> = Mutex::new(None);
static GENERATION: OnceLock<String> = OnceLock::new();
/// The list is taken as it is ([`take_as_listed`]), and the root signatures
/// refused since for a state it does not hold.
static AS_LISTED: AtomicBool = AtomicBool::new(false);
static UNLISTED: AtomicU64 = AtomicU64::new(0);

/// From now on this process adds no state to the list: a root signature
/// that brings a new one is refused ([`register`]).
pub(crate) fn take_as_listed() {
    AS_LISTED.store(true, Ordering::Relaxed);
}

/// Root signatures refused for a state the list did not hold ([`take_as_listed`]).
pub(crate) fn unlisted() -> u64 {
    UNLISTED.load(Ordering::Relaxed)
}

/// The states in the order now (0 before it is started, or with the switch off).
pub(crate) fn listed() -> usize {
    ORDER.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |order| order.known.len())
}

/// The list's generation, for the library's names (see the module notes);
/// empty with the switch off.
pub(crate) fn salt() -> &'static str {
    if !on() {
        return "";
    }
    GENERATION.get().map_or("", |g| g.as_str())
}

/// A root signature of ours holding state `k` alone: the first one made in
/// this process with it gives the state its number.
fn make(device: &ID3D12Device, k: &Key) -> Option<ID3D12RootSignature> {
    let samplers = [desc(k)];
    let rs = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: 0,
                pParameters: std::ptr::null(),
                NumStaticSamplers: 1,
                pStaticSamplers: samplers.as_ptr(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
            },
        },
    };
    // SAFETY: the description points at a live array; the blob is read in
    // full before it is released.
    unsafe {
        let mut blob = None;
        let mut error = None;
        D3D12SerializeVersionedRootSignature(&rs, &mut blob, Some(&mut error)).ok()?;
        let blob: windows::Win32::Graphics::Direct3D::ID3DBlob = blob?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes).ok()
    }
}

fn line(k: &Key) -> String {
    k.iter()
        .map(|w| format!("{w:x}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn parse(text: &str) -> Option<(String, Vec<Key>)> {
    let mut lines = text.lines();
    let generation = lines.next()?.strip_prefix(HEADER)?.trim().to_owned();
    if generation.is_empty() {
        return None;
    }
    let mut keys = Vec::new();
    for l in lines.filter(|l| !l.trim().is_empty()) {
        let words: Vec<u32> = l
            .split_whitespace()
            .map(|w| u32::from_str_radix(w, 16))
            .collect::<Result<_, _>>()
            .ok()?;
        keys.push(<Key>::try_from(words.as_slice()).ok()?);
    }
    Some((generation, keys))
}

/// A new generation: a list begun afresh.
fn new_generation() -> String {
    let mut h = blake3::Hasher::new();
    h.update(&std::process::id().to_le_bytes());
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    h.update(&now.to_le_bytes());
    h.finalize().to_hex()[..16].to_owned()
}

/// The order of this run: the listed states registered in their order (once,
/// before anything else asks).
fn started<'a>(slot: &'a mut Option<Order>, device: &ID3D12Device) -> &'a mut Order {
    slot.get_or_insert_with(|| {
        let file = crate::pipeline::library_dir().map(|d| d.join(FILE));
        let listed = file.as_ref().and_then(|f| std::fs::read_to_string(f).ok()).and_then(|t| parse(&t));
        let (generation, keys) = match listed {
            Some(found) => found,
            None => {
                let generation = new_generation();
                if let Some(f) = &file {
                    // A list begun afresh: what a lost one ordered is not loaded (the names change).
                    if let Err(e) = std::fs::write(f, format!("{HEADER} {generation}\n")) {
                        tracing::warn!(error = %e, path = %f.display(), "static sampler order not kept");
                    }
                }
                (generation, Vec::new())
            }
        };
        let mut order = Order {
            known: HashSet::new(),
            file,
            generation: generation.clone(),
            kept: Vec::new(),
        };
        for k in &keys {
            if order.known.insert(*k) {
                match make(device, k) {
                    Some(rs) => order.kept.push(rs),
                    None => tracing::warn!(state = %line(k), "a listed static sampler state not registered"),
                }
            }
        }
        let _ = GENERATION.set(generation);
        tracing::info!(
            states = order.known.len(),
            generation = %order.generation,
            "static sampler states registered in the kept order (VICTORY_SAMPLER_ORDER)"
        );
        order
    })
}

/// Registers the order before the pipeline library opens: the library's
/// pipelines were stored under it.
pub(crate) fn start(device: &ID3D12Device) {
    if !on() {
        return;
    }
    let mut slot = ORDER.lock().unwrap_or_else(|e| e.into_inner());
    started(&mut slot, device);
}

/// Whether `samplers` hold a state that is not among `known`.
fn brings_unlisted(known: &HashSet<Key>, samplers: &[D3D12_STATIC_SAMPLER_DESC]) -> bool {
    samplers.iter().any(|s| !known.contains(&key(s)))
}

/// Before a title root signature with `samplers` is made: the states it
/// brings that are new to the order are registered first, in the order
/// asked, and appended to the list. False if the root signature must not be
/// made: the list is taken as it is ([`take_as_listed`]) and does not hold
/// one of the states.
pub(crate) fn register(device: &ID3D12Device, samplers: &[D3D12_STATIC_SAMPLER_DESC]) -> bool {
    if !on() || samplers.is_empty() {
        return true;
    }
    let mut slot = ORDER.lock().unwrap_or_else(|e| e.into_inner());
    let order = started(&mut slot, device);
    if AS_LISTED.load(Ordering::Relaxed) && brings_unlisted(&order.known, samplers) {
        if UNLISTED.fetch_add(1, Ordering::Relaxed) < 4 {
            tracing::warn!("a root signature brings a static sampler state the kept order does not list: not made in this process");
        }
        return false;
    }
    for s in samplers {
        let k = key(s);
        if order.known.contains(&k) {
            continue;
        }
        let Some(rs) = make(device, &k) else {
            tracing::warn!(state = %line(&k), "a static sampler state not registered");
            continue;
        };
        order.known.insert(k);
        order.kept.push(rs);
        if let Some(f) = &order.file {
            let appended = std::fs::OpenOptions::new()
                .append(true)
                .open(f)
                .and_then(|mut file| writeln!(file, "{}", line(&k)));
            if let Err(e) = appended {
                tracing::warn!(error = %e, path = %f.display(), "static sampler order not kept");
            }
        }
        tracing::info!(state = %line(&k), number = order.known.len(), "static sampler state registered");
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_list_reads_back() {
        let k: Key = [0x14, 3, 3, 3, 0, 1, 1, 0, 0, 0x4140_0000];
        let text = format!(
            "{HEADER} 0123456789abcdef\n{}\n{}\n",
            line(&k),
            line(&[0x15, 1, 1, 1, 0, 1, 1, 0, 0, 0])
        );
        let (generation, keys) = parse(&text).unwrap();
        assert_eq!(generation, "0123456789abcdef");
        assert_eq!(keys.len(), 2);
        assert_eq!(keys[0], k);
        assert_eq!(key(&desc(&k)), k);
        assert!(parse("victory static sampler order 1\n").is_none());
        assert!(parse("something else\n").is_none());
    }

    /// A process that takes the list as it is makes no root signature with
    /// a state the list does not hold; where a state sits in a root
    /// signature (register, space, visibility) is not part of it.
    #[test]
    fn a_state_not_listed_is_told_from_the_listed() {
        let (wrap, clamp): (Key, Key) = ([0x15, 1, 1, 1, 0, 1, 1, 0, 0, 0], [0x15, 3, 3, 3, 0, 1, 1, 0, 0, 0]);
        let known: HashSet<Key> = [wrap].into_iter().collect();
        let elsewhere = D3D12_STATIC_SAMPLER_DESC {
            ShaderRegister: 5,
            RegisterSpace: 9,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            ..desc(&wrap)
        };
        assert!(!brings_unlisted(&known, &[]));
        assert!(!brings_unlisted(&known, &[desc(&wrap), elsewhere]));
        assert!(brings_unlisted(&known, &[desc(&wrap), desc(&clamp)]));
        assert!(brings_unlisted(&HashSet::new(), &[desc(&wrap)]));
    }
}
