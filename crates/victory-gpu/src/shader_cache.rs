//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content and by what makes its
//! translation: the translator's build identity (`victory_shader::BUILD_ID`,
//! a hash of its sources, compiler and features), the values of the
//! environment switches it reads, our settings that change its output and
//! the host's wave sizes. A rebuild that leaves the translator as it was
//! keeps every translation, and so every host pipeline built from them
//! (the pipeline library names pipelines by their code); a changed
//! translator never serves an old one. (Keys by translator rather than by
//! executable, and cached failures, follow t4l03's offline precompilation,
//! fxceless/victory-fork#282.) `victory translate --cache` fills the cache
//! ahead of a run.
//!
//! Entries go through `victory-pipeline`'s content-addressed cache, which
//! writes them atomically; an entry that does not read back is translated
//! again. A translation that fails is kept too (its error text): the same
//! inputs fail the same way, and a run need not translate it again.
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` and `MAGIC` bumped.

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use victory_pipeline::{Cache, Converter};
use victory_shader::emit::{HostShader, StaticSampler, Target, UserData};
use victory_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    match Cache::open(dir) {
        Ok(cache) => {
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "no shader cache"),
    }
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// `VICTORY_MESH_POS_GUARD`: `all`, or comma-separated 16-digit shader
/// hashes whose mesh vertex positions are guarded
/// ([`victory_shader::emit::with_mesh_pos_guard`]): a stopgap for mesh
/// programs that hang the GPU on garbage positions. Part of the cache key.
fn pos_guard_setting() -> Option<&'static str> {
    static SETTING: OnceLock<Option<String>> = OnceLock::new();
    SETTING
        .get_or_init(|| {
            let v = std::env::var("VICTORY_MESH_POS_GUARD").ok()?;
            let v = v.trim().to_ascii_lowercase();
            (!v.is_empty()).then_some(v)
        })
        .as_deref()
}

/// Whether `container`'s mesh positions are guarded.
fn pos_guarded(container: &[u8]) -> bool {
    match pos_guard_setting() {
        None => false,
        Some("all") => true,
        Some(list) => {
            let hash = blake3::hash(container).to_hex();
            list.split(',').any(|h| h.trim() == &hash[..16])
        }
    }
}

/// What a translation depends on besides its container and host waves:
/// the translator's build identity, our entry format, the loop limit (a
/// diagnostics build can change it at run time), the mesh position guard,
/// and every environment switch the translator reads that is set.
fn build() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| {
        let limit = victory_shader::emit::loop_limit();
        if limit != victory_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::warn!(
                limit,
                "VICTORY_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        let switches = set_switches(|k| std::env::var_os(k));
        let id = identity(limit, pos_guard_setting(), &switches);
        tracing::info!(
            translator = &victory_shader::BUILD_ID[..16],
            switches = ?switches.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>(),
            "shader cache key"
        );
        id
    })
}

/// The translator's switches that are set, with their values.
fn set_switches(env: impl Fn(&str) -> Option<std::ffi::OsString>) -> Vec<(String, String)> {
    victory_shader::SWITCHES
        .split(',')
        .filter(|k| !k.is_empty())
        .filter_map(|k| env(k).map(|v| (k.to_owned(), v.to_string_lossy().into_owned())))
        .collect()
}

fn identity(limit: u32, pos_guard: Option<&str>, switches: &[(String, String)]) -> [u8; 32] {
    let mut h = blake3::Hasher::new_derive_key("victory shader cache key 2");
    let mut put = |part: &[u8]| {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part);
    };
    put(victory_shader::BUILD_ID.as_bytes());
    put(MAGIC);
    put(&limit.to_le_bytes());
    put(pos_guard.unwrap_or_default().as_bytes());
    for (k, v) in switches {
        put(k.as_bytes());
        put(v.as_bytes());
    }
    *h.finalize().as_bytes()
}

/// Whether [`precompile`] found the translation or made it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precompiled {
    /// Already in the cache (a translation, or a known failure).
    Cached,
    /// Translated now and stored.
    Translated,
    /// Translated now; it fails (stored too).
    Failed,
    /// No cache to fill.
    NoCache,
}

/// Translates `container` for `target` into the cache, as a run would
/// (`victory translate --cache`).
pub fn precompile(container: &[u8], target: Target) -> Precompiled {
    let Some(cache) = CACHE.get() else {
        return Precompiled::NoCache;
    };
    let (result, translated) = cached(cache, &key(build(), target), container, translator(target));
    match (translated, result.is_ok()) {
        (false, _) => Precompiled::Cached,
        (true, true) => Precompiled::Translated,
        (true, false) => Precompiled::Failed,
    }
}

fn translator(target: Target) -> impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync {
    move |c: &[u8]| {
        let run = || victory_shader::emit::translate_for(c, target).map_err(|e| e.to_string());
        if pos_guarded(c) {
            victory_shader::emit::with_mesh_pos_guard(run)
        } else {
            run()
        }
    }
}

/// The translation of a console shader container for a host that runs
/// `target`'s wave sizes, from the cache when there is one.
pub(crate) fn host_shader(container: &[u8], target: Target) -> Result<HostShader, String> {
    let translate = translator(target);
    match CACHE.get() {
        Some(cache) => cached(cache, &key(build(), target), container, translate).0,
        None => translate(container),
    }
}

/// The part of an entry's key before the container: the build, and the
/// host's wave sizes (a translation for one host's waves is not another's).
fn key(build: &[u8; 32], target: Target) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(build);
    h.update(&target.key());
    *h.finalize().as_bytes()
}

/// The cache entry's converter: the build and the container in, the
/// encoded translation out. `ran` tells a miss from a hit.
struct Translate<F> {
    translate: F,
    ran: AtomicBool,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<F> {
    fn id(&self) -> &'static str {
        "shader.dxil"
    }
    fn version(&self) -> u32 {
        // The build fingerprint in the input does the versioning.
        1
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        Ok(match (self.translate)(&input[32..]) {
            Ok(shader) => encode(&shader),
            Err(error) => encode_failure(&error),
        })
    }
}

/// The entry for `container`, made if missing; and whether it was made now.
fn cached(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> (Result<HostShader, String>, bool) {
    let input = [&build[..], container].concat();
    let converter = Translate {
        translate,
        ran: AtomicBool::new(false),
    };
    for _ in 0..2 {
        let path = match cache.get_or_convert(&converter, &input) {
            Ok(path) => path,
            // The cache could not store it: no entry, nothing learned.
            Err(e) => return (Err(format!("{e:#}")), true),
        };
        if let Some(entry) = std::fs::read(&path).ok().and_then(|b| decode_entry(&b)) {
            let ran = converter.ran.load(Ordering::Relaxed);
            let (counter, what) = if ran {
                (&MISSES, "translated and cached")
            } else {
                (&HITS, "from the cache")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader {what}");
            return (entry, ran);
        }
        tracing::debug!(path = %path.display(), "unreadable shader cache entry; translating again");
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    ((converter.translate)(container), true)
}

const MAGIC: &[u8; 4] = b"VSH3";
/// An entry holding a translation's error text.
const FAILED: &[u8; 4] = b"VSHE";

fn encode_failure(error: &str) -> Vec<u8> {
    [&FAILED[..], error.as_bytes()].concat()
}

/// A translation or the error a translation gave; `None`: not an entry.
fn decode_entry(bytes: &[u8]) -> Option<Result<HostShader, String>> {
    match bytes.strip_prefix(&FAILED[..]) {
        Some(error) => Some(Err(String::from_utf8_lossy(error).into_owned())),
        None => decode(bytes).map(Ok),
    }
}
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists.
fn encode(s: &HostShader) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, u32::from(s.stride_table));
    word(&mut out, u32::from(s.bvh_window));
    out
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let stride_table = r.word()? != 0;
    let bvh_window = r.word()? != 0;
    r.0.is_empty().then_some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        stride_table,
        bvh_window,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shader() -> HostShader {
        HostShader {
            stage: HwStage::Ps,
            dxil: b"DXBC and the rest".to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![StaticSampler::from_words([
                0x400,
                0xc0_0000,
                0x18f0_0000,
                0,
            ])],
            root_cbvs: vec![2],
            root_srvs: vec![0, 3],
            stride_table: true,
            bvh_window: true,
        }
    }

    #[test]
    fn translations_come_back_from_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(cached(&cache, &build, container, translate), (Ok(shader()), true));
        assert_eq!(cached(&cache, &build, container, translate), (Ok(shader()), false));
        assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

        // Another build translates again.
        assert_eq!(cached(&cache, &[8; 32], container, translate).0, Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // A damaged entry is a miss, translated and stored again.
        for e in walk(dir.path()) {
            std::fs::write(e, b"VSH1 broken").unwrap();
        }
        assert_eq!(cached(&cache, &build, container, translate).0, Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        assert_eq!(cached(&cache, &build, container, translate).0, Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn failures_are_stored_with_their_error() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let runs = AtomicU64::new(0);
        let fail = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Err::<HostShader, _>("unsupported thing".to_owned())
        };
        let first = cached(&cache, &[7; 32], b"other", fail);
        let second = cached(&cache, &[7; 32], b"other", fail);
        assert_eq!(first, (Err("unsupported thing".to_owned()), true));
        assert_eq!(second, (Err("unsupported thing".to_owned()), false));
        assert_eq!(runs.load(Ordering::Relaxed), 1);
        assert_eq!(decode_entry(b"VSHEboom"), Some(Err("boom".to_owned())));
        assert_eq!(decode_entry(b"VSH0"), None);
    }

    #[test]
    fn the_key_follows_what_changes_a_translation() {
        let none: Vec<(String, String)> = Vec::new();
        let base = identity(1 << 20, None, &none);
        assert_eq!(base, identity(1 << 20, None, &none), "stable across calls");
        assert_ne!(base, identity(256, None, &none), "loop limit");
        assert_ne!(base, identity(1 << 20, Some("all"), &none), "mesh position guard");
        let switch = vec![("VICTORY_X".to_owned(), "1".to_owned())];
        assert_ne!(base, identity(1 << 20, None, &switch), "a set switch");
        let other = vec![("VICTORY_X".to_owned(), "0".to_owned())];
        assert_ne!(identity(1 << 20, None, &switch), identity(1 << 20, None, &other), "its value");
    }

    #[test]
    fn only_set_switches_of_the_translator_count() {
        let known: Vec<&str> = victory_shader::SWITCHES.split(',').filter(|k| !k.is_empty()).collect();
        assert!(known.contains(&"VICTORY_SHADER_LOOP_LIMIT"), "{known:?}");
        let first = known[0];
        let set = set_switches(|k| (k == first).then(|| "on".into()));
        assert_eq!(set, vec![(first.to_owned(), "on".to_owned())]);
        assert!(set_switches(|k| (k == "VICTORY_NOT_A_SWITCH").then(|| "1".into())).is_empty());
    }

    #[test]
    fn keys_tell_hosts_wave_sizes_apart() {
        let build = [7u8; 32];
        let nvidia = Target {
            lanes_min: 32,
            lanes_max: 32,
        };
        let rdna = Target {
            lanes_min: 32,
            lanes_max: 64,
        };
        assert_eq!(key(&build, nvidia), key(&build, nvidia));
        assert_ne!(key(&build, nvidia), key(&build, rdna));
        assert_ne!(key(&build, nvidia), key(&[8; 32], nvidia));
    }

    fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().is_dir() {
                files.extend(walk(&e.path()));
            } else {
                files.push(e.path());
            }
        }
        files
    }

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let bytes = encode(&shader());
        assert_eq!(decode(&bytes), Some(shader()));
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
        assert_eq!(decode(b"VSH0"), None);
    }
}
