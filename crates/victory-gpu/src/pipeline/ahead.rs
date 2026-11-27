//! Host pipelines made ahead of a run, kept in library files a run loads
//! from (`VICTORY_PIPELINES_AHEAD=1`, off by default; `=check`).
//!
//! A run's own library holds what earlier runs on its cache drew with. A
//! pipeline first drawn in this run (another camera angle, a place not seen
//! before, everything after a change of the translator or of the driver) is
//! built by the driver when its draw asks: about a quarter of a second of a
//! worker in the opening, the draw waited for or dropped. A second run of the
//! same opening on the first one's cache still built 27 (c35, fxc35cellB), a
//! second boat run 102, of the 84,000 pipelines the title creates.
//!
//! `victory make-pipelines` makes the host pipelines of the title's
//! pipelines written down (`super::known`) in processes of its own. Each such
//! process stores what it makes in a pipeline library begun empty and writes
//! it, at its end, as one file here: `NNNNNN.bin`, the serialised library,
//! and `NNNNNN.txt`, the names it holds (written after the library: a
//! library without its list is not read). The files of one translator,
//! driver and static sampler order share a folder
//! (`<cache>\pipelines\ahead\<fingerprint>`, or under
//! `VICTORY_PIPELINES_AHEAD_DIR`; `super::known::fingerprint`).
//!
//! A run that does not find a pipeline in its own library looks its name up
//! in the lists; the file that has it is mapped and opened on first use, and
//! the pipeline is loaded from it with the run's own description. The host
//! refuses a load whose description differs from the stored one, and the
//! name is the hash of all the description holds (`super::library::name`),
//! so what loads is the pipeline a build would give.
//!
//! But for one thing the description does not hold: NVIDIA's driver numbers
//! static sampler states in the order a process first meets them, and a
//! pipeline from a library keeps the numbers of the process that stored it
//! (`crate::sampler_order`). Every pipeline here was stored by another
//! process, so the files are written and read only under the kept order
//! (`VICTORY_SAMPLER_ORDER=1`), whose generation is part of every name.
//!
//! `=check`: a pipeline found here is loaded to show that it loads, let go,
//! and built by the driver as without the switch; the counts say how many
//! loaded, how many were refused (none is expected) and how many were in no
//! file.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{HSTRING, Interface, PCWSTR};

use super::library::Mapped;

/// The folder of the files, in the pipeline cache's.
const FOLDER: &str = "ahead";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Off,
    On,
    Check,
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let asked = match std::env::var("VICTORY_PIPELINES_AHEAD").as_deref() {
            Ok("1") => Mode::On,
            Ok("check") => Mode::Check,
            _ => return Mode::Off,
        };
        // (A process that makes them reads none.)
        if super::library::makes_ahead() {
            return Mode::Off;
        }
        if !crate::sampler_order::on() {
            tracing::warn!(
                "VICTORY_PIPELINES_AHEAD is set without VICTORY_SAMPLER_ORDER=1: the pipelines made ahead are not read (one stored by another process samples right only under the kept order)"
            );
            return Mode::Off;
        }
        asked
    })
}

/// Since the start: pipelines loaded from the files and handed out, loads
/// the host refused, pipelines `=check` loaded and let go, askings whose
/// name no list holds, and files the host refused to open.
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const LOADED: usize = 0;
const REFUSED: usize = 1;
const CHECKED: usize = 2;
const ABSENT: usize = 3;
const FILES_REFUSED: usize = 4;

/// [`COUNTS`], for the lines of `super::library`.
pub(super) fn counts() -> [u64; 5] {
    [0, 1, 2, 3, 4].map(|i| COUNTS[i].load(Ordering::Relaxed))
}

/// Where the files of this translator, driver and sampler order are kept
/// (for `victory make-pipelines` and for runs alike); `None` without a
/// pipeline cache.
pub(super) fn folder() -> Option<PathBuf> {
    let base = match std::env::var_os("VICTORY_PIPELINES_AHEAD_DIR") {
        Some(dir) if !dir.is_empty() => PathBuf::from(dir),
        _ => super::library::dir()?.join(FOLDER),
    };
    Some(base.join(super::known::fingerprint()))
}

/// One file: the library it holds, and the mapping it reads from, which
/// must outlive it. Neither is ever let go.
struct File {
    library: ID3D12PipelineLibrary1,
    _bytes: Mapped,
}

// SAFETY: D3D12 objects are free-threaded and the library synchronises its
// own calls (two loads of one name are serialised by `library::same_name`);
// the mapping is only read.
unsafe impl Send for File {}
// SAFETY: as above.
unsafe impl Sync for File {}

/// The files of one folder.
struct Files {
    dir: PathBuf,
    /// The file each name is in (a place in `files`).
    names: HashMap<[u8; 16], u32>,
    /// Each file's number, and its library once asked for (`None`: the host
    /// refused it, or it could not be mapped).
    files: Vec<(u32, OnceLock<Option<File>>)>,
}

/// A library name as the lists and the map hold it: its 32 hex digits.
fn id(name: &str) -> Option<[u8; 16]> {
    let name = name.trim();
    if name.len() != 32 || !name.is_ascii() {
        return None;
    }
    let mut id = [0u8; 16];
    for (at, b) in id.iter_mut().enumerate() {
        *b = u8::from_str_radix(&name[2 * at..2 * at + 2], 16).ok()?;
    }
    Some(id)
}

fn bin(dir: &Path, number: u32) -> PathBuf {
    dir.join(format!("{number:06}.bin"))
}

fn list(dir: &Path, number: u32) -> PathBuf {
    dir.join(format!("{number:06}.txt"))
}

/// The numbers of the lists in `dir`, in order.
fn numbers(dir: &Path) -> Vec<u32> {
    let mut numbers: Vec<u32> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|x| x == "txt"))
        .filter_map(|path| path.file_stem()?.to_str()?.parse().ok())
        .collect();
    numbers.sort_unstable();
    numbers.dedup();
    numbers
}

/// The first number no file of `dir` has (libraries without a list count:
/// a process may be writing one now).
pub(super) fn next_number(dir: &Path) -> u32 {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .filter_map(|entry| entry.path().file_stem()?.to_str()?.split('.').next()?.parse::<u32>().ok())
        .max()
        .map_or(0, |most| most + 1)
}

impl Files {
    /// The lists of `dir` (none if it is not there). A name two files hold
    /// is the first one's.
    fn read(dir: &Path) -> Files {
        let mut names = HashMap::new();
        let mut files = Vec::new();
        for number in numbers(dir) {
            if !bin(dir, number).is_file() {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(list(dir, number)) else { continue };
            let at = files.len() as u32;
            let mut any = false;
            for id in text.lines().filter_map(id) {
                names.entry(id).or_insert(at);
                any = true;
            }
            if any {
                files.push((number, OnceLock::new()));
            }
        }
        Files { dir: dir.to_owned(), names, files }
    }

    /// The library of the file at `at`, opened on first use.
    fn open(&self, at: u32, device: &ID3D12Device1) -> Option<&File> {
        let (number, slot) = self.files.get(at as usize)?;
        slot.get_or_init(|| {
            let path = bin(&self.dir, *number);
            let refused = |why: String| {
                if COUNTS[FILES_REFUSED].fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::warn!(file = %path.display(), why, "a file of pipelines made ahead is not used: its pipelines are built when asked for");
                }
                None
            };
            let Some(bytes) = Mapped::open(&path) else {
                return refused("it cannot be mapped".to_owned());
            };
            // SAFETY: the bytes outlive the library (kept beside it).
            let made = unsafe { device.CreatePipelineLibrary::<ID3D12PipelineLibrary>(bytes.bytes()) }
                .and_then(|library| library.cast::<ID3D12PipelineLibrary1>());
            match made {
                Ok(library) => Some(File { library, _bytes: bytes }),
                // Another adapter or driver than the one that made it.
                Err(e) => refused(e.to_string()),
            }
        })
        .as_ref()
    }

    /// The pipeline named `name` from the file that lists it. `None`: no
    /// list has it, or its file is not used; `Some(Err)`: the host refused
    /// the load.
    fn load(
        &self,
        name: &str,
        wide: &HSTRING,
        device: &ID3D12Device1,
        load: &impl Fn(&ID3D12PipelineLibrary1, PCWSTR) -> windows::core::Result<ID3D12PipelineState>,
    ) -> Option<windows::core::Result<ID3D12PipelineState>> {
        let at = *self.names.get(&id(name)?)?;
        let file = self.open(at, device)?;
        let _one = super::library::same_name(name);
        let _call = super::library::call("load ahead", name);
        Some(load(&file.library, PCWSTR(wide.as_ptr())))
    }
}

/// The files of this run's folder, read on first use.
fn files() -> Option<&'static Files> {
    static FILES: OnceLock<Option<Files>> = OnceLock::new();
    FILES
        .get_or_init(|| {
            let dir = folder()?;
            let files = Files::read(&dir);
            tracing::info!(
                folder = %dir.display(),
                files = files.files.len(),
                pipelines = files.names.len(),
                check = mode() == Mode::Check,
                "pipelines made ahead of the run (VICTORY_PIPELINES_AHEAD)"
            );
            Some(files)
        })
        .as_ref()
}

/// For `super::library::pipeline`, when the run's own library does not have
/// the pipeline named `name`: the one made ahead, loaded by `load`. `None`
/// when the driver is to build it: the switch is off, no file has it, the
/// host refused the load (counted), or `=check` let it go again.
pub(super) fn load(
    name: &str,
    wide: &HSTRING,
    load: &impl Fn(&ID3D12PipelineLibrary1, PCWSTR) -> windows::core::Result<ID3D12PipelineState>,
) -> Option<ID3D12PipelineState> {
    let mode = mode();
    if mode == Mode::Off {
        return None;
    }
    let files = files()?;
    let device = crate::host::host()?.device.cast::<ID3D12Device1>().ok()?;
    taken(mode, files.load(name, wide, &device, load), name)
}

/// What becomes of an asking's answer ([`Files::load`]) under `mode`, and
/// its count.
fn taken(
    mode: Mode,
    found: Option<windows::core::Result<ID3D12PipelineState>>,
    name: &str,
) -> Option<ID3D12PipelineState> {
    match found {
        None => {
            COUNTS[ABSENT].fetch_add(1, Ordering::Relaxed);
            None
        }
        Some(Err(e)) => {
            // The name hashes the whole description: a refusal means the
            // file does not hold what its list says.
            if COUNTS[REFUSED].fetch_add(1, Ordering::Relaxed) < 16 {
                tracing::warn!(name, error = %e, "a pipeline made ahead did not load from its file: the driver builds it (none is expected)");
            }
            None
        }
        Some(Ok(pso)) if mode == Mode::On => {
            COUNTS[LOADED].fetch_add(1, Ordering::Relaxed);
            Some(pso)
        }
        Some(Ok(_)) => {
            COUNTS[CHECKED].fetch_add(1, Ordering::Relaxed);
            None
        }
    }
}

/// Writes `library`, which holds the pipelines named `names`, as file
/// `number` of `dir`: the library, then its list. The library's bytes.
pub(super) fn write(
    dir: &Path,
    number: u32,
    library: &ID3D12PipelineLibrary1,
    names: &[String],
) -> std::io::Result<usize> {
    std::fs::create_dir_all(dir)?;
    let tmp = dir.join(format!("{number:06}.bin.tmp"));
    // SAFETY: a plain query.
    let size = unsafe { library.GetSerializedSize() };
    if let Err(e) = super::library::serialise(library, &tmp, size) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    std::fs::rename(&tmp, bin(dir, number))?;
    super::library::write_atomically(&list(dir, number), names.join("\n").as_bytes())?;
    Ok(size)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_their_32_hex_digits() {
        assert_eq!(id("000102030405060708090a0b0c0d0e0f"), Some([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]));
        assert_eq!(id(" ffffffffffffffffffffffffffffffff\r"), Some([0xff; 16]));
        assert_eq!(id("000102030405060708090a0b0c0d0e"), None, "too short");
        assert_eq!(id("000102030405060708090a0b0c0d0e0f00"), None, "too long");
        assert_eq!(id("000102030405060708090a0b0c0d0e0g"), None, "not hex");
        assert_eq!(id(""), None);
    }

    /// A list without its library is not read, lines that are no names are
    /// passed over, a name two files hold is the first one's, and the next
    /// number is past every file there, whole or not.
    #[test]
    fn lists_are_read_with_their_libraries() {
        let dir = tempfile::tempdir().unwrap();
        let dir = dir.path();
        assert!(Files::read(&dir.join("not there")).files.is_empty());
        assert_eq!(next_number(dir), 0);
        let name = |n: u8| format!("{:032x}", u128::from(n));
        // File 0: whole. File 1: a list alone. File 3: whole, one name also in 0.
        std::fs::write(bin(dir, 0), b"x").unwrap();
        std::fs::write(list(dir, 0), format!("{}\nnot a name\n{}\n\n{}", name(1), name(2), &name(3)[..20])).unwrap();
        std::fs::write(list(dir, 1), name(4)).unwrap();
        std::fs::write(bin(dir, 3), b"x").unwrap();
        std::fs::write(list(dir, 3), format!("{}\r\n{}\r\n", name(2), name(5))).unwrap();
        // A library still being written, and one whose list has no name.
        std::fs::write(dir.join("000007.bin.tmp"), b"x").unwrap();
        std::fs::write(bin(dir, 5), b"x").unwrap();
        std::fs::write(list(dir, 5), "nothing\n").unwrap();
        let files = Files::read(dir);
        let numbers: Vec<u32> = files.files.iter().map(|f| f.0).collect();
        assert_eq!(numbers, [0, 3]);
        let at = |n: u8| files.names.get(&id(&name(n)).unwrap()).map(|&at| files.files[at as usize].0);
        assert_eq!(at(1), Some(0));
        assert_eq!(at(2), Some(0), "the first file that lists it");
        assert_eq!(at(3), None, "a torn line");
        assert_eq!(at(4), None, "a list without its library");
        assert_eq!(at(5), Some(3));
        assert_eq!(files.names.len(), 3);
        assert_eq!(next_number(dir), 8);
    }

    const VS: &str = "float4 main(uint i : SV_VertexID) : SV_Position {
        float2 p = float2((i << 1) & 2, i & 2);
        return float4(p * 2.0 - 1.0, 0.5, 1.0);
    }";
    const PS: &str = "float4 main() : SV_Target { return 1; }";

    fn compile(dir: &Path, src: &str, profile: &str) -> Option<Vec<u8>> {
        let dxc = match std::env::var_os("VICTORY_PC_DXC") {
            Some(p) => PathBuf::from(p),
            None => victory_shader::emit::validator::Validator::default_path()?.with_file_name("dxc.exe"),
        };
        if !dxc.exists() {
            return None;
        }
        let (hlsl, out) = (dir.join(format!("{profile}.hlsl")), dir.join(format!("{profile}.dxil")));
        std::fs::write(&hlsl, src).unwrap();
        let status = std::process::Command::new(dxc)
            .args(["-nologo", "-T", profile, "-E", "main", "-Fo"])
            .arg(&out)
            .arg(&hlsl)
            .status()
            .unwrap();
        assert!(status.success(), "dxc failed for {profile}");
        Some(std::fs::read(out).unwrap())
    }

    /// What `victory make-pipelines` and a run do with one pipeline: made
    /// and stored in a library begun empty, written as a file, found by its
    /// name in the file's list and loaded with the same description. The
    /// same name asked with another description is refused by the host and
    /// counted; a name no list holds is not looked for; `=check` loads and
    /// lets go.
    #[test]
    fn a_pipeline_made_ahead_loads_from_its_file() {
        use windows::Win32::Graphics::Dxgi::Common::*;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let dir = tempfile::tempdir().unwrap();
        let (Some(vs), Some(ps)) = (compile(dir.path(), VS, "vs_6_0"), compile(dir.path(), PS, "ps_6_0")) else {
            eprintln!("no PC dxc.exe; skipped");
            return;
        };
        let device = host.device.cast::<ID3D12Device1>().unwrap();
        // An empty root signature, serialised by hand: version 1.0, no
        // parameters, no samplers.
        let root: ID3D12RootSignature = {
            let desc = D3D12_ROOT_SIGNATURE_DESC::default();
            let mut blob = None;
            // SAFETY: a description with no arrays; the blob is read in full
            // before it is released.
            unsafe {
                D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1_0, &mut blob, None).unwrap();
                let blob = blob.unwrap();
                let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
                host.device.CreateRootSignature(0, bytes).unwrap()
            }
        };
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        let mut formats = [DXGI_FORMAT_UNKNOWN; 8];
        formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        let g = super::super::host::GraphicsState::default();
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer the description never releases.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: code(&vs),
            PS: code(&ps),
            BlendState: g.blend,
            SampleMask: u32::MAX,
            RasterizerState: g.rasterizer,
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            RTVFormats: formats,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let name = super::super::library::name("graphics ahead test", b"root", &[&vs, &ps], "one target");
        let other = super::super::library::name("graphics ahead test", b"root", &[&vs, &ps], "never made");
        let wide = HSTRING::from(name.as_str());

        // The maker's side: a library begun empty, the pipeline built and
        // stored, the file written.
        {
            // SAFETY: no bytes: an empty library.
            let library: ID3D12PipelineLibrary1 =
                unsafe { device.CreatePipelineLibrary::<ID3D12PipelineLibrary>(&[]) }.unwrap().cast().unwrap();
            // SAFETY: the description points at live data.
            let pso: ID3D12PipelineState = unsafe { host.device.CreateGraphicsPipelineState(&desc) }.expect("built");
            // SAFETY: a live pipeline under a new name.
            unsafe { library.StorePipeline(PCWSTR(wide.as_ptr()), &pso) }.expect("stored");
            let bytes = write(dir.path(), 4, &library, std::slice::from_ref(&name)).expect("written");
            assert_eq!(bytes as u64, std::fs::metadata(bin(dir.path(), 4)).unwrap().len());
            assert!(bytes > 0);
        }
        assert_eq!(std::fs::read_to_string(list(dir.path(), 4)).unwrap(), name);
        assert!(!dir.path().join("000004.bin.tmp").exists());

        // The run's side.
        let files = Files::read(dir.path());
        assert_eq!((files.files.len(), files.names.len()), (1, 1));
        let before = counts();
        let since = |i: usize| counts()[i] - before[i];
        {
            // SAFETY: the description points at live data.
            let load = |library: &ID3D12PipelineLibrary1, name: PCWSTR| unsafe { library.LoadGraphicsPipeline(name, &desc) };
            // A name no list holds: nothing is opened for it.
            let absent = files.load(&other, &HSTRING::from(other.as_str()), &device, &load);
            assert!(absent.is_none());
            assert!(files.files[0].1.get().is_none(), "the file is opened by its first pipeline");
            assert!(taken(Mode::On, absent, &other).is_none());
            assert_eq!(since(ABSENT), 1);
            // The pipeline it holds, with the description it was made from.
            let found = files.load(&name, &wide, &device, &load);
            assert!(matches!(found, Some(Ok(_))), "the pipeline made ahead did not load");
            assert!(taken(Mode::On, found, &name).is_some());
            assert_eq!(since(LOADED), 1);
            // `=check` loads it and lets it go: the driver builds.
            assert!(taken(Mode::Check, files.load(&name, &wide, &device, &load), &name).is_none());
            assert_eq!((since(CHECKED), since(LOADED), since(REFUSED)), (1, 1, 0));
        }
        // Another description under its name: the host refuses the load.
        desc.RTVFormats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
        // SAFETY: the description points at live data.
        let load = |library: &ID3D12PipelineLibrary1, name: PCWSTR| unsafe { library.LoadGraphicsPipeline(name, &desc) };
        let found = files.load(&name, &wide, &device, &load);
        assert!(matches!(found, Some(Err(_))), "a pipeline of another description loaded");
        assert!(taken(Mode::On, found, &name).is_none());
        assert_eq!((since(REFUSED), since(LOADED), since(FILES_REFUSED)), (1, 1, 0));

        // A file that is no library is refused once, and its pipelines are
        // then the driver's to build.
        std::fs::write(bin(dir.path(), 9), b"not a pipeline library".repeat(16)).unwrap();
        std::fs::write(list(dir.path(), 9), &other).unwrap();
        let files = Files::read(dir.path());
        assert_eq!(files.files.len(), 2);
        let wide_other = HSTRING::from(other.as_str());
        assert!(files.load(&other, &wide_other, &device, &load).is_none());
        assert!(files.load(&other, &wide_other, &device, &load).is_none());
        assert_eq!(since(FILES_REFUSED), 1);
    }
}
