//! What the code of a title's program can read of its descriptor tables: the account behind
//! `VICTORY_TABLE_NAMED_ONLY` (`crate::draw` then makes a new table's slots only where its program can read
//! them).
//!
//! After Op-lite/victory-scarlett `bc264a4` ("Fox T", GPL-3.0-or-later). The account is theirs
//! (`HostShader::table_reads` and `access_dwords` in their `victory-shader/src/emit/mod.rs`), typed by hand here
//! as [`reads`] and [`access_dwords`]. There it is a field of the translation, kept in the shader cache's entry.
//! Here the shader cache's key is the translator's whole source and `shader_cache.rs` itself: a field there would
//! re-key every cache and have every shader translated again. Everything the account needs is public in the
//! translator's front half, so it is worked out here, from the container, with the calls
//! `victory_shader::emit::translate` starts with, only while the switch is on, and kept in a folder of its own
//! beside the shaders' ([`use_cache`]). No file of the translator changes, nor `shader_cache.rs`: the shader
//! cache's key is what it was, and every translation in every cache stays as it is.
//!
//! Why the account is whole: a title program reaches a table only through memory accesses at addresses the
//! translator's resource tracer follows back to the table's root parameter
//! (`victory_shader::resource::Resources::scalar`: every scalar and global access), and the lowering makes a heap
//! handle from nothing but such an access (an untracked descriptor load does not translate).
//!
//! Why a program with a raw address is not known: the translation may come from another form of the program
//! than the one traced here (without its early-outs or skips, or with edges threaded, tried when the plain form
//! does not lower). Those forms hold the same accesses at the same addresses, except where the plain form could
//! not tell which root parameter an address came from (two paths that disagree, say) and took it as title memory
//! by address: threaded apart, such an access may be a table's.
//!
//! The account is a second reading of the container, so it is held against what the translation itself says of
//! the program before it is believed ([`Reads::new`]).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use victory_pipeline::{Cache, Converter};
use victory_shader::emit::HostShader;
use victory_shader::resource::{MEMORY, Resources, Source};
use victory_shader::{NativeProgram, RootType, ir, resource, spill, structure};

/// `VICTORY_TABLE_NAMED_ONLY`: 0 unset, 1 on, 2 `check` (see `crate::draw`'s `State::tables`). Off by default.
pub(crate) fn mode() -> u8 {
    #[cfg(test)]
    if let Some(mode) = TEST_MODE.get() {
        return mode;
    }
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_TABLE_NAMED_ONLY").as_deref().map(str::trim) {
        Ok("1") => 1,
        Ok("check") => 2,
        _ => 0,
    })
}

#[cfg(test)]
thread_local! {
    /// [`mode`] for this thread's tests.
    pub(crate) static TEST_MODE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// What a program's code reads of its tables: per table (root parameter), the descriptors it reads at fixed
/// places, sorted, or `None` for any of them (a read at a computed place). A table not listed is one the code
/// reads nothing of.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct Reads(Vec<(u8, Option<Vec<u32>>)>);

impl Reads {
    /// From the account's pairs ([`reads`]), held against the translation `host` of the same program. Each miss
    /// makes the table "any" (every slot): `counts` gets, in order, the tables whose base word the translated
    /// shader reads while the account names no read of them (the shader can form a heap index there, and the
    /// account does not say where), the places the shader moves halves through that the account lacks, and the
    /// tables with a view picked by a root constant that the account has at fixed places only.
    pub(crate) fn new(pairs: &[(u8, u32)], host: &HostShader, counts: &mut [u64; 3]) -> Self {
        let mut tables = Self::tables(pairs);
        for u in host.user_data.iter().filter(|u| u.root == RootType::Table) {
            tables.entry(u.slot).or_insert_with(|| {
                counts[0] += 1;
                None
            });
        }
        for &(slot, dword) in &host.half_views {
            let there = match tables.get(&slot) {
                Some(None) => true,
                Some(Some(ks)) => ks.contains(&(dword / 8)),
                None => false,
            };
            if !there {
                counts[1] += 1;
                tables.insert(slot, None);
            }
        }
        for view in &host.root_indexed_views {
            if !matches!(tables.get(&view.table_slot), Some(None)) {
                counts[2] += 1;
                tables.insert(view.table_slot, None);
            }
        }
        Reads(tables.into_iter().collect())
    }

    /// The account's pairs by table, each table's descriptors sorted, once each.
    fn tables(pairs: &[(u8, u32)]) -> BTreeMap<u8, Option<Vec<u32>>> {
        let mut tables: BTreeMap<u8, Option<Vec<u32>>> = BTreeMap::new();
        for &(slot, k) in pairs {
            let table = tables.entry(slot).or_insert_with(|| Some(Vec::new()));
            if k == u32::MAX {
                *table = None;
            } else if let Some(ks) = table {
                ks.push(k);
            }
        }
        for ks in tables.values_mut().flatten() {
            ks.sort_unstable();
            ks.dedup();
        }
        tables
    }

    /// Tests: the account's pairs as they are, held against nothing.
    #[cfg(test)]
    pub(crate) fn of(pairs: &[(u8, u32)]) -> Self {
        Reads(Self::tables(pairs).into_iter().collect())
    }

    /// The descriptors of the table in root parameter `slot` the code reads at fixed places; `None`: any.
    pub(crate) fn table(&self, slot: u8) -> Option<&[u32]> {
        match self.0.iter().find(|t| t.0 == slot) {
            Some((_, None)) => None,
            Some((_, Some(ks))) => Some(ks),
            None => Some(&[]),
        }
    }

    /// Of the first `n` slots (128 at most) of the table in root parameter `slot`, the ones the code reads, one
    /// bit each; `None`: any of them.
    pub(crate) fn bits(&self, slot: u8, n: u32) -> Option<u128> {
        let ks = self.table(slot)?;
        Some(ks.iter().filter(|&&k| k < n.min(128)).fold(0, |bits, &k| bits | 1 << k))
    }
}

/// The dwords a memory instruction moves, at most (16 for a name not known). After Op-lite `bc264a4`.
fn access_dwords(name: &str) -> u32 {
    for (suffix, n) in [("x16", 16), ("x8", 8), ("x4", 4), ("x3", 3), ("x2", 2)] {
        if name.contains(suffix) {
            return n;
        }
    }
    if name.contains("dword") || name.contains("byte") || name.contains("short") { 1 } else { 16 }
}

/// Every descriptor of a table the code `p` of `native` can read, as (root parameter, descriptor in the table),
/// from the tracer's account `res` of its memory accesses: each descriptor (32 bytes) the dwords of an access
/// at a fixed place in a table touch, and `u32::MAX` for a table read at a computed place, at an offset no
/// table has, or with a buffer descriptor built around its address. `None`: not known (a spilled user-data
/// table; an access at an address no root parameter gives, see the module's notes). After Op-lite `bc264a4`
/// (`table_reads`); the raw-address rule is this tree's.
fn reads(native: &NativeProgram, p: &ir::Program, res: &Resources) -> Option<Vec<(u8, u32)>> {
    if spill::is_spilled(native) {
        return None;
    }
    let mut out = std::collections::BTreeSet::new();
    for &(site, a) in &res.scalar {
        if a.param == MEMORY {
            return None;
        }
        let Some(rp) = native.layout.get(a.param) else {
            continue;
        };
        if rp.root != RootType::Table {
            continue;
        }
        if a.dynamic.is_some() || a.offset >= 1 << 24 {
            out.insert((rp.slot, u32::MAX));
            continue;
        }
        let inst = p.blocks.get(site.0)?.insts.get(site.1)?;
        let dwords = access_dwords(inst.name());
        for k in a.offset / 32..=(a.offset + 4 * dwords - 1) / 32 {
            out.insert((rp.slot, k));
        }
    }
    for d in &res.descriptors {
        for leaf in d.source.leaves() {
            if let Source::Built { address, .. } = leaf {
                if address.param == MEMORY {
                    return None;
                }
                if let Some(rp) = native.layout.get(address.param)
                    && rp.root == RootType::Table
                {
                    out.insert((rp.slot, u32::MAX));
                }
            }
        }
    }
    Some(out.into_iter().collect())
}

/// [`reads`] of `native`, traced as `victory_shader::emit::translate` traces its plain form (the same calls in
/// the same order). `None`: not known (it does not trace, or [`reads`] says so).
pub(crate) fn account(native: &NativeProgram) -> Option<Vec<(u8, u32)>> {
    if spill::is_spilled(native) {
        return None;
    }
    let p = spill::build(native).ok()?;
    let st = structure::structure(&p);
    let res = resource::track(&p, &native.layout, native.stage, st.as_ref().ok()).ok()?;
    reads(native, &p, &res)
}

/// Since the line last took them ([`line`]): accounts worked out, accounts read from the side folder, programs
/// whose account is not known, [`Reads::new`]'s three counts, and the nanoseconds the working out took.
static ACCOUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// For `crate::draw`'s line: [`ACCOUNTS`], taken.
pub(crate) fn line() -> [u64; 7] {
    std::array::from_fn(|i| ACCOUNTS[i].swap(0, Ordering::Relaxed))
}

/// [`account`], timed for the line.
fn worked_out(native: &NativeProgram) -> Option<Vec<(u8, u32)>> {
    let started = std::time::Instant::now();
    let account = account(native);
    ACCOUNTS[6].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    account
}

/// Where the accounts are kept ([`use_cache`]), and the store there, opened at the first account asked for.
static DIR: OnceLock<PathBuf> = OnceLock::new();
static CACHE: OnceLock<Option<Cache>> = OnceLock::new();

/// Keeps the accounts in `dir` (a folder of the cache, beside the shaders') from now on. Nothing is made there
/// until the switch is on and a program's account is asked for.
pub fn use_cache(dir: PathBuf) {
    let _ = DIR.set(dir);
}

fn cache() -> Option<&'static Cache> {
    CACHE
        .get_or_init(|| {
            let dir = DIR.get()?;
            match Cache::open(dir.clone()) {
                Ok(cache) => Some(cache),
                Err(e) => {
                    tracing::warn!(error = %e, "no folder for the accounts of what programs read of their tables: worked out at every start");
                    None
                }
            }
        })
        .as_ref()
}

const MAGIC: &[u8; 4] = b"VTR1";

/// An account as the side folder keeps it: the magic, the number of pairs (`u32::MAX`: not known), the pairs.
fn encode(account: Option<&[(u8, u32)]>) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let mut word = |v: u32| out.extend(v.to_le_bytes());
    match account {
        None => word(u32::MAX),
        Some(pairs) => {
            word(pairs.len() as u32);
            for &(slot, k) in pairs {
                word(u32::from(slot));
                word(k);
            }
        }
    }
    out
}

/// [`encode`] back; `None` for anything else.
fn decode(bytes: &[u8]) -> Option<Option<Vec<(u8, u32)>>> {
    let rest = bytes.strip_prefix(MAGIC)?;
    if !rest.len().is_multiple_of(4) {
        return None;
    }
    let mut words = rest.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]));
    let n = words.next()?;
    if n == u32::MAX {
        return words.next().is_none().then_some(None);
    }
    let mut pairs = Vec::with_capacity((n as usize).min(1024));
    for _ in 0..n {
        pairs.push((u8::try_from(words.next()?).ok()?, words.next()?));
    }
    words.next().is_none().then_some(Some(pairs))
}

/// The side folder's entry of a program: the translator's fingerprint and the container in, the account out.
struct Account<'a> {
    native: &'a NativeProgram,
    ran: std::sync::atomic::AtomicBool,
}

impl Converter for Account<'_> {
    fn id(&self) -> &'static str {
        "table.reads"
    }
    fn version(&self) -> u32 {
        // Of this file's account and of its encoding.
        1
    }
    fn convert(&self, _: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        Ok(encode(worked_out(self.native).as_deref()))
    }
}

/// The account of `native`, the program `container` is translated from: out of the side folder `cache` if it
/// is there (by the translator's fingerprint, which names its source: another tracer is another account), else
/// worked out and put there. Without a folder it is worked out at every start.
fn kept(cache: Option<&Cache>, container: &[u8], native: &NativeProgram) -> Option<Vec<(u8, u32)>> {
    let Some(cache) = cache else {
        ACCOUNTS[0].fetch_add(1, Ordering::Relaxed);
        return worked_out(native);
    };
    let fingerprint = blake3::hash(&victory_shader::emit::translation_fingerprint());
    let input = [fingerprint.as_bytes().as_slice(), container].concat();
    for _ in 0..2 {
        let entry = Account { native, ran: std::sync::atomic::AtomicBool::new(false) };
        let Ok(path) = cache.get_or_convert(&entry, &input) else {
            break;
        };
        if let Some(account) = std::fs::read(&path).ok().and_then(|bytes| decode(&bytes)) {
            ACCOUNTS[usize::from(!entry.ran.load(Ordering::Relaxed))].fetch_add(1, Ordering::Relaxed);
            return account;
        }
        // An entry that does not read back goes, and is worked out and kept again.
        let _ = std::fs::remove_file(&path);
    }
    ACCOUNTS[0].fetch_add(1, Ordering::Relaxed);
    worked_out(native)
}

/// What the program `native` of `container`, whose translation is `host`, can read of its tables; `None`: not
/// known (every slot of its tables is made, as without the switch). Asked for only while the switch is on.
pub(crate) fn for_shader(container: &[u8], native: Option<&NativeProgram>, host: &HostShader) -> Option<Arc<Reads>> {
    let Some(pairs) = native.and_then(|native| kept(cache(), container, native)) else {
        ACCOUNTS[2].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    let mut counts = [0; 3];
    let reads = Reads::new(&pairs, host, &mut counts);
    for (total, n) in ACCOUNTS[3..6].iter().zip(counts) {
        total.fetch_add(n, Ordering::Relaxed);
    }
    Some(Arc::new(reads))
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_shader::emit::UserData;
    use victory_shader::native::{ComputeIo, StageIo};
    use victory_shader::resource::{Address, Descriptor, Role, RootIndexedView};
    use victory_shader::{HwStage, ResourceType, RootParam, UsedResource};

    /// A compute program whose user data is one table (s0): it loads the buffer descriptors at the table's bytes
    /// 0 and 0x20 (four dwords each), reads through the first and adds through the second. (The translator's
    /// own test programs, `emit/stride_tests.rs`.)
    const TWO_LOADS: &[u32] = &[
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xF408_0402,
        0xFA00_0020, // s_load_dwordx4 s[16:19], s[4:5], 0x20
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE030_2004,
        0x8002_0200, // buffer_load_dword v2, v0, s[8:11], 0 idxen offset:4
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE0C8_2004,
        0x8004_0200, // buffer_atomic_add v2, v0, s[16:19], 0 idxen offset:4
        0xBF81_0000, // s_endpgm
    ];

    fn program() -> NativeProgram {
        let entry = |kind, table_offset_dwords| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        };
        NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![entry(ResourceType::Srv, 0), entry(ResourceType::Uav, 8)],
            io: StageIo::Cs(ComputeIo { rsrc2: 3 << 1, threads: [4, 1, 1] }),
            code: TWO_LOADS.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }

    fn shader() -> HostShader {
        HostShader {
            stage: HwStage::Cs,
            dxil: Vec::new(),
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
        }
    }

    /// The code's two loads at fixed places are the account: descriptors 0 and 1 of the table, each by the four
    /// dwords of its load.
    #[test]
    fn the_account_is_the_descriptors_the_codes_loads_touch() {
        let native = program();
        assert_eq!(account(&native), Some(vec![(0, 0), (0, 1)]));
    }

    /// What the tracer says of an access decides: a computed place or an offset no table has makes the table
    /// "any"; a load of sixteen dwords touches two descriptors, one that starts in a descriptor's second half
    /// the next one too; an address no root parameter gives leaves the program not known; a buffer descriptor
    /// built around a table's address makes the table "any".
    #[test]
    fn the_account_follows_the_tracers_addresses() {
        let native = program();
        let p = spill::build(&native).expect("the program's code");
        let st = structure::structure(&p);
        let traced = resource::track(&p, &native.layout, native.stage, st.as_ref().ok()).expect("traced");
        // The two loads, in the tracer's order.
        let sites: Vec<_> = traced.scalar.iter().map(|s| s.0).collect();
        assert_eq!(sites.len(), 2, "the two table loads are the program's scalar accesses");
        let at = |offset, dynamic| Address { param: 0, offset, dynamic };
        let with = |accesses: Vec<(resource::Site, Address)>| Resources { scalar: accesses, ..Default::default() };
        // (Four dwords from byte 0x38 of the table: the end of descriptor 1, and into descriptor 2.)
        let res = with(vec![(sites[0], at(0, None)), (sites[1], at(0x38, None))]);
        assert_eq!(reads(&native, &p, &res), Some(vec![(0, 0), (0, 1), (0, 2)]));
        let some_value = p.inputs.first().expect("the program reads a register on entry").1;
        let res = with(vec![(sites[0], at(0, None)), (sites[1], at(0x20, Some(some_value)))]);
        assert_eq!(reads(&native, &p, &res), Some(vec![(0, 0), (0, u32::MAX)]), "a computed place: any");
        let res = with(vec![(sites[0], at(1 << 24, None))]);
        assert_eq!(reads(&native, &p, &res), Some(vec![(0, u32::MAX)]), "an offset no table has: any");
        let res = with(vec![(sites[0], at(0, None)), (sites[1], Address { param: MEMORY, offset: 0, dynamic: None })]);
        assert_eq!(reads(&native, &p, &res), None, "an address no root parameter gives: not known");
        let mut res = with(vec![(sites[0], at(0, None))]);
        res.descriptors.push(Descriptor {
            site: sites[0],
            role: Role::Resource,
            source: Source::Built { address: at(0, None), bits: 0, words: [0; 2] },
        });
        assert_eq!(reads(&native, &p, &res), Some(vec![(0, 0), (0, u32::MAX)]), "built around a table's address: any");
    }

    /// The widths of the memory instructions, by name; a name not known moves sixteen dwords.
    #[test]
    fn the_dwords_an_access_moves_are_read_from_its_name() {
        for (name, dwords) in [
            ("s_load_dword", 1),
            ("s_load_dwordx2", 2),
            ("s_load_dwordx4", 4),
            ("s_load_dwordx8", 8),
            ("s_load_dwordx16", 16),
            ("global_load_dwordx3", 3),
            ("global_load_ubyte", 1),
            ("global_store_short", 1),
            ("something_else", 16),
        ] {
            assert_eq!(access_dwords(name), dwords, "{name}");
        }
    }

    /// An account is held against the translation: a table whose base word the shader reads with no read in
    /// the account, a place halves move through that the account lacks, and a table with a view picked by a
    /// root constant that the account has at fixed places are each "any"; what agrees stays.
    #[test]
    fn an_account_is_held_against_the_translation() {
        let base = |slot| UserData { index: u32::from(slot), slot, root: RootType::Table, dword: 0 };
        let mut host = shader();
        host.user_data = vec![base(0), base(1), base(3)];
        host.half_views = vec![(0, 8), (1, 24), (4, 0)];
        host.root_indexed_views =
            vec![RootIndexedView { table_slot: 5, constant_slot: 6, constant_dword: 0, byte_offset: 0, shift: 5 }];
        let mut counts = [0; 3];
        // Table 0: reads 0 and 1 (the halves' place 8 dwords in is descriptor 1). Table 1: read 2 only, the
        // halves' place is descriptor 3. Table 2: read 0, its base word not among the shader's (stays). Table 3:
        // no read. Table 4: no read, halves. Table 5: fixed reads, a picked view. Table 7: any.
        let pairs = [(0, 1), (0, 0), (0, 1), (1, 2), (2, 0), (5, 0), (7, 4), (7, u32::MAX)];
        let reads = Reads::new(&pairs, &host, &mut counts);
        assert_eq!(counts, [1, 2, 1], "table 3; tables 1 and 4; table 5");
        assert_eq!(reads.table(0), Some([0, 1].as_slice()));
        assert_eq!(reads.table(1), None);
        assert_eq!(reads.table(2), Some([0].as_slice()));
        assert_eq!(reads.table(3), None);
        assert_eq!(reads.table(4), None);
        assert_eq!(reads.table(5), None);
        assert_eq!(reads.table(7), None);
        assert_eq!(reads.table(9), Some([].as_slice()), "a table the code reads nothing of");
        assert_eq!(reads.bits(0, 8), Some(0b11));
        assert_eq!(reads.bits(0, 1), Some(0b1), "only the slots the table has");
        assert_eq!(reads.bits(1, 8), None);
        assert_eq!(Reads::of(&[(1, 130), (1, 127)]).bits(1, 200), Some(1 << 127), "128 slots at most");
    }

    /// An account is worked out once and read from its folder after that; a damaged entry is worked out again
    /// and kept again; without a folder it is worked out every time.
    #[test]
    fn accounts_come_back_from_their_folder() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let native = program();
        let container = b"a console container".as_slice();
        let expected = Some(vec![(0, 0), (0, 1)]);
        let counts = |f: &dyn Fn() -> Option<Vec<(u8, u32)>>| {
            let before = [ACCOUNTS[0].load(Ordering::Relaxed), ACCOUNTS[1].load(Ordering::Relaxed)];
            assert_eq!(f(), expected);
            [ACCOUNTS[0].load(Ordering::Relaxed) - before[0], ACCOUNTS[1].load(Ordering::Relaxed) - before[1]]
        };
        assert_eq!(counts(&|| kept(Some(&cache), container, &native)), [1, 0], "worked out");
        assert_eq!(counts(&|| kept(Some(&cache), container, &native)), [0, 1], "read from the folder");
        assert_eq!(counts(&|| kept(Some(&cache), b"another container", &native)), [1, 0]);
        let mut entries = Vec::new();
        let mut folders = vec![dir.path().to_path_buf()];
        while let Some(folder) = folders.pop() {
            for entry in std::fs::read_dir(folder).unwrap().flatten() {
                if entry.path().is_dir() { folders.push(entry.path()) } else { entries.push(entry.path()) }
            }
        }
        assert_eq!(entries.len(), 2);
        for entry in entries {
            std::fs::write(entry, b"VTR1 broken").unwrap();
        }
        assert_eq!(counts(&|| kept(Some(&cache), container, &native)), [1, 0], "a damaged entry: worked out again");
        assert_eq!(counts(&|| kept(Some(&cache), container, &native)), [0, 1], "and kept again");
        assert_eq!(counts(&|| kept(None, container, &native)), [1, 0], "no folder: worked out every time");
    }

    /// Accounts come back from the side folder as they went in, known or not; anything else reads as nothing.
    #[test]
    fn accounts_round_trip_and_reject_damage() {
        for account in [None, Some(vec![]), Some(vec![(0, 0), (3, 17), (255, u32::MAX)])] {
            let bytes = encode(account.as_deref());
            assert_eq!(decode(&bytes), Some(account.clone()));
            assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
            let mut more = bytes.clone();
            more.extend([0; 4]);
            assert_eq!(decode(&more), None);
        }
        assert_eq!(decode(b"VSH1\0\0\0\0"), None);
        assert_eq!(decode(&[MAGIC.as_slice(), &1u32.to_le_bytes(), &256u32.to_le_bytes(), &0u32.to_le_bytes()].concat()), None);
    }
}
