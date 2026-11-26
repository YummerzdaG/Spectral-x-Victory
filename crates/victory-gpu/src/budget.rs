//! What this machine has, and the budgets sized from it.
//!
//! The port must not lean on a big PC for its frame rate: players have 16
//! or 32 GB of memory and a card of 8 to 12 GB, the PC it is made on has
//! 62 GB and a card of 32 GB. So the defaults that spend memory are sized
//! from what the machine reports at the start ([`machine`]), and two
//! switches make a smaller machine on a big one for tests:
//! - `VICTORY_CARD_BUDGET_MB` caps the budget of the card's memory the
//!   system gives us (`Host::video_memory`), and with it everything sized
//!   from it: the texture queue's room, the card copies of title buffers
//!   and windows, and the defaults below. It does not keep the driver from
//!   using more (render targets and other host textures are made whatever
//!   the budget says), so a run's line "the card: N MB in use" over the cap
//!   is what a card of that size would have moved into the PC's memory.
//! - `VICTORY_CARD_MB` says the card's own memory instead of the adapter's
//!   number (the defaults only; the budget is the system's or the cap).
//!
//! The PC's memory is capped from outside our code: `victory run` puts
//! itself in a job object (`victory_hle::modules::lifecycle::limit_memory`,
//! `VICTORY_JOB_WORKING_SET_MB`, `VICTORY_JOB_MEMORY_MB`).

use std::sync::OnceLock;

/// `VICTORY_CARD_BUDGET_MB` in bytes, if set (0 or unparsable: unset).
pub(crate) fn card_cap() -> Option<u64> {
    static CAP: OnceLock<Option<u64>> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("VICTORY_CARD_BUDGET_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&mb| mb > 0)
            .map(|mb| mb << 20)
    })
}

/// The machine as the defaults see it: installed memory and the card's
/// own memory, in bytes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Machine {
    pub ram: u64,
    pub card: u64,
    /// The budget of the card's memory the system gives us when first
    /// asked (`Host::video_memory`, under `VICTORY_CARD_BUDGET_MB`); the
    /// card's own memory if it cannot be asked.
    pub budget: u64,
}

/// The machine, asked once after the host device is made (the card's
/// memory is the adapter's, the budget the system's). A card of unknown
/// size counts as 8 GB.
pub(crate) fn machine() -> Machine {
    static MACHINE: OnceLock<Machine> = OnceLock::new();
    if MACHINE.get().is_none() && crate::host::host().is_none() {
        // Before the host device: nothing to size from yet, and nothing
        // kept, so a later ask gets the card's numbers. Sized as no copies.
        return Machine { ram: installed_ram(), card: 0, budget: 0 };
    }
    *MACHINE.get_or_init(|| {
        let ram = installed_ram();
        let adapter = crate::host::host().and_then(|h| h.dedicated_video_memory()).unwrap_or(8 << 30);
        let said = std::env::var("VICTORY_CARD_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).map(|mb| mb << 20);
        let mut card = said.unwrap_or(adapter);
        if let Some(cap) = card_cap() {
            card = card.min(cap);
        }
        let budget = crate::host::host().and_then(|h| h.video_memory()).map_or(card, |[budget, ..]| budget);
        let m = Machine { ram, card, budget };
        tracing::info!(
            "machine: {} MB installed memory, {} MB of the card's own memory (the adapter says {} MB{}{}), a budget of {} MB; defaults from it: card copies of title buffers up to {} MB, of windows up to {} MB",
            ram >> 20,
            card >> 20,
            adapter >> 20,
            if said.is_some() { ", VICTORY_CARD_MB set" } else { "" },
            card_cap().map_or(String::new(), |c| format!(", VICTORY_CARD_BUDGET_MB caps the budget at {} MB", c >> 20)),
            budget >> 20,
            buffers_default(m) >> 20,
            windows_default(m) >> 20,
        );
        m
    })
}

/// Physical memory the system reports.
fn installed_ram() -> u64 {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return 16 << 30;
    }
    m.ullTotalPhys
}

/// What the card copies of title buffers and windows may take in all: what
/// nine tenths of the budget (the texture queue's line, `resource::room`)
/// leaves over [`COPIES_KEEP`]. mem-budget 11-25 (c14d, launcher set): at a
/// budget of 8,192 MB with 2,312 MB of copies the textures got 2,073 MB,
/// 4,706 of their passes found no room and the cell was drawn unlit and
/// untextured; at 12,288 MB with 2,441 MB of copies they got 3,003 MB and
/// the picture held. Render targets were 2.9 GB and the rest of the card's
/// use (levels on demand, pipelines, the driver) 2.1-3.3 GB in every arm.
pub(crate) fn copies_room(m: Machine) -> u64 {
    (m.budget / 10 * 9).saturating_sub(COPIES_KEEP)
}

/// What the copies leave the rest: render targets (2.9 GB at the launcher's
/// size), other use (2.5 GB) and textures (3 GB, the least that drew the
/// cell whole).
const COPIES_KEEP: u64 = 8704 << 20;

/// The default of `VICTORY_CARD_BUFFERS_MB` for `m`: [`copies_room`], at most
/// 1,024 MB (the default before; title buffers' copies come first: shaders
/// write them, and in the PC's memory the CPU looks for those writes).
pub(crate) fn buffers_default(m: Machine) -> u64 {
    copies_room(m).min(1 << 30) & !((1 << 20) - 1)
}

/// The default of `VICTORY_CARD_WINDOWS_MB` for `m`: what [`copies_room`]
/// leaves after [`buffers_default`], at most 4,096 MB (the launcher's
/// setting that measured 5-7% faster on the 32 GB card). Budget 8,192 MB:
/// none; 12,288 MB: 1,331 MB; 16 GB and more: 4,096. The card copies of
/// windows add their bytes on the card and take none from the PC (the
/// CPU's side exists either way).
pub(crate) fn windows_default(m: Machine) -> u64 {
    (copies_room(m) - buffers_default(m)).min(4 << 30) & !((1 << 20) - 1)
}

/// Whether sizes set by switch (`VICTORY_CARD_BUFFERS_MB`,
/// `VICTORY_CARD_WINDOWS_MB`, `VICTORY_CARD_BUFFERS_MIN_KB`) are held to
/// the card's budget ([`copies_room`]); `VICTORY_CARD_COPIES_FIT=0` takes
/// them as given. The launcher sets 1,536 MB of title buffers and every
/// title buffer on the card (64 KiB): on the 32 GB card that fits, and on
/// a 12 GB card the same set drew a black world (RyanCase94, 1,280 MB with
/// MIN_KB=64). Held to the budget, the same launcher set runs on both.
fn fit() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_COPIES_FIT").is_none_or(|v| v != "0"))
}

/// The most bytes of title buffers' card copies: the switch's size held to
/// [`copies_room`], else [`buffers_default`].
pub(crate) fn buffers_most(m: Machine, asked: Option<u64>) -> u64 {
    match asked {
        Some(b) if fit() && m.budget > 0 => b.min(copies_room(m)) & !((1 << 20) - 1),
        Some(b) => b,
        None => buffers_default(m),
    }
}

/// The most bytes of windows' card copies: what [`copies_room`] leaves
/// after the buffers' `buffers` (the switch's size at most, else 4,096 MB).
pub(crate) fn windows_most(m: Machine, asked: Option<u64>, buffers: u64) -> u64 {
    match asked {
        Some(w) if fit() && m.budget > 0 => w.min(copies_room(m).saturating_sub(buffers)) & !((1 << 20) - 1),
        Some(w) => w,
        None => windows_default(m),
    }
}

/// What every title buffer under 1 MiB on the card takes there besides
/// the buffers' most: some 3,700 copies of 64 KiB each, twice for those
/// shaders write (run 274).
const SMALL_COPIES: u64 = 512 << 20;

/// Whether `VICTORY_CARD_BUFFERS_MIN_KB` under 1 MiB is kept: when
/// [`copies_room`] holds the buffers' `buffers` and [`SMALL_COPIES`] more.
pub(crate) fn small_copies_fit(m: Machine, buffers: u64) -> bool {
    !fit() || m.budget == 0 || copies_room(m) >= buffers + SMALL_COPIES
}

/// Where mapped host buffers were made (diagnostics: which code holds the
/// PC memory the driver hands out for upload and shared buffers). Each
/// buffer's CPU address with its bytes and the code that asked for it;
/// entries stay after the buffer is gone (the newest at an address wins),
/// so the memory map can say whose buffers lived in each block the driver
/// keeps.
#[cfg(feature = "diagnostics")]
pub(crate) mod sites {
    use std::collections::BTreeMap;
    use std::sync::Mutex;

    /// Address -> (bytes, site index).
    static AT: Mutex<BTreeMap<usize, (u64, u16)>> = Mutex::new(BTreeMap::new());
    /// Site names (file:line), by index.
    static NAMES: Mutex<Vec<&'static std::panic::Location<'static>>> = Mutex::new(Vec::new());
    /// At most this many addresses are kept (about 40 MB).
    const MOST: usize = 1 << 20;

    pub(crate) fn note(data: *mut u8, bytes: u64, site: &'static std::panic::Location<'static>) {
        let index = {
            let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
            match names.iter().position(|&n| std::ptr::eq(n, site) || (n.file() == site.file() && n.line() == site.line())) {
                Some(i) => i,
                None => {
                    names.push(site);
                    names.len() - 1
                }
            }
        } as u16;
        let mut at = AT.lock().unwrap_or_else(|e| e.into_inner());
        if at.len() >= MOST && !at.contains_key(&(data as usize)) {
            return;
        }
        at.insert(data as usize, (bytes, index));
    }

    /// For allocations `(base, bytes)`: the sites whose buffers began inside
    /// them, with the allocations that held one and the bytes of the
    /// newest buffer at each address, largest first; and the allocations
    /// that held none.
    pub(crate) fn attribute(allocations: &[(usize, usize)]) -> (Vec<(String, u64, u64)>, (u64, u64)) {
        let at = AT.lock().unwrap_or_else(|e| e.into_inner());
        let names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
        let mut per: Vec<(u64, u64)> = vec![(0, 0); names.len()];
        let mut none = (0u64, 0u64);
        for &(base, len) in allocations {
            let mut seen = vec![false; names.len()];
            let mut any = false;
            for (_, &(bytes, site)) in at.range(base..base + len) {
                let s = site as usize;
                per[s].1 += bytes;
                if !seen[s] {
                    seen[s] = true;
                    per[s].0 += 1;
                }
                any = true;
            }
            if !any {
                none.0 += 1;
                none.1 += len as u64;
            }
        }
        let mut out: Vec<(String, u64, u64)> = per
            .into_iter()
            .enumerate()
            .filter(|(_, p)| p.0 > 0)
            .map(|(i, (n, bytes))| {
                let l = names[i];
                let file = l.file().rsplit(['/', '\\']).next().unwrap_or(l.file());
                (format!("{file}:{}", l.line()), n, bytes)
            })
            .collect();
        out.sort_by_key(|o| std::cmp::Reverse(o.2));
        (out, none)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copies_follow_the_budget() {
        let mb = |b: u64| Machine { ram: 16 << 30, card: b << 20, budget: b << 20 };
        for b in [4096, 7300, 8192] {
            assert_eq!(buffers_default(mb(b)), 0, "{b}");
            assert_eq!(windows_default(mb(b)), 0, "{b}");
        }
        assert_eq!(buffers_default(mb(11_000)), 1024 << 20);
        assert_eq!(windows_default(mb(11_000)), 172 << 20);
        assert_eq!(buffers_default(mb(12_288)), 1024 << 20);
        assert_eq!(windows_default(mb(12_288)), 1331 << 20);
        assert_eq!(windows_default(mb(16_384)), 4096 << 20);
        assert_eq!(windows_default(mb(31_419)), 4096 << 20);
        let launcher = (Some(1536u64 << 20), Some(4096u64 << 20));
        let held = |b: u64| {
            let buffers = buffers_most(mb(b), launcher.0);
            (buffers >> 20, windows_most(mb(b), launcher.1, buffers) >> 20, small_copies_fit(mb(b), buffers))
        };
        assert_eq!(held(8192), (0, 0, false));
        assert_eq!(held(11_000), (1196, 0, false));
        assert_eq!(held(12_288), (1536, 819, true));
        assert_eq!(held(31_419), (1536, 4096, true));
    }
}
