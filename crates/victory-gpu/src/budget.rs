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
}

/// The machine, asked once (after the host device is made: the card's
/// memory is the adapter's). A card of unknown size counts as 8 GB.
pub(crate) fn machine() -> Machine {
    static MACHINE: OnceLock<Machine> = OnceLock::new();
    *MACHINE.get_or_init(|| {
        let ram = installed_ram();
        let adapter = crate::host::host().and_then(|h| h.dedicated_video_memory()).unwrap_or(8 << 30);
        let said = std::env::var("VICTORY_CARD_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).map(|mb| mb << 20);
        let mut card = said.unwrap_or(adapter);
        if let Some(cap) = card_cap() {
            card = card.min(cap);
        }
        let m = Machine { ram, card };
        tracing::info!(
            "machine: {} MB installed memory, {} MB of the card's own memory for the defaults (the adapter says {} MB{}{}); defaults from it: card copies of windows up to {} MB",
            ram >> 20,
            card >> 20,
            adapter >> 20,
            if said.is_some() { ", VICTORY_CARD_MB set" } else { "" },
            card_cap().map_or(String::new(), |c| format!(", VICTORY_CARD_BUDGET_MB caps the budget at {} MB", c >> 20)),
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

/// The default of `VICTORY_CARD_WINDOWS_MB` for `m`: half of what the card
/// has over 8 GB, at most 4,096 MB (8 GB: none; 12 GB: 2,048; 16 GB and
/// more: 4,096, the launcher's setting that measured 5-7% faster on the
/// 32 GB card). The card copies of windows add their bytes on the card and
/// take none from the PC (the CPU's side exists either way), and each is
/// still made only while a fifth of the budget is free.
pub(crate) fn windows_default(m: Machine) -> u64 {
    const GB: u64 = 1 << 30;
    (m.card.saturating_sub(8 * GB) / 2).min(4 * GB) & !((1 << 20) - 1)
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
    fn window_default_follows_the_card() {
        let gb = |g: u64| Machine { ram: 16 << 30, card: g << 30 };
        assert_eq!(windows_default(gb(4)), 0);
        assert_eq!(windows_default(gb(8)), 0);
        assert_eq!(windows_default(gb(12)), 2048 << 20);
        assert_eq!(windows_default(gb(16)), 4096 << 20);
        assert_eq!(windows_default(gb(32)), 4096 << 20);
    }
}
