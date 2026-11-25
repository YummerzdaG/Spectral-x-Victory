//! `VICTORY_STALE_SCAN=<MB per second>` (diagnostics builds): pages of a
//! buffer copy that the write tracking reports unwritten since their last
//! copy are compared with title memory, within that byte budget. A page
//! that differs at three checks in a row is counted stale: the title
//! changed it and nothing told the copy. Each page is looked at in one
//! second of eight, so the checks of one page are seconds apart.

use crate::watch::PAGE;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

struct State {
    spent: u64,
    streak: BTreeMap<usize, u8>,
    logged: u32,
    last_report: u64,
}

static STATE: Mutex<State> = Mutex::new(State {
    spent: 0,
    streak: BTreeMap::new(),
    logged: 0,
    last_report: 0,
});
static CHECKED: AtomicU64 = AtomicU64::new(0);
static DIFFERED: AtomicU64 = AtomicU64::new(0);
static STALE: AtomicU64 = AtomicU64::new(0);

fn setting() -> Option<(u64, Instant)> {
    static S: OnceLock<Option<(u64, Instant)>> = OnceLock::new();
    *S.get_or_init(|| {
        let mb: u64 = std::env::var("VICTORY_STALE_SCAN").ok()?.parse().ok()?;
        (mb > 0).then(|| (mb << 20, Instant::now()))
    })
}

/// A clean page `page` (in pages of [`PAGE`]) of the copy at `data`, which
/// holds title memory `[start, start + len)`.
pub(crate) fn check(data: *const u8, start: usize, len: usize, page: usize) {
    let Some((rate, began)) = setting() else { return };
    let at = page * PAGE;
    if at < start || at + PAGE > start + len {
        return;
    }
    let elapsed = began.elapsed();
    let second = elapsed.as_secs();
    if (page as u64 ^ (page as u64 >> 7)) % 8 != second % 8 {
        return;
    }
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if s.spent + PAGE as u64 > (elapsed.as_secs_f64() * rate as f64) as u64 {
        return;
    }
    s.spent += PAGE as u64;
    let mut title = vec![0u8; PAGE];
    if !crate::host::read_into(at as *const u8, &mut title) {
        return;
    }
    CHECKED.fetch_add(1, Ordering::Relaxed);
    // SAFETY: a whole page inside the copy's mapping.
    let copy = unsafe { std::slice::from_raw_parts(data.add(at - start), PAGE) };
    if copy == &title[..] {
        s.streak.remove(&at);
    } else {
        DIFFERED.fetch_add(1, Ordering::Relaxed);
        let n = s.streak.entry(at).or_insert(0);
        *n = n.saturating_add(1);
        if *n == 3 {
            STALE.fetch_add(1, Ordering::Relaxed);
            if s.logged < 64 {
                s.logged += 1;
                let differ = copy.iter().zip(&title).filter(|(a, b)| a != b).count();
                let zero = copy.iter().all(|&b| b == 0);
                tracing::warn!(
                    page = format_args!("{at:#x}"),
                    copy = format_args!("{start:#x}+{len:#x}"),
                    differ,
                    copy_all_zero = zero,
                    "stale scan: a page reported unwritten differs from title memory at 3 checks in a row"
                );
            }
        }
    }
    if second >= s.last_report + 10 {
        s.last_report = second;
        tracing::info!(
            "stale scan: {} pages checked, {} differed, {} stale (3 checks in a row), {} pages on a streak",
            CHECKED.load(Ordering::Relaxed),
            DIFFERED.load(Ordering::Relaxed),
            STALE.load(Ordering::Relaxed),
            s.streak.len()
        );
    }
}
