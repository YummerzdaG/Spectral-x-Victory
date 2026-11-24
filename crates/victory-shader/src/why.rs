//! Diagnostics: with `VICTORY_WHY_INST` set, some failure reasons name the
//! instruction that defined the value they stopped on, as in
//! `a descriptor neither loaded nor built (v_mov_b32)`. Without it the
//! reasons are unchanged, so reports and reason counts stay comparable.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WHY_INST").is_some())
}

/// `reason`, with `detail()` appended in parentheses when diagnostics are on.
/// Each distinct text is kept for the process's life (a few hundred at most:
/// reasons times instruction names).
pub fn with(reason: &'static str, detail: impl FnOnce() -> String) -> &'static str {
    if !on() {
        return reason;
    }
    static SEEN: OnceLock<Mutex<HashMap<String, &'static str>>> = OnceLock::new();
    let text = format!("{reason} ({})", detail());
    let mut seen = SEEN
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(&s) = seen.get(&text) {
        return s;
    }
    let s: &'static str = Box::leak(text.clone().into_boxed_str());
    seen.insert(text, s);
    s
}
