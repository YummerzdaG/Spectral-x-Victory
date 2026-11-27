//! A loop's iteration limit taken in the branch that enters its latch ([`loop_one_exit`]),
//! so that the loop keeps one exit and a wave's lanes are together again after it. A child
//! module of `lower`, so that it shares the emitter's state.

use super::*;

/// `VICTORY_LOOP_ONE_EXIT=1`: a loop closed by a plain jump from a latch of its own (the
/// console compiler's loops: `s_cbranch_scc1 latch`, the latch restores EXEC and falls into the
/// header) is cut at its iteration limit in the branch that enters the latch, and a lane at the
/// limit leaves by the loop's own exit and runs on, as a loop closed by a conditional branch
/// already does. Unset, as before: such a lane leaves the program from the latch
/// ([`Lower::abort_block`]). The loop then has two exits that never meet, so the block after
/// it does not post-dominate it, and a host that brings a wave's lanes together at
/// post-dominators (NVIDIA) runs the rest of the program once for each round some lane leaves
/// in: a wave operation after the loop sees only the lanes that left together. The water's
/// tile list lost entries that way on a 32-lane host
/// (`water_shading:CS_TransmissionVolumetrics_GenerateTiles`, whose lanes leave the loop over
/// a tile's light slices in different rounds and then allocate their slots by lane masks), and
/// the volumetrics passes dispatched over the list left those tiles dark. DXC removes such
/// loop exits from HLSL for the same reason; this DXIL does not pass through it. Loops of
/// another shape (a latch several branches or a jump reach) keep the way out of the program.
/// Part of the translation: the shader cache keys on it (`victory-gpu`'s does). A test can
/// choose for its own thread.
pub(in crate::emit) fn loop_one_exit() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_LOOP_ONE_EXIT.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_LOOP_ONE_EXIT").is_ok_and(|v| v.trim() == "1"))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`loop_one_exit`], for its thread only.
    pub(in crate::emit) static TEST_LOOP_ONE_EXIT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

impl<'a> Lower<'a> {
    /// [`loop_one_exit`]: `to`, a target of the branch closing IR block `from`, as a loop's
    /// latch: a block only that branch reaches, closed by a plain jump back to a counted
    /// header (the console compiler's loops: `s_cbranch_scc1 latch`, the latch restores EXEC
    /// and falls into the header). The header.
    pub(super) fn latch_of(&self, from: usize, to: usize) -> Option<usize> {
        if !loop_one_exit() {
            return None;
        }
        let LaneExit::Jump(header) = self.x.st.exits[to] else {
            return None;
        };
        let back = header != to && self.counters.contains_key(&header) && self.rpo[header] <= self.rpo[to];
        let mut ways_in = self.x.p.blocks[to].preds.iter().filter(|&&q| self.block[q].is_some());
        (back && ways_in.next() == Some(&from) && ways_in.next().is_none()).then_some(header)
    }

    /// [`Self::count_iteration`] for a back edge to header `to` that goes through the latch
    /// block `latch` ([`Self::latch_of`]), counted here, in the block whose branch enters the
    /// latch: at the limit the branch goes the other way, out of the loop by its own exit.
    /// The latch hands the count to the header when it is lowered (`exit`).
    pub(super) fn count_latch(&mut self, to: usize, latch: usize, p: u8) -> V {
        let (next, over) = self.next_iteration(to, p);
        self.latch_next.insert(latch, next);
        over
    }
}
