//! A cheap clock for what is timed tens of thousands of times a frame (`VICTORY_TICK_CLOCK=1`; off by default).
//!
//! The steps of a submission, the refreshes of host copies and the copies of title memory are each timed for the
//! frame-rate lines, and a copy in place asks the time to forget its faults: 60 to 75 thousand readings of the
//! clock a frame on the submitting thread, 2.2 ms a frame with what `std::time::Instant` does around each (skp, the
//! cell: `QueryPerformanceCounter` 1.5 ms, the 128-bit arithmetic that turns its ticks into nanoseconds 0.5). With
//! the switch those timers read the processor's tick counter (`rdtsc`): no call, no arithmetic until a time is
//! added up, and one multiplication then. Only where the counter runs at one rate whatever the processor does
//! (CPUID 8000_0007h, EDX bit 8); elsewhere, and without the switch, the usual clock.
//!
//! What changes: nothing but how those times are measured. The frame-rate lines' times of the copies and of the
//! lists' steps lose the part that was the clock's own reading, a few tenths of a millisecond a frame.

use std::sync::OnceLock;
use std::time::Instant;

/// A moment of the hot timers' clock ([`now`]).
#[derive(Clone, Copy)]
pub(crate) enum Moment {
    /// By the processor's tick counter.
    Ticks(u64),
    /// By the usual clock.
    Clock(Instant),
}

impl Moment {
    /// Whole microseconds from this moment to now.
    #[inline]
    pub(crate) fn micros(self) -> u64 {
        match self {
            Moment::Ticks(then) => micros_of(ticks().wrapping_sub(then), rate().map_or(0, |(rate, _)| rate)),
            Moment::Clock(then) => then.elapsed().as_micros() as u64,
        }
    }
}

/// This moment: by the tick counter with the switch, else by the usual clock.
#[inline]
pub(crate) fn now() -> Moment {
    if rate().is_some() { Moment::Ticks(ticks()) } else { Moment::Clock(Instant::now()) }
}

/// With the switch: whole milliseconds since the tick counter was first read here. `None` without it (the caller
/// keeps its own clock).
#[inline]
pub(crate) fn millis() -> Option<u64> {
    let (rate, first) = rate()?;
    Some(micros_of(ticks().wrapping_sub(first), rate) / 1000)
}

/// `ticks` of the counter in whole microseconds, at `rate`: 2^32 over the ticks of a microsecond.
#[inline]
fn micros_of(ticks: u64, rate: u64) -> u64 {
    ((u128::from(ticks) * u128::from(rate)) >> 32) as u64
}

/// The processor's tick counter (0 where there is none to read).
#[inline]
fn ticks() -> u64 {
    #[cfg(target_arch = "x86_64")]
    #[allow(unused_unsafe)]
    // SAFETY: reads a counter; every x86-64 processor has the instruction.
    unsafe {
        std::arch::x86_64::_rdtsc()
    }
    #[cfg(not(target_arch = "x86_64"))]
    0
}

/// With the switch, where the tick counter can be used: its rate ([`micros_of`]) and its first reading.
fn rate() -> Option<(u64, u64)> {
    static RATE: OnceLock<Option<(u64, u64)>> = OnceLock::new();
    *RATE.get_or_init(|| {
        if !std::env::var_os("VICTORY_TICK_CLOCK").is_some_and(|v| v == "1") {
            return None;
        }
        let found = measure();
        match found {
            Some((rate, _)) => tracing::info!(
                "the steps' and copies' timers read the processor's tick counter (VICTORY_TICK_CLOCK=1): {:.1} ticks a microsecond",
                (1u64 << 32) as f64 / rate as f64
            ),
            None => tracing::info!(
                "VICTORY_TICK_CLOCK=1: this processor's tick counter does not run at one rate, or its rate could not be \
                 measured: the usual clock stays"
            ),
        }
        found
    })
}

/// The tick counter's rate against the usual clock, over five milliseconds, and its reading at their start;
/// `None` if the processor does not say its counter runs at one rate, or the rate found makes no sense.
fn measure() -> Option<(u64, u64)> {
    if !steady() {
        return None;
    }
    let (first, started) = (ticks(), Instant::now());
    while started.elapsed() < std::time::Duration::from_millis(5) {
        std::hint::spin_loop();
    }
    let (passed, micros) = (ticks().wrapping_sub(first), started.elapsed().as_nanos() as f64 / 1000.0);
    let a_microsecond = passed as f64 / micros;
    // (From 100 MHz to 20 GHz.)
    (100.0..=20_000.0).contains(&a_microsecond).then(|| (((1u64 << 32) as f64 / a_microsecond) as u64, first))
}

/// Whether the processor says its tick counter runs at one rate in every power state (an invariant TSC).
fn steady() -> bool {
    #[cfg(target_arch = "x86_64")]
    #[allow(unused_unsafe)]
    // SAFETY: CPUID is there on every x86-64 processor; the leaf is asked for only if the processor has it.
    unsafe {
        use std::arch::x86_64::__cpuid;
        __cpuid(0x8000_0000).eax >= 0x8000_0007 && __cpuid(0x8000_0007).edx & (1 << 8) != 0
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::{measure, micros_of, ticks};

    /// Ticks become microseconds by the rate: 2^32 over the ticks of a microsecond.
    #[test]
    fn ticks_are_turned_into_microseconds_by_the_rate() {
        let rate = ((1u64 << 32) as f64 / 3000.0) as u64;
        assert_eq!(micros_of(0, rate), 0);
        assert_eq!(micros_of(2_999, rate), 0, "under a microsecond");
        assert!((999..=1000).contains(&micros_of(3_000_000, rate)));
        // An hour of ticks: no overflow on the way.
        assert!((3_599_990_000..=3_600_000_000).contains(&micros_of(3_000 * 3_600_000_000, rate)));
    }

    /// The counter measured against the usual clock tells a sleep's length as that clock does.
    #[test]
    fn the_tick_counter_tells_the_time_the_clock_tells() {
        let Some((rate, first)) = measure() else {
            return; // no steady tick counter here
        };
        assert!(ticks() >= first);
        let (then, started) = (ticks(), std::time::Instant::now());
        std::thread::sleep(std::time::Duration::from_millis(30));
        let (by_ticks, by_clock) = (micros_of(ticks() - then, rate), started.elapsed().as_micros() as u64);
        assert!(by_clock >= 30_000);
        assert!(by_ticks.abs_diff(by_clock) <= by_clock / 100 + 200, "{by_ticks} us by the counter, {by_clock} us by the clock");
    }
}
