//! One tracing setup for every binary.
//!
//! Filter with `VICTORY_LOG` (falls back to `RUST_LOG`), e.g.
//! `VICTORY_LOG=victory_loader=trace,info`. Debug and trace output exist
//! only in builds with the `diagnostics` feature; a plain release build
//! logs info and above whatever the filter asks for.

use tracing_subscriber::EnvFilter;
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// The most verbose level this build can log.
const CAP: LevelFilter = if cfg!(feature = "diagnostics") {
    LevelFilter::TRACE
} else {
    LevelFilter::INFO
};

pub fn init(default_level: &str) {
    let filter = std::env::var("VICTORY_LOG")
        .or_else(|_| std::env::var("RUST_LOG"))
        .ok()
        .and_then(|v| EnvFilter::try_new(v).ok())
        .unwrap_or_else(|| EnvFilter::new(default_level));
    let layer = tracing_subscriber::fmt::layer().with_target(true);
    if log_thread() {
        let _ = tracing_subscriber::registry()
            .with(CAP)
            .with(filter)
            .with(layer.with_writer(|| Queued))
            .try_init();
    } else {
        let _ = tracing_subscriber::registry()
            .with(CAP)
            .with(filter)
            .with(layer.with_writer(std::io::stderr))
            .try_init();
    }
}

/// `VICTORY_LOG_THREAD=1` (off by default): log lines go through a bounded
/// queue to a thread of their own, which writes them to stderr. A line that
/// finds the queue full is dropped and counted, never waited for: every
/// thread wrote its own lines, the submit thread too, and with the log
/// redirected to a file (the launcher's, on D:) a write could hold it up
/// (Dolberthi measured stalls up to 1.76 s under paging). The writer says
/// how many were dropped before its next line. Lines still queued when the
/// process ends are lost (the queue is nearly always empty).
fn log_thread() -> bool {
    std::env::var_os("VICTORY_LOG_THREAD").is_some_and(|v| v == "1")
}

/// Lines the queue holds at most.
const QUEUED_LINES: usize = 16384;

/// Lines dropped since the writer last said so.
static DROPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn queue() -> &'static std::sync::mpsc::SyncSender<Vec<u8>> {
    static QUEUE: std::sync::OnceLock<std::sync::mpsc::SyncSender<Vec<u8>>> = std::sync::OnceLock::new();
    QUEUE.get_or_init(|| {
        let (lines, queued) = std::sync::mpsc::sync_channel::<Vec<u8>>(QUEUED_LINES);
        let _ = std::thread::Builder::new().name("victory-log".into()).spawn(move || {
            use std::io::Write;
            for line in queued {
                let mut err = std::io::stderr().lock();
                let dropped = DROPPED.swap(0, std::sync::atomic::Ordering::Relaxed);
                if dropped > 0 {
                    let _ = writeln!(err, "({dropped} log lines dropped: the log queue was full, VICTORY_LOG_THREAD=1)");
                }
                let _ = err.write_all(&line);
            }
        });
        lines
    })
}

/// The writer [`log_thread`] gives the log: each formatted line goes to the
/// queue.
struct Queued;

impl std::io::Write for Queued {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if queue().try_send(buf.to_vec()).is_err() {
            DROPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
