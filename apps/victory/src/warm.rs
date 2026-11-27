//! `victory make-pipelines`: host pipelines made ahead of a run
//! (`known_pipelines`), in processes of their own: a compiler that crashes or
//! hangs costs one pipeline.
//!
//! With `VICTORY_SAMPLER_ORDER=1` each process writes what it made as a file
//! a run loads from (`VICTORY_PIPELINES_AHEAD=1`), and a pipeline counts as
//! made once its file is written. Without it what is made stays in the
//! driver's own cache on disk only, as in the fork this came from.
//!
//! Run it with the `VICTORY_*` set the runs have: the translation and the
//! kept order of static sampler states are part of every pipeline's name.

use std::collections::HashSet;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use victory_hle::known_pipelines as known;

/// Pipelines a process makes before another takes its place: the compiler's
/// and the translations' memory goes with it.
const AT_ONCE: usize = 200;
/// A pipeline that takes longer is taken for one the compiler hangs on.
const LONGEST: Duration = Duration::from_secs(180);

/// The pipelines' folder of the cache, and the translations'.
fn folders() -> Result<(PathBuf, PathBuf)> {
    let cfg = victory_core::Config::load()?;
    let shaders = cfg.cache_subdir("shaders")?;
    Ok((shaders.with_file_name("pipelines"), shaders))
}

/// What a process said of one pipeline: its number, the milliseconds, and
/// what came of it (1: made, 0: refused, 2: left out as in a run).
type Said = (usize, f64, u8);

/// What a process said at its end of the file it wrote: pipelines, bytes,
/// and pipelines not made for a static sampler state the list did not hold.
type Kept = (usize, usize, u64);

#[derive(Default)]
struct Totals {
    times: Vec<f64>,
    refused: usize,
    left_out: usize,
    crashed: usize,
    files: usize,
    kept: usize,
    bytes: usize,
    unlisted: u64,
    unwritten: usize,
}

pub fn run(
    jobs: Option<usize>,
    limit: Option<usize>,
    again: bool,
    used: bool,
    these: Option<String>,
    file: Option<u32>,
) -> Result<()> {
    let (dir, shaders) = folders()?;
    known::use_caches(dir.clone(), shaders);
    if let Some(these) = these {
        return make(&dir, &these, file);
    }
    let began = Instant::now();
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let fingerprint = known::fingerprint();
    // The files a run loads from, and the first number free among them.
    let keeps = known::keeps().then(known::files).flatten();
    match &keeps {
        Some((folder, next)) => {
            let (read, before, now) = known::list_sampler_states(&dir, cores);
            println!(
                "static sampler states of {read} shaders listed: {now} ({before} before), {:.0} s",
                began.elapsed().as_secs_f64()
            );
            println!("what is made is kept for runs (VICTORY_PIPELINES_AHEAD=1) in {}, from file {next}", folder.display());
        }
        None => println!(
            "VICTORY_SAMPLER_ORDER is not 1: what is made stays in the driver's own cache only (no files for VICTORY_PIPELINES_AHEAD)"
        ),
    }
    let next_file = AtomicU32::new(keeps.as_ref().map_or(0, |k| k.1));
    let keeps = keeps.is_some();
    let done_file = dir.join("warm-done.txt");
    let bad_file = dir.join("warm-bad.txt");
    let keys = known::keys(&dir);
    let listed = std::fs::read_to_string(&done_file).unwrap_or_default();
    let mut done: HashSet<&str> = HashSet::new();
    for line in listed.lines() {
        if let Some((of, key)) = line.split_once(' ')
            && of == fingerprint
        {
            done.insert(key);
        }
    }
    let bad = std::fs::read_to_string(&bad_file).unwrap_or_default();
    let bad: HashSet<&str> = bad.lines().filter_map(|l| l.split(' ').next()).collect();
    let early = std::fs::read_to_string(dir.join("early-pipelines.txt")).unwrap_or_default();
    let early: HashSet<&str> = early.lines().collect();
    // Those earlier runs drew with first.
    let mut all: Vec<usize> = (0..keys.len())
        .filter(|&n| {
            let key = keys[n].as_str();
            (again || !done.contains(key)) && !bad.contains(key) && (!used || early.contains(key))
        })
        .collect();
    all.sort_by_key(|&n| (!early.contains(keys[n].as_str()), n));
    all.truncate(limit.unwrap_or(usize::MAX));
    let jobs = jobs.unwrap_or(cores * 2 / 3).max(1);
    println!(
        "{} pipelines known, {} made before ({fingerprint}), {} bad; {} to make, {jobs} processes",
        keys.len(),
        done.len(),
        bad.len(),
        all.len()
    );
    let chunks: Vec<&[usize]> = all.chunks(AT_ONCE).collect();
    let next = AtomicUsize::new(0);
    let totals = Mutex::new(Totals::default());
    let done_out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&done_file)?);
    let bad_out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&bad_file)?);
    // What a process said of its pipelines counts: at once where the driver
    // keeps them, with its file where a file does.
    let settle = |said: &[Said], kept: Option<Kept>| {
        let mut totals = lock(&totals);
        for &(_, ms, came) in said {
            totals.times.push(ms);
            totals.refused += usize::from(came == 0);
            totals.left_out += usize::from(came == 2);
            let count = totals.times.len();
            if count.is_multiple_of(1000) {
                println!("{count} of {}, {:.0} s", all.len(), began.elapsed().as_secs_f64());
            }
        }
        if let Some((pipelines, bytes, unlisted)) = kept {
            totals.files += usize::from(pipelines > 0);
            totals.kept += pipelines;
            totals.bytes += bytes;
            totals.unlisted += unlisted;
        }
        drop(totals);
        let mut out = lock(&done_out);
        for &(n, _, _) in said {
            let _ = writeln!(out, "{fingerprint} {}", keys[n]);
        }
    };
    std::thread::scope(|s| {
        for _ in 0..jobs.min(chunks.len()) {
            s.spawn(|| {
                while let Some(&chunk) = chunks.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let mut rest: Vec<usize> = chunk.to_vec();
                    while !rest.is_empty() {
                        let file = keeps.then(|| next_file.fetch_add(1, Ordering::Relaxed));
                        let (said, kept, ended) = match child(&rest, file) {
                            Ok(heard) => heard,
                            Err(why) => {
                                // No pipeline is to blame: left for the next time.
                                println!("a process for {} pipelines did not start: {why}", rest.len());
                                lock(&totals).unwritten += rest.len();
                                break;
                            }
                        };
                        let Some(why) = ended else {
                            settle(&said, kept);
                            break;
                        };
                        // It ended at the pipeline after the last it spoke of.
                        let at = said.len();
                        let Some(&n) = rest.get(at) else {
                            // After its last pipeline. With files, its file
                            // is not written and nothing of it counts; without,
                            // the driver has what it made.
                            if keeps {
                                println!("a process of {} pipelines ended before its file was written: {why}", rest.len());
                                lock(&totals).unwritten += rest.len();
                            } else {
                                settle(&said, None);
                            }
                            break;
                        };
                        println!("pipeline {n} {}: {why}", keys[n]);
                        let _ = writeln!(lock(&bad_out), "{} {why}", keys[n]);
                        lock(&totals).crashed += 1;
                        if keeps {
                            // What it made went with it: all but that one again.
                            rest.remove(at);
                        } else {
                            // What it made is the driver's already.
                            settle(&said, None);
                            rest.drain(..=at);
                        }
                    }
                }
            });
        }
    });
    let mut totals = totals.into_inner().unwrap_or_else(|e| e.into_inner());
    totals.times.sort_by(f64::total_cmp);
    let times = &totals.times;
    let at = |q: f64| times.get((times.len() as f64 * q) as usize).copied().unwrap_or(0.0);
    println!(
        "{} done in {:.0} s ({} have no host pipeline, {} are left out as in a run, {} ended their process); ms each: median {:.1}, p90 {:.1}, p99 {:.1}, most {:.0}, sum {:.0} s",
        times.len(),
        began.elapsed().as_secs_f64(),
        totals.refused,
        totals.left_out,
        totals.crashed,
        at(0.5),
        at(0.9),
        at(0.99),
        times.last().copied().unwrap_or(0.0),
        // (An empty sum is -0.)
        times.iter().sum::<f64>().abs() / 1e3
    );
    if keeps {
        println!(
            "kept for runs: {} pipelines in {} files, {:.1} MB; {} not made for a static sampler state the list did not hold (0 expected); {} left for the next time (their process did not start or did not write its file)",
            totals.kept,
            totals.files,
            totals.bytes as f64 / (1 << 20) as f64,
            totals.unlisted,
            totals.unwritten
        );
    }
    Ok(())
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// What was heard of a process: what it said of each pipeline in turn, what
/// it said of its file, and how it ended if not well.
type Heard = (Vec<Said>, Option<Kept>, Option<String>);

/// Has a process make `these` and, with `file`, write them as that file.
/// `Err`: it could not be started.
fn child(these: &[usize], file: Option<u32>) -> Result<Heard, String> {
    let list: Vec<String> = these.iter().map(usize::to_string).collect();
    let spawned = std::env::current_exe().and_then(|exe| {
        use std::os::windows::process::CommandExt;
        const IDLE_PRIORITY_CLASS: u32 = 0x40;
        let mut command = Command::new(exe);
        command.args(["make-pipelines", "--these", &list.join(",")]);
        if let Some(file) = file {
            command.args(["--file", &file.to_string()]);
        }
        command
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .creation_flags(IDLE_PRIORITY_CLASS)
            .spawn()
    });
    let mut process = spawned.map_err(|e| e.to_string())?;
    let Some(out) = process.stdout.take() else {
        let _ = process.kill();
        return Err("its output cannot be read".to_owned());
    };
    let process = Mutex::new(process);
    let (heard, over) = (Mutex::new(Instant::now()), AtomicBool::new(false));
    let hung = AtomicBool::new(false);
    let mut said = Vec::new();
    let mut kept = None;
    std::thread::scope(|s| {
        s.spawn(|| {
            while !over.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(500));
                if lock(&heard).elapsed() > LONGEST {
                    hung.store(true, Ordering::Relaxed);
                    let _ = lock(&process).kill();
                    return;
                }
            }
        });
        for line in BufReader::new(out).lines().map_while(Result::ok) {
            *lock(&heard) = Instant::now();
            let words: Vec<&str> = line.split(' ').collect();
            match words.as_slice() {
                ["made", n, ms, came] => {
                    if let (Ok(n), Ok(ms), Ok(came)) = (n.parse(), ms.parse(), came.parse()) {
                        said.push((n, ms, came));
                    }
                }
                ["kept", _, pipelines, bytes, unlisted] => {
                    if let (Ok(pipelines), Ok(bytes), Ok(unlisted)) = (pipelines.parse(), bytes.parse(), unlisted.parse()) {
                        kept = Some((pipelines, bytes, unlisted));
                    }
                }
                _ => {}
            }
        }
        over.store(true, Ordering::Relaxed);
    });
    let status = lock(&process).wait();
    let well = status.as_ref().is_ok_and(|s| s.success()) && (file.is_none() || kept.is_some());
    if well {
        return Ok((said, kept, None));
    }
    let why = if hung.load(Ordering::Relaxed) {
        format!("hung for {} s", LONGEST.as_secs())
    } else {
        status.map_or_else(|e| e.to_string(), |s| format!("{s}"))
    };
    Ok((said, None, Some(why)))
}

/// What such a process does.
fn make(dir: &Path, these: &str, file: Option<u32>) -> Result<()> {
    let these: Vec<usize> = these.split(',').map(|n| n.parse().context("--these")).collect::<Result<_>>()?;
    if file.is_some() {
        // Beside other processes on one list of static sampler states.
        known::take_sampler_states_as_listed();
    }
    let mut out = std::io::stdout();
    known::make(dir, &these, |n, came| {
        let _ = match came {
            None => writeln!(out, "at {n}"),
            Some((ms, came)) => {
                let came = match came {
                    known::Came::Refused => 0,
                    known::Came::Made => 1,
                    known::Came::LeftOut => 2,
                };
                writeln!(out, "made {n} {ms:.2} {came}")
            }
        };
        let _ = out.flush();
    });
    let mut code = 0;
    if let Some(number) = file {
        match known::keep(number) {
            Ok((pipelines, bytes)) => {
                let _ = writeln!(out, "kept {number} {pipelines} {bytes} {}", known::unlisted());
            }
            Err(e) => {
                let _ = writeln!(out, "file {number} not written: {e}");
                code = 3;
            }
        }
    }
    // Without what a run's end does (nothing to save, the host's threads).
    let _ = out.flush();
    std::process::exit(code)
}
