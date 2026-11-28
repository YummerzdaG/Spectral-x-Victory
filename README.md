# Spectral x Victory: a VIctory PC port fork

> **No game files are in this repository or linked from it, and none ever will be.** You need your own copy of the
> game. This project is not affiliated with or endorsed by the game's developer or publisher. Issues or comments that
> ask for game files or link to them are deleted.

This is a fork of [VIctory](https://github.com/Marvisak/VIctory), a compatibility layer that runs an Xbox Series title
natively on Windows through Direct3D 12. It is built on [fxceless/victory-fork](https://github.com/fxceless/victory-fork)
(this branch contains all of fxceless/victory-fork's `main` as of 2026-11-26), plus our own work and fixes taken from
other GPL-3.0 forks and pull requests ([docs/port/CREDITS.md](docs/port/CREDITS.md)). Nearly all of the layer is upstream's and
fxceless's. Our part is a long run of speed and picture fixes, each one behind its own `VICTORY_*` switch (off by
default) and measured on a real card before the launcher turned it on.

Project lead and tester: **Yummerz0038**. The work was AI-assisted.

**It is not a finished game experience.** Play runs at about 19-22 fps on a high-end PC (below). Cutscenes are
slower, and several picture and gameplay faults are still open ([What still doesn't work](#what-still-doesnt-work)).

## Measured results

All numbers come from one PC: Windows 11, NVIDIA RTX 5090, AMD Ryzen 9 9950X3D, the Series X profile at 1440p, the
diagnostics build, and a warm shader cache. Frame times are means from PresentMon or the layer's frame log, over at
least 180 s, in interleaved pairs. One run of a scene spreads about ±4 ms, so a single-run difference under ~5 ms
proves nothing.

| Date | Build / step | Scene | Frame time |
|---|---|---|---|
| 2026-11-24 | fxceless/victory-fork a803c87c (our starting point) | first room | 505-525 ms (about 2 fps) |
| 2026-11-25 | 833a19a3: relay first stage, card memory windows | first room, lit | 255-271 ms (3.7-3.9 fps) |
| 2026-11-25 | 6612b073: fxceless's "run 253" speed set | the cell, world | 111.6 ms (about 9 fps) |
| 2026-11-26 | fe289c13: small buffers on the card (fx #1227) | first room | 109.5 -> 92.5 ms |
| 2026-11-26 | bf26bf1a: heap locks (KNOWN_HOLES, HEAP_SYNC_BLOCKS) | first room | 85 -> 67 ms |
| 2026-11-26 | 1d9e1401: LOOKUP_CACHE, HEAP_LOCKS, CARD_HASH_WIDE | first room | 65.5 -> 55.8 ms |
| 2026-11-27 | d7c316ad (c39): the c39 speed stack | cell / boat | 1.3-4.7 ms faster; long frames ~6 % -> under 1 % |
| 2026-11-27 | GATHER_SEGMENTS, TABLE_ROOM + TABLE_WAIT | cell / house | cell 46.0-46.8 ms, house 58.0 -> 55.3 ms |
| 2026-11-28 | **f4526c86 (this branch)**: the c39e card stack | the opening, in play | 57.0 -> 53.5 ms and 53.2 -> 46.3 ms |

Where it stands now (f4526c86 with [docs/port/launcher.cmd](docs/port/launcher.cmd)): about **46-47 ms a frame in the cell (about
21-22 fps)**, **46-54 ms in the opening's play** and **about 55 ms in the house**. There were no GPU crashes in the
gate runs. Memory use is about 26-27 GB of private memory in play and 15 GB or more of card memory. The open world is
heavier: 8,000-11,000 draws a frame and frames of 70-350 ms in its busiest places.

Every step and every rejected idea is in [docs/port/FINDINGS.md](docs/port/FINDINGS.md). Every launcher switch is in
[docs/port/SETTINGS.md](docs/port/SETTINGS.md).

## Build

Requirements:
- Windows 10 or 11 x64 and a CPU with AVX2.
- A Direct3D 12 GPU with shader model 6.6 and mesh shaders. We tested NVIDIA only.
- Plenty of free memory commit: the title uses about 26-30 GB in play. Enlarge the paging file if `crashes.log`
  reports Windows error 1455.
- [Rust](https://rustup.rs). The version is pinned in `rust-toolchain.toml` and installed for you.
- The Visual Studio Build Tools with "Desktop development with C++" (Rust's MSVC linker).

```powershell
git clone https://github.com/YummerzdaG/Spectral-x-Victory.git
cd Spectral-x-Victory
cargo xtask install-hooks
cargo build --profile diag -p victory --features diagnostics
```

This gives `target\diag\victory.exe`, the build all the numbers above were measured with. A plain release build
(`cargo build --release -p victory`, giving `target\release\victory.exe`) also works, but it has not been timed. A few
switches (meters, frame shots) exist only in the diagnostics build.

Optional checks: `cargo xtask policy` (the asset policy) and `cargo test --workspace` (needs no game data; some
tests run on the GPU, use `--features diagnostics` for the software adapter).

## Using the launcher

1. Copy [docs/port/launcher.cmd](docs/port/launcher.cmd) anywhere you like.
2. Open it in a text editor and fill in the five values under "Your paths":
   - `GAME_DIR`: the folder of your own copy of the game.
   - `GAME_EXE_NAME`: the name of the game's .exe in that folder.
   - `VICTORY_EXE`: the `victory.exe` you built.
   - `CACHE_DIR`: an empty folder for translated shaders and saved pipelines. Use a new one for each build.
   - `LOG_DIR`: a folder for run logs.
3. Optional: copy the `[controls]` part of `victory.example.toml` next to the launcher as `victory.launcher.toml`. It
   holds mouse sensitivity, inverted Y and key bindings; we use `mouse_sensitivity = 4.0`.
4. If your CPU is not a Ryzen 9 9950X3D, remove `/affinity FFFF ` from the start line (it pins the game to that CPU's
   V-Cache die).
5. Double-click it. The console stays empty; the run's log is written to `LOG_DIR`.

The first runs translate the game's shaders and build its pipelines, so they stutter for several minutes. Each run
after that, in places you have already visited, is smoother. Keyboard and mouse are on: the window holds the mouse
while it has focus, and Alt-Tab or Esc frees it. Saves, settings and `crashes.log` are kept in
`%LOCALAPPDATA%\victory\data`.

## What still doesn't work

As of 2026-11-28, on f4526c86 with the launcher's settings:

- **Speed.** About 21 fps in play on an RTX 5090 + 9950X3D, below the 25 fps goal. The open world's busiest places
  stutter (70-350 ms frames). The worst frames are the submit thread copying 125-160 MB.
- **Cutscenes** are slower than play, mostly because texture and model streaming arrives late. Other characters can
  show low-detail models at the start of a cutscene.
- **Ray tracing is off.** The structure builder and ray hit shading do not run yet (`VICTORY_BVH_NO_HIT=1` makes rays
  see an empty scene). As a result:
  - interiors by day are too dark, windows are over-bright and bloom and haze are heavy, because there is no bounced
    light;
  - reflections are wrong (a side mirror shows a flat smear);
  - some shadows are wrong.
- **Picture faults that come and go:** lighting flicker while moving, foliage flashing, textures that glitch in
  cutscenes and while driving, a car door's inner panel drawn black, and purple or pink areas seen through some glass.
- **Three compute programs are refused by the driver** at creation (`E_INVALIDARG`), and about 280-300 draws a frame
  have no pipeline.
- **Car bug:** in one car the engine does not start and you cannot get out. The input reaches the game. The cause is
  not found yet: the audio voices are suspected (see docs/port/FINDINGS.md).
- **No audio on in-game phone calls** (all other sound plays). A fix is designed but not in this branch.
- Tested on NVIDIA only. AMD and Intel GPUs are untested here.
- A GPU hang or driver reset can still happen. Restart the game if it does.

Bug reports are welcome as issues. Include your GPU, driver version, what you saw and your `crashes.log`. **Never
attach game files.**

## Licence

GPL-3.0-or-later, like VIctory and fxceless/victory-fork (see `LICENSE` at the root). See [docs/port/CREDITS.md](docs/port/CREDITS.md)
for every source and its licence. The BCPack tables in `crates/victory-formats/src/bcpack-tables.bin` are upstream's
documented exception ([docs/asset-policy.md](docs/asset-policy.md)) and are not covered by the licence.

## More

- [docs/port/SETTINGS.md](docs/port/SETTINGS.md): every launcher switch and its measured effect.
- [docs/port/FINDINGS.md](docs/port/FINDINGS.md): what worked, what didn't and why, known bugs.
- [docs/port/CREDITS.md](docs/port/CREDITS.md): every source and its licence.
- [docs/fork-README.md](docs/fork-README.md): fxceless/victory-fork's own README (its full change list and switches), and upstream VIctory's under it.
