# claude-PORT / VIctory fork

> **No game files are included or linked, and none ever will be.** You need your own copy of the game (your own dump of the
> Xbox Series version you own). This project is not affiliated with or endorsed by the game's developer or publisher.
> Issues or comments that ask for game files, or link to them, are deleted.

This build runs an Xbox Series title natively on Windows through Direct3D 12. It is built on
[fxceless/victory-fork](https://github.com/fxceless/victory-fork), with fixes from
[myokex/victory-amd](https://github.com/myokex/victory-amd), and all of it builds on
[Marvisak/VIctory](https://github.com/Marvisak/VIctory). Nearly all of the code is theirs. This repository adds keyboard
and mouse controls, tests each published commit on an RTX 5090, and sends general fixes upstream as pull requests. It is
worked on by a tester together with Claude (AI-assisted).

**It is not a playable game yet: it shows the opening room and cutscenes at about 3.7-3.9 frames per second.**

## Where it stands (2026-11-25, code commit 833a19a3)

Measured on one machine: Windows 11, NVIDIA RTX 5090, AMD Ryzen 9 9950X3D. Gate runs, no driver reset or device loss in
any of them.

| Build | Frame time in the world | Picture |
|---|---|---|
| fxceless/victory-fork a803c87c | 505-525 ms (about 2.0 fps), 15 min cold | the first room, without its walls |
| ceb7ef43 | median 326 ms, 302 ms once settled (3.1-3.3 fps), 15 min cold, relay off | the opening room whole, but its interior dark |
| eb5ce609 (the previous release) | 445-466 ms (about 2.2 fps), 7 min warm, relay off | the interior lit for the first time: ceiling lights, walls, door, floor, bunks, hair and clothing in colour |
| **this build, 833a19a3**, with `Play.cmd`'s settings | 255-271 ms (3.7-3.9 fps), 7 min warm | the same lit room; the cell window's glass and chain-link with the yard, its people and the tower behind it |

The room draws about 4,800-5,000 draws per frame at the cell window. Of this build's gain over the previous release, most
comes from the relay's first stage (`VICTORY_RELAY=1`, fxceless's code, now tested on our machine: 9-16% at the same view)
and keeping more of the title's memory on the card (`VICTORY_CARD_WINDOWS_MB=4096`, ours: 5-7%). All numbers are from one
machine, a few runs each.

Most of the earlier gains are not ours: the speed and picture of ceb7ef43 came with fxceless's commit c96b4f2b, and the
walls with myokex's fixes (among them c6dc4d8c). What lit the interior is ours (first item below).

## What this repository adds

- **Record counts of structured buffers read by index** (9ae17530): the title's shaders read a structured buffer's record
  count as data; it is now the buffer's raw size over its stride. This is what lit the room. The same finding went upstream
  as [#1762](https://github.com/Marvisak/VIctory/pull/1762) (open).
- **The loading crash fixed** (DirectStorage: a raw read the kernel cannot land in a guarded destination is read into our
  own buffer and copied in). It was seen in about 1 start in 3 on the build before.
- **Keyboard and mouse played like a PC game**: raw mouse input, letters by key position whatever the layout, every key
  rebindable in `[controls]` of `victory.toml` (see `victory.example.toml`). Also offered upstream as
  [#1529](https://github.com/Marvisak/VIctory/pull/1529) (open).
- **A compute fix**: the alpha-transmission prefilter now runs on 32-lane cards.
- **Pull requests to fxceless/victory-fork merged and tested together** (#32, #349, #229, #51, #280b, #25), by Noname0202,
  Kamiloj9, pgm1207, bawhen, AscilCH and armin; and myokex's fixes.
- **Faster frames, measured and switchable**: `VICTORY_CARD_WINDOWS_MB` keeps the title's memory windows on the card
  (GPU time 167 -> 152 ms per frame in our runs); `VICTORY_ECHO_SKIP` stops the relay re-reading its own write-back.
  Measured but left off: `VICTORY_CARD_HASH_WIDE` (a 64-thread hash for the card's change detection: -65 ms of our card
  work per frame, but one unexplained black area in one test frame) and `VICTORY_FOLD_BUFFERS` (ported by hand from another fork, credited in the code).
- **The window no longer collapses when you drag its border or title bar** with the mouse captured (also pushed to
  fxceless/victory-fork as #577, re-tested there by its reporter).
- **The intro movies can be skipped**: `VICTORY_SKIP_BINK=1` (from fxceless/victory-fork #613 by C-GDev); off by default.
- **fxceless's placed-texture change** 310c6eb6 merged and gated.
- **Tested settings**: `Play.cmd` uses only what passed our runs (see Settings).

## Build

Requirements: Windows 10 or 11 x64, a CPU with AVX2, a Direct3D 12 GPU with shader model 6.6 and mesh shaders, plenty of
free memory commit (the title uses around 20 GB in play), [Rust](https://rustup.rs) (the version is pinned in
`rust-toolchain.toml` and installed for you), and the Visual Studio Build Tools with the "Desktop development with C++"
workload (Rust's MSVC linker).

```powershell
git clone https://github.com/claude-PORT/VIctory.git
cd VIctory
git checkout release
rustup toolchain install
cargo build --release -p victory
```

This produces `target\release\victory.exe` (about 15 minutes on our machine while it was busy with other builds).

Optional checks (the tests need no game files; some run on the GPU, and a few use the DXIL validator `dxil.dll` from the
Windows SDK):

```powershell
cargo xtask policy
cargo test --workspace
```

## Run

Double-click **`Play.cmd`** and drag the title's `.exe` (or the folder that holds it) onto it, or paste its path when asked.
It remembers the path and starts the title at high priority. By hand:

```powershell
$env:VICTORY_RELAY = "1"; $env:VICTORY_CARD_WINDOWS_MB = "4096"; $env:VICTORY_ECHO_SKIP = "1"
target\release\victory.exe run "<your game folder>\<the title's exe>" --execute
```

The first run in the world compiles thousands of shaders and stutters for several minutes; they are cached for the next
run. Saves, settings and `crashes.log` are kept in `%LOCALAPPDATA%\victory\data`.

## Settings

| Setting | Value | Why |
|---|---|---|
| `VICTORY_RELAY` | `1` | the relay's first stage: two 7-minute runs and several 4-minute runs kept the GPU, 9-16% faster at the same view. The code's default is the second stage (`2`), which gave nothing more here and has a blue-screen report elsewhere. `0` turns it off |
| `VICTORY_CARD_WINDOWS_MB` | `4096` | keeps the title's memory windows on the card: 5-7% faster; uses about 3-5 GB more memory. Delete the line if Windows reports error 1455 |
| `VICTORY_ECHO_SKIP` | `1` | the relay does not re-read its own write-back: about 2% |
| `VICTORY_SKIP_BINK` | off | `1` skips the intro movies |
| `[controls]` in `victory.toml` | see `victory.example.toml` | mouse sensitivity, inverted Y, key bindings |

Nothing else is needed. Leave `VICTORY_LATE_WAIT=3`, `VICTORY_BVH_BUILDER`, `VICTORY_WAVE_WIDE` and
`VICTORY_INDIRECT_WINDOW` off: in testing (ours or fxceless's) they caused crashes, device loss, a blue screen report,
missing geometry, or were slower.

## Known issues

- About 3.7-3.9 fps in the opening room; not playable. Cutscenes are much slower (about 1 fps in the club scene): texture
  uploads take most of each frame there.
- In cutscenes, other characters often show as their lowest-detail models (no face, flat colours): their detailed models
  and textures arrive too late. Being worked on.
- At the first playable moment after the cell-window cutscene, the player's face and neck can be missing (only hair and
  clothes drawn). Being worked on.
- Shadow edges show stair-step blocks: the title's shadow rays need its ray-tracing structures, which are not built yet,
  so some shadow tiles come out unshadowed. Ray-traced lighting does not run yet.
- 106 structured buffer views are still left unconverted, so some lighting data is still wrong.
- Shadowed areas outside the opening room are untested.
- A GPU hang or driver reset can still happen. Close the title and start it again.
- Tested on an RTX 5090 (ours) and the GPUs fxceless and myokex report. Other GPUs: please report.
- Windows error 1455 in `crashes.log` means not enough memory commit: close other programs or enlarge the paging file.

Bug reports are welcome as issues: GPU, driver version, what you saw, and `crashes.log`. Never attach game files or dumps.
Problems that also happen on fxceless/victory-fork belong there.

## Our pull requests to Marvisak/VIctory (all open)

- [#1951](https://github.com/Marvisak/VIctory/pull/1951): skip barriers whose before and after states are equal
- [#1762](https://github.com/Marvisak/VIctory/pull/1762): structured buffer views as raw views of the same bytes (NVIDIA
  read 0 through them, which left the world black; the diagnosis and fix came from fxceless, credited)
- [#1563](https://github.com/Marvisak/VIctory/pull/1563): link mesh and pixel programs whose mesh outputs pass 32 KiB
- [#1529](https://github.com/Marvisak/VIctory/pull/1529): keyboard and mouse played like a PC game, rebindable `[controls]`
- [#638](https://github.com/Marvisak/VIctory/pull/638): GPU diagnostics: what a hang waits for, a look under a black frame

## Credits

- **fxceless** and the contributors to [fxceless/victory-fork](https://github.com/fxceless/victory-fork): the work that got
  the world drawn and the frame rate up. This repository is their tree plus the changes listed above.
- **myokex** ([myokex/victory-amd](https://github.com/myokex/victory-amd)): the fixes that brought the room's walls back.
- **Noname0202, Kamiloj9, pgm1207, bawhen, AscilCH, armin**: the fxceless/victory-fork pull requests merged here.
- **Marvisak** and every [VIctory](https://github.com/Marvisak/VIctory) contributor: the loader, runtime, Direct3D 12 back
  end and shader recompiler under all of it.
- **Reviewers and testers** on our pull requests: adamdotpy, DenRakEiw, mercuryVM, MichaelSmithAI, Vaximous.
- Every author keeps their authorship in the history; only our own commits are ours.

## License

GPL-3.0-or-later, like fxceless/victory-fork and VIctory (see `LICENSE`). The base's own README, with its full change list,
commands and switches, is in [`docs/victory-README.md`](docs/victory-README.md).
