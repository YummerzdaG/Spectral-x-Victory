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

**It is not a playable game yet: it shows the opening room at about 3 frames per second.**

## Where it stands (2026-11-25, code commit 3d7ac046)

Frame rates were measured on ceb7ef43, the commit before the loading fix (same rendering code). Measured on one machine: Windows 11, NVIDIA RTX 5090, AMD Ryzen 9 9950X3D. Gate runs of 15 minutes, cold shader cache;
no driver reset or device loss in any run.

| Build | Frame time in the world | Picture |
|---|---|---|
| fxceless/victory-fork a803c87c (before c96b4f2b) | 505-525 ms (about 2.0 fps) | the first room, without its walls |
| ceb7ef43 (this build's rendering code) | median 326 ms over the run, 302 ms in its second half (3.1-3.3 fps) | the opening room whole: lit walls, the fence over the window, posters, lettering, the yard outside |

A second run on the same build measured a steady median of 319 ms per frame. A loading crash seen in about 1 start in 3 on the build before this one is fixed here (one clean 7-minute run so far).

About 4,800 draws per frame; about 340 are still dropped because their pipeline does not translate, and about 630 indirect
draws are dropped.

Most of that gain is not ours: the speed and picture came with fxceless's commit c96b4f2b (depth bounds, faster defaults,
textures on the card in time), and the walls came with myokex's fixes, among them c6dc4d8c (a write through one view of a
page is seen at its other views).

## What this repository adds

- **Keyboard and mouse played like a PC game**: raw mouse input, every key rebindable in `[controls]` of `victory.toml`
  (see `victory.example.toml`). Also offered upstream as [#1529](https://github.com/Marvisak/VIctory/pull/1529) (open).
- **myokex's fixes merged and tested together** with fxceless's tree.
- **Tested settings**: `Play.cmd` uses only what passed our runs (see Settings).
- **Fixes offered upstream** to Marvisak/VIctory (list below; all still open, none merged).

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
$env:VICTORY_RELAY = "0"
target\release\victory.exe run "<your game folder>\<the title's exe>" --execute
```

The first run in the world compiles thousands of shaders and stutters for several minutes; they are cached for the next
run. Saves, settings and `crashes.log` are kept in `%LOCALAPPDATA%\victory\data`.

## Settings

| Setting | Value | Why |
|---|---|---|
| `VICTORY_RELAY` | `0` | the relay is on by default in this code (fxceless's setting); our numbers above were measured with it off and we have not finished testing it on our hardware. Remove the line from `Play.cmd` to use it |
| `[controls]` in `victory.toml` | see `victory.example.toml` | mouse sensitivity, inverted Y, key bindings |

Nothing else is needed. Leave `VICTORY_RELAY=2`, `VICTORY_LATE_WAIT=3`, `VICTORY_BVH_BUILDER` and `VICTORY_WAVE_WIDE` off:
in testing (ours or fxceless's) they caused crashes, device loss, a blue screen report or missing geometry.

## Known issues

- About 3 fps in the opening room; not playable.
- A loading crash seen in about 1 start in 3 on the build before this one is fixed here (one clean 7-minute run so far).
- Some draws are still dropped (above), so parts of scenes can be missing.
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
- **Marvisak** and every [VIctory](https://github.com/Marvisak/VIctory) contributor: the loader, runtime, Direct3D 12 back
  end and shader recompiler under all of it.
- **Reviewers and testers** on our pull requests: adamdotpy, DenRakEiw, mercuryVM, MichaelSmithAI, Vaximous.
- Every author keeps their authorship in the history; only our own commits are ours.

## License

GPL-3.0-or-later, like fxceless/victory-fork and VIctory (see `LICENSE`). The base's own README, with its full change list,
commands and switches, is in [`docs/victory-README.md`](docs/victory-README.md).
