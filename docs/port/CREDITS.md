# Credits and licences

**Project lead and tester: Yummerz0038.**

This branch is licensed **GPL-3.0-or-later** (`LICENSE` at the root, `license` in `Cargo.toml`), like the projects it
is built on. Every commit by another author keeps that author in the history. Code we ported by hand names its source
(repository, author, commit or pull request) in its commit message, and usually in a comment beside the code.

## The base

| Project | Licence | What it is here |
|---|---|---|
| [Marvisak/VIctory](https://github.com/Marvisak/VIctory), by Marvisak and contributors | GPL-3.0-or-later | The layer itself: loader, runtime, HLE modules, Direct3D 12 back end, shader recompiler. |
| [fxceless/victory-fork](https://github.com/fxceless/victory-fork), by fxceless and contributors | GPL-3.0-or-later | The base of this branch: all of its `main` up to 2026-11-26, plus five later commits cherry-picked with `-x` (d036cea8, 2440c7bb, af23c652, f9e0371a, d154dcb1). Its speed set ("run 253") is the core of the launcher. |

The pull requests to fxceless/victory-fork and to upstream that are in this branch, with their authors as the
history gives them:

- fxceless/victory-fork: #999 (texture copy-back), #1002 (brunofgmag: tiled cascade shadows), #1227 (KyleS98: the
  three-step copy list), #1320 and #1321 (cccw), #1366 (spk), #1367 (Ym1r1710), #1385 (SalmanBarkat,
  hand port), #1392 and #1395 (n-romanovich), #1407 (PiloteCode), #1409 (wilu222, a port of upstream #1390), #854
  (PiloteCode, hand port), #1371 and #1372 (the faults they name, fixed with our own code), #613 (C-GDev: skip the intro movies), #1421 (DoktorTK: idea only, our own code), and the
  merged PRs by Noname0202, Kamiloj9, pgm1207, bawhen, AscilCH, armin, ALFREDOHDEZ, sedzz and Pablo Barros.
- Marvisak/VIctory: #3358 (reeledMarek, hand port), #1778, #3124, plus the upstream commits 6f36cdf9 and e53474cd
  that our fixes follow.

## Other forks we took code from

All of them are GPL-3.0 or GPL-3.0-or-later, so they are compatible with this branch. We checked on 2026-11-28 with
GitHub's licence field, or with the repository's `LICENSE` and `Cargo.toml` in our read-only mirror where the
repository is no longer reachable.

| Source | Licence | What we took |
|---|---|---|
| [myokex/victory-amd](https://github.com/myokex/victory-amd) | GPL-3.0 (fork of fxceless/victory-fork) | Seven commits by myokex (texture spans, page arrays, compute group offsets, a write seen at a page's other views, ...), and `VICTORY_EARLY_DEPTH` (c3723f3, hand port). |
| Op-lite/victory-scarlett | GPL-3.0-or-later (mirror; repository gone) | `VICTORY_D16_BITS` and the early-depth form (411a745, hand port). |
| [Yaekai/victory-scarlett-3070](https://github.com/Yaekai/victory-scarlett-3070) | GPL-3.0 | `VICTORY_PLANE_NOW` (183ac80f, 50bd954e, hand port); the idea and check of `VICTORY_READY_ONCE` (its table memo). |
| avatarmanz/VIctory-7900XTX | GPL-3.0-or-later (mirror; repository gone) | `VICTORY_HEAP_PASS_ASIDE` / `HEAP_SPREAD` (f672130, 2aa8134, hand port). |
| RyanCase94/victory-Rycas | GPL-3.0-or-later (mirror; repository gone) | `VICTORY_SECTION_MB` (1b602841, hand port), 920423a9. |
| [trustno1-coder/VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA) | GPL-3.0 | `VICTORY_PIPELINE_WAIT_ONCE` (fxceless issue #1181). |
| [wolfattack199/victory-fork](https://github.com/wolfattack199/victory-fork) | GPL-3.0 | A span shorter than its head (37dd9397, hand port). |
| [ExoCalibra/victory-exo](https://github.com/ExoCalibra/victory-exo) | GPL-3.0 | A test of the indirect budget, by TG0000 (9d963d54). |
| [xeno756/vey-love-you-all](https://github.com/xeno756/vey-love-you-all) | GPL-3.0 | A Series S quality patch (off by default). |
| Neptune VE (by Traffic & imgone; published as a source archive) | GPL-3.0-or-later (its `LICENSE`, fxceless-based) | Hand ports, all off by default: texture-stability switches, `TEXTURE_CATCH_UP_MS`, `HEAP_SYNC_BLOCKS`' block rule. |

## Ideas only (no code taken)

| Source | Licence | What |
|---|---|---|
| [Dolberthi/neptune-dolberth-nvidia-8gb](https://github.com/Dolberthi/neptune-dolberth-nvidia-8gb) | GPL-3.0 | The library-save stall and the logging-thread stall (our `LIBRARY_SAVE_APART`, `LOG_THREAD`). |
| [clankenjoyer/victory-fps](https://github.com/clankenjoyer/victory-fps) | GPL-3.0, but its own history says parts came from GPL-2.0-only projects | Read only; nothing taken. |
| XCL (xcl-dev/xcl) | GPL-2.0-only when it was read; GPL-3.0-or-later since 2026-11-27 | A reference for fxceless's base only (as fxceless's own README says). No XCL code is in this branch. |
| SnickeredMG/specific-assets-vctry | AGPL-3.0 | Read for ideas only. |
| Steenax6, Vice-Tay, Belobug, cool_fox / codec-d and other GPL-3.0 forks | GPL-3.0 | Scouted and measured; the ideas we didn't port are listed in FINDINGS.md. |

## Third-party code and data inside the tree

- `crates/victory-formats/src/bcpack-tables.bin`: the BCPack format's constant tables, from upstream VIctory, under
  upstream's documented exception (`docs/asset-policy.md`). The repository's licence does not cover them.
- `crates/victory-formats/src/xma/tables.rs`: tables converted from FFmpeg's `wmaprodata.h` (LGPL-2.1-or-later, used
  under GPL-3.0-or-later as that licence allows), from upstream.
- Rust crate dependencies (`Cargo.lock`): the same set as fxceless/victory-fork's `main`. Compared with upstream,
  `zlib-rs` (Zlib licence) replaces `miniz_oxide` / `adler2`. All of them are GPL-3.0-compatible permissive licences.

## Contributors in this branch's history

Besides Marvisak's and upstream's contributors: fxceless, myokex, ALFREDOHDEZ, cccw, armin, Bruno Magalhães
(brunofgmag), spk, sedzz, pgm1207, oddiums, cxccxc, bawhen, ZazaJr24, Pablo Barros, Noname0202, Martin Hartfelder,
Kamiloj9, Geckomacabre, Carver, C-GDev, AscilCH, and our own commits as claude-PORT. Reviewers and testers on our
pull requests: adamdotpy, DenRakEiw, mercuryVM, MichaelSmithAI, Vaximous.

The work in this branch was AI-assisted.
