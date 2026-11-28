# Findings

What we measured from 2026-11-24 to 2026-11-28: what worked, what didn't and why, and the bugs still open. Numbers are
from one PC (Windows 11, RTX 5090, Ryzen 9 9950X3D, Series X profile, diagnostics build). One run of a scene spreads
about ±4 ms, so we only trust interleaved pairs, and a gap under ~5 ms from single runs is noise.

## Where the time goes

A frame of the game is made by the title's own code (CPU, unchanged), five recording threads, the layer's submit
thread, and the card. For most of this work the wall moved between three places:

1. **Keeping the game's unified memory in step with the PC's split memory.** The console has one memory for the CPU
   and the GPU; a PC has two. The layer guards the game's memory pages, finds what the CPU wrote, copies it to the
   card, and copies the card's writes back. Most of the gains below are about doing less of that, or doing it off
   the frame's path: hashing on the card, keeping buffers and windows in card memory, a write journal, remembered
   holes, fewer locks.
2. **The descriptor heap.** The game rewrites its descriptor heap all the time. The layer mirrors it into host
   tables, and our threads and the game's queued behind one lock for it. That lock, and later the ring of
   per-draw table slots running dry, cost the most in play.
3. **Pipelines and streaming.** On a cold cache the driver builds hundreds of pipelines at once. Without care, the
   passes that build a character are dropped (no skin or hair), and long frames come whenever a new place is seen.
   Cutscenes are mostly streaming-bound.

## What worked (in the launcher)

Each step was gated by interleaved pairs, with the picture compared and no GPU crash.

| When | Change | Effect |
|---|---|---|
| 11-24 | Record counts of structured buffers read by index (buffer size over stride) | The first room's interior lit for the first time; about 2,200 more draws a frame run. |
| 11-24 | A raw DirectStorage read the kernel cannot land in a guarded page goes through our own buffer | The loading crash (about 1 start in 3) gone. |
| 11-25 | `RELAY=1` (first stage only), `CARD_WINDOWS_MB=4096` | 9-16 % and 5-7 %. |
| 11-25 | fx #1002 (brunofgmag): tiled cascade shadow programs translated exactly | Fence and leaf shadows are back, and the 16-pixel steps along outlines are gone. |
| 11-25 | `SECTION_MB=2` (after RyanCase94), the upload pool, `TEXTURE_NO_WAIT` | Cutscene median frame 882 -> 347 -> 235 ms, no frame over 0.6 s. |
| 11-25 | fxceless's "run 253" set | About 205 -> 113 ms in the world. |
| 11-26 | `CARD_BUFFERS_*` (needs fx #1227, KyleS98's three-step copy list) | 109.5 -> 92.5 ms; the game's GPU work 75 -> 39 ms. |
| 11-26 | `ASYNC_PRESENT=1` | 94 -> 86 ms. |
| 11-26 | Known holes + `HEAP_SYNC_BLOCKS` | 89.1 -> 74.9 ms (-16 %). |
| 11-26 | `LOOKUP_CACHE` + `HEAP_LOCKS` | 65.5 -> 62.5 ms. |
| 11-26 | `CARD_HASH_WIDE=1` | 61.3 -> 55.8 ms (-9 %), and it cures the black cores in the sun and the sea's glints. |
| 11-26 | `EARLY_DEPTH=1` (from myokex/victory-amd) | Glass no longer smears over a character's hair; no cost. |
| 11-26 | `/affinity FFFF` (the 9950X3D's V-Cache die) | 3-5 ms (5-8 %). CPU-specific. |
| 11-27 | The c39 speed stack (20 switches) | 1.3-4.7 ms; long frames ~6 % -> under 1 %. |
| 11-27 | `SAMPLER_ORDER` + `BVH_NO_HIT` | The indoor white haze with black speckles gone; the sun the right colour. |
| 11-27 | `GATHER_SEGMENTS` | Card time at the house 46 -> 29-31 ms. |
| 11-27 | `TABLE_ROOM` + `TABLE_WAIT` | 0 dropped draws in play (shadows, lighting, lens flares came back); house 58.0 -> 55.3 ms. |
| 11-27 | The water's paired form + one-exit loops for three programs | The sea is teal, not black; no dark squares. |
| 11-27 | `WINDOW_UPLOAD` | About 3.3 GB less RAM; frame the same. |
| 11-28 | The c39e card stack | 57.0 -> 53.5 and 53.2 -> 46.3 ms in the opening's play. |
| 11-28 | `UPLOAD_AFTER_COPY` | The shirt and face mosaic is gone: a texture bake's result had been overwritten by an upload that landed after the bake's copy. |

## What didn't work, and why

We don't repeat an idea marked NO unless the build changed under it in a way that could change the answer.

- **`RELAY=2`** (the relay's second stage, the code's default): no gain over stage 1 here, and a blue-screen report
  from another user. Stays at 1.
- **`WAVE_WIDE=last`** (the wide wave form for every program it fits): 45 % slower (108.5 vs 74.6 ms). It fixed only the
  water, through a per-program list, which is what landed instead. The wide form of the water pair also hung the card.
- **`FILL_WAIT=1`**: about 40 ms a frame slower (152 vs 112 ms).
- **`PRESENT_WAIT_PREV=1`**: +3.1 ms.
- **`HEAP_WORKER=1`**: boat 11 % slower alone, 14 % with `LATE_WAIT=2`.
- **`TablePlan`, `VIEW_NO_LINE`** on top of the heap fixes: +3 to +10 ms.
- **`CARD_BUFFERS_MIN_KB=64` without fx #1227**: slower; the hashing costs more than the bus saves.
- **`SKIP_WC_COMPARE` / `SKIP_WC_BACK` with `CARD_BUFFERS`**: the world isn't drawn.
- **`ECHO_SKIP`, the deferred merge, `LAND_TELL_FIRST`**: no gain; the copy-back is not on the frame's path.
- **`PARALLEL_REFRESH`, `PAGE_PARTS`, `WIDE_THREADS`, `CARD_BUFFERS_MB=2048`**: noise.
- **`JOIN_COPIES`**: nothing to join in the cell (0 of ~28 copies continue the previous one).
- **`HOIST_CLAMPS`**: the cut loses work.
- **`REFRESH_ONCE`, `VIEW_KNOWN`** (fxceless): their author measured nothing, and both risk stale data.
- **The Series S quality on the Series X profile**: faster (79.9 vs 90.3 ms), but the goal is the Series X picture.
- **Line-empty refusals**: they happen only in the start and loading screens. A dead end.
- **A "recomp" of the game's memory writes** (the game's imported `memcpy` / `memset` writing through a view of our
  own, so its stores say what they wrote): correct in tests and in one run, but no gain at the house (58.4 ms
  against 53.8-59.0 for the base, guard faults 568 against 545-601). The reason is that a guard fault belongs to a
  memory block and a period, not to a store, and the copy routines are never a block's only writer. A full lift of
  the game's code to an IR was judged out of budget (months of work; lifted code is 1.5-3x slower). It is not in
  this branch.
- **Upstream VIctory #3352** (NaN rules for min / max): a no-op on NVIDIA, which already keeps DXIL's rule.
- **Ideas with nothing to fix here**: several upstream and fork PRs (#1350, #1365, #1360, #3379, #3375, #1399,
  #1400) target costs we measured at well under 1 ms a frame in our profiles.

## The recording threads

The game always runs five recording threads ("Subrender" workers); five is a constant of the game's. It pins them to
about 2.5 cores. With the launcher set they spend most of their time in the layer's preparing of each draw: the
pass over the heap's buffer views, looking up tables, and making entries ready. What came of this:

- `HEAP_PASS_ASIDE` (the pass moved beside the recording, after avatarmanz/VIctory-7900XTX) and `HEAP_PASS_RING`
  (that pass leaves our own ring's slots to their draws): landed in the c39e stack.
- `READY_ONCE` (a table entry already made ready earlier in its list is not made ready again; the idea is from
  Yaekai/victory-scarlett-3070's table memo): **in this branch but off and not trusted.** Its `=check` mode still
  found differences in play, so `=1` can leave stale entries until a check reads 0.
- An early pinning test removed the recorders' thread masks by accident, so it says nothing about pinning. Answering
  the game's thread masks by rule was designed but is not in this branch.

## Ray tracing

The game's ray-tracing structures are built by its own compute programs from a packed index format. Our structure
builder and the ray hit shading do not run yet, and before `BVH_NO_HIT` the ray passes read unbuilt memory (random
bytes): that was the speckled white haze indoors. With `BVH_NO_HIT=1` every ray is a miss: no haze, but interiors by
day get no bounced light (too dark, windows over-bright, heavy bloom), and reflections and some shadows are wrong. A
design where the driver builds the structures on the card and the trace programs use inline ray queries is
written but not built.

## Known bugs (2026-11-28, f4526c86 + the launcher)

From our runs and the first open-world play sessions:

- About 21 fps in play; the goal is 25. The open world reaches 8,000-11,000 draws a frame and stutters (70-350 ms
  frames). The worst are the submit thread copying 125-160 MB in one frame.
- Cutscenes are slower than play; characters can show low-detail models until their detail streams in.
- Ray tracing is off (above): dark interiors, over-bright windows, bloom and haze, a side mirror that shows a smear,
  some shadows wrong.
- Lighting flickers while moving; foliage flashes now and then; textures glitch in cutscenes and while driving.
- A car door's inner panel draws solid black; purple or pink areas appear through some glass. No log line explains
  them yet.
- Three compute programs are refused by the driver at creation (`E_INVALIDARG`); about 280-300 draws a frame have no
  pipeline. A weather-particle program was refused too (the driver rejects an LDS atomic add of `0 - x`); a
  `VICTORY_LDS_NEGATED_ADD=cas` form exists but is not in the launcher.
- **The car bug:** in one car the engine does not start and the player cannot get out. Every button press reaches
  the game. Frames are steady through the get-in, and there are no streaming stalls or HLE warnings. What stands out
  is the XMA voice enables, which jump from under ~57 a second to 500-900 a second while stuck. A sound restarted every
  audio tick that the get-in waits on would fit, but this isn't proven.
- **No audio on in-game phone calls** (other sound plays). The likely cause is an XMA stream whose input runs dry and
  is never refilled. A fix (`VICTORY_XMA_REFILL=1`) is designed but not in this branch.
- A GPU hang or driver reset can still happen.

## How we worked

- Every change sits behind its own switch, off by default, and is byte-identical (same DXIL, same copies) when unset.
  Most have a `check` mode that runs the old path and counts any difference.
- Nothing lands in the launcher without interleaved pairs on a real card, a picture comparison and no crash. One
  ledger of every measured idea keeps us from testing the same thing twice.
- Fixes from other forks are ported only from GPL-3.0 sources, credited in their commit and in
  [CREDITS.md](CREDITS.md). GPL-2.0-only and AGPL sources were read for ideas only.
- No game file, game code or picture of the game is in this repository. Run logs in `diagnostics/` are fxceless's,
  scrubbed before publishing ([docs/asset-policy.md](../asset-policy.md)).
