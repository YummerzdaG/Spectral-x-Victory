# Launcher settings

Every `VICTORY_*` switch that [launcher.cmd](launcher.cmd) sets, what it does, and what it changed when we measured
it. Unless a line says otherwise, a switch is **off by default** and the code behaves as it did before the switch
existed. Many switches also take `check` (or `2`): the old path runs and the new answer is compared against it and
counted in the log. Use `check` before you trust `1` on a new scene or GPU.

How we measured: one PC (Windows 11, RTX 5090, Ryzen 9 9950X3D, Series X profile at 1440p, diagnostics build, warm
cache), means from PresentMon or the frame log over at least 180 s, in interleaved pairs. "Cell" is the opening's
first room, "boat" is Chapter I's open water and "house" is the first interior after it. One run spreads about
±4 ms, so a single-run gap under ~5 ms is noise.

## Paths

| Switch | Value | What it does |
|---|---|---|
| `VICTORY_CACHE_DIR` | your cache folder | Where translated shaders and the saved pipeline library go. A new build or a switch that changes translation (`EARLY_DEPTH`, `SAMPLER_ORDER`, `BVH_NO_HIT`, the water lists) needs a new folder. A cache that has already been played in stutters far less when you turn the camera. |
| `VICTORY_CONFIG` | `victory.launcher.toml` | A settings file read at start; the launcher uses it for `[controls]` (mouse sensitivity 4.0). |

## Frame submission

| Switch | Value | What it does | Measured |
|---|---|---|---|
| `VICTORY_RELAY` | `1` | Hands submissions to the card ahead of time, first stage only. | 9-16 % faster at the same view; no GPU crash in two 7-min runs. Stage `2` (the default) has a blue-screen report from another user and gave nothing more here. |
| `VICTORY_LATE_WAIT` | `3` | How submissions are settled ahead. `3` is already the default with `RELAY=1`. | No change (written down so it is visible). |
| `VICTORY_CARD_WINDOWS_MB` | `4096` | Copies of the game's memory windows kept in card memory. | 5-7 % faster; about 3.6 GB more card memory. |
| `VICTORY_ECHO_SKIP` | off (`rem`) | The relay's write-back is not read again. | About 2 % on an older build; replaced by `BACK_OWN_VIEW`. The two were never run together. |
| `VICTORY_ASYNC_SUBMIT` | `1` | A submit thread of the layer's own. | Part of the "run 253" set below. |
| `VICTORY_QUEUE2` | `1` | A copy queue of the layer's own for fetches. | Part of "run 253". |
| `VICTORY_JOIN_PARTS` | `1` | The game's submissions joined into fewer host submissions. | Part of "run 253". |
| `VICTORY_JOIN_MOST` | `16` | At most this many parts joined into one host submission (default 4). | Part of the c39 stack. |
| `VICTORY_JOIN_LISTS` | `128` | At most this many host lists in one host submission (default 48). | Part of the c39 stack. |
| `VICTORY_ASYNC_PRESENT` | `1` | The game's present call queues behind our work and returns at once, so the game records the next frame while the card draws this one. | 94 -> 86 ms (cell, 2026-11-26); fewer long stalls (three tests agree). |
| `VICTORY_SETTLE_ROOM` | `1` | Fewer settles for lists in flight and merged runs. | Part of the c39 stack. |
| `VICTORY_BARRIER_BATCH` | `1` | Barrier calls with nothing between them go as one D3D12 call (D3D12 applies them in order, so they mean the same). | Part of the c39e card stack. |

## fxceless/victory-fork's speed set ("run 253")

fxceless's best measured set, taken whole. Together: **about 205 -> 113 ms a frame** in the world (2026-11-25).

| Switch | Value | What it does |
|---|---|---|
| `VICTORY_LEVELS_ON_DEMAND` | `1` | Texture mip levels uploaded when they are asked for. |
| `VICTORY_INDIRECT_WINDOW` | `1` | Draw windows for indirect draws. |
| `VICTORY_INDIRECT_GATHER` | `1` | Gathered clamps for indirect draws. |
| `VICTORY_MERGE_GAP` | `64` | Changed runs closer than 64 bytes merged into one copy. |
| `VICTORY_MERGE_RUNS` | `4096` | At most 4,096 merged runs before a settle. |
| `VICTORY_STAGING_POOL` | `0` | No staging pool (copies made in place). |
| `VICTORY_COPY_PLAIN` | `1` | Plain copies instead of kernel copies. |
| `VICTORY_BACK_OWN_VIEW` | `1` | Shader writes stored back through views of our own. |
| `VICTORY_CARD_REHASH_RUNS` | `1` | The card re-hashes changed runs only. |

## Display

| Switch | Value | What it does |
|---|---|---|
| `VICTORY_FPS_COUNTER` | `0` | No counter drawn into the picture; the title bar shows the frame rate. |
| `VICTORY_SKIP_BINK` | off (`rem`) | `1` skips the intro movies that play once; `all` also skips looping ones (menu backgrounds go dark). |

## Streaming and textures

| Switch | Value | What it does | Measured |
|---|---|---|---|
| `VICTORY_TEXTURE_NO_WAIT` | `1` | Textures are refreshed without waiting for the game's memory remapping. | The opening cutscenes' streaming stretch about a third faster; cell the same. |
| `VICTORY_PIPELINE_WAIT_TOGETHER` | `compute` | While pipelines are being made, frames wait for the compute pipelines together, so the passes that build a character (face, skin, hair) are not dropped. | `=1` (wait for all) cost about 10 % in the cell; `=compute` has no long frames and keeps characters whole on an empty cache. |
| `VICTORY_PIPELINE_COMPUTE_FIRST` | `1` | Compute pipelines are made before graphics ones. | Goes with the line above. |
| `VICTORY_PIPELINE_WAIT_ONCE` | `1` | Each pipeline is waited for at most one frame budget over the whole run (fxceless issue #1181; from trustno1-coder/VIctory-NVIDIA). | Part of the c39 stack. |
| `VICTORY_UPLOAD_POOL` | `1` | Upload buffers kept and reused (at most 1 GB). | With the next two: the cutscene stretch's median frame 882 -> 347 ms; about 1.5 GB more RAM. |
| `VICTORY_DSTORAGE_KEEP` | `1` | The storage readers keep their buffers (at most 8 MB each). | See above. |
| `VICTORY_PAGE_LOOKUP_APART` | `1` | Page look-ups done apart from the readers. | See above. |
| `VICTORY_SECTION_MB` | `2` | The game's memory pages mapped in 2 MB sections, not one 6 GB block, so Windows' memory manager no longer holds the block while the game streams (after RyanCase94/victory-Rycas). | Cutscene median frame 369 -> 235 ms; no frame over 0.6 s (before: 2.3-2.4 s frames). |
| `VICTORY_TEXTURE_MAKE_APART` | `1` | Texture copies made before a lock is taken. | With the next two: recording 368 -> 208 ms a frame summed over threads (less CPU; same frame rate on this PC). |
| `VICTORY_TEXTURE_MAKE_AHEAD` | `16` | Up to 16 texture copies made ahead of the pass that asks for them. | See above. |
| `VICTORY_DESTROY_APART` | `1` | Slow clean-up on a thread of its own. | See above. |
| `VICTORY_TEXTURE_HASH_FAST` | `1` | Texture memory hashed with a 128-bit hash instead of BLAKE3 to tell whether it changed (after fxceless/victory-fork #1395). | Part of the c39 stack. |
| `VICTORY_TEXTURE_TURNS_EVEN` | `1` | Guarded textures nobody was seen writing are re-hashed in turns spread evenly over frames, instead of bunched. | Part of the c39e card stack; it removes the long frames that came every 8th frame. |
| `VICTORY_MAPPED_ONCE` | `1` | The kernel is asked once per texture which of its memory is mapped. | Part of the c39 stack. |
| `VICTORY_TEXTURE_BACK` | `1` | Textures the card writes and the game's CPU code reads (the ocean's wave and height maps) are copied back (fxceless/victory-fork #999). | Boats float. Leave `VICTORY_SHADER_OPT` unset: its bit 64 turns water black. |
| `VICTORY_UPLOAD_AFTER_COPY` | `1` | An upload that lands after a texture bake has copied its source is left out of that bake. | The shirt and face mosaic is gone (976 of 976 late uploads caught in the opening); frame within noise (2026-11-28). |

## Card memory

| Switch | Value | What it does | Measured |
|---|---|---|---|
| `VICTORY_CARD_BUFFERS_MIN_KB` | `64` | The game's buffers of 64 KB and up are kept in card memory instead of read over the bus each frame. | With the next line: the game's GPU work 75 -> 39 ms, the frame 109.5 -> 92.5 ms (2026-11-26). Needs the three-step copy list (fx #1227, on by itself); without it, these lines cost more than they save. |
| `VICTORY_CARD_BUFFERS_MB` | `1536` | At most 1.5 GB of them. | About 1.5 GB more card memory. |
| `VICTORY_CARD_HASH_WIDE` | `1` | A group of 64 card threads hashes each piece of game memory together. | 61.3 -> 55.8 ms (-9 %). It also removes the black cores in the sun and in the glints on the sea. |
| `VICTORY_WINDOW_UPLOAD` | `1` | Memory windows outside buffers go straight into CPU-writable card memory instead of a copy in RAM sent up each frame. | RAM 29.9 -> 26.4 GB (cell), 30.0 -> 26.8 GB (opening); frame the same. |

## The game's descriptor heap and memory guards

| Switch | Value | What it does | Measured |
|---|---|---|---|
| `VICTORY_HEAP_SYNC_BLOCKS` | `1` | Changed heap records are copied by blocks, so our threads and the game's stop queueing behind one lock. | With the remembered holes: 85 -> 67 ms (cell). |
| `VICTORY_LOOKUP_CACHE` | `1` | The game's view look-ups are kept. | With the next line: 65.5 -> 62.5 ms (-4.5 %); recording threads 28 % less busy. |
| `VICTORY_HEAP_LOCKS` | `1` | Our threads avoid the heap's two busiest locks. | See above. |
| `VICTORY_HEAP_SYNC_RING` | `1` | The heap pass skips pages past the host's own slots. | Part of the c39 stack. |
| `VICTORY_HEAP_SYNC_CUT` | `1` | The heap pass reads only the part the layer mirrors. | Part of the c39 stack. |
| `VICTORY_HEAP_PASS_ASIDE` | `1` | The pass over the heap's buffer views runs beside the recording thread (after avatarmanz/VIctory-7900XTX). | Part of the c39e card stack. |
| `VICTORY_HEAP_PASS_RING` | `1` | That pass leaves to their draws the slots of tables served from our own ring. | Part of the c39e card stack. |
| `VICTORY_TABLE_SLOTS` | `1` | The table slots each bound program reads are noted, so the pass looks only at those. | Part of the c39 stack. |
| `VICTORY_ABSENT_ONCE` | `1` | Holes in the game's view memory are remembered instead of asked about again (fxceless's form of "known holes"). | Part of the 85 -> 67 ms step. |
| `VICTORY_ABSENT_MS` | `told` | A remembered hole stays known until a change to it is reported (default: 100 ms). | Same step. |
| `VICTORY_LIGHT_REFRESH` | `1` | Refreshes are answered from lock-free bits per 64 KiB block when nothing changed. | Cuts typical frames more than it moves the mean. |
| `VICTORY_GUARD_OPEN` | `1` | Guard questions answered from the set's own bits. | Part of the c39 stack. |
| `VICTORY_JOURNAL_TABLES` | `1` | Refreshes answered from the write journal's tables instead of its tree. | Part of the c39 stack. |
| `VICTORY_REFRESH_PARTS` | `1` | Only changed parts of a refreshed range are copied. | Part of the c39 stack. |
| `VICTORY_MERGE_PARTS` | `1` | The relay's merge looks only at parts a write was reported in. | Part of the c39 stack. |
| `VICTORY_FILLS_PLAIN` | `1` | Short fills done as plain copies instead of system calls. | Part of the c39 stack (alone it cut the title side 3.6 ms but slowed the present). |
| `VICTORY_STEP_INDEX` | `1` | Refresh steps found by an index instead of a search of lists. | Part of the c39 stack. |
| `VICTORY_COUNTS_BY_THREAD` | `1` | Copy counters kept per thread (no locked add after each copy). | Part of the c39 stack; the submit thread spent 1.9 ms a frame in those adds. |
| `VICTORY_TICK_CLOCK` | `1` | The CPU tick counter instead of a system clock call at each step. | Part of the c39 stack. |

The **c39 stack** (`FILLS_PLAIN` to `SETTLE_ROOM` in the launcher, 20 lines, 2026-11-27): **1.3-4.7 ms a frame faster**,
and long stutter frames fell from about 6 % of frames to under 1 %. The picture was the same and there was no GPU
crash.

The **c39e card stack** (`HEAP_PASS_ASIDE`, `TEXTURE_TURNS_EVEN`, `BARRIER_BATCH`, `HEAP_PASS_RING`, 2026-11-28): in
the opening's play **57.0 -> 53.5 ms (-6 %) and 53.2 -> 46.3 ms (-13 %)**. Views were equal, there were no crashes and
the tiles were as clean.

## Logging and diagnostics

| Switch | Value | What it does |
|---|---|---|
| `VICTORY_LOG_THREAD` | `1` | The log is written by its own thread through a bounded queue, so a slow disk does not hold up the submit thread (stalls up to 1.76 s were seen under paging). |
| `VICTORY_DIAG_METERS` | `0` | The diagnostics build's meters do not count (they cost time). |
| `VICTORY_LIBRARY_SAVE_APART` | `1` | A pipeline made while the library is being saved is handed out at once and stored in the next save, so a 1.3 GB save no longer blocks new pipelines. |

## Picture

| Switch | Value | What it does | Measured |
|---|---|---|---|
| `VICTORY_EARLY_DEPTH` | `1` | Depth is tested before glass programs run, as the console does (ported from myokex/victory-amd). | Glass in front of a character no longer smears over the hair; no speed cost. Needs its own cache. |
| `VICTORY_SAMPLER_ORDER` | `1` | Static samplers are numbered the same way in every run, so a saved pipeline no longer reads a texture through the wrong sampler. | With the next line: the white haze with black speckles indoors is gone and the sun is the right colour; about 1.7 ms slower at the house while the new pipeline file fills. |
| `VICTORY_BVH_NO_HIT` | `1` | Ray-traced passes no longer read unbuilt memory; rays see an empty scene. | See above. Interiors get no bounced light (see "What still doesn't work" in the top-level README). |
| `VICTORY_GATHER_SEGMENTS` | `1` | The card's culling and shadow passes gather their segments into one pass each. | Card time at the house 46 -> 29-31 ms; picture the same; no crash in 5 runs. |
| `VICTORY_TABLE_ROOM` | `1` | A list waits for room in the ring of descriptor-table slots before it records. | With `TABLE_WAIT`: 0 tables dropped in play (before: 1,000-2,000 a second when squeezed); cell 46.0 vs 46.8 ms, house 58.0 -> 55.3 ms. |
| `VICTORY_TABLE_WAIT` | `1` | A table that finds no slots waits for slots to come back instead of dropping its draw. | See above (shadows, surfaces, lighting passes and lens flares had gone missing). |
| `VICTORY_WAVE_PAIRS_ONLY` | three shader hashes | Those water programs (light through water) are translated in the paired form the card accepts. | With the next line: the sea is teal instead of black or navy, no dark squares, about 0.3 ms of card time. |
| `VICTORY_LOOP_ONE_EXIT_ONLY` | four shader hashes | Those programs' loops are given a single exit. | See above. |
| `VICTORY_SKIP_PIPELINES` | not set (`rem`) | Pipelines with these shader hashes are not made, so their draws are skipped. | The launcher's notes suggest `a10179ab7eda0dc3` only if water seen through doorways misbehaves in free roam. |

`VICTORY_EXE` and `VICTORY_RUN_STAMP` in the launcher are the launcher's own variables (the path of `victory.exe` and
the log file's time stamp), not switches of the layer.
