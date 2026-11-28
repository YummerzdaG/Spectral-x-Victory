@echo off
rem ===========================================================================================================
rem  Launcher template for this fork (the settings it was measured with, 2026-11-28, code commit f4526c86).
rem
rem  You need your own copy of the game. Nothing of the game is in this repository, and this file does not
rem  tell you where to get it.
rem
rem  1. Fill in the five lines under "Your paths" below.
rem  2. Double-click this file. The console window stays empty while the game runs; the log goes to %LOG_DIR%.
rem
rem  Every VICTORY_* line below was measured on one PC (Windows 11, NVIDIA RTX 5090, AMD Ryzen 9 9950X3D,
rem  Series X profile). docs\port\SETTINGS.md explains each one and what it changed. To turn a line off, put
rem  "rem " in front of it.
rem ===========================================================================================================

rem ---- Your paths -------------------------------------------------------------------------------------------
rem Fill in each value after the "=" (or set the variable before starting this file; a value already set is kept).
rem The folder that holds your own copy of the game, and the name of the game's .exe inside it.
if not defined GAME_DIR set "GAME_DIR="
if not defined GAME_EXE_NAME set "GAME_EXE_NAME="
rem victory.exe built from this repository (see README.md, "Build").
if not defined VICTORY_EXE set "VICTORY_EXE="
rem A folder for translated shaders and saved pipelines. It fills up on the first runs (a few GB) and makes
rem   later starts and new places stutter much less. Give each build its own folder: a new build translates
rem   shaders differently and fills a fresh one.
if not defined CACHE_DIR set "CACHE_DIR="
rem A folder for the run logs (one file per start, named by the start time).
if not defined LOG_DIR set "LOG_DIR="
rem ------------------------------------------------------------------------------------------------------------
for %%v in (GAME_DIR GAME_EXE_NAME VICTORY_EXE CACHE_DIR LOG_DIR) do if not defined %%v (
  echo Fill in %%v at the top of this file first.
  pause
  exit /b 1
)
set "GAME_EXE=%GAME_DIR%\%GAME_EXE_NAME%"

set VICTORY_CACHE_DIR=%CACHE_DIR%
rem Keyboard and mouse settings (mouse sensitivity and so on) are read from this file. Copy the [controls] part
rem   of victory.example.toml next to this launcher as victory.launcher.toml, without it the
rem   defaults are used.
if exist "%~dp0victory.launcher.toml" set "VICTORY_CONFIG=%~dp0victory.launcher.toml"

rem ---- Frame submission ---------------------------------------------------------------------------------------
rem Frames are handed to the card ahead of time ("relay"), first stage only. 9-16 % faster at the same view, no GPU
rem   crash in two 7-minute runs. Stage 2 (the code's default) has a blue-screen report from another user: keep 1.
set VICTORY_RELAY=1
rem How submissions are settled ahead ("late wait"). 3 is already the default with RELAY=1; written here so it shows.
set VICTORY_LATE_WAIT=3
rem Copies of the game's memory windows kept on the card: 5-7 % faster, about 3.6 GB more card memory.
set VICTORY_CARD_WINDOWS_MB=4096
rem Off: the relay's write-back not read again. BACK_OWN_VIEW (below) does the same job; never run together.
rem set VICTORY_ECHO_SKIP=1

rem ---- The fxceless/victory-fork speed set ("run 253") ------------------------------------------------------------
rem Draw windows and gathered clamps for indirect draws, copies made in place, the game's submissions joined,
rem   shader writes stored back through views of our own, texture levels on demand, a submit thread and a copy
rem   queue of our own. Together: about 205 -> 113 ms a frame in the world (2026-11-25).
set VICTORY_LEVELS_ON_DEMAND=1
set VICTORY_ASYNC_SUBMIT=1
set VICTORY_QUEUE2=1
set VICTORY_INDIRECT_WINDOW=1
set VICTORY_MERGE_GAP=64
set VICTORY_MERGE_RUNS=4096
set VICTORY_STAGING_POOL=0
set VICTORY_COPY_PLAIN=1
set VICTORY_JOIN_PARTS=1
set VICTORY_BACK_OWN_VIEW=1
set VICTORY_INDIRECT_GATHER=1
set VICTORY_CARD_REHASH_RUNS=1

rem No frame counter drawn into the picture (the window's title bar shows the frame rate).
set VICTORY_FPS_COUNTER=0

rem ---- Streaming and textures ---------------------------------------------------------------------------------
rem Textures refreshed without waiting for the game's memory remapping: the opening cutscenes' streaming about a
rem   third faster, the first room the same.
set VICTORY_TEXTURE_NO_WAIT=1
rem While pipelines are still being made (first start, a new area), compute pipelines are waited for together and
rem   made first, so the passes that build a character (face, skin, hair) are not dropped.
set VICTORY_PIPELINE_WAIT_TOGETHER=compute
set VICTORY_PIPELINE_COMPUTE_FIRST=1
rem Faster streaming while a scene loads its detail: upload buffers reused (up to 1 GB), storage readers keep their
rem   buffers, page look-ups apart from the readers. Cutscene median frame 882 -> 347 ms; about 1.5 GB more RAM.
set VICTORY_UPLOAD_POOL=1
set VICTORY_DSTORAGE_KEEP=1
set VICTORY_PAGE_LOOKUP_APART=1
rem The game's memory mapped in 2 MB sections instead of one 6 GB block (after RyanCase94/victory-Rycas): cutscene
rem   median frame 369 -> 235 ms, no frame over 0.6 s.
set VICTORY_SECTION_MB=2
rem Texture creation and clean-up moved off the recording threads: recording time 368 -> 208 ms a frame summed
rem   over all threads (less CPU taken; the frame rate itself the same on this PC).
set VICTORY_TEXTURE_MAKE_APART=1
set VICTORY_TEXTURE_MAKE_AHEAD=16
set VICTORY_DESTROY_APART=1

rem ---- Card memory and presenting -----------------------------------------------------------------------------
rem The game's small buffers (64 KB and up, at most 1.5 GB) kept in card memory instead of read across the bus
rem   every frame: the game's GPU work 75 -> 39 ms, the frame 109.5 -> 92.5 ms. About 1.5 GB more card memory.
set VICTORY_CARD_BUFFERS_MIN_KB=64
set VICTORY_CARD_BUFFERS_MB=1536
rem The game's present call returns at once, so it records the next frame while the card draws this one:
rem   about 94 -> 86 ms a frame.
set VICTORY_ASYNC_PRESENT=1

rem ---- Locks around the game's descriptor heap ----------------------------------------------------------------
rem Changed heap records copied by blocks: with the hole memory below, about 85 -> 67 ms a frame.
set VICTORY_HEAP_SYNC_BLOCKS=1
rem The game's view look-ups kept, and the heap's two busiest locks spared: 65.5 -> 62.5 ms (-4.5 %).
set VICTORY_LOOKUP_CACHE=1
set VICTORY_HEAP_LOCKS=1
rem The card hashes each piece of game memory with a group of 64 threads: 61.3 -> 55.8 ms (-9 %). It also keeps
rem   the black cores out of the sun and of the glints on the sea. Keep it on.
set VICTORY_CARD_HASH_WIDE=1

rem ---- Picture fixes ------------------------------------------------------------------------------------------
rem Depth tested before glass programs run, as on the console: glass in front of a character no longer smears its
rem   pattern over the hair. No speed cost. Shaders translate differently with it: use a cache made with it on.
set VICTORY_EARLY_DEPTH=1

rem ---- The c39 speed stack (2026-11-27): 1.3-4.7 ms a frame faster, long stutter frames ~6 % -> under 1 % -----------
set VICTORY_FILLS_PLAIN=1
set VICTORY_JOURNAL_TABLES=1
set VICTORY_COUNTS_BY_THREAD=1
set VICTORY_REFRESH_PARTS=1
set VICTORY_TEXTURE_HASH_FAST=1
set VICTORY_TICK_CLOCK=1
set VICTORY_GUARD_OPEN=1
set VICTORY_MERGE_PARTS=1
set VICTORY_HEAP_SYNC_RING=1
set VICTORY_TABLE_SLOTS=1
set VICTORY_MAPPED_ONCE=1
set VICTORY_LIBRARY_SAVE_APART=1
set VICTORY_LOG_THREAD=1
set VICTORY_PIPELINE_WAIT_ONCE=1
set VICTORY_DIAG_METERS=0
set VICTORY_HEAP_SYNC_CUT=1
set VICTORY_STEP_INDEX=1
set VICTORY_JOIN_MOST=16
set VICTORY_JOIN_LISTS=128
set VICTORY_SETTLE_ROOM=1

rem ---- Haze and sun colour (2026-11-27) -------------------------------------------------------------------------
rem SAMPLER_ORDER: every run numbers the static samplers the same way, so a saved pipeline no longer reads a texture
rem   through the wrong sampler. BVH_NO_HIT: ray-traced passes no longer read unbuilt memory; rays see an empty
rem   scene instead. Together they cure the white haze with black speckles indoors and the sun's colour. Needs a
rem   cache made with them on.
set VICTORY_SAMPLER_ORDER=1
set VICTORY_BVH_NO_HIT=1

rem ---- Card passes and dropped draws (2026-11-27) -----------------------------------------------------------------
rem Culling and shadow passes gather their segments into one pass each: card time 46 -> 29-31 ms a frame indoors.
set VICTORY_GATHER_SEGMENTS=1
rem When the ring of descriptor-table slots runs dry, a list waits for room and a table waits for slots to come
rem   back instead of dropping its draw (shadows, surfaces, lighting, lens flares went missing). In play: 0
rem   tables dropped (before: 1,000-2,000 a second), the frame no slower.
set VICTORY_TABLE_ROOM=1
set VICTORY_TABLE_WAIT=1

rem ---- Water (2026-11-27) -----------------------------------------------------------------------------------------
rem The water's light-through-water programs were refused by the driver every frame (the sea black or navy). These
rem   lists give those programs (by shader hash) a form the card takes: the sea is teal, no dark squares, about
rem   0.3 ms of card time. If only water seen through doorways misbehaves, add:
rem   set VICTORY_SKIP_PIPELINES=a10179ab7eda0dc3
set VICTORY_WAVE_PAIRS_ONLY=5dc3b25986622949,6f225b641c5b0708,a10179ab7eda0dc3
set VICTORY_LOOP_ONE_EXIT_ONLY=1aa247ed3653b616,5dc3b25986622949,6f225b641c5b0708,a10179ab7eda0dc3

rem ---- Memory (2026-11-27) ------------------------------------------------------------------------------------
rem Memory windows outside buffers written straight into card memory the CPU can write, instead of a copy in RAM
rem   sent up each frame: about 3.2-3.4 GB less RAM, the frame the same.
set VICTORY_WINDOW_UPLOAD=1

rem ---- The c39e card stack (2026-11-28): in play 57.0 -> 53.5 ms and 53.2 -> 46.3 ms -------------------------------
set VICTORY_HEAP_PASS_ASIDE=1
set VICTORY_TEXTURE_TURNS_EVEN=1
set VICTORY_BARRIER_BATCH=1
set VICTORY_HEAP_PASS_RING=1

rem ---- Shirt and face mosaic (2026-11-28) -----------------------------------------------------------------------
rem Uploads that land after a texture bake's copy are left out of it: the mosaic on shirts and faces is gone,
rem   the frame within noise.
set VICTORY_UPLOAD_AFTER_COPY=1

rem ---- Holes in the game's view memory remembered, light refresh --------------------------------------------------
set VICTORY_ABSENT_ONCE=1
set VICTORY_ABSENT_MS=told
set VICTORY_LIGHT_REFRESH=1

rem ---- Water in free roam -------------------------------------------------------------------------------------
rem Textures the card writes and the game's CPU code then reads (the ocean's wave and height maps that boats float
rem   on) are copied back into game memory (fxceless/victory-fork pull request 999): boats float. Leave
rem   VICTORY_SHADER_OPT unset: its bit 64 turns the water black.
set VICTORY_TEXTURE_BACK=1

rem Skip the intro movies (the ones that play once; =all also skips the looping ones): remove "rem " to use it.
rem set VICTORY_SKIP_BINK=1

rem ---- Start ------------------------------------------------------------------------------------------------
if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
for /f %%t in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd-HHmmss"') do set VICTORY_RUN_STAMP=%%t
echo This run's log: %LOG_DIR%\launcher-%VICTORY_RUN_STAMP%.log
rem /high: high priority, so background work does not starve the game.
rem /affinity FFFF: logical CPUs 0-15 only. On a Ryzen 9 9950X3D those are the 3D V-Cache die, 3-5 ms a frame
rem   faster (5-8 %). On any other CPU remove "/affinity FFFF " from the next line.
start "VIctory" /affinity FFFF /high /wait /b "%VICTORY_EXE%" run "%GAME_EXE%" --execute > "%LOG_DIR%\launcher-%VICTORY_RUN_STAMP%.log" 2>&1
pause
