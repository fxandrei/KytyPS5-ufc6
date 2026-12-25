# UFC 6 rendering investigation

## December 25, Windows preview published: fight at 66 FPS with 1440p internal resolution

[`ufc6-v20261225-preview.1`](https://github.com/fxandrei/KytyPS5-ufc6/releases/tag/ufc6-v20261225-preview.1)
is a public GitHub prerelease from commit `dca5cdc8d1a927d0580ad07821202d2d49d29943`
on the personal fork's `ufc6-perf` branch. The Windows ZIP SHA-256 is
`DE8A7535BA26DD86ED2FCB505B38605CBF227239C12ED98775362398BB29E1D5`. All seven GitHub
asset digests matched the prepared files. The executables were built from the parent
commit `69b5c4d9b`; the tagged commit changes only the title patch, the start script
and package texts, and `BUILD-INFO.json` names both revisions.

What the release contains:

- Emulator optimisations behind environment switches that are off by default
  (`RELEASE-NOTES.md` lists them). `packaging/Run-UFC6.ps1` sets them per profile:
  Optimized (default), `-Turbo`, `-OriginalPicture`, plus `-Cap60`.
- The title patch `scripts/patches/ufc6-60fps-1440p-v1005.json` for `PPSA23566`
  `01.005.000`: resolution scale capped at 0.6667 (2560x1440 for 4K output),
  ray-traced lighting off, strand hair for the two fighters only, short boot,
  and the game-speed mod described below.

Measured with the Optimized profile on the test PC (Ryzen 7 7800X3D, RTX 4090,
4K output, warm shader cache, one arena, "Fight Now", other programs using about
two cores), one match with the released executable and patch:

| Zone | Frames per second |
|---|---|
| Main menu | 58 |
| Mode and fighter selection | 59 |
| Pre-fight introduction | 54 (51 to 54 over four matches) |
| Round 1 | 66.3 (10th percentile of the seconds 64.0, lowest 53.3) |
| Round 2 | 66.2 |
| Knockout and replay | 55 |
| Fight statistics screen | 58 |

In round 1 a frame took 15.1 ms: the GPU was busy 14.3 ms and the command
processor thread 13.8 ms per flip, so both limit the fight about equally. The
baseline measured on December 24, the December 19 code with the same resolution
cap, was 48.0 flips per second (mean of five matches).

Game speed. The game's frame sync writes a step of 1/60 s times a scale, and
the gameplay layer advances by that step once per rendered frame. Game speed is
therefore the frame rate divided by 60. The HUD round clock advances 27.8 ms per
frame at 58 and at 66 FPS, which is 5/3 of 16.67 ms: the clock is accelerated by
design, and the right ratio of clock to wall time is 1.667, not 1. The earlier
mod (scale = elapsed / 25 ms for frames longer than 25 ms) was calibrated on the
wrong assumption that the clock runs in real time. The new mod multiplies the
step by elapsed / budget in both directions, with elapsed capped at 100 ms
(`scripts/patches/ufc6-realtime-elapsed.s`). Measured ratio of clock to wall
time over two captures of one round: 1.670 at 40 FPS, 1.670 at 60 FPS and 1.673
at 66 FPS; before the change it was 1.838 at 66 FPS.

Verification. One match ran every optimisation of the profile in its compare
mode without a mismatch, and the build passed the unit and compute suites and
23 isolated GPU cases (`VALIDATION.json`). Nine of twelve isolated runs under
the Khronos validation layer were clean; three carry messages of the base. This
is not a clean full validation run.

Open after this release: the pre-fight introduction and the replay and
statistics screens stay below 60 FPS; the cause of the dark bar in the
referee's strand hair is not found (the patch avoids it); `-OriginalPicture`
is unmeasured in a fight; the alias class of `-Turbo` is not proven exact.
Next candidates: an exact class for the remaining skipped texture refreshes,
the lighting compute kernel, and command-processor time in the introduction.

## December 19, Windows preview published

[`ufc6-v20261219-preview.1`](https://github.com/fxandrei/KytyPS5-ufc6/releases/tag/ufc6-v20261219-preview.1)
is a public GitHub prerelease from commit `5efa48c2b0ddab4a19e8e03a731bc863728e225e`
on the personal fork's `ufc6-perf` branch. The Windows ZIP SHA-256 is
`46EE37E2EF163C123DE200F04AA2398F71F6BC4652AE877BA36CB0E016B66E01`.
All seven GitHub asset digests matched the prepared files, including a
fresh download of the Windows archive. The packaged emulator reports the
exact tag and runs `--help` from the extracted archive with a clean PATH.

The release build passed compute CTest and the targeted command-lane case
with bit 42 cleared in those tests. The standard and compressed stencil
cases passed separately under the Khronos Vulkan validation layer, with
zero VUIDs. The full project suite, repeat 4K controls and replay stability
remain unqualified. The active-fight observation below used the equivalent
emulator code with diagnostic settings and earlier executable metadata.

## December 19, follow-up on the 4K candidate

Run 56 used `A7E9A8CD475C3378A69F8E1F23CF9A41652EC5A83AD0510C055E10878266A1AA`
on source `a3f415ce8` plus the run's archived diff, with the run 53 shader
payload restamped for the candidate and a warm native cache. The guard was
set to 65,536, and targeted unmap used `rule=use` with tracing. The process
exited with code 0 after 22 seconds while the macro was waiting for the
menu. It sent zero keys and captured zero screenshots. The console records
no watchdog report, stencil guard, or device loss, and the reason for the
exit is unknown. This run provides no combat window.

The 215 traced targeted waits had a median of 394 µs, a 95th percentile of
12,034 µs, and a maximum of 33,321 µs. Twenty-one waited ranges held
GPU-dirty bytes. The trace field ends before the separate readback wait and
does not measure total unmap latency. There is no matched full-wait sample
from this phase for comparison.

The compressed-stencil fixture reproduced a false fatal when two distinct
depth surfaces used the same HTILE address. Resolving the first surface's
R8 stencil saw the pending clear established by the second and exited 321.
The storage guard now uses the guest depth base, the same surface key
`FindDepthTarget` uses when resetting clear state. The fixture checks that
the first surface retains GPU stencil data and the second retains its pending
clear. This covers the ownership mismatch. Run 55's older binary did not
print the owning depth base, so the exact cause of that instance is open.
Both stencil fixtures pass with zero VUIDs under `VK_LAYER_KHRONOS_validation`.
The test harness now uses `GraphicContext::DestroyAllocator` to release
pooled images before device destruction. The compressed fixture also
releases its readback buffer and unmaps its test range.
The focused compute CTest passed in 37.23 s with bit 42 cleared. The broad
CTest attempt in the partial build had 28 missing executables and four
failures, including the compute subprocess timeout that passed on retry.

Run 57 used the fixed local emulator
`FB047149638836CED1034E7CE9F1E5F175D6CF0795EF69E969DF80FE957AEFC7`,
the warm run 53 shader and native cache payloads, and full unmap waits.
The game's `sssConvHorizontal` report appeared again. The run continued to
active Apex combat. Both boundary captures show active combat and the
perf stream records 3840 × 2160. The process exited with code 0 after 322 s
against a 320 s harness limit, with no pending-HTILE fatal, emulator GPU
stall, or device loss in the console.

The 32 s combat window contains 1,198 flips over 29.74 s of included samples
(40.28 FPS with diagnostics). Integrating the perf sample rates over their
durations gives about 51 full unmap waits and 35.3 ms in those waits, about
0.030 ms per flip. The counter covers the full drain and priority wait, with
buffer invalidation, readback and GPU-lane queue time outside its scope.
This gives little room for targeted waits to improve steady combat in this
control. The same samples recorded about 1,584 GPU-tracked faults per flip
and 1.31 ms per flip of timed texture refresh work. The dominant re-detile
group remains the existing 3200 × 1800 RGBA16F surface. Earlier CP profiles
identified BDA page re-protection for further isolation before any policy
change. Run 57 contains neither a performance A/B nor a replay control.

## December 18, targeted unmap ordering and the 4K control

Run 55 used the archived `5F2FE8E5` executable, the warm store from run 53,
and the 4K diagnostic profile. It reached the game's `sssConvHorizontal`
watchdog report and later exited with code 321 at the stencil storage guard
for pending HTILE clear `0x11dc030000`. The source guard predates the
upstream merge. The run ended before the combat HUD.

The stack dump immediately before the watchdog report caught the command
processor in `vkAllocateMemory` through VMA while creating a cached buffer
for an indirect dispatch. Other pauses caught game jobs waiting for a
synchronous unmap while the command processor downloaded or uploaded buffer
data. The captures identify where threads were at those instants. The cause
of the watchdog remains open.

The existing `GpuCommandLane` fixture reproduced an ordering error with
`KYTY_UNMAP_TARGETED=1`. An unmap could return before a priority callback
without a declared guest range. The targeted wait now includes queued and
running untagged callbacks as well as tagged callbacks overlapping the range.
The fixture passes with the full wait, the targeted wait and `rule=use`.
With Vulkan validation forced, the targeted fixture reports ten instances
of the existing device-teardown VUID `vkDestroyDevice-device-05137`.
The publication-only full suite reaches an image fixture that explicitly
requires a full drain. The targeted wait stays off by default.

The HTILE guard now reports the stencil and depth bases as well as the
metadata's depth base and owner ID. Those values can distinguish metadata
reused by another guest surface from a pending clear on the same surface.
The candidate changes guest-memory callback ordering and the error report.
It uses the same shader payload as run 55.

## December 5, A/B: the FPS drop comes from the machine, not the code

An alternating test in one session ran the November 25 executable and the
current one twice each, with the November 25 protocol and identical shader
seeds. The current build reached 44.4 frames per second and the old one 42.9.
The old executable had reached 52.5 to 52.8 with the same protocol on November
25. The work per frame and the GPU time were the same; every emulator thread
needed about 39 percent more time per frame. The Razer Synapse app engine used
about 1.2 processor threads continuously, most of the background load. A
controlled run with it closed has not been made yet. The NVIDIA shader cache
move to drive D did not complete, and its logon script empties the caches at
each logon. Evidence is in `D:/Projects/kyty-dev/handoff/2026-12-05/abba/`.

## December 5, T3 and the combat FPS regression

The repeat `count-trace-150225` used the same build after T2 had refilled the
NVIDIA shader cache, so the shader prewarm took 1.2 seconds. The automatic KO
replay played normally. The script then made six replay restarts, which is
the first live use of the new replay detector. The run exited cleanly without
a device loss. The count trace found no incomplete or missing clear and no
large count word. The two foreign-write flags were again ordered buffer
merges before combat.

The user reported that Apex combat used to exceed 50 FPS. The December 3
quiet run had the same environment as the November 25 control without
optional changes, and made 38.9 FPS against 51.6. The workload per frame was
the same. The command processor thread was saturated in both and needed about
30 percent more time per frame. The new diagnostics return early when
disabled. A stale October 30 profile-guided optimization file and the system
state remain to be separated by an alternating test of both executables.
Evidence is in `D:/Projects/kyty-dev/handoff/2026-12-05/perf-regression.md`.

## December 5, traced repeat: no device loss, the automatic replay froze

Run `count-trace-135643` repeated the December 4 setup with build `2E0D21DC`,
warm seeds and 1080p. It ended at the 908-second harness limit with exit code
0 and no device loss. The count trace covered 30,176 hair dispatches. It found
no incomplete CPU clear, no missing clear, no ring overflow and no large count
word. The two foreign-write flags were ordered buffer merges before combat.
Family A did not reproduce and remains open.

The KO came at 14:01:51 in round 1. After the KO cinematic and the UFC wipe,
the automatic replay stopped on one clinch pose for the rest of the run, more
than eight minutes. The crowd kept animating and white-flash or black cuts
returned to the same pose. The results popup never appeared, so the script
sent no replay restart. The same executable on December 4 reached the popup 42
seconds after its KO. The cause is unknown. The flash and black frames also
show a column of corrupted pixels at the right edge. The observer gate of 160
seconds lost to a 161-second macro and needs a longer deadline. Details are in
`D:/Projects/kyty-dev/handoff/2026-12-05/t2/RESULT.md`.

## December 5, replay recognition verified on the saved KO sequence

The December 4 trace entered the replay, then missed the controls on screen.
The old detector included bright arena pixels in its white-text comparison.
The restart script now checks the brightest parts of the replay labels and
requires visible scene content in the middle of the frame. Two black camera
transitions still displayed both controls and correctly waited for the scene.

The production detector recognized all 9 labeled replay captures and rejected
all 39 controls, including menus, transitions and combat. It recognized the
first archived check at 18:38:19, within the original timeout. This offline
result validates recognition. Sending the restart input and reproducing the
GPU failure still require the consented live run with build `2E0D21DC`.
The case list and outputs are in
`D:/Projects/kyty-dev/handoff/2026-12-05/replay-detection/verification.json`.

## December 4 evening, the traced run did not reproduce the loss

Run `count-trace-183320` used build `2E0D21DC` with `KYTY_COUNT_TRACE` and the
GPU word probe at 1080p. It reached the KO at 18:37:49 and then played the
replay for about ten minutes. The harness stopped it at 900 seconds with exit
code 0. The device was not lost.

Across 28,950 hair dispatches the game zeroed the count table on the GPU,
either with shader `1bc3f95f9a62d03b` and its zero module or as a GPU buffer
fill after the emulator's compute-fill conversion. Two clears took the CPU fill
path, and both reached the GPU before the count writer. Every frame had a clear
before the writer. After the clear only three buffer merges touched the table,
and their copies are ordered after earlier writes. The largest sampled count
word was 2,872. No colour image was copied into a buffer during combat, the KO
or the replay. Before the fight the run copied 48 depth surfaces, read at their
stencil address, and published 14 block-compressed textures.

The reading of the KO table as render-target colour was probably wrong. Forty
of 312 sampled 64-byte runs of the bad table appear unchanged in the segment
buffer bound to the same hair dispatch, at a slowly drifting offset. The table
also has the segment buffer's 8-byte groups whose fourth half-float is 1.0.
So it most likely holds hair segment records left in that memory by an earlier
use. The scene is frozen at the KO popup, so the same records recur from frame
to frame in a different order.

Reading the code rules out three mechanisms in this configuration. A merge
cannot leave a descriptor on a merged-away buffer. Every storage-writing
dispatch is preceded by a full hazard barrier. Image memory is released only
after its last tick completes. For the KO frame four causes remain possible: a
CPU clear that was not uploaded, a stale upload, a missing clear, or a write the
buffer cache does not see. Only a traced reproduction can tell them apart.
Details are in `D:/Projects/kyty-dev/handoff/2026-12-04/count-trace/HANDOFF.txt`.

## December 4, the bad hair counts are not counts

Corrected the same evening: the bytes match hair segment records better than
render-target colour (see the section above).

The bad count table from the KO incident is not a set of over-incremented
counts. Of its 182,528 words, 125,931 are at least 100 million. Read as colour,
the bytes after offset 262,144 are plausible RGBA16F pixels: 99% of the red,
green and blue values lie in [0, 16], and 49% of the alpha values are 1.0. The
first 262,144 bytes look like R11G11B10F pixels. So the range held
render-target data, and it was not cleared before the count writer ran, or it
was overwritten after the clear.

The clean diagnostic run `count-writer-171024` on `EC795AA5` sampled the table
around every count writer, tiler and hair dispatch. In every frame both sampled
words were zero before the first of about eight `085e9fdd34251ae7` dispatches.
No sampled value reached 100 million. The range moved 2,347 times with dynamic
resolution and often reused memory of an earlier frame's segment buffer. The KO
frame itself followed such a move. Texture downloads were zero during the KO
run, which rules out the texture garbage collector's write-back path.

The mechanism that clears the table is still unknown. Upstream `dfd10f6a9`
adds explicit invalidation before CPU-path DMA fills, which currently rely on
write faults. That commit is not in this branch, and the change is not adopted
without evidence that the table uses this path. The opt-in `KYTY_COUNT_TRACE`
records every buffer-cache write and reports, at each hair dispatch, the writes
to the count range since its previous use. It adds no GPU commands. It flags a
CPU clear whose pages were not uploaded before the writer, and any write other
than the writer's after the zero clear. No game run has used it yet. Details and
evidence are in `D:/Projects/kyty-dev/handoff/2026-12-04/count-trace/HANDOFF.txt`.

## December 3, invalid hair segment counts at the Apex KO transition

The warm quiet retry on `B938930F` lost the Vulkan device 97 seconds after
launch, after fighter selection and before the combat gate. The last sample
had 5.59 GiB RAM free. The first unfinished command buffer carried a
`DrawIndex` tag. The quiet profile cannot identify a shader within it.

With the same build and seed, the diagnostic run reached combat and the KO
results popup, then exited with code 321 after 333 seconds. Each incident has
its own Windows GPU watchdog report. The diagnostic run captured the inputs
of hair shader `b37644325c6f10c6` in the oldest unfinished tick, 1391602.
The host report cut off during the buffer dump, before final checkpoint output.

The earlier tile-selection and prefix-sum passes give independent checks on
the dump. All 5,700 tile masks match the nonzero segment counts. All 64 bins
of the tile histogram match an independent reconstruction, giving 5,253
valid tiles and the same limit in GDS. But every one of the first 144 issued
tickets references at least one segment count larger than the entire segment
buffer (6,029,312 entries). The first ticket starts with 4,293,927,450 segments
in bin zero. The generated hair shader uses that number as a loop bound and
advances by 64. Every one of the 182,399 adjacent segment-start differences
matches its corresponding count in unsigned 32-bit arithmetic. This places
the bad values upstream of the hair loop. It also explains why checking only
the tile total or limiting that total would miss the failure.

The segment-count buffer was last registered for writing by
`085e9fdd34251ae7`, 19 timeline ticks before the stalled command buffer.
Its warm-cache module increments the per-tile bin by one through descriptor
slot 3. The trace lacks that descriptor and its contents on entry to the
writer. Compare slot 3 before and after the writer with slot 1 of the first
tiled read, including the last initialization of the same guest and native
range. Relative byte 410,240 addresses the first ticket's bin in this capture.
The two runs do not establish that the earlier post-selection
loss has the same cause. The existing fix for indirect-draw counters remains
independently supported. No FPS comparison was made.

Evidence and the reproducible offline check are in
`D:/Projects/kyty-dev/handoff/2026-12-03/binding-notes/b938-loss-followup/binding-loss-followup-220514/count-chain.json`.

## December 3, the same build without the fix lost two resets

A control run used the same build with the old behaviour switched back on
(`KYTY_LABEL_BESIDE_BACKING_ONLY=1`). Two zero labels reset GDS word 2 at a
slot switch, on the same kind of page as in the fixed run. Neither reset
reached the GPU. On the next visit the GPU had added 13 to the old cached word.
65,535 became 65,548, and 230,297,017 became 230,297,030. With the fix, five
of the six slots gave counts of 12 to 16 on subsequent visits. The sixth
slot, at `0x128b3ffeb8`, gave 512 on all six revisits.

The second failed reset happened in combat at about 16:48:15. The frame data
for the next second shows a 167.4 ms frame. Nearby frames took 33 to 35 ms.
This suggests the stale count went into an indirect draw, as `0xbf8cc08b` did
in earlier stall reports. The draw itself was not printed. The control had no
device loss. Its replay-restart windows peaked at 75 to 109 ms, against 51 to
67 ms in the fixed run, but those peaks do not line up with either failed
reset. A stability run with the fix and no diagnostic notes stopped early.
The test harness closed it when free RAM fell to 1.35 GiB, during the
automatic KO replay and before any manual restart. That run needs to be
repeated with more free memory.

Upstream still stores these labels only in guest memory, as of `86a5da13e`
(November 30). After our last merge, upstream also changed CPU fills
(`dfd10f6a9`): they now invalidate their whole range before writing. Our tree
does not have that change. A new test runs upstream's case here: a CPU fill
over two watched pages. Both pages were marked as CPU-written, and a GPU read
of the second page saw the filled bytes. So in this case our fill path stays
correct, with one fault per page. The hair device loss remains open.

## December 3, six corrected GDS counter resets in the game

The first live run of B938930F reached six zero labels on the new in-order path
when UFC 6 switched the source of GDS word 2. At two of those resets the cached
word still showed `0xbf8cc07f` while the CPU was recording commands. On the next
visits to that same native word, the reported counts were 12, 12, 13, 13, 14
and 14. Adding 12 to the old bits gives the historical bad count `0xbf8cc08b`.
These are host observations. They do not sample the executing draw directly.

The fight reached KO and the results menu after six manual replay restarts.
The worst frame in the six measured windows was 66.7 ms. The last label summary
counted 106,397 transfers on the new path among 6,819,840 labels (1.56%).
The separate hair device loss is still open. Full provenance, matches and
windows are in `D:/Projects/kyty-dev/handoff/2026-12-03/binding-notes/HANDOFF.txt`.

## December 3, end-of-pipe labels left the GPU copy stale

A second diagnostic run recorded what guest memory and the buffer cache held
each time the game moved a GDS counter to a new slot. Usually the new slot's
page had been written by the CPU, and the GPU read 0 from it. Once, the slot's
page already held bytes written by the GPU. Guest memory held 0 there, but
the cached GPU copy still held an old word (`0x0ff69f2c`). The cache treated
the copy as current and gave it to the GPU. A fight stall in the same run came
from a second counter (GDS word 2), with an instance count of 3.2 billion.

The code shows how this state arises. When a `RELEASE_MEM` label lands on a
page with GPU-written bytes but not on those bytes, Kyty writes it to guest
memory only. This is the upstream commit `2463e3aaf`. The cached copy keeps
the old bytes, and nothing marks them for upload. A new GPU test reproduces it
without the game. A copy of such a label into GDS read 0 instead of the label.
With the fix, the label is also written to the cached copy in command order,
and the test passes. The fix is in the working tree and has not run in the
game yet. The next run must show that UFC 6 resets its counter slots with
these labels and that the huge instance counts stop. Details are in
`D:/Projects/kyty-dev/handoff/2026-12-03/binding-notes/HANDOFF.txt`.

## December 3, indirect stalls start at a new GDS save slot

The game keeps a counter across frames in GDS word 0. Each frame it restores
the word from guest memory, adds to it with `09fc2c6f382fc2d1`, and saves it back.
The copy shader `87ed4ea1bccbd79a` then writes the saved word into the
`instanceCount` of an indirect draw. The binding-notes build tags every GDS
operation with its guest queue. It recorded two recovered stalls, one in the
pre-fight transition and one in the fight.

In both, the restore had just moved to a new guest address that no GPU save had
written yet. The values read there were `0x005e0085` and `0xbcf14fe3`. The draw
then had 6.16 million and 3.17 billion instances of a four-vertex quad. After
the second stall, the screen stayed black with a frozen round clock for at
least 40 seconds. All GDS work in both windows ran on the graphics queue, so
the compute queues did not interleave with it. What the game expects at the new
address, and which write Kyty misses, remains open. The next build records the
CPU backing and cache state of the source at each switch. See
`D:/Projects/kyty-dev/handoff/2026-12-03/binding-notes/HANDOFF.txt`.

## December 3, the hair limit came from the bin-count sum

The word-producer build replayed the Apex knockout six times. Restarts 1 to 4
survived. About 3.7 seconds after restart 5, the GPU stopped at tick 1661075
and Vulkan then reported `ErrorDeviceLost`. Both NVIDIA checkpoints named the
hair dispatch `b37644325c6f10c6`. While the timeline was still readable, the
GDS mapping showed limit 5873 and ticket 144. Normal limits in earlier stalls
were 134 and 135.

The decoded `1285995486ad7bb5` shader runs one guest wave per group. It sums 64
bin counts and writes GDS word 0 with the total and word 1 with zero, from lane 0
of every group. It ran in the same submission directly before the hair dispatch.
The limit therefore is the bin-count sum that this shader read. Its 94 groups
cover 5974 tiles of the 1640×928 target, so 5873 marks 98% of the tiles as
containing hair. At the same replay time, restarts 1 to 4 showed an overhead
camera with both fighters. The ticket of 144 means that each persistent group
took one tile and none finished it. The counts or their inputs were probably
stale or corrupted, but this has not been verified.

Every GDS restore in the run reads a word that the previous frame's GDS save
wrote. The dynamic resolution changed the hair tile grid one frame before the
hang, from 100 to 94 groups. Cross-queue GDS interleaving, stale per-tile data
and a wrong cached binding remain hypotheses. The next build records the guest
queue of each GDS operation and the bindings of the producer shaders, with their
mapped words at a stall. See
`D:/Projects/kyty-dev/handoff/2026-12-03/word-producer/HANDOFF.txt`.

## December 3, a common source for GDS and indirect draw corruption

In the next launch, the pre-fight transition stopped presenting at tick 224909.
The in-flight GDS mapping showed limit `0xB94C3905` and ticket 167. The mapped
arguments of two indirect draws showed that same value in `instanceCount`.
The recorded DMA to GDS byte 0 and the compute copy to the indirect argument
used the same guest and native source word, at guest `0x1165455000`. The latest
covering write record spans four bytes in the same tick and has no shader tag.
That record still needs a caller or guest packet identity.

The hair dispatch was recorded later, at tick 224916. The two NVIDIA markers
were on the indirect draw and a different compute shader. The test stopped
before combat and was closed after more than 100 seconds without another flip.
The observations connect two consumers in this incident. The actual source
value, its producer, and the relation to the earlier hair device loss remain
open. See `D:/Projects/kyty-dev/handoff/2026-12-03/indirect-source-notes/HANDOFF.txt`.

## December 3, traced the indirect instance word to its copy source

In the six-restart Apex control at 1080p, restarts 1 and 4 reached 1950.7 and
1941.7 ms. Both recovered and the game returned to results. The source binding
was guest `0x11653c8c00` in the same native guest buffer for both incidents. The
copy destination matched the draw's exact native instance-count word, at guest
`0x116002b204` in this fight. Its mapped value was `0xBF8CC08B` during both stalls.
The source buffer's write tag was one tick earlier. The writer of those four
bytes and the value actually read at the source still require evidence.

The CPU-side GDS report observed limits and tickets of (134,278) and (135,279)
during those indirect stalls. The difference is 144, consistent with preceding
completed hair work. There was no hair dispatch in either oldest unfinished
command buffer. This control did not reproduce the separate hair device loss.
See `D:/Projects/kyty-dev/handoff/2026-12-03/gds-stall-notes/HANDOFF.txt`.

## December 3, device loss during replay with CPU binding notes

The local build records the exact storage bindings of the selected copy shader
and the draw argument addresses alongside the existing hang notes. This mode
adds no Vulkan commands. In the first live run, both UCONFIG options were off.
On the second restart, 7.98 seconds after confirmation, the priority operations
worker timed out. Both NVIDIA checkpoints named the hair dispatch
`b37644325c6f10c6`, with 144 groups of 16×16 threads. The oldest unfinished
buffer contained eight operations and no indirect draw. Vulkan then reported
`ErrorDeviceLost`, and Windows logged NVIDIA event 153.

The cached SPIR-V matches the November 25 intro incident byte for byte. It passes
standalone SPIR-V validation. The hair failure has now been observed in both the
intro and replay. A second run reached two knockouts without a Vulkan device loss.
Neither results menu offered View Replay, so that run cannot qualify replay
stability. The separate replay hitch with the indirect instance count `0xBF8CC08B`
remains open. See
`D:/Projects/kyty-dev/handoff/2026-12-03/indirect-copy-notes/HANDOFF.txt` for the
executable, cached module, symbolized wait and driver event.

## December 3, capture of indirect instance counts

The local build adds an opt-in GPU snapshot before and after the selected copy
dispatch and before the matching plain indirect draw. The trace records guest
address, Vulkan buffer, byte offset and submission tick. Copy and draw samples
can be compared where all four identify the same word. The copy filter covers
small output ranges through the instance count of 256-byte-aligned records.
Readback barriers affect execution timing.

An isolated native copy fixture read 7 at the source, 2 at the destination before
the copy, and 7 at both the destination and simulated draw read afterward. The
Khronos device layer reported zero errors for the fixture. The seven selected
functional tests passed separately. The first two live attempts reached fighter
selection and the main menu, respectively. The harness closed those sessions on
its available physical memory guard. Builds, settings, and sample reductions are
indexed in `D:/Projects/kyty-dev/handoff/2026-12-03/HANDOFF.txt`.

The third attempt used the harness's default 0.75 GiB physical memory cutoff.
It reached two knockouts with both UCONFIG options disabled. The second fight's
results offered View Replay. Four restarts peaked at 91.9, 75.5, 112.2 and 83.3 ms.
Only the first 6.37 s of the fourth restart were visually bounded before the
harness reached its runtime limit.

Across that session, 59,819 draws matched a preceding copy by guest address,
native buffer, offset and tick. All agreed with the value read after the copy.
The specific value `0xBF8CC08B` did not appear in the sampled words. Different
fight footage and the added transfer barriers limit the comparison to December 2.
The source of the earlier value remains unresolved. A trace of the bindings and
draw arguments in CPU recording order can narrow the source without additional
GPU dependencies.

## December 2, recovered replay stall at an indirect draw

The December 2 control reached KO in Apex at 1080p with spectators, then restarted
that fight's replay six times with **both UCONFIG options disabled**. Restarts 1, 2
and 5 contained **2099.7, 1991.7 and 1817.0 ms** frames. No shaders or pipelines
compiled in their peak telemetry intervals. Each wait was reported 5.58–5.62 s after
the restart input. Both NVIDIA checkpoints showed the same 2048×2048 indirect draw
signature. The mapped instance count was `0xBF8CC08B` in all three incidents, at a
different guest address each time. The immediately preceding recorded operation was a
1×1×1 dispatch of the same copy shader. In the first two incidents the command processor
waited on a buffer download. In the third a scheduler worker reported the wait. The
oldest unfinished GPU buffer still showed the same copy and draw. Restarts 3 and 4
peaked at 58.6 and 108.5 ms. Only the first 6.33 s of restart 6 were visually bounded
(83.7 ms peak). The harness closed the game at its 650 s limit before the menu check.

The trace sampled 630 copy destinations at most once per second. None covered any of
the three affected argument words. A follow-up should capture the actual commands and
bound offsets for the copy and draw. The same signature now has four observations in
two fights across both UCONFIG settings. These diagnostics do not establish its
frequency in normal play or its contribution to steady combat frame time.

In the November 30 diagnostic run, Apex at 1080p with spectators reached KO and returned
to results after four restarts of the same replay. The maximum fully contained frame in
each restart was 92.0, 133.3, 83.0 and **1808.2 ms**. At the fourth restart's peak neither
shader nor pipeline compilation was recorded. The command processor waited for a buffer
download at tick 1919588. Both NVIDIA queue checkpoints identified the same indirect
draw signature. The host read four vertices and **3,213,672,587 instances** from the mapped GPU
argument buffer at guest `0x1160029200`. The CPU backing held four vertices and zero
instances. The other three draws at the same tick showed 2, 1 and 512 mapped instances.
These reads were taken during the wait. The value consumed by the device is unknown.

The nearby compute shader `87ed4ea1bccbd79a` copies 32-bit words from one binding to
another. The source of that particular instance count and the last writer are still
unknown. Capture source and destination around the copy and match them to the native
buffer, offset and command order at the draw. A clamp would destroy the evidence.

All 17,090 completed direct hair dispatches in this run started with ticket zero and
ended with the expected ticket count. The separate November 25 intro device loss
remains open. The November 30 diagnostic build passed 7 functional tests. A separate
ordered-dispatch fixture returned 16/16 expected words with Khronos validation active
and zero messages. Neither result measures combat FPS. Machine-specific evidence,
binary and cache provenance, per-restart timings and symbolized stacks are indexed
in `D:/Projects/kyty-dev/handoff/2026-12-02/HANDOFF.txt`.

## November 30, intro device loss and replay hitches

The last November 25 control restarted the same replay four times with both UCONFIG
options disabled. The worst fully contained frames were 91.6, 75.2, 75.4 and **925.2 ms**.
The fourth pause coincided with a CP wait and zero shader or pipeline compilations.
Playback resumed and the game returned to results. The enabled session's earlier
1,815 ms frame and this 925 ms frame still lack a shared command attribution.

A separate enabled run lost the Vulkan device **during the intro**. Both NVIDIA queue
checkpoints named the hair compute shader `b37644325c6f10c6`. Tick 206754 was the oldest
unfinished command buffer. Its recorded PM4 tag was DrawIndex. The guest shader loads
its tile limit from GDS byte offset 0 and allocates its next tile from the counter at
offset 4. The local diagnostic samples these two GPU values around a selected direct
dispatch and records its dimensions. The November 30 handoff indexes builds, fixtures,
live controls and the limits of the evidence.

## November 25, extended replay qualification

The same diagnostic executable and warm cache seeds were used for two longer sessions at
1080p in Apex with spectators. With both UCONFIG options enabled, two consecutive fights
reached KO, played their automatic replays and returned to results. Fully bounded combat
samples without shader or pipeline compilations measured **55.76 FPS** in the first fight
and **57.38 FPS** in the rematch. The disabled control measured **51.52 FPS** in its first
fight, then reached KO, played the automatic replay and returned to results. Each session
had a separate fight workload. The four-run comparison below remains the performance baseline.

Both sessions exercised View Replay, Restart Replay, and exit to results. An enabled
restart produced a **1,815 ms frame** during playback before the rematch. The timeline
counter was waiting for tick 1385594 after completing 1385593. The interval reported no
shader or pipeline compilations. Playback recovered without input, and the rematch
subsequently reached combat. The matching disabled restart window peaked at **83 ms**
and produced no timeline timeout. One transition per mode leaves attribution open. Logs
and images are indexed in the November 25 local handoff.

Both options remain off by default. Replay stability, the earlier device loss, sustained
60 FPS and 4K are still open. The next diagnostic should attribute the oldest unfinished
submission during a replay stall across the GPU scheduler and readback path. Resume CPU-side
profiling of SRT traversal and graphics bindings for the remaining combat frame budget
after the stability investigation has a focused capture.

## November 25, zero-stride producer of UCONFIG readbacks

Two observed Apex combat captures at 1080p record 832 (cold-store run) and 925 (warm-store run)
one-pair UCONFIG read faults in fully bounded compilation-free rows. All used direct BAR
readback and were attributed to shader `1bc3f95f9a62d03b`. The before/after pair was unchanged
in all rows, with no pending image publication. Measured wait and priority completion totalled
1.799 and 1.583 ms per flip. The cached tick was below the requested tick in almost all
events. A matching pair alone cannot establish byte independence.

Twelve warm-run events join the recorded writer to the same dispatch tick and buffer base,
including three during the screenshot-bounded fight. The joined module `4b0546738643aea7`
binds at zero stride and the fight reads the register pair at +176 in a 2048-byte view.
The actual SPIR-V exported from this run's shader store computes both stores at the first
DWORD after compensating for host descriptor alignment. The IR fill proof excludes additional
stores and nonzero guest address offsets. Kyty had marked the entire declared binding dirty.

The opt-in `KYTY_NARROW_ZERO_STRIDE_WRITE` restricts only proven aligned, write-only single-DWORD
zero-stride compute bindings to one DWORD. It preserves the native shader and the reader.
The focused headless `--zero-stride-binding-only` case executes a translated native Vulkan
dispatch, verifies both the first DWORD and the neighboring register pair, and checks that
bindings without the fill proof stay on the wider path. It passed with and without the flag
under the explicit Khronos Vulkan validation layer, with zero reported VUIDs. The functional
suite selection passed 7/7 with the flag active. In the live narrowing-only diagnostic, all 884
bounded fault events found clean UCONFIG pairs. The first DWORD still shared the protected
page, so the original reader incurred 1.337 ms of GPU wait per flip.

The second opt-in, `KYTY_UCONFIG_CLEAN_PAIR`, uses the current clean-backing guard for an
eight-byte, one-pair UCONFIG packet. It falls back on the ordinary mapped read for all other
tables or when the guard fails. The verification setting compares both DWORDs with the mapped
path and exercised at least 1024 equal reads in the cold live run. After adding it, 7/7
functional tests passed.

Four warm runs with the same executable, initial shader and native cache, settings and timing
patch used the order enabled, disabled, disabled, enabled. Apex combat at 1080p with spectators
averaged **52.66 to 56.17 FPS (+6.7%)** across completely bounded zero-compilation rows.
CP GPU wait decreased from **1.887 to 0.056 ms per flip**. The two enabled runs independently
measured 56.20 and 56.14 FPS. There was variation in the combat workload. The four windows
covered about 120 seconds total. Both options remain off by default. The extended replay
control above uses the same executable and initial cache seeds. 4K remains unverified.

RyGT uses shadGT's Vulkan renderer. Its async readback publication validates guest mapping
lifetime and invalidates stale results on intervening writes. Its PM4 handlers cover the PS4
UCONFIG path. The indirect PS5 table at
issue here needs its own byte-range proof. Compare shadGT's immutable upload reuse once Kyty
measures repetition and command-buffer lifetime in its own binding path.
[RyGT revision](https://github.com/RyGT-Team/RyGT/tree/cd475bb2c49260f377edfa65e0b3d023f8005024)
and [shadGT revision](https://github.com/RyGT-Team/shadGT/tree/69926bc899992b6f7d31d00131f5a0a2e4ae3585).

## November 25 evening, indirect UCONFIG readbacks

A quiet warm 1080p Apex run reproduced `VK_ERROR_DEVICE_LOST` in the intro, with 7.70 GiB free
RAM at the last sample. The last successful counter was 212245. The unfinished buffer's recorder
tag was DrawIndex, guest submit 78509. The NVIDIA System event is record 1447595. The three
subsequent same-executable runs reached visible combat. The quiet repeat measured **45.09 FPS**
over 22 compilation-free rows. It used 10.399 ms GPU busy and 11.776 ms between GPU command
buffers per flip. The captures cover the observed frames and the replay report remains open.

The on-demand Tracy capture gives 3.645 ms in the SRT walk and 1.560 ms post-walk per presenter
call. PrepareBindings took 1.673 ms, FindBuffers 0.470, RebindBuffers 1.760, RebindImages 0.448
and CommitBindings 1.310. These normalize by 827 presenter calls and include graphics/compute.
The entire SRT dirty-readback child zone took 0.137 ms/present. Both CPU work and any unzoned
stalls are included in the self times. This capture is for attribution.

Same-thread event containment attributes 804 buffer downloads to indirect UCONFIG packet
execution, accounting for 1.675 of the 1.761 ms/present in the direct wait and priority completion
zone. UCONFIG itself accounts for just 0.042 ms/present of self time. The renderer takes the fault
path for mapped register reads on protected pages.

The local `KYTY_UCONFIG_BACKING` experiment ran seven passing functional CTests, verified eligible
tables against the mapped path, and tested the shortcut live with the same binary and cloned warm
caches. A full enabled run had fewer than 32 hits across every phase. The combat intervals measured
39.83 FPS with 2.254 ms of CP GPU waits per flip (enabled) and 40.63 FPS with 2.170 ms of CP GPU
waits per flip (disabled). Workload differed between the two fights. The experiment showed
little coverage and no demonstrated benefit. It was reverted and its patch and binary archived.
The next diagnostic should record the exact bytes read and the writer's completion state at actual
UCONFIG faults, including reads that fail the clean-backing guard. The local handoff records
the source patch, exact seeds and captures.

## November 25 afternoon profiling checkpoint

The same diagnostic executable and source diff as below were used throughout. With spectators in
Apex at 1080p, 21 fully bounded, compilation-free combat rows recorded 49.68 FPS under instrumentation.
GPU busy intervals totalled 9.70 ms per flip, idle gaps 10.43 ms, and CP GPU waits 2.27 ms.
The CP wall-stack profile attributes 13.22% of samples to graphics binding preparation and 12.17%
to graphics program resolution, including 5.85% in resource materialization. Buffer readback stacks
accounted for 11.86%, mostly in timeline polling and waits. These are inclusive stack shares.

A separate combat probe covered 2.98 million draws. Native index ranges repeated in 2.09% of
eligible consecutive draws and in 4.93% of comparisons with the last draw using the same program.
All 210 sampled consecutive vertex repeats used the transient stream. The acquisition cost of
consecutive repeats was about 0.49 ms per second, or 0.011 ms per flip, before validity checks.
The narrow recent-range vertex/index memo is rejected on this evidence.

Two new 4K Apex runs ended at the RAM guard before combat. The prior observed 4K fight recalculates
to 35.35 FPS using 14 fully bounded, duration-weighted rows. It had 15.27 ms GPU busy and 13.02 ms
idle gaps per flip. Texture uploads averaged 48.41 MiB per flip versus 2.99 MiB in the 1080p capture.
The runs differ in scene and cache conditions, so the upload difference needs a controlled comparison.

One warm 1080p default-BAR run failed in the intro with `VK_ERROR_DEVICE_LOST` and 3.82 GiB free
RAM. The last confirmed timeline tick was 204596. `DrawIndex` is the last recorded operation for
the next command buffer. The offending command remains unidentified. Two follow-ups reached
combat. Replay stability and Vulkan validation remain open.

Reproduce from `D:/Projects/kyty-dev/handoff/2026-11-25/HANDOFF.txt` and `investigation.json`.
Next, time specialization and materialization separately from binding-buffer acquisition in observed
combat. At 4K, classify texture uploads and live allocation owners before changing the VMA policy.

## Current entry point, 2026-11-25

Read the latest entries in `D:/Projects/kyty-dev/handoff/2026-11-25/HANDOFF.txt` and
`investigation.json`. Existing source at `598512b70` plus the recorded working diff builds.
The inherited download-stride assertion was a test policy mismatch. The fixture requires 512 KiB
staged downloads while the UFC default selects a 4 KiB window and permits direct BAR reads. The
original test passes with the fixture policy supplied externally. The test now applies it locally
and restores the mask on exit. Production is unchanged. Isolated controls passed under both
allocation modes, and the full GPU functional suite and five CPU/resource CTests passed.

The exact Vulkan result and last confirmed timeline tick are reported when timeline waits fail.
Existing driver events 153 coincide with the two prior unmapped failures. These events do not
identify the responsible GPU command. The next test runs use opt-in VMA heap telemetry and a
private working directory with cloned saves and cache, without timestamp bypass.

Two default 256 MiB controls stopped because available RAM fell below 1.5 GiB before combat.
The second reached SELECT CORNER with severe slowdown. The 64 MiB variant reached clean observed
4K Apex combat with spectators and accepted four test attacks. 15 compilation-free rows from a
screenshot-bounded 20.163 s interval averaged 35.30 FPS, median 35.08, at 3840x2160 depth. GPU busy
union was 540 ms/s, idle gaps 460 ms/s and CP GPU waits 127 ms/s. These measurements describe one
fight. Further work must isolate why allocation demand grows and where GPU feed is delayed.
The repeat default run reached corner at +76 s, then stopped at 1.31 GiB RAM (+98 s). The
unmapped 4K run also reached selection before a low RAM stop. An unmapped 1080p run with a
same-executable shader cache reached combat and ran until the 160 s time limit without the
previous Vulkan failure. A narrow dark stripe is visible in one capture and remains unclassified.
No default or performance change is adopted. RTSS active, so no Vulkan-validation claim.

## Current entry point, 2026-11-24

The owner authorized refresh of all known repositories, push to the personal fork and a published
experimental release. Upstream `b446af9d2` is integrated with the local snapshot `8d40d8b2a` preserved.
Exact reviewed tips are in `docs/releases/2026-11-24-repositories.json`; integration notes are in
`docs/releases/2026-11-24-integration.md`. Detailed evidence remains in
`D:/Projects/kyty-dev/handoff/2026-11-24/HANDOFF.txt` and the logs beside it.

Emulator/launcher and the selected test targets build. Eight isolated GPU functional controls pass:
resolve cache, native indirect dispatch, stencil storage aliases, bounded image copies, GDS with both
allocation modes, BDA with diagnostic host visibility and ordered dispatch. Integration fixes preserve
actual resolve stamps, let upstream color results take precedence, restore the ordinary image-copy
end-layout contract and allow S8 plane records to move between depth owners. A redundant indirect
argument barrier is superseded by the upstream writer dependencies. No FPS gain is inferred.

Eleven CPU/resource/kernel CTests passed during integration. The full GPU suite still stops at the
previously recorded adjacent-download-stride assertion. The filesystem suite stops in an upstream
Linux `/proc` waiter helper on Windows; its separate network mode fails the initial NP callback state
assertion. Those paths remain unverified. No Vulkan-validation pass: RTSS remains active.
Live controls used clean integration commit `46a5657e2`, executable SHA256
`BB09611E57159C758EC4834EC38C20950E352FB455DD86B035E18BA276D49C59`.
Default BAR +1080p reached observed clean combat and accepted all four attack buttons. Between
18:45:55.138 and18:46:15.338,18 compilation-free rows averaged46.82/median46.39FPS at1920x1080 depth.
This is descriptive evidence from one bounded fight, not a matched A/B or an optimization claim.
Pre-fight guest watchdogs remain. The default 4K control showed severe pre-fight slowdown and visible
black bands/white regions under memory pressure; no performance claim is valid for that image.
Unmapped-buffer 4K and1080p controls failed in Vulkan semaphore waits before combat. No backend
change is adopted. The previous Nov23 ~39FPS native4K/no-crowd observation is a different control.

Published prerelease: `ufc6-v20261124-preview.1` at
https://github.com/fxandrei/KytyPS5-ufc6/releases/tag/ufc6-v20261124-preview.1 .
Publication verified at18:58 local: draft=false, prerelease=true, seven uploaded assets with matching
GitHub SHA256 digests. The Windows ZIP was downloaded again and matched. Source tag `b77fcc4ce`
contains the tested code plus release documentation; the published executable is
`E18849D86669EC1F51D6060F9B2E871B8A940E3A79BC1C3B12DF2F79B5C9F8A6`.
Final package and detailed evidence remain in the release and local handoff. Remaining priority: isolate native4K corruption/pressure and the unmapped fatal waits,
then obtain a clean, warm, fight-only CPU/GPU profile. Replay/long-session stability and60FPS remain
unverified. The Accelerated clock is not a wall-clock physics test.

## Previous entry point, 2026-11-23

**Final checkpoint22:06:** read `D:\Projects\kyty-dev\handoff\2026-11-23\RESULTS_2205.md`. The fixed-corner host-barrier A/B was neutral (13pairs,1.000715 ratio, near60FPS in both phases). BAR allocation still reproduced slowdown/watchdog with per-shader timers absent and direct BAR reads disabled. Unmapped allocation reached observed clean UFC APEX combat and KO/results, but also printed a pre-fight guest watchdog. The bounded active-fight interval gives59 compilation-free samples, mean39.21/median39.28FPS at3840x2160 depth; no60FPS combat or accepted improvement. Next is a new fight-only CPU profile with the now-populated cache, plus a separate allocation/residency diagnosis. All own test/monitor processes are closed. Final upstream fetch is4e9065450 (POSIX rename export, reviewed), still not merged. Earlier entries below retain chronology and methodological caveats.

Read `D:\Projects\kyty-dev\handoff\2026-11-23\HANDOFF.txt` and `investigation.json`, then the final 2026-11-22 entry of `handoff\2026-11-18\HANDOFF.txt`. Older sections below preserve the investigation; their implementation status is superseded where noted there.

The latest inherited tree contains the adopted CPU/BDA/SRT changes, GDS increment/decrement optimization and pressure-dependent texture-cache GC, plus experimental Streamline/parallel-preparation/unmap work. HEAD is still `2882ea1a9`; about 50 tracked files and additional new sources are uncommitted. Preserve them. The target selected with the previous agent is native 4K. Reported prior controls: UFC Apex approximately 42-46 FPS, T-Mobile 17-30 FPS; these scenes must not be compared as an optimization A/B. Close-up hair menus remain slow/unstable. Details and rejected experiments are in the November 18 handoff and November 21 agent reports.

On resumption, `origin/main` was fetched to `7d0c350e2`; it has not been integrated. `run-series.ps1` was corrected to keep active caches by default. It previously restored the November 14 shader store before *every* launch; the new GDS shader profile invalidated that old store, causing repeated cold controls. `-RestoreLegacyCacheSet` now explicitly requests the historical diagnostic behavior. Syntax verification passed. Do not bypass emitter/profile changes by stamping an old cache.

The existing executable (`ECA7578D7D1F60EEAE42239164FD646FCD074710F79A529C96F9F8CB651C7E18`) loaded 642 programs / 756 modules / 715 pipelines in the first resumed 4K corner control (`20261123-204117-perf-resume-warm-corner-20261123-1-20261118`). It subsequently compiled additional 4K content and printed a guest GPU-watchdog breadcrumb report near `worldHalfRes`. The test was closed normally by the agent after about 102 seconds when free system RAM fell to 1.49 GiB. Exit 0 is a manual close, not a healthy-run assertion. No FPS conclusion. RTSS was running, so this was not a Vulkan validation control.

November 23 continuation: read `MILESTONE_2144.md` in the current handoff. The original hair ISA has now decoded successfully (1014 instructions; actual GDS DS_INC_RTN at 0x218, no DS_ORDERED_COUNT). Compute binding diagnostics identify 37.7MB guest ranges inside native allocations that grow to 1.03GB. These allocation flags do not establish physical WDDM residency.

An initial isolated-timing implementation lacked explicit gates after each timestamp; its large intervals cannot be assigned exclusively to a shader. With four gates, completed selected samples remain roughly 0.005-0.32ms despite a 2.4 FPS corner menu. Timer-ring exhaustion and completion-window attribution limit coverage. This shifts the next investigation to work/visibility/resource handling around dispatches; it does not prove all hair dispatches are cheap.

The opt-in unmapped guest-buffer control recovered spontaneously; a BAR control remained slow even with 2-3.5GiB free system RAM. This is not an accepted FPS improvement: the allocation choice also changes blanket host visibility barriers. A same-process diagnostic now varies that barrier with bit 11 while retaining unmapped guest buffers. GDS CPU reads receive an explicit buffer-specific visibility barrier. Build B913385F and five focused GDS/BDA/ordered/stencil functional controls pass. Full GPU CTest still fails the adjacent-download-stride assertion in BufferCacheDirtyGarbageCollection; do not claim a suite or Vulkan-validation pass. See the current handoff for the live A/B result. No new accepted performance change, deployment or push.

Resolution qualification: these November 23 controls configure **3840x2160 output** in a 1280x720 window. The game still adjusts internal rendering resolution: stable corner controls report depth targets of 3200x1800, while slow controls vary. Do not label these fixed native-4K rendering or compare differing internal work as identical workloads.

Snapshot: 2026-11-14, ongoing. Read the latest `HANDOFF_CURRENT.txt` and working-tree diff; this document is a portable entry point, not a claim that the target game is fixed.

## Objective and preserved baseline

The objective is correct, stable rendering/gameplay and eventually 60 FPS in fights. Five small generic fixes were committed before the current experiment:

- `27684570e`: initialize the image heap before pipeline-cache warmup; independent heap-cache regression fails before and passes after.
- `43a7d5bd0`: avoid stores to untouched read-only depth/stencil aspects; mixed-aspect native validation case.
- `ed874194a`: restrict sampled-view inherited attachment usage to format support, including RGB9E5.
- `37fc0f043`: record BDA fault bitmap bits with device-scope atomic OR; concurrent 32-page regression fails before and passes after.
- `184cc181a`: bound 3D/2D-array copies to available array layers; native transfer/readback regression and isolated validation pass.

`fd3d07110` preserves diagnostics. `2882ea1a` adds the opt-in stencil-storage regression. Current stencil-storage implementation is experimental and has not been deployed to `D:\games\_kytyps5`.

Latest upstream fetch recorded before this experiment: `origin/main` at `58ca8d1d7`, already integrated. Check again when resuming; do not overwrite the working tree to sync.

## Confirmed missing compatibility behavior

A full-warm control preloaded 952 programs, 1165 modules and 1132 native pipelines, then failed before corner selection:

- Shader `0x3880e09f634cd734`, module `7106699877482241273`, resource 1.
- A general R8_UINT storage descriptor was resolved to a native D32_SFLOAT_S8_UINT stencil view.
- The native depth/stencil image had no STORAGE usage. Vulkan reported `VUID-VkImageViewCreateInfo-pNext-02662`.
- This is a general image write, not a proven uniform clear. Dropping the usage flag, adding unsupported STORAGE to depth, or forcing a clear is invalid.

The original minimal `--stencil-storage-alias-only` test reproduced this without the game and failed before creating an invalid view.

Original warm-cache visual corruption is not conclusively attributed to this single defect. Compilation/logging timing changes can mask failures.

## Current prototype

The existing stencil association can acquire its own R8_UINT native backing while retaining its link to the depth owner. Stencil bytes are copied S8 -> R8 on the GPU before acquisition and R8 -> S8 after storage dispatches. Native depth is preserved. CPU uploads still target the owner's stencil; the materialized R8 plane can publish to CPU memory.

Shared sampled/storage bindings are rediscovered to use the same R8 backing. Proven uniform clears retain the native stencil-clear path. Changing stencil address or retiring an owner freezes the latest GPU bytes into a standalone R8 image; re-adoption can transfer current GPU R8 data into native stencil.

Transfers have a separate lazy 4 MiB scratch buffer rather than reusing the allocation bound as emulated LDS/shared memory. Scratch barriers are buffer-specific. The native test verifies that the shared utility allocation remains intact.

Supported scope is deliberately checked: compute, R8_UINT, non-heap/non-atomic, full single-mip/single-layer/single-sample uncompressed 2D stencil, without a concurrently bound depth attachment. Other layouts are rejected explicitly. Do not relax these guards without data and coverage.

## Test evidence and unresolved live behavior

The expanded opt-in native test passed with exit 0 and no Vulkan validation errors:

- Acquire current GPU stencil `0x91` despite stale CPU data.
- Execute a real PS5 IMAGE_STORE dispatch into a 3x2 plane; change only pixel (1,0) to `0x35`.
- Preserve the other five stencil texels and all depth values (`0.625`).
- Publish new bytes to CPU memory.
- Preserve the allocation used for shader shared/LDS storage.
- Freeze old GPU data when stencil address changes.
- Resolve two sampled bindings and one storage binding to the same physical R8 image.
- Preserve stencil after native owner retirement and re-adopt newer GPU R8 bytes (`0x4d`) rather than stale CPU bytes (`0x29`).

Logs: `stencil-storage-lifecycle-validation.log` and metadata under the local handoff. Test executable SHA: `7C2AA8654A105DDE601EC51D4327B1304892ECBD59CCDBBA68ECB72EB3F09EB4`. The functional GPU CTest passed in 26.45 seconds. The new alias test was run separately; integrate it into default coverage once the feature is accepted.

Live controls are mixed, so the prototype is **not yet accepted as stable**:

- An earlier prototype with shared scratch reached a GPU stall (waiting tick 72554, completed 72547, record consumer idle). Root cause not proven.
- A private-scratch warm run stopped at the explicit layout guard, address `0x11c8030000`; that binary lacked detailed predicate logging. Do not guess which condition failed.
- A later diagnostic build, SHA `887D8012CCCCFCF777BA8B9AAFAC918FC8D092FA81395BC0B92EF53FAB4A3E1E`, reached clean active fight through 4:10 with four attack inputs under confirmed synchronization validation and GPU checkpoints. It preloaded the full fight cache and compiled only one extra shader/two pipelines. No old view error or stall in that control.
- The non-validation control `20261114-002439-perf-stencil-private-baseline-no-validation-20261114` ended itself after about 225 seconds with a GPU stall and fatal wait/presentation errors (exit 321). Last completed tick was 641149; waits were for 641157/641160. The recording consumer had consumed all 23949893552 bytes and was sleeping. No per-operation GPU checkpoints were enabled. Its 20.52 FPS median covered a heavier ~6122 draws/frame scene including the introduction; it is neither a fight baseline nor an improvement/regression comparison. The clean introduction capture does not establish active-fight correctness.
- The intermittent layout case and longer combat/replay behavior remain unresolved. A new non-validation control disables only record-thread bit 37 and enables GPU checkpoints: `20261114-003012-perf-stencil-private-record-off-checkpoints-20261114`. Same executable, preserved shader store and frozen native cache; result pending.

Do not claim 60 FPS, an FPS improvement or complete artifact/replay stability from these controls. Validation produced approximately 6-8 FPS and is not a performance benchmark.

## Reproduction and evidence

Build/test/run helpers: `_Build/diagnostics/upstream-20261107/{build,run-tests,start-run,control-game}.ps1`.

The native case is `shader_recompiler_compute_tests.exe --stencil-storage-alias-only`. The local wrapper `run-gpu-validation.ps1` forces the installed validation layer and rejects VUIDs even if native exit is 0. `start-run.ps1 -Checkpoints` enables GPU checkpoints without the bounds-probe instrumentation.

The post-atomic complete fight shader cache is preserved as `PPSA23566-atomic-clean-fight-225537.shaders`, SHA `B334DEDDF7F589F30D10431B14A287816E0516E6889609F9A2E41C4493D61BC8`. Native-driver cache control is the preserved `native-driver-cache-before-depth-fix.bin`, SHA `E41364C2E7E17B2EC287D9087E3984CFE92BDD1ABEBB2D3A350CB183DB89A630`.

For host-only rebuilds, diagnostics sometimes replace the shader-cache executable timestamp in a fresh backup copy. This is recorded per run and does not change the original backup. **Never use that bypass for changed shader-emitter semantics**; generate a new cache instead.

Detailed local evidence: `D:\Projects\kyty-dev\handoff\2026-11-13\{HANDOFF.txt,investigation.json,STENCIL_STORAGE_PLAN.txt}` and `D:\Projects\kyty-dev\runs`. Preserve these before cleanup or model changes.

## Continuity update, 2026-11-14 00:31

The user selected Extra High and reiterated autonomous testing/documentation. The local v2 architecture guide was read (SHA-256 `EBE65C63FDC34BEEEF1F8F9CE8CA9EF882F64ADD4F34E80AABF27D0A4E84A713`). Its baseline snapshot predates the uncommitted stencil-storage prototype; use current logs/diff for implementation status. Its CPU model description also differs from the live emulator title, which reports Ryzen 7 7800X3D; verify hardware rather than copying the guide's 9800X3D claim.

Upstream was fetched again at 00:30: `origin/main` remains `58ca8d1d7fd621196a60c0a2bda664f4672815d7`, already an ancestor of HEAD. No additional upstream source update is pending. C: had 12.7 GiB free, D: 232.64 GiB. No deployment or push.

## Continuity update, 2026-11-18 (Claude Code session)

Details: `D:\Projects\kyty-dev\handoff\2026-11-18\HANDOFF.txt`. All changes below are uncommitted, on top of the prototype.

- **Intermittent layout guard identified.** Run `20261118-175612-perf-indirect-note-record-off-20261118` hit `unsupported stencil storage layout` with the full predicate logged: every field in range except `compressed=true` (owner stencil is HTILE-compressed; plane 0x11c84b0000, 1600x904). The guard is widened: compressed owners are accepted; `TextureCache::CheckStencilStorageMeta` exits explicitly if the owner's HTILE clear is still pending (clear_mask bit 0), at materialization and at every acquisition. Rationale: the native D32S8 image holds logical stencil values; only a pending HTILE clear, applied at the next depth-target bind, would make them stale. No native test with a compressed owner yet.
- **New stall diagnostic, no GPU commands added.** With `KYTY_GPU_CHECKPOINTS` (or `start-run.ps1 -Checkpoints`), a stall report also prints, for indirect draws of unfinished ticks, the argument words read through the buffer host mapping (`gpu[mapped]`) and the guest CPU backing (`cpu[ok]`). Purpose: test whether the hung filter draws (PS `26ec5a6f42265b1f` / `6869ba5373a429b9`, indirect) read huge counts. Not yet exercised (no stall since).
- **Undocumented 14 Nov run reviewed.** `20261114-004155-perf-filter-gpu-word-record-off-20261114`: loop-bound word = 8 on the GPU in all 4096 samples, but the probe filled up before the stall-prone region and perturbs timing (EndRendering per sample). Static SPIR-V review: the loop terminates for any sane bound.
- **Driver log.** Only one nvlddmkm event 153 (engine reset) on 14 Nov, at 00:28:21 = the record-ON stall of run 002439. The record-OFF stall (003012) has no reset event.
- **Live results with the widened guard** (exe `D3FC10E9…`, same cache set as the stalled 003012 run: store FDDAB16B restamped, native E413):
  - `20261118-180532-…-record-off-…`: 578 s, no guard, no stall.
  - `20261118-181650-…-record-on-…` (default mask): 546 s, no guard, no stall; screenshot of the active fight is clean.
  - Two clean runs are not proof for an intermittent defect (≥5 needed if p≈0.5). No FPS claim (RTSS was injected).
- Tests: functional `shader_recompiler_compute` passes; `--stencil-storage-alias-only` passes functionally. Validation runs were not possible because the user's RTSS was running (the wrapper refuses; do not close RTSS yourself).

## 2026-11-18: stale BDA reads cause the GPU stall episodes (bit 58)

- `BufferCache::QueueBdaSync(..., is_write=true)` queued only pages in `m_dma_accessed`. A CPU write to a page that no BDA shader had read yet was never synced, so the first BDA read returned the stale GPU copy.
- UFC 6 compute shader `b059f33ca3077aac` (per-pixel list walk over BDA memory) then followed stale links: 56-130 ms per dispatch, the game's watchdog printed "GPU Stopped Working" (localLightShadow), FPS fell to ~1 for seconds.
- AbSwitch bit 58 `BDA_SYNC_ALL_WRITES` queues every CPU write. Watchdog reports 0/9 runs with the bit, 5/9 without; shader cost 1.25 ms/call vs 2.5-17 ms; CP-bound FPS neutral (same-process A/B median 1.015). Adopted into `DEFAULT_MASK` (491701838748053327).
- Limitation: more pages are uploaded at sync. An upstream-quality fix may sync on first fault instead; check upstream 9651a14e8 first.

## 2026-11-19: SRT walker port, readback timing, vblank quantization, PGO refresh (paused)

- Adopted in the working tree: port of upstream 46213dfd9 + 657a94e72 (shorter SRT walkers), keeping the local `LoadGuest` with `SRT_LOAD_CHECK`. Cross-run exe A/B with crowd: +2-4% FPS; every port run was faster than every valid base run.
- `KYTY_READBACK_TIMING=1` / `KYTY_QUEUE_TIMING=1` (diagnostic): readback waits are GPU execution of ~3 in-flight command buffers (~500 us per waiting readback, ~10% of the GPU thread), not record-thread lag; async compute queues are ~6% of the GPU thread.
- Fight frame times are vblank-quantized (median 25.0 ms without crowd, 33.3 ms with crowd at 120 Hz vblank). 60 FPS needs the CP frame below 16.7 ms: -32% without crowd, about -48% with crowd.
- New PGO profile collected (`pgo\20261119-intro-crowd+fight-nocrowd.profdata`), not yet built or measured. Two TDRs occurred only with the instrumented build; cause unknown.


## 2026-11-19 evening: SRT walker readback waits explained, bit 59, intermittent arena corruption

- New env-gated diagnostics (zero cost when off): `KYTY_SRT_DIRTY_STATS=1` prints `srt-dirty:` (walker loads of GPU-dirty memory by covering GPU write: writer/reader shader, size, in flight or done, changed/unchanged, wait) and `write-stats:` (shader-written bindings by writer); `KYTY_DUMP_PLAN=<hash>[;<hash>]` prints a shader's resource plan (descriptor sources, SRT reads, uniform fill, block conditions) once. Runs pass them with `start-run.ps1`/`run-series.ps1 -ExtraEnv`.
- Finding: ~10% of the GPU thread in the no-crowd fight is the JIT SRT walker waiting for compute shaders that are still writing small counter buffers (writers `ad1a9c7709e5b8f7`, `085e9fdd34251ae7`, `f9c1e0b0d34742fe`; readers `b54f4ecc141f6e16`, `9ad619ecb118aaaf`, `a2932b1ddf6e6544`). The loads only decide block conditions such as `!(buf1[buf0[0]] <= Undef)`, which are unknown unless the value is 0, so both successors are reached anyway.
- AbSwitch bit 59 `SRT_OPTIONAL_DIRTY_UNKNOWN` (uncommitted, not in `DEFAULT_MASK`): condition-only walker loads read as unknown instead of waiting when an in-flight GPU write covers them. Same-process A/B without crowd: FPS median 1.041 (15/17 pairs), 39.5 -> 42.2 FPS, but that run was visually corrupted in both phases, so no FPS claim yet.
- Intermittent blocky corruption of the no-crowd arena appeared in 4 of 7 runs on 2026-11-19 (also with bit 59 off; the same executable was corrupt once and clean once). Crowd runs and all no-crowd runs of the previous night were clean. Cause unknown; check screenshots before trusting any FPS number.
- The refreshed PGO profile was neutral (work/s 0.99) and is not used.
