# Neo benchmark reports

[neo_bench.py](neo_bench.py) turns existing logs into a local HTML report with a timeline, the five largest host gaps over 100 ms, pipeline preparation, hardware samples and CSV exports. It uses Python 3.10 or newer and the standard library. It makes no network requests and starts no workload.

## Compare GPU pass timings

For captures recorded with `LARP_CARD_TIMES=passes`, run
`python tools/neo_pass_report.py first.log --compare second.log`.
Use `--json` to include every program shared by the selected captures.
Compare the same route, settings and cache state. Read the graphics and compute queues separately because they can overlap.

Each group shows milliseconds per frame, stretches per frame, mean milliseconds per stretch and the longest stretch. The mean divides total time by the number of stretches across all selected windows. If the per-frame cost rises, compare how often the work ran and how long each stretch took.

A stretch runs between GPU timestamp marks. It may include several draws or dispatches, resource binding and barriers. A program name identifies the associated work. Isolating the shader's execution cost requires finer timing.

## Read streaming memory reports

When the runtime reports refused requests, the HTML report, `summary.json` and `streaming.csv` separate the streaming pool budget from arena space. A full budget can reject a request even when the arena has space. The pool limit covers only streaming memory.

Counts include retries across the full log. The reports can span several routes, so use their UTC timestamps and intervals when comparing sessions. Rates use the reported interval in whole seconds. An unknown or zero interval leaves the rate blank. Missing reports give no evidence about the number of refusals. A lower refusal rate alone cannot establish higher throughput.

## Read buffer placement reports

When the runtime reports uploaded buffer copies, the HTML report, `summary.json` and `uploads.csv` show cumulative counts since startup. Use the latest row for totals. Subtract two rows from the same run to isolate an interval. Repeated lookups of the same copy do not add to the counts.

Shared heap copies reuse card memory. Padded copies use dedicated storage to keep trailing bytes zero. Fallback counts aligned copies that used dedicated storage, including those too large for a heap piece. The shared heap percentage counts objects. Measure frame times separately to assess any performance change.

## Review a session

From the repository root in PowerShell, use a new output directory each time.

```powershell
python -I -B tools/neo_bench.py --log logs/play.log --out results/session
```

Open `results/session/report.html`. For split streams, add `--log logs/play.log.err` from the same session. If only the second stream contains timing records, you can pass it alone. A report without `--out` prints a terminal summary.

The default session filter selects host windows with at least 1,500 draws per frame, including any ongoing pipeline work. Set `--min-draws 0` to include lighter host windows or use `--min-draws 5500 --max-draws 7499` to study a specific range. Draw counts are a rough workload indicator. Match the scene and settings before drawing conclusions.

## Compare repeatable routes

The optional [LarpBench](https://github.com/NaoNerfaMeuQ/LarpBench) input is its text report. Keep the matching hardware CSV beside it with the same base name. The report uses local time while Neo writes UTC. Supply the recording machine's UTC offset on the capture date, for example `--utc-offset=-03:00`. Omitting the offset uses the analysis machine's local time zone.

```powershell
python -I -B tools/neo_bench.py --report A/bench-20260110-110000.txt --log A/play.log --utc-offset=+05:30 --out results/A
python -I -B tools/neo_bench.py --report B/bench-20260110-130000.txt --log B/play.log --utc-offset=+05:30 --baseline results/A/summary.json --out results/B
```

- Use identical routes, speed, time, weather and repeats. Keep cache state, driver, profile, resolution, upscaling, frame generation and power settings consistent except for the variable under test. The tool cannot verify route contents or every setting.
- Aim for at least three repeats per route. The report gives each repeat's window mean equal weight and shows the range across repeats. A range above 5% of the mean triggers a warning. A single pass provides no estimate of variation.
- For older reports without a settings line, use `--route-settings 100,1,12,1` **only** if the recorded speed percent, repeats, hour and weather match those values. Unknown settings disable comparison.
- Route mode includes complete windows only, with a one-second entry margin for rounded local timestamps. It skips draw filtering. Comparison requires complete reports, matching route order, repeats and rate sources, at least three windows and at least 75% time coverage per segment and source. Duration tolerance is the greater of two seconds or 5% of baseline duration.

## Measure preparation CPU use

On Windows, [measure-neo-load.ps1](measure-neo-load.ps1) can sample an active session. Use English performance counter names and capture the phase of interest. Keep other compilation jobs idle during comparisons.

```powershell
.\tools\measure-neo-load.ps1 -OutputCsv .\load.csv -Samples 3600
python -I -B tools/neo_bench.py --log logs/play.log --load load.csv --out results/sampled
```

The reporter also accepts a `neo-sample.ps1` CSV with UTC timestamps. It averages process and total system CPU over samples inside each interval. Check sample counts and available RAM alongside warmup time, shader cache hits and misses, new pipelines and time held before rendering. Worker occupancy divides worker time by elapsed time and configured warmup workers. A worker can wait inside a driver call. CPU use requires separate measurements.

## Investigate a frame gap

Start with the largest host gaps in the report, then inspect the matching log timestamps. The detailed counters below are in the log. Capture both runs with the same instrumentation, since timing queries and verbose output can change the workload.

| Observation | What to measure next |
| --- | --- |
| A draw waited on a pipeline | Match the wait number with its own title-thread sample when present. Compare `wait_blob_lookup_us`, `wait_blob_driver_us` and `wait_compile_driver_us`. A cache hit can still take time in the driver. Creation totals include earlier work. Newer builds also count workers after the input hold ends, render phases finish and the meter observes 120 gameplay frames. Three consecutive non-gameplay windows reset the frame count. Worker times can overlap. Use the wait duration to measure the stall. |
| GPU memory exceeds the sampled budget | Check several windows around the gap for changes in residency, uploads and system RAM. Test a smaller working set while holding the route and output settings fixed. |
| CPU texture conversion overlaps a stall | Compare the default with `LARP_NEO_DETILE_BANDS=1`. Look for changes in both preparation time and frame gaps. CPU helpers may compete with audio, decompression or pipeline workers. |
| Queue work is short but presentation is late | Use `LARP_CARD_TIMES=full` to inspect gaps. Use `passes` for a more detailed capture. A busy queue can overlap another queue's idle interval. |

### Read the GPU gaps line

Use **GPU gaps · selected host windows** to compare scheduling under the same draw filter or route selection as the host results. The table and `queue_breakdown.csv` show frame-weighted means in milliseconds per frame. `queue_windows.csv` has one row per matched queue and host window. Each queue report must follow a single host summary by at most 250 ms, have the same frame count and have a consistent gap breakdown. Duplicate reports for one queue in a window are excluded. Matching associates reporting windows only. Missing or ambiguous data stays out of the selected results.

Pending work is sampled at the end of a window. A wait may have delayed a frame and finished before the sample. The table therefore separates windows with a logged pipeline wait from those without one. The runtime samples long waits, so a blank wait history cannot establish that no stalls occurred. Compare report counts with the number of selected host windows and examine the full log when coverage is low.

When the runtime logs GPU gaps, the HTML report, `summary.json` and `gpu_gaps.csv` list each queue report across the full log. HTML and the JSON field `gpu_gap_summary` show the median across reporting windows and the mean weighted by the number of frames in each window. Use the weighted mean to estimate average time per reported frame when window lengths vary. Each category has its own median, so the medians can sum to a different value than the median total. The total between lists is split into four categories in milliseconds per frame. The line stays visible even when the busiest 40 entries contain no gaps.

- **Same submission** covers time between lists submitted together.
- **Not yet sent** covers the part before the next submission. Check CPU recording, resource preparation and submission timing.
- **Sent but not begun** covers time after submission. Check dependencies, fence waits and scheduling.
- **Send time unknown** covers gaps without a usable send timestamp.

When the queue records include wait details, see **Queued submissions** and `gpu_waits.csv`. Each row splits pending time by the waits ahead of the submission. An early submission had at least 1 ms of lead when the previous list finished. A late one had less lead or arrived afterwards. The wait label records a dependency. It cannot tell you whether the fence was still blocking execution. Wait details may appear in older logs without the full gap breakdown. Each row shares the frame count of its report. Count those frames once per queue and report.

The **Rendering changes** table and `render_events.csv` show logged upscaler context limits and frame generation switches, including events outside selected routes. Check the timestamps before comparing runs. A new context can change internal resolution even at a fixed output size. Missing switch events leave the active mode uncertain.

Compare one queue at a time. Adding the four categories to their total double-counts the interval. Graphics and compute can overlap, so their sum cannot estimate frame time. Start with the default queue routing. If a logical queue spans physical engines, verify timestamp clocks before interpreting differences.

## Interpret the results

- Host FPS, frame-generation presents per second and pictures shown per second are separate metrics. Frame-generation records have no draw filter. The chart uses capture order and omits unselected time.
- A window typically spans about five seconds. The mean weights windows equally. P99 is the median of per-window 99th percentiles. Summary lines alone cannot reconstruct per-frame lows or exact hitch counts.
- Set `LARP_FRAME_INTERVALS=1` for a detailed comparison. **Host frame intervals** and `frame_pacing.csv` use the raw host samples from selected windows. Neo Bench checks the count, P99 and maximum against the meter and excludes batches without a matching summary. A single long interval can lack a summary. Review uncovered windows before interpreting the lows. Check coverage before comparing runs. The separate DXGI return trace is excluded.
- Session reports include **Host throughput by draw count** and `draw_pacing.csv`. Each host window belongs to one range based on its average draws per frame. A range with full raw coverage uses the total frames divided by their combined duration. When raw intervals are incomplete, the estimate uses the frame count and rounded mean duration of every window in the range. Estimates omit lows, percentiles and hitch counts. A missing count or duration leaves that range out. The group mean remains an unweighted average of window rates.
- The frame table divides the frame count by the sum of the intervals. Each low is the reciprocal of the mean duration of the slowest fraction, rounded up to a whole number of frames. The 1% and 0.1% columns require 100 and 1,000 frames respectively. P50, P95 and P99 use the meter’s nearest-index rule. Hitch counts include every interval strictly longer than the indicated threshold. These are host intervals. Verify that frame generation is off when comparing native rendering.
- An amber bar marks a window containing a gap over 100 ms. Compare its longest pipeline wait with the gap and check memory against the budget sampled at that window's end. Coincidence alone does not prove the cause.
- `summary.json` contains the full analysis. `segments.csv`, `groups.csv` and `windows.csv` show individual runs, grouped results and the timeline. Missing measurements stay blank in CSV. Review hardware details, timestamps and route names before sharing reports.

## Compare Neo captures

Neo writes a final image named `frame-N.png` for each captured frame. Select the same frame numbers with `LARP_CAPTURE_FRAMES` and set `LARP_CAPTURE` to a separate folder for each run. Keep the scene, output size, internal resolution and graphics settings identical.

```
python tools/neo_target_check.py before --presented --compare after --json
python tools/neo_target_check.py before --presented --sequence --json
```

Use `--presented` for the final RGB images. Neo samples every other row and column. The reported sizes are the saved image sizes. A match cannot rule out changes between sampled pixels. This mode ignores per-pass dumps and treats magenta and cyan as ordinary colours.

## Check render-target dumps

Neo's C++ layer does not write target dumps yet (`include/larp/gpu/capture.h` says they were not ported), so today the checker reads captures from larp diagnostics builds. Set `LARP_CAPTURE=<folder>`, `LARP_DUMP_TARGETS=1` and `LARP_CAPTURE_FRAMES=<frames>` (or use the capture key). Each captured frame writes one 8-bit RGB PNG per written 2D target, `frame-<frame>-<index>-<resource>-<w>x<h>-f<format>.png`, plus `frame-<frame>-ops.txt`. Pictures are half size unless `LARP_CAPTURE_FULL` is set. Float and depth targets are scaled to show structure, NaN is saved as magenta and infinity as cyan.

```
python tools/neo_target_check.py <folder> [--frame N] [--json]
python tools/neo_target_check.py <folder> --compare <folder2>
python tools/neo_target_check.py <folder> --sequence [--json]
```

The first form lists solid or black targets (info), NaN or infinity markers in float formats (error) and blocky noise (warning). A flag marks a target to look at and does not prove a fault. The second form matches targets of the same frame by index, size and format and names the first one whose PSNR or maximum difference passes `--psnr` or `--max-diff`. Compare captures made with the same settings, since scaling is per target. `--help` lists the thresholds.

Use `--sequence` on at least three consecutive frames from one capture. Runs split at gaps. The report counts targets in shorter runs as `skipped_targets` and raises an error if no run qualifies. A target is identified by resource, size and format even if its index changes. Ambiguous duplicates in one frame are rejected. A reused resource address can represent a different pass.

Each step reports the mean absolute difference across RGB channels and PSNR. A step with mean above 8 and PSNR below 30 dB triggers a `flicker` warning if its mean exceeds four times the run median. Two consecutive steps above the same absolute thresholds also trigger a warning if the outer frames differ by less than one quarter of the smaller step. The middle frames of these returns appear in `return_frames`. A scene cut, camera movement or changing float scale can trigger a warning. Compare matching frames separately to judge a regression.

`static` means every saved RGB frame matched. `nan-flicker` indicates intermittent marker colours in float targets. Format 53 is excluded from marker checks because cleared 16-bit depth can look like a half-float NaN. Format 54 retains those checks.

## Per-thread draw and submission timing

To identify the threads that record draws or begin submissions, set both
`LARP_CARD_TIMES=full` and `LARP_PRODUCER_TIMES=1` before starting a capture.
Producer timing defaults to off. Keep logs with thread IDs private.

```powershell
python tools/neo_producers.py run.log.err --telemetry telemetry.csv
```

The optional CSV must come from the same process and session. It uses UTC
timestamps in `utc` and cumulative CPU milliseconds in `threadId_cpuMs`, for example `7=150|8=121`.
Only complete intervals between consecutive host reports contribute to CPU
time. Missing CPU values mean the association was ambiguous or unavailable.
An operating system can reuse an ID after a thread exits.

The JSON contains raw counts per report. Each bucket starts at the indicated
millisecond after the last present began. The final bucket includes everything
from 128 ms onward. Draw counts include direct draws, mesh dispatches and
nonzero ExecuteIndirect calls. They count requests before execution and
exclude direct compute dispatches. Execute counts mark the start of a call. Thread CPU time includes other work by that thread.
Slot 64 aggregates additional workers with ID zero. The original 48 timing
buckets remain available for comparison. Reports take counters one at a time,
so events near a boundary may appear in an adjacent report.
