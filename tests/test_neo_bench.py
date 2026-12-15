"""Regression cases for the standalone Neo / LarpBench reporter."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import neo_bench as b


def line(t, text, day=1):
    return f"2026-10-{day:02d}T{t}Z  INFO larp_gpu::host: {text}\n"


def host(t, fps=40, draws=3000, day=1):
    return line(t, f"{fps} fps, {1000/fps} ms/frame (2.0 ms preparing: copies 0.0 ms), "
                   f"{draws} draws/frame; 0 without a host pipeline (1 being made); the card about 88% busy", day)


def present(t, peak=350, count=200):
    return line(t, f"times between presents over {count} frames: shortest 8.5 ms, median 25, "
                   f"95th percentile 27, 99th 35, longest {peak}; change from one to the next: median 1")


def gap(t, count=200, queue="graphics", sent=1.0, total=None):
    total = sent + 0.5 if total is None else total
    return line(t, f"GPU gaps {queue} queue over {count} frames (ms/frame): between lists {total:.4f}; "
                   f"same submission 0.1000; not yet sent 0.3500; sent but not begun {sent:.4f}; "
                   "send time unknown 0.0500")


def fg(t):
    return line(t, "XeSS frame generation: 22.5 presents a second, 45.0 pictures shown; between presents longest 70.0 ms")


class Bench(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log = self.root / "play.log"
        self.report = self.root / "bench-20261001-235950.txt"

    def write(self, s):
        self.log.write_text(s, encoding="utf8")

    def routes(self, status="complete"):
        self.report.write_text(f"LarpBench 20261001-235950 ({status})\n"
                               "Settings: route speed 75%, repeats 2, time of day 14, weather 3.\n"
                               "=== Segment 1/2 (route-1.txt run 1/2) ===  23:59:50 -> 00:00:10 (local time)\n"
                               "=== Segment 2/2 (route-1.txt run 2/2) ===  00:00:10 -> 00:00:30 (local time)\n", encoding="utf8")
        self.write("".join(host(f"03:00:{t:02}", 40 if t < 10 else 44, day=2) for t in (1, 6, 10, 11, 16, 21, 26, 30)) +
                   host("02:59:56", day=2))

    def analyze(self):
        return b.analyze([self.log], self.report, "-03:00")

    def test_midnight_repeats_boundaries_and_offset(self):
        self.routes()
        d = self.analyze()
        self.assertEqual([r["windows"] for r in d["segments"]], [4, 4])
        self.assertEqual([r["coverage_pct"] for r in d["segments"]], [95, 95])
        self.assertEqual(d["segments"][1]["end"], "2026-10-02T03:00:30Z")
        self.assertEqual(len(d["groups"]), 1)
        self.assertTrue(d["complete"])
        self.assertAlmostEqual(d["groups"][0]["spread"], 3)
        with self.assertRaisesRegex(ValueError, "No matching"):
            b.analyze([self.log], self.report, "Z")

    def test_overlapping_windows_cannot_fill_a_gap(self):
        self.routes()
        self.write("".join(host(f"03:00:{t:02}", day=2) for t in (1, 2, 3)))
        d = b.analyze([self.log], self.report, "-03:00")
        self.assertFalse(d["complete"])
        self.assertEqual(d["segments"][0]["coverage_pct"], 35)

    def test_wait_is_correlated_once_and_budget_uses_same_window(self):
        wait = "a draw or dispatch waited for its pipeline in play"
        self.write(line("00:00:01", wait + " ms=42") + line("00:00:09", wait + " ms=389") +
                   line("00:00:09", wait + " (created in play) nth=1") +
                   present("00:00:10") + host("00:00:10") +
                   line("00:00:10.01", "card memory, the system's count: the card's own in use 905 MB of a budget of 800 MB"))
        d = b.analyze([self.log])
        self.assertEqual(d["logged_waits"], 1)
        self.assertEqual(d["windows"][0]["max_wait_ms"], 389)
        self.assertEqual(d["summary"]["host"]["over_budget_peak_mb"], 105)
        self.assertIn("Largest host gaps", b.html_report(d))

    def test_split_duplicate_and_matching_pacing(self):
        self.write(host("00:00:05", draws=50) + host("00:00:10"))
        other = self.root / "play.log.err"
        other.write_text(present("00:00:04.999", 500) + present("00:00:09.995", 101) +
                         line("00:00:10.001", "card memory, the system's count: the card's own in use 501 MB of a budget of 999 MB"),
                         encoding="utf-16")
        d = b.analyze([self.log, self.log, other])
        summary = d["summary"]["host"]
        self.assertEqual(summary["windows"], 1)
        self.assertEqual(summary["vram_peak_mb"], 501)
        self.assertEqual(summary["over_100ms"], 1)
        self.assertEqual(summary["worst_present_ms"], 101)
        self.assertEqual(summary["p99_window_median_ms"], 35)

    def test_inclusive_draw_filter_and_missing_pacing(self):
        self.write("".join(host("00:00:%02d" % (5*i), draws=n) for i,n in enumerate((1499,1500,3000,3001),1)))
        d = b.analyze([self.log], min_draws=1500, max_draws=3000)
        self.assertEqual(d["summary"]["host"]["windows"], 2)
        self.assertIsNone(d["summary"]["host"]["over_100ms"])

    def test_fg_and_host_never_average_together(self):
        self.write(fg("00:00:06") + host("00:00:06"))
        d = b.analyze([self.log])
        self.assertEqual(d["summary"]["host"]["rate_mean"], 40)
        self.assertEqual(d["summary"]["fg"]["rate_mean"], 22.5)
        self.assertEqual(d["summary"]["fg"]["pictures_mean"], 45)
        self.assertNotIn("pictures", d["windows"][1] if d["windows"][1]["source"] == "host" else d["windows"][0])

    def test_worker_time_is_not_cpu_and_samples_are_scoped(self):
        self.write(line("00:00:00", "host pipeline workers: started workers=4 while_held=4 logical=8") +
                   line("00:00:10", "pipeline warmup complete=true elapsed_ms=10000 shader_hits=0 shader_misses=25") +
                   line("00:00:10.01", "pipeline warmup counts complete=true elapsed_ms=10000 cached_psos=1 new_psos=45") +
                   line("00:00:10.02", "the makers workers_making_s=38.0") +
                   line("00:00:20", "render phases are built, held queued_at_its_start=7 ms=4000") + host("00:00:25"))
        initial = b.analyze([self.log])["phases"]["warmup"]
        self.assertEqual(initial["worker_occupancy_pct"], 95)
        self.assertIsNone(initial["process_cpu_pct"])
        self.assertEqual(initial["new_psos"], 45)
        samples = self.root / "cpu.csv"
        samples.write_text("timestamp_utc,pid,process_cpu_pct,system_cpu_pct,available_ram_bytes,commit_headroom_bytes\n"
                           "2026-10-01T00:00:05Z,44,72,90,1048576,2097152\n"
                           "2026-10-01T00:00:18Z,44,51,71,0,0\n"
                           "2026-10-01T00:00:23Z,44,42,53,0,0\n", encoding="utf8")
        d = b.analyze([self.log], load=samples)
        self.assertEqual(d["phases"]["warmup"]["process_cpu_pct"], 72)
        self.assertEqual(d["phases"]["warmup"]["commit_min_mib"], 2)
        self.assertEqual(d["phases"]["render_hold"]["process_cpu_pct"], 51)
        self.assertEqual(d["segments"][0]["process_cpu_pct"], 42)
        samples.write_text(samples.read_text().replace("23Z,44,", "23Z,55,"))
        with self.assertRaisesRegex(ValueError, "process IDs"):
            b.analyze([self.log], load=samples)

    def test_existing_sampler_and_estimated_legacy_warmup(self):
        self.write(line("00:00:01", "creations in earlier runs are queued listed=10") +
                   line("00:00:10", "every queued one is made, the title gets its input created_without_blob=5") +
                   host("00:00:20"))
        csv_path = self.root / "cpu.csv"
        csv_path.write_text("utc,total_pct,neo_pct,neo_instances,available_mb,commit_limit_bytes,committed_bytes\n"
                            "2026-10-01T00:00:08Z,93,71,1,104,3145728,1048576\n", encoding="utf8")
        d = b.analyze([self.log], load=csv_path)
        self.assertEqual(d["phases"]["warmup"]["commit_min_mib"], 2)
        self.assertTrue(d["phases"]["warmup"]["estimated"])

    def test_partial_and_unsupported_sensor_fields(self):
        self.routes("partial")
        self.report.with_suffix(".csv").write_text(
            "segment,t_s,vram_mb,budget_mb,temp_c,clock_mhz,power_w,load_pct\n"
            "1,1.0,1200,4000,0,0,0,0\n2,1.0,1400,4000,60,1900,45,90\n", encoding="utf8")
        d = self.analyze()
        self.assertFalse(d["complete"])
        self.assertIsNone(d["segments"][0]["gpu_load_pct"])
        self.assertEqual(d["segments"][1]["gpu_load_pct"], 90)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            b.compare(d, d)

    def test_compare_and_missing_windows(self):
        self.routes()
        d = self.analyze()
        b.compare(d, self.analyze())
        self.assertEqual(d["groups"][0]["delta_pct"], 0)
        d["settings"]["speed_pct"] = 100
        with self.assertRaisesRegex(ValueError, "settings"):
            b.compare(d, self.analyze())
        self.write(host("03:00:05", day=2))
        partial = self.analyze()
        self.assertEqual(partial["segments"][1]["source"], "missing")
        self.assertFalse(partial["complete"])

    def test_upload_counters_are_snapshots_and_never_summed(self):
        def event(t, counts):
            return line(t, "  uploaded buffer copies since startup, " + counts)

        self.write(host("00:00:10") + event("00:00:30", "placed 6, padded 3, fallback 1") +
                   event("00:00:20", "placed 1, padded 1, fallback 1") +
                   event("00:00:05", "placed 0, padded 0, fallback 0") +
                   event("00:00:40", "placed 99, padded 2, fallback 7x"))
        data = b.analyze([self.log, self.log])
        empty, first, last = data["uploads"]
        self.assertIsNone(empty["placed_pct"])
        self.assertEqual(first["placed_pct"], 33.33)
        self.assertEqual((last["total"], last["placed_pct"]), (10, 60.0))
        out = self.root / "uploads"
        b.write_outputs(out, data)
        with (out / "uploads.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([row["total"] for row in rows], ["0", "3", "10"])
        self.assertIn("Uploaded buffer copies", (out / "report.html").read_text(encoding="utf8"))

    def test_streaming_refusals_are_full_log_intervals(self):
        def event(t, budget, room, when):
            noun = "refusal" if budget == 1 else "refusals"
            return line(t, f"streamed memory: {budget} {noun} of 3.5 MB in all for the title's budget "
                        f"and {room} of 0.5 MB for room in the arena {when} "
                        "(in use 2416.2 MB of a 2416.3 MB budget, automatic)")

        self.write(event("00:00:01", 1, 0, "since the start") + host("00:00:10") +
                   event("00:01:01", 150, 30, "in the last 60 s") +
                   event("00:01:02", 0, 1, "in the last 0 s") +
                   line("00:01:03", "streamed memory: 50 refusals of 30 MB in all"))
        data = b.analyze([self.log, self.log])
        first, interval, short = data["streaming"]
        self.assertIsNone(first["seconds"])
        self.assertIsNone(first["refusals_per_second"])
        self.assertIsNone(short["refusals_per_second"])
        self.assertEqual(interval["refusals_per_second"], 3)
        self.assertEqual(interval["budget_refusals"], 150)
        self.assertEqual(interval["arena_refusals"], 30)
        self.assertEqual((interval["used_mib"], interval["pool_mib"]), (2416.2, 2416.3))
        self.assertEqual(data["summary"]["host"]["windows"], 1)
        output = self.root / "stream"
        b.write_outputs(output, data)
        with (output / "streaming.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["refusals_per_second"], "")
        self.assertIn("Streaming memory", (output / "report.html").read_text(encoding="utf8"))

    def test_intervals_use_host_samples_only_and_keep_exact_thresholds(self):
        values = [10000] * 996 + [100000, 100001, 250000, 250001]
        raw = " ".join(map(str, values))
        events = (line("00:00:08", "DXGI Present return intervals us: 12 45") +
                  line("00:00:09", "present intervals us: " + raw) +
                  line("00:00:09", "times between presents over 1000 frames: 99th 10.0, longest 250.0") +
                  host("00:00:10") + fg("00:00:10"))
        self.write(events + host("00:00:20"))
        data = b.analyze([self.log, self.log])
        row, = data["frame_pacing"]
        self.assertEqual((row["windows"], row["selected_windows"], row["frames"]), (1, 2, 1000))
        self.assertEqual((row["over_100ms"], row["over_250ms"]), (3, 1))
        self.assertEqual(row["fps"], round(1e9 / sum(values), 3))
        self.assertEqual(row["low_1_fps"], round(1e7 / sum(values[-10:]), 3))
        self.assertEqual(row["low_01_fps"], round(1e6 / 250001, 3))
        self.assertEqual([row[k] for k in ("p50_ms", "p95_ms", "p99_ms", "worst_ms")], [10, 10, 10, 250.001])
        self.assertTrue(any("coverage is partial" in w for w in data["warnings"]))
        b.write_outputs(self.root / "out", data)
        self.assertTrue((self.root / "out" / "frame_pacing.csv").exists())

    def test_no_inferred_lows_from_short_or_invalid_intervals(self):
        raw = line("00:00:08", "present intervals us: 20000 50000")
        meter = line("00:00:09", "times between presents over 2 frames: 99th 50.0, longest 50.0")
        self.write(raw + meter + host("00:00:10"))
        row, = b.analyze([self.log])["frame_pacing"]
        self.assertEqual(row["frames"], 2)
        self.assertIsNone(row["low_1_fps"])
        self.assertIsNone(row["low_01_fps"])
        for bad in ("50000", "0 50000", "20000 60000", "2.0 50000", "4294967295 50000", "20000 50000 ..."):
            self.write(raw.replace("20000 50000", bad) + meter + host("00:00:10"))
            self.assertEqual(b.analyze([self.log])["frame_pacing"], [], bad)
        for bad in (raw + raw.replace("20000", "30000"), raw.replace("08Z", "03Z"),
                    raw.replace("present intervals", "DXGI Present return intervals")):
            self.write(bad + meter + host("00:00:10"))
            self.assertEqual(b.analyze([self.log])["frame_pacing"], [])

    def test_only_selected_host_batches_contribute_to_frame_percentiles(self):
        def event(t, samples, high, draws):
            return (line(t, "present intervals us: " + samples) +
                    line(t, f"times between presents over 2 frames: 99th {high}, longest {high}") +
                    host(t, draws=draws))
        self.write(event("00:00:05", "250001 300000", "300.0", 100) +
                   event("00:00:10", "10000 20000", "20.0", 5000) +
                   event("00:00:15", "100000 190000", "190.0", 9000))
        good, = b.analyze([self.log], max_draws=7500)["frame_pacing"]
        self.assertEqual((good["frames"], good["worst_ms"], good["selected_windows"]), (2, 20, 1))
        self.write(host("00:00:10") + line("00:00:09", "present intervals us: 9000000"))
        d = b.analyze([self.log])
        self.assertFalse(d["frame_pacing"])
        self.assertTrue(any("No usable raw host intervals" in w for w in d["warnings"]))

    def test_queued_reports_split_late_and_early_per_queue(self):
        header = b.STOOD + ", per frame over 30 frames, by the waits put on their queue ahead of them: "
        item = ("behind waits of several kinds 1.250 ms in 3.0 stretches, of them 0.750 ms in 2.0 "
                "before a submission sent under 1 ms before the list ahead of it ended or after; "
                "2.0 were sent before that, by 1.50 ms on average and 4.00 at most")
        compute = item.replace("several kinds", "several kinds (compute queue)")
        self.write(host("00:00:10") + line("00:00:15", header + "; ".join((item, compute, item))) +
                   line("00:00:16", header + item + "; " + compute[:-2]) +
                   line("00:00:17", header + item.replace("0.750", "1.251")))
        data = b.analyze([self.log, self.log])
        g, c = data["gpu_waits"]
        self.assertEqual((g["queue"], g["ahead"], g["frames"]), ("graphics", "multiple", 30))
        self.assertEqual((g["pending_ms"], g["late_ms"], g["early_ms"]), (2.5, 1.5, 1))
        self.assertEqual((c["queue"], c["early_ms"]), ("compute", 0.5))
        self.assertEqual(data["gpu_gaps"], [])
        folder = self.root / "out"
        b.write_outputs(folder, data)
        self.assertIn("Queued submissions", (folder / "report.html").read_text(encoding="utf8"))
        with (folder / "gpu_waits.csv").open(encoding="utf-8-sig") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 2)

    def test_throughput_by_draw_count_uses_all_intervals_and_excludes_fg(self):
        def batch(t, draws, us):
            return (line(t, f"present intervals us: {us} {us}") +
                    line(t, f"times between presents over 2 frames: 99th {us/1000}, longest {us/1000}") +
                    host(t, fps=1000000/us, draws=draws))
        self.write(batch("00:00:05", 7499, 20000) + batch("00:00:10", 7500, 100000) +
                   batch("00:00:15", 9499, 300000) + fg("00:00:15"))
        data = b.analyze([self.log])
        total, light, busy = data["draw_pacing"]
        self.assertEqual((total["frames"], total["fps"]), (6, 7.143))
        self.assertEqual((light["frames"], light["fps"]), (2, 50))
        self.assertEqual((busy["group"], busy["frames"], busy["fps"]), ("7500-9499 draws", 4, 5))
        self.assertEqual((busy["over_100ms"], busy["over_250ms"]), (2, 2))
        self.assertIn("Host throughput by draw count", b.html_report(data))
        b.write_outputs(self.root / "out", data)
        self.assertTrue((self.root / "out" / "draw_pacing.csv").exists())

    def test_partial_draw_ranges_use_all_summaries_or_omit_the_rate(self):
        first = (line("00:00:05", "present intervals us: 20000 20000") +
                 line("00:00:05", "times between presents over 2 frames: 99th 20, longest 20") +
                 host("00:00:05", 50))
        self.write(first + present("00:00:10", count=4) + host("00:00:10", 10))
        total, group = b.analyze([self.log])["draw_pacing"]
        self.assertEqual((total["frames"], group["fps"]), (6, 13.636))
        self.assertEqual(group["method"], "Rounded window estimates")
        self.assertNotIn("p99_ms", group)
        self.write(first + host("00:00:10", 10))
        self.assertEqual(b.analyze([self.log])["draw_pacing"], [])

    def test_mixed_rendering_is_flagged_without_changing_rates(self):
        context = "upscaler: the title made its FidelityFX context upscaler=DLSS flags=0 max_render=960x544 max_upscale=1920x1080"
        self.write(host("00:00:10") + line("00:00:01", context) + line("00:00:02", context))
        d = b.analyze([self.log])
        self.assertFalse(any("upscaler" in w for w in d["warnings"]))
        self.write(self.log.read_text() + line("00:00:04", "FSR frame generation: on, 1 generated") +
                   line("00:00:03", context.replace("DLSS", "FSR")) +
                   line("00:00:05", "frame generation: off; no generated frames"))
        mixed = b.analyze([self.log])
        self.assertEqual(mixed["summary"], d["summary"])
        self.assertEqual([r["value"] for r in mixed["render_events"]][-2:], ["On", "Off"])
        self.assertTrue(any("Multiple upscaler" in w for w in mixed["warnings"]))
        self.assertTrue(any("Frame generation was enabled" in w for w in mixed["warnings"]))
        b.write_outputs(self.root / "out", mixed)
        self.assertTrue((self.root / "out" / "render_events.csv").exists())

    def test_selected_queues_use_draw_filter_and_frame_weights(self):
        self.write(present("00:00:05") + host("00:00:05", draws=11) + gap("00:00:05.0001", sent=20) +
                   present("00:00:10") + host("00:00:10") + gap("00:00:10.250") +
                   gap("00:00:10.001", queue="compute", sent=3) + fg("00:00:10.0005") +
                   present("00:00:15", count=100) + host("00:00:15") + gap("00:00:15", 100, sent=4) +
                   present("00:00:20") + host("00:00:20", draws=8000) + gap("00:00:20.1", sent=6))
        d = b.analyze([self.log], max_draws=7499)
        self.assertEqual(len(d["gpu_gaps"]), 5)
        self.assertEqual(len(d["queue_windows"]), 3)
        c, g = d["queue_breakdown"]
        self.assertEqual((c["queue"], c["frames"], c["between_lists_ms"]), ("compute", 200, 3.5))
        self.assertEqual((g["reports"], g["frames"], g["between_lists_ms"]), (2, 300, 2.5))
        self.assertEqual(g["pipeline_state"], "pending")
        self.assertFalse(g["wait_logged"])
        out = self.root / "selected"
        b.write_outputs(out, d)
        self.assertIn("2 host windows selected", (out / "report.html").read_text(encoding="utf8"))
        self.assertTrue((out / "queue_breakdown.csv").exists())
        with (out / "queue_windows.csv").open(encoding="utf-8-sig") as f:
            self.assertEqual([int(x["draws"]) for x in csv.DictReader(f)], [3000, 3000, 3000])

    def test_wait_during_zero_pending_window_stays_separate(self):
        def ready(t):
            return host(t).replace("1 being made", "0 being made")
        self.write(line("00:00:04", "a draw or dispatch waited for its pipeline in play ms=456 nth=1") +
                   present("00:00:05", peak=510) + ready("00:00:05") + gap("00:00:05.001") +
                   present("00:00:10") + ready("00:00:10") + gap("00:00:10.001") +
                   present("00:00:15") + host("00:00:15").replace("(1 being made)", "") + gap("00:00:15.001"))
        d = b.analyze([self.log])
        self.assertEqual([(x["pipeline_state"], x["wait_logged"]) for x in d["queue_breakdown"]],
                         [("unknown", False), ("zero pending", False), ("zero pending", True)])
        self.assertEqual(d["queue_windows"][0]["max_wait_ms"], 456)

    def test_queue_match_respects_route_boundaries(self):
        self.routes()
        with self.log.open("a", encoding="utf8") as stream:
            for t in ("03:00:06", "03:00:11", "03:00:16"):
                stream.write(present(t).replace("2026-10-01", "2026-10-02"))
                stream.write(gap(t).replace("2026-10-01", "2026-10-02"))
        d = self.analyze()
        self.assertEqual([r["host_end"] for r in d["queue_windows"]],
                         ["2026-10-02T03:00:06Z", "2026-10-02T03:00:16Z"])

    def test_queue_join_rejects_ambiguous_invalid_and_unmatched_rows(self):
        self.write(present("00:00:05") + host("00:00:05") + gap("00:00:05.0001") + gap("00:00:05.0002") +
                   present("00:00:10") + host("00:00:10") + gap("00:00:10.001", 199) +
                   present("00:00:15") + host("00:00:15") + gap("00:00:15.250001") +
                   present("00:00:20") + host("00:00:20") + gap("00:00:20.01", total=0.1) +
                   host("00:00:25") + gap("00:00:25.001") +
                   present("00:00:30") + host("00:00:30") + present("00:00:30.1") +
                   host("00:00:30.1", draws=2) + gap("00:00:30.2"))
        d = b.analyze([self.log])
        self.assertEqual(len(d["gpu_gaps"]), 7)
        self.assertFalse(d["queue_windows"])
        self.assertFalse(d["queue_breakdown"])

    def test_gpu_gaps_are_parsed_per_queue(self):
        def event(t, queue, frames, between, same, unsent, sent, unknown):
            return (f"2026-10-01T{t}Z  INFO larp_gpu::cardzones: "
                    f"GPU gaps {queue} queue over {frames:.0f} frames (ms/frame): "
                    f"between lists {between:.4f}; same submission {same:.4f}; "
                    f"not yet sent {unsent:.4f}; sent but not begun {sent:.4f}; "
                    f"send time unknown {unknown:.4f}\n")

        self.write(host("00:00:10") +
                   event("00:00:20", "graphics", 250, 2.75, 0.25, 1.4, 1.05, 0.05) +
                   event("00:00:10", "graphics", 200, 1.25, 0.15, 0.6, 0.45, 0.05) +
                   event("00:00:15", "compute", 200, 0.4, 0.05, 0.2, 0.125, 0.025) +
                   event("00:00:22", "graphics", 0, 6.0, 6.0, 0, 0, 0) +
                   line("00:00:25", "GPU gaps graphics queue over 200 frames (ms/frame): between lists 1.0000"))
        data = b.analyze([self.log, self.log])
        first, compute, second = data["gpu_gaps"]
        graphics = data["gpu_gap_summary"]["graphics"]
        self.assertEqual((graphics["frames"], graphics["reports"]), (450, 2))
        self.assertEqual(graphics["median"]["between_lists_ms"], 2.0)
        self.assertAlmostEqual(graphics["mean"]["between_lists_ms"], (200 * 1.25 + 250 * 2.75) / 450)
        self.assertAlmostEqual(graphics["mean"]["not_yet_sent_ms"], (200 * 0.6 + 250 * 1.4) / 450)
        self.assertEqual(data["gpu_gap_summary"]["compute"]["frames"], 200)
        self.assertEqual(first, dict(time="2026-10-01T00:00:10Z", queue="graphics", frames=200,
                                     between_lists_ms=1.25, same_submission_ms=0.15, not_yet_sent_ms=0.6,
                                     sent_but_not_begun_ms=0.45, send_time_unknown_ms=0.05))
        self.assertEqual(compute, dict(time="2026-10-01T00:00:15Z", queue="compute", frames=200,
                                       between_lists_ms=0.4, same_submission_ms=0.05, not_yet_sent_ms=0.2,
                                       sent_but_not_begun_ms=0.125, send_time_unknown_ms=0.025))
        self.assertEqual((second["queue"], second["frames"], second["between_lists_ms"]), ("graphics", 250, 2.75))
        output = self.root / "gaps"
        b.write_outputs(output, data)
        with (output / "gpu_gaps.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([(r["queue"], r["frames"], r["between_lists_ms"]) for r in rows],
                         [("graphics", "200", "1.25"), ("compute", "200", "0.4"), ("graphics", "250", "2.75")])
        report = (output / "report.html").read_text(encoding="utf8")
        self.assertIn("GPU gaps", report)
        self.assertIn("Graphics queue frame-weighted mean (450 frames, ms/frame)", report)
        self.assertIn("Graphics queue median (2 reports, ms/frame) · between lists <strong>2.0000</strong>", report)
        self.assertIn("Compute queue median (1 report, ms/frame) · between lists <strong>0.4000</strong>", report)

    def test_report_export_escaping_and_no_overwrite(self):
        self.routes()
        d = self.analyze()
        d["groups"][0]["route"] = "=<script>"
        output = self.root / "out"
        b.write_outputs(output, d)
        self.assertFalse((output / "streaming.csv").exists())
        self.assertFalse((output / "uploads.csv").exists())
        self.assertFalse((output / "gpu_gaps.csv").exists())
        self.assertEqual(d["gpu_gaps"], [])
        self.assertEqual(d, json.loads((output / "summary.json").read_text(encoding="utf8")))
        report = (output / "report.html").read_text(encoding="utf8")
        self.assertNotIn("<script>", report)
        self.assertNotIn("GPU gaps", report)
        with (output / "groups.csv").open(encoding="utf-8-sig") as f:
            self.assertTrue(next(csv.DictReader(f))["route"].startswith("'="))
        with self.assertRaises(FileExistsError):
            b.write_outputs(output, d)

    def test_build_name_in_timestamped_info_and_single_session_forms(self):
        info = ('2026-12-12T22:25:50.172098Z  INFO larp_gpu::host: '
                'LarpCity (github.com/larpcity/larp): larp build neo-t9-amd build="neo-t9-amd"\n')
        self.write(info + host("00:00:05"))
        self.assertEqual(b.analyze([self.log])["meta"]["build"], "neo-t9-amd")

        self.write("larp build neo-t9-amd\n" + info + host("00:00:05"))
        self.assertEqual(b.analyze([self.log])["meta"]["build"], "neo-t9-amd")

        self.write("larp build neo-t9-amd (61a7212)\n" + info + host("00:00:05"))
        self.assertEqual(b.analyze([self.log])["meta"]["build"], "neo-t9-amd (61a7212)")

        self.write(info + "larp build neo-t8\n" + host("00:00:05"))
        with self.assertRaisesRegex(ValueError, "Multiple builds"):
            b.analyze([self.log])

    def test_split_build_headers_preserve_revision_in_either_order(self):
        err = self.root / "play.log.err"
        err.write_text(line("00:00:01", 'larp build neo-test+1 build="neo-test+1"')
                       + host("00:00:05"), encoding="utf-8")
        self.write("larp build neo-test+1 (abc1234)\nthis larp build differs\n")
        for paths in ([self.log, err], [err, self.log]):
            self.assertEqual(b.analyze(paths)["meta"]["build"], "neo-test+1 (abc1234)")
        err.write_text("larp build neo-test+1 (abc1235)\n" + host("00:00:05"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Multiple builds"):
            b.analyze([err, self.log])

    def test_card_vendor_mismatch_parses_adapter(self):
        self.write("  card         AMD Radeon RX 7900 XTX (DXGI NVIDIA, Windows AMD), 24 GB (24564 MiB), "
                   "Windows gives this program 22000 MiB now, driver 32.0.12033.1030, "
                   "hardware ray tracing unknown, DLSS support unknown\n" + host("00:00:05"))
        self.assertEqual(b.analyze([self.log])["meta"]["adapter"], "AMD Radeon RX 7900 XTX")

    def test_conflicting_logs(self):
        self.write(host("00:00:05") + host("00:00:05", 50))
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            b.analyze([self.log])


if __name__ == "__main__":
    unittest.main()
