import importlib.util
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "tools" / "neo_pass_report.py"
SPEC = importlib.util.spec_from_file_location("neo_pass_report", TOOL)
report = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(report)


def chunk(window, rows, *, queue=0, frames=1, hz=1000, kinds=None, first=0):
    total = len(rows) if kinds is None else kinds
    line = f"INFO gpu: GPU passes {window} {queue} {frames} {hz} {total} {first}".encode()
    for name, ticks, count, peak in rows:
        raw = name.encode()
        line += f" {ticks} {count} {peak} {len(raw)}:".encode() + raw
    return line + b"\r\n"


class PassReportTests(unittest.TestCase):
    def test_interleaved_chunks_and_queue_isolation(self):
        # Name length is bytes, and neither separators nor spaces end a record.
        name = "layer: μ; detail: 2 3 4 5:   "
        lines = [chunk(3, [(name, 9, 2, 6)], kinds=2),
                 chunk(4, [("dispatch", 11, 1, 11)], queue=1),
                 chunk(3, [("other", 1, 1, 1)], kinds=2, first=1)]
        queues = report.analyze(lines)["queues"]
        self.assertEqual(queues["graphics"]["passes"][0]["pass"], name)
        self.assertEqual(queues["graphics"]["groups_ms_per_frame"], {"layer": 9, "other": 1})
        self.assertEqual(queues["compute"]["ms_per_frame"], 11)

    def test_per_window_clocks_and_weighting_include_absent_passes(self):
        lines = [chunk(0, [("a", 20, 2, 11)], frames=2),
                 chunk(1, [("a", 40, 4, 18)], frames=5, hz=2000),
                 chunk(2, [("b", 42, 2, 26)], frames=3, hz=1000)]
        q = report.analyze(lines)["queues"]["graphics"]
        self.assertEqual((q["selected"], q["frames"]), (3, 10))
        self.assertAlmostEqual(q["ms_per_frame"], 8.2)
        self.assertEqual([r["pass"] for r in q["passes"]], ["b", "a"])
        self.assertEqual(q["passes"][1]["peak_ms"], 11)
        self.assertEqual(q["passes"][1]["ms_per_frame"], 4)
        self.assertEqual(q["passes"][1]["stretches_per_frame"], 0.6)

    def test_adjacent_records_use_the_length_prefix(self):
        data = b"GPU passes 0 0 1 1000 2 0 3 1 3 3:a 12 1 2 1:x"
        rows = report.analyze([data])["queues"]["graphics"]["passes"]
        self.assertEqual([r["pass"] for r in rows], ["a 1", "x"])

    def test_filters_apply_to_each_queue_and_report_skips(self):
        rows = [("a", 20, 1, 20), ("b", 10, 2, 8)]
        lines = [chunk(0, rows), chunk(1, rows, frames=2), chunk(2, rows[:1], queue=1)]
        data = report.analyze(lines, 2, 30)["queues"]
        self.assertEqual(data["graphics"]["selected"], 1)
        self.assertEqual(data["compute"]["selected"], 0)
        self.assertIsNone(data["compute"]["ms_per_frame"])
        with self.assertRaisesRegex(ValueError, "no windows"):
            report.analyze(lines, 3)
        for bad in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                report.analyze(lines, min_ms=bad)

    def test_index_by_program_and_multiple_stages_count_time_once(self):
        first, second = "a" * 16, "b" * 16
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "index.csv"
            file.write_text(f"program,variant\n{first},x\n{first},y\n", encoding="utf-8-sig")
            index = report.read_index(file)
            self.assertEqual(index, {first})
            file.write_text("program\nbroken\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                report.read_index(file)
        lines = [chunk(0, [(f"draws: mesh {first} + pixel {second}", 5, 1, 5)])]
        q = report.analyze(lines, index=index)["queues"]["graphics"]
        self.assertEqual(q["groups_ms_per_frame"], {"mesh+pixel": 5})
        self.assertEqual(q["passes"][0]["programs"], [first, second])
        self.assertEqual(q["passes"][0]["missing_programs"], [second])

    def test_compare_uses_the_minimum_across_separate_captures(self):
        a, b, c = (str(i).zfill(16) for i in (1, 2, 3))
        first = report.analyze([
            chunk(1, [(f"pixel {a} + pixel {a}", 100, 1, 100),
                      (f"mesh {a} + pixel {b}", 6, 1, 6), (f"compute {c}", 30, 1, 30)]),
            chunk(2, [(f"compute {c}", 10, 1, 10)], queue=1)], index={a})
        second = report.analyze([
            chunk(1, [(f"pixel {a}", 4, 1, 4), (f"pixel {b}", 8, 1, 8),
                      (f"other: pixel {b}", 6, 1, 6), (f"pixel {c}", 40, 1, 40)], frames=2)], index={a})
        result = report.compare([first, second])
        self.assertEqual(list(result["queues"]), ["graphics"])
        self.assertIn("compute", result["warnings"][0])
        queue = result["queues"]["graphics"]
        self.assertEqual(queue["frames"], [1, 2])
        rows = queue["programs"]
        self.assertEqual([row["program"] for row in rows], [b, a])
        self.assertEqual([row["minimum_ms_per_frame"] for row in rows], [6, 2])
        self.assertEqual([row["associated_ms_per_frame"] for row in rows], [[6, 7], [100, 2]])
        self.assertEqual([row["missing_from_index"] for row in rows], [True, False])

    def test_stretch_mean_weights_actual_counts_across_clocks_and_passes(self):
        key = "1234567890abcdef"
        name = f"compute {key}"
        a = report.analyze([
            chunk(1, [(name, 24, 3, 12), (f"other [{name}]", 4, 2, 3)], frames=3, hz=2000),
            chunk(2, [(name, 6, 1, 6)], frames=5, hz=1000)])
        b = report.analyze([chunk(3, [(f"{name} + {name}", 0, 2, 0)], frames=4)])
        first = a["queues"]["graphics"]["passes"][0]
        self.assertEqual(first["stretches"], 4)
        self.assertEqual(first["mean_ms_per_stretch"], 4.5)
        row, = report.compare([a, b])["queues"]["graphics"]["programs"]
        self.assertEqual(row["stretches_per_frame"], [6 / 8, 2 / 4])
        self.assertEqual(row["mean_ms_per_stretch"], [20 / 6, 0])
        self.assertEqual(row["peak_ms"], [6, 0])

    def test_compare_never_combines_queues_or_unselected_captures(self):
        record = [("compute 0000000000000001", 25, 1, 25)]
        one = report.analyze([chunk(1, record)])
        other = report.analyze([chunk(1, record, queue=1)])
        for captures in ([one], [one, other]):
            with self.assertRaises(ValueError):
                report.compare(captures)
        self.assertEqual(report.compare([other, other])["queues"]["compute"]["frames"], [1, 1])

    def test_incomplete_corrupt_and_repeated_records_fail(self):
        row = [("test", 3, 1, 3)]
        good = chunk(0, row)
        start = chunk(0, row, kinds=2)
        for invalid in ([b"ordinary message"], [b"GPU passes 0"], [start], [good, good],
                        [chunk(0, row, frames=0)], [chunk(0, row, hz=0)], [chunk(0, row, queue=2)],
                        [chunk(0, row, first=1)], [chunk(0, row * 2, kinds=1)], [good[:-3]],
                        [start, chunk(0, row, first=1, kinds=2, hz=2000)],
                        [chunk(0, [("bad", 1, 1, 2)])], [chunk(0, [("bad", 4, 1, 3)])],
                        [chunk(0, [("bad", 0, 0, 0)])], [good.replace(b"4:test", b"4:te\xfft")]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                report.analyze(invalid)

    def test_dropped_mark_warning_is_distinct_from_a_truncated_log(self):
        data = report.analyze([chunk(7, [("x", 0, 1, 0)]),
                               b"graphics, 0.0 marks not taken (list full);",
                               b"graphics, 2.5 marks not taken (list full);"])
        self.assertEqual(len(data["warnings"]), 1)
        self.assertTrue(data["warnings"][0].startswith("1 log"))


if __name__ == "__main__":
    unittest.main()
