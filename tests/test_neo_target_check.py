import contextlib
import importlib.util
import io
import json
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

TOOL = Path(__file__).resolve().parents[1] / "tools" / "neo_target_check.py"
SPEC = importlib.util.spec_from_file_location("neo_target_check", TOOL)
check = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check)


def png(width, height, pixels, *, color=2, filt=0, interlace=0):
    n = 3 if color == 2 else 4
    raw = bytearray()
    prev = bytes(width * n)
    for y in range(height):
        row = bytes(c for p in pixels[y * width:(y + 1) * width] for c in (p if n == 3 else (*p, 255)))
        if filt == 1:
            row = bytes((row[i] - (row[i - n] if i >= n else 0)) & 255 for i in range(len(row)))
        elif filt == 2:
            row = bytes((row[i] - prev[i]) & 255 for i in range(len(row)))
        raw += bytes([filt]) + row
        prev = bytes(c for p in pixels[y * width:(y + 1) * width] for c in (p if n == 3 else (*p, 255)))

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
    header = struct.pack(">IIBBBBB", width, height, 8, color, 0, 0, interlace)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(bytes(raw))) + chunk(b"IEND", b""))


def put(folder, frame, index, pixels, width=64, height=64, fmt=27, resource="0x1000", full=None):
    full = full or (width * 2, height * 2)
    name = f"frame-{frame}-{index:02}-{resource}-{full[0]}x{full[1]}-f{fmt}.png"
    (Path(folder) / name).write_bytes(png(width, height, pixels))


def gradient(width=64, height=64):
    return [(x * 4 % 256, y * 4 % 256, 128) for y in range(height) for x in range(width)]


def noise(count, seed=1):
    out = []
    for _ in range(count):
        seed = (seed * 1103515245 + 12345) & 0x7fffffff
        out.append((seed >> 4 & 255, seed >> 12 & 255, seed >> 20 & 255))
    return out


def kinds(result, index=0):
    return [f["kind"] for f in result["targets"][index]["flags"]]


class TargetCheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def sub(self, name):
        path = self.dir / name
        path.mkdir()
        return path

    def test_presented_mode_uses_only_neo_frames(self):
        a, b = self.sub("a"), self.sub("b")
        for folder in (a, b):
            (folder / "frame-3.png").write_bytes(png(8, 8, gradient(8, 8)))
            put(folder, 3, 0, gradient())
        (a / "frame-4.png").write_bytes(png(8, 8, [(0, 0, 0)] * 64))
        (b / "frame-4.png").write_bytes(png(8, 8, [(255, 0, 255)] * 64))
        # The final RGB image has no float-marker semantics.
        result = check.check(b, 4, presented=True)
        self.assertEqual(result["counts"]["error"], 0)
        self.assertEqual(result["targets"][0]["width"], 8)
        self.assertEqual(check.check(a, None)["targets"][0]["resource"], "0x1000")
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["check", str(a), "--compare", str(b), "--presented", "--json"]), \
                contextlib.redirect_stdout(out):
            check.main()
        result = json.loads(out.getvalue())
        self.assertEqual([t["status"] for t in result["targets"]], ["same", "differs"])
        self.assertEqual(result["first_divergence"], {"frame": 4, "index": 0})

    def test_presented_dimension_difference_is_a_finding(self):
        a, b = self.sub("a"), self.sub("b")
        for folder, w in ((a, 8), (b, 4)):
            (folder / "frame-1.png").write_bytes(png(w, 8, gradient(w, 8)))
        result = check.compare(a, b, 1, 40, 64, presented=True)
        self.assertEqual(result["targets"][0]["status"], "mismatch")
        self.assertIn("8x8 against 4x8", result["findings"][0])

    def test_ambiguous_target_is_reported(self):
        for resource in ("0x2000", "0x8000"):
            put(self.dir, 3, 1, gradient(), resource=resource)
        with self.assertRaisesRegex(ValueError, "ambiguous frame 3 target 1"):
            check.find_targets(self.dir)

    def test_wrong_header_size_and_excess_pixels(self):
        image = png(8, 8, gradient(8, 8))
        for body in (image[16:28], struct.pack(">II", 2, 2) + image[24:29]):
            header = b"IHDR" + body
            with self.assertRaises(ValueError):
                check.read_png(image[:8] + struct.pack(">I", len(body)) + header
                               + struct.pack(">I", zlib.crc32(header)) + image[33:])

    def test_png_reader_handles_filters_and_alpha(self):
        pixels = gradient(8, 8)
        for filt in (0, 1, 2):
            self.assertEqual(check.read_png(png(8, 8, pixels, filt=filt))[2], bytes(c for p in pixels for c in p))
        self.assertEqual(check.read_png(png(8, 8, pixels, color=6))[2], bytes(c for p in pixels for c in p))

    def test_gradient_is_not_flagged(self):
        put(self.dir, 5, 0, gradient())
        result = check.check(self.dir, None)
        self.assertEqual(result["targets"][0]["flags"], [])
        self.assertEqual(result["counts"], {"error": 0, "warn": 0, "info": 0})

    def test_solid_and_black_are_info(self):
        put(self.dir, 5, 0, [(200, 100, 50)] * 1024, 32, 32)
        put(self.dir, 5, 1, [(0, 0, 0)] * 1024, 32, 32, fmt=2)
        result = check.check(self.dir, None)
        self.assertEqual(result["targets"][0]["flags"][0]["severity"], "info")
        self.assertEqual(result["targets"][0]["solid"], "c86432")
        self.assertEqual(kinds(result, 1), ["black"])
        self.assertEqual(result["counts"]["error"], 0)

    def test_nan_marker_is_an_error_only_in_float_formats(self):
        pixels = gradient()
        pixels[100:110] = [(255, 0, 255)] * 10
        put(self.dir, 5, 0, pixels, fmt=2)
        put(self.dir, 5, 1, pixels, fmt=27)
        pixels = gradient()
        pixels[7] = (0, 255, 255)
        put(self.dir, 5, 2, pixels, fmt=41)
        result = check.check(self.dir, None)
        self.assertEqual(kinds(result, 0), ["nan"])
        self.assertEqual(result["targets"][0]["flags"][0]["severity"], "error")
        self.assertEqual(result["targets"][0]["nan_pixels"], 10)
        self.assertEqual(kinds(result, 1), [])
        self.assertEqual(kinds(result, 2), ["inf"])

    def test_16_bit_depth_far_plane_is_not_a_nan(self):
        # A D16 depth cleared to 1 is 0xFFFF, which capture.rs decodes as a NaN
        # half (R16_TYPELESS, format 53) and saves magenta; R16_FLOAT (54) is a
        # real float.
        pixels = gradient()
        pixels[0:40] = [(255, 0, 255)] * 40
        put(self.dir, 5, 0, pixels, fmt=53)
        put(self.dir, 5, 1, pixels, fmt=54)
        result = check.check(self.dir, None)
        self.assertEqual(kinds(result, 0), [])
        self.assertNotIn("nan_pixels", result["targets"][0])
        self.assertEqual(kinds(result, 1), ["nan"])

    def test_blocky_garbage_is_flagged(self):
        pixels = [(100, 100, 100)] * (64 * 64)
        random = noise(64 * 64)
        for y in range(64):
            for x in range(32, 64):
                pixels[y * 64 + x] = random[y * 64 + x]
        put(self.dir, 5, 0, pixels)
        result = check.check(self.dir, None)
        self.assertEqual(kinds(result), ["blocky"])
        self.assertEqual(result["targets"][0]["blocks"]["count"], 64)
        self.assertEqual(result["targets"][0]["blocks"]["noisy_share"], 0.5)

    def test_ops_line_naming_the_target_labels_it(self):
        put(self.dir, 5, 0, gradient(), resource="0xabc123")
        (self.dir / "frame-5-ops.txt").write_text(
            "1 list 0x1 draw\n2 list 0x1 clear colour of 0xabc123 128x128 f27 to [0.0], 0 rectangles\n")
        label = check.check(self.dir, None)["targets"][0]["label"]
        self.assertEqual(label["ops_lines"], 1)
        self.assertIn("clear colour", label["first_op"])

    def test_frame_selection(self):
        put(self.dir, 5, 0, gradient())
        put(self.dir, 6, 0, [(1, 2, 3)] * 4096)
        self.assertEqual(len(check.check(self.dir, 6)["targets"]), 1)
        with self.assertRaises(ValueError):
            check.check(self.dir, 7)

    def test_compare_finds_first_difference_and_ignores_identical(self):
        a, b = self.sub("a"), self.sub("b")
        base = gradient()
        put(a, 5, 0, base)
        put(b, 5, 0, base)
        put(a, 5, 1, base)
        put(b, 5, 1, [((r + 1) % 256, g, bl) for r, g, bl in [(min(r, 254), g, bl) for r, g, bl in base]])
        put(a, 5, 2, base)
        put(b, 5, 2, [(min(r + 100, 255), g, bl) for r, g, bl in base])
        result = check.compare(a, b, None, 40.0, 64)
        self.assertEqual(result["first_divergence"], {"frame": 5, "index": 2})
        self.assertEqual(result["targets"][0]["max_diff"], 0)
        self.assertIsNone(result["targets"][0]["psnr"])
        self.assertEqual(result["targets"][0]["status"], "same")
        self.assertEqual(result["targets"][1]["status"], "close")
        self.assertEqual(result["targets"][1]["max_diff"], 1)
        self.assertGreater(result["targets"][1]["psnr"], 40)
        self.assertEqual(result["targets"][2]["status"], "differs")

    def test_compare_exact_numbers(self):
        a, b = self.sub("a"), self.sub("b")
        put(a, 1, 0, [(10, 10, 10)] * 4096)
        put(b, 1, 0, [(14, 10, 10)] * 4096)
        row = check.compare(a, b, None, 0.0, 255)["targets"][0]
        self.assertEqual(row["max_diff"], 4)
        self.assertAlmostEqual(row["mean_diff"], 4 / 3)
        self.assertAlmostEqual(row["psnr"], 10 * __import__("math").log10(255 * 255 / (16 / 3)))

    def test_compare_mismatched_target_lists_is_a_finding(self):
        a, b = self.sub("a"), self.sub("b")
        put(a, 5, 0, gradient(), fmt=27)
        put(b, 5, 0, gradient(), fmt=2)
        put(a, 5, 1, gradient())
        put(b, 5, 2, gradient())
        put(a, 6, 0, gradient())
        result = check.compare(a, b, None, 40.0, 64)
        self.assertEqual([t["status"] for t in result["targets"]],
                         ["mismatch", "only in the first capture", "only in the second capture"])
        self.assertEqual(len(result["findings"]), 4)
        self.assertIsNone(result["first_divergence"])

    def test_malformed_png_is_a_clean_error(self):
        put(self.dir, 5, 0, gradient())
        path = next(self.dir.glob("*.png"))
        path.write_bytes(path.read_bytes()[:40])
        err = io.StringIO()
        with mock.patch.object(sys, "argv", ["neo_target_check.py", str(self.dir)]), \
                contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as caught:
            check.main()
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("truncated PNG chunk", err.getvalue())
        self.assertNotIn("Traceback", err.getvalue())

    def test_interlaced_and_16_bit_pngs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unsupported PNG"):
            check.read_png(png(8, 8, gradient(8, 8), interlace=1))
        with self.assertRaisesRegex(ValueError, "not a PNG"):
            check.read_png(b"GIF89a" + bytes(40))

    def test_json_lists_every_target(self):
        put(self.dir, 5, 0, gradient())
        put(self.dir, 5, 1, [(0, 0, 0)] * 4096)
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["neo_target_check.py", str(self.dir), "--json"]), \
                contextlib.redirect_stdout(out):
            check.main()
        self.assertEqual([t["index"] for t in json.loads(out.getvalue())["targets"]], [0, 1])

    def test_sequence_flicker(self):
        levels = [100, 102, 180, 106, 108, 110]
        indices = [0, 2, 1, 0, 3, 0]
        for offset, (level, index) in enumerate(zip(levels, indices)):
            put(self.dir, 10 + offset, index, [(level, level, level)] * 256, 16, 16, fmt=27, resource="0x1000")
        result = check.sequence(self.dir)
        self.assertEqual(len(result["groups"]), 1)
        group = result["groups"][0]
        self.assertEqual(group["frames"], [10, 11, 12, 13, 14, 15])
        self.assertEqual(group["indices"], indices)
        self.assertEqual(group["median_diff"], 2.0)
        self.assertEqual([f["kind"] for f in group["flags"]], ["flicker"])
        self.assertEqual(group["flags"][0]["severity"], "warn")
        self.assertEqual(group["steps"][1]["mean_diff"], 78.0)
        self.assertLess(group["steps"][1]["psnr"], 30.0)
        self.assertEqual(result["counts"], {"error": 0, "warn": 1, "info": 0})

    def test_sequence_nan_flicker_only_in_float_formats(self):
        base = gradient(16, 16)
        with_nan = list(base)
        with_nan[0:6] = [(255, 0, 255)] * 6
        with_inf = list(base)
        with_inf[3] = (0, 255, 255)
        for k, frame in enumerate(range(10, 14)):
            put(self.dir, frame, 0, with_nan if frame == 12 else base, 16, 16, fmt=2, resource="0x1000")
            put(self.dir, frame, 1, with_inf if frame == 11 else base, 16, 16, fmt=41, resource="0x2000")
            put(self.dir, frame, 2, with_nan if frame == 12 else base, 16, 16, fmt=27, resource="0x3000")
            put(self.dir, frame, 3, with_nan if frame == 12 else base, 16, 16, fmt=53, resource="0x4000")
            always_nan = [(r + k * 4, g, b) for r, g, b in base]
            always_nan[0:6] = [(255, 0, 255)] * 6
            put(self.dir, frame, 4, always_nan, 16, 16, fmt=2, resource="0x5000")
        result = check.sequence(self.dir)
        by_res = {g["resource"]: g for g in result["groups"]}
        self.assertEqual([f["kind"] for f in by_res["0x1000"]["flags"]], ["nan-flicker"])
        self.assertEqual(by_res["0x1000"]["flags"][0]["severity"], "error")
        self.assertEqual(by_res["0x1000"]["nan_frames"], [12])
        self.assertEqual([f["kind"] for f in by_res["0x2000"]["flags"]], ["nan-flicker"])
        self.assertEqual(by_res["0x2000"]["inf_frames"], [11])
        self.assertEqual(by_res["0x3000"]["flags"], [])
        self.assertEqual(by_res["0x4000"]["flags"], [])
        self.assertEqual(by_res["0x5000"]["flags"], [])
        self.assertEqual(result["counts"], {"error": 2, "warn": 0, "info": 0})

    def test_sequence_static_and_smooth(self):
        base = gradient(16, 16)
        for k, frame in enumerate(range(10, 14)):
            put(self.dir, frame, 0, base, 16, 16, fmt=27, resource="0x1000")
            put(self.dir, frame, 1, [(100 + k * 3, 100, 100)] * 256, 16, 16, fmt=27, resource="0x2000")
            put(self.dir, frame, 2, [(20 + k * 20, 20 + k * 20, 20 + k * 20)] * 256, 16, 16, fmt=27, resource="0x3000")
        result = check.sequence(self.dir)
        by_res = {g["resource"]: g for g in result["groups"]}
        self.assertEqual([f["kind"] for f in by_res["0x1000"]["flags"]], ["static"])
        self.assertEqual(by_res["0x1000"]["flags"][0]["severity"], "info")
        self.assertTrue(all(s["psnr"] is None and s["mean_diff"] == 0.0 for s in by_res["0x1000"]["steps"]))
        self.assertEqual(by_res["0x2000"]["flags"], [])
        self.assertEqual(by_res["0x3000"]["flags"], [])
        self.assertEqual(result["counts"], {"error": 0, "warn": 0, "info": 1})

    def test_sequence_missing_frame_and_short_groups(self):
        base = gradient(16, 16)
        for frame, index in ((10, 0), (11, 2), (12, 1), (13, 0)):
            put(self.dir, frame, index, base, 16, 16, fmt=27, resource="0x1000")
        for frame in (11, 12, 13):
            put(self.dir, frame, 3, base, 16, 16, fmt=27, resource="0x2000")
        for frame in (10, 11, 13):
            put(self.dir, frame, 4, base, 16, 16, fmt=27, resource="0x3000")
        for frame in (10, 11):
            put(self.dir, frame, 5, base, 16, 16, fmt=27, resource="0x4000")
        result = check.sequence(self.dir)
        self.assertEqual([g["resource"] for g in result["groups"]], ["0x1000", "0x2000"])
        self.assertEqual(result["groups"][0]["frames"], [10, 11, 12, 13])
        self.assertEqual(result["groups"][0]["indices"], [0, 2, 1, 0])
        self.assertEqual(result["groups"][1]["frames"], [11, 12, 13])
        self.assertEqual(len(result["groups"][1]["steps"]), 2)

        self.assertEqual(result["skipped_targets"], 5)

    def test_sequence_reports_short_flashes_and_alternating_presented_frames(self):
        for levels, returns in [([0, 255, 0], [1]), ([0, 0, 255, 0, 0], [2]),
                                ([0, 255, 0, 255], [1, 2]), ([0, 110, 220], []),
                                ([50, 57, 50], []), ([50, 200, 200], [])]:
            with self.subTest(levels=levels):
                folder = self.sub("-".join(map(str, levels)))
                for i, level in enumerate(levels):
                    (folder / f"frame-{i}.png").write_bytes(png(4, 4, [(level,) * 3] * 16))
                group, = check.sequence(folder, presented=True)["groups"]
                self.assertEqual(group["return_frames"], returns)
                self.assertEqual([f["kind"] for f in group["flags"]], ["flicker"] if returns else [])

    def test_sequence_duplicate_resource_at_distinct_indices_is_ambiguous(self):
        for i in range(3):
            put(self.dir, i, 1, gradient(4, 4), 4, 4)
        put(self.dir, 1, 2, [(255, 255, 255)] * 16, 4, 4)
        with self.assertRaisesRegex(ValueError, "ambiguous frame 1 resource 0x1000"):
            check.sequence(self.dir)

    def test_sequence_requires_a_run_and_equal_png_sizes(self):
        for i in (1, 2, 4):
            (self.dir / f"frame-{i}.png").write_bytes(png(4, 4, gradient(4, 4)))
        with self.assertRaisesRegex(ValueError, "3 consecutive frames"):
            check.sequence(self.dir, presented=True)
        (self.dir / "frame-3.png").write_bytes(png(8, 4, gradient(8, 4)))
        with self.assertRaisesRegex(ValueError, "PNG size 8x4 differs"):
            check.sequence(self.dir, presented=True)

    def test_sequence_tiny_colour_targets_require_all_marker_pixels(self):
        for frame, count in enumerate([0, 1, 2]):
            pixels = [(255, 0, 255)] * count + [(0, 0, 0)] * (2 - count)
            put(self.dir, frame, 0, pixels, 2, 1, fmt=2)
        self.assertNotIn("nan", kinds(check.check(self.dir, 1)))
        self.assertEqual(check.sequence(self.dir)["groups"][0]["nan_frames"], [2])

    def test_sequence_cli_json_text_and_errors(self):
        base = gradient(16, 16)
        for k, frame in enumerate(range(10, 14)):
            put(self.dir, frame, 0, base, 16, 16, fmt=27, resource="0x1000")
            put(self.dir, frame, 1, [(100 + k * 3, 100, 100)] * 256, 16, 16, fmt=27, resource="0x2000")
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["neo_target_check.py", str(self.dir), "--sequence", "--json"]), \
                contextlib.redirect_stdout(out):
            check.main()
        data = json.loads(out.getvalue())
        self.assertEqual(data["counts"], {"error": 0, "warn": 0, "info": 1})
        self.assertEqual([g["resource"] for g in data["groups"]], ["0x1000", "0x2000"])
        first = data["groups"][0]
        self.assertEqual((first["width"], first["height"], first["format"]), (32, 32, 27))
        self.assertEqual(first["png_size"], [16, 16])
        self.assertEqual(first["frames"], [10, 11, 12, 13])
        self.assertEqual([s["frames"] for s in first["steps"]], [[10, 11], [11, 12], [12, 13]])

        text = io.StringIO()
        with mock.patch.object(sys, "argv", ["neo_target_check.py", str(self.dir), "--sequence"]), \
                contextlib.redirect_stdout(text):
            check.main()
        rendered = text.getvalue()
        self.assertIn("2 groups", rendered)
        self.assertIn("0x1000 32x32 f27 (png 16x16) frames 10-13", rendered)
        self.assertIn("static:", rendered)
        self.assertIn("10->11: mean=0.00 psnr=inf", rendered)
        self.assertNotIn("0x2000", rendered)

        all_text = io.StringIO()
        with mock.patch.object(sys, "argv", ["neo_target_check.py", str(self.dir), "--sequence", "--all"]), \
                contextlib.redirect_stdout(all_text):
            check.main()
        self.assertIn("ok     0x2000", all_text.getvalue())

        empty = self.sub("empty")
        err = io.StringIO()
        with mock.patch.object(sys, "argv", ["neo_target_check.py", str(empty), "--sequence"]), \
                contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as caught:
            check.main()
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("no target dumps found", err.getvalue())


if __name__ == "__main__":
    unittest.main()
