"""A Windows PowerShell redirect must not change what the reports find."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"


class NeoLogEncodingTests(unittest.TestCase):
    def test_redirected_log_matches_utf8(self):
        name = "layer: μ  "
        text = (
            "larp build neo-test (abc123)\r\n"
            "2026-12-09T03:39:34.9Z  INFO gpu: 29.1 fps, 34.4 ms/frame (8.3 ms preparing: "
            "copies 0.1 ms 0.2 MB; 0.0 ms on the GPU; 0.1 ms copying back 0.0 MB), 8700 draws/frame\r\n"
            f"INFO gpu: GPU passes 3 0 20 1000 1 0 120 6 32 {len(name.encode('utf-8'))}:{name}\r\n"
            "larp: unhandled exception 0xC0000005\r\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "play.log"
            for tool, status in (("neo_diagnose", 1), ("neo_perf_report", 0), ("neo_pass_report", 0)):
                expected = None
                for encoding in ("utf-8", "utf-8-sig", "utf-16-le", "utf-16-be"):
                    with self.subTest(tool=tool, encoding=encoding):
                        prefix = "\ufeff" if encoding.startswith("utf-16") else ""
                        log.write_bytes((prefix + text).encode(encoding))
                        proc = subprocess.run(
                            [sys.executable, "-I", "-B", str(TOOLS / f"{tool}.py"), str(log), "--json"],
                            capture_output=True,
                        )
                        self.assertEqual(proc.returncode, status, proc.stderr)
                        result = json.loads(proc.stdout)
                        if encoding == "utf-8":
                            expected = result
                            if tool == "neo_diagnose":
                                self.assertEqual(result["findings"][0]["code"], "TITLE_EXCEPTION")
                            elif tool == "neo_perf_report":
                                self.assertEqual(result[0]["windows"], 1)
                            else:
                                self.assertEqual(result["queues"]["graphics"]["passes"][0]["pass"], name)
                        else:
                            self.assertEqual(result, expected)


if __name__ == "__main__":
    unittest.main()
