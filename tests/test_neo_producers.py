import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import neo_producers as p


def line(sec, text):
    return f"2026-12-14T01:00:{sec}Z  INFO larp_gpu::{text}\n"


def fixture():
    return [
        line("00", "host: times between presents over 63 frames: ok"),
        line("05", "host: times between presents over 70 frames: ok"),
        line("05.1", "framewaits: producer counts over 70 frames slot=0 tid=7 ms=0,16,33,47,56,64,80,96,128 "
                      "draws=1,2,0,1,0,0,0,0,0 executes=0,0,0,0,0,0,0,0,0"),
        line("05.1", "framewaits: producer counts over 70 frames slot=64 tid=0 ms=0,16,33,47,56,64,80,96,128 "
                      "draws=0,0,0,0,0,0,0,0,0 executes=0,0,0,0,0,3,0,0,0"),
        line("05.1", "framewaits: producer totals over 70 frames rows=2 draws=4 executes=3"),
    ]


def cpu(a="7=50", b="7=150"):
    return p.cpu_samples(["utc,threadId_cpuMs\n", f"2026-12-14T01:00:01Z,{a}\n",
                          f"2026-12-14T01:00:04Z,{b}\n", "2026-12-14T01:00:06Z,7=500\n"])


class ProducerTests(unittest.TestCase):
    def test_redirected_logs(self):
        text = "".join(fixture())
        wanted = p.read_reports(fixture())
        self.assertTrue(wanted[0])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.log"
            for encoding, prefix in (("utf-8", b""), ("utf-8-sig", b""),
                                     ("utf-16-le", b"\xff\xfe"), ("utf-16-be", b"\xfe\xff")):
                path.write_bytes(prefix + text.encode(encoding))
                with p.open_log(path) as stream:
                    self.assertEqual(p.read_reports(stream), wanted)

    def test_cpu_intervals(self):
        reports, hosts = p.read_reports(fixture())
        p.attach_cpu(reports, hosts, cpu())
        self.assertEqual(reports[0]["cpu_sample_ms"], 3000)
        a, b = reports[0]["workers"]
        self.assertEqual(a["sampled_cpu_ms"], 100)
        self.assertNotIn("sampled_cpu_ms", b)
        self.assertEqual(b["executes"][5], 3)

    def test_incomplete_or_wrong_report(self):
        f = fixture()
        for bad in (f[:-1], f[:2] + f[3:], f[:3] + f[2:], f[:-1] + [f[-1].replace("draws=4", "draws=5")],
                    [x.replace("slot=64", "slot=65") for x in f], [x.replace("ms=0,16", "ms=0,17") for x in f],
                    [x.replace("05.1Z", "06Z") if "totals" in x else x for x in f]):
            with self.assertRaises(ValueError):
                p.read_reports(bad)

    def test_legacy_and_ambiguous_hosts(self):
        f = fixture()
        self.assertFalse(p.read_reports(f[:2])[0])
        for lines in (f[1:], f + f[2:], [x.replace("host: times between presents over 70", "host: times between presents over 80") for x in f],
                      [x.replace("05.1Z", "05.4Z") for x in f]):
            r, h = p.read_reports(lines)
            p.attach_cpu(r, h, cpu())
            self.assertNotIn("cpu_sample_ms", r[0])

    def test_changed_thread_set_and_counter_reset(self):
        for a, b in [("7=100", "7=10"), ("7=55", "8=60"), ("7=0", "7=4000")]:
            r, h = p.read_reports(fixture())
            p.attach_cpu(r, h, cpu(a, b))
            self.assertNotIn("sampled_cpu_ms", r[0]["workers"][0])
        with self.assertRaises(ValueError):
            cpu("7=2|7=5")


if __name__ == "__main__":
    unittest.main()
