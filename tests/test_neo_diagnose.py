import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from neo_diagnose import analyze, render_text


class NeoDiagnoseTests(unittest.TestCase):
    def test_missing_sdl3_reports_exact_path_and_error(self):
        log = (
            "larp build neo-t1 (abc123)\n"
            'host pads: from XInput, which sees no DualShock 4 or DualSense '
            'why="SDL3.dll not loaded from '
            r'C:\LarpNeo\bin\SDL3.dll (os error 126; LARP_SDL_PATH names its folder)'
            '"\n'
        )
        report = analyze(log, path_exists=lambda _: False)
        finding = report["findings"][0]
        self.assertEqual(report["build"], "neo-t1 (abc123)")
        self.assertEqual(finding["code"], "SDL3_DLL_MISSING")
        self.assertEqual(finding["path"], r"C:\LarpNeo\bin\SDL3.dll")
        self.assertEqual(finding["win32_error"], 126)

    def test_existing_sdl3_distinguishes_dependency_failure(self):
        log = r"SDL3.dll not loaded from D:\Neo\bin\SDL3.dll (os error 126; loader)" + "\n"
        report = analyze(log, path_exists=lambda _: True)
        self.assertEqual(report["findings"][0]["code"], "SDL3_DEPENDENCY_LOAD_FAILED")
        self.assertIn("dependent runtime DLLs", report["findings"][0]["message"])

    def test_xinput_fallback_without_sdl_detail_is_warning(self):
        log = "host pads: from XInput, which sees no DualShock 4 or DualSense\n"
        report = analyze(log, path_exists=lambda _: False)
        self.assertEqual(report["findings"][0]["code"], "DUALSENSE_FALLBACK")
        self.assertEqual(report["findings"][0]["severity"], "warning")

    def test_crash_and_suspend_timeout_are_reported(self):
        log = (
            "larp: first-chance exception 0x80000003 at image+0x100\n"
            "larp: unhandled exception 0x80000003 at image+0x100\n"
            "did not finish suspending in time\n"
        )
        report = analyze(log)
        self.assertEqual(len([x for x in report["findings"] if x["code"] == "TITLE_EXCEPTION"]), 1)
        self.assertTrue(any(x["code"] == "SUSPEND_TIMEOUT" for x in report["findings"]))

    def test_unknown_log_does_not_claim_success(self):
        report = analyze("ordinary startup text\n")
        self.assertEqual(report["findings"], [])
        self.assertIn("does not prove", render_text(report))

    def test_incomplete_header_does_not_consume_the_next_line(self):
        self.assertEqual(analyze("larp build \nthis larp build changed\n"
                                 "larp build dev (unknown)\n")["build"], "dev (unknown)")

    def test_build_name_excludes_structured_build_field(self):
        log = (
            '2026-12-12T22:25:50.172098Z  INFO larp_gpu::host: '
            'LarpCity (github.com/larpcity/larp): larp build neo-t9-amd build="neo-t9-amd"\n'
        )
        report = analyze(log)
        self.assertEqual(report["build"], "neo-t9-amd")

    def test_cli_json_and_exit_code(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "play.log"
            log.write_text("larp: unhandled exception 0xC0000005\n", encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "neo_diagnose.py"), str(log), "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(proc.returncode, 1)
        parsed = json.loads(proc.stdout)
        self.assertEqual(parsed["findings"][0]["code"], "TITLE_EXCEPTION")

    def test_device_removal_dred_evidence_is_local_to_the_run(self):
        for prefix, state in (("", "unknown"),
                              ("device-removed data asked (LARP_D3D12_DRED) but this D3D12 gave no settings for it\n",
                               "unavailable")):
            log = ("larp build old\ndevice-removed data on (LARP_D3D12_DRED)\nlarp build new\n"
                   + prefix + "host GPU device removed at the relay fence\n"
                   "host pipeline: refused \x1b[2merror\x1b[0m=0x887A0005\n"
                   "larp build next\nhost pipeline: refused error=0x887A0005\n")
            finding = analyze(log)["findings"][0]
            self.assertEqual(finding["dred_status"], state)
            self.assertIsNone(finding["dred_enabled"])
            self.assertEqual(finding["secondary_pipeline_refusals"], 1)

    def test_device_removal_reports_code_counts_and_dred_off(self):
        log = (
            "host GPU device removed after 5 submissions sent ahead of 81 lists; "
            "no breadcrumbs: device-removed data is off; "
            "device removed: The GPU will not respond to more commands, most likely "
            "because of an invalid command passed by the calling application. (0x887A0006)\n"
        )
        report = analyze(log)
        self.assertEqual(len(report["findings"]), 1)
        finding = report["findings"][0]
        self.assertEqual(finding["severity"], "error")
        self.assertEqual(finding["code"], "GPU_DEVICE_REMOVED")
        self.assertEqual(finding["reason_code"], "0x887a0006")
        self.assertIn("hung", finding["reason"].lower())
        self.assertEqual(finding["submissions"], 5)
        self.assertEqual(finding["lists"], 81)
        self.assertFalse(finding["dred_enabled"])
        self.assertEqual(finding["secondary_pipeline_refusals"], 0)
        self.assertIn("LARP_D3D12_DRED=1", finding["message"])
        rendered = render_text(report)
        self.assertIn("[ERROR] GPU_DEVICE_REMOVED:", rendered)
        self.assertIn("  Reason: 0x887a0006", rendered)
        self.assertIn("  In flight: 5 submissions, 81 lists", rendered)
        self.assertIn("  DRED: off", rendered)

    def test_device_removal_folds_secondary_pipeline_refusals(self):
        log = (
            "host pipeline: refused error=0x887A0005 shaders=before\n"
            "host GPU device removed after 5 submissions sent ahead of 81 lists; "
            "no breadcrumbs: device-removed data is off (LARP_D3D12_DRED=1 requests "
            "command progress and page fault details); "
            "device removed: The GPU device instance has been suspended. (0x887A0005)\n"
            "host pipeline: refused error=0x887A0005 shaders=vs:1 ps:2\n"
            "host pipeline: refused error=0x887A0005 shaders=cs:3\n"
            "host mesh pipeline: refused error=0x887A0005 shaders=ms:4 ps:5\n"
        )
        report = analyze(log)
        self.assertEqual(len(report["findings"]), 1)
        finding = report["findings"][0]
        self.assertEqual(finding["code"], "GPU_DEVICE_REMOVED")
        self.assertEqual(finding["reason_code"], "0x887a0005")
        self.assertIn("removed", finding["reason"].lower())
        self.assertFalse(finding["dred_enabled"])
        self.assertEqual(finding["secondary_pipeline_refusals"], 3)
        self.assertIn("3 secondary pipeline refusals", finding["message"])
        self.assertIn("  Secondary pipeline refusals (0x887a0005): 3", render_text(report))

    def test_device_removal_detects_dred_enabled_and_sync_submission(self):
        log = (
            "device-removed data on (LARP_D3D12_DRED): breadcrumbs and page faults\n"
            "host GPU device removed after a submission of 12 lists; "
            "page fault at 0x1000; breadcrumbs (done/count, list) [\"1/4 Some(0)\"]; "
            "device removed: The GPU will not respond to more commands. (0x887A0007)\n"
        )
        report = analyze(log)
        self.assertEqual(len(report["findings"]), 1)
        finding = report["findings"][0]
        self.assertEqual(finding["code"], "GPU_DEVICE_REMOVED")
        self.assertEqual(finding["reason_code"], "0x887a0007")
        self.assertIn("reset", finding["reason"].lower())
        self.assertEqual(finding["submissions"], 1)
        self.assertEqual(finding["lists"], 12)
        self.assertTrue(finding["dred_enabled"])
        self.assertNotIn("LARP_D3D12_DRED=1", finding["message"])
        self.assertIn("  DRED: on", render_text(report))

    def test_log_without_device_removal_has_no_removal_finding(self):
        log = (
            "larp build neo-t12 (abc123)\n"
            "device-removed data on (LARP_D3D12_DRED): breadcrumbs and page faults\n"
            "host device: selected high-performance adapter adapter=Test GPU vendor=0x10de vram_mb=8192\n"
            "This is a missing GPU capability, not a lost device.\n"
            "host pipeline: refused error=0x887A0005 shaders=vs:1 ps:2\n"
        )
        report = analyze(log)
        self.assertFalse(any(item["code"] == "GPU_DEVICE_REMOVED" for item in report["findings"]))
        self.assertEqual(report["findings"], [])

    def test_cli_json_and_exit_code_for_device_removal(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "play.log"
            log.write_text(
                "host GPU device removed after 5 submissions sent ahead of 81 lists; "
                "device removed: The GPU will not respond to more commands, most likely "
                "because of an invalid command passed by the calling application. (0x887A0006)\n"
                "host pipeline: refused error=0x887A0005 shaders=vs:1 ps:2\n",
                encoding="utf-8",
            )
            proc = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "neo_diagnose.py"), str(log), "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(proc.returncode, 1)
        parsed = json.loads(proc.stdout)
        self.assertEqual(len(parsed["findings"]), 1)
        self.assertEqual(parsed["findings"][0]["code"], "GPU_DEVICE_REMOVED")
        self.assertEqual(parsed["findings"][0]["reason_code"], "0x887a0006")
        self.assertEqual(parsed["findings"][0]["secondary_pipeline_refusals"], 1)


if __name__ == "__main__":
    unittest.main()
