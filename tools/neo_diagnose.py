#!/usr/bin/env python3
"""Diagnose common LarpCity Neo startup/runtime failures from play.log.

This is a best-effort triage helper. It does not modify the installation or
claim that an unrecognized log is healthy.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
from pathlib import Path
from typing import Callable


BUILD_RE = re.compile(
    r"(?:^[ \t]*|: )larp build[ \t]+([\w.+-]+(?=\s|$)(?:[ \t]+\((?:[0-9a-f]+|unknown)\))?)",
    re.IGNORECASE | re.MULTILINE,
)
ADAPTER_RE = re.compile(
    r"host device: selected high-performance adapter adapter=(.+?) "
    r"vendor=(0x[0-9a-fA-F]+) vram_mb=(\d+)",
    re.IGNORECASE,
)
SDL_RE = re.compile(
    r"SDL3\.dll not loaded from (.+?) \(os error (\d+);",
    re.IGNORECASE,
)
CRASH_RE = re.compile(
    r"larp: (?:first-chance |unhandled )?exception (0x[0-9a-fA-F]+)",
    re.IGNORECASE,
)
DEVICE_REMOVED_RE = re.compile(
    r"(?:host GPU device removed|;\s*device removed:)[^\r\n]*",
    re.IGNORECASE,
)
DEVICE_REMOVED_COUNTS_RE = re.compile(
    r"host GPU device removed after (?:([0-9]{1,20}) submissions? sent ahead of|a submission of) ([0-9]{1,20}) lists?\b",
    re.IGNORECASE,
)
DEVICE_REMOVED_REASON_RE = re.compile(
    r";\s*device removed:\s*[^;\r\n]*?\b(0x[0-9a-fA-F]{8})\b",
    re.IGNORECASE,
)
PIPELINE_REMOVED_REFUSAL_RE = re.compile(
    r"host (?:mesh )?pipeline: refused\s+error=0x887a0005\b",
    re.IGNORECASE,
)
DRED_ON_RE = re.compile(
    r"device-removed data on \(LARP_D3D12_DRED\)|;[ \t]*(?:page fault at 0x|breadcrumbs \(done/count, list\))",
    re.IGNORECASE,
)
DRED_UNAVAILABLE_RE = re.compile(
    r"device-removed data asked \(LARP_D3D12_DRED\)|no device-removed data from this D3D12",
    re.IGNORECASE,
)
DEVICE_REMOVAL_REASONS = {
    "0x887a0001": "DXGI_ERROR_INVALID_CALL: invalid call",
    "0x887a0005": "DXGI_ERROR_DEVICE_REMOVED: device removed",
    "0x887a0006": "DXGI_ERROR_DEVICE_HUNG: device hung",
    "0x887a0007": "DXGI_ERROR_DEVICE_RESET: device reset",
    "0x887a0020": "DXGI_ERROR_DRIVER_INTERNAL_ERROR: driver internal error",
}


def analyze(log_text: str, path_exists: Callable[[str], bool] | None = None) -> dict:
    """Return a stable, JSON-serializable summary of recognized log signatures."""
    log_text = re.sub(r"\x1b\[[0-9;]*m", "", log_text)
    exists = path_exists or (lambda value: Path(value).is_file())
    build_match = BUILD_RE.search(log_text)
    adapter_match = ADAPTER_RE.search(log_text)
    result = {
        "build": build_match.group(1).strip() if build_match else None,
        "adapter": (
            {
                "name": adapter_match.group(1).strip(),
                "vendor_id": adapter_match.group(2).lower(),
                "vram_mb": int(adapter_match.group(3)),
            }
            if adapter_match
            else None
        ),
        "findings": [],
    }

    sdl_match = SDL_RE.search(log_text)
    if sdl_match:
        dll_path = sdl_match.group(1).strip().strip('"')
        error = int(sdl_match.group(2))
        present = exists(dll_path)
        if present:
            code = "SDL3_DEPENDENCY_LOAD_FAILED"
            message = (
                "SDL3.dll exists at the reported path but Windows could not load it. "
                "Check its architecture and dependent runtime DLLs; Win32 error 126 "
                "can mean a dependency is missing, not that SDL3.dll itself is absent."
            )
        else:
            code = "SDL3_DLL_MISSING"
            message = (
                "SDL3.dll is absent from the reported path. Install the matching x64 "
                "SDL3 runtime beside larp.exe or set LARP_SDL_PATH to the directory "
                "that contains SDL3.dll."
            )
        result["findings"].append(
            {
                "severity": "error",
                "code": code,
                "message": message,
                "path": dll_path,
                "win32_error": error,
            }
        )
    elif re.search(r"host pads: from XInput, which sees no DualShock 4 or DualSense", log_text, re.I):
        result["findings"].append(
            {
                "severity": "warning",
                "code": "DUALSENSE_FALLBACK",
                "message": (
                    "The controller backend fell back to XInput. DualShock 4 and "
                    "DualSense devices are not exposed through that fallback; inspect "
                    "the earlier SDL3 load/init messages in this log."
                ),
            }
        )

    removal_match = DEVICE_REMOVED_RE.search(log_text)
    if removal_match:
        removal_line = removal_match.group(0)
        reason_match = DEVICE_REMOVED_REASON_RE.search(removal_line)
        reason_code = reason_match.group(1).lower() if reason_match else None
        reason = DEVICE_REMOVAL_REASONS.get(reason_code) if reason_code else None
        counts_match = DEVICE_REMOVED_COUNTS_RE.search(removal_line)
        submissions: int | None = None
        lists: int | None = None
        if counts_match:
            submissions = int(counts_match.group(1)) if counts_match.group(1) is not None else 1
            lists = int(counts_match.group(2))
        # A pasted log may contain several runs. Only use evidence from this one.
        previous = 0
        for marker in BUILD_RE.finditer(log_text, 0, removal_match.start()):
            previous = marker.start()
        following = BUILD_RE.search(log_text, removal_match.end())
        end = following.start() if following else len(log_text)
        secondary_refusals = sum(1 for _ in PIPELINE_REMOVED_REFUSAL_RE.finditer(log_text, removal_match.end(), end))
        if "device-removed data is off" in removal_line.lower():
            dred = "off"
        elif DRED_UNAVAILABLE_RE.search(log_text, previous, removal_match.end()):
            dred = "unavailable"
        elif DRED_ON_RE.search(log_text, previous, removal_match.end()):
            dred = "on"
        else:
            dred = "unknown"

        summary = "The host D3D12 GPU device was removed"
        if reason_code and reason:
            summary += f" ({reason_code}, {reason})"
        elif reason_code:
            summary += f" ({reason_code})"
        if submissions is not None and lists is not None:
            sub_word = "submission" if submissions == 1 else "submissions"
            list_word = "list" if lists == 1 else "lists"
            summary += f" after {submissions} {sub_word} and {lists} {list_word}"
        parts = [summary + "."]
        if secondary_refusals:
            refusal_word = "refusal" if secondary_refusals == 1 else "refusals"
            parts.append(
                f"Followed by {secondary_refusals} secondary pipeline {refusal_word} "
                "(0x887a0005) as a consequence of the lost device."
            )
        if dred == "on":
            parts.append("Inspect the DRED breadcrumbs and page-fault details if available.")
        elif dred == "unavailable":
            parts.append("D3D12 could not provide the requested device removal diagnostics.")
        else:
            parts.append("Set LARP_D3D12_DRED=1 for the next run to request breadcrumbs and page-fault details.")
        finding: dict = {
            "severity": "error",
            "code": "GPU_DEVICE_REMOVED",
            "message": " ".join(parts),
            "dred_status": dred,
            "dred_enabled": {"on": True, "off": False}.get(dred),
            "secondary_pipeline_refusals": secondary_refusals,
        }
        if reason_code:
            finding["reason_code"] = reason_code
        if reason:
            finding["reason"] = reason
        if submissions is not None:
            finding["submissions"] = submissions
        if lists is not None:
            finding["lists"] = lists
        result["findings"].append(finding)

    crash_codes = list(dict.fromkeys(match.group(1).lower() for match in CRASH_RE.finditer(log_text)))
    for code in crash_codes:
        result["findings"].append(
            {
                "severity": "error",
                "code": "TITLE_EXCEPTION",
                "message": (
                    "The log contains a title exception. The code alone is not enough "
                    "to identify the cause; preserve the surrounding stack and build identity."
                ),
                "exception": code,
            }
        )

    if "did not finish suspending in time" in log_text.lower():
        result["findings"].append(
            {
                "severity": "warning",
                "code": "SUSPEND_TIMEOUT",
                "message": (
                    "Shutdown did not finish suspending within its deadline. Compare "
                    "the final lifecycle and worker-thread messages before attributing "
                    "this to a crash or GPU hang."
                ),
            }
        )

    return result


def render_text(report: dict) -> str:
    lines = ["LarpCity Neo log diagnosis"]
    lines.append(f"Build: {report['build'] or 'not found'}")
    adapter = report["adapter"]
    if adapter:
        lines.append(
            f"Adapter: {adapter['name']} ({adapter['vendor_id']}), {adapter['vram_mb']} MiB VRAM"
        )
    else:
        lines.append("Adapter: not found")
    if not report["findings"]:
        lines.append("No recognized failure signature found; this does not prove the run is healthy.")
    for finding in report["findings"]:
        lines.append(f"[{finding['severity'].upper()}] {finding['code']}: {finding['message']}")
        if finding.get("path"):
            lines.append(f"  Path: {finding['path']}")
        if finding.get("win32_error") is not None:
            lines.append(f"  Win32 error: {finding['win32_error']}")
        if finding.get("exception"):
            lines.append(f"  Exception: {finding['exception']}")
        if finding.get("reason_code"):
            reason = finding.get("reason")
            detail = f"{finding['reason_code']} ({reason})" if reason else finding["reason_code"]
            lines.append(f"  Reason: {detail}")
        if finding.get("submissions") is not None or finding.get("lists") is not None:
            in_flight = []
            if finding.get("submissions") is not None:
                sub_word = "submission" if finding["submissions"] == 1 else "submissions"
                in_flight.append(f"{finding['submissions']} {sub_word}")
            if finding.get("lists") is not None:
                list_word = "list" if finding["lists"] == 1 else "lists"
                in_flight.append(f"{finding['lists']} {list_word}")
            lines.append(f"  In flight: {', '.join(in_flight)}")
        if finding.get("secondary_pipeline_refusals"):
            lines.append(
                f"  Secondary pipeline refusals (0x887a0005): {finding['secondary_pipeline_refusals']}"
            )
        if "dred_status" in finding:
            lines.append(f"  DRED: {finding['dred_status']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Summarize known LarpCity Neo runtime failures in a play.log."
    )
    parser.add_argument("log", type=Path, help="path to play.log")
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    args = parser.parse_args(argv)
    try:
        with args.log.open("rb") as raw:
            # Windows PowerShell redirects stdout to UTF-16 with a byte-order mark.
            encoding = "utf-16" if raw.peek(2).startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
            with io.TextIOWrapper(raw, encoding=encoding, errors="replace") as source:
                log_text = source.read()
    except OSError as exc:
        print(f"Error reading {args.log}: {exc}", file=sys.stderr)
        return 2
    report = analyze(log_text)
    print(json.dumps(report, indent=2, ensure_ascii=False) if args.json else render_text(report))
    return 1 if any(item["severity"] == "error" for item in report["findings"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
