#!/usr/bin/env python3
"""Rank timestamped passes from LARP_CARD_TIMES=passes logs.

Example: python tools/neo_pass_report.py play.log --min-kinds 800 --min-ms 30 --index index.csv

Use --compare second.log third.log to rank pixel and compute programs present
in all selected captures, by the minimum associated pass time across captures.
This includes every stage of each pass. Do not add the times of different
programs or interpret them as a speedup.

The filters apply to each queue's own reporting windows. Timings use each
window's clock and are weighted by its frame count. Queues can overlap.
One stretch spans consecutive GPU marks. It can cover several dispatches,
binding work and barriers. Per-stretch means use the total stretch count.
A program ID in a shader_index CSV identifies source work only. It does
not prove that a particular translation, replacement or driver blob ran.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator

PREFIX = b"GPU passes "
RECORD = re.compile(rb" *(\d+) (\d+) (\d+) (\d+):")
PROGRAM = re.compile(r"\b(vertex|pixel|mesh|compute|amplification) ([a-fA-F0-9]{16})\b")
MISSED = re.compile(rb"([\d.]+) marks not taken \(list full\)")
QUEUES = ("graphics", "compute")


def read_index(path: Path) -> set[str]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if "program" not in (reader.fieldnames or ()):
            raise ValueError("missing program column in shader index")
        ids = set()
        for row in reader:
            key = (row["program"] or "").lower()
            if not re.fullmatch(r"[0-9a-f]{16}", key):
                raise ValueError(f"invalid program ID on index line {reader.line_num}")
            ids.add(key)
        return ids


def log_lines(path: Path) -> Iterator[bytes]:
    with path.open("rb") as raw:
        if raw.peek(2).startswith((b"\xff\xfe", b"\xfe\xff")):
            # Recover the original UTF-8 byte counts in pass names after a
            # Windows PowerShell redirect. Keep trailing spaces and line endings.
            with io.TextIOWrapper(raw, encoding="utf-16", newline="\n") as text:
                for line in text:
                    yield line.encode("utf-8")
        else:
            yield from raw


def windows(lines: Iterable[bytes], warnings: list[str]) -> Iterator[tuple]:
    """Decode byte-counted names before interpreting UTF-8. Reject partial windows."""
    partial = {}
    done = set()
    missed = 0
    for number, raw in enumerate(lines, 1):
        _, found, data = raw.partition(PREFIX)
        if not found:
            if b"marks not taken (list full)" in raw:
                match = MISSED.search(raw)
                if match and float(match[1]) > 0:
                    missed += 1
            continue
        fields = data.rstrip(b"\r\n").split(b" ", 6)
        if len(fields) != 7 or any(not value.isdigit() or len(value) > 20 for value in fields[:6]):
            raise ValueError(f"invalid GPU pass header on line {number}")
        window, queue, frames, hz, kinds, first = map(int, fields[:6])
        if queue >= len(QUEUES) or not frames or not hz or not kinds or window in done:
            raise ValueError(f"invalid or repeated GPU pass window {window} on line {number}")
        metadata = (queue, frames, hz, kinds)
        old, rows = partial.setdefault(window, (metadata, []))
        if metadata != old or len(rows) != first:
            raise ValueError(f"inconsistent GPU pass chunk on line {number} for window {window}")
        payload = fields[6]
        pos = 0
        while pos < len(payload):
            match = RECORD.match(payload, pos)
            if not match or any(len(value) > 20 for value in match.groups()):
                raise ValueError(f"malformed GPU pass record on line {number}")
            ticks, count, peak, size = map(int, match.groups())
            pos = match.end() + size
            if pos > len(payload) or not size or not count or not peak <= ticks <= peak * count or len(rows) >= kinds:
                raise ValueError(f"inconsistent GPU pass record on line {number}")
            name = payload[match.end():pos].decode("utf-8")
            rows.append((name, ticks, count, peak))
        if len(rows) == kinds:
            del partial[window]
            done.add(window)
            yield queue, frames, hz, rows
    if partial:
        raise ValueError(f"incomplete GPU pass window {min(partial)}")
    if not done:
        raise ValueError("no GPU pass records found, capture with LARP_CARD_TIMES=passes")
    if missed:
        warnings.append(f"{missed} log summaries report dropped timing marks. Coverage may be partial.")


def analyze(lines: Iterable[bytes], min_kinds: int = 0, min_ms: float = 0,
            index: set[str] | None = None) -> dict:
    if min_kinds < 0 or min_ms < 0 or not math.isfinite(min_ms):
        raise ValueError("window thresholds must be finite and nonnegative")
    warnings = []
    accum = {}
    for queue, frames, hz, rows in windows(lines, warnings):
        slot = accum.setdefault(queue, dict(seen=0, selected=0, frames=0, time=Counter(),
                                             count=Counter(), peak=Counter()))
        slot["seen"] += 1
        if len(rows) < min_kinds or sum(row[1] for row in rows) * 1000 / (hz * frames) < min_ms:
            continue
        slot["selected"] += 1
        slot["frames"] += frames
        for name, ticks, count, peak in rows:
            slot["time"][name] += ticks * 1000 / hz
            slot["count"][name] += count
            slot["peak"][name] = max(slot["peak"][name], peak * 1000 / hz)

    report = {"warnings": warnings, "queues": {}}
    for queue, slot in sorted(accum.items()):
        n = slot["frames"]
        passes = []
        groups = Counter()
        for name, total in slot["time"].most_common():
            programs = PROGRAM.findall(name)
            ids = [key.lower() for _, key in programs]
            group = "+".join(stage for stage, _ in programs) or ("layer" if name.startswith("layer:") else "other")
            groups[group] += total / n
            count = slot["count"][name]
            row = {"pass": name, "ms_per_frame": total / n, "stretches_per_frame": count / n,
                   "stretches": count, "mean_ms_per_stretch": total / count,
                   "peak_ms": slot["peak"][name], "programs": ids}
            if index is not None:
                row["missing_programs"] = [key for key in ids if key not in index]
            passes.append(row)
        report["queues"][QUEUES[queue]] = {
            "windows": slot["seen"], "selected": slot["selected"], "frames": n,
            "ms_per_frame": sum(groups.values()) if n else None,
            "groups_ms_per_frame": dict(groups.most_common()), "passes": passes,
        }
    if not any(slot["frames"] for slot in accum.values()):
        raise ValueError("no windows meet both thresholds")
    return report


def compare(reports: list[dict]) -> dict:
    """Keep stage and queue separate. Count a program at most once per pass."""
    if len(reports) < 2:
        raise ValueError("comparison requires two or more captures")
    result = {"warnings": [], "queues": {}}
    for i, report in enumerate(reports, 1):
        result["warnings"].extend(f"Capture {i}: {msg}" for msg in report["warnings"])
    for queue in QUEUES:
        samples = [report["queues"].get(queue) for report in reports]
        frames = [q["frames"] if q else 0 for q in samples]
        if not all(frames):
            if any(frames):
                result["warnings"].append(f"{queue}: no selected frames in one or more captures")
            continue
        costs, counts, peaks = [], [], []
        missing = set()
        indexed = all("missing_programs" in q["passes"][0] for q in samples)
        for sample in samples:
            times, frequency, longest = Counter(), Counter(), Counter()
            for row in sample["passes"]:
                missing.update(row.get("missing_programs", []))
                roles = {(stage, key.lower()) for stage, key in PROGRAM.findall(row["pass"])
                         if stage in ("pixel", "compute")}
                for role in roles:
                    times[role] += row["ms_per_frame"]
                    frequency[role] += row["stretches"]
                    longest[role] = max(longest[role], row["peak_ms"])
            costs.append(times)
            counts.append(frequency)
            peaks.append(longest)
        common = set.intersection(*(set(times) for times in costs))
        rows = []
        for stage, key in common:
            values = [times[stage, key] for times in costs]
            stretches = [count[stage, key] for count in counts]
            row = {"stage": stage, "program": key, "associated_ms_per_frame": values,
                   "stretches_per_frame": [s / n for s, n in zip(stretches, frames)],
                   "mean_ms_per_stretch": [v * n / s for v, n, s in zip(values, frames, stretches)],
                   "peak_ms": [peak[stage, key] for peak in peaks],
                   "minimum_ms_per_frame": min(values)}
            if indexed:
                row["missing_from_index"] = key in missing
            rows.append(row)
        rows.sort(key=lambda row: (-row["minimum_ms_per_frame"], row["program"], row["stage"]))
        result["queues"][queue] = {"frames": frames, "programs": rows}
    if not result["queues"]:
        raise ValueError("no queue has selected frames in every capture")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", type=Path)
    ap.add_argument("--compare", nargs="+", type=Path, metavar="LOG",
                    help="additional captures in order, after the first log")
    ap.add_argument("--index", type=Path, help="optional shader_index CSV")
    ap.add_argument("--min-kinds", type=int, default=0)
    ap.add_argument("--min-ms", type=float, default=0)
    ap.add_argument("--top", type=int, default=20, help="rows per queue in text mode")
    ap.add_argument("--json", action="store_true", help="include every measured pass")
    args = ap.parse_args()
    if args.top < 1:
        ap.error("--top must be positive")
    try:
        index = read_index(args.index) if args.index else None
        reports = []
        files = [args.log, *(args.compare or [])]
        if len({log.resolve() for log in files}) != len(files):
            raise ValueError("repeat captures must use distinct log files")
        for log in files:
            reports.append(analyze(log_lines(log), args.min_kinds, args.min_ms, index))
        result = compare(reports) if args.compare else reports[0]
    except (OSError, ValueError, csv.Error) as error:
        ap.error(str(error))
    if args.json:
        print(json.dumps(result, indent=2))
        return
    for warning in result["warnings"]:
        print(warning)
    for queue, q in result["queues"].items():
        if args.compare:
            print(f"{queue} queue   frames in input order: {q['frames']}")
            print(" min ms/frame   program and stage   [ms/frame, stretches/frame, mean ms/stretch, peak ms] per capture")
            for row in q["programs"][:args.top]:
                times = " ".join(f"[{v:.4f}, {s:.3f}, {m:.6f}, {p:.4f}]" for v, s, m, p in zip(
                    row["associated_ms_per_frame"], row["stretches_per_frame"],
                    row["mean_ms_per_stretch"], row["peak_ms"]))
                note = " [missing index entry]" if row.get("missing_from_index") else ""
                print(f"{row['minimum_ms_per_frame']:13.4f}   {row['program']} {row['stage']:7}   {times}{note}")
            continue
        print(f"{queue} queue   {q['selected']}/{q['windows']} windows   {q['frames']} frames")
        if not q["frames"]:
            continue
        print(f"Timed work {q['ms_per_frame']:.4f} ms/frame")
        print(" ms/frame  stretches/frame  mean ms/stretch   peak ms   pass")
        for row in q["passes"][:args.top]:
            note = " [missing index entries]" if row.get("missing_programs") else ""
            print(f"{row['ms_per_frame']:9.4f} {row['stretches_per_frame']:16.3f} "
                  f"{row['mean_ms_per_stretch']:16.6f} {row['peak_ms']:9.4f}   {ascii(row['pass'])}{note}")


if __name__ == "__main__":
    main()
