"""Read optional per-thread producer reports and join complete CPU sample intervals."""
import argparse
import csv
import json
import re
from bisect import bisect_left, bisect_right
from datetime import datetime, timezone
from pathlib import Path

STARTS = (0, 16, 33, 47, 56, 64, 80, 96, 128)
ROW = re.compile(r"counts over (\d+) frames slot=(\d+) tid=(\d+) ms=([\d,]+) draws=([\d,]+) executes=([\d,]+)")
TOTAL = re.compile(r"totals over (\d+) frames rows=(\d+) draws=(\d+) executes=(\d+)")
HOST = re.compile(r"::host: times between presents over (\d+) frames:")


def timestamp(value):
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("Missing time zone")
    return stamp.astimezone(timezone.utc)


def read_reports(lines):
    rows = {}
    hosts = []
    reports = []
    for line in lines:
        if m := HOST.search(line):
            at = timestamp(line.split()[0])
            if hosts and at <= hosts[-1][0]:
                raise ValueError("Expected one session with increasing host times")
            hosts.append((at, int(m[1])))
        if "::framewaits: producer " not in line:
            continue
        at = timestamp(line.split()[0])
        text = line.split("::framewaits: producer ", 1)[1].strip()
        if m := ROW.fullmatch(text):
            frames, slot, tid = map(int, m.groups()[:3])
            starts, draws, executes = (tuple(map(int, col.split(","))) for col in m.groups()[3:])
            if (not frames or starts != STARTS or len(draws) != len(starts) or len(executes) != len(starts)
                    or slot > 64 or (slot == 64) != (tid == 0) or slot in rows or not (sum(draws) or sum(executes))):
                raise ValueError("Invalid or duplicate producer counts")
            rows[slot] = (at, frames, dict(slot=slot, tid=tid, draws=draws, executes=executes))
            continue
        if not (m := TOTAL.fullmatch(text)):
            raise ValueError("Malformed producer report")
        frames, count, draws, executes = map(int, m.groups())
        if not rows or count != len(rows) or any(
                n != frames or not 0 <= (at - start).total_seconds() <= .25 for start, n, _ in rows.values()):
            raise ValueError("Incomplete or mismatched report")
        parts = [row for _, _, row in rows.values()]
        if draws != sum(sum(p["draws"]) for p in parts) or executes != sum(sum(p["executes"]) for p in parts):
            raise ValueError("Totals disagree")
        reports.append(dict(end=at.isoformat(), frames=frames, draws=draws, executes=executes, workers=parts))
        rows.clear()
    if rows:
        raise ValueError("Truncated producer report")
    return reports, hosts


def cpu_samples(lines):
    times, values = [], []
    for row in csv.DictReader(lines):
        at = timestamp(row["utc"])
        if times and at <= times[-1]:
            raise ValueError("Unordered CPU samples")
        pairs = [tuple(map(int, p.split("="))) for p in row["threadId_cpuMs"].split("|") if p]
        counters = dict(pairs)
        if len(counters) != len(pairs) or any(t <= 0 or ms < 0 for t, ms in pairs):
            raise ValueError("Invalid CPU samples")
        times.append(at)
        values.append(counters)
    return times, values


def attach_cpu(reports, hosts, samples):
    """Use host boundaries. Never infer CPU time from a partial interval or an aggregate slot."""
    times, values = samples
    ends = [h[0] for h in hosts]
    matches = {}
    for r in reports:
        at = timestamp(r["end"])
        i = bisect_right(ends, at) - 1
        if i <= 0 or hosts[i][1] != r["frames"] or (at - ends[i]).total_seconds() > .25:
            continue
        matches.setdefault(i, []).append(r)
    for i, hits in matches.items():
        if len(hits) != 1:
            continue
        r = hits[0]
        a = bisect_left(times, ends[i - 1])
        b = bisect_right(times, ends[i]) - 1
        if b <= a:
            continue
        r["cpu_sample_ms"] = (times[b] - times[a]).total_seconds() * 1000
        ids = [w["tid"] for w in r["workers"]]
        for w in r["workers"]:
            tid = w["tid"]
            if not tid or ids.count(tid) != 1 or any(tid not in values[j] for j in range(a, b + 1)):
                continue
            if any(not 0 <= values[j][tid] - values[j - 1][tid] <=
                   (times[j] - times[j - 1]).total_seconds() * 1000 + 35 for j in range(a + 1, b + 1)):
                continue
            w["sampled_cpu_ms"] = values[b][tid] - values[a][tid]


def open_log(path):
    with path.open("rb") as raw:
        encoding = "utf-16" if raw.read(2) in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    return path.open(encoding=encoding, errors="replace", newline="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--telemetry", type=Path)
    args = parser.parse_args()
    with open_log(args.log) as f:
        reports, hosts = read_reports(f)
    if not reports:
        parser.error("No producer counts in log")
    if args.telemetry:
        with open_log(args.telemetry) as f:
            attach_cpu(reports, hosts, cpu_samples(f))
    print(json.dumps(dict(bucket_start_ms=STARTS, reports=reports), indent=2))
