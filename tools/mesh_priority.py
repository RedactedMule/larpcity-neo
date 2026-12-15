"""Rank exact mesh and pixel pairs by total direct-queue GPU time in a saved log."""
import argparse
from collections import Counter
from pathlib import Path
import re

if __package__:
    from .neo_pass_report import windows
else:
    from neo_pass_report import windows


def rank(lines):
    total = Counter()
    frames = 0
    for queue, n, hz, rows in windows(lines, []):
        if queue or len(rows) < 800 or sum(t for _, t, _, _ in rows) * 1000 < 30 * n * hz:
            continue
        frames += n
        for label, ticks, _, _ in rows:
            match = re.fullmatch(r"draws: mesh ([a-f0-9]{16}) \+ pixel ([a-f0-9]{16})", label)
            if match and ticks:
                total[match.groups()] += ticks * 1000 / hz
    if not total:
        raise ValueError("no timed mesh pairs in busy graphics windows")
    return [(a, b, cost / frames) for (a, b), cost in total.most_common()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.log.open("rb") as src:
        pairs = rank(src)
    with args.output.open("x", encoding="ascii") as dst:
        for mesh, pixel, _ in pairs:
            print(mesh, pixel, file=dst)
    print(f"{len(pairs)} timed pairs, {sum(row[2] for row in pairs):.3f} ms/frame")
