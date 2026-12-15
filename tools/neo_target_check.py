#!/usr/bin/env python3
"""Check per-pass render-target dumps from larp diagnostics builds for corruption.

For Neo use --presented to read frame-<frame>.png files from LARP_CAPTURE.
This compares final RGB output sampled at half width and half height.
For per-pass dumps from diagnostics builds use LARP_CAPTURE=<folder> and LARP_DUMP_TARGETS=1 plus
LARP_CAPTURE_FRAMES=<frames> (or the capture key). Each captured frame then has
frame-<frame>-<index>-<resource>-<w>x<h>-f<format>.png for every 2D render
target written, in first-use order, and frame-<frame>-ops.txt.

Check one capture:   neo_target_check.py <folder> [--frame N] [--json]
Find where two diverge: neo_target_check.py <folder> --compare <folder2>
Check across frames: neo_target_check.py <folder> --sequence [--json]

Dumps are 8-bit RGB, half size unless LARP_CAPTURE_FULL was set. Only 8-bit
colour formats are saved as they are. Floats are scaled by their largest
finite value (colour, with a cube root for HDR formats), single channels and
depth by their range. A NaN is saved as magenta and an infinity as cyan;
alpha is dropped. So a picture shows structure, not absolute values, and a
solid black picture of a float or depth target may only mean a constant.

Flags (info is not a fault; targets are often cleared or unused):
  info solid/black   every pixel has one colour.
  error nan/inf      float formats only (not R16_TYPELESS, format 53, which the
                     title uses for 16-bit depth): magenta (nan) or cyan (inf) pixels, at
                     least 1 for single channels and 4 for colour (or all pixels
                     of a smaller target). A scene that really holds those
                     colours can match. Solid marker colour is always an error.
  warn blocky        at least 20% of the 8x8 blocks have a variance over 1600
                     and at most 10% lie between 4 and 1600 (the rest are flat),
                     with at least 16 blocks: noise next to flat areas, which
                     real images rarely show. Dense noise textures can match.
A flag points at a target to look at. It does not prove a fault, and a clean
target is not proof of a correct one. Labels come from ops lines that name the
target's address (clears do); a target no line names has none.

--compare matches targets of the same frame by index, size and format, and
reports max and mean absolute difference and PSNR of each. The first target in
index order with PSNR under --psnr (default 40 dB) or a max difference over
--max-diff (default 64) is where the captures start to differ. Unmatched or
differently sized targets are findings. Float targets are scaled per target,
so a different largest value can show up as a difference.

--sequence groups targets across frames by resource, size and format (index
may vary) for runs of at least 3 consecutive frames, computing per-step mean
difference and PSNR. It flags nan-flicker (error: NaN/Inf markers in some
frames only), flicker (warn: a step > 4x the group median and > 8.0 with PSNR
< 30 dB, or two such large steps that return near the starting image), and
static (info: every step identical). A return means the outer frames differ
by less than one quarter of the smaller step. It needs no median test.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import struct
import zlib
from pathlib import Path

PRESENTED = re.compile(r"frame-(\d+)\.png")
NAME = re.compile(r"frame-(\d+)-(\d+)-(.+)-(\d+)x(\d+)-f(\d+)\.png")
SIGNATURE = b"\x89PNG\r\n\x1a\n"
# 53 (R16_TYPELESS) is left out: capture.rs decodes it as a half float, but the
# title uses it for 16-bit depth (D16_UNORM), where far depth 0xFFFF reads as a
# NaN half and would be marked magenta on every cleared pixel.
GREY_FLOATS = {19, 20, 21, 22, 39, 40, 41, 54}
FLOATS = GREY_FLOATS | {1, 2, 9, 10, 15, 16, 26, 33, 34}
MARKERS = {"nan": b"\xff\x00\xff", "inf": b"\x00\xff\xff"}
BLOCK = 8
FLAT_VARIANCE = 4
NOISY_VARIANCE = 1600
NOISY_SHARE = 0.2
MID_SHARE = 0.1
MIN_BLOCKS = 16
MIN_SEQUENCE_FRAMES = 3
FLICKER_RATIO = 4.0
FLICKER_MEAN_DIFF = 8.0
FLICKER_PSNR = 30.0
RANK = {"error": 0, "warn": 1, "info": 2}


def read_png(data: bytes) -> tuple[int, int, bytes]:
    """Return width, height and RGB bytes of a non-interlaced 8-bit RGB or RGBA PNG."""
    if data[:8] != SIGNATURE:
        raise ValueError("not a PNG file")
    pos = 8
    header = None
    idat = []
    ended = False
    while pos + 12 <= len(data):
        size, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + size]
        crc = data[pos + 8 + size:pos + 12 + size]
        if len(body) != size or len(crc) != 4:
            raise ValueError("truncated PNG chunk")
        if struct.unpack(">I", crc)[0] != zlib.crc32(kind + body):
            raise ValueError(f"bad CRC in {kind.decode('latin-1')} chunk")
        pos += 12 + size
        if kind == b"IHDR":
            if header is not None or size != 13 or idat:
                raise ValueError("invalid PNG image header")
            header = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            idat.append(body)
        elif kind == b"IEND":
            ended = True
            break
    if not ended and pos < len(data):
        raise ValueError("truncated PNG chunk")
    if header is None or not ended or not idat:
        raise ValueError("PNG lacks IHDR, IDAT or IEND")
    width, height, depth, color, compression, filtering, interlace = header
    if depth != 8 or color not in (2, 6) or interlace or compression or filtering:
        raise ValueError(f"unsupported PNG (depth {depth}, colour type {color}, interlace {interlace}); "
                         "only 8-bit RGB or RGBA, not interlaced, is read")
    if width > 16384 or height > 16384:
        raise ValueError("PNG exceeds the maximum 2D target dimensions")
    if not width or not height:
        raise ValueError("PNG has no pixels")
    n = 3 if color == 2 else 4
    stride = width * n
    try:
        decoder = zlib.decompressobj()
        raw = decoder.decompress(b"".join(idat), (stride + 1) * height + 1)
        if not decoder.eof or decoder.unused_data:
            raise ValueError("PNG data is incomplete or exceeds its declared size")
    except zlib.error as error:
        raise ValueError(f"bad PNG data: {error}") from None
    if len(raw) != (stride + 1) * height:
        raise ValueError("PNG data has the wrong size")
    prev = bytearray(stride)
    out = bytearray()
    for y in range(height):
        filt = raw[y * (stride + 1)]
        row = bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        if filt == 0:
            pass
        elif filt == 1:
            for i in range(n, stride):
                row[i] = (row[i] + row[i - n]) & 255
        elif filt == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 255
        elif filt == 3:
            for i in range(stride):
                left = row[i - n] if i >= n else 0
                row[i] = (row[i] + ((left + prev[i]) >> 1)) & 255
        elif filt == 4:
            for i in range(stride):
                a = row[i - n] if i >= n else 0
                b = prev[i]
                c = prev[i - n] if i >= n else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pred = a if pa <= pb and pa <= pc else b if pb <= pc else c
                row[i] = (row[i] + pred) & 255
        else:
            raise ValueError(f"bad PNG filter {filt}")
        out += row if n == 3 else bytes(v for i, v in enumerate(row) if i % 4 != 3)
        prev = row
    return width, height, bytes(out)


def find_targets(folder: Path, presented: bool = False) -> dict[int, dict[int, dict]]:
    frames: dict[int, dict[int, dict]] = {}
    for path in sorted(folder.iterdir()):
        match = (PRESENTED if presented else NAME).fullmatch(path.name)
        if not match:
            continue
        if presented:
            frame, index, resource = int(match[1]), 0, "presented"
            width = height = fmt = None
        else:
            frame, index, resource = int(match[1]), int(match[2]), match[3]
            width, height, fmt = map(int, match.groups()[3:])
        items = frames.setdefault(frame, {})
        if index in items:
            raise ValueError(f"ambiguous frame {frame} target {index}: {items[index]['path'].name} and {path.name}")
        items[index] = {"path": path, "frame": frame, "index": index, "resource": resource,
                        "width": width, "height": height, "format": fmt}
    return frames


def op_lines(folder: Path, frame: int) -> list[str]:
    path = folder / f"frame-{frame}-ops.txt"
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []


def label(resource: str, lines: list[str]) -> dict | None:
    token = re.compile(r"(?<![0-9a-zA-Z])" + re.escape(resource.lower()) + r"(?![0-9a-zA-Z])")
    hits = [line for line in lines if token.search(line.lower())]
    if not hits:
        return None
    return {"ops_lines": len(hits), "first_op": hits[0][:120]}


def block_shares(width: int, height: int, rgb: bytes) -> tuple[int, float, float]:
    """Return the block count and the shares of noisy blocks and of blocks between flat and noisy."""
    bw, bh = width // BLOCK, height // BLOCK
    flat = noisy = 0
    for by in range(bh):
        sums = [[0] * 3 for _ in range(bw)]
        squares = [[0] * 3 for _ in range(bw)]
        for y in range(by * BLOCK, (by + 1) * BLOCK):
            row = rgb[y * width * 3:(y + 1) * width * 3]
            for c in range(3):
                channel = row[c::3]
                for bx in range(bw):
                    part = channel[bx * BLOCK:(bx + 1) * BLOCK]
                    sums[bx][c] += sum(part)
                    squares[bx][c] += sum(v * v for v in part)
        count = BLOCK * BLOCK
        for bx in range(bw):
            variance = sum(squares[bx][c] / count - (sums[bx][c] / count) ** 2 for c in range(3)) / 3
            flat += variance < FLAT_VARIANCE
            noisy += variance > NOISY_VARIANCE
    total = bw * bh
    if not total:
        return 0, 0.0, 0.0
    return total, noisy / total, (total - flat - noisy) / total


def marker_counts(fmt: int | None, pixels: int, rgb: bytes) -> tuple[int, dict[str, int]] | None:
    if fmt not in FLOATS:
        return None
    need = 1 if fmt in GREY_FLOATS else min(4, pixels)
    counts = {kind: sum(1 for i in range(0, len(rgb), 3) if rgb[i:i + 3] == colour)
              for kind, colour in MARKERS.items()}
    return need, counts


def analyze_target(info: dict, lines: list[str]) -> dict:
    result = {k: info[k] for k in ("frame", "index", "resource", "width", "height", "format")}
    result["file"] = info["path"].name
    result["flags"] = []
    result["label"] = label(info["resource"], lines)

    def flag(severity: str, kind: str, text: str) -> None:
        result["flags"].append({"severity": severity, "kind": kind, "message": text})
    try:
        w, h, rgb = read_png(info["path"].read_bytes())
    except (OSError, ValueError) as error:
        raise ValueError(f"{info['path'].name}: {error}") from None
    result["png_size"] = [w, h]
    if info["format"] is None:
        result.update(width=w, height=h)
    pixels = w * h
    first = rgb[:3]
    solid = rgb == first * pixels
    result["solid"] = first.hex() if solid else None
    markers = marker_counts(info["format"], pixels, rgb)
    if markers is not None:
        need, counts = markers
        for kind, count in counts.items():
            result[f"{kind}_pixels"] = count
            if solid and first == MARKERS[kind]:
                flag("error", kind, f"every pixel is the {kind} marker colour")
            elif count >= need:
                flag("error", kind, f"{count} of {pixels} pixels are the {kind} marker colour")
    if solid:
        if first == b"\0\0\0":
            flag("info", "black", "every pixel is black (cleared, unused, or a constant target)")
        else:
            flag("info", "solid", f"every pixel is #{first.hex()}")
    else:
        total, noisy, mid = block_shares(w, h, rgb)
        result["blocks"] = {"count": total, "noisy_share": round(noisy, 4), "mid_share": round(mid, 4)}
        if total >= MIN_BLOCKS and noisy >= NOISY_SHARE and mid <= MID_SHARE:
            flag("warn", "blocky", f"{noisy:.0%} of {BLOCK}x{BLOCK} blocks are noise and "
                                   f"{mid:.0%} lie between flat and noise")
    return result


def check(folder: Path, only: int | None, presented: bool = False) -> dict:
    frames = find_targets(folder, presented)
    if only is not None:
        frames = {only: frames[only]} if only in frames else {}
    if not frames:
        raise ValueError("no target dumps found" + (f" for frame {only}" if only is not None else "")
                         + f" in {folder}")
    targets = []
    for frame, items in sorted(frames.items()):
        lines = [] if presented else op_lines(folder, frame)
        for index in sorted(items):
            targets.append(analyze_target(items[index], lines))
    counts = {s: sum(1 for t in targets for f in t["flags"] if f["severity"] == s) for s in RANK}
    return {"folder": str(folder), "counts": counts, "targets": targets}


def pair_stats(a: bytes, b: bytes) -> dict:
    sum_abs = sum_sq = peak = 0
    for x, y in zip(a, b):
        d = abs(x - y)
        if d:
            sum_abs += d
            sum_sq += d * d
            peak = max(peak, d)
    total = len(a)
    mse = sum_sq / total
    return {"max_diff": peak, "mean_diff": sum_abs / total,
            "psnr": None if not mse else 10 * math.log10(255 * 255 / mse)}


def compare(first: Path, second: Path, only: int | None, psnr: float, max_diff: int,
            presented: bool = False) -> dict:
    frames = [find_targets(f, presented) for f in (first, second)]
    shared = sorted(set(frames[0]) & set(frames[1]))
    if only is not None:
        shared = [f for f in shared if f == only]
    if not shared:
        raise ValueError("the captures have no frame with target dumps in common")
    result = {"frames": shared, "targets": [], "findings": [], "first_divergence": None}
    for frame in shared:
        a, b = frames[0][frame], frames[1][frame]
        for index in sorted(set(a) | set(b)):
            ta, tb = a.get(index), b.get(index)
            row = {"frame": frame, "index": index}
            if not ta or not tb:
                where = "second" if ta else "first"
                row["status"] = f"only in the {'first' if ta else 'second'} capture"
                result["findings"].append(f"frame {frame} target {index:02}: missing from the {where} capture")
                result["targets"].append(row)
                continue
            for key in ("width", "height", "format"):
                row[key] = [ta[key], tb[key]]
            try:
                wa, ha, rgb_a = read_png(ta["path"].read_bytes())
                wb, hb, rgb_b = read_png(tb["path"].read_bytes())
            except (OSError, ValueError) as error:
                raise ValueError(str(error)) from None
            row["png_size"] = [[wa, ha], [wb, hb]]
            if presented:
                row.update(width=[wa, wb], height=[ha, hb], resource="presented")
                if (wa, ha) != (wb, hb):
                    row["status"] = "mismatch"
                    result["findings"].append(f"frame {frame}: presented PNG {wa}x{ha} against {wb}x{hb}")
                    result["targets"].append(row)
                    continue
            if ta["format"] != tb["format"] or (wa, ha) != (wb, hb) or (ta["width"], ta["height"]) != (tb["width"], tb["height"]):
                row["status"] = "mismatch"
                result["findings"].append(
                    f"frame {frame} target {index:02}: {ta['width']}x{ta['height']} f{ta['format']} "
                    f"(png {wa}x{ha}) against {tb['width']}x{tb['height']} f{tb['format']} (png {wb}x{hb})")
                result["targets"].append(row)
                continue
            row.update(pair_stats(rgb_a, rgb_b))
            diverged = row["max_diff"] > max_diff or (row["psnr"] is not None and row["psnr"] < psnr)
            row["status"] = "differs" if diverged else "same" if not row["max_diff"] else "close"
            if diverged and result["first_divergence"] is None:
                result["first_divergence"] = {"frame": frame, "index": index}
            result["targets"].append(row)
    result["findings"].extend(f"frame {f} only in the {n} capture"
                              for n, fs, other in (("first", frames[0], frames[1]), ("second", frames[1], frames[0]))
                              for f in sorted(set(fs) - set(other)) if only is None)
    return result


def large_step(step: dict) -> bool:
    return (step["mean_diff"] > FLICKER_MEAN_DIFF
            and step["psnr"] is not None and step["psnr"] < FLICKER_PSNR)


def sequence(folder: Path, presented: bool = False) -> dict:
    frames = find_targets(folder, presented)
    if not frames:
        raise ValueError(f"no target dumps found in {folder}")
    grouped: dict[tuple, dict[int, dict]] = {}
    for frame in sorted(frames):
        for index in sorted(frames[frame]):
            item = frames[frame][index]
            key = (item["resource"], item["width"], item["height"], item["format"])
            by_frame = grouped.setdefault(key, {})
            if frame in by_frame:
                raise ValueError(f"ambiguous frame {frame} resource {item['resource']}: "
                                 f"{by_frame[frame]['path'].name} and {item['path'].name}")
            by_frame[frame] = item
    runs: list[tuple[tuple, list[dict]]] = []
    for key, by_frame in grouped.items():
        current: list[dict] = []
        for frame in sorted(by_frame):
            if current and frame == current[-1]["frame"] + 1:
                current.append(by_frame[frame])
            else:
                if len(current) >= MIN_SEQUENCE_FRAMES:
                    runs.append((key, current))
                current = [by_frame[frame]]
        if len(current) >= MIN_SEQUENCE_FRAMES:
            runs.append((key, current))
    if not runs:
        raise ValueError(f"no target spans at least {MIN_SEQUENCE_FRAMES} consecutive frames in {folder}")
    skipped = sum(len(items) for items in frames.values()) - sum(len(items) for _, items in runs)
    runs.sort(key=lambda entry: (entry[1][0]["frame"], entry[1][0]["index"], entry[0][0],
                                 entry[0][1] or 0, entry[0][2] or 0,
                                 -1 if entry[0][3] is None else entry[0][3]))
    groups = []
    for (resource, width, height, fmt), items in runs:
        # A three-frame window also catches brief flashes in short or alternating
        # sequences, where the two large changes inflate the median.
        previous = older = None
        steps = []
        returns = []
        nan_frames = []
        inf_frames = []
        pw = ph = 0
        for i, item in enumerate(items):
            try:
                w, h, rgb = read_png(item["path"].read_bytes())
            except (OSError, ValueError) as error:
                raise ValueError(f"{item['path'].name}: {error}") from None
            if previous is None:
                pw, ph = w, h
            elif (w, h) != (pw, ph):
                raise ValueError(f"{item['path'].name}: PNG size {w}x{h} differs from "
                                 f"{items[0]['path'].name} ({pw}x{ph})")
            markers = marker_counts(fmt, w * h, rgb)
            if markers is not None:
                need, counts = markers
                if counts["nan"] >= need:
                    nan_frames.append(item["frame"])
                if counts["inf"] >= need:
                    inf_frames.append(item["frame"])
            if previous is not None:
                step = {"frames": [items[i - 1]["frame"], item["frame"]], **pair_stats(previous, rgb)}
                if older is not None and large_step(steps[-1]) and large_step(step):
                    smaller = min(steps[-1]["mean_diff"], step["mean_diff"])
                    if FLICKER_RATIO * pair_stats(older, rgb)["mean_diff"] < smaller:
                        returns.append(items[i - 1]["frame"])
                steps.append(step)
            older, previous = previous, rgb
        frame_nums = [item["frame"] for item in items]
        median_diff = statistics.median(step["mean_diff"] for step in steps)
        group = {
            "resource": resource,
            "width": pw if fmt is None else width,
            "height": ph if fmt is None else height,
            "format": fmt,
            "png_size": [pw, ph],
            "frames": frame_nums,
            "indices": [item["index"] for item in items],
            "files": [item["path"].name for item in items],
            "steps": steps,
            "median_diff": median_diff,
            "flags": [],
        }

        def flag(severity: str, kind: str, text: str) -> None:
            group["flags"].append({"severity": severity, "kind": kind, "message": text})

        if fmt in FLOATS:
            group["nan_frames"] = nan_frames
            group["inf_frames"] = inf_frames
            nan_flickers = 0 < len(nan_frames) < len(items)
            inf_flickers = 0 < len(inf_frames) < len(items)
            if nan_flickers or inf_flickers:
                parts = []
                if nan_flickers:
                    parts.append(f"nan in frames {', '.join(map(str, nan_frames))}")
                if inf_flickers:
                    parts.append(f"inf in frames {', '.join(map(str, inf_frames))}")
                flag("error", "nan-flicker",
                     f"marker pixels appear in some frames only ({'; '.join(parts)})")
        jumps = [s for s in steps if s["mean_diff"] > FLICKER_RATIO * median_diff and large_step(s)]
        group["return_frames"] = returns
        if jumps:
            detail = ", ".join(f"{s['frames'][0]}->{s['frames'][1]} (mean {s['mean_diff']:.2f}, "
                               f"psnr {s['psnr']:.1f} dB)" for s in jumps)
            flag("warn", "flicker", f"step jump {detail} vs median {median_diff:.2f}")
        elif returns:
            flag("warn", "flicker", "large change followed by a return around frames " + ", ".join(map(str, returns)))
        if all(s["max_diff"] == 0 for s in steps):
            flag("info", "static", f"all {len(items)} frames are identical")
        groups.append(group)
    counts = {s: sum(1 for g in groups for f in g["flags"] if f["severity"] == s) for s in RANK}
    return {"folder": str(folder), "counts": counts, "groups": groups, "skipped_targets": skipped}


def format_steps(steps: list[dict]) -> str:
    parts = []
    for s in steps:
        psnr = "inf" if s["psnr"] is None else f"{s['psnr']:.1f}dB"
        parts.append(f"{s['frames'][0]}->{s['frames'][1]}: mean={s['mean_diff']:.2f} psnr={psnr}")
    return ", ".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="LARP_CAPTURE folder")
    ap.add_argument("--frame", type=int, help="only this frame")
    ap.add_argument("--compare", type=Path, metavar="FOLDER", help="a second capture of the same frame")
    ap.add_argument("--sequence", action="store_true", help="check targets across consecutive frames")
    ap.add_argument("--psnr", type=float, default=40.0, help="compare: PSNR in dB below which a target differs")
    ap.add_argument("--max-diff", type=int, default=64, help="compare: max channel difference above which a target differs")
    ap.add_argument("--presented", action="store_true", help="read Neo's final frame-N.png captures only")
    ap.add_argument("--all", action="store_true", help="list unflagged targets too")
    ap.add_argument("--json", action="store_true", help="include every target")
    args = ap.parse_args()
    if args.sequence and args.compare is not None:
        ap.error("--sequence cannot be combined with --compare")
    if args.sequence and args.frame is not None:
        ap.error("--sequence cannot be combined with --frame")
    for folder in (args.folder, args.compare):
        if folder is not None and not folder.is_dir():
            ap.error(f"not a folder: {folder}")
    try:
        if args.sequence:
            result = sequence(args.folder, args.presented)
        elif args.compare:
            result = compare(args.folder, args.compare, args.frame, args.psnr, args.max_diff, args.presented)
        else:
            result = check(args.folder, args.frame, args.presented)
    except (OSError, ValueError) as error:
        ap.error(str(error))
    if args.json:
        print(json.dumps(result, indent=2, default=str))
        return
    if args.sequence:
        counts = result["counts"]
        print(f"{len(result['groups'])} groups   {counts['error']} errors   {counts['warn']} warnings   {counts['info']} info")
        if result["skipped_targets"]:
            print(f"{result['skipped_targets']} targets skipped in runs shorter than {MIN_SEQUENCE_FRAMES} frames")
        rows = sorted(result["groups"], key=lambda g: (min((RANK[f["severity"]] for f in g["flags"]), default=3),
                                                       g["frames"][0], g["indices"][0], g["resource"]))
        for g in rows:
            if not g["flags"] and not args.all:
                continue
            span = f"frames {g['frames'][0]}-{g['frames'][-1]}"
            if args.presented:
                name = f"presented {g['width']}x{g['height']} {span}"
            else:
                name = (f"{g['resource']} {g['width']}x{g['height']} f{g['format']} "
                        f"(png {g['png_size'][0]}x{g['png_size'][1]}) {span}")
            if not g["flags"]:
                print(f"ok     {name}")
            for f in g["flags"]:
                print(f"{f['severity']:6} {name}   {f['kind']}: {f['message']}")
            print(f"       steps: {format_steps(g['steps'])}")
        return
    if args.compare:
        for text in result["findings"]:
            print(f"finding: {text}")
        first = result["first_divergence"]
        print("first divergence: " + (f"frame {first['frame']} target {first['index']:02}" if first else "none"))
        print(" frame  index   max   mean    psnr   status")
        for row in result["targets"]:
            if "max_diff" not in row:
                print(f"{row['frame']:6} {row['index']:6}                        {row['status']}")
                continue
            psnr = "inf" if row["psnr"] is None else f"{row['psnr']:.1f}"
            print(f"{row['frame']:6} {row['index']:6} {row['max_diff']:5} {row['mean_diff']:6.2f} {psnr:>7}   {row['status']}")
        return
    counts = result["counts"]
    print(f"{len(result['targets'])} targets   {counts['error']} errors   {counts['warn']} warnings   {counts['info']} info")
    rows = sorted(result["targets"], key=lambda t: (min((RANK[f["severity"]] for f in t["flags"]), default=3),
                                                    t["frame"], t["index"]))
    for t in rows:
        if not t["flags"] and not args.all:
            continue
        name = f"frame {t['frame']} target {t['index']:02} {t['width']}x{t['height']} f{t['format']}"
        if args.presented:
            name = f"frame {t['frame']} presented {t['width']}x{t['height']}"
        op = f"   [{t['label']['first_op']}]" if t["label"] else ""
        if not t["flags"]:
            print(f"ok     {name}{op}")
        for f in t["flags"]:
            print(f"{f['severity']:6} {name}   {f['message']}{op}")


if __name__ == "__main__":
    main()
