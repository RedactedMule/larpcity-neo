"""Check offline mesh and pixel pairs before activating them in a fresh directory."""
import argparse
from pathlib import Path
import re
import struct
import subprocess
import tempfile



def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def unpack(data, key):
    from blake3 import blake3

    require(len(data) >= 136 and data[:32] == key and blake3(data[:-32]).digest() == data[-32:], "pair checksum")
    end = 40 + int.from_bytes(data[32:40], "little")
    pair = (data[40:end], data[end:-32])
    for shader in pair:
        require(shader.startswith(b"DXBC") and len(shader) == int.from_bytes(shader[24:28], "little"), "container")
    return pair


def identity(stages):
    from blake3 import blake3

    digest = blake3()
    for item in (b"neo.mesh-pair.v1", *stages):
        digest.update(struct.pack("<Q", len(item)))
        digest.update(item)
    return digest.digest()


def signature(shader, kind):
    count = struct.unpack_from("<I", shader, 28)[0]
    for i in range(count):
        offset = struct.unpack_from("<I", shader, 32 + 4 * i)[0]
        if shader[offset:offset + 4] != kind:
            continue
        size = struct.unpack_from("<I", shader, offset + 4)[0]
        data = shader[offset + 8:offset + 8 + size]
        result = {}
        for row in range(struct.unpack_from("<I", data)[0]):
            _, start, index, system, dtype, reg, mask, used = struct.unpack_from("<6I2B", data, 8 + row * 32)
            name = data[start:data.index(b"\0", start)].decode("ascii").upper()
            key = name, index
            require(key not in result and 0 < mask < 16, "unsupported signature")
            result[key] = (mask, used, reg, system, dtype)
        return result
    raise ValueError("missing signature")


REF = re.compile(r"%(\d+)\b")
IO = re.compile(r"@dx\.op\.(?:loadInput|attributeAtVertex|storeVertexOutput)\.\w+\(i32 \d+, i32 (\d+), i32 0, i8 (\d+),")


def graph(dxc, path, pixel, before, after, packed):
    text = subprocess.check_output([dxc, "-dumpbin", str(path)], text=True, timeout=30)
    meta = {"!" + k: v.split(", ") for k, v in re.findall(r"^!(\d+) = !\{(.*)\}$", text, re.M)}
    entry = next(v for v in meta.values() if len(v) >= 3 and v[1] == '!"main"')
    ids = {}
    for field in meta[meta[entry[2]][0 if pixel else 1]]:
        v = meta[field]
        ids[int(v[0][4:])] = v[1][2:-1].upper(), int(meta[v[4]][0][4:])
    # Normalize only renamed signature elements and retained components.
    # Reject unfamiliar I/O, missing definitions and changes to control flow.
    defs = {0: "B0"}
    block = 0
    roots = []
    for raw in text.splitlines():
        if raw.startswith("; <label>:"):
            block += 1
            defs[int(raw.split(":")[1].split()[0])] = f"B{block}"
            continue
        if not raw.startswith("  "):
            continue
        line = raw.strip().split("  ;")[0]
        if not line or line.startswith(";"):
            continue
        op = IO.search(line)
        if op:
            key = ids[int(op[1])]
            column = int(op[2])
            if key not in after:
                require(not pixel and not packed and before[key][1] == 0, "live output removed")
                continue
            if key in before and before[key] != after[key]:
                mask, used = before[key][:2]
                live = used >> ((mask & -mask).bit_length() - 1)
                if packed:
                    column = [i for i in range(4) if live & (1 << i)][column]
                elif not live & (1 << column):
                    require(not pixel, "live read removed")
                    continue
            line = line[:op.start(1)] + repr(key) + line[op.end(1):op.start(2)] + str(column) + line[op.end(2):]
        elif any(s in line for s in ("@dx.op.loadInput.", "@dx.op.attributeAtVertex.", "@dx.op.storeVertexOutput.")):
            raise ValueError("unrecognized stage interface")
        if line.startswith("%"):
            name, expr = line.split(" = ", 1)
            defs[int(name[1:])] = block, expr
            if op and pixel:
                roots.append((block, expr))
        else:
            roots.append((block, line))
    write = "@dx.op.storeOutput." if pixel else "@dx.op.storeVertexOutput."
    require(any(write in s for _, s in roots), "missing observable output")

    # Traverse dependencies from observable writes, reads and branches.
    # First-use order keeps back edges and ignores register numbering.
    order = {}
    pending = []

    def rename(match):
        reg = int(match[1])
        if reg not in order:
            order[reg] = len(pending)
            pending.append(reg)
        return f"V{order[reg]}"

    result = [(b, REF.sub(rename, expr)) for b, expr in roots]
    for reg in pending:
        value = defs[reg]
        result.append(value if isinstance(value, str) else (value[0], REF.sub(rename, value[1])))
    return result


def check(path, temp, dxc):
    target = path.with_suffix("")
    key = bytes.fromhex(target.stem)
    original = unpack(path.with_suffix(".original").read_bytes(), key)
    require(key == identity(original), "original translation identity")
    data = path.read_bytes()
    linked = unpack(data, key)
    before, after = (signature(stages[1], b"ISG1") for stages in (original, linked))
    require(after.keys() <= before.keys(), "new input")
    for k, value in before.items():
        if after.get(k) == value:
            continue
        mask, used, reg, system, dtype = value
        require(not system and not k[0].startswith("SV_") and not (used & ~mask), "system or invalid input")
        if not used:
            require(k not in after, "unexpected unused input")
        else:
            narrow = ((1 << used.bit_count()) - 1) * (mask & -mask)
            require(after.get(k) == (narrow, narrow, reg, system, dtype), "packed input mismatch")
    outputs = [signature(stages[0], b"OSG1") for stages in (original, linked)]
    require(outputs[1].keys() <= outputs[0].keys(), "new mesh output")
    for k, value in outputs[0].items():
        if k not in before or before[k] == after.get(k):
            require(outputs[1].get(k) == value, "unexpected mesh signature change")
        elif k not in after:
            require(k not in outputs[1], "unmatched removed field")
        else:
            new = outputs[1][k]
            require(new[0] == after[k][0] and new[2:] == value[2:], "unmatched packed field")
    for stage in (0, 1):
        graphs = []
        for packed, code in enumerate((original[stage], linked[stage])):
            temp.write_bytes(code)
            graphs.append(graph(dxc, temp, bool(stage), before, after, packed))
        require(graphs[0] == graphs[1], "pixel graph" if stage else "mesh graph")
    counts = [sum(v[0].bit_count() for v in s.values()) for s in outputs]
    return target.name, data, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dxc", required=True)
    args = parser.parse_args()
    paths = sorted(args.candidates.glob("*.pair.candidate"))
    if not paths:
        parser.error("no candidates")
    try:
        import blake3  # Required for the runtime pair identity and payload digest.
    except ImportError:
        parser.error("install the Python blake3 package before verifying pairs")
    args.output.mkdir()
    saved = old = new = 0
    with tempfile.TemporaryDirectory() as temp:
        for path in paths:
            try:
                name, data, counts = check(path, Path(temp) / "shader.dxil", args.dxc)
            except (ValueError, IndexError, KeyError, StopIteration, struct.error, subprocess.SubprocessError) as e:
                print("skip", path.name, e)
                continue
            with (args.output / name).open("xb") as out:
                out.write(data)
            saved += 1
            old += counts[0]
            new += counts[1]
    print(f"accepted={saved}/{len(paths)} mesh_output_components={old}->{new}")
    return 0 if saved else 1


if __name__ == "__main__":
    raise SystemExit(main())
