#!/usr/bin/env python3
"""The device rows of this receipt: what an M1 does with the accumulator binary point.

    device_rows.py make DIR      compile the packages with build/mil-hwxc (any host)
    device_rows.py run DIR OUT   run each package three times and save the fp16 outputs (M1, libane)

y = x W^T with x [1, 256] and a constant W [256, 256], so output n adds the 256 products x[k] * W[n][k]. Hold the lock
of the Neural Engine around `run`. There is no reference check here: most rows are meant to differ.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "research")]

K = N = 256
POINTS = [None, 4, 8, 12, 15, 16, 17, 18, 19, 20, 21, 22, 24, 26, 28, 31]
HEADER = "[buildInfo = dict<string, string>({})]"
# One row of W each, the rest zero, with x all ones. The limit at B = 20 is 2048.
OVERFLOW = {"P": [2048], "M": [-2048], "PM": [2048, -2048], "MP": [-2048, 2048], "p": [1024] * 3, "m": [-1024] * 3,
            "pm": [1024] * 3 + [-1024] * 3, "mp": [-1024] * 3 + [1024] * 3, "alt": [1024, -1024] * 3, "e": [2047],
            "f": [1024, 1023], "g": [1024, 1024, -1], "h": [-1024] * 2, "i": [-1024, -1024, -1]}


def fp16(value: float) -> float:
    return struct.unpack("<e", struct.pack("<e", value))[0]


def orders() -> list[list[float]]:
    """2048, -2048 and 254 ones of both signs (sum 126), in five orders."""
    ones = [1.0 if i % 4 else -1.0 for i in range(K - 2)]
    half = len(ones) // 2
    return [[2048.0, *ones, -2048.0], [*ones, 2048.0, -2048.0], [2048.0, -2048.0, *ones], [-2048.0, *ones, 2048.0],
            [*ones[:half], 2048.0, *ones[half:], -2048.0]]


def make(out: Path) -> None:
    import mint_oracles as om

    def build(name: str, mil: str, x: list[float], w: list[list[float]]) -> None:
        row = out / name
        row.mkdir(parents=True)
        (row / "model.mil").write_text(mil)
        (row / "weights.bin").write_bytes(om.aligned_blob(struct.pack(f"<{K * N}e", *(v for line in w for v in line))))
        (row / "x.fp16").write_bytes(struct.pack(f"<{K}e", *x))
        subprocess.run([str(ROOT / "build/mil-hwxc"), "--mil", str(row / "model.mil"), "--model-root", str(row),
                        "--output", str(row / "pkg"), "--target", "H13", "--format", "anec"],
                       check=True, stdout=subprocess.DEVNULL)

    def program(bits: int | None) -> str:
        mil = om.matmul(K, N, 1, True)["mil"]
        return mil if bits is None else mil.replace(HEADER, f"{HEADER[:-1]}, ANEBinaryPoint = int32({bits})]")

    def pair(first: int, second: int) -> str:
        kind = om.tensor_type((1, K))
        weight, _, _ = om.weight_constant("w", (N, K))
        call = "matmul(transpose_x = f, transpose_y = t, x = {}, y = w)"
        return om.program(f"{kind} x", [
            'bool f = const()[name = string("f"), val = bool(false)];',
            'bool t = const()[name = string("t"), val = bool(true)];', weight,
            f'{kind} a = {call.format("x")}[name = string("a"), ANEBinaryPoint = int32({first})];',
            f'{kind} y = {call.format("a")}[name = string("y"), ANEBinaryPoint = int32({second})];'], "y")

    rng = random.Random(334)
    x = [fp16(rng.gauss(0, 1)) for _ in range(K)]
    w = [[fp16(rng.gauss(0, 1) / math.sqrt(K)) for _ in range(K)] for _ in range(N)]
    ones, five = [1.0] * K, orders()
    tiny, tiny_w = [2.0 ** -10] * K, [[2.0 ** -10] * K] * N
    rows = [[*map(float, v), *[0.0] * (K - len(v))] for v in OVERFLOW.values()]
    for bits in POINTS:
        tag = "default" if bits is None else f"b{bits:02d}"
        build(f"orders-{tag}", program(bits), ones, [five[n % 5] for n in range(N)])
        build(f"sweep-{tag}", program(bits), x, w)
        build(f"tiny-{tag}", program(bits), tiny, tiny_w)
    for first, second in ((16, 16), (20, 16), (16, 24), (20, 24), (24, 24)):
        build(f"pair-{first}-{second}", pair(first, second), tiny, tiny_w)
    for bits in (16, 20):
        build(f"over-b{bits}", program(bits), ones, [rows[n % len(rows)] for n in range(N)])
    reference = [math.fsum(a * b for a, b in zip(x, line)) for line in w]
    (out / "sweep-reference.json").write_text(json.dumps(reference))


def run(rows: Path, out: Path) -> None:
    import h13_run_linux as runner
    from research import inspect_anec

    out.mkdir(parents=True)
    adapter = runner.LibANEAdapter(runner.DEFAULT_LIBANE)
    for row in sorted(path for path in rows.iterdir() if (path / "pkg").is_dir()):
        package = (row / "pkg").resolve()
        manifest, _ = inspect_anec.load_package(package)
        tensors, seen = manifest["tensors"], []
        for _ in range(3):
            middle, regions = {}, {}
            for index in manifest["dispatchPlan"]:
                program, buffers = runner._program_inputs(manifest, tensors, {"x": (row / "x.fp16").read_bytes()}, middle, index)
                anec = inspect_anec.local_file(package, program["file"], program["bytes"])
                data = adapter.execute(anec, buffers, [binding["allocationBytes"] for binding in program["outputs"]])
                runner._collect_outputs(tensors, program, data, middle, regions)
            (output,) = runner._unpack_outputs(manifest, regions, runner._logical_outputs(tensors)).values()
            seen.append(output)
        (out / f"{row.name}.fp16").write_bytes(seen[0])
        print(row.name, hashlib.sha256(seen[0]).hexdigest(), "repeats equal" if len(set(seen)) == 1 else "REPEATS DIFFER", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["make"] and len(sys.argv) == 3:
        make(Path(sys.argv[2]))
    elif sys.argv[1:2] == ["run"] and len(sys.argv) == 4:
        run(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        sys.exit(__doc__)
