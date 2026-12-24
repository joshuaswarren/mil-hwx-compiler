#!/usr/bin/env python3
"""Sweep Apple's private `ANEBinaryPoint` MIL attribute and diff the task streams.

`program(1.3) [ANEBinaryPoint = int32(B)]` sets the binary point of the ANE's
fixed-point accumulator for a whole program (paoloanzn/ane-native#26). The
compiler has to store B somewhere in each task descriptor. This probe compiles
one graph per (case, target, B), diffs each result against the same graph
without the attribute, and records only the decoded words that moved, so the
register, the bit range and the layers it reaches come from the data.

No Apple HWX bytes are retained. Run on a Mac with the oracle tool:

    python3 mint_binary_point_probes.py --local --oracle-tool PATH --output OUT.json
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mint_oracles as om  # noqa: E402
from h13_td import diff_tasks  # noqa: E402

BUILD_INFO = "[buildInfo = dict<string, string>({})]"
FULL_SWEEP = [*range(-1, 33), 63, 64]
SHORT_SWEEP = [4, 6, 12, 16, 20, 31]
ALL_TARGETS = tuple(om.SUBTYPES)


def with_program_binary_point(mil: str, bits: int | None) -> str:
    """The same program with `ANEBinaryPoint` added to its header attributes."""
    if bits is None:
        return mil
    if mil.count(BUILD_INFO) != 1:
        raise ValueError("program header has no single buildInfo attribute")
    return mil.replace(
        BUILD_INFO, BUILD_INFO[:-1] + f", ANEBinaryPoint = int32({bits})]")


def runtime_matmul(name: str, rows: int, inner: int, columns: int,
                   tail: list[str] | None = None, result: str = "y") -> dict[str, Any]:
    x = om.tensor_type((1, 1, rows, inner))
    z = om.tensor_type((1, 1, inner, columns))
    y = om.tensor_type((1, 1, rows, columns))
    body = [
        'bool f = const()[name = string("f"), val = bool(false)];',
        f'{y} y = matmul(transpose_x = f, transpose_y = f, x = x, y = z)[name = string("y")];',
        *(line.replace("$Y", y) for line in tail or []),
    ]
    return om.case(name, "binary_point", {
        "kind": "runtime_matmul", "rows": rows, "inner": inner, "columns": columns,
    }, om.program(f"{x} x, {z} z", body, result))


def constant_matmul(name: str, op_attribute: str = "") -> dict[str, Any]:
    """Runtime by constant matmul; `op_attribute` goes on the matmul itself."""
    item = om.matmul(256, 256, 1, True)
    mil = item["mil"]
    if op_attribute:
        mil = mil.replace('[name = string("product")]',
                          f'[{op_attribute}, name = string("product")]')
    return om.case(name, "binary_point", {
        "kind": "constant_matmul", "rows": 1, "inner": 256, "columns": 256,
        "op_attribute": op_attribute or None,
    }, mil, item["weights"], item["weights_description"])


def constant_pair() -> dict[str, Any]:
    """Two constant matmuls in series: does one B reach both task groups?"""
    kind = om.tensor_type((1, 256))
    weight, elements, description = om.weight_constant("w", (256, 256))
    body = [
        'bool f = const()[name = string("f"), val = bool(false)];',
        'bool t = const()[name = string("t"), val = bool(true)];', weight,
        f'{kind} a = matmul(transpose_x = f, transpose_y = t, x = x, y = w)[name = string("a")];',
        f'{kind} y = matmul(transpose_x = f, transpose_y = t, x = a, y = w)[name = string("y")];',
    ]
    return om.case("mm_const_pair", "binary_point", {"kind": "constant_pair"},
                   om.program(f"{kind} x", body, "y"), elements, description)


def int8_convolution() -> dict[str, Any]:
    """A 1x1 convolution with int8 weights (another kernel format)."""
    item = om.convolution(1, 64, 64, 8, False)
    old, _ = om.blobfile("w", (64, 64, 1, 1))
    payload = bytes((index % 251 + 1) & 0x7F for index in range(64 * 64))
    new = (f'{om.tensor_type((64, 64, 1, 1))} w = constexpr_affine_dequantize()'
           '[axis = int32(0), name = string("w"), quantized_data = '
           'tensor<int8, [64, 64, 1, 1]>(BLOBFILE(path = '
           'string("@model_path/weights.bin"), offset = uint64(64))), '
           'scale = fp16(0x1p-3), zero_point = int8(0)];')
    if item["mil"].count(old) != 1:
        raise AssertionError("convolution weight constant moved")
    return om.case("conv_k1_int8", "binary_point", {"kind": "int8_conv"},
                   item["mil"].replace(old, new), om.aligned_blob(payload),
                   {"storage": "BLOBFILE", "dtype": "int8", "scale": "0x1p-3"})


def cases() -> list[dict[str, Any]]:
    scale = [
        'fp16 s = const()[name = string("s"), val = fp16(0x1p-3)];',
        '$Y o = mul(x = y, y = s)[name = string("o")];',
    ]
    relu = ['$Y o = relu(x = y)[name = string("o")];']
    full = [runtime_matmul("mm_rt_64", 64, 64, 64)]
    short = [
        runtime_matmul("mm_rt_640", 640, 640, 640),
        runtime_matmul("mm_rt_64_scale", 64, 64, 64, scale, "o"),
        runtime_matmul("mm_rt_64_relu", 64, 64, 64, relu, "o"),
        constant_matmul("mm_const_256"),
        constant_pair(),
        om.convolution(1, 64, 64, 8, False),
        om.convolution(3, 64, 64, 8, False),
        int8_convolution(),
        om.binary_runtime("add", (1, 64, 8, 8)),
        om.binary_runtime("mul", (1, 64, 8, 8)),
        om.unary("relu", 64),
        om.unary("tanh", 64),
        om.normalization("softmax", (1, 64, 8, 8)),
    ]
    for item in full:
        item["sweep"] = FULL_SWEEP
    for item in short:
        item["sweep"] = SHORT_SWEEP
    # The attribute on one operation instead of the program. The sweep value is
    # already in the MIL, so the only run is the unmodified program.
    per_op = constant_matmul("mm_const_256_op_attribute", "ANEBinaryPoint = int32(20)")
    per_op["sweep"] = []
    return [*full, *short, per_op]


def compile_once(mil: str, weights: Any, target: str, tool: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="mil-hwx-bp-") as root:
        capture, compiled = Path(root, "capture"), Path(root, "compiled")
        capture.mkdir()
        compiled.mkdir()
        (capture / "model.mil").write_text(mil)
        if isinstance(weights, int):
            weights = om.blob(om.half_payload(weights))
        (capture / "weights.bin").write_bytes(weights or b"")
        result = subprocess.run(
            [str(tool), str(capture), str(compiled), target],
            capture_output=True, text=True, check=False,
            timeout=om.COMPILE_TIMEOUT_SECONDS)
        hwx = compiled / "model.hwx"
        if result.returncode or not hwx.is_file():
            text = (result.stderr or result.stdout).strip().replace(root, "TMP")
            return {"error": text[:400] or f"exit {result.returncode}"}
        try:
            return {"error": None, **om.parse_hwx(hwx.read_bytes(), target)}
        except ValueError as error:
            return {"error": f"decode: {error}"}


def compare(base: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
    """Which decoded words of `other` differ from `base`."""
    left, right = base["task_descriptors"], other["task_descriptors"]
    result: dict[str, Any] = {
        "same_hwx": base["hwx_sha256"] == other["hwx_sha256"],
        "tasks": len(right),
        "same_constants": (base["constant_section"]["sha256"]
                           == other["constant_section"]["sha256"]),
        "same_kernel": ((base["kernel_section"] or {}).get("sha256")
                        == (other["kernel_section"] or {}).get("sha256")),
    }
    if len(left) != len(right):
        result["task_count_changed"] = [len(left), len(right)]
        return result
    result["changes"] = [
        {"task": index, **change}
        for index, (a, b) in enumerate(zip(left, right))
        for change in diff_tasks(a, b)]
    return result


def run(args: argparse.Namespace) -> int:
    tool = Path(args.oracle_tool)
    selected = [item for item in cases()
                if not args.case or fnmatch.fnmatch(item["name"], args.case)]
    if args.list:
        for item in selected:
            print(item["name"], 1 + len(item["sweep"]), "compiles per target")
        return 0
    if not tool.is_file():
        print(f"oracle tool not found: {tool}", file=sys.stderr)
        return 2
    records = []
    for item in selected:
        for target in args.targets:
            base = compile_once(item["mil"], item["weights"], target, tool)
            record = {
                "case": item["name"], "target": target, "mil": item["mil"],
                "weights": item["weights_description"],
                "baseline": base, "sweep": {},
            }
            for bits in item["sweep"]:
                other = compile_once(with_program_binary_point(item["mil"], bits),
                                     item["weights"], target, tool)
                if base["error"] or other["error"]:
                    record["sweep"][str(bits)] = {"error": other["error"]}
                else:
                    record["sweep"][str(bits)] = {"error": None, **compare(base, other)}
            records.append(record)
            moved = sorted({change.get("address", f"header[{change.get('index')}]")
                            for entry in record["sweep"].values()
                            for change in entry.get("changes", [])})
            rejected = [b for b, entry in record["sweep"].items() if entry["error"]]
            print(f"{item['name']:28} {target} baseline="
                  f"{'ok' if not base['error'] else 'REJECTED'} moved={moved} "
                  f"rejected={rejected}", flush=True)
    output = {
        "schema": "mil-hwx/binary-point-sweep/v1",
        "attribute": "program ANEBinaryPoint = int32(B)",
        "tool_sha256": hashlib.sha256(tool.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "platform": platform.platform(),
        "source_commit": args.source_commit,
        "records": records,
    }
    Path(args.output).write_text(json.dumps(output, indent=1, sort_keys=True) + "\n")
    return 0


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--local", action="store_true", required=True)
    parser.add_argument("--targets", nargs="+", choices=ALL_TARGETS, default=list(ALL_TARGETS))
    parser.add_argument("--oracle-tool", default=om.DEFAULT_TOOL)
    parser.add_argument("--output", default="binary-point-sweep.json")
    parser.add_argument("--case")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--source-commit", default=om.source_commit())
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_arguments()))
