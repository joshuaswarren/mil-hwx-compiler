#!/usr/bin/env python3
"""Generate the OPEN-par-3 MIL probe corpus: one .mil per (aten op, shape).

aten.softmax       -> MIL softmax(x, axis)
aten.log_softmax   -> MIL softmax(x, axis) -> log
aten.cross_entropy -> MIL softmax -> log -> mul(onehot mask) -> reduce_sum -> mul(-1)

Also: manual softmax expansion (reduce_max/sub/exp/reduce_sum/reciprocal/mul)
with no `softmax` op, and per-op controls (add/exp/log/reduce_*) so the matrix
separates "high-level op missing" from "reduce/unary stage missing".

Each program is input-only: --model-root points at an empty directory, so the
result isolates op+shape legality, not weight packing.
"""
import sys
from pathlib import Path

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "mil")
OUT.mkdir(parents=True, exist_ok=True)

def shape(dims):
    return "[" + ", ".join(str(d) for d in dims) + "]"

def mil(lines, inputs, outs):
    decl = ", ".join(f"tensor<fp16, {shape(d)}> {n}" for n, d in inputs)
    body = "\n".join("    " + l for l in lines)
    ret = ", ".join(outs)
    return ("program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n"
            f"  func main<ios18>({decl}) {{\n"
            "    bool f = const()[name = string(\"f\"), val = bool(false)];\n"
            "    bool t = const()[name = string(\"t\"), val = bool(true)];\n"
            f"{body}\n  }} -> ({ret});\n}}\n")

def ax(axis):
    return f"int32 axis = const()[name = string(\"axis\"), val = int32({axis})];"

def softmax(name, x, dims, axis):
    return (f"tensor<fp16, {shape(dims)}> {name} = softmax(x = {x}, axis = axis)"
            f"[name = string(\"{name}\")];")

def unary(op, name, x, dims):
    return (f"tensor<fp16, {shape(dims)}> {name} = {op}(x = {x})"
            f"[name = string(\"{name}\")];")

def binary(op, name, x, y, dims):
    return (f"tensor<fp16, {shape(dims)}> {name} = {op}(x = {x}, y = {y})"
            f"[name = string(\"{name}\")];")

cases = {}

# --- aten.softmax, direct op: Parakeet vocab/seq shapes ---
sm_shapes = [
    ([1, 512], 1), ([1, 1024], 1), ([2, 1024], 1),
    ([1, 8, 1024], 2), ([8, 128, 1024], 2), ([4, 16, 1024], 2),
    ([1, 512, 1, 1], 1),            # the h13-first-run softmax form
    ([4, 8, 128, 64], 3),           # attention-probabilities shaped
    ([1, 37, 96], 2),               # non-pow2
]
for dims, axis in sm_shapes:
    nm = "softmax_" + "x".join(str(d) for d in dims) + f"_a{axis}"
    cases[nm] = ("aten.softmax", f"{shape(dims)} axis={axis}",
                 mil([ax(axis), softmax("y", "a", dims, axis)],
                     [("a", dims)], ["y"]))

# --- aten.log_softmax: softmax -> log chain ---
for dims, axis in [([1, 1024], 1), ([8, 128, 1024], 2), ([1, 37, 96], 2)]:
    nm = "logsoftmax_" + "x".join(str(d) for d in dims) + f"_a{axis}"
    cases[nm] = ("aten.log_softmax", f"{shape(dims)} axis={axis}",
                 mil([ax(axis), softmax("p", "a", dims, axis),
                      unary("log", "y", "p", dims)],
                     [("a", dims)], ["y"]))

# --- aten.cross_entropy: softmax -> log -> mul(onehot) -> reduce_sum -> mul(-1) ---
for dims, axis in [([1, 1024], 1), ([8, 1024], 1), ([8, 128, 1024], 2)]:
    red = dims[:]
    red[axis] = 1
    nm = "crossentropy_" + "x".join(str(d) for d in dims) + f"_a{axis}"
    lines = [
        ax(axis),
        f"tensor<int32, [1]> ax = const()[name = string(\"ax\"), val = tensor<int32, [1]>([{axis}])];",
        f"bool kd = const()[name = string(\"kd\"), val = bool(true)];",
        f"tensor<fp16, [1]> negone = const()[name = string(\"negone\"), val = tensor<fp16, [1]>([-1.0])];",
        softmax("p", "a", dims, axis),
        unary("log", "lp", "p", dims),
        binary("mul", "m", "lp", "mask", dims),
        (f"tensor<fp16, {shape(red)}> nll = reduce_sum(x = m, axes = ax, keep_dims = kd)"
         "[name = string(\"nll\")];"),
        (f"tensor<fp16, {shape(red)}> y = mul(x = nll, y = negone)"
         "[name = string(\"y\")];"),
    ]
    cases[nm] = ("aten.cross_entropy", f"{shape(dims)} axis={axis} onehot",
                 mil(lines, [("a", dims), ("mask", dims)], ["y"]))

# --- manual softmax expansion (no high-level op): reduce_max/sub/exp/reduce_sum/reciprocal/mul ---
for dims, axis in [([1, 512], 1), ([1, 8, 1024], 2)]:
    red = dims[:]
    red[axis] = 1
    nm = "manualsm_" + "x".join(str(d) for d in dims) + f"_a{axis}"
    lines = [
        f"tensor<int32, [1]> ax = const()[name = string(\"ax\"), val = tensor<int32, [1]>([{axis}])];",
        "bool kd = const()[name = string(\"kd\"), val = bool(true)];",
        (f"tensor<fp16, {shape(red)}> mx = reduce_max(x = a, axes = ax, keep_dims = kd)"
         "[name = string(\"mx\")];"),
        binary("sub", "c", "a", "mx", dims),
        unary("exp", "e", "c", dims),
        (f"tensor<fp16, {shape(red)}> s = reduce_sum(x = e, axes = ax, keep_dims = kd)"
         "[name = string(\"s\")];"),
        unary("reciprocal", "r", "s", red),
        binary("mul", "y", "e", "r", dims),
    ]
    cases[nm] = ("manual softmax chain", f"{shape(dims)} axis={axis}",
                 mil(lines, [("a", dims)], ["y"]))

# --- controls: isolate which interior stage the envelope lacks ---
controls = {
    "ctl_add_1024":      (["tensor<fp16, [1, 1024]> y = add(x = a, y = b)[name = string(\"y\")];"],
                          [("a", [1, 1024]), ("b", [1, 1024])], ["y"]),
    "ctl_exp_1024":      ([unary("exp", "y", "a", [1, 1024])], [("a", [1, 1024])], ["y"]),
    "ctl_log_1024":      ([unary("log", "y", "a", [1, 1024])], [("a", [1, 1024])], ["y"]),
    "ctl_recip_1024":    ([unary("reciprocal", "y", "a", [1, 1024])], [("a", [1, 1024])], ["y"]),
    "ctl_rsum_1024":     ([f"tensor<int32, [1]> ax = const()[name = string(\"ax\"), val = tensor<int32, [1]>([1])];",
                          "bool kd = const()[name = string(\"kd\"), val = bool(true)];",
                          "tensor<fp16, [1, 1]> y = reduce_sum(x = a, axes = ax, keep_dims = kd)[name = string(\"y\")];"],
                          [("a", [1, 1024])], ["y"]),
    "ctl_rmean_1024":    ([f"tensor<int32, [1]> ax = const()[name = string(\"ax\"), val = tensor<int32, [1]>([1])];",
                          "bool kd = const()[name = string(\"kd\"), val = bool(true)];",
                          "tensor<fp16, [1, 1]> y = reduce_mean(x = a, axes = ax, keep_dims = kd)[name = string(\"y\")];"],
                          [("a", [1, 1024])], ["y"]),
    "ctl_rmax_1024":     ([f"tensor<int32, [1]> ax = const()[name = string(\"ax\"), val = tensor<int32, [1]>([1])];",
                          "bool kd = const()[name = string(\"kd\"), val = bool(true)];",
                          "tensor<fp16, [1, 1]> y = reduce_max(x = a, axes = ax, keep_dims = kd)[name = string(\"y\")];"],
                          [("a", [1, 1024])], ["y"]),
    "ctl_sub_bc_1024":   ([binary("sub", "y", "a", "b", [1, 1024])],
                          [("a", [1, 1024]), ("b", [1, 1024])], ["y"]),
}
for nm, (lines, inputs, outs) in controls.items():
    cases[nm] = ("control", nm, mil(lines, inputs, outs))

with open(OUT.parent / "cases.tsv", "w") as fh:
    for nm, (aten, desc, text) in cases.items():
        (OUT / f"{nm}.mil").write_text(text)
        fh.write(f"{nm}\t{aten}\t{desc}\n")
print(f"{len(cases)} cases -> {OUT}")
