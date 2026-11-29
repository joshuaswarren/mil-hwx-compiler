#!/usr/bin/env python3
"""Generate the OPEN-par-6 MIL probe corpus: one .mil per (aten op, shape).

aten.layer_norm -> MIL layer_norm(x, axes, epsilon[, gamma, beta])
aten.rms_norm   -> MIL square -> reduce_mean -> add(eps) -> rsqrt -> mul(x) [-> mul(w)]
aten.batch_norm -> inference: folded affine mul+add (and the statistics form)

Also: affine/broadcast controls so the matrix separates "normalize op missing"
from "broadcast/reduce stage missing". Input-only programs; --model-root is an
empty directory, so results isolate op+shape legality.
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
            f"{body}\n  }} -> ({ret});\n}}\n")

def t(op, name, dims, operands):
    ops = ", ".join(f"{k} = {v}" for k, v in operands)
    return (f"tensor<fp16, {shape(dims)}> {name} = {op}({ops})"
            f"[name = string(\"{name}\")];")

def axes_const(name, vals):
    return (f"tensor<int32, [{len(vals)}]> {name} = const()"
            f"[name = string(\"{name}\"), val = tensor<int32, [{len(vals)}]>([{', '.join(map(str, vals))}])];")

def fp_const(name, val):
    return (f"tensor<fp16, [1]> {name} = const()"
            f"[name = string(\"{name}\"), val = tensor<fp16, [1]>([{val}])];")

cases = {}

# --- aten.layer_norm, direct op ---
ln_shapes = [
    ([1, 512], [1]), ([1, 1024], [1]), ([2, 1024], [1]),
    ([8, 128, 1024], [2]), ([4, 16, 1024], [2]),
    ([1, 512, 1, 1], [1]),          # the h13 layer_norm form
    ([2, 37, 96], [2]),             # non-pow2
    ([8, 128, 64, 64], [2, 3]),     # multi-axis norm
]
for dims, axes in ln_shapes:
    nm = "layernorm_" + "x".join(str(d) for d in dims) + "_a" + "-".join(map(str, axes))
    lines = [axes_const("axes", axes),
             t("layer_norm", "y", dims, [("x", "a"), ("axes", "axes"), ("epsilon", "fp32(0.00001)")])]
    cases[nm] = ("aten.layer_norm", f"{shape(dims)} axes={axes}",
                 mil(lines, [("a", dims)], ["y"]))

# layer_norm with affine gamma/beta (named inputs, broadcast over leading dims)
dims = [8, 128, 1024]
nm = "layernorm_affine_8x128x1024"
cases[nm] = ("aten.layer_norm(affine)", f"{shape(dims)} axes=[2] + gamma/beta",
             mil([axes_const("axes", [2]),
                  t("layer_norm", "y", dims, [("x", "a"), ("axes", "axes"),
                    ("gamma", "g"), ("beta", "b"), ("epsilon", "fp32(0.00001)")])],
                 [("a", dims), ("g", [1024]), ("b", [1024])], ["y"]))

# --- aten.rms_norm: square -> reduce_mean -> add(eps) -> rsqrt -> mul(x) [-> mul(w)] ---
for dims, axes in [([1, 1024], [1]), ([8, 128, 1024], [2]), ([2, 37, 96], [2])]:
    red = dims[:]
    for a in axes: red[a] = 1
    nm = "rmsnorm_" + "x".join(str(d) for d in dims) + "_a" + "-".join(map(str, axes))
    lines = [
        axes_const("axes", axes), "bool kd = const()[name = string(\"kd\"), val = bool(true)];",
        fp_const("eps", "0.00001"),
        t("square", "sq", dims, [("x", "a")]),
        (f"tensor<fp16, {shape(red)}> ms = reduce_mean(x = sq, axes = axes, keep_dims = kd)"
         "[name = string(\"ms\")];"),
        t("add", "mse", red, [("x", "ms"), ("y", "eps")]),
        t("rsqrt", "rs", red, [("x", "mse")]),
        t("mul", "y", dims, [("x", "a"), ("y", "rs")]),
    ]
    cases[nm] = ("aten.rms_norm", f"{shape(dims)} axes={axes}",
                 mil(lines, [("a", dims)], ["y"]))

# rms_norm with weight: ... -> mul(w)
dims, axes = [8, 128, 1024], [2]
red = dims[:]; red[2] = 1
nm = "rmsnorm_w_8x128x1024"
cases[nm] = ("aten.rms_norm(weight)", f"{shape(dims)} axes=[2] + weight",
             mil([axes_const("axes", axes), "bool kd = const()[name = string(\"kd\"), val = bool(true)];",
                  fp_const("eps", "0.00001"),
                  t("square", "sq", dims, [("x", "a")]),
                  (f"tensor<fp16, {shape(red)}> ms = reduce_mean(x = sq, axes = axes, keep_dims = kd)"
                   "[name = string(\"ms\")];"),
                  t("add", "mse", red, [("x", "ms"), ("y", "eps")]),
                  t("rsqrt", "rs", red, [("x", "mse")]),
                  t("mul", "n", dims, [("x", "a"), ("y", "rs")]),
                  t("mul", "y", dims, [("x", "n"), ("y", "w")])],
                 [("a", dims), ("w", [1024])], ["y"]))

# --- aten.batch_norm ---
# (a) folded inference affine: y = x * s + b — what export usually emits
for dims, ax in [([8, 128, 1024], 2), ([1, 512, 1, 1], 1)]:
    nm = "batchnorm_affine_" + "x".join(str(d) for d in dims)
    cases[nm] = ("aten.batch_norm(folded)", f"{shape(dims)} affine x*s+b",
                 mil([t("mul", "sc", dims, [("x", "a"), ("y", "s")]),
                      t("add", "y", dims, [("x", "sc"), ("y", "b")])],
                     [("a", dims), ("s", [dims[ax]]), ("b", [dims[ax]])], ["y"]))
# (b) statistics form: reduce_mean over batch dims -> normalize
dims = [8, 128, 1024]
red = [1, 1, 1024]
nm = "batchnorm_stats_8x128x1024"
cases[nm] = ("aten.batch_norm(stats)", f"{shape(dims)} reduce over [0,1]",
             mil([axes_const("axes", [0, 1]), "bool kd = const()[name = string(\"kd\"), val = bool(true)];",
                  fp_const("eps", "0.00001"),
                  (f"tensor<fp16, {shape(red)}> mu = reduce_mean(x = a, axes = axes, keep_dims = kd)"
                   "[name = string(\"mu\")];"),
                  t("square", "sq", dims, [("x", "a")]),
                  (f"tensor<fp16, {shape(red)}> va = reduce_mean(x = sq, axes = axes, keep_dims = kd)"
                   "[name = string(\"va\")];"),
                  t("sub", "vv", red, [("x", "va"), ("y", "mu")]),
                  t("add", "ve", red, [("x", "vv"), ("y", "eps")]),
                  t("rsqrt", "rs", red, [("x", "ve")]),
                  t("sub", "c", dims, [("x", "a"), ("y", "mu")]),
                  t("mul", "y", dims, [("x", "c"), ("y", "rs")])],
                 [("a", dims)], ["y"]))

# --- controls: broadcast ALU (does the envelope take [C] over [B,T,C]?), square unary ---
controls = {
    "ctl_mul_bc_1024":   ([t("mul", "y", [8, 128, 1024], [("x", "a"), ("y", "w")])],
                          [("a", [8, 128, 1024]), ("w", [1024])], ["y"]),
    "ctl_add_bc_1024":   ([t("add", "y", [8, 128, 1024], [("x", "a"), ("y", "w")])],
                          [("a", [8, 128, 1024]), ("w", [1024])], ["y"]),
    "ctl_mul_scalar":    ([fp_const("h", "0.5"),
                          t("mul", "y", [1, 1024], [("x", "a"), ("y", "h")])],
                          [("a", [1, 1024])], ["y"]),
    "ctl_square_1024":   ([t("square", "y", [1, 1024], [("x", "a")])],
                          [("a", [1, 1024])], ["y"]),
    "ctl_rsqrt_1024":    ([t("rsqrt", "y", [1, 1024], [("x", "a")])],
                          [("a", [1, 1024])], ["y"]),
}
for nm, (lines, inputs, outs) in controls.items():
    cases[nm] = ("control", nm, mil(lines, inputs, outs))

with open(OUT.parent / "cases.tsv", "w") as fh:
    for nm, (aten, desc, text) in cases.items():
        (OUT / f"{nm}.mil").write_text(text)
        fh.write(f"{nm}\t{aten}\t{desc}\n")
print(f"{len(cases)} cases -> {OUT}")
