#!/usr/bin/env python3
"""Generate the OPEN-par-4 MIL probe corpus: one .mil per (aten op, shape).

aten.matmul -> MIL matmul (rank-2, transpose flag variants)
aten.bmm    -> MIL matmul (rank-3 batched)
aten.matmul 4-D attention -> MIL matmul (rank-4, Q@K^T and P@V forms)
aten.addmm  -> MIL matmul + broadcast add

Each program is input-only (no weight files): --model-root points at an
empty directory, so the result isolates the op+shape legality, not weight
packing.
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

def mm(name, x, xs, y, ys, tx="f", ty="f"):
    return (f"tensor<fp16, {shape([xs[-2], ys[-1]])}> {name} = "
            f"matmul(transpose_x = {tx}, transpose_y = {ty}, x = {x}, y = {y})"
            f"[name = string(\"{name}\")];")

cases = {}

# aten.matmul 2-D: square + projection shapes (Parakeet d_model 1024/512)
for m, k, n in [(64,64,64),(128,128,128),(256,256,256),(512,512,512),
                (1024,1024,1024),(2048,2048,2048),
                (512,1024,1024),(1024,1024,4096),(1024,4096,1024),
                (1,1024,1024),(64,1024,1024),(8,128,128),
                (100,128,64),(37,64,96)]:  # non-pow2 seq/head dims
    nm = f"mm_{m}x{k}x{n}"
    cases[nm] = ("aten.matmul", f"[{m},{k}]x[{k},{n}]",
                 mil([mm("y","a",[m,k],"b",[k,n])],
                     [("a",[m,k]),("b",[k,n])], ["y"]))

# transpose flag variants
for tx, ty in [("t","f"),("f","t"),("t","t")]:
    nm = f"mm_t{tx}{ty}_128"
    cases[nm] = ("aten.matmul", f"transpose_x={tx},transpose_y={ty} [128,128]",
                 mil([mm("y","a",[128,128],"b",[128,128],tx,ty)],
                     [("a",[128,128]),("b",[128,128])], ["y"]))

# aten.bmm rank-3
for b, m, k, n in [(1,64,64,64),(4,64,64,64),(8,128,64,128),(16,256,64,256),
                   (32,64,64,64),(8,512,128,512)]:
    nm = f"bmm_{b}x{m}x{k}x{n}"
    cases[nm] = ("aten.bmm", f"[{b},{m},{k}]x[{b},{k},{n}]",
                 mil([mm("y","a",[b,m,k],"b",[b,k,n])],
                     [("a",[b,m,k]),("b",[b,k,n])], ["y"]))

# 4-D attention matmuls, Parakeet conformer heads (h=8, d=64 or 128)
for h, s, d in [(8,64,64),(8,128,64),(8,256,64),(8,512,64),
                (8,64,128),(8,128,128),(8,256,128),(16,256,64)]:
    # Q@K^T: x=[1,h,s,d], y=[1,h,d,s] (pre-transposed input)
    nm = f"qk4d_h{h}s{s}d{d}"
    cases[nm] = ("aten.matmul(attn)", f"[1,{h},{s},{d}]x[1,{h},{d},{s}]",
                 mil([mm("y","a",[1,h,s,d],"b",[1,h,d,s])],
                     [("a",[1,h,s,d]),("b",[1,h,d,s])], ["y"]))
    # P@V: x=[1,h,s,s], y=[1,h,s,d]
    nm = f"pv4d_h{h}s{s}d{d}"
    cases[nm] = ("aten.matmul(attn)", f"[1,{h},{s},{s}]x[1,{h},{s},{d}]",
                 mil([mm("y","a",[1,h,s,s],"b",[1,h,s,d])],
                     [("a",[1,h,s,s]),("b",[1,h,s,d])], ["y"]))

# Q@K^T via transpose_y flag instead of pre-transposed operand
cases["qk4d_tyflag_h8s128d64"] = (
    "aten.matmul(attn)", "transpose_y=true [1,8,128,64]x[1,8,128,64]",
    mil([mm("y","a",[1,8,128,64],"b",[1,8,128,64],"f","t")],
        [("a",[1,8,128,64]),("b",[1,8,128,64])], ["y"]))

# aten.addmm: mm + broadcast bias add
for m, k, n in [(64,512,512),(128,1024,1024),(256,1024,4096),(37,64,96)]:
    nm = f"addmm_{m}x{k}x{n}"
    lines = [mm("mm","a",[m,k],"w",[k,n]),
             f"tensor<fp16, {shape([m,n])}> y = add(x = mm, y = bias)[name = string(\"y\")];"]
    cases[nm] = ("aten.addmm", f"[{m},{k}]x[{k},{n}]+bias[{n}]",
                 mil(lines, [("a",[m,k]),("w",[k,n]),("bias",[n])], ["y"]))

for nm, (aten, desc, src) in sorted(cases.items()):
    (OUT / f"{nm}.mil").write_text(src)
    print(f"{nm}\t{aten}\t{desc}")
