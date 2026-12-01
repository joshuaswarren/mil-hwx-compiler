#!/usr/bin/env python3
"""OPEN-par-4 stage C corpus: H18G const-weight forms.

H18G's decoded envelope (#61/#62, landed after the w98 input-only probe)
requires the second operand as a const BLOBFILE and reads the runtime
operand from --input. Each case emits a model-root directory with
weights.bin / bias.bin blobs and x.fp16 (the --input file), plus the
.mil. cases-h18g.tsv records case, aten op, shape, and x element count.

Matmul sweep fixes two dims and sweeps the third to find the envelope
boundary; linear is the addmm map (weight[out,in] + optional bias);
bmm/4-D check whether batched ranks lower at all; par_* cases are the
real Parakeet attention geometries in const-weight form.
"""
import struct
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "h18g")
ROOT.mkdir(parents=True, exist_ok=True)


def shape(dims):
    return "[" + ", ".join(str(d) for d in dims) + "]"


def blob(payload):
    header = bytearray(128)
    struct.pack_into("<II", header, 0, 1, 2)
    struct.pack_into("<IIQQ", header, 64, 0xDEADBEEF, 1, len(payload), 128)
    return header + payload


def write_weights(root, elems, name="weights.bin"):
    (root / name).write_bytes(blob(
        struct.pack(f"<{elems}e", *(((7 * i + 5) % 61 - 30) / 64
                                    for i in range(elems)))))


def write_input(root, elems, name="x.fp16"):
    (root / name).write_bytes(struct.pack(
        f"<{elems}e", *(((29 * i + 13) % 251 - 125) / 128
                        for i in range(elems))))


def mil_matmul(x_dims, w_dims, y_dims, transpose_y="f"):
    return f"""program(1.3)
[buildInfo = dict<string, string>({{}})]
{{
  func main<ios18>(tensor<fp16, {shape(x_dims)}> x) {{
    bool f = const()[name = string("f"), val = bool(false)];
    bool t = const()[name = string("t"), val = bool(true)];
    tensor<fp16, {shape(w_dims)}> w = const()[name = string("w"), val = tensor<fp16, {shape(w_dims)}>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64(64)))];
    tensor<fp16, {shape(y_dims)}> y = matmul(transpose_x = f, transpose_y = {transpose_y}, x = x, y = w)[name = string("y")];
  }} -> (y);
}}
"""


def mil_linear(x_dims, w_dims, y_dims, bias=False, bias_blob=True):
    bop = f"""tensor<fp16, [{w_dims[0]}]> b = const()[name = string("b"), val = tensor<fp16, [{w_dims[0]}]>(BLOBFILE(path = string("@model_path/bias.bin"), offset = uint64(64)))];
    """ if bias else ""
    barg = "bias = b, " if bias else ""
    return f"""program(1.3)
[buildInfo = dict<string, string>({{}})]
{{
  func main<ios18>(tensor<fp16, {shape(x_dims)}> x) {{
    {bop}tensor<fp16, {shape(w_dims)}> w = const()[name = string("w"), val = tensor<fp16, {shape(w_dims)}>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64(64)))];
    tensor<fp16, {shape(y_dims)}> y = linear({barg}weight = w, x = x)[name = string("y")];
  }} -> (y);
}}
"""


cases = {}


def matmul(name, x, w, ty="f"):
    # y = x @ w (broadcast batch): leading dims of x, last dim of w
    y = list(x[:-1]) + [w[-1]]
    cases[name] = ("aten.matmul", f"{shape(x)}x{shape(w)} const-w",
                   mil_matmul(x, w, y, ty), x)


def linear(name, x, w, bias=False, bias_blob=True):
    # linear weight is [out, in]; y last dim = w[0]
    cases[name] = ("aten.addmm" if bias else "aten.addmm(bias-free)",
                   f"{shape(x)} linear w{shape(w)}" + (" +bias" if bias else ""),
                   mil_linear(x, w, list(x[:-1]) + [w[0]], bias, bias_blob), x)


# K (reduction) sweep — the proven kernel is the 256 matvec
for k in (64, 128, 256, 512, 1024):
    matmul(f"cwg_m8_k{k}_n512", [8, k], [k, 512])
# N (columns) sweep — tiles of 256
for n in (64, 128, 256, 384, 512, 1024):
    matmul(f"cwg_m8_k256_n{n}", [8, 256], [256, n])
# M (rows) sweep — the package cap is 64 programs (rows x column tiles)
for m in (1, 2, 8, 32, 33, 64, 256, 375):
    matmul(f"cwg_m{m}_k256_n512", [m, 256], [256, 512])
# rank-3 batched matmul, const w — batch flattens to rows under the cap
matmul("cwg_bmm_8x32x256x256", [8, 32, 256], [256, 256])
matmul("cwg_bmm_2x8x256x256", [2, 8, 256], [256, 256])
matmul("cwg_bmm_2x8x256x512", [2, 8, 256], [256, 512])
matmul("cwg_mm4d_1x2x8x256x512", [1, 2, 8, 256], [256, 512])
# 4-D attention const-K/V — Parakeet geometries and a K=256 rank-4 probe
matmul("cwg_qk4d_h8s128d64", [1, 8, 128, 64], [1, 8, 64, 128])
matmul("cwg_pv4d_h8s128d64", [1, 8, 128, 128], [1, 8, 128, 64])
matmul("cwg_qk4d_h8s64d256n512", [1, 8, 64, 256], [1, 8, 256, 512])
matmul("cwg_r3_m8_k256_n512", [1, 8, 256], [1, 256, 512])
# linear / addmm boundary
linear("cwg_lin_m8_k256_n512", [8, 256], [512, 256])
linear("cwg_addmm_m8_k256_n512", [8, 256], [512, 256], bias=True)
linear("cwg_addmm_m8_k256_n512_noblob", [8, 256], [512, 256],
       bias=True, bias_blob=False)
linear("cwg_lin_m8_k512_n256", [8, 512], [256, 512])
linear("cwg_lin_m8_k256_n384", [8, 256], [384, 256])
# Parakeet real shapes in const-weight form (d_model 1024)
matmul("par_proj_k1024_n512", [375, 1024], [1024, 512])
matmul("par_proj_k512_n1024", [375, 512], [512, 1024])
matmul("par_attnqkv_k1024_n3072", [375, 1024], [1024, 3072])
matmul("par_ffn_k1024_n4096", [375, 1024], [1024, 4096])

for name, (aten, desc, src, x_dims) in sorted(cases.items()):
    d = ROOT / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.mil").write_text(src)
    w_elems = 0
    for line in src.splitlines():
        if "weights.bin" in line:
            ws = line.split("tensor<fp16, [")[1].split("]")[0]
            w_elems = eval("*".join(f"({t.strip()})" for t in ws.split(",")))
            break
    write_weights(d, w_elems)
    if "bias.bin" in src and not name.endswith("_noblob"):
        n_out = int(src.split("bias.bin")[0].rsplit("[", 1)[1].split("]")[0])
        (d / "bias.bin").write_bytes(blob(struct.pack(
            f"<{n_out}e", *((i % 17 - 8) / 32 for i in range(n_out)))))
    x_elems = 1
    for dim in x_dims:
        x_elems *= dim
    write_input(d, x_elems)
    print(f"{name}\t{aten}\t{desc}\t{x_elems}")
