#!/usr/bin/env python3
"""Generate the OPEN-par-2 MIL probe corpus: the Parakeet TDT decoder + joint
network op census, one .mil per (aten op, decoder shape).

Decoder structure (from overlay/tools/coreml/vulkan_decoder_step.py):
  embedding[token_id*640] -> [640]
  LSTM x2: in [1280]=emb640+h640 -> GEMV [1280x2560]+bias -> sigmoid/tanh gates
           -> cell update mul/add/mul -> h[640]
  projector: h2 [640] -> GEMV [640x640]+bias -> pj[640]
  joint: relu(encoder[frame][640] + pj) -> GEMV [640x8198]+bias -> logits[8198]
  argmax over logits[0:8193] (token) and logits[8193:8198] (duration)

Each program is input-only: --model-root is an empty directory, so the result
isolates op+shape legality, not weight packing.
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

def t(op, name, dims, operands):
    ops = ", ".join(f"{k} = {v}" for k, v in operands)
    return (f"tensor<fp16, {shape(dims)}> {name} = {op}({ops})"
            f"[name = string(\"{name}\")];")

def iconst(name, val):
    return f"int32 {name} = const()[name = string(\"{name}\"), val = int32({val})];"

cases = {}

# --- aten.embedding: token table read [8193,640] -> [640]; no gather op exists
# in the MIL vocabulary -> nearest form is slice_by_index on the table axis.
cases["embed_slice_8193x640"] = (
    "aten.embedding", "table[8193,640] row via slice_by_index",
    mil(["tensor<int32, [4]> bi = const()[name = string(\"bi\"), val = tensor<int32, [4]>([0, 42, 0, 0])];",
         "tensor<int32, [4]> ei = const()[name = string(\"ei\"), val = tensor<int32, [4]>([8193, 43, 640, 1])];",
         "tensor<fp16, [1, 1, 640, 1]> y = slice_by_index(x = tbl, begin = bi, end = ei)[name = string(\"y\")];"],
        [("tbl", [8193, 640, 1, 1])], ["y"]))

# --- aten.matmul / aten.addmm GEMVs, exact decoder shapes ---
for nm, (m, k, n), aten in [
    ("lstm_l0_gemv", (1, 1280, 2560), "aten.addmm"),
    ("lstm_l1_gemv", (1, 1280, 2560), "aten.addmm"),
    ("projector",    (1, 640, 640),   "aten.addmm"),
    ("joint_head",   (1, 640, 8198),  "aten.addmm"),
    ("joint_vocab",  (1, 640, 8193),  "aten.matmul"),
    ("joint_dur",    (1, 640, 5),     "aten.matmul"),
]:
    lines = [t("matmul", "mm", [m, n], [("transpose_x", "f"), ("transpose_y", "f"), ("x", "a"), ("y", "w")])]
    ins = [("a", [m, k]), ("w", [k, n])]
    if aten == "aten.addmm":
        lines.append(t("add", "y", [m, n], [("x", "mm"), ("y", "bias")]))
        ins.append(("bias", [n]))
    else:
        lines[-1] = lines[-1].replace("mm", "y", 1)
    cases[nm] = (aten, f"[{m},{k}]x[{k},{n}]" + ("+bias" if aten=="aten.addmm" else ""),
                 mil(lines, ins, ["y"]))

# --- LSTM gate activations: sigmoid x3, tanh x1 per layer, shapes [1,2560] fused / [1,640] per-gate ---
for op in ("sigmoid", "tanh"):
    for dims in ([1, 2560], [1, 640]):
        nm = f"{op}_{'x'.join(map(str,dims))}"
        cases[nm] = (f"aten.{op}", f"{shape(dims)} gate",
                     mil([t(op, "y", dims, [("x", "a")])], [("a", dims)], ["y"]))

# --- cell update: c = f*c + i*g ; h = o*tanh(c)  (all same-shape elementwise [1,640]) ---
dims = [1, 640]
cases["cell_update_640"] = (
    "aten.mul+aten.add", "c=f*c+i*g on [1,640]",
    mil([t("mul", "fc", dims, [("x", "gf"), ("y", "gc")]),
         t("mul", "ig", dims, [("x", "gi"), ("y", "gg")]),
         t("add", "y", dims, [("x", "fc"), ("y", "ig")])],
        [("gf", dims), ("gc", dims), ("gi", dims), ("gg", dims)], ["y"]))
cases["hidden_out_640"] = (
    "aten.mul+aten.tanh", "h=o*tanh(c) on [1,640]",
    mil([t("tanh", "tc", dims, [("x", "c")]),
         t("mul", "y", dims, [("x", "o"), ("y", "tc")])],
        [("o", dims), ("c", dims)], ["y"]))

# --- joint: relu(encoder[frame]+pj) [640] + [1,640,1,1] {c,1,1} form ---
cases["joint_add_relu_640"] = (
    "aten.add+aten.relu", "relu(enc[640]+pj[640])",
    mil([t("add", "s", [1, 640], [("x", "e"), ("y", "pj")]),
         t("relu", "y", [1, 640], [("x", "s")])],
        [("e", [1, 640]), ("pj", [1, 640])], ["y"]))
cases["joint_relu_c11"] = (
    "aten.relu", "relu [1,640,1,1] {c,1,1}",
    mil([t("relu", "y", [1, 640, 1, 1], [("x", "a")])],
        [("a", [1, 640, 1, 1])], ["y"]))
cases["joint_add_relu_c11"] = (
    "aten.add+aten.relu", "[1,640,1,1] add then relu",
    mil([t("add", "s", [1, 640, 1, 1], [("x", "e"), ("y", "pj")]),
         t("relu", "y", [1, 640, 1, 1], [("x", "s")])],
        [("e", [1, 640, 1, 1]), ("pj", [1, 640, 1, 1])], ["y"]))

# --- argmax probes: no argmax op in vocabulary; nearest reduce (reduce_max)
#     over the vocab slice, and slice_by_index for the duration tail [8198]->[5] ---
cases["argmax_vocab_rmax"] = (
    "aten.argmax(vocab)", "reduce_max over [1,8193] (nearest form; argmax absent)",
    mil(["tensor<int32, [1]> ax = const()[name = string(\"ax\"), val = tensor<int32, [1]>([1])];",
         "bool kd = const()[name = string(\"kd\"), val = bool(false)];",
         "tensor<fp16, [1, 1]> y = reduce_max(x = a, axes = ax, keep_dims = kd)[name = string(\"y\")];"],
        [("a", [1, 8193])], ["y"]))
cases["dur_slice_8198_5"] = (
    "aten.slice(duration)", "[1,8198] -> [1,5] tail via slice_by_index",
    mil(["tensor<int32, [4]> bi = const()[name = string(\"bi\"), val = tensor<int32, [4]>([0, 8193, 0, 0])];",
         "tensor<int32, [4]> ei = const()[name = string(\"ei\"), val = tensor<int32, [4]>([1, 8198, 1, 1])];",
         "tensor<fp16, [1, 5, 1, 1]> y = slice_by_index(x = a, begin = bi, end = ei)[name = string(\"y\")];"],
        [("a", [1, 8198, 1, 1])], ["y"]))
cases["dur_argmax_rmax"] = (
    "aten.argmax(duration)", "reduce_max over [1,5]",
    mil(["tensor<int32, [1]> ax = const()[name = string(\"ax\"), val = tensor<int32, [1]>([1])];",
         "bool kd = const()[name = string(\"kd\"), val = bool(false)];",
         "tensor<fp16, [1, 1]> y = reduce_max(x = a, axes = ax, keep_dims = kd)[name = string(\"y\")];"],
        [("a", [1, 5])], ["y"]))

# --- one whole-step chain: emb+add -> lstm gemv -> sigmoid gate -> cell -> joint logits ---
# the smallest end-to-end TDT emission step as one program
dims1280 = [1, 1280]
cases["step_chain_l0"] = (
    "aten chain L0", "emb640+h640 -> GEMV+bias -> sigmoid",
    mil([t("matmul", "mm", [1, 2560], [("transpose_x", "f"), ("transpose_y", "f"), ("x", "a"), ("y", "w")]),
         t("add", "mmb", [1, 2560], [("x", "mm"), ("y", "bias")]),
         t("sigmoid", "y", [1, 2560], [("x", "mmb")])],
        [("a", dims1280), ("w", [1280, 2560]), ("bias", [2560])], ["y"]))


# --- {c,1,1} channel-first variants: H18's decoded elementwise form ---
d11 = [1, 640, 1, 1]
for op in ("mul", "add", "sigmoid", "tanh"):
    nm = f"{op}_c11"
    if op in ("mul", "add"):
        cases[nm] = (f"aten.{op}", f"{shape(d11)} same-shape",
                     mil([t(op, "y", d11, [("x", "a"), ("y", "b")])],
                         [("a", d11), ("b", d11)], ["y"]))
    else:
        cases[nm] = (f"aten.{op}", f"{shape(d11)}",
                     mil([t(op, "y", d11, [("x", "a")])], [("a", d11)], ["y"]))
cases["cell_update_c11"] = (
    "aten.mul+aten.add", "c=f*c+i*g on [1,640,1,1]",
    mil([t("mul", "fc", d11, [("x", "gf"), ("y", "gc")]),
         t("mul", "ig", d11, [("x", "gi"), ("y", "gg")]),
         t("add", "y", d11, [("x", "fc"), ("y", "ig")])],
        [("gf", d11), ("gc", d11), ("gi", d11), ("gg", d11)], ["y"]))
cases["joint_add_c11"] = (
    "aten.add", "enc+pj on [1,640,1,1]",
    mil([t("add", "y", d11, [("x", "e"), ("y", "pj")])],
        [("e", d11), ("pj", d11)], ["y"]))

with open(OUT.parent / "cases.tsv", "w") as fh:
    for nm, (aten, desc, text) in cases.items():
        (OUT / f"{nm}.mil").write_text(text)
        fh.write(f"{nm}\t{aten}\t{desc}\n")
print(f"{len(cases)} cases -> {OUT}")
