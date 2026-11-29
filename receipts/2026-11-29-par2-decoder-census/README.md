# OPEN-par-2 — Parakeet TDT decoder + joint-network op census (H18 / M6)

Date: 2026-11-29. Lane: w98. Card: `OPEN-par-2`.
Provenance: `mil-hwxc` built from `origin/main` @ `72567b1` on this host
(clang++-15 + GNUstep); probe target `--target H18` (M6/t8152 = H18 per the
SoC table). No device required — compile-time legality only.

## What was enumerated

The decoder/joint op surface comes from `omarchy-mlx`
`overlay/tools/coreml/vulkan_decoder_step.py` — the fused custom-kernel TDT
step that runs on Vulkan today:

| stage | aten ops | shapes |
|---|---|---|
| token embedding | aten.embedding (table row) | table [8193, 640] -> [640] |
| LSTM x2 input | aten.addmm GEMV | [1,1280] x [1280,2560] + bias |
| LSTM gates | aten.sigmoid x3, aten.tanh x1 | [1,2560] fused / [1,640] per gate |
| cell update | aten.mul, aten.add | c=f*c+i*g, h=o*tanh(c) on [1,640] |
| projector | aten.addmm GEMV | [1,640] x [640,640] + bias |
| joint pre-act | aten.add, aten.relu | relu(enc[640]+pj[640]) |
| joint head | aten.addmm GEMV | [1,640] x [640,8198] + bias |
| token pick | aten.argmax | over logits[0:8193] |
| duration pick | aten.slice + aten.argmax | logits[8193:8198] -> argmax[5] |

`_VOCAB = 8193`, `_JOINT_OUT = 8198` (vocab + 5 duration classes); argmax is
host-side today.

## Result: 1/26 ops compile on H18

| class | cases | H18 verdict |
|---|---|---|
| matmul/addmm GEMVs (all six shapes) | 6 | FAIL `h18.outside-parity-envelope` — no matmul template at all |
| sigmoid/tanh gates ([1,2560], [1,640], [1,640,1,1]) | 6 | FAIL — not in the decoded unary set |
| elementwise mul/add tensor×tensor ([1,640] and [1,640,1,1]) | 5 | FAIL — decoded binary elementwise takes a scalar-const or {c,1,1}-broadcast operand only (par-3/par-6) |
| **relu [1,640,1,1] {c,1,1}** | 1 | **PASS** — unary relu in the channel-first decoded form |
| embedding row (slice_by_index), duration tail slice | 2 | FAIL — no layout/slice ops in the envelope |
| argmax nearest forms (reduce_max [1,8193], [1,5]) | 2 | FAIL — no reduce ops; no argmax op exists in the MIL vocabulary |
| end-to-end L0 chain (GEMV+bias+sigmoid) | 1 | FAIL — refused at the first op |
| misc (relu[1,640] row, relu+add c11 chain) | 3 | FAIL |

Full grid: `results-H18.tsv`. H16G contrast arm (`results-H16G.tsv`):
all 26 cases fail with distinct diagnostics (`illegal-square-matmul-form`,
`unsupported-task-sequence`, `illegal-binary-alu-form`,
`illegal-reduction-form`) — the corpus is valid MIL that reaches each
target's encoder; the H18 wall is its empty decoded envelope, not the input.

## Census verdict

The TDT decoder+joint is ~0% lowerable to H18 today. The blocker list, in
priority order for any future H18 template work:

1. **matmul/GEMV template** — six call sites per emitted token (2 LSTM GEMVs,
   projector, joint, + duration/logit splits). Same blocker as par-4 (the
   encoder attention path). One H18 matmul form unblocks both.
2. **Gate activations** — sigmoid/tanh absent from the decoded unary set;
   only relu passed (and only at {c,1,1}).
3. **Binary elementwise** — c=f*c+i*g needs tensor×tensor mul/add; decoded
   forms currently require a scalar-const or broadcast operand.
4. **Gather + argmax** — neither exists in the MIL op vocabulary (nearest
   forms refuse); embedding row and greedy pick stay host-side regardless.

## Files

- `gen_mils.py`, `cases.tsv`, `mil/*.mil` — corpus
- `run_probe.sh` — `mil-hwxc --mil CASE --model-root empty --target T` per row
- `results-H18.tsv`, `results-H16G.tsv` — grids
- `out-H18-joint_relu_c11/` — the one compiled artifact
