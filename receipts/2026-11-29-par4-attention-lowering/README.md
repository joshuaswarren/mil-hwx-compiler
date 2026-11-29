# OPEN-par-4 — Parakeet attention lowering probe: aten.matmul / aten.bmm / aten.addmm → M6 ANE (H18)

2026-11-29, lane w98. Question: which of Parakeet's attention matmul shapes
the `mil-hwxc` compiler accepts when targeting the M6's ANE generation.

The M6 (t8152 / j873g) is H18 by the SoC table
(`omarchy-ane/data/ane-soc/t8152.json`: `generation.v = "H18"`, source S2
hw-chip-map; H18 Kirkland firmware images confirmed unencrypted Mach-O
RTKit payloads). `mil-hwxc --target H18` emits `.hwx` through the
`ANEH14Compiler` parity path. Compilation is host-side; no ANE device is
needed — the M6 has no `/dev/accel` node on its current boot anyway
(receipts/2026-11-29-ane-workspace-budget).

## Headline

**The H18 target refuses every matmul-family shape — 44 of 44 cases,
identical diagnostic:**

```
error [h18.outside-parity-envelope]: H18 has decoded templates only for
elementwise, unary, and scalar-constant operations, not 'matmul'
```

The refusal is at legalize/envelope, before encoding — `artifact_bytes=0`,
`rc=65` on every case. H18's decoded op envelope today is elementwise,
unary, and scalar-constant only: matmul, and therefore aten.matmul,
aten.bmm, and aten.addmm in every tested shape, batching, rank, transpose
flag, and Parakeet attention form, is outside it.

## Per-op result matrix (all `--target H18`)

| aten op | forms tested | shapes | result |
|---|---|---|---|
| `aten.matmul` (2-D) | square, rectangular, projections, non-pow2 | 14 cases, 64³ – 2048² and [m,k]x[k,n] | all FAIL `h18.outside-parity-envelope` |
| `aten.matmul` transpose flags | transpose_x/y ∈ {f,t} combos | 4 cases | all FAIL, same diagnostic |
| `aten.bmm` (rank-3) | batch 1–32, square + rectangular | 6 cases | all FAIL, same diagnostic |
| `aten.matmul` 4-D attention | Q@Kᵀ `[1,h,s,d]x[1,h,d,s]`, P@V `[1,h,s,s]x[1,h,s,d]`, transpose_y flag | 16 cases, h∈{8,16}, s≤512, d∈{64,128} | all FAIL, same diagnostic |
| `aten.addmm` (mm + broadcast bias) | 2-D + `add` bias[n] | 4 cases | all FAIL, same diagnostic |

## Controls

- `add` on the same 128² fp16 tensors under `--target H18`:
  **compiles** — `compiled target=H18 artifacts=1 format=hwx`
  (`program-0.hwx` + `manifest.json`). The target works; the refusal is
  specific to the matmul family.
- Same corpus under `--target H16G` reaches deeper stages and fails with
  *different* named errors (`h16g.encode.illegal-square-matmul-form`:
  square matmul wants `fp16[1,N,N]` external tensors; `unsupported-task-sequence`
  for the attention chain) — i.e. the corpus is valid MIL, and on H16G the
  matmul envelope exists but accepts only specific decoded forms, not
  arbitrary shapes.

## Interpretation for the Parakeet slice

Class-8's attention path cannot reach the M6 ANE through `matmul` at all
today — the blocker is not a shape constraint but a missing op template on
H18. On the generated envelope the next unit of work is a decoded matmul
form for H18 (H16G's decoded square-matmul form is the model: external
`fp16[1,N,N]` operands, fixed task sequence), after which per-shape
constraints become the question this probe was meant to answer.

## Provenance

- Compiler: `/tmp/w98-par4/build/mil-hwxc` built in this worktree from
  `origin/main` @ `e2ec861` (clang++-15, GNUstep toolchain).
- Corpus: `gen_mils.py` (this dir) → `mil/*.mil`, 44 input-only programs;
  `--model-root` is an empty directory so results isolate op+shape legality.
- Runner: `run_probe.sh`; raw results: `results.tsv`; full run log:
  `probe-run.log`.
- Command shape: `mil-hwxc --mil CASE.mil --model-root EMPTY --output OUT
  --target H18`.
