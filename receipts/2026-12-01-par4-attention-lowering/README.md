# OPEN-par-4 — Parakeet attention lowering probe: aten.matmul / aten.bmm / aten.addmm → M6 ANE

2026-12-01, lane w7Y. Question: which of Parakeet's attention matmul shapes
the `mil-hwxc` compiler accepts when targeting the M6's ANE (t8152 / G18G).
This re-runs and extends the w98 probe (branch `w98/par4-attention-probe`,
2026-11-29, base `e2ec861`) at head `b859866`, which is past the H18G
matmul/linear lowering landings (#61 tiled matmul + bias-free linear, #62
add + biased linear). Compilation is host-side; no ANE device needed.

Two compiler targets cover the M6's silicon:

- `H18` — `generation.v = "H18"` per `omarchy-ane/data/ane-soc/t8152.json`;
  emits `.hwx` through the `ANEH14Compiler` parity path.
- `H18G` — the G-stepping target; emits the `.anep` program package the
  `ane/h18` loader and M6 firmware take (`soc: T8152` in the manifest),
  and is where the post-#61 matmul envelope lives. Requires `--input` for
  the runtime operand.

## Headline

**H18: unchanged from w98 — all 44 input-only cases refuse** with the same
diagnostic (`h18.outside-parity-envelope`, rc=65, zero artifacts). The H18
envelope is still elementwise/unary/scalar-constant only.

**H18G: the same input-only corpus also fails 44/44** — but with the new
envelope's error: `h18g.unsupported-program` ("lowers one fp16 matmul or
biased/bias-free linear whose reduction is 256 and whose columns tile by
256"; the two-op mm+add addmm chains instead hit "lowers one fp16 add of
same-shape tensors tiling by 256" — the decomposed broadcast-bias add is
not a same-shape add).

**H18G const-weight form: a real envelope exists.** When the second
operand is a `BLOBFILE` const and the runtime operand arrives via
`--input` (the form the M6 loader actually runs), the measured acceptance
boundary at `b859866` is:

| constraint | boundary (measured) | refusal diagnostic |
|---|---|---|
| dtype | fp16 only | (all probes fp16) |
| op | `matmul` rank-N x rank-2 const-w, or `linear` (+bias blob) | rank>2 *weight*: "requires a constant rank-2 fp16 weight matching its transpose flag" |
| reduction K | **= 256 exactly** | "requires an fp16 x whose last dimension is 256" |
| columns N | **multiple of 256** | "requires the result's last dimension to tile by 256" |
| rows × columnTiles | **≤ 64 programs** | "emits at most 64 programs per package" |
| rank | x may be rank-2/3/4 — batch dims flatten to `rows` | — |
| bias (addmm) | via `linear(bias=blob)` — one add pack per tile | missing blob: `ane.model.missing-blob` |

Passing cells (rc=0, `.anep` artifacts + `mil-hwxc.h18g-anep-package.v1`
manifest): matmul `[M,256]x[256,N]` for M∈{1,2,8,32}, N∈{256,512,1024}
with M×N/256 ≤ 64; linear `[8,256]→[512,256]` bias-free and biased (the
addmm map, 16+16 packs); bmm `[2,8,256]x[256,256]` and `x[256,512]`
(16 and 32 programs — batch flattens); rank-4 `[1,2,8,256]x[256,512]`
(32 programs).

Edge cases on the boundary: `M=32,N=512` compiles at exactly 64 programs;
`M=33` refuses on the cap. `bmm [8,32,256]` (256 rows) refuses on the cap,
not on rank — batched-x support exists but is row-capped. A rank-3
*weight* refuses outright.

**No Parakeet attention shape fits either target.** The conformer
projections carry K∈{512,1024}; Q@Kᵀ reduces over d∈{64,128}; P@V
reduces over the sequence axis. None hits K=256, and at s=375 the row
count exceeds the 64-program cap regardless — every `par_*` and `qk/pv`
case fails on the x-last-dim or program-cap diagnostic.

## Per-op result matrix

| aten op | H18 (input-only, 44 cases) | H18G (input-only) | H18G (const-weight, 34 cases) |
|---|---|---|---|
| `aten.matmul` 2-D | all FAIL `h18.outside-parity-envelope` | all FAIL `h18g.unsupported-program` (needs const w + K=256 + N%256) | PASS iff K=256, N%256=0, M×⌈N/256⌉≤64 |
| `aten.matmul` transpose flags | all FAIL same | all FAIL same | (envelope identical — `transpose_y` accepted inside it) |
| `aten.bmm` rank-3 | all FAIL same | all FAIL same | PASS iff flattened rows×tiles ≤ 64; rank-3 w refuses |
| `aten.matmul` 4-D attention | all FAIL same | all FAIL same | rank-4 x flattens and passes inside the envelope; every real Parakeet geometry refuses (K∈{64,128,s} ≠ 256) |
| `aten.addmm` | all FAIL same | FAIL — decomposed `add` leg wants same-shape add | PASS as `linear` + bias blob inside the same K/N/program envelope |

## Interpretation for the Parakeet slice

The blocker moved: it is no longer "no matmul template on the M6 target"
— H18G has one, device-proven as ANEP packs. The blockers are now
dimensional: K must equal the 256-reduction matvec tile, and a whole
encoder layer's projections (K=1024/512, M=375) overshoot both
constraints. The next unit of work is a decoded K-tiled matmul form for
H18G (reduction tiling beyond 256, or a decompose of K=1024 into 4×
K=256 partials plus a same-shape add tree — which itself only accepts
the elementwise-add envelope, also tiled by 256).

## Provenance

- Compiler: `/tmp/par4/build/mil-hwxc`, built in worktree
  `w7Y/par4-attention-probe` from `origin/main` @ `b859866`
  (clang++-15, GNUstep toolchain).
- Corpus A/B: `gen_mils.py` → `mil/*.mil`, the 44 input-only cases of
  `cases-w98.tsv` (byte-identical generator to w98's probe for exact
  comparability). Stage A `--target H18`, stage B `--target H18G` with
  `--input` = zeros sized to the first tensor argument.
- Corpus C: `gen_h18g_mils.py` → `h18g/<case>/` (model.mil + weights.bin
  const blob + bias.bin where named + x.fp16 `--input`), `cases-h18g.tsv`.
- Runner: `run_probe.sh`; raw results: `results.tsv` (122 rows) +
  `stageC.tsv`; run log: `probe-run.log`.
- Command shape: `mil-hwxc --mil CASE.mil --model-root DIR --output OUT
  --target H18|H18G [--input x.fp16]`.
