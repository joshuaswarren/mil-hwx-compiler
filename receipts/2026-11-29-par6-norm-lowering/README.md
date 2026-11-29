# OPEN-par-6 — Parakeet normalization lowering probe: aten.layer_norm / aten.rms_norm / aten.batch_norm → M6 ANE (H18)

2026-11-29, lane w98. Question: which of Parakeet's normalization forms the
`mil-hwxc` compiler accepts when targeting the M6's ANE generation.

The M6 (t8152 / j873g) is H18 by the SoC table
(`omarchy-ane/data/ane-soc/t8152.json`: `generation.v = "H18"`, source S2
hw-chip-map). `mil-hwxc --target H18` emits `.hwx` through the `ANEH14Compiler`
parity path. Compilation is host-side; no ANE device is needed — the M6 has no
`/dev/accel` node on its current boot anyway (receipts/2026-11-29-ane-workspace-budget).

## Headline

**20 of 21 normalization cases refused on H18.** The one pass is
diagnostic gold: the folded batch_norm affine `x·s+b` compiles *only* in
the `[1,C,1,1] × [C]` channel-vector form — the same `{c,1,1}` decoded
shape wB2's par-5 receipt found for relu. Every last-dim, rank-matched, or
scalar broadcast fails the envelope, as does every `reduce_*` and every
unary beyond the bounded decoded set.

## Per-op result matrix (all `--target H18`, fp16)

| aten op | MIL form | cases | result |
|---|---|---|---|
| `aten.layer_norm` | `layer_norm(x, axes, epsilon)` — 2/3/4-D, single + multi-axis, Parakeet d_model=1024 shapes, +affine variant | 9 | all FAIL `h18.outside-parity-envelope` (`not 'layer_norm'`) |
| `aten.rms_norm` | `square→reduce_mean→add(eps)→rsqrt→mul` (+weight variant) — no MIL `rms_norm` op exists | 4 | all FAIL (first op `square` outside envelope) |
| `aten.batch_norm` stats form | `reduce_mean(x)`,`reduce_mean(x²)` → normalize | 1 | FAIL at `reduce_mean` |
| `aten.batch_norm` folded | `mul(x,s)+add(·,b)` affine | 2 | `[8,128,1024]×[1024]` FAIL; **`[1,512,1,1]×[512]` PASS — 2 artifacts, `format=hwx`** |

## Controls — the broadcast boundary

| case | result |
|---|---|
| `mul [1,512,1,1] × [512]` (part of the affine pass) | PASS |
| `mul [8,128,1024] × [1024]` last-dim broadcast | FAIL |
| `mul [8,128,1024] × [1,1,1024]` rank-matched broadcast | FAIL |
| `mul [8,128,64,64] × [64,64]` rank-mismatched | FAIL |
| `mul [1,512,8,8] × [512]` channel vector, spatial>1 | FAIL |
| `mul [1,1024] × [1]` scalar const | FAIL |
| `square`, `rsqrt` unary | FAIL |

So the envelope's broadcast surface is exactly the decoded `{c,1,1}`
channel-vector family (c%16==0 per wB2's relu finding) — not general
broadcast, not rank-matched broadcast, not spatial>1, not scalar-const
operands ("scalar-constant" in the diagnostic means folded constants, not
const tensor operands).

## Controls (H16G contrast)

The same corpus under `--target H16G` reaches planning/encoding and fails
differently — `h16g.encode.unsupported-task-sequence` on the norm chains,
`h16g.schedule.sram-overflow` on the ≥1 MiB cases, `illegal-binary-alu-form`
on every broadcast/scalar control. The corpus is valid MIL; the results
measure each target's real envelope.

## Interpretation for the Parakeet slice

- The conformer block's LayerNorm (over d_model on [B,T,C]) cannot lower
  on H18 by any route: the `layer_norm` HighLevel op is missing, and its
  decompose targets (`reduce_mean`, `square`, `rsqrt`) are missing too —
  same missing-template conclusion as par-3 (softmax) and par-4 (matmul).
- `rms_norm` (TDT decoder norm) is doubly blocked: no MIL op, and the
  expansion dies at `square`.
- `batch_norm` has one survivor: inference graphs that fold to channel
  affine on conv-shaped `[1,C,1,1]` tensors ride the existing envelope.
  Sequence-first `[B,T,C]` affines do not — a fold must present `{c,1,1}`
  layout to pass.
- Unblock order repeats par-3's: decoded `reduce_*` for H18 first (kills
  layer_norm, rms_norm, softmax, and batch_norm-stats all at once), then
  the missing LUT/ALU unaries (`square`, `rsqrt`, `exp`, `log`), then the
  HighLevel ops compose through `ANEDecomposePass` for free.

## Provenance

- Compiler: `build/mil-hwxc` built in this worktree from `origin/main` @
  `72567b1` (clang++-15, GNUstep toolchain).
- Corpus: `gen_mils.py` → `mil/*.mil`, 24 input-only programs;
  `--model-root` is an empty directory so results isolate op+shape legality.
- Runner: `run_probe.sh`; raw results: `results-H18.tsv`, `results-H16G.tsv`.
- Command shape: `mil-hwxc --mil CASE.mil --model-root EMPTY --output OUT
  --target H18`; `rc=65` = named diagnostic refuse, `rc=0` = hwx emitted.
- aten→MIL mapping: only `layer_norm` is a MIL op
  (`lib/IR/ANEOperationGraph.mm`); `rms_norm` probes its canonical
  expansion, `batch_norm` probes both folded-affine and statistics forms.
