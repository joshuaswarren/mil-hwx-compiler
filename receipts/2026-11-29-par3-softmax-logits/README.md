# OPEN-par-3 — Parakeet softmax/logits lowering probe: aten.softmax / aten.log_softmax / aten.cross_entropy → M6 ANE (H18)

2026-11-29, lane w98. Question: which of Parakeet's softmax-family forms the
`mil-hwxc` compiler accepts when targeting the M6's ANE generation.

The M6 (t8152 / j873g) is H18 by the SoC table
(`omarchy-ane/data/ane-soc/t8152.json`: `generation.v = "H18"`, source S2
hw-chip-map). `mil-hwxc --target H18` emits `.hwx` through the `ANEH14Compiler`
parity path. Compilation is host-side; no ANE device is needed — the M6 has no
`/dev/accel` node on its current boot anyway (receipts/2026-11-29-ane-workspace-budget).

## Headline

**Every softmax-family form is refused on H18 — 22 of 22 cases.** The
refusal localizes to two missing template families:

1. The `softmax` high-level op is not in H18's decoded envelope — all 9
   direct softmax shapes, both log_softmax chains (softmax→log), and all
   three cross_entropy expansions stop at legalize on `not 'softmax'`,
   `rc=65`, `artifact_bytes=0`.
2. Softmax cannot be decomposed around it: the manual expansion
   (reduce_max → sub → exp → reduce_sum → reciprocal → mul) stops at the
   first reduce — `not 'reduce_max'`. The reduce and the `exp`/`log`/
   `reciprocal` unary ops are *also* outside the envelope
   (`ctl_exp`/`ctl_log`/`ctl_recip` fail with the envelope diagnostic).

## Per-op result matrix (all `--target H18`, fp16)

| aten op | MIL form | cases | result |
|---|---|---|---|
| `aten.softmax` | `softmax(x, axis)` — 2/3/4-D, axes on class dim, Parakeet vocab/seq shapes incl. [8,128,1024] and [1,512,1,1] | 9 | all FAIL `h18.outside-parity-envelope` (`not 'softmax'`) |
| `aten.log_softmax` | `softmax` → `log` | 3 | all FAIL, same diagnostic |
| `aten.cross_entropy` | `softmax` → `log` → `mul(onehot)` → `reduce_sum` → `mul(-1)` | 3 | all FAIL, same diagnostic |
| manual softmax chain | `reduce_max` → `sub` → `exp` → `reduce_sum` → `reciprocal` → `mul` | 2 | all FAIL at `reduce_max` |
| control `add`, `sub` | elementwise binary | 2 | **PASS** — `compiled target=H18 artifacts=1 format=hwx` |
| control `exp`, `log`, `reciprocal` | unary LUT | 3 | FAIL `h18.outside-parity-envelope` (H18 supports only the decoded fp16 elementwise, scalar-constant, and unary parity envelope) |
| control `reduce_sum/mean/max` | `axes` + `keep_dims` | 3 | FAIL `h18.outside-parity-envelope` (`not 'reduce_*'`) |

## The envelope today

H18's decoded surface is: elementwise binary ALU (add/sub proven), scalar
constants, and a bounded set of decoded unary ops (softplus per head commit
#53, elu per #51 — `exp`, `log`, `reciprocal` are not among them). No
reduce ops of any kind. So:

- `softmax` fails as a name — it is a HighLevel op decomposed into
  reduce+ALU+LUT, and every decompose target except `sub`/`mul` is missing.
- `log_softmax`/`cross_entropy` fail the same way plus `log` is missing.
- The mask/select path is irrelevant — the chain never reaches it.

## Controls (H16G contrast)

The same corpus under `--target H16G` reaches planning/encoding and fails
*differently*: `h16g.encode.unsupported-task-sequence` for the softmax
chains (H16G wants a fixed decoded task list, not arbitrary softmax),
`h16g.encode.illegal-reduction-form` on bare reduces,
`h16g.schedule.sram-overflow` on the 2 MiB `[8,128,1024]` cases (planner
enforces the SRAM budget — a real shape constraint), and
`illegal-binary-alu-form` on plain `add` (H16G only accepts specific
broadcast forms). i.e. the corpus is valid MIL and the probes measure real
per-target envelopes, not a broken harness.

## Interpretation for the Parakeet slice

Class-8's output path (joint `log_softmax` over vocab, training-side
`cross_entropy`) has the same blocker shape as par-4's matmul finding: no
shape constraint to find, because no template exists. The smallest unblocks,
in order:

1. a decoded `reduce_*` form for H18 (needed by softmax *and* by any manual
   decomposition — higher leverage than a fused softmax template, since
   layer_norm, mean-pooling and logit argmax paths all need it);
2. the `exp`/`log`/`reciprocal` LUT entries alongside it (the H16G decoded
   unary set is the model);
3. then the `softmax` HighLevel op composes through the existing
   `ANEDecomposePass` for free.

## Provenance

- Compiler: `build/mil-hwxc` built in this worktree from `origin/main` @
  `e2ec861` (clang++-15, GNUstep toolchain).
- Corpus: `gen_mils.py` → `mil/*.mil`, 25 input-only programs;
  `--model-root` is an empty directory so results isolate op+shape legality.
- Runner: `run_probe.sh`; raw results: `results-H18.tsv`, `results-H16G.tsv`.
- Command shape: `mil-hwxc --mil CASE.mil --model-root EMPTY --output OUT
  --target H18`; `rc=65` = named diagnostic refuse, `rc=0` = hwx emitted.
- aten→MIL mapping: `aten.log_softmax` has no MIL op; canonical form is
  `log(softmax(x))`. `aten.cross_entropy` likewise expands to
  `softmax→log→mul(onehot)→reduce_sum→mul(-1)` — there is no `gather` op
  in the vocabulary (`lib/IR/ANEOperationGraph.mm`), so target selection is
  the one-hot multiply.
