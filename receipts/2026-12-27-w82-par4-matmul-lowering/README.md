# OPEN-par-4: Parakeet attention lowering probe — matmul / bmm / addmm at H18G (w82, 2026-12-27)

Card (Main 07:14): compile `aten.matmul`, `aten.bmm`, `aten.addmm` to the M6
ANE; record which shapes the compiler accepts. Compile-level probe at the
H18G (t8152 / M6) emit target — same scope as the par-5 activation probe; no
silicon run.

## Inputs

16 single-op fp16 MIL programs under `inputs/` (Parakeet attention family:
d_model 512, 8 heads, d_head 64). `gen_inputs.py` regenerates the BLOBFILE
weights/bias blobs and the `in.fp16` input vectors — payload content is
irrelevant to the compile verdict (all fp16 1.0 / zeros).

`matmul` is expressed as `matmul(transpose_x, transpose_y, x, y=c1)` with `y`
a rank-2 const BLOBFILE; `addmm` lowers as `linear(x, weight, bias)` per the
emitter. `bmm` is expressed two ways: two runtime inputs, and a rank-3 const
batched weight — the two shapes a lowering could plausibly emit.

Command per case:

```
python3 gen_inputs.py                       # writes inputs/<case>/{case.mil,weights.bin,bias.bin,in.fp16}
./build/mil-hwxc --target H18G --mil inputs/<case>/case.mil --model-root inputs/<case> \
  --output out-<case> --input inputs/<case>/in.fp16
```

Env flags exercised where the emitter names them:
`MIL_HWXC_H18G_FUSED_MATVEC=1` (unproven fused-pack cells),
`MIL_HWXC_H18G_EXPERIMENTAL_MATVEC=1` (K=1024 non-fused emission).

## Results — H18G

| case | program | rc | result |
|------|---------|----|--------|
| mm-k256-r1 | `matmul` x[1,256] × W[256,256] ty | 0 | PASS — `artifacts=1` |
| mm-k256-r64 | `matmul` x[1,64,256] × W[256,256] ty | 0 | PASS — `artifacts=64` (one program per row) |
| addmm-k256-bias | `linear` x[1,64,256] W[256,256] b[256] | 0 | PASS — `artifacts=128` (bias doubles programs) |
| addmm-k256-n512-bias | `linear` x[1,64,256] W[512,256] b[512] | 0 | PASS — `artifacts=256` (2 col-tiles × bias) |
| mm-k1024-r64-n512 | `matmul` x[1,64,1024] × W[512,1024] ty | 0 | PASS — `artifacts=1` (fused pack; the device-proven {64,1024,512} cell) |
| mm-k512-r64 | `matmul` x[1,64,512] × W[512,512] ty | 65 | FAIL `h18g.unsupported-program`: "H18G reduction 512 lowers only as the fused multi-row pack (rows 2, 8 or 64; set MIL_HWXC_H18G_FUSED_MATVEC=1 …)" — with flag: **PASS**, `artifacts=1` |
| mm-k1024-r8-n512 | `matmul` x[1,8,1024] × W[512,1024] ty | 65 | FAIL `h18g.unsupported-program`: "…emits an oracle-interpolated pack (set MIL_HWXC_H18G_EXPERIMENTAL_MATVEC=1…)" — with flag: **PASS**, `artifacts=1` |
| mm-k512-r512-qkv | `matmul` x[1,512,512] × W[1536,512] ty | 65 | FAIL `h18g.unsupported-program`: "H18G emits at most 1024 slot-addressed programs per package" (512 rows × 3 col-tiles = 1536) — flag unchanged |
| mm-k384-r64 | `matmul` x[1,64,384] × W[256,384] ty | 65 | FAIL `h18g.unsupported-program`: "H18G requires an fp16 x whose last dimension is 256, 512 or 1024" |
| mm-transpose-x | `matmul` x[1,256,64] W[256,256] tx=1 | 65 | FAIL `h18g.unsupported-program`: same last-dim message — the K gate reads x's declared last dim (64) before honoring `transpose_x` |
| mm-nodd-columns | `matmul` x[1,64,256] × W[257,256] ty | 65 | FAIL `h18g.unsupported-program`: "H18G requires the result's last dimension to tile by 256" |
| bmm-runtime-y | `matmul` x[8,32,64], y runtime input [8,64,32] | 65 | FAIL `h18g.unsupported-program`: "H18G lowers one fp16 matmul or biased/bias-free linear whose reduction is 256 or 1024 and whose columns tile by the pack width" |
| bmm-const-rank3 | `matmul` x[8,32,64], const y[8,64,32] | 65 | FAIL `h18g.unsupported-program`: x last-dim gate fires first (K=64) |
| bmm-const-rank3-k256 | `matmul` x[8,4,256], const y[8,64,256] | 65 | FAIL `h18g.unsupported-program`: column-tile gate fires next (N=64) |
| bmm-const-rank3-k256n256 | `matmul` x[8,4,256], const y[8,256,256] | 65 | FAIL `h18g.unsupported-program`: "H18G requires a constant rank-2 fp16 weight matching its transpose flag" — the batched-weight wall, isolated |
| addmm-k512-bias | `linear` x[1,64,512] W[512,512] b[512] | 65 | FAIL `h18g.unsupported-program`: K=512 fused-pack message; flag does NOT emit — fused cells require bias-free |

## Control — same programs at H14

| case | rc | result |
|------|----|--------|
| mm-k256-r1 / mm-k256-r64 / mm-k512-r64 / mm-k1024-r64-n512 / mm-k1024-r8-n512 | 0 | all PASS (`format=anec`, 1 artifact each) |
| addmm-k256-bias / addmm-k256-n512-bias / addmm-k512-bias | 0 | all PASS — H14 lowers biased `linear` at K=512 |
| mm-k384-r64 | 0 | PASS — H14's decoded envelope is wider than K∈{256,512,1024} |
| mm-k512-r512-qkv | 65 | FAIL `h14.outside-parity-envelope`: rows must be 1, 2, 8 or 64 |
| mm-nodd-columns | 65 | FAIL `h14.outside-parity-envelope` (named geometry list) |
| mm-transpose-x | 65 | FAIL `h14.transpose-x-unsupported` (own error name) |
| bmm-runtime-y / bmm-const-rank3 (all three) | 65 | FAIL `h14.unsupported-program`: "requires a runtime fp16 x, a constant rank-2 weight matching its transpose flag" — same batched-weight wall, named directly |

## Verdict — what the M6 ANE accepts for Parakeet attention

- **`aten.matmul` lowers** when it is a rank-2 fp16 weight-matrix multiply:
  x rank 2–4 (fp16, sole runtime input), K = last dim ∈ {256, 512, 1024},
  weight a **constant** rank-2 fp16 tensor in the `[columns,K]` layout
  (`transpose_y` semantics), output N tiling the pack width, and
  rows×col-tiles×(bias?2) ≤ 1024 programs. Linear projections (Q/K/V/O at
  d_model 512 as `[1,T,512]×[512,512]`) sit inside the envelope only through
  the fused K=512 pack at rows ∈ {2,8,64} — and only one fused cell
  ({64,1024,512}) is device-proven; the rest emit under
  `MIL_HWXC_H18G_FUSED_MATVEC=1` for bring-up.
- **`aten.addmm` lowers** as `linear` with a const rank-1 bias — but bias
  forces the per-row (non-fused) path, so K=512+bias refuses outright and
  every program slot doubles (bias eats half the 1024-program budget).
- **`aten.bmm` cannot lower at all** — attention scores/weights are runtime
  × runtime, and the emitter admits exactly one runtime input; even a
  rank-3 *constant* batched weight hits the rank-2 wall. Q×Kᵀ and A×V stay
  on the CPU/GPU path.
- Rows beyond {1,2,8,64} refuse everywhere: T=512 attention multiplies
  need per-head/per-block decomposition before the H18G path is reachable,
  and d_head 64 falls outside every target's K envelope.
- Errors are named and honest: `h18g.unsupported-program`,
  `h14.outside-parity-envelope`, `h14.transpose-x-unsupported` — the
  refusal text names the gate, which makes the lowering audit mechanical.

Compiler head: `8fe39ed` (main, includes #120 fused-matvec). Raw MIL under
`inputs/`; per-case binaries regenerate via `gen_inputs.py`; run logs and
out dirs preserved under `/tmp/par4` on the authoring CT.
