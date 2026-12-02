# H13 relu at the encoder surfaces: one program instead of the 64-lane split

2026-12-02, 13-inch M1 (T8103), kernel `7.3.0-2-20261110.1-lab-ARCH`, boot `26f08840`.

## Change

Before this change, H13 had no relu template at `[1,1024,375]` or `[1,375,4096]`.
Relu rewrote to `maximum(x, 0)` and the 64-lane split: 6,000 and 24,000 programs.

Scalar `maximum`/`minimum` and `leaky_relu` at `(64,1,1)` and `(512,1,1)` carry the
silu task words byte for byte (`spell_identity.py`: 0 of 157 words differ; add, mul,
sub and real_div differ). The op lives in the constant section. The encoder-surface
silu captures use the same spell, so relu gets derived rows there and is encoded
with the scalar-maximum constants: clamp low 0, high +inf, both slopes 1.

## Device result

`run_ab.sh` on the host, one queue row, one boot, interleaved. Base = compiler at
b859866; new = this branch. Input: seed 20261202, normal x8, plus +-0, +-65504,
+-6e-8 (subnormal), +-6.1e-5 and +-1. Every pass is compared bit-exact with the fp16
reference before it counts. Raw JSON and `run.log` are in `m1-13in-20261202T154514Z/`
(host name and home path rewritten to `13-inch-M1` and `./`).

| Shape | Mode | Base programs | Base median | New median | Speedup |
|---|---|---|---|---|---|
| `[1,1024,375]` | warm | 6,000 | 211.802 ms (n=3) | 0.233 / 0.249 ms (n=20, 20) | ~880x |
| `[1,1024,375]` | cold | 6,000 | 934.190 ms (n=1) | 0.657 ms (n=5) | ~1420x |
| `[1,375,4096]` | warm | 24,000 | 768.551 ms (n=3) | 0.621 / 0.612 ms (n=20, 20) | ~1250x |
| `[1,375,4096]` | cold | 24,000 | 3878.872 ms (n=1) | 1.647 ms (n=5) | ~2360x |

Warm: one prepared handle per distinct payload (the base reuses one handle for every
slice, its most favorable form); a pass is send + exec + read for every program.
Cold: `pyane_init` + exec + `pyane_free` per program, as `tools/h13_run_linux.py`
`run_package` does. Output sha256 is the same for base and new:
`85941af003a4dd12...` (`[1,1024,375]`) and `e15d068b8dee8a23...` (`[1,375,4096]`).
Fault lines (`tm completion failed` / `recovering`) were 40 before and 40 after.

The 16-inch M1 Max row stayed queued: its home filesystem was full (631 MB free).

## Reproduce

```sh
make build/mil-hwxc
build/mil-hwxc --mil receipts/2026-12-02-h13-relu-encoder-surface/relu_1x375x4096.mil \
  --model-root receipts/2026-12-02-h13-relu-encoder-surface --target H13 --output out/new-1x375x4096
```

Stage `relu_ab.py`, `run_ab.sh`, `tools/h13_run_linux.py`, `tools/h13_reference.py`,
`research/inspect_anec.py`, `research/h13_td.py`, the two `.mil` files under `probes/`,
and the base and new packages under `out/` (`base-<shape>`, `new-<shape>`) in one
directory on an H13 host, then run `bash run_ab.sh`.
