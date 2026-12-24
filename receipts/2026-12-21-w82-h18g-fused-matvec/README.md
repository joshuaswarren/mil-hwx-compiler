# H18G fused multi-row matvec emit — byte-parity with the proven pack, bit-exact on M6

2026-12-21, M6 (T8152), kernel `7.3.0-m6-union+`, boot `8a74c7bf`.

## Why

`compileH18G` emitted one single-row matvec program per (row, column tile) — a
[64,1024] gate decomposed into a 64-call serial ladder. The
`l00-gate0-h18g-fixed3` bench pack (proven on the M6 at 13.86x batch-vs-serial)
shows the fused form the hardware takes: one multi-task program covering every
row, dense io surfaces, input embedded at the pack tail.

## Change

A row block matching a decoded H18 oracle template (rows 2, 8 or 64 at a grid
width) now emits one fused multi-row program per column tile
(`encodeFusedMatvec` in `plugins/H18G/H18GProgram.h`, fused branch in
`compileH18G`). The oracle stream is stamped (`word0 |= 1`), its io records
renumbered into the input-6/output-7 convention, and the two H18 PE-write
registers retargeted to their H18G addresses (`retargetH18GStream` — the
same two patches `tools/hwx2anep.py --h18g` applies). `{64,1024,512}` — the
device-proven cell — ships unguarded; the rest of the grid needs
`MIL_HWXC_H18G_FUSED_MATVEC=1`.

## Emit verification

`matmul [64,1024] x [512,1024] transpose_y` (the gate0 shared-expert gate)
emits a single 1198720-byte program, sha256
`ca3851f82bf293318f14151e8e61064385e4d875fab34435a7cc646ca60fabe2`.
Byte-diff against the proven `l00-gate0-h18g-fixed3.anep` (sha256
`e3c56329…`, 1067648 bytes) over the common span is exactly 5 bytes:

| offset | emit | fixed3 | meaning |
|---|---|---|---|
| 0x12 | `12` | `10` | total size: +0x20000 embedded input tail |
| 0xf0–0xf2 | `804a10` | `000000` | input io-record embedded-data offset |
| 0xfa | `02` | `00` | input io-record embedded-data size |

fixed3 carries no embedded input; this emit embeds the 64x1024 fp16 vector
dense at the pack tail (the repo's existing pack convention). Every section —
the 153-word task stream, sections 1/4/5/7, and the 1 MiB kernel table — is
byte-identical to the proven pack.

## Device verification (m6)

`verify_fused.py` retains the emitted pack on `/dev/accel/accel0` and runs the
serial-vs-batch shape of `w82_verify_bench.py`:

- `K=8 SERIAL 8 calls: 6147.1 us` vs `BATCH 1 call: 363.4 us` — **16.91x**
  (13.86x on the proven pack; same ballpark, run-to-run serial variance).

`abba_fused.py` retains the emitted pack and fixed3 side by side, feeds both
an identical dense 64x1024 fp16 input, and byte-compares the 64x512 fp16
output:

- `output bytes mine=65536 ref=65536 diffs=0` — **bit-exact** against the
  proven pack.
- `mine 335.8 us  ref 338.1 us` — same engine call latency.

Run log: `m6-run.log`. Scripts: `verify_fused.py`, `abba_fused.py`
(sys.path `~/scratch/w82-wave/ane_chain.py` on m6; RETAIN_MEM needs
CAP_SYS_ADMIN, run under the ane-run lock + sudo).

## Tests

`tests/test_h18g_fused.py` (wired into `make test-h18g-parity`): proven-cell
emit structure (dense io records, stream markers `w0|1`/`w11=7`/`w43`/`w130`,
renumbered load-6/store-7/kern-8 records, section-4 binds, kernel slab
inversion against the source weight, embedded input tail), the two-tile
MATVEC_N=512 split, the gated m8 cell (refusal, per-row fallback, fused emit
under the env), the K=512 refusal/fused path, and the non-grid-rows + biased
linear fallbacks.
