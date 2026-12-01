# G708 emit verdict: `mul` at H18 emits a structurally valid program-pack; ANEP path reaches the loader

Dispatch (Main, G708): compile one control op (`mul`) at h18 format and
static-validate the emitted descriptor/program against `ane/h18/` samples.
Emit-level only, no silicon.

## Verdict: VALID BLOB

`mil-hwxc@550568c` on `mul` (`binary_mul_1x256x1x1`, fp16 [1,256,1,1] x·z→y):

```
./build/mil-hwxc --mil mul.mil --model-root . --output out \
    --target H18 --format hwx          # rc=0
# out/program-0.hwx 49152 B + out/manifest.json
```

## Static validation (three levels, all pass)

1. **Container structure vs oracle** (`research/inspect_hwx.py` on the emit
   vs `research/oracles/h18/binary_mul_1x256x1x1.json`):
   - header subtype 0x000a = H18; 14 load commands.
   - program descriptor: cmd 0x4, cmdsize 0x8a0 = 2208 = oracle
     `command_size`; task_count 1; task section 0x13c = oracle `size:316`;
     text_address 0x3000c000, constant_address 0x3000c140 — oracle-exact.
   - 3 tensor descriptors: bindings 1/1/2, element 5, shape (1,256,1,1),
     strides (16384,64,64,2), total 16384 — oracle-exact.
   - task stream decodes: 1 task, 16 records, the 7 oracle block names
     (common, l2, pe, tile_dma_src, tile_dma_dst, kernel_dma_src,
     cache_dma; `ne` empty as recorded).
   - manifest `mil-hwxc.h18-anec-package.v1`: bufs x=5, y=4, z=6 at 16 KB
     each, logical 512 B fp16.

2. **Driver program-file parse** — `mil-hwxc` refuses `--format anep|anec`
   for H18, but `omarchy-ane/tools/hwx2anep.py` writes the ANEP the
   loader's `ane_h18_prog_parse` takes:

   ```
   python3 tools/hwx2anep.py --hwx program-0.hwx \
       --manifest manifest.json -o prog.anep
   # 16896 B, 2 sections, 3 buffers
   ```

   Static replication of `ane_h18_prog_parse` (`ane_h18_main.c:1957`):
   **31/31 checks pass** — magic `ANEP` v1, header fsize == file size,
   nsec=2 (1..9), nio=3 (1..8), section ids {2,3} unique, offsets
   16-byte aligned and in-file, buffer dirs {0,1,0} valid, sizes nonzero
   ≤ 64 MiB, ids unique, totals under `ANE_H18_PROG_MAX_BYTES`.

3. **Residency plan** (`ane_h18_res_plan_ranges`, `ane_h18_progtab.h:119`):
   - sec2 = const window 0x4000 (≥ cbytes), no weights behind it →
     `iova_kern` must stay unset for this program (`sec2.size <= cbytes`
     would refuse) — consistent: a weightless `mul` has no kern section.
   - sec3 task stream 0x13c ≤ `text_const` 0x140 → the const lands at
     text+0x140, immediately behind the task stream, matching the HWX
     layout (text 0x3000c000 size 0x13c, const 0x3000c140).
   - implied fixed-IOVA plan: bufs 0x30000000 + 3×0x4000 (file order
     [5,4,6] = the HWX buffer_reference addrs input0/output0/input1),
     text 0x3000c000 ALIGN(0x13c,0x8000) — all ranges 16 KB aligned,
     non-overlapping (bufs end exactly at text base), below
     `ANE_H18_FIXED_IOVA_LIMIT` 0xe0000000.
   - ANEP payloads byte-identical to the HWX sections (task stream and
     const window verified byte-for-byte).

## Emit-vs-fixture note (layout drift, verified still valid)

`sha256(program-0.hwx)` = `2022cce1…` — differs from the omarchy-ane
fixture `5dc35679…` (minted at `60df4414`). The emit-gaps merge (#52,
`ba88e47`) and follow-ups tightened the baked IOVA layout: buffers now
sit at a 0x4000 stride (0x30000000/0x30004000/0x30008000, was
0x30000000/0x30008000/0x30010000), text at 0x3000c000 (was 0x30018000),
program-descriptor `format` 0x1 (was 0x3). Only 103 B differ — the
addresses and the format word; section sizes, record structure and all
descriptor payloads are unchanged. The new layout still satisfies
`ane_h18_range_valid` (16 KiB aligned, under 0xe0000000) and
`ane_h18_res_plan_ranges` overlap rules.

Run params for **this** head's emit differ from wAK's staged values —
the IOVAs are absolute, so they must match the bake:

  PROG_IOVA_BUFS=0x30000000 PROG_IOVA_TEXT=0x3000c000 PROG_TEXT_CONST=0x140
  (no PROG_IOVA_KERN — a weightless mul has nothing behind the const)

## Named compiler gaps (re-verified at `550568c`, none new)

1. **No `--format anep|anec` at H18** — `h18.unsupported-format` (rc 74).
   The ANEP reach the loader only via `tools/hwx2anep.py` in omarchy-ane;
   the compiler flag path does not exist. (Same finding w70 recorded.)
2. **H18G (`M6`) refuses `mul`** — `h18g.unsupported-program` (rc 65): the
   H18G emitter accepts exactly one program shape, fp16 [1,256]x[256,256]
   constant matvec (same refusal wB2 measured). The one accepted shape is
   device-proven (`test_h18g_parity.py`, ANEP sha 32e86745…).
3. **Cosmetic emit diffs vs live Apple blob remain on main** —
   buffer_reference names `input0/output0/input1` (not `x/z/y`), symtab
   nsyms=3 (not 29), tensor descriptor cmdsize 0xd50 (not 0xd48),
   `__TEXT` flag bit 2 unset. All closed on **unmerged** branch
   `w7W/h18-emit-gaps` (`ffcd339`): bytes 0x20..0x33ef byte-identical to
   the live Apple emit after it.
4. **cmd8 payload is a provenance stub** — ours 0x48 B
   `research_hwx_compiler v1 / Target: h18`; Apple's 0x748 B invocation
   log (compiler version, bundle name, argv). Unreachable by design
   (adjudicated 2026-11-29, receipts/2026-11-29-h18-container-gap.md).

## Reproduce

```
cd mil-hwx-compiler
python3 -c "import json;print(json.load(open(
 'research/oracles/h18/binary_mul_1x256x1x1.json'))['mil'])" > mul.mil
./build/mil-hwxc --mil mul.mil --model-root . --output out --target H18 --format hwx
python3 research/inspect_hwx.py out/program-0.hwx
python3 ../omarchy-ane/tools/hwx2anep.py --hwx out/program-0.hwx \
    --manifest out/manifest.json -o prog.anep
```
