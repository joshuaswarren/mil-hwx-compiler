# Bit-field sweep fixtures

A fixture here records compiles that pin one field of a task-descriptor register word, such as
MacCfg's binary point. Each sample is a word the reference compiler wrote and the value the field
should read in it. `research/td_bitfields.py` finds the bit ranges that fit and, once a field is
in its `PINNED` table, checks every sample against it.

## What is pinned

MacCfg's **BinaryPoint**, on all six targets, by the `*-maccfg-binary-point.json` files here. They
hold the words the reference compiler wrote for the program attribute `ANEBinaryPoint = int32(B)`,
which sets the fractional bits B of the accumulator. `research/mint_binary_point_probes.py` made the
compiles.

| Targets | Bits | Reading |
|---|---|---|
| H13, H14, H15 | 8 to 12 | B - 20 in two's complement |
| H16, H17, H18 | 8 to 13 | B - 20 in two's complement |

- The compiler accepts B from 4 to 31. Without the attribute it writes 16: `0x00101c00` on H13 to
  H15, `0x00103c00` on H16 to H18.
- **A task descriptor without the word is not one that nothing moved.** H14 to H18 leave MacCfg out
  when it would be `0x00100000`, which is B = 20 with no other bit set. So those files have no sample
  at B = 20 for such a task. H13 writes the word always.
- H13 also writes `0x00100000` where KernelCfg bit 1 is clear, an `add` for example. The field reads
  20 there. The sweep compiled an `add` and a `mul`, and neither has a sample here, so the attribute
  did not move their words. Do not take that 20 for a setting in use.

## Format

One file per target and sweep, named `<target>-<register>-<what varied>.json`:

```json
{
  "schema": 1,
  "target": "h13",
  "register": "MacCfg",
  "source": {"host": "...", "compiler": "...", "date": "2026-12-24"},
  "samples": [
    {"case": "conv_q8_scale_2e-7", "task": 0, "word": "0x00101c00",
     "expected": {"BinaryPoint": 7}, "knobs": {"scale": 0.0078125}}
  ]
}
```

| Key | Meaning |
|---|---|
| `target` | `h13` to `h18` |
| `register` | a key of `REGISTERS` in `td_bitfields.py`; today `MacCfg` |
| `source` | where and with what the compiles ran; any keys, not empty |
| `case`, `task` | the compile and the task-descriptor index the word came from |
| `word` | the register word, hex |
| `expected` | field name to the raw value its bits should hold in this word |
| `knobs` | optional; what the compile varied, kept for the record |

`schema` is the integer 1, `word` is `0x` and hex digits that fit 32 bits, and every reading is a
non-negative integer that fits 32 bits. Any other key is kept and ignored.

`expected` is the raw reading of the bits, not a derived quantity. If the compiler stores a binary
point as an offset or a negated shift, write down the stored number.

The example above shows the shape only. Its numbers are not measurements.

## Pinning a field

```
python3 research/td_bitfields.py pin research/bitfield_sweeps/h13-MacCfg-scale.json
```

This prints, for each field named in `expected`, every least-significant bit at which some width
reads the expected value in all samples, with the narrowest and widest width that do. Three outcomes:

- **One position.** Add a `Field` to `PINNED` in `td_bitfields.py` with this file as its evidence,
  then run `python3 research/td_bitfields.py report` to refresh `research/audits/mac-cfg-bits.md`.
  If the widest width is larger than the narrowest, the bits above the field were zero in every
  sample: pin the narrowest, or add a sample that sets them.
- **Several positions.** The samples do not separate them. Add compiles whose words differ in the
  bits between the candidates.
- **None, or one expected value only.** The rule behind `expected` is wrong, the samples mix two
  fields, or nothing varied.

A sweep needs at least two different expected values per field. Words where a field never changes
cannot tell it from a constant, which is why the oracle corpus alone pins nothing: see the report.

## What the corpus shows before any sweep

`research/audits/mac-cfg-bits.md` has two sections to read before choosing what a sweep varies:

- **What bits 10 to 13 go with.** Each of H14 to H18 has one value there. H13 has two, 7 and 0, and
  0 is exactly the task descriptors whose KernelCfg has bit 1 clear. No other bit of the NE words
  sorts them that way. A sweep on H13 has to tell a field that follows a number from one that is on
  or off with that bit.
- **Cases with an 8-bit tensor.** The corpus has two, both on H16: a `quantize` and a `dequantize`
  with scale 1/8. Neither writes an NE block, so neither has a MacCfg. The scale is in the PE block
  as an fp32 word. Changing the scale of such a boundary may then never reach MacCfg: check that a
  compile's task descriptor writes the word before recording it as a sample.

## Checks

`python3 tests/test_td_bitfields.py` loads every fixture here, refuses one that breaks the format,
decodes each sample against `PINNED`, and fails on a sample a pinned field reads differently.
