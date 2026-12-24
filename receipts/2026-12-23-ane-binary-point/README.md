# The accumulator binary point: where it is, and what an M1 does with it

2026-12-23. Compiler output from Apple's ANECompiler on an M1 Ultra (macOS 26.6.2, build 25G83). Device
output from a 13-inch M1 (T8103) under Linux, `omarchy-ane 0.5.14`. Workbook #334.

## Why

The Neural Engine adds the products of a matmul or convolution in fixed point. The private MIL
attribute `program(1.3) [ANEBinaryPoint = int32(B)]` sets how many bits follow the point.
[ane-native #26](https://github.com/paoloanzn/ane-native/pull/26) made it public and measured it on one
M4. Two questions were open: where B goes in the task descriptor, and whether other chips use it.

## Where it is

`research/mint_binary_point_probes.py` compiled 15 graphs for H13 to H18 with and without the
attribute, 774 compiles in all, and compared the decoded words.

| Target | Register | Bits | Default word of an fp16 matmul |
|---|---|---|---|
| H13 | `0x0c804` | 12:8 | `0x00101c00` |
| H14 | `0x0d04` | 12:8 | `0x00101c00` |
| H15 | `0x4904` | 12:8 | `0x00101c00` |
| H16, H17, H18 | `0x4904` | 13:8 | `0x00103c00` |

- The field is **B - 20** in two's complement. The default is B = 16.
- Apple's compiler accepts 4 to 31. It rejects -1 to 3, 32, 63 and 64.
- The field moves in every task whose kernel format is fp16 (`KernelCfg & 3 == 2`), which includes
  relu, tanh and softmax tasks. It does not move in PE tasks (add, mul) or with an int8 kernel.
- 1224 task words agree with this rule. H14 and later leave `MacCfg` out when it equals
  `0x00100000`, which is B = 20.
- One other word is unexplained: H14 writes `0xdead` to the spare register `0x01524` in one graph at B = 20.
- **On a single operation, Apple's compiler accepts the attribute and ignores it.** The object is
  the same byte for byte.

A control compiled three graphs twice for each target. The compiler is deterministic, but the
object holds the path of its input, so objects from two directories differ. Only the decoded
words count as evidence here. `tests/fixtures/binary_point_sweep.json` has them.

## What an M1 does with it

`device_rows.py` builds one constant matmul, [1, 256] x [256, 256], at the default and at 15 values
of B. Each program ran three times with the same output, and the kernel logged nothing.

**The M1 uses the field.** 256 products of 2^-20 add up to 0 for B <= 19 and to 2^-12 from B = 20.
The default is the same as B = 16, bit for bit.

**Two operations in one package can have different values.** Two matmuls in series, the second
adding 256 products of 2^-22:

| First, second | Output |
|---|---|
| 20, 24 | 2^-14 |
| 24, 24 | 2^-14 |
| 16, 16 | 0 |
| 20, 16 | 0 |
| 16, 24 | 0 |

**The accumulator has 32 bits.** Sums stay in [-2^(31-B), 2^(31-B)). At B = 20 the limit is 2048:

| Terms | Exact sum | M1 |
|---|---|---|
| 1024, 1023 | 2047 | 2047 |
| -1024, -1024 | -2048 | -2048 |
| 1024, 1024, -1 | 2047 | inf |
| 3 x 1024, 3 x -1024 | 0 | inf |
| 2048 | 2048 | inf |
| -2048 | -2048 | -inf |
| 2048, -2048, 254 ones of both signs | 126 | **0** |

An overflow stays, also when later terms bring the sum back. When products overflow in both
directions, the output is 0. Nothing marks that result as wrong.

**The default is close to the limit of fp16 for ordinary values.** Relative error (Frobenius norm)
of 256 sums of normal random products, against fp64:

| B | 4 | 8 | 12 | 16 | 20 | 24 | 28 | 31 | fp64 rounded to fp16 |
|---|---|---|---|---|---|---|---|---|---|
| Error | 0.529 | 2.87e-2 | 1.18e-3 | 2.22e-4 | 2.12e-4 | 2.12e-4 | 2.12e-4 | 158 overflow | 2.12e-4 |

**Every output follows one rule, bit for bit.** With exponents of the two factors x and w:

1. A product counts as 0 when the exponents of x and w add up to less than -B. A subnormal factor
   counts as exponent -14.
2. Any other product is rounded to the nearest step of 2^-B, ties away from zero, and added exactly.
3. The sum is rounded to the nearest fp16 number, ties away from zero.

The rule came from looking at the outputs of these 55 programs, so they do not test it. Six new
programs do: new inputs, B = 6 to 22, and the prediction written down before the run. 1536 of 1536
outputs were equal to it. Rounding to nearest without step 1 gives 24 of 256 at B = 6.

The same rule gives all outputs of an M2 Max that were saved in September 2026: 1,152,000 of
synthetic probes and 1,152,000 of three layers of a real speech model, at B = 16. The numbers are in
omarchy-ane, `receipts/2026-12-24-ane-accumulator-rule`, and the rule is `output` in its
`tools/ane_accumulator.py`.

So a larger B helps where products are small, such as scaled activations, and only if no sum can
reach 2^(31-B).

## Limits

One M1 and one matmul form. The M2 Max outputs are all at the default. Nothing here shows how an M2 or later
chip executes another value of the field, or
whether B changes speed or energy. H13 splits a reduction over 512 into parts and adds them as fp16:
B does not affect those additions.

## Reproduce

```sh
python3 receipts/2026-12-23-ane-binary-point/device_rows.py make /tmp/rows   # any host with build/mil-hwxc
python3 receipts/2026-12-23-ane-binary-point/device_rows.py run /tmp/rows /tmp/out   # on the M1
```
