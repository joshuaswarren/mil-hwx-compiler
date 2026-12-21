#!/usr/bin/env python3
"""Workbook #224 coverage for the 8-bit / LUT weight decode work.

- H13/H14 Mode-0 INT8 W8A16 conv: a `constexpr_affine_dequantize` int8
  weight (scalar fp16 scale, zero point 0) must host-dequantize to the same
  fp16 payload a plain `const` weight carries, so the emitted program is
  byte-identical to the const-weight compile.
- H18G Pal=1: a `constexpr_lut_to_dense` uint4-index weight decodes to the
  same fp16 matvec weight a plain `const` carries.
- 8-bit attention fusion rules: quantize/dequantize pairs feeding
  matmul/linear/conv are refused with named diagnostics when they cannot
  fuse on the ANE (fp8e5m2, nonzero zero point, minval clamp, fp8e4m3 scale
  whose dequantized range exceeds 64, runtime scale).

Run: python3 tests/test_workbook224.py [path-to-mil-hwxc]
"""
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from timeouts import scaled_timeout  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COMPILER = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "build/mil-hwxc").resolve()


def aligned_blob(payload: bytes) -> bytes:
    data = bytearray(128 + len(payload))
    struct.pack_into("<II", data, 0, 1, 2)
    struct.pack_into("<IIQQ", data, 64, 0xDEADBEEF, 1, len(payload), 128)
    data[128:] = payload
    return bytes(data)


def fp16(value: float) -> bytes:
    return struct.pack("<e", value)


def compile_mil(root, name, mil_text, target, fmt=None, extra_args=(),
                env_extra=None):
    mil_path = root / f"{name}.mil"
    mil_path.write_text(mil_text)
    out_path = root / name
    args = [str(COMPILER), "--mil", str(mil_path), "--model-root", str(root),
            "--target", target, "--output", str(out_path)]
    if fmt:
        args += ["--format", fmt]
    args += [str(a) for a in extra_args]
    import os
    env = dict(os.environ)
    env.update(env_extra or {})
    return subprocess.run(args, capture_output=True, text=True,
                          timeout=scaled_timeout(120), check=False, env=env)


def artifacts(out_path):
    return sorted(p for p in out_path.iterdir() if p.name.startswith("program-"))


def conv_mil(ic, oc, ih, iw, kh, kw, weight_decl, pad_type="same", stride=1,
             groups=1, bias=False):
    oh = (ih + stride - 1) // stride if pad_type == "same" else (ih - kh) // stride + 1
    ow = (iw + stride - 1) // stride if pad_type == "same" else (iw - kw) // stride + 1
    bias_decl = ""
    bias_arg = ""
    if bias:
        bias_decl = ('        tensor<fp16, [%d]> b = const()[name = string("b"), '
                     'val = tensor<fp16, [%d]>(BLOBFILE(path = string("@model_path/b.bin"), '
                     'offset = uint64(64)))];\n' % (oc, oc))
        bias_arg = ", bias = b"
    return f'''program(1.3)
[buildInfo = dict<string, string>({{"coremlc-component-MIL", "3510.2.1"}})]
{{
    func main<ios18>(tensor<fp16, [1, {ic}, {ih}, {iw}]> x) {{
        string pt = const()[name = string("pt"), val = string("{pad_type}")];
        tensor<int32, [2]> st = const()[name = string("st"), val = tensor<int32, [2]>([{stride}, {stride}])];
        tensor<int32, [4]> pd = const()[name = string("pd"), val = tensor<int32, [4]>([0, 0, 0, 0])];
        tensor<int32, [2]> dl = const()[name = string("dl"), val = tensor<int32, [2]>([1, 1])];
        int32 gr = const()[name = string("gr"), val = int32({groups})];
{weight_decl}{bias_decl}        tensor<fp16, [1, {oc}, {oh}, {ow}]> y = conv(
            dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st,
            weight = w, x = x{bias_arg})[name = string("conv0")];
    }} -> (y);
}}
'''


def w8a16_weight_decl(oc, icg, kh, kw, blob_name, scale="fp16(0x1p-3)", zp="int8(0)"):
    return (f'        tensor<fp16, [{oc}, {icg}, {kh}, {kw}]> w = '
            f'constexpr_affine_dequantize()[axis = int32(0), name = string("w"), '
            f'quantized_data = tensor<int8, [{oc}, {icg}, {kh}, {kw}]>'
            f'(BLOBFILE(path = string("@model_path/{blob_name}"), offset = uint64(64))), '
            f'scale = {scale}, zero_point = {zp}];\n')


def const_weight_decl(oc, icg, kh, kw, blob_name):
    return (f'        tensor<fp16, [{oc}, {icg}, {kh}, {kw}]> w = const()'
            f'[name = string("w"), val = tensor<fp16, [{oc}, {icg}, {kh}, {kw}]>'
            f'(BLOBFILE(path = string("@model_path/{blob_name}"), offset = uint64(64)))];\n')


def int8_codes(count, seed=0x5A):
    # Deterministic signed codes covering the int8 range.
    return bytes((((i * 37 + seed * 11) % 255) - 127) & 0xFF
                 for i in range(count))


def dequant_fp16(codes, scale):
    return b"".join(fp16(scale * c) for c in
                    ((b - 256 if b > 127 else b) for b in codes))


def test_h14_conv_w8a16(tmp):
    """H14 generic conv with an int8 W8A16 constexpr weight compiles
    bit-identically to the same conv with the host-dequantized fp16 const."""
    ic, oc, s = 96, 160, 8
    count = oc * ic
    codes = int8_codes(count)
    scale = 0.125
    (tmp / "w8.bin").write_bytes(aligned_blob(codes))
    (tmp / "w16.bin").write_bytes(aligned_blob(dequant_fp16(codes, scale)))

    constexpr_mil = conv_mil(ic, oc, s, s, 1, 1,
                             w8a16_weight_decl(oc, ic, 1, 1, "w8.bin",
                                               scale="fp16(0x1p-3)"))
    const_mil = conv_mil(ic, oc, s, s, 1, 1,
                         const_weight_decl(oc, ic, 1, 1, "w16.bin"))
    for fmt in ("anec", "hwx"):
        res_q = compile_mil(tmp, f"h14q_{fmt}", constexpr_mil, "H14", fmt)
        assert res_q.returncode == 0, f"H14 constexpr conv {fmt}: {res_q.stderr}"
        res_c = compile_mil(tmp, f"h14c_{fmt}", const_mil, "H14", fmt)
        assert res_c.returncode == 0, f"H14 const conv {fmt}: {res_c.stderr}"
        q_art = artifacts(tmp / f"h14q_{fmt}")
        c_art = artifacts(tmp / f"h14c_{fmt}")
        assert len(q_art) == len(c_art) == 1
        assert q_art[0].read_bytes() == c_art[0].read_bytes(), (
            f"constexpr_affine_dequantize weight did not decode to the "
            f"const fp16 payload on {fmt}")


def test_h13_conv_w8a16(tmp):
    """H13 oracle conv (k1 c64 n64 s1) with an int8 W8A16 constexpr weight
    compiles bit-identically to the fp16 const form."""
    ic, oc = 64, 64
    count = oc * ic
    codes = int8_codes(count, seed=0x11)
    scale = 0.125
    (tmp / "w8.bin").write_bytes(aligned_blob(codes))
    (tmp / "w16.bin").write_bytes(aligned_blob(dequant_fp16(codes, scale)))

    constexpr_mil = conv_mil(ic, oc, 1, 1, 1, 1,
                             w8a16_weight_decl(oc, ic, 1, 1, "w8.bin"))
    const_mil = conv_mil(ic, oc, 1, 1, 1, 1,
                         const_weight_decl(oc, ic, 1, 1, "w16.bin"))
    res_q = compile_mil(tmp, "h13q", constexpr_mil, "H13")
    assert res_q.returncode == 0, f"H13 constexpr conv: {res_q.stderr}"
    res_c = compile_mil(tmp, "h13c", const_mil, "H13")
    assert res_c.returncode == 0, f"H13 const conv: {res_c.stderr}"
    q_art = artifacts(tmp / "h13q")
    c_art = artifacts(tmp / "h13c")
    assert len(q_art) == len(c_art) == 1
    assert q_art[0].read_bytes() == c_art[0].read_bytes()


def lut_fixture(root, name="lut"):
    """uint4 indices [16, 256] + fp16 lut [1, 1, 16, 16] for a [256, 256]
    constexpr_lut_to_dense weight, plus the Python-decoded fp16 reference."""
    entries, vector = 16, 16
    groups, inner = 16, 256  # Cout = groups * vector = 256, Cin = 256
    index_count = groups * inner
    lut_count = entries * vector
    # Nibble-packed indices, low bits first.
    packed = bytearray((index_count + 1) // 2)
    lut_values = []
    for e in range(entries):
        for j in range(vector):
            lut_values.append((e * vector + j - 128) * 0.25)

    def index_at(g, r):
        return (g * 31 + r * 7 + g * r) % entries

    for g in range(groups):
        for r in range(inner):
            idx = index_at(g, r)
            bit = (g * inner + r) * 4
            packed[bit // 8] |= idx << (bit % 8)
    # Dense fp16 result is [group*vector + j][rest] row-major.
    expected = bytearray()
    for g in range(groups):
        for j in range(vector):
            for r in range(inner):
                expected += fp16(lut_values[index_at(g, r) * vector + j])
    (root / f"{name}_idx.bin").write_bytes(aligned_blob(bytes(packed)))
    (root / f"{name}_lut.bin").write_bytes(
        aligned_blob(b"".join(fp16(v) for v in lut_values)))
    (root / f"{name}_w16.bin").write_bytes(aligned_blob(bytes(expected)))
    return groups, inner, vector, entries


def h18g_matvec_mil(weight_decl, k=256, n=256):
    return f'''program(1.3)
[buildInfo = dict<string, string>({{"coremlc-component-MIL", "3510.2.1"}})]
{{
    func main<ios18>(tensor<fp16, [1, {k}]> x) {{
        bool f = const()[name = string("f"), val = bool(false)];
{weight_decl}        tensor<fp16, [1, {n}]> y = matmul(transpose_x = f, transpose_y = f, x = x, y = w)[name = string("mm")];
    }} -> (y);
}}
'''


def test_h18g_lut_weight(tmp):
    """H18G matvec with a Pal=1 constexpr_lut_to_dense uint4 weight decodes
    bit-identically to the host-expanded fp16 const weight."""
    lut_fixture(tmp)
    constexpr_decl = (
        '        tensor<fp16, [256, 256]> w = constexpr_lut_to_dense()'
        '[indices = tensor<uint4, [16, 256]>(BLOBFILE(path = string('
        '"@model_path/lut_idx.bin"), offset = uint64(64))), '
        'lut = tensor<fp16, [1, 1, 16, 16]>(BLOBFILE(path = string('
        '"@model_path/lut_lut.bin"), offset = uint64(64))), '
        'vector_axis = int32(0), scale = fp16(1.0), name = string("w")];\n')
    const_decl = (
        '        tensor<fp16, [256, 256]> w = const()[name = string("w"), '
        'val = tensor<fp16, [256, 256]>(BLOBFILE(path = string('
        '"@model_path/lut_w16.bin"), offset = uint64(64)))];\n')
    x_input = tmp / "x.bin"
    x_input.write_bytes(b"".join(fp16(0.5) for _ in range(256)))
    for name, decl in (("lut_q", constexpr_decl), ("lut_c", const_decl)):
        res = compile_mil(tmp, name, h18g_matvec_mil(decl), "H18G",
                          extra_args=["--input", str(x_input)])
        assert res.returncode == 0, f"H18G {name}: {res.stderr}"
    q_art = artifacts(tmp / "lut_q")
    c_art = artifacts(tmp / "lut_c")
    assert q_art and c_art
    assert q_art[0].read_bytes() == c_art[0].read_bytes(), (
        "constexpr_lut_to_dense weight did not decode to the const fp16 payload")


def fusion_mil(dtype, result_dtype, zp=None, minval=None,
               scale="fp16(0x1p-3)", dq_scale="fp16(0x1p-3)",
               deq_key="input"):
    zp_decl = ""
    zp_arg = ""
    if zp is not None:
        zp_decl = (f'    int8 zp = const()[name = string("zp"), '
                   f'val = int8({zp})];\n')
        zp_arg = ", zero_point = zp"
    mv_decl = ""
    mv_arg = ""
    if minval is not None:
        mv_decl = (f'    fp16 mv = const()[name = string("mv"), '
                   f'val = fp16({minval})];\n')
        mv_arg = ", minval = mv"
    return f'''program(1.3)
[buildInfo = dict<string, string>({{"coremlc-component-MIL", "3510.2.1"}})]
{{
    func main<ios18>(tensor<fp16, [1, 8]> x, tensor<fp16, [8, 8]> w) {{
        string qd = const()[name = string("qd"), val = string("{dtype}")];
        fp16 qs = const()[name = string("qs"), val = {scale}];
        fp16 dqs = const()[name = string("dqs"), val = {dq_scale}];
{zp_decl}{mv_decl}        tensor<{result_dtype}, [1, 8]> q = quantize(input = x, output_dtype = qd, scale = qs{zp_arg}{mv_arg})[name = string("q")];
        tensor<fp16, [1, 8]> dq = dequantize({deq_key} = q, scale = dqs)[name = string("dq")];
        bool f = const()[name = string("f"), val = bool(false)];
        tensor<fp16, [1, 8]> y = matmul(transpose_x = f, transpose_y = f, x = dq, y = w)[name = string("mm")];
    }} -> (y);
}}
'''


def fusion_mil_runtime_scale(dtype="int8", result_dtype="int8"):
    return f'''program(1.3)
[buildInfo = dict<string, string>({{"coremlc-component-MIL", "3510.2.1"}})]
{{
    func main<ios18>(tensor<fp16, [1, 8]> x, tensor<fp16, [8]> s, tensor<fp16, [8, 8]> w) {{
        string qd = const()[name = string("qd"), val = string("{dtype}")];
        tensor<{result_dtype}, [1, 8]> q = quantize(input = x, output_dtype = qd, scale = s)[name = string("q")];
        fp16 dqs = const()[name = string("dqs"), val = fp16(0x1p-3)];
        tensor<fp16, [1, 8]> dq = dequantize(input = q, scale = dqs)[name = string("dq")];
        bool f = const()[name = string("f"), val = bool(false)];
        tensor<fp16, [1, 8]> y = matmul(transpose_x = f, transpose_y = f, x = dq, y = w)[name = string("mm")];
    }} -> (y);
}}
'''


def expect_refusal(root, name, mil_text, code):
    res = compile_mil(root, name, mil_text, "H16G")
    log = res.stdout + res.stderr
    assert res.returncode != 0, f"{name}: compiled, expected refusal"
    assert code in log, f"{name}: missing {code} in:\n{log}"
    assert not list((root / name).glob("program-*")), name


def test_fusion_refusals(tmp):
    expect_refusal(tmp, "fuse_e5m2",
                   fusion_mil("fp8e5m2", "fp8e5m2"),
                   "ane.verify.fp8-e5m2")
    expect_refusal(tmp, "fuse_zp128",
                   fusion_mil("int8", "int8", zp=-128),
                   "ane.verify.quant-fusion-zero-point")
    expect_refusal(tmp, "fuse_zp7",
                   fusion_mil("int8", "int8", zp=7),
                   "ane.verify.quant-fusion-zero-point")
    expect_refusal(tmp, "fuse_minval",
                   fusion_mil("int8", "int8", minval="-1.0"),
                   "ane.verify.quant-fusion-minval")
    expect_refusal(tmp, "fuse_e4m3_range",
                   fusion_mil("fp8e4m3fn", "fp8e4m3fn",
                              dq_scale="fp16(0x1p-1)"),
                   "ane.verify.fp8-e4m3-range")
    expect_refusal(tmp, "fuse_runtime_scale",
                   fusion_mil_runtime_scale(),
                   "ane.verify.quant-fusion-scale")
    # verifyOperation accepts dequantize's input as `x` or `input`; the fusion
    # check must link the quantize under either spelling.
    expect_refusal(tmp, "fuse_e5m2_xkey",
                   fusion_mil("fp8e5m2", "fp8e5m2", deq_key="x"),
                   "ane.verify.fp8-e5m2")


def test_fusion_accepts(tmp):
    """Pairs inside the fusion envelope pass verification; downstream
    stages own any later refusal, so a non-verify error (or success) is the
    pass signal."""
    cases = {
        "fuse_ok_int8": fusion_mil("int8", "int8"),
        "fuse_ok_uint8": fusion_mil("uint8", "uint8"),
        "fuse_ok_e4m3": fusion_mil("fp8e4m3fn", "fp8e4m3fn",
                                 dq_scale="fp16(0x1p-8)"),
    }
    for name, mil_text in cases.items():
        res = compile_mil(tmp, name, mil_text, "H16G")
        log = res.stdout + res.stderr
        assert "ane.verify." not in log, f"{name}: verifier refused:\n{log}"


def main():
    passed = 0
    with tempfile.TemporaryDirectory(prefix="w224-") as directory:
        tmp = Path(directory)
        for fn in (test_h14_conv_w8a16, test_h13_conv_w8a16,
                   test_h18g_lut_weight, test_fusion_refusals,
                   test_fusion_accepts):
            case = tmp / fn.__name__
            case.mkdir()
            fn(case)
            passed += 1
            print(f"  {fn.__name__}: PASS")
    print(f"test_workbook224: PASS ({passed} groups)")


if __name__ == "__main__":
    main()
