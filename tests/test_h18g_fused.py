"""H18G fused multi-row matvec: a row block matching a decoded oracle template
(rows 2, 8 or 64 at a grid width) emits one multi-task ANEP program per column
tile — the l00-gate0-h18g-fixed3 family, measured 13.86x over the per-row
ladder on the M6 with byte-identical engine output. The {64,1024,512} cell
ships unguarded; the rest of the grid needs MIL_HWXC_H18G_FUSED_MATVEC=1. The
test checks the dense io surfaces (rows*K*2 input embedded at the pack tail,
rows*N*2 output), the stamped/renumbered/retargeted task stream, the section-4
slot binds, the manifest's fusedRows records, the weight slab against the
source, and the refusal/fallback paths (gated cells, K=512 without a fused
program, non-grid rows, bias)."""
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

SURFACE = 0x4000


def mil_matmul(x_shape, w_shape, y_shape, transpose_y="f"):
    return f"""program(1.3)
[buildInfo = dict<string, string>({{}})]
{{
  func main<ios18>(tensor<fp16, {x_shape}> x) {{
    bool f = const()[name = string("f"), val = bool(false)];
    bool t = const()[name = string("t"), val = bool(true)];
    tensor<fp16, {w_shape}> w = const()[name = string("w"), val = tensor<fp16, {w_shape}>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64(64)))];
    tensor<fp16, {y_shape}> y = matmul(transpose_x = f, transpose_y = {transpose_y}, x = x, y = w)[name = string("y")];
  }} -> (y);
}}
"""


def mil_linear(x_shape, w_shape, y_shape, bias=False):
    bias_op = f"""tensor<fp16, [{w_shape.split(', ')[0][1:]}]> b = const()[name = string("b"), val = tensor<fp16, [{w_shape.split(', ')[0][1:]}]>(BLOBFILE(path = string("@model_path/bias.bin"), offset = uint64(64)))];
    """ if bias else ""
    bias_arg = "bias = b, " if bias else ""
    return f"""program(1.3)
[buildInfo = dict<string, string>({{}})]
{{
  func main<ios18>(tensor<fp16, {x_shape}> x) {{
    {bias_op}tensor<fp16, {w_shape}> w = const()[name = string("w"), val = tensor<fp16, {w_shape}>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64(64)))];
    tensor<fp16, {y_shape}> y = linear({bias_arg}weight = w, x = x)[name = string("y")];
  }} -> (y);
}}
"""


def blob(payload):
    header = bytearray(128)
    struct.pack_into("<II", header, 0, 1, 2)
    struct.pack_into("<IIQQ", header, 64, 0xDEADBEEF, 1, len(payload), 128)
    return header + payload


def write_weights(root, rows, cols):
    weights = struct.pack(f"<{rows * cols}e", *(
        ((7 * r + 3 * c + 5) % 61 - 30) / 64
        for r in range(rows) for c in range(cols)))
    (root / "weights.bin").write_bytes(blob(weights))


def compile_h18g(compiler, root, out, input_path=None, env=None):
    args = [compiler, "--target", "H18G", "--mil", root / "model.mil",
            "--model-root", root, "--output", root / out]
    if input_path is not None:
        args += ["--input", input_path]
    merged = dict(os.environ)
    if env:
        merged.update(env)
    return subprocess.run(args, capture_output=True, text=True, check=False,
                          env=merged)


def sections(pack):
    _, _, nsec, nio = struct.unpack_from("<IIII", pack, 0)
    assert (nsec, nio) == (6, 2)
    secs = {sid: (sz, off) for sid, sz, off in (
        struct.unpack_from("<I4xQQ", pack, 0x20 + i * 0x20) for i in range(nsec))}
    ios = [struct.unpack_from("<7I", pack, 0x20 + nsec * 0x20 + i * 0x20)
           for i in range(nio)]
    return secs, ios


def stream_words(pack):
    size, offset = sections(pack)[0][3]
    return struct.unpack_from("<%dI" % (size // 4), pack, offset)


def until_weights(pack, kdim, ndim):
    """Invert the kernel table behind the const window into a [K,N] slab.
    packMatvecWeights interleaves `group = min(16, columns/16)` weight rows
    at halfword granularity and stripes the planes across the 16 KDMA lanes:
    destination plane d holds source plane (d % lanes)*(16) + d // lanes."""
    size, offset = sections(pack)[0][2]
    coeff = pack[offset + SURFACE:offset + size]
    assert len(coeff) == kdim * ndim * 2
    group = min(16, ndim // 16)
    lanes = ndim // (group * 16)
    slab = [0] * (kdim * ndim)
    pos = 0
    for d in range(ndim // group):
        n0 = ((d % lanes) * 16 + d // lanes) * group
        for k in range(kdim):
            for t in range(group):
                slab[k * ndim + n0 + t] = struct.unpack_from("<H", coeff, pos)[0]
                pos += 2
    return slab


def fused_pack_checks(pack, rows, kdim, ndim, xbytes):
    """Structural invariants of the fused pack family (the device-proven
    l00-gate0-h18g-fixed3 shape): dense io surfaces with the input embedded
    at the tail, the stamped stream with renumbered slots and H18G retargets,
    and the section-4 binds load=6 / store=7 / kern=8."""
    secs, ios = sections(pack)
    in_bytes, out_bytes = rows * kdim * 2, rows * ndim * 2
    # io records: input leads, embedded data offset + size point at the tail.
    assert ios[0][0] == 5 and ios[0][1] == 0 and ios[0][2] == in_bytes
    assert ios[0][4] == len(pack) - in_bytes and ios[0][6] == in_bytes
    assert ios[1][0] == 4 and ios[1][1] == 1 and ios[1][2] == out_bytes
    assert pack[-in_bytes:] == xbytes
    # Stream: word0 stamped, oracle io records renumbered into input-6 /
    # output-7, H18 PE writes retargeted (0x80021241+1), no multitask
    # 0x80049240 left unretargeted.
    ws = stream_words(pack)
    assert ws[0] & 1
    loads = [i for i, w in enumerate(ws)
             if (w >> 29) & 1 and (w & 0xffff) == 0x9346]
    stores = [i for i, w in enumerate(ws)
              if (w >> 29) & 1 and (w & 0xffff) == 0x9444]
    kerns = [i for i, w in enumerate(ws)
             if (w >> 29) & 1 and (w & 0xffff) == 0x9544]
    assert [((ws[i] >> 23) & 0x3f) for i in loads] == [6] * len(loads)
    assert [((ws[i] >> 23) & 0x3f) for i in stores] == [7] * len(stores)
    assert [((ws[i] >> 23) & 0x3f) for i in kerns] == [8] * len(kerns)
    assert 0x80049240 not in ws and 0x80021241 not in ws
    # Section 4 binds the renumbered slots.
    _, off4 = secs[4]
    assert list(struct.unpack_from("<10I", pack, off4)) == \
        [1, 0, 0, 3, 6, 5, 7, 4, 8, 2]


def main():
    compiler = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)

        # The device-proven cell: [64,1024] x [512,1024] transpose_y emits one
        # fused program with no env. This is the gate0 shared-expert gate.
        write_weights(root, 512, 1024)
        x64 = struct.pack("<%de" % (64 * 1024),
                          *(((11 * i + 7) % 97 - 48) / 256
                            for i in range(64 * 1024)))
        (root / "x64.fp16").write_bytes(x64)
        (root / "model.mil").write_text(
            mil_matmul("[64, 1024]", "[512, 1024]", "[64, 512]", transpose_y="t"))
        result = compile_h18g(compiler, root, "out-f64", root / "x64.fp16")
        assert result.returncode == 0, result.stderr
        manifest = json.loads((root / "out-f64" / "manifest.json").read_bytes())
        assert manifest["rows"] == 64 and manifest["columnTiles"] == 1
        assert manifest["fusedRows"] == 64
        assert len(manifest["programs"]) == 1
        program = manifest["programs"][0]
        assert program["fusedRows"] == 64 and program["columnTile"] == 0
        assert program["taskDescriptors"] == 2
        assert program["outputColumns"] == [0, 512]
        pack = (root / "out-f64" / program["file"]).read_bytes()
        assert program["bytes"] == len(pack)
        fused_pack_checks(pack, 64, 1024, 512, x64)
        # The m64_k1024_n512 stream is the 153-word two-task template.
        ws = stream_words(pack)
        assert len(ws) == 153 and ws[11] == 7
        assert ws[43] == 0x80021242 and ws[130] == 0x80049241
        # The kernel slab holds the whole [512,1024] transpose_y weight.
        source = struct.unpack("<%dH" % (512 * 1024),
                               (root / "weights.bin").read_bytes()[128:])
        slab = until_weights(pack, 1024, 512)
        assert slab == [source[n * 1024 + k]
                        for k in range(1024) for n in range(512)]
        print("matmul [64,1024]x[512,1024] ty: 1 fused pack, "
              "stream/io/slab verified")

        # Two column tiles of the proven cell: MATVEC_N=512 splits the 1024
        # columns into two fused programs on slots 0 and 1.
        write_weights(root, 1024, 1024)
        (root / "model.mil").write_text(
            mil_matmul("[64, 1024]", "[1024, 1024]", "[64, 1024]",
                       transpose_y="t"))
        result = compile_h18g(compiler, root, "out-f2t", root / "x64.fp16",
                              env={"MIL_HWXC_H18G_MATVEC_N": "512"})
        assert result.returncode == 0, result.stderr
        manifest = json.loads((root / "out-f2t" / "manifest.json").read_bytes())
        assert manifest["columnTiles"] == 2 and len(manifest["programs"]) == 2
        layout = manifest["iovaLayout"]
        source = struct.unpack("<%dH" % (1024 * 1024),
                               (root / "weights.bin").read_bytes()[128:])
        for i, program in enumerate(manifest["programs"]):
            assert program["fusedRows"] == 64 and program["columnTile"] == i
            assert program["slot"] == i
            pack = (root / "out-f2t" / program["file"]).read_bytes()
            fused_pack_checks(pack, 64, 1024, 512, x64)
            slab = until_weights(pack, 1024, 512)
            want = [source[(i * 512 + n) * 1024 + k]
                    for k in range(1024) for n in range(512)]
            assert slab == want, (i, "fused tile slab mismatch")
        assert manifest["programs"][1]["runProg"]["bufs"] == \
            manifest["runProg"]["bufs"] + layout["slotStride"]
        print("matmul [64,1024]x[1024,1024] MATVEC_N=512: 2 fused packs, "
              "tiles + slots verified")

        # The m8 cell is gated: it refuses without the flags, lowers per-row
        # under the experimental flag alone, and fuses under FUSED_MATVEC.
        write_weights(root, 512, 1024)
        x8 = struct.pack("<%de" % (8 * 1024), *([0.25] * (8 * 1024)))
        (root / "x8.fp16").write_bytes(x8)
        (root / "model.mil").write_text(
            mil_matmul("[8, 1024]", "[512, 1024]", "[8, 512]", transpose_y="t"))
        result = compile_h18g(compiler, root, "out-g8", root / "x8.fp16")
        assert result.returncode != 0 and "h18g.unsupported-program" in result.stderr
        result = compile_h18g(compiler, root, "out-r8", root / "x8.fp16",
                              env={"MIL_HWXC_H18G_EXPERIMENTAL_MATVEC": "1"})
        assert result.returncode == 0, result.stderr
        manifest = json.loads((root / "out-r8" / "manifest.json").read_bytes())
        assert len(manifest["programs"]) == 8
        assert "fusedRows" not in manifest["programs"][0]
        result = compile_h18g(compiler, root, "out-f8", root / "x8.fp16",
                              env={"MIL_HWXC_H18G_FUSED_MATVEC": "1"})
        assert result.returncode == 0, result.stderr
        manifest = json.loads((root / "out-f8" / "manifest.json").read_bytes())
        assert manifest["fusedRows"] == 8 and len(manifest["programs"]) == 1
        pack = (root / "out-f8" / manifest["programs"][0]["file"]).read_bytes()
        fused_pack_checks(pack, 8, 1024, 512, x8)
        print("matmul [8,1024]x[512,1024]: gated refusal, per-row fallback, "
              "fused emit under MIL_HWXC_H18G_FUSED_MATVEC")

        # K=512 lowers only as a fused pack: refuse without the env, emit the
        # {64,512,256} template with it.
        write_weights(root, 256, 512)
        x64k = struct.pack("<%de" % (64 * 512), *([0.5] * (64 * 512)))
        (root / "x64k.fp16").write_bytes(x64k)
        (root / "model.mil").write_text(
            mil_matmul("[64, 512]", "[256, 512]", "[64, 256]", transpose_y="t"))
        result = compile_h18g(compiler, root, "out-g512", root / "x64k.fp16")
        assert result.returncode != 0 and \
            "fused multi-row pack" in result.stderr
        result = compile_h18g(compiler, root, "out-f512", root / "x64k.fp16",
                              env={"MIL_HWXC_H18G_FUSED_MATVEC": "1"})
        assert result.returncode == 0, result.stderr
        manifest = json.loads((root / "out-f512" / "manifest.json").read_bytes())
        assert manifest["fusedRows"] == 64 and len(manifest["programs"]) == 1
        pack = (root / "out-f512" /
                manifest["programs"][0]["file"]).read_bytes()
        fused_pack_checks(pack, 64, 512, 256, x64k)
        print("matmul [64,512]x[256,512]: K=512 refusal and fused emit")

        # Rows off the template grid never fuse, env or not; bias never fuses.
        write_weights(root, 256, 256)
        x4 = struct.pack("<%de" % (4 * 256), *([0.5] * (4 * 256)))
        (root / "x4.fp16").write_bytes(x4)
        (root / "model.mil").write_text(
            mil_matmul("[4, 256]", "[256, 256]", "[4, 256]"))
        result = compile_h18g(compiler, root, "out-r4", root / "x4.fp16",
                              env={"MIL_HWXC_H18G_FUSED_MATVEC": "1"})
        assert result.returncode == 0, result.stderr
        manifest = json.loads((root / "out-r4" / "manifest.json").read_bytes())
        assert len(manifest["programs"]) == 4
        assert "fusedRows" not in manifest
        write_weights(root, 256, 256)
        (root / "bias.bin").write_bytes(
            blob(struct.pack("<256e", *([0.125] * 256))))
        (root / "model.mil").write_text(
            mil_linear("[1, 8, 256]", "[256, 256]", "[1, 8, 256]", bias=True))
        x8s = struct.pack("<%de" % (8 * 256), *([0.5] * (8 * 256)))
        (root / "x8s.fp16").write_bytes(x8s)
        # A biased linear lowers as matvec + add-bias programs per row and
        # never joins the fused path.
        result = compile_h18g(compiler, root, "out-l8", root / "x8s.fp16",
                              env={"MIL_HWXC_H18G_FUSED_MATVEC": "1"})
        assert result.returncode == 0, result.stderr
        manifest = json.loads((root / "out-l8" / "manifest.json").read_bytes())
        assert len(manifest["programs"]) == 16
        assert "fusedRows" not in manifest
        print("rows off the grid and biased linear stay on the per-row ladder")


if __name__ == "__main__":
    main()
