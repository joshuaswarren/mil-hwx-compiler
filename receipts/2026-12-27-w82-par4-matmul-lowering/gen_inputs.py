#!/usr/bin/env python3
"""Regenerate the fp16 side inputs for the OPEN-par-4 probe cases.

Each case needs, next to its <case>.mil:
  <case>.model/weights.bin  BLOBFILE(@model_path/weights.bin, offset=64)
  <case>.model/bias.bin     BLOBFILE(@model_path/bias.bin,    offset=0)   (linear cases)
  <case>.in.fp16            zeros, rows*K*2 bytes (compile-time shape only)

BLOBFILE layout (lib/Model/ANEBlobResolver.mm): at the named offset a 24-byte
chunk header {u32 magic=0xDEADBEEF, u32 pad, u64 payloadLength,
u64 payloadOffset}; payloadOffset is absolute. Payload = LE fp16.
"""
import os, struct, sys

HERE = os.path.dirname(os.path.abspath(__file__))
INP = os.path.join(HERE, "inputs")
FP16_ONE = struct.pack("<H", 0x3C00)

def blob(payload: bytes, offset: int = 64) -> bytes:
    pad = b"\0" * offset
    return pad + struct.pack("<IIQQ", 0xDEADBEEF, 0, len(payload), offset + 24) + payload

# case -> (x_shape, weight_shape_or_None, bias_len)
CASES = {
    "mm-k256-r64":             ([1,64,256],  [256,256],  0),
    "mm-k256-r1":              ([1,1,256],   [256,256],  0),
    "mm-k512-r64":             ([1,64,512],  [512,512],  0),
    "mm-k512-r512-qkv":        ([1,512,512], [1536,512], 0),
    "mm-k1024-r64-n512":       ([1,64,1024], [512,1024], 0),
    "mm-k1024-r8-n512":        ([1,8,1024],  [512,1024], 0),
    "mm-k384-r64":             ([1,64,384],  [256,384],  0),
    "mm-transpose-x":          ([1,256,64],  [256,256],  0),
    "mm-nodd-columns":         ([1,64,256],  [257,256],  0),
    "bmm-runtime-y":           ([8,32,64],   None,       0),
    "bmm-const-rank3":         ([8,32,64],   [8,64,32],  0),
    "bmm-const-rank3-k256":    ([8,4,256],   [8,64,256], 0),
    "bmm-const-rank3-k256n256":([8,4,256],   [8,256,256],0),
    "addmm-k256-bias":         ([1,64,256],  [256,256],  256),
    "addmm-k512-bias":         ([1,64,512],  [512,512],  512),
    "addmm-k256-n512-bias":    ([1,64,256],  [512,256],  512),
}

def elems(shape):
    n = 1
    for d in shape: n *= d
    return n

def main():
    for name, (xs, ws, blen) in sorted(CASES.items()):
        d = os.path.join(INP, name); os.makedirs(d, exist_ok=True)
        src = os.path.join(INP, name + ".mil")
        dst = os.path.join(d, "case.mil")
        if os.path.exists(src):
            with open(src) as f: data = f.read()
            with open(dst, "w") as f: f.write(data)
        if ws is not None:
            with open(os.path.join(d, "weights.bin"), "wb") as f:
                f.write(blob(FP16_ONE * elems(ws)))
        if blen:
            with open(os.path.join(d, "bias.bin"), "wb") as f:
                f.write(blob(FP16_ONE * blen, offset=0))
        with open(os.path.join(d, "in.fp16"), "wb") as f:
            f.write(b"\0" * (elems(xs) * 2))
    print("wrote", len(CASES), "case dirs under", INP)

if __name__ == "__main__":
    main()
