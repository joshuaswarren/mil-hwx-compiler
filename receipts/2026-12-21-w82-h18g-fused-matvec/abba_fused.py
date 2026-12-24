#!/usr/bin/env python3
# w82 fused-emit paired verify: my compiler pack vs the proven fixed3 pack,
# identical 64-row input, byte-compare of the 64x512 fp16 output + ABBA timing.
import sys, time, struct
sys.path.insert(0, "/home/joshuawarren/scratch/w82-wave")
from ane_chain import AccelResident, parse_anep, _resolve_layout

MINE = "/home/joshuawarren/scratch/w82-fused/program-0.anep"
REF = "/usr/lib/firmware/l00-gate0-h18g-fixed3.anep"
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 8

def load(path, bufs):
    blob = open(path, "rb").read()
    secs, ios = parse_anep(blob)
    l = _resolve_layout(path, {"bufs": hex(bufs), "text_const": "0x280"},
                        secs, ios)
    return blob, l

blob_a, la = load(MINE, 0x30000000)
blob_b, lb = load(REF, 0x32000000)
in_sid, out_sid = 5, 4
IN_SIZE, OUT_SIZE = 0x20000, 0x10000

s = AccelResident("/dev/accel/accel0").open()
ha = s.retain_mem(blob_a, la["bufs"], la["text"], la["text_const"],
                  la["kern"], la["kern_slot"])
hb = s.retain_mem(blob_b, lb["bufs"], lb["text"], lb["text_const"],
                  lb["kern"], lb["kern_slot"])
print("handles mine=%x ref=%x" % (ha, hb))

x = struct.pack("<%de" % (IN_SIZE // 2),
                *[(i % 13) / 16.0 + (i // 7919) * 0.25 for i in range(IN_SIZE // 2)])

ta, tb, mismatch = [], [], 0
for r in range(REPS):
    arms = ("M", "R") if r % 2 == 0 else ("R", "M")
    for arm in arms:
        h = ha if arm == "M" else hb
        t0 = time.monotonic_ns()
        _ns, _d, outs = s.call_multi(h, [(in_sid, x)], [(out_sid, OUT_SIZE)])
        dt = (time.monotonic_ns() - t0) / 1e3
        (ta if arm == "M" else tb).append(dt)
        if r > 0:
            first = r == 1 and arm == arms[0]
            if not first and out != outs[0]:
                mismatch += 1
        if r == 0:
            if arm == "M": ref_mine = outs[0]
            else: ref_other = outs[0]
        out = outs[0]
# final pair compare: run both once more, compare bytes
_ns1, _d1, outa = s.call_multi(ha, [(in_sid, x)], [(out_sid, OUT_SIZE)])
_ns2, _d2, outb = s.call_multi(hb, [(in_sid, x)], [(out_sid, OUT_SIZE)])
oa, ob = outa[0], outb[0]
diff = sum(1 for i in range(min(len(oa), len(ob))) if oa[i] != ob[i])
print("output bytes mine=%d ref=%d diffs=%d" % (len(oa), len(ob), diff))
print("mine %.1f us  ref %.1f us  (median-ish means)" %
      (sum(ta)/len(ta), sum(tb)/len(tb)))
s.free(ha); s.free(hb); s.close()
