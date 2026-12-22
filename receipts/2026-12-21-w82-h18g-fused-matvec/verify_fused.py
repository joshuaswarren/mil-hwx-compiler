#!/usr/bin/env python3
# w82 fused-emit verify: retain_mem the compiler-emitted pack and run the
# same serial-vs-batch ABBA + output check as w82_verify_bench.py.
import sys, time, struct, json, os
sys.path.insert(0, "/home/joshuawarren/scratch/w82-wave")
from ane_chain import AccelResident, parse_anep, _resolve_layout
import ane_verify

PACK = sys.argv[1]
K_TOKENS = int(sys.argv[2]) if len(sys.argv) > 2 else 8
REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 6

blob = open(PACK, "rb").read()
secs, ios = parse_anep(blob)
print("ios:", [(b, d, s) for b, d, s, _o, _z in ios])
in_sid = next(b for b, d, s, _o, _z in ios if d == 0 and s >= 0x1000)
out_sid = next(b for b, d, s, _o, _z in ios if d == 1)
in_size = next(s for b, d, s, _o, _z in ios if b == in_sid)
out_size = next(s for b, d, s, _o, _z in ios if b == out_sid)
s_max = 8
row_in = in_size // s_max if in_size % s_max == 0 else in_size
row_out = out_size // s_max if out_size % s_max == 0 else out_size
print("in_sid=%d in_size=%x out_sid=%d out_size=%x row_in=%x row_out=%x"
      % (in_sid, in_size, out_sid, out_size, row_in, row_out))

# layout from the emitted manifest next to the pack if present
mani = os.path.join(os.path.dirname(PACK), "manifest.json")
prog = {}
if os.path.exists(mani):
    m = json.load(open(mani))
    rp = m["programs"][0]["runProg"]
    prog = {"bufs": hex(rp["bufs"]), "text": hex(rp["text"]),
            "text_const": hex(rp["text_const"]), "kern": hex(rp["kern"]),
            "kern_slot": rp["kern_slot"]}
else:
    prog = {"bufs": "0x31000000"}
l = _resolve_layout(os.path.basename(PACK), prog, secs, ios)
print("layout:", {k: hex(v) if isinstance(v, int) else v for k, v in l.items()})

s = AccelResident("/dev/accel/accel0").open()
h = s.retain_mem(blob, l["bufs"], l["text"], l["text_const"],
                 l["kern"], l["kern_slot"])
print("retain h=%x" % h)

def one_row(i):
    return struct.pack("<%de" % (row_in // 2),
                       *[((i * 7 + j) % 13) / 16.0 for j in range(row_in // 2)])

s.call_multi(h, [(in_sid, one_row(0))], [(out_sid, row_out)])

serial_ns, batch_ns = [], []
gold = None
for r in range(REPS):
    arms = ("S", "B") if r % 4 < 2 else ("B", "S")
    for arm in arms:
        if arm == "S":
            t0 = time.monotonic_ns()
            for i in range(K_TOKENS):
                s.call_multi(h, [(in_sid, one_row(i))],
                             [(out_sid, row_out)])
            serial_ns.append(time.monotonic_ns() - t0)
        else:
            rows = [one_row(i) for i in range(K_TOKENS)]
            t0 = time.monotonic_ns()
            ns, d, outs = s.call_multi(
                h, [(in_sid, ane_verify.rows_pack(rows))],
                [(out_sid, row_out * K_TOKENS)])
            batch_ns.append(time.monotonic_ns() - t0)
            picks = [ane_verify.argmax_fp16(x)
                     for x in ane_verify.rows_unpack(outs[0], K_TOKENS)]
            acc, bonus = ane_verify.accept_prefix(
                list(range(K_TOKENS)), picks)
            if gold is None: gold = list(outs[0])
            elif list(outs[0]) != gold:
                print("  OUTPUT DRIFT between batch calls")
            print("  batch arm: picks=%s accepted=%d bonus=%s"
                  % (picks, len(acc), bonus))
ps = sum(serial_ns)/len(serial_ns)/1e3
pb = sum(batch_ns)/len(batch_ns)/1e3
print("K=%d  SERIAL %d calls: %.1f us (%.1f us/token)"
      % (K_TOKENS, K_TOKENS, ps, ps/K_TOKENS))
print("K=%d  BATCH  1 call : %.1f us (%.1f us/token, %.2fx)"
      % (K_TOKENS, pb, pb/K_TOKENS, ps/pb))
s.free(h); s.close()
