#!/bin/bash
# OPEN-par-4 probe runner (w7Y, 2026-12-01).
# Stage A: w98 input-only corpus x --target H18 (re-verify at head).
# Stage B: same corpus x --target H18G (input file = zeros sized to arg0).
# Stage C: const-weight corpus x --target H18G (model-root per case).
BIN=${BIN:-/tmp/par4/build/mil-hwxc}
HERE=$(cd "$(dirname "$0")" && pwd)
EMPTY=/tmp/par4-empty-root; mkdir -p "$EMPTY"

echo -e "stage\tcase\top\tshape\ttarget\trc\tartifact_bytes\tfirst_diagnostic"

# Stage A+B: w98 corpus on both targets
while IFS=$'\t' read -r case op shape; do
  for target in H18 H18G; do
    out="/tmp/par4-out/$case-$target"; rm -rf "$out"; mkdir -p "$out"
    extra=()
    if [ "$target" = H18G ]; then
      # --input sized to the first tensor argument (rank dims parsed from mil)
      dims=$(grep -oP 'func main<ios18>\(tensor<fp16, \[[0-9, ]+\]' "mil/$case.mil" | head -1 | grep -oP '\[[0-9, ]+\]' | tr -d '[], ')
      elems=1; for d in $dims; do elems=$((elems * d)); done
      python3 -c "import struct,sys;open('/tmp/par4-x.fp16','wb').write(struct.pack('<${elems}e',*([0.0]*${elems})))"
      extra=(--input /tmp/par4-x.fp16)
    fi
    stderr=$("$BIN" --mil "$HERE/mil/$case.mil" --model-root "$EMPTY" --output "$out" --target "$target" "${extra[@]}" 2>&1)
    rc=$?
    bytes=$(find "$out" -type f -exec cat {} + 2>/dev/null | wc -c)
    diag=$(echo "$stderr" | grep -m1 . | tr '\t' ' ')
    stage=A; [ "$target" = H18G ] && stage=B
    echo -e "$stage\t$case\t$op\t$shape\t$target\t$rc\t$bytes\t$diag"
  done
done < "$HERE/cases-w98.tsv"

# Stage C: const-weight corpus on H18G
while IFS=$'\t' read -r case op shape xelems; do
  d="$HERE/h18g/$case"
  out="/tmp/par4-out/$case-H18G-const"; rm -rf "$out"; mkdir -p "$out"
  stderr=$("$BIN" --mil "$d/model.mil" --model-root "$d" --output "$out" --target H18G --input "$d/x.fp16" 2>&1)
  rc=$?
  bytes=$(find "$out" -type f -exec cat {} + 2>/dev/null | wc -c)
  diag=$(echo "$stderr" | grep -m1 . | tr '\t' ' ')
  echo -e "C\t$case\t$op\t$shape\tH18G\t$rc\t$bytes\t$diag"
done < "$HERE/cases-h18g.tsv"
