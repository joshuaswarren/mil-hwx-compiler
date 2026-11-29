#!/bin/bash
# one mil-hwxc --target H18 compile per case; results to results.tsv
BIN=/tmp/w98-par4/build/mil-hwxc
ROOT=/tmp/par4-empty-root
mkdir -p "$ROOT"
echo -e "case\top\tshape\trc\tartifact_bytes\tfirst_diagnostic"
while IFS=$'\t' read -r case op shape; do
  out="/tmp/par4-out/$case"
  rm -rf "$out"; mkdir -p "$out"
  stderr=$("$BIN" --mil "mil/$case.mil" --model-root "$ROOT" --output "$out" --target H18 2>&1)
  rc=$?
  bytes=$(find "$out" -type f -exec cat {} + 2>/dev/null | wc -c)
  diag=$(echo "$stderr" | grep -m1 . | tr '\t' ' ')
  echo -e "$case\t$op\t$shape\t$rc\t$bytes\t$diag"
done < cases.tsv
