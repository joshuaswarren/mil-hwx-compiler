#!/bin/bash
# OPEN-par-3 probe runner: <mil-hwxc> <target> [results-file]
BIN="$1"; TARGET="$2"; OUT="${3:-results-$TARGET.tsv}"
DIR="$(cd "$(dirname "$0")" && pwd)"; EMPTY="$DIR/empty-model-root"; mkdir -p "$EMPTY"
echo -e "case\top\tshape\trc\tresult\tdiagnostic" > "$OUT"
while IFS=$'\t' read -r nm aten desc; do
  log=$("$BIN" --mil "$DIR/mil/$nm.mil" --model-root "$EMPTY" --output "$DIR/out-$TARGET-$nm" --target "$TARGET" 2>&1)
  rc=$?
  diag=$(echo "$log" | grep -oP 'error \[[^]]+\][^\n]*' | head -1)
  [ -z "$diag" ] && diag=$(echo "$log" | tail -1 | tr '\t' ' ')
  res=$([ $rc -eq 0 ] && echo PASS || echo FAIL)
  echo -e "$nm\t$aten\t$desc\t$rc\t$res\t$diag" >> "$OUT"
done < "$DIR/cases.tsv"
