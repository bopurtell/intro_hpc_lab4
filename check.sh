#!/bin/bash
# check.sh  (Lab 4, Jacobi version)
# Compares the RESULT line of a 1 GPU run with the RESULT line of a multi GPU run.
#   usage: ./check.sh single.out multi.out
# PASS means the residual, both checksums, and the center value agree to 1e-6
# (relative). The two programs use the same kernel and the same start, so a correct
# halo exchange gives the same grid.
f1="$1"; f2="$2"
if [ ! -f "$f1" ] || [ ! -f "$f2" ]; then echo "usage: $0 single.out multi.out"; exit 2; fi
r1=$(grep '^RESULT' "$f1" | head -1)
r2=$(grep '^RESULT' "$f2" | head -1)
if [ -z "$r1" ] || [ -z "$r2" ]; then echo "FAIL: no RESULT line found"; exit 1; fi
awk -v a="$r1" -v b="$r2" '
function field(s, key,   n, i, parts, kv) {
  n = split(s, parts, " ")
  for (i = 1; i <= n; i++) { split(parts[i], kv, "="); if (kv[1] == key) return kv[2] }
  return ""
}
BEGIN {
  nk = split("residual checksum wchecksum center", keys, " ")
  bad = 0
  for (i = 1; i <= nk; i++) {
    x = field(a, keys[i]) + 0; y = field(b, keys[i]) + 0
    d = x - y; if (d < 0) d = -d
    m = (x < 0 ? -x : x); if (m < 1e-30) m = 1e-30
    rel = d / m
    ok = (rel <= 1e-6)
    printf "  %-10s  1 GPU %.10e   multi %.10e   rel diff %.2e   %s\n", keys[i], x, y, rel, (ok ? "ok" : "MISMATCH")
    if (!ok) bad = 1
  }
  if (bad) { print "FAIL"; exit 1 } else { print "PASS"; exit 0 }
}'
