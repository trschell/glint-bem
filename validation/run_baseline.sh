#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Verification baseline: runs every validation/validate_*.py.
# Usage:   bash validation/run_baseline.sh [python]
#
# Lifted from SuperPEEC's runner (sppeec commit c61c703) without its
# machine-local anchors and line counts.
#
# A SKIPPED VALIDATOR IS NOT A PASSING ONE. A validator that prints
# 'SKIP: ...' and exits 0 because an input or a device is absent is
# counted and named separately, never scored as PASS. The script exits
# non-zero if anything FAILS.
set -u
shopt -s nullglob
cd "$(dirname "$0")/.."
PY="${1:-python3}"
echo "python: $($PY -V 2>&1)   repo: $(pwd)"
export PYTHONPATH=src:validation
n_pass=0; n_skip=0; n_fail=0; skipped=""; failed=""
for v in validation/validate_*.py; do
  name="$(basename ${v%.py})"
  out=$("$PY" "$v" 2>&1); rc=$?
  reason=$(echo "$out" | grep -m1 '^SKIP' | cut -c7-72)
  if [ $rc -ne 0 ]; then
    n_fail=$((n_fail+1)); failed="$failed $name"
    printf '%-36s FAIL(rc=%d)  %s\n' "$name" $rc \
       "$(echo "$out" | grep -E '^FAIL|Error' | head -1)"
  elif [ -n "$reason" ]; then
    n_skip=$((n_skip+1)); skipped="$skipped $name"
    printf '%-36s SKIP  %s\n' "$name" "$reason"
  else
    n_pass=$((n_pass+1)); printf '%-36s PASS\n' "$name"
  fi
done
echo "--- $n_pass passed, $n_skip SKIPPED (not tested), $n_fail failed ---"
if [ $n_skip -gt 0 ]; then
  echo "NOT TESTED:$skipped"
  echo "  ^ these exited 0 WITHOUT RUNNING; until they run, this suite"
  echo "    is not a full gate."
fi
[ $n_fail -gt 0 ] && echo "FAILED:$failed"
# Non-zero exit on any FAIL so callers can gate on this script. Skips
# deliberately do NOT fail the run, but they are counted and named
# above so they cannot be mistaken for coverage.
exit $(( n_fail > 0 ))
