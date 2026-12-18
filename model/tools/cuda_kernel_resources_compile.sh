#!/usr/bin/env bash

set -euo pipefail

output=""
previous=""
for argument in "$@"; do
  if [[ "$previous" == "-o" ]]; then
    output="$argument"
    break
  fi
  previous="$argument"
done

if [[ -z "$output" ]]; then
  exec "$@"
fi

remarks_file="${output}.cuda-resource-remarks"
diagnostics="$(mktemp "${output}.cuda-resource-diagnostics.XXXXXX")"
trap 'rm -f "$diagnostics"' EXIT
rm -f "$remarks_file"

set +e
"$@" 2> "$diagnostics"
status=$?
set -e

awk -v report="$remarks_file" '
  /^ptxas info[[:space:]]*:[[:space:]]*Compiling entry function/ ||
  /^ptxas info[[:space:]]*:[[:space:]]*Function properties for/ ||
  /^ptxas info[[:space:]]*:[[:space:]]*Used [0-9]+ registers/ ||
  /^[[:space:]]*[0-9]+ bytes stack frame, [0-9]+ bytes spill stores, [0-9]+ bytes spill loads/ {
    print >> report
    next
  }
  /^ptxas info[[:space:]]*:/ { next }
  { print }
' "$diagnostics" >&2

if (( status != 0 )); then
  rm -f "$remarks_file"
fi
exit "$status"
