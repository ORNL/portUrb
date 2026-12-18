#!/usr/bin/env bash

set -euo pipefail

usage() {
  echo "Usage: $0 --executable FILE --output FILE --remarks-dir DIR \\" >&2
  echo "          --source-root DIR --cuobjdump FILE --nvdisasm FILE" >&2
}

executable=""
output=""
remarks_dir=""
source_root=""
cuobjdump=""
nvdisasm=""

while (( $# > 0 )); do
  case "$1" in
    --executable) executable="$2"; shift 2 ;;
    --output) output="$2"; shift 2 ;;
    --remarks-dir) remarks_dir="$2"; shift 2 ;;
    --source-root) source_root="$2"; shift 2 ;;
    --cuobjdump) cuobjdump="$2"; shift 2 ;;
    --nvdisasm) nvdisasm="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "$executable" || -z "$output" || -z "$remarks_dir" || -z "$source_root" ||
      -z "$cuobjdump" || -z "$nvdisasm" ]]; then
  usage
  exit 2
fi

if [[ ! -f "$executable" ]]; then
  echo "CUDA resource report: executable not found: $executable" >&2
  exit 1
fi

if [[ ! -d "$remarks_dir" ]]; then
  echo "CUDA resource report: compiler resource directory not found: $remarks_dir" >&2
  exit 1
fi

if [[ ! -d "$source_root" ]]; then
  echo "CUDA resource report: source root not found: $source_root" >&2
  exit 1
fi

executable_dir="$(cd "$(dirname "$executable")" && pwd -P)"
executable="$executable_dir/$(basename "$executable")"
source_root="$(cd "$source_root" && pwd -P)"
temporary_dir="$(mktemp -d "${TMPDIR:-/tmp}/porturb-cuda-resources.XXXXXX")"
trap 'rm -rf "$temporary_dir"' EXIT

mapfile -d '' remarks_files < <(find "$remarks_dir" -type f -name '*.cuda-resource-remarks' -print0 | sort -z)
if (( ${#remarks_files[@]} == 0 )); then
  echo "CUDA resource report: no ptxas resource records found in $remarks_dir" >&2
  exit 1
fi

rows="$temporary_dir/rows.tsv"
awk '
  function trim(value) {
    sub(/^[[:space:]]+/, "", value)
    sub(/[[:space:]]+$/, "", value)
    return value
  }
  function flush_record(arch_base, max_warps, allocated_regs, active_warps, occupancy) {
    if (kernel == "" || registers == "") return
    arch_base = arch
    sub(/[[:alpha:]]+$/, "", arch_base)
    max_warps = 0
    if (arch_base == "sm_70" || arch_base == "sm_72" || arch_base == "sm_80" ||
        arch_base == "sm_90" || arch_base == "sm_100" || arch_base == "sm_103" ||
        arch_base == "sm_110") {
      max_warps = 64
    } else if (arch_base == "sm_75") {
      max_warps = 32
    } else if (arch_base == "sm_86" || arch_base == "sm_87" || arch_base == "sm_88" ||
               arch_base == "sm_89" || arch_base == "sm_120" || arch_base == "sm_121") {
      max_warps = 48
    }

    occupancy = "N/A"
    if (max_warps > 0) {
      allocated_regs = int((registers + 7) / 8) * 8
      active_warps = int(65536 / (allocated_regs * 32))
      if (active_warps > max_warps) active_warps = max_warps
      occupancy = sprintf("%.1f%% (%d/%d warps)", 100 * active_warps / max_warps,
                          active_warps, max_warps)
    } else {
      unsupported_arch[arch] = 1
    }
    print object "\t" arch "\t" kernel "\t" registers "\t" spill_stores "\t" \
          spill_loads "\t" stack_frame "\t" occupancy
  }
  FNR == 1 {
    flush_record()
    object = FILENAME
    sub(/\.cuda-resource-remarks$/, "", object)
    kernel = ""
    arch = ""
    registers = ""
    spill_stores = "N/A"
    spill_loads = "N/A"
    stack_frame = "N/A"
  }
  /^ptxas info[[:space:]]*:[[:space:]]*Compiling entry function/ {
    flush_record()
    line = $0
    sub(/^.*Compiling entry function /, "", line)
    sub(/^'\''/, "", line)
    split(line, fields, "'\''")
    kernel = fields[1]
    arch = $0
    sub(/^.*for /, "", arch)
    sub(/^'\''/, "", arch)
    sub(/'\''.*$/, "", arch)
    registers = ""
    spill_stores = "N/A"
    spill_loads = "N/A"
    stack_frame = "N/A"
    next
  }
  /^ptxas info[[:space:]]*:[[:space:]]*Function properties for/ {
    kernel = $0
    sub(/^.*Function properties for[[:space:]]*/, "", kernel)
    kernel = trim(kernel)
    next
  }
  /^[[:space:]]*[0-9]+ bytes stack frame, [0-9]+ bytes spill stores, [0-9]+ bytes spill loads/ {
    split($0, resource_fields, ",")
    stack_frame = trim(resource_fields[1])
    sub(/ bytes stack frame$/, "", stack_frame)
    spill_stores = trim(resource_fields[2])
    sub(/ bytes spill stores$/, "", spill_stores)
    spill_loads = trim(resource_fields[3])
    sub(/ bytes spill loads$/, "", spill_loads)
    next
  }
  /^ptxas info[[:space:]]*:[[:space:]]*Used [0-9]+ registers/ {
    registers = $0
    sub(/^.*Used[[:space:]]*/, "", registers)
    sub(/[[:space:]]+registers.*$/, "", registers)
    flush_record()
    kernel = ""
    registers = ""
    next
  }
  END {
    flush_record()
    for (arch in unsupported_arch)
      printf "CUDA resource report: occupancy estimate unavailable for %s\n", arch > "/dev/stderr"
  }
' "${remarks_files[@]}" > "$rows"

if [[ ! -s "$rows" ]]; then
  echo "CUDA resource report: no CUDA kernel resource records found in $remarks_dir" >&2
  exit 1
fi

image_dir="$temporary_dir/images"
mkdir "$image_dir"
(
  cd "$image_dir"
  "$cuobjdump" --extract-elf all "$executable" >/dev/null
)
mapfile -d '' cubins < <(find "$image_dir" -type f -name '*.cubin' -print0 | sort -z)
locations="$temporary_dir/source-locations.tsv"
: > "$locations"
if (( ${#cubins[@]} == 0 )); then
  echo "CUDA resource report: no embedded cubins found; source locations will be unavailable" >&2
else
  disassembly_files=()
  for ((image_index=0; image_index < ${#cubins[@]}; image_index++)); do
    disassembly="$temporary_dir/disassembly-${image_index}.txt"
    "$nvdisasm" --print-code --print-line-info "${cubins[$image_index]}" > "$disassembly"
    disassembly_files+=("$disassembly")
  done
  awk -v root="$source_root" '
    function source_priority(path) {
      if (index(path, root "/") == 1) {
        if (path ~ /\/external\/(kokkos|YAKL)\//) return 3
        return 4
      }
      return 1
    }
    FNR == 1 { current_kernel = "" }
    /^[[:space:]]*\.text\.[^:]+:$/ {
      current_kernel = $0
      sub(/^[[:space:]]*\.text\./, "", current_kernel)
      sub(/:$/, "", current_kernel)
      next
    }
    index($0, "//## File \"") {
      if (current_kernel == "") next
      path = substr($0, index($0, "//## File \"") + 11)
      sub(/\", line [0-9]+[[:space:]]*$/, "", path)
      line = $0
      sub(/^.*\", line /, "", line)
      sub(/[^0-9].*$/, "", line)
      if (path == "" || line !~ /^[0-9]+$/) next
      priority = source_priority(path)
      key = current_kernel SUBSEP path SUBSEP line
      count[key]++
      if (!(current_kernel in best_priority) ||
          priority > best_priority[current_kernel] ||
          (priority == best_priority[current_kernel] &&
           count[key] > best_count[current_kernel])) {
        best_path[current_kernel] = path
        best_line[current_kernel] = line
        best_priority[current_kernel] = priority
        best_count[current_kernel] = count[key]
      }
    }
    END {
      for (kernel in best_path)
        print kernel "\t" best_path[kernel] "\t" best_line[kernel]
    }
  ' "${disassembly_files[@]}" > "$locations"
fi

located_rows="$temporary_dir/located.tsv"
awk -F '\t' -v root="$source_root" '
  FILENAME == ARGV[1] {
    source_file[$1] = $2
    source_line[$1] = $3
    next
  }
  {
    file = ($3 in source_file) ? source_file[$3] : "?"
    line = ($3 in source_line) ? source_line[$3] : "?"
    if (file != "?" && index(file, root "/") == 1)
      file = substr(file, length(root)+2)
    if (file == "?" || line == "?")
      missing_source[$3] = 1
    print file "\t" line "\t" $0
  }
  END {
    for (kernel in missing_source) missing_count++
    if (missing_count > 0)
      printf "CUDA resource report: source locations unavailable for %d kernel(s)\n", missing_count > "/dev/stderr"
  }
' "$locations" "$rows" > "$located_rows"

normalized_rows="$temporary_dir/normalized.tsv"
LC_ALL=C sort -t $'\t' -k1,1 -k2,2n -k5,5 "$located_rows" > "$normalized_rows"
mkdir -p "$(dirname "$output")"
temporary_output="$(mktemp "${output}.tmp.XXXXXX")"
trap 'rm -rf "$temporary_dir"; rm -f "$temporary_output"' EXIT
awk -F '\t' -v executable_name="$(basename "$executable")" '
  function clip(value, width) {
    if (length(value) <= width) return value
    return "..." substr(value, length(value)-(width-4))
  }
  BEGIN {
    print "CUDA kernel resources for " executable_name
    print "Register-limited occupancy is a static ceiling; launch block size and dynamic shared memory are not included."
    print ""
    printf "%-64s | %6s | %-48s | %-8s | %-88s | %8s | %13s | %12s | %12s | %-28s\n", \
      "file", "line", "object", "SM", "kernel", "registers", "spill stores", "spill loads", "stack frame", "reg-limited occupancy"
    printf "%-64s-+-%6s-+-%-48s-+-%-8s-+-%-88s-+-%8s-+-%13s-+-%12s-+-%12s-+-%-28s\n", \
      "----------------------------------------------------------------", "------", \
      "------------------------------------------------", "--------", \
      "----------------------------------------------------------------------------------------", \
      "--------", "-------------", "------------", "------------", "----------------------------"
  }
  {
    printf "%-64s | %6s | %-48s | %-8s | %-88s | %8s | %13s | %12s | %12s | %-28s\n", \
      clip($1, 64), $2, clip($3, 48), $4, clip($5, 88), $6, $7, $8, $9, $10
  }
' "$normalized_rows" > "$temporary_output"
mv "$temporary_output" "$output"

row_count="$(wc -l < "$normalized_rows")"
echo "Wrote $row_count CUDA kernel rows to $output"
