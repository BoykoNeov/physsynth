#!/usr/bin/env bash
# Run the WHOLE Rust test suite with the test binaries side by side (Linux and macOS; on Windows
# use cargo-test-nice.ps1).
#
#   scripts/cargo-test-parallel.sh [release|debug]
#
# `cargo test` runs one test binary after another, so a file with one long test leaves every other
# core idle until it ends. This builds once, then keeps as many binaries running as there are
# cores (JOBS=n to change it), the longest of the last run first. Same binaries, same tests, same
# working directory and the doctests after: nothing is skipped. Logs and timings are under
# target/test-parallel/. Exits 1 if anything failed, naming the log.
set -u
cd "$(dirname "$0")/.." || exit 1
profile=${1:-release}
case $profile in
  release) flags=(--release) ;;
  debug) flags=() ;;
  *) echo "usage: $0 [release|debug]" >&2; exit 2 ;;
esac
jobs=${JOBS:-$(getconf _NPROCESSORS_ONLN)}
export LOGS="${CARGO_TARGET_DIR:-$PWD/target}/test-parallel/$profile"
mkdir -p "$LOGS"
rm -f "$LOGS"/*.log "$LOGS/build.json" "$LOGS/times.new"
seconds_file="$LOGS/seconds"
touch "$seconds_file"

cargo test --workspace ${flags[@]+"${flags[@]}"} --no-run \
  --message-format=json-render-diagnostics > "$LOGS/build.json" || exit 1

# One line per test binary: <seconds last time> <package dir> <target name> <binary>. A binary
# never timed goes first: an unknown cost is safer started early than late.
grep '"reason":"compiler-artifact"' "$LOGS/build.json" | grep '"test":true},"features"' \
  | sed -n 's/.*"manifest_path":"\([^"]*\)\/Cargo.toml".*"target":{[^}]*"name":"\([^"]*\)".*"executable":"\([^"]*\)".*/\1	\2	\3/p' \
  | while IFS=$'\t' read -r dir name exe; do
      key="$(basename "$dir").$name"
      was=$(awk -v k="$key" '$1 == k { print $2; exit }' "$seconds_file")
      printf '%s\t%s\t%s\t%s\n' "${was:-99999}" "$dir" "$key" "$exe"
    done | sort -rn > "$LOGS/queue"
count=$(wc -l < "$LOGS/queue" | tr -d ' ')
[ "$count" -gt 0 ] || { echo "no test binaries found" >&2; exit 1; }

run_one() {
  IFS=$'\t' read -r _ dir key exe <<< "$1"
  local t0=$SECONDS code
  (cd "$dir" && CARGO_MANIFEST_DIR="$dir" "$exe" --test-threads=2) > "$LOGS/$key.log" 2>&1
  code=$?
  printf '%s %s %s\n' "$key" "$((SECONDS - t0))" "$code" >> "$LOGS/times.new"
  [ "$code" -eq 0 ] || echo "FAILED (exit $code): $LOGS/$key.log"
}
export -f run_one
t0=$SECONDS
tr '\n' '\0' < "$LOGS/queue" | xargs -0 -n 1 -P "$jobs" bash -c 'run_one "$1"' _
wall=$((SECONDS - t0))

cargo test --workspace ${flags[@]+"${flags[@]}"} --doc > "$LOGS/doc.log" 2>&1
doc=$?
[ "$doc" -eq 0 ] || echo "FAILED: $LOGS/doc.log"

cp "$LOGS/times.new" "$seconds_file"
ran=$(wc -l < "$LOGS/times.new" | tr -d ' ')
failed=$(awk '$3 != 0' "$LOGS/times.new" | wc -l | tr -d ' ')
passed=$(sed -n 's/^test result:.* \([0-9]*\) passed;.*/\1/p' "$LOGS"/*.log | awk '{ n += $1 } END { print n + 0 }')
echo "$ran of $count binaries, $passed tests passed, $failed binaries failed, $wall s"
[ "$failed" -eq 0 ] && [ "$doc" -eq 0 ] && [ "$ran" -eq "$count" ]
