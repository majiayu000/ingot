#!/usr/bin/env bash
# Exercise the CLI release script up to its first staged copy; no compiler, Apple SDK,
# or filesystem writes needed. An old arm64 binary can pass lipo just like a new one.
set -euo pipefail
script="$(cd "$(dirname "$0")/.." && pwd)/scripts/release.sh"
uname() { case "$1" in -s) echo Darwin ;; -m) echo arm64 ;; *) return 1 ;; esac; }
cargo() {
  if [[ "$1" == pkgid ]]; then echo 'ingot#0.1.0'; return; fi
  [[ "$1" == build ]] || return 1
  shift
  local triple="${CARGO_BUILD_TARGET:-}" dir="${CARGO_TARGET_DIR:-${FIXTURE_CONFIG_DIR:-$PWD/target}}"
  while (($#)); do
    case "$1" in
      --target) triple="$2"; shift 2 ;;
      --target-dir) dir="$2"; shift 2 ;;
      *) shift ;;
    esac
  done
  built="$dir/${triple:+$triple/}release/ingot"
}
lipo() {
  [[ "$1" == -archs ]] || return 1
  if [[ "$2" == "$built" || "$2" == "$legacy" ]]; then echo arm64; else return 1; fi
}
mktemp() { echo /virtual-ingot-stage; }
mkdir() { :; }
rm() { :; }
cp() {
  if [[ "$1" != "$built" ]]; then
    echo "Staged $1, but this build produced $built" >&2
    exit 1
  fi
  echo "Staged this build's binary"
  exit 0
}
export -f uname cargo lipo mktemp mkdir rm cp
unset CARGO_TARGET_DIR CARGO_BUILD_TARGET FIXTURE_CONFIG_DIR
check() {
  local legacy="${CARGO_TARGET_DIR:-$(dirname "$(dirname "$script")")/target}/release/ingot"
  export legacy
  [[ "$(bash "$script")" == "Staged this build's binary" ]]
}
failed=0
check || failed=1
CARGO_BUILD_TARGET=aarch64-apple-darwin check || failed=1
FIXTURE_CONFIG_DIR='/virtual/alternate output' check || failed=1
CARGO_TARGET_DIR='/virtual/environment override' CARGO_BUILD_TARGET=aarch64-apple-darwin check || failed=1
exit "$failed"
