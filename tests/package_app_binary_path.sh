#!/usr/bin/env bash
# Exercise the real packager up to the staged engine. No SDK, weights or signing.
set -euo pipefail
source_root="$(cd "$(dirname "$0")/.." && pwd)"
fixture="$(mktemp -d)"
trap 'rm -rf "$fixture"' EXIT
mkdir -p "$fixture/scripts" "$fixture/app/.build/release"
cp "$source_root/scripts/package-app.sh" "$fixture/scripts/"
touch "$fixture/app/Info.plist" "$fixture/app/.build/release/Ingot"
uname() { case "$1" in -s) echo Darwin ;; -m) echo arm64 ;; *) return 1 ;; esac; }
swift() { :; }
sips() { :; }
cargo() {
  if [[ "$1" == pkgid ]]; then echo 'ingot#0.1.0'; return; fi
  [[ "$1" == build ]] || return 1
  shift
  local dir="${CARGO_TARGET_DIR:-${FIXTURE_CONFIG_DIR:-$PWD/target}}" triple="${CARGO_BUILD_TARGET:-}"
  while (($#)); do
    case "$1" in
      --target-dir) dir="$2"; shift 2 ;;
      --target) triple="$2"; shift 2 ;;
      *) shift ;;
    esac
  done
  mkdir -p "$dir/${triple:+$triple/}release"
  printf 'fresh %s\n' "${triple:-aarch64-apple-darwin}" > "$dir/${triple:+$triple/}release/ingot"
}
iconutil() {
  # Stop before code signing, image creation or notarization.
  [[ "$(cat dist/Ingot.app/Contents/Resources/ingot)" == 'fresh aarch64-apple-darwin' ]] || exit 1
  echo 'staged the fresh arm64 engine'
  exit 0
}
export -f uname swift sips cargo iconutil
unset CARGO_TARGET_DIR CARGO_BUILD_TARGET FIXTURE_CONFIG_DIR
check() {
  local dir="${CARGO_TARGET_DIR:-$fixture/target}"
  mkdir -p "$dir/release"
  echo stale > "$dir/release/ingot"
  [[ "$(bash "$fixture/scripts/package-app.sh")" == "staged the fresh arm64 engine" ]]
}
check
CARGO_BUILD_TARGET=aarch64-apple-darwin check
FIXTURE_CONFIG_DIR="$fixture/configured target" check
CARGO_TARGET_DIR="$fixture/environment target" CARGO_BUILD_TARGET=x86_64-apple-darwin check
