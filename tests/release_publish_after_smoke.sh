#!/usr/bin/env bash
# Verify release publication with synthetic tools and genuine archive/checksum operations.
set -euo pipefail
source_root="$(cd "$(dirname "$0")/.." && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
root="$tmp/repository"
mkdir -p "$root/scripts" "$root/kernels" "$tmp/bin"
cp "$source_root/scripts/release.sh" "$root/scripts/"
for f in README.md LICENSE CHANGELOG.md kernels/NOTICE; do printf 'fixture\n' > "$root/$f"; done

cat > "$tmp/bin/uname" <<'SH'
#!/bin/sh
case "$1" in -s) echo Darwin;; -m) echo arm64;; *) exit 1;; esac
SH
cat > "$tmp/bin/lipo" <<'SH'
#!/bin/sh
test "$1" = -archs && test -x "$2" && echo arm64
SH
cat > "$tmp/bin/cargo" <<'SH'
#!/bin/sh
set -eu
if [ "$1" = pkgid ]; then echo 'ingot#0.1.0'; exit 0; fi
test "$1" = build
while [ "$1" != --target-dir ]; do shift; done
bindir="$2/aarch64-apple-darwin/release"
mkdir -p "$bindir"
printf '#!/bin/sh\n# %s\n' "$FIXTURE_ID" > "$bindir/ingot"
cat >> "$bindir/ingot" <<'BIN'
if [ "$1" = --help ]; then test "$FIXTURE_FAIL" != help; else test "$1" = dev && test "$FIXTURE_FAIL" != tokenize; fi
BIN
chmod +x "$bindir/ingot"
SH
chmod +x "$tmp/bin/"*
export PATH="$tmp/bin:$PATH" CARGO_TARGET_DIR="$root/target" INGOT_SMOKE_MODEL="$tmp/synthetic.gguf"
: > "$INGOT_SMOKE_MODEL"
archive="$root/dist/ingot-0.1.0-aarch64-apple-darwin.tar.gz"
checksum="$archive.sha256"
run() { FIXTURE_ID="$1" FIXTURE_FAIL="$2" bash "$root/scripts/release.sh" > "$tmp/log" 2>&1; }
case "${1:-all}" in
  fresh)
    if run broken help; then echo 'expected help failure' >&2; exit 1; fi
    [[ ! -e "$archive" && ! -e "$checksum" ]] || { echo 'failed first build published release files' >&2; exit 1; }
    ;;
  help|tokenize)
    run good none
    cp "$archive" "$tmp/known-good.tar.gz"
    cp "$checksum" "$tmp/known-good.sha256"
    if run broken "$1"; then echo 'expected smoke failure' >&2; exit 1; fi
    cmp -s "$tmp/known-good.tar.gz" "$archive" && cmp -s "$tmp/known-good.sha256" "$checksum" || { echo 'failed rebuild replaced known-good files' >&2; exit 1; }
    ;;
  success)
    run first none
    cp "$archive" "$tmp/first.tar.gz"
    run second none
    (cd "$root/dist" && shasum -a 256 -c "$(basename "$checksum")")
    if cmp -s "$tmp/first.tar.gz" "$archive"; then echo 'verified rebuild was not published' >&2; exit 1; fi
    tar -xzOf "$archive" 'ingot-0.1.0-aarch64-apple-darwin/ingot' | grep -q '^# second$'
    ;;
  all)
    for scenario in fresh help tokenize success; do bash "$0" "$scenario"; done
    ;;
  *) exit 2;;
esac
