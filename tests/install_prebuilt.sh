#!/usr/bin/env bash
# Run the real installer with isolated files and stubbed macOS probes.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
export HOME="$scratch/home" PATH="$scratch/tools:$PATH"
mkdir -p "$HOME" "$scratch/tools"
cat > "$scratch/tools/uname" <<'SH'
#!/bin/sh
case "$1" in
  -s) echo Darwin ;;
  -m) echo arm64 ;;
  *) exit 1 ;;
esac
SH
printf '#!/bin/sh\necho 15.0\n' > "$scratch/tools/sw_vers"
printf '#!/bin/sh\necho fixture\n' > "$scratch/tools/sysctl"
unset CARGO_TARGET_DIR
repo="$scratch/source tree"
mkdir -p "$repo/scripts" "$repo/target/release"
cp "$root/scripts/install.sh" "$repo/scripts/"
printf '#!/bin/sh\nexit 1\n' > "$scratch/tools/xcode-select"
printf '#!/bin/sh\necho ingot-fixture\n' > "$repo/target/release/ingot"
chmod +x "$scratch"/tools/* "$repo/target/release/ingot"
installer="$repo/scripts/install.sh"

# Missing path arguments must fail before the installer handles other flags.
# In particular, a preview request must not become a build or an install.
for option in --prefix --binary; do
  case "$option" in
    --prefix) expected='install.sh: --prefix requires a directory' ;;
    --binary) expected='install.sh: --binary requires a path' ;;
  esac
  for flag in '' --prefix --binary --no-build --yes --dry-run -h --help; do
    result=0
    output=$(bash "$installer" "$option" "$flag" 2>&1) || result=$?
    [[ $result == 2 && $output == "$expected" ]] || {
      printf 'unexpected result for %s %q: exit %s, %s\n' "$option" "$flag" "$result" "$output" >&2
      exit 1
    }
  done
  result=0
  output=$(bash "$installer" "$option" 2>&1) || result=$?
  [[ $result == 2 && $output == "$expected" ]]
done

# A source build still needs the compiler, even in a dry run.
if bash "$installer" --dry-run > "$scratch/build" 2>&1; then
  echo 'source build unexpectedly accepted missing build tools' >&2
  exit 1
fi
grep -Fq 'Xcode Command Line Tools are missing' "$scratch/build"

# Reuse an executable without a development environment.
bash "$installer" --no-build --dry-run > "$scratch/preview"
[[ ! -e "$HOME/.local/bin/ingot" ]]
bash "$installer" --no-build > "$scratch/installed"
[[ "$("$HOME/.local/bin/ingot" --version)" == ingot-fixture ]]

# Missing executables must still be diagnosed in --no-build mode.
mv "$repo/target/release/ingot" "$scratch/old"
if bash "$installer" --no-build --dry-run > "$scratch/missing" 2>&1; then
  echo 'missing executable incorrectly passed' >&2
  exit 1
fi
grep -Fq 'ingot not found' "$scratch/missing"
echo 'Installer prebuilt checks passed.'
