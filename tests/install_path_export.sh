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
printf '#!/bin/sh\necho ingot-fixture\n' > "$scratch/tools/fixture"
chmod +x "$scratch"/tools/*
prefix="$HOME/install [local].1"
line="export PATH=\"$prefix/bin:\$PATH\""
rc="$HOME/.zshrc"
install_fixture() {
  bash "$root/scripts/install.sh" --binary "$scratch/tools/fixture" --prefix "$prefix" --yes > "$scratch/log"
}

# A disabled copy is not an active PATH setting. Keep the comment and append once.
printf '  # %s\n' "$line" > "$rc"
install_fixture
grep -Fxq "  # $line" "$rc"
grep -Fxq "$line" "$rc"
cp "$rc" "$scratch/once"
install_fixture
cmp "$rc" "$scratch/once"

# Existing active exports may be indented or have a trailing comment.
for suffix in '  ' '  # already configured'; do
  printf '  %s%s' "$line" "$suffix" > "$rc"
  cp "$rc" "$scratch/active"
  install_fixture
  cmp "$rc" "$scratch/active"
done
echo 'Installer PATH export checks passed.'
