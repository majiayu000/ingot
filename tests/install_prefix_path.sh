#!/usr/bin/env bash
# Preview only: replay the installer's proposed .zshrc line in fresh Zsh processes.
set -euo pipefail
installer=${1:-$(cd "$(dirname "$0")/.." && pwd)/scripts/install.sh}
export HOME=/dev/null PATH=/usr/bin:/bin
uname() {
  case "$1" in -s) echo Darwin ;; -m) echo arm64 ;; *) return 1 ;; esac
}
sw_vers() { echo 15.0; }
sysctl() { echo fixture; }
export -f uname sw_vers sysctl

cd /usr
for prefix in local ./local 'tools with spaces' . /usr/local; do
  preview=$(bash "$installer" --binary /bin/sh --prefix "$prefix" --yes --dry-run)
  line=$(printf '%s\n' "$preview" | sed -n 's|^+ append to /dev/null/.zshrc: ||p')
  [[ $line == 'export PATH='* ]]
  expected=$(zsh -fc 'p=$1/bin; print -r -- "${p:a}"' _ "$prefix")
  for start in /usr /dev; do
    actual=$(cd "$start" && zsh -fc "$line"$'\n''print -r -- "${path[1]:a}"')
    [[ $actual == "$expected" ]] || {
      printf 'prefix %s from %s: wanted %s, got %s\n' "$prefix" "$start" "$expected" "$actual" >&2
      exit 1
    }
  done
done
echo 'Installer PATH entries stay valid across working directories.'
