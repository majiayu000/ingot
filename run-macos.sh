#!/bin/bash
set -euo pipefail
root="$(CDPATH= cd -- "$(dirname "$0")" && pwd -P)"
server="$root/build-macos/bin/llama-server"
if [[ ! -x "$server" ]]; then
  printf 'Run %s first.\n' "$root/setup-macos.sh" >&2
  exit 1
fi
export STRATA_SSD_EXPERTS=1
exec "$server" --host 127.0.0.1 --port 8080 --gpu-layers 99 \
  --load-mode mmap --lazy-mode on --moe-expert-cache 64 --ctx-size 8192 \
  --batch-size 1024 --ubatch-size 1024 --parallel 1 --jinja "$@"
