#!/usr/bin/env bash
# LF-normalized git-blob SHA-256 digests of the Wave 30 code/test/script/prereg files at a given commit.
# Usage: scripts/w30_digests.sh <freeze-commit> [extra gitignored artifact paths...]
set -euo pipefail

freeze="${1:?freeze commit}"
shift

files=(
  src/tmt/model/salience_kv_v2.py
  src/tmt/runtime/w30_kv_overload_benchmark.py
  test/model/test_salience_kv_v2.py
  test/runtime/test_w30_kv_overload.py
  scripts/w30_kv_overload_run.py
  scripts/w30_digests.sh
  scripts/w30_report.py
  docs/w30-d52-salience-kv-overload-multibind-prereg.md
)

for path in "${files[@]}"; do
  printf '%s  %s\n' "$(git show "${freeze}:${path}" | sha256sum | cut -d' ' -f1)" "$path"
done

# gitignored runs/ artifacts are hashed as stored on disk
for path in "$@"; do
  printf '%s  %s\n' "$(sha256sum "$path" | cut -d' ' -f1)" "$path"
done
