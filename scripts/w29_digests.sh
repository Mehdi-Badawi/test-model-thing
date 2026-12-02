#!/usr/bin/env bash
# LF-normalized git-blob SHA-256 digests of the Wave 29 code/test/script/prereg files at a given commit.
# Usage: scripts/w29_digests.sh <freeze-commit> [extra gitignored artifact paths...]
set -euo pipefail

freeze="${1:?freeze commit}"
shift

files=(
  src/tmt/model/salience_kv.py
  src/tmt/runtime/w29_kv_swa_benchmark.py
  test/model/test_salience_kv.py
  test/runtime/test_w29_kv_swa_benchmark.py
  scripts/w29_kv_swa_run.py
  scripts/w29_digests.sh
  scripts/w29_report.py
  docs/w29-i48-d52-content-addressed-kv-swa-prereg.md
)

for path in "${files[@]}"; do
  printf '%s  %s\n' "$(git show "${freeze}:${path}" | sha256sum | cut -d' ' -f1)" "$path"
done

# gitignored runs/ artifacts are hashed as stored on disk
for path in "$@"; do
  printf '%s  %s\n' "$(sha256sum "$path" | cut -d' ' -f1)" "$path"
done
