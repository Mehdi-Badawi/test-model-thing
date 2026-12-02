#!/usr/bin/env bash
# LF-normalized git-blob SHA-256 digests of the Wave 28 code/test/script/prereg files at a given commit.
# Usage: scripts/w28_digests.sh <freeze-commit> [extra gitignored artifact paths...]
set -euo pipefail

freeze="${1:?freeze commit}"
shift

files=(
  src/tmt/model/dilated.py
  src/tmt/runtime/w28_benchmark.py
  test/model/test_dilated_swa.py
  test/runtime/test_w28_benchmark.py
  scripts/w28_run.sh
  scripts/w28_digests.sh
  scripts/w28_report.py
  docs/w28-i48-beyond-window-landmark-swa-prereg.md
)

for path in "${files[@]}"; do
  printf '%s  %s\n' "$(git show "${freeze}:${path}" | sha256sum | cut -d' ' -f1)" "$path"
done

# gitignored runs/ artifacts are hashed as stored on disk
for path in "$@"; do
  printf '%s  %s\n' "$(sha256sum "$path" | cut -d' ' -f1)" "$path"
done
