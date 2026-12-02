#!/usr/bin/env bash
# LF-normalized git-blob SHA-256 digests of the Wave 26 code/test/script files at a given commit.
# Usage: scripts/w26_digests.sh <freeze-commit> [extra gitignored artifact paths...]
set -euo pipefail

freeze="${1:?freeze commit}"
shift

files=(
  src/tmt/model/blocks.py
  src/tmt/model/complex_rot.py
  src/tmt/runtime/i48_benchmark.py
  src/tmt/runtime/w26_benchmark.py
  test/model/test_complex_rot.py
  test/runtime/test_w26_benchmark.py
  scripts/w26_run.sh
  scripts/w26_digests.sh
  scripts/w26_report.py
)

for path in "${files[@]}"; do
  printf '%s  %s\n' "$(git show "${freeze}:${path}" | sha256sum | cut -d' ' -f1)" "$path"
done

# gitignored runs/ artifacts are hashed as stored on disk
for path in "$@"; do
  printf '%s  %s\n' "$(sha256sum "$path" | cut -d' ' -f1)" "$path"
done
