#!/usr/bin/env bash
# LF-normalized git-blob SHA-256 digests of the Wave 31 / D#47 code/test/script/prereg files at a given commit.
# Usage: scripts/w31_d47_digests.sh <freeze-commit> [extra gitignored artifact paths...]
set -euo pipefail

freeze="${1:?freeze commit}"
shift

files=(
  src/tmt/runtime/w31_d47_zk_bound_benchmark.py
  test/runtime/test_w31_d47_zk_bound_benchmark.py
  scripts/w31_d47_run.py
  scripts/w31_d47_report.py
  scripts/w31_d47_digests.sh
  docs/w31-d47-zk-bound-vs-spotcheck-prereg.md
)

for path in "${files[@]}"; do
  printf '%s  %s\n' "$(git show "${freeze}:${path}" | sha256sum | cut -d' ' -f1)" "$path"
done

# gitignored runs/ artifacts are hashed as stored on disk
for path in "$@"; do
  printf '%s  %s\n' "$(sha256sum "$path" | cut -d' ' -f1)" "$path"
done
