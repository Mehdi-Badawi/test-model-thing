param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[0-9a-f]{40}$')]
    [string]$Freeze
)

$ErrorActionPreference = 'Stop'

function Assert-Freeze {
    $headCommit = git rev-parse HEAD
    if ($LASTEXITCODE -ne 0 -or $headCommit -cne $Freeze) {
        throw 'HEAD must match the full freeze SHA.'
    }
    $changes = git status --porcelain=v1 --untracked-files=all
    if ($LASTEXITCODE -ne 0 -or $changes) {
        throw 'The freeze requires a clean working tree.'
    }
    if (git ls-files -- runs/) {
        throw 'The worktree contains tracked run artifacts.'
    }
    if ($LASTEXITCODE -ne 0) {
        throw 'Unable to verify that run artifacts are untracked.'
    }
}

Push-Location (Join-Path $PSScriptRoot '..')
try {
    Assert-Freeze
    # Reserving a fixed directory gives the held-out batch one launch per worktree.
    New-Item -ItemType Directory -Path runs -Force | Out-Null
    New-Item -ItemType Directory -Path runs/cl-suite-v4-held-out | Out-Null
    $runner = 'runs/cl-suite-v4-held-out/launch.sh'
    $program = @'
set -euo pipefail
export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH
export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache
export TMPDIR=/var/tmp
export PYTHONPATH=./src PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

freeze=$1
folder=runs/cl-suite-v4-held-out
python=~/tmt-venv-cpu/bin/python
test -x "$python"
start=$SECONDS
pids=()
shards=()
for seed in 495 506 517 528 539; do
    shard="$folder/seed-$seed.json"
    "$python" -m tmt cl-suite-v4 run --freeze "$freeze" --seeds "$seed" --json "$shard" \
        > "$folder/seed-$seed.log" 2>&1 &
    pids+=("$!")
    shards+=("$shard")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
printf '%s\n' "$((SECONDS - start))" > "$folder/batch-wall-seconds.txt"
test "$status" -eq 0
"$python" -m tmt cl-suite-v4 merge "${shards[@]}" --json "$folder/merged.json" --markdown "$folder/merged.md" \
    > "$folder/merge.log" 2>&1
'@
    [IO.File]::WriteAllText((Join-Path (Get-Location).Path $runner), $program.Replace("`r", '') + "`n")
    try {
        Write-Output "Frozen HEAD verified before held-out evaluation ($Freeze)."
        wsl.exe --exec bash $runner $Freeze
        if ($LASTEXITCODE -ne 0) {
            throw 'The held-out batch failed. Inspect its logs and preserve its launch directory.'
        }
    } finally {
        Assert-Freeze
        Write-Output "Frozen HEAD verified after held-out evaluation ($Freeze)."
    }
} finally {
    Pop-Location
}
