param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[0-9a-f]{40}$')]
    [string]$Freeze,
    [string]$Python = $env:TMT_PYTHON,
    [string]$GxxBin = $env:TMT_GXX_BIN,
    [string]$MlxCpuCacheDir = $env:MLX_CPU_CACHE_DIR,
    [string]$TmpDir = $env:TMT_TMPDIR
)

$ErrorActionPreference = 'Stop'

$paths = [ordered]@{
    TMT_PYTHON = $Python
    TMT_GXX_BIN = $GxxBin
    MLX_CPU_CACHE_DIR = $MlxCpuCacheDir
    TMT_TMPDIR = $TmpDir
}
foreach ($name in $paths.Keys) {
    $path = $paths[$name]
    if ([string]::IsNullOrWhiteSpace($path)) {
        throw "Required WSL path $name is unset. Set the environment variable or pass its launcher parameter."
    }
    if (-not $path.StartsWith('/')) {
        throw "Required WSL path $name must be an absolute Linux path."
    }
}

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
python=${TMT_PYTHON:?Set TMT_PYTHON to the WSL Python executable}
if [[ ! -f "$python" || ! -x "$python" ]]; then
    printf '%s\n' 'TMT_PYTHON must point to an executable file in WSL.' >&2
    exit 1
fi
if [[ ! -d "$TMT_GXX_BIN" ]]; then
    printf '%s\n' 'TMT_GXX_BIN must point to the WSL compiler bin directory.' >&2
    exit 1
fi
if [[ ! -d "$TMT_TMPDIR" || ! -w "$TMT_TMPDIR" ]]; then
    printf '%s\n' 'TMT_TMPDIR must point to a writable directory in WSL.' >&2
    exit 1
fi
export PATH="$TMT_GXX_BIN:$PATH"
export MLX_CPU_CACHE_DIR
export TMPDIR="$TMT_TMPDIR"
export PYTHONPATH=./src PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

freeze=$1
folder=runs/cl-suite-v4-held-out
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
    # WSLENV passes the Linux paths as-is, including paths containing spaces.
    $previousWslEnv = $env:WSLENV
    $previousPaths = @{}
    $wslEntries = @($previousWslEnv -split ':' | Where-Object { $_ -and ($_ -split '/', 2)[0] -notin $paths.Keys })
    try {
        foreach ($name in $paths.Keys) {
            $previousPaths[$name] = [Environment]::GetEnvironmentVariable($name)
            [Environment]::SetEnvironmentVariable($name, $paths[$name])
            $wslEntries += "$name/u"
        }
        $env:WSLENV = $wslEntries -join ':'
        Write-Output "Frozen HEAD verified before held-out evaluation ($Freeze)."
        wsl.exe --exec bash $runner $Freeze
        if ($LASTEXITCODE -ne 0) {
            throw 'The held-out batch failed. Inspect its logs and preserve its launch directory.'
        }
    } finally {
        $env:WSLENV = $previousWslEnv
        foreach ($name in $previousPaths.Keys) {
            [Environment]::SetEnvironmentVariable($name, $previousPaths[$name])
        }
        Assert-Freeze
        Write-Output "Frozen HEAD verified after held-out evaluation ($Freeze)."
    }
} finally {
    Pop-Location
}
