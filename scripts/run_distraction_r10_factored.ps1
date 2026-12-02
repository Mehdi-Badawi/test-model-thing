param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[0-9a-f]{40}$')][string]$Freeze,
    [Parameter(Mandatory = $true)][string]$CpuPython,
    [string]$LinuxPath = '/usr/local/bin:/usr/bin:/bin',
    [string]$CpuCache,
    [string]$CpuTemp,
    [ValidateRange(1, 12)][int]$Workers = 6
)

$ErrorActionPreference = 'Stop'

function Assert-FrozenTree {
    $head = git rev-parse HEAD
    if ($LASTEXITCODE -ne 0 -or $head -cne $Freeze) { throw 'HEAD must equal the freeze commit' }
    $changes = git status --porcelain=v1 --untracked-files=all
    if ($LASTEXITCODE -ne 0 -or $changes) { throw 'The freeze requires a clean index and worktree' }
    return $head
}

Push-Location (Join-Path $PSScriptRoot '..')
try {
    $head = Assert-FrozenTree
    $output = 'runs/wave24/evaluation-heldout'
    git check-ignore --quiet -- $output
    if ($LASTEXITCODE -ne 0) { throw 'The evaluation directory must be ignored' }
    $trackedRuns = git ls-files -- runs
    if ($LASTEXITCODE -ne 0 -or $trackedRuns) { throw 'Run artifacts must be untracked' }
    $options = @('PATH=' + $LinuxPath, 'PYTHONDONTWRITEBYTECODE=1', 'PYTHONPATH=./src')
    if ($CpuCache) { $options += "MLX_CPU_CACHE_DIR=$CpuCache" }
    if ($CpuTemp) { $options += "TMPDIR=$CpuTemp" }
    wsl -d Ubuntu --exec env @options $CpuPython -c 'import mlx.core'
    if ($LASTEXITCODE -ne 0) { throw 'WSL CPU Python preflight failed' }
    $head = Assert-FrozenTree
    New-Item -ItemType Directory -Path $output -ErrorAction Stop | Out-Null
    @{ head = $head; clean = $true } | ConvertTo-Json | Set-Content -LiteralPath "$output/preflight.json" -Encoding ascii
    $code = 1
    try {
        # Merge Python stdout and stderr inside WSL without interpreting progress as PowerShell errors.
        wsl -d Ubuntu --exec bash -c 'exec env "$@" >runs/wave24/evaluation-heldout/console.log 2>&1' _ @options `
            $CpuPython scripts/run_distraction_r10_factored.py --split heldout --freeze $Freeze --output $output --workers $Workers
        $code = $LASTEXITCODE
    } finally {
        $head = Assert-FrozenTree
        @{ head = $head; clean = $true; exit_code = $code } | ConvertTo-Json | `
            Set-Content -LiteralPath "$output/postflight.json" -Encoding ascii
    }
    if ($code -ne 0) { throw "Held-out worker exited with code $code" }
} finally {
    Pop-Location
}
