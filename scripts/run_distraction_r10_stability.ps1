param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet('--freeze')][string]$FreezeFlag,
    [Parameter(Mandatory = $true, Position = 1)]
    [ValidatePattern('^[0-9a-f]{40}$')][string]$Freeze,
    [ValidateSet('dev', 'heldout')][string]$Split = 'heldout',
    [ValidateRange(1, 12)][int]$Workers = 6,
    [string]$CpuLauncher,
    [switch]$DevComparators
)

$ErrorActionPreference = 'Stop'

function Assert-FrozenTree {
    $head = git rev-parse HEAD
    if ($LASTEXITCODE -ne 0 -or $head -cne $Freeze) {
        throw 'HEAD must equal --freeze'
    }
    $changes = git status --porcelain=v1 --untracked-files=all
    if ($LASTEXITCODE -ne 0 -or $changes) {
        throw 'The freeze requires a clean worktree and index'
    }
}

if ($DevComparators -and $Split -ne 'dev') {
    throw 'Precomputed comparators are allowed only for dev'
}

Push-Location (Join-Path $PSScriptRoot '..')
try {
    Assert-FrozenTree
    $output = "runs/wave21/evaluation-$Split"
    git check-ignore --quiet -- $output
    if ($LASTEXITCODE -ne 0) { throw 'The evaluation directory must be ignored' }
    New-Item -ItemType Directory -Path $output -ErrorAction Stop | Out-Null
    $receipt = [ordered]@{ freeze = $Freeze; split = $Split; clean_before = $true; clean_after = $false }
    $options = @(
        'scripts/run_distraction_r10_stability.py', '--split', $Split, '--freeze', $Freeze,
        '--output', $output, '--workers', $Workers
    )
    if ($DevComparators) { $options += @('--dev-comparators', 'runs/wave21/dev') }
    $score = 1
    try {
        Assert-FrozenTree
        if ($CpuLauncher) {
            wsl --exec bash $CpuLauncher @options
        } else {
            wsl --exec env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src python3 @options
        }
        $score = $LASTEXITCODE
    } finally {
        Assert-FrozenTree
        $receipt.clean_after = $true
        $receipt.exit_code = $score
        $receipt | ConvertTo-Json | Set-Content -LiteralPath "$output/freeze-receipt.json" -Encoding ascii
    }
    if ($score -ne 0) { throw "Evaluation exited with code $score" }
} finally {
    Pop-Location
}
