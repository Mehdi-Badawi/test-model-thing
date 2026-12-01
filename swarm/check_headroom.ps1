param(
    [double]$MinFreeGB = 1.8,
    [double]$WarnFreeGB = 2.8,
    [int]$ActiveWorkers = 0,
    [int]$MaxWorkers = 3
)

$os = Get-CimInstance Win32_OperatingSystem
$totalGB = [math]::Round($os.TotalVisibleMemorySize / 1MB, 2)
$freeGB = [math]::Round($os.FreePhysicalMemory / 1MB, 2)
$usedPct = [math]::Round((($totalGB - $freeGB) / $totalGB) * 100, 1)

Write-Output ("HostRAM: total={0:N2}GB free={1:N2}GB used={2:N1}% active_workers={3}/{4}" -f $totalGB, $freeGB, $usedPct, $ActiveWorkers, $MaxWorkers)

if ($ActiveWorkers -ge $MaxWorkers) {
    Write-Output "GATE: DEFER (active_workers >= $MaxWorkers)"
    exit 2
}

if ($freeGB -lt $MinFreeGB) {
    Write-Output "GATE: DEFER (free RAM ${freeGB}GB < ${MinFreeGB}GB)"
    exit 1
}

if ($freeGB -lt $WarnFreeGB) {
    Write-Output "GATE: CAUTION (free RAM ${freeGB}GB < ${WarnFreeGB}GB; prefer <= 2 workers or lighter models)"
    exit 0
}

Write-Output "GATE: OK"
exit 0
