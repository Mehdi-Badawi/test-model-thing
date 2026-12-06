param(
    [double]$MinFreeGB = 1.8,
    [double]$WarnFreeGB = 2.8,
    [int]$ActiveWorkers = 0,
    [int]$MaxWorkers = 3,
    [double]$MaxCpuPct = 80.0,
    [double]$WarnCpuPct = 65.0,
    [double]$MaxRunQPerCore = 1.5,
    [int]$CpuSamples = 3
)

$os = Get-CimInstance Win32_OperatingSystem
$totalGB = [math]::Round($os.TotalVisibleMemorySize / 1MB, 2)
$freeGB = [math]::Round($os.FreePhysicalMemory / 1MB, 2)
$usedPct = [math]::Round((($totalGB - $freeGB) / $totalGB) * 100, 1)

$logicalCores = [int]((Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfLogicalProcessors -Sum).Sum)
if ($logicalCores -le 0) {
    $logicalCores = [Environment]::ProcessorCount
}

$rawSamples = & typeperf "\Processor(_Total)\% Processor Time" "\System\Processor Queue Length" "\Memory\Available MBytes" -sc $CpuSamples 2>$null
$cpuVals = New-Object System.Collections.Generic.List[double]
$runQVals = New-Object System.Collections.Generic.List[double]
$availGiBVals = New-Object System.Collections.Generic.List[double]
$inv = [System.Globalization.CultureInfo]::InvariantCulture
$numStyle = [System.Globalization.NumberStyles]::Float

foreach ($line in $rawSamples) {
    if ($line -match '^"\d{2}/\d{2}/\d{4}') {
        $row = $line | ConvertFrom-Csv -Header 'ts', 'cpu', 'runq', 'avail_mib'
        $c = 0.0; $q = 0.0; $m = 0.0
        if ([double]::TryParse($row.cpu, $numStyle, $inv, [ref]$c) -and
            [double]::TryParse($row.runq, $numStyle, $inv, [ref]$q) -and
            [double]::TryParse($row.avail_mib, $numStyle, $inv, [ref]$m)) {
            $cpuVals.Add($c)
            $runQVals.Add($q)
            $availGiBVals.Add($m / 1024.0)
        }
    }
}

Write-Output ("HostRAM: total={0:N2}GB free={1:N2}GB used={2:N1}% active_workers={3}/{4}" -f $totalGB, $freeGB, $usedPct, $ActiveWorkers, $MaxWorkers)

if ($cpuVals.Count -lt $CpuSamples) {
    Write-Output "GATE: DEFER (unmeasured sustained CPU/load)"
    exit 3
}

$avgCpu = [math]::Round(($cpuVals | Measure-Object -Average).Average, 1)
$maxCpu = [math]::Round(($cpuVals | Measure-Object -Maximum).Maximum, 1)
$avgRunQ = [math]::Round(($runQVals | Measure-Object -Average).Average, 1)
$minAvailGiB = [math]::Round(($availGiBVals | Measure-Object -Minimum).Minimum, 2)
$avgAvailGiB = [math]::Round(($availGiBVals | Measure-Object -Average).Average, 2)

Write-Output ("HostCPU: cores={0} avg={1:N1}% max={2:N1}% runq_avg={3:N1} avail_min={4:N2}GiB avail_avg={5:N2}GiB" -f $logicalCores, $avgCpu, $maxCpu, $avgRunQ, $minAvailGiB, $avgAvailGiB)

if ($ActiveWorkers -ge $MaxWorkers) {
    Write-Output "GATE: DEFER (active_workers >= $MaxWorkers)"
    exit 2
}

$maxRunQ = [math]::Round($MaxRunQPerCore * $logicalCores, 1)
$deferReasons = New-Object System.Collections.Generic.List[string]
if ($avgCpu -ge $MaxCpuPct) { $deferReasons.Add("cpu_avg ${avgCpu}% >= ${MaxCpuPct}%") }
if ($avgRunQ -ge $maxRunQ) { $deferReasons.Add("runq_avg ${avgRunQ} >= ${maxRunQ}") }
if ($minAvailGiB -lt $MinFreeGB) { $deferReasons.Add("avail_min ${minAvailGiB}GiB < ${MinFreeGB}GB") }
if ($freeGB -lt $MinFreeGB) { $deferReasons.Add("free RAM ${freeGB}GB < ${MinFreeGB}GB") }

if ($deferReasons.Count -gt 0) {
    Write-Output ("GATE: DEFER (" + ($deferReasons -join '; ') + ")")
    exit 1
}

$cautionReasons = New-Object System.Collections.Generic.List[string]
if ($avgCpu -ge $WarnCpuPct) { $cautionReasons.Add("cpu_avg ${avgCpu}% >= ${WarnCpuPct}%") }
if ($minAvailGiB -lt $WarnFreeGB) { $cautionReasons.Add("avail_min ${minAvailGiB}GiB < ${WarnFreeGB}GB") }
if ($freeGB -lt $WarnFreeGB) { $cautionReasons.Add("free RAM ${freeGB}GB < ${WarnFreeGB}GB") }

if ($cautionReasons.Count -gt 0) {
    Write-Output ("GATE: CAUTION (" + ($cautionReasons -join '; ') + "; prefer <= 2 workers or lighter models)")
    exit 0
}

Write-Output "GATE: OK"
exit 0
