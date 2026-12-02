$ErrorActionPreference = 'Stop'
$boardPath = 'C:\Users\15126\test-model-thing-ops\swarm\SWARM-BOARD.jsonl'
$utf8NoBom = [System.Text.UTF8Encoding]::new($false)
$lines = [System.IO.File]::ReadAllLines($boardPath, $utf8NoBom)
Add-Type -AssemblyName System.Web.Extensions
$ser = [System.Web.Script.Serialization.JavaScriptSerializer]::new()

$updates = @{
  'R-W24-RESCUE-GROK-UNIFIED-CL-SUITE-V4' = @{
    status = 'completed'
    target_commit = '35d5500a1a29f6e33a1a25a5ff51796f57442481'
    pytest = '269 passed in 294.04s (0:04:54) Host R WSL1 CPU'
    verdict = 'remediated (269 passed in 294.04s) -> re-audit active'
    notes = 'Pushed 35d5500 to origin/feat/integrated-cl-suite-v4-selective-lwf (+69/-10 docs & env-parameterized launcher only, 0B src/ test/ diff vs freeze 61527b1, 0 PS parser errors, 269 passed in 294.04s Host R WSL1 CPU) -> final Claude re-audit R-REAUDIT-CLAUDE-UNIFIED-CL-SUITE-V4 active'
    updated_at = '2026-12-02T01:12:00Z'
  }
  'R-W21-CODEX-UNIFIED-CL-SUITE-V4' = @{
    target_commit = '35d5500a1a29f6e33a1a25a5ff51796f57442481'
    verdict = 'remediated 35d5500 -> final re-audit active'
    updated_at = '2026-12-02T01:12:00Z'
  }
  'R-W24-RESCUE-HYDROGEN-R10-STABILITY-DOCS' = @{
    status = 'completed'
    target_commit = '90ea6860bfe7f331d23a390d8201e77591095abe'
    pytest = '120 passed in 677.12s (0:11:17) Host R WSL1 CPU'
    verdict = 'remediated (120 passed in 677.12s) -> re-audit active'
    notes = 'Pushed 90ea686 to origin/feat/jack-r10-stability-multitoken (docs-only +12/-8, 84 table lines & 97 SHA-256 unchanged, 0B src/ test/ diff vs freeze 86e04a3, 120 passed in 677.12s Host R WSL1 CPU) -> final Claude re-audit R-REAUDIT-CLAUDE-R10-STABILITY-MULTITOKEN active'
    updated_at = '2026-12-02T01:12:00Z'
  }
  'R-W21-CODEX-R10-STABILITY-MULTITOKEN' = @{
    target_commit = '90ea6860bfe7f331d23a390d8201e77591095abe'
    verdict = 'remediated 90ea686 -> final re-audit active'
    updated_at = '2026-12-02T01:12:00Z'
  }
  'VPS-W24-RESCUE-CLAUDE-I15-KG-PPR' = @{
    status = 'completed'
    target_commit = 'dfbdb783d556498dbd071c731dc7cf97cc0356bd'
    freeze_commit = '29b35a0fa0f8f22ef24d0a32a30e8273da502f02'
    pytest = '123 passed in 4.41s VPS CPU'
    verdict = 'completed local-only (123 passed; TMT0 PPR gated 4 Holm wins; GDN failed)'
    notes = 'Committed dfbdb783 over freeze 29b35a0f (0B src/ test/ diff, 123 passed in 4.41s VPS CPU; held-out 6501..6545: TMT0 kg_ppr_gated 0.775/0.775/0.738 4 Holm wins vs weight_only 0.200/0.050/0.000 & flat_rag 0.775/0.050/0.350, 2-hop non-sig; GDN failed 0.300/0.175/0.212 +3.96 nats worse after Holm); local-only on VPS awaiting push credentials & cross-family audit'
    updated_at = '2026-12-02T01:12:00Z'
  }
}

$seenTargets = [System.Collections.Generic.HashSet[string]]::new()
$out = [System.Collections.Generic.List[string]]::new()
foreach ($l in $lines) {
  $obj = $ser.DeserializeObject($l)
  $id = [string]$obj['id']
  if ($updates.ContainsKey($id)) {
    $null = $seenTargets.Add($id)
    foreach ($kv in $updates[$id].GetEnumerator()) {
      $obj[$kv.Key] = $kv.Value
    }
  }
  $out.Add($ser.Serialize($obj))
}

$missing = @($updates.Keys | Where-Object { -not $seenTargets.Contains($_) })
if ($missing.Count -gt 0) {
  throw ("Missing target IDs: " + ($missing -join ', '))
}

$newRows = @(
  [ordered]@{
    id = 'R-REAUDIT-CLAUDE-UNIFIED-CL-SUITE-V4'
    wave = 24
    host = 'R'
    environmentId = 'b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7'
    projectId = 'mcp:cc82f554-d95b-4219-80af-a4d340f520d4'
    provider = 'claudeAgent'
    model = 'claude-sonnet-5-5'
    effort = 'medium'
    runtimeMode = 'full-access'
    kind = 'audit'
    status = 'running'
    verdict = 'pending'
    target_branch = 'feat/integrated-cl-suite-v4-selective-lwf'
    target_commit = '35d5500a1a29f6e33a1a25a5ff51796f57442481'
    freeze_commit = '61527b1a0fbdc6e1ba543683ee470064c9f56e4e'
    threadId = 'mcp:launch:46f9157039f1f617c9c3034c096d0ec46515ca7dd102ba6e06f9f680c4b6dace'
    link = '[R-REAUDIT-CLAUDE-UNIFIED-CL-SUITE-V4: Final Read-Only Re-Audit of Remediation 35d5500 (Freeze 61527b1)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:46f9157039f1f617c9c3034c096d0ec46515ca7dd102ba6e06f9f680c4b6dace)'
    updated_at = '2026-12-02T01:15:51Z'
    notes = 'Final read-only Host R CPU re-audit of docs & launcher remediation 35d5500 preserving freeze 61527b1'
  },
  [ordered]@{
    id = 'R-REAUDIT-CLAUDE-R10-STABILITY-MULTITOKEN'
    wave = 24
    host = 'R'
    environmentId = 'b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7'
    projectId = 'mcp:cc82f554-d95b-4219-80af-a4d340f520d4'
    provider = 'claudeAgent'
    model = 'claude-sonnet-5-5'
    effort = 'medium'
    runtimeMode = 'full-access'
    kind = 'audit'
    status = 'running'
    verdict = 'pending'
    target_branch = 'feat/jack-r10-stability-multitoken'
    target_commit = '90ea6860bfe7f331d23a390d8201e77591095abe'
    freeze_commit = '86e04a3f6764be1b6d11a44871539fb586f7921f'
    threadId = 'mcp:launch:4c14f5788b26d50370fbcbf7bb87ccc98a98c0c7a48a34b13cb29aaf07732e31'
    link = '[R-REAUDIT-CLAUDE-R10-STABILITY-MULTITOKEN: Final Read-Only Re-Audit of Docs Remediation 90ea686 (Freeze 86e04a3)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:4c14f5788b26d50370fbcbf7bb87ccc98a98c0c7a48a34b13cb29aaf07732e31)'
    updated_at = '2026-12-02T01:15:53Z'
    notes = 'Final read-only Host R CPU re-audit of docs-only remediation 90ea686 preserving freeze 86e04a3'
  }
)

foreach ($nr in $newRows) {
  $out.Add($ser.Serialize($nr))
}

[System.IO.File]::WriteAllLines($boardPath, $out, $utf8NoBom)
Write-Output ("UPDATED_BOARD ROWS=" + $out.Count)
