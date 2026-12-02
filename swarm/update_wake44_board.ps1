$ErrorActionPreference = 'Stop'
$boardPath = 'C:\Users\15126\test-model-thing-ops\swarm\SWARM-BOARD.jsonl'
$utf8NoBom = [System.Text.UTF8Encoding]::new($false)
$lines = [System.IO.File]::ReadAllLines($boardPath, $utf8NoBom)
Add-Type -AssemblyName System.Web.Extensions
$ser = [System.Web.Script.Serialization.JavaScriptSerializer]::new()

$updates = @{
  'R-AUDIT-GROK-BPE-REV-AWARE-R8' = @{
    status = 'completed'
    verdict = 'APPROVED (0/0/0/0; PR Draft #95)'
    pytest = '152 passed in 652.46s (0:10:52) Host R WSL1 CPU'
    pr_draft = 'swarm/pr-drafts/95-jack-bpe-rev-aware-r8-control.md'
    notes = 'Cross-family Grok 4.7 audit APPROVED (0 Crit/High/Med/Low): 152 passed in 652.46s (0:10:52), HEAD 83d78608, 0B src/ test/ diff vs freeze d0d4a6a1, 0 .local ancestors, 9/9 frozen LF SHA-256 digests matched, Student-t df=4 & 162-test Holm family verified -> PR Draft #95'
    updated_at = '2026-12-02T02:25:33Z'
  }
  'R-W24-RESCUE-CLAUDE-BPE-REV-AWARE-R8' = @{
    verdict = 'APPROVED (0/0/0/0; PR Draft #95)'
    pr_draft = 'swarm/pr-drafts/95-jack-bpe-rev-aware-r8-control.md'
    updated_at = '2026-12-02T02:25:33Z'
  }
  'R-AUDIT-HYDROGEN-ADAPTER-OOD-V2' = @{
    status = 'running'
    notes = 'Revived (ordinal:2) to run verbatim Host R WSL1 CPU pytest synchronously to completion after Antigravity ACP background-wait stop (git/SHA-256/PII checks finished)'
    updated_at = '2026-12-02T02:45:00Z'
  }
  'R-W25-NEON-I48-HYBRID-RECALL-HEADROOM' = @{
    status = 'running'
    notes = 'Revived (ordinal:2) for synchronous execution after implementing CausalSWABlock, src/tmt/runtime/i48_benchmark.py, and test/model/test_hybrid_swa.py before Antigravity ACP background-wait stop'
    updated_at = '2026-12-02T02:45:00Z'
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
    id = 'R-W25-GROK-I15-KG-PPR-GDN-2HOP'
    wave = 25
    host = 'R'
    environmentId = 'b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7'
    projectId = 'mcp:cc82f554-d95b-4219-80af-a4d340f520d4'
    provider = 'cursor'
    model = 'grok-4.7'
    effort = 'high'
    runtimeMode = 'full-access'
    kind = 'experiment'
    status = 'running'
    verdict = 'pending'
    discussion = 'I#15'
    target_branch = 'feat/kg-ppr-gdn-2hop-i15'
    baseRef = 'origin/feat/gdn-cms-block'
    threadId = 'mcp:launch:02aabd9cc965dbb6a1a1b55471be465c9b093345d283c3f532dee3ed38395bd8'
    link = '[R-W25-GROK-I15-KG-PPR-GDN-2HOP: Partner I#15 LayerNorm-Scaled Gated KG-PPR Reinjection Fixing GDN Failure & 2-Hop Multi-Hop Recall](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:02aabd9cc965dbb6a1a1b55471be465c9b093345d283c3f532dee3ed38395bd8)'
    updated_at = '2026-12-02T02:44:00Z'
    notes = 'Wave 25 LayerNorm-scaled zero-init residual-gated KG-PPR reinjection fixing GDN failure & tunable 2-hop multi-hop recall across TMT0 and GDN on seeds 7501..7545'
  }
)

foreach ($nr in $newRows) {
  $out.Add($ser.Serialize($nr))
}

[System.IO.File]::WriteAllLines($boardPath, $out, $utf8NoBom)
Write-Output ("UPDATED_BOARD ROWS=" + $out.Count)
