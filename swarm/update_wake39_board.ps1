$ErrorActionPreference = 'Stop'
$boardPath = 'C:\Users\15126\test-model-thing-ops\swarm\SWARM-BOARD.jsonl'
$utf8NoBom = [System.Text.UTF8Encoding]::new($false)
$lines = [System.IO.File]::ReadAllLines($boardPath, $utf8NoBom)
Add-Type -AssemblyName System.Web.Extensions
$ser = [System.Web.Script.Serialization.JavaScriptSerializer]::new()

$updates = @{
  'R-REAUDIT-CLAUDE-MLX-MAXSIM-PROSE-ROUTER' = @{
    status = 'completed'
    verdict = 'APPROVED (0/0/0/0; PR Draft #86)'
    notes = 'Final Claude re-audit APPROVED (0 Crit/High/Med/Low; M1-M3 & L1-L4 closed): 290 passed, 24 skipped in 342.32s Host R WSL1 CPU, 0B src/ diff vs a97cfc4, 12/12 SHA-256 intact -> PR Draft #86'
    updated_at = '2026-12-02T00:23:45Z'
  }
  'MAC-W21-CODEX-MLX-MAXSIM-PROSE-ROUTER' = @{
    verdict = 'APPROVED (0/0/0/0; PR Draft #86)'
    target_commit = '799c823ef884863cbc3d89dfc31dd4c34b4aaa0f'
    updated_at = '2026-12-02T00:23:45Z'
  }
  'VPS-AUDIT-CLAUDE-DIFFUSION-BLOCKS-D51' = @{
    status = 'completed'
    verdict = 'APPROVED (0/0/0/1; PR Draft #87)'
    notes = 'Claude PASS (ACCEPT): 0/0/0/1 doc Low, 287 passed in 195.00s VPS CPU, 240 rows & 60 Holm contrasts recomputed <=1.3e-14, 69540 params, 0 cross-stage grad, 8/8 SHA-256 matched -> PR Draft #87'
    updated_at = '2026-12-02T00:19:58Z'
  }
  'VPS-W23-CODEX-DIFFUSION-BLOCKS-NON-TRANSFORMER' = @{
    verdict = 'APPROVED (0/0/0/1; PR Draft #87)'
    updated_at = '2026-12-02T00:19:58Z'
  }
  'VPS-AUDIT-CLAUDE-RECURRENCE-STARVATION-D49' = @{
    status = 'completed'
    verdict = 'APPROVED (0/0/0/2; PR Draft #88)'
    notes = 'Claude PASS: 0/0/0/2 doc wording Low, 287 passed in 185.71s VPS CPU, 105 rows (21x5 seeds 1056..1100), 17948 params, M-reset isolation & CIs recomputed, near-chance v1 superseded by Wave 24 -> PR Draft #88'
    updated_at = '2026-12-02T00:19:45Z'
  }
  'VPS-W23-CODEX-RECURRENCE-STARVATION-SMT-CMS' = @{
    verdict = 'APPROVED (0/0/0/2; PR Draft #88)'
    updated_at = '2026-12-02T00:19:45Z'
  }
  'R-AUDIT-CLAUDE-ADAPTER-OOD-NEAR-COLLISION' = @{
    status = 'completed'
    verdict = 'PASS WITH CONDITIONS (0/0/1/3; PR Draft #89)'
    notes = 'Claude PASS WITH CONDITIONS: 0 Crit/High, 1 Med (5 inherited .local ancestors require owner squash pre-upstream), 3 doc Low; 304 passed, 19 skipped in 294.91s; 5376/5376 exact 0.0 detach -> PR Draft #89'
    updated_at = '2026-12-02T00:23:49Z'
  }
  'R-W22-CODEX-ADAPTER-OOD-NEAR-COLLISION' = @{
    verdict = 'PASS WITH CONDITIONS (0/0/1/3; PR Draft #89)'
    updated_at = '2026-12-02T00:23:49Z'
  }
  'R-AUDIT-CLAUDE-BPE-PROSE-GENERAL-CONFLICT' = @{
    status = 'completed'
    verdict = 'PASS (0/0/1/3; M1 docs remediation active)'
    notes = 'Claude PASS: 0 Crit/High, 1 Med wording (R11 gain combines sidecar metadata+rule vs unseen R8), 3 Low; 141 passed in 294.89s; 6/6 SHA-256 & CIs exact -> docs fix R-W24-FIX-BPE-PROSE-GENERAL-CONFLICT active'
    updated_at = '2026-12-02T00:23:01Z'
  }
  'R-W22-CODEX-BPE-PROSE-GENERAL-CONFLICT' = @{
    verdict = 'PASS (0/0/1/3; M1 docs remediation active)'
    updated_at = '2026-12-02T00:23:01Z'
  }
  'R-AUDIT-CLAUDE-R10-STABILITY-MULTITOKEN' = @{
    status = 'completed'
    verdict = 'PASS WITH FINDINGS (0/0/2/3; M1-M2 docs remediation active)'
    notes = 'Claude PASS WITH FINDINGS: 0 Crit/High, 2 Med (M1 cadence-gate specificity, M2 bundled 0.60x LR without held-out single-factor ablation), 3 Low; 120 passed in 285.72s; 97/97 SHA-256 exact -> docs fix active'
    updated_at = '2026-12-02T00:22:38Z'
  }
  'R-W21-CODEX-R10-STABILITY-MULTITOKEN' = @{
    verdict = 'PASS WITH FINDINGS (0/0/2/3; M1-M2 docs remediation active)'
    updated_at = '2026-12-02T00:22:38Z'
  }
  'R-W23-FIX-MLX-STRONG-T0-TEMPORAL-WIKI' = @{
    status = 'completed'
    target_commit = '229a530fec1e6441a7848c0d08ebb766e0832324'
    verdict = 'remediated (294 passed in 165.76s) -> re-audit active'
    notes = 'Pushed 229a530 to origin/feat/mlx-metal-strong-t0-temporal-wiki: closed M1 off-Metal marker test & L1-L3, 294 passed in 165.76s (0:02:45), 0B src/ diff vs 32467c1 -> re-audit active'
    updated_at = '2026-12-02T00:20:17Z'
  }
  'MAC-W20-CODEX-MLX-STRONG-T0-TEMPORAL-WIKI' = @{
    target_commit = '229a530fec1e6441a7848c0d08ebb766e0832324'
    verdict = 'remediated (294 passed) -> re-audit active'
    updated_at = '2026-12-02T00:20:17Z'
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
    id = 'R-REAUDIT-CLAUDE-MLX-STRONG-T0-TEMPORAL-WIKI'
    wave = 23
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
    target_branch = 'feat/mlx-metal-strong-t0-temporal-wiki'
    target_commit = '229a530fec1e6441a7848c0d08ebb766e0832324'
    freeze_commit = '32467c134ae984dc53c2a80e52b6a272a4c4a303'
    threadId = 'mcp:launch:3dd1394e72f7146c1e90fabc797566180c6cceb008c61293e4bc4ec1286ee1f8'
    link = '[R-REAUDIT-CLAUDE-MLX-STRONG-T0-TEMPORAL-WIKI: Final Read-Only Re-Audit of Remediation 229a530 (src/ Freeze 32467c1)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:3dd1394e72f7146c1e90fabc797566180c6cceb008c61293e4bc4ec1286ee1f8)'
    updated_at = '2026-12-02T00:30:00Z'
    notes = 'Final read-only Host R CPU re-audit of 229a530 preserving src/ freeze 32467c1'
  },
  [ordered]@{
    id = 'R-W24-FIX-BPE-PROSE-GENERAL-CONFLICT'
    wave = 24
    host = 'R'
    environmentId = 'b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7'
    projectId = 'mcp:cc82f554-d95b-4219-80af-a4d340f520d4'
    provider = 'codex'
    model = 'gpt-6.2-sol'
    effort = 'high'
    runtimeMode = 'full-access'
    kind = 'remediation'
    status = 'running'
    verdict = 'pending'
    target_branch = 'feat/jack-bpe-prose-general-conflict'
    target_commit = '6db8108d0136267db7bafbd0c82a18f85b38fecb'
    freeze_commit = '57dd06b8134244d00d1d5f2a39918101dbfb917b'
    threadId = 'mcp:launch:dcf2f146de866be2a8797261113dbad3aef8992e23600c5e8e4776e1615a8c6f'
    link = '[R-W24-FIX-BPE-PROSE-GENERAL-CONFLICT: Docs-Only Remediation of Claude M1 & L1-L3 Preserving Freeze 57dd06b](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:dcf2f146de866be2a8797261113dbad3aef8992e23600c5e8e4776e1615a8c6f)'
    updated_at = '2026-12-02T00:30:00Z'
    notes = 'Docs-only remediation of M1 & L1-L3 preserving freeze 57dd06b (ultrafast)'
  },
  [ordered]@{
    id = 'R-W24-FIX-R10-STABILITY-MULTITOKEN'
    wave = 24
    host = 'R'
    environmentId = 'b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7'
    projectId = 'mcp:cc82f554-d95b-4219-80af-a4d340f520d4'
    provider = 'codex'
    model = 'gpt-6.2-sol'
    effort = 'high'
    runtimeMode = 'full-access'
    kind = 'remediation'
    status = 'running'
    verdict = 'pending'
    target_branch = 'feat/jack-r10-stability-multitoken'
    target_commit = 'f89cffb3df6e94aad237541c824322a8c8a5f6c3'
    freeze_commit = '86e04a3f6764be1b6d11a44871539fb586f7921f'
    threadId = 'mcp:launch:430f5a19c70365361629866086f098b7474e85b02b2439a48cdd3c75bffb8d27'
    link = '[R-W24-FIX-R10-STABILITY-MULTITOKEN: Docs-Only Remediation of Claude M1-M2 & L1-L3 Preserving Freeze 86e04a3](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:430f5a19c70365361629866086f098b7474e85b02b2439a48cdd3c75bffb8d27)'
    updated_at = '2026-12-02T00:30:00Z'
    notes = 'Docs-only remediation of M1-M2 & L1-L3 preserving freeze 86e04a3 (ultrafast)'
  },
  [ordered]@{
    id = 'R-W24-CODEX-R10-FACTORED-ABLATION-CADENCE'
    wave = 24
    host = 'R'
    environmentId = 'b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7'
    projectId = 'mcp:cc82f554-d95b-4219-80af-a4d340f520d4'
    provider = 'codex'
    model = 'gpt-6.2-sol'
    effort = 'high'
    runtimeMode = 'full-access'
    kind = 'experiment'
    status = 'running'
    verdict = 'pending'
    target_branch = 'feat/jack-r10-factored-ablation-cadence'
    target_commit = 'pending'
    freeze_commit = 'pending'
    threadId = 'mcp:launch:5d677b085c42125bda40c50c3bc7f42202c69b84df97af8641468c2a5ae5ef74'
    link = '[R-W24-CODEX-R10-FACTORED-ABLATION-CADENCE: Wave 24 Single-Factor R10-Stable Ablation & Cadence-Matched Chatter Control](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:5d677b085c42125bda40c50c3bc7f42202c69b84df97af8641468c2a5ae5ef74)'
    updated_at = '2026-12-02T00:30:00Z'
    notes = 'Single-factor 0.60x LR vs cadence-gate ablation & cadence-matched chatter stress on (6101..6145) (ultrafast)'
  },
  [ordered]@{
    id = 'R-W24-CODEX-BPE-REV-AWARE-R8-CONTROL'
    wave = 24
    host = 'R'
    environmentId = 'b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7'
    projectId = 'mcp:cc82f554-d95b-4219-80af-a4d340f520d4'
    provider = 'codex'
    model = 'gpt-6.2-sol'
    effort = 'high'
    runtimeMode = 'full-access'
    kind = 'experiment'
    status = 'running'
    verdict = 'pending'
    target_branch = 'feat/jack-bpe-rev-aware-r8-control'
    target_commit = 'pending'
    freeze_commit = 'pending'
    threadId = 'mcp:launch:f448aa86bc978908888b147756209a26bf9ba86d4cb1f45474ff15c856b3a734'
    link = '[R-W24-CODEX-BPE-REV-AWARE-R8-CONTROL: Wave 24 Revision-Aware R8-Conflict Control & Noisy/Unsigned Metadata Stress Test](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:f448aa86bc978908888b147756209a26bf9ba86d4cb1f45474ff15c856b3a734)'
    updated_at = '2026-12-02T00:30:00Z'
    notes = 'Revision-aware R8-Conflict control + 20% unsigned / 1% false-high rev stress on (6201..6245) (ultrafast)'
  },
  [ordered]@{
    id = 'VPS-W24-CODEX-D51-DIFFUSION-HIGH-POWER-N12'
    wave = 24
    host = 'VPS'
    environmentId = 'f0a6662e-c1c4-40e0-a011-9cfe95483785'
    projectId = 'mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5'
    provider = 'codex'
    model = 'gpt-6.2-sol'
    effort = 'high'
    runtimeMode = 'full-access'
    kind = 'experiment'
    status = 'running'
    verdict = 'pending'
    target_branch = 'feat/diffusion-blocks-high-power-d51'
    target_commit = 'pending'
    freeze_commit = 'pending'
    threadId = 'mcp:launch:000363dcdc7abe23658690f2b2d9654675805d4f83e4d9b8262300e4ad04fae3'
    link = '[VPS-W24-CODEX-D51-DIFFUSION-HIGH-POWER-N12: Wave 24 Partner D#51 Higher-Power (n=10) DiffusionBlocks & Async 2-Peer Sync](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:000363dcdc7abe23658690f2b2d9654675805d4f83e4d9b8262300e4ad04fae3)'
    updated_at = '2026-12-02T00:30:00Z'
    notes = 'Partner D#51 n=10 high-power (6301..6400) DiffusionBlocks + H=16/32/64 2-peer DiLoCo sync cadence (ultrafast)'
  },
  [ordered]@{
    id = 'VPS-W24-CODEX-KG-MEMORY-ROUTING-I15'
    wave = 24
    host = 'VPS'
    environmentId = 'f0a6662e-c1c4-40e0-a011-9cfe95483785'
    projectId = 'mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5'
    provider = 'codex'
    model = 'gpt-6.2-sol'
    effort = 'high'
    runtimeMode = 'full-access'
    kind = 'experiment'
    status = 'running'
    verdict = 'pending'
    target_branch = 'feat/kg-ppr-memory-routing-i15'
    target_commit = 'pending'
    freeze_commit = 'pending'
    threadId = 'mcp:launch:7b89a73bd3eee560f6e5c00145e86304d089ecb9a32dfac57178d87fd9e455b5'
    link = '[VPS-W24-CODEX-KG-MEMORY-ROUTING-I15: Wave 24 Partner I#15 Deep Personalized-PageRank KG Injection vs Naive Addition & Flat RAG](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:7b89a73bd3eee560f6e5c00145e86304d089ecb9a32dfac57178d87fd9e455b5)'
    updated_at = '2026-12-02T00:30:00Z'
    notes = 'Partner I#15 deep hidden-state PPR-KG confidence-gated injection vs weight_only/flat_rag/naive_add on (6501..6545) (ultrafast)'
  }
)

foreach ($nr in $newRows) {
  $out.Add($ser.Serialize($nr))
}

[System.IO.File]::WriteAllLines($boardPath, $out, $utf8NoBom)
Write-Output ("UPDATED_BOARD ROWS=" + $out.Count)
