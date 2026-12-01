$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Web.Extensions
$ser = New-Object System.Web.Script.Serialization.JavaScriptSerializer
$ser.MaxJsonLength = 67108864

$boardPath = 'C:\Users\15126\test-model-thing-ops\swarm\SWARM-BOARD.jsonl'
$rawLines = [IO.File]::ReadAllLines($boardPath, [System.Text.UTF8Encoding]::new($false))

$now = '2026-12-01T23:56:00Z'
$matched = @{}
$seen = @{}
$outRows = New-Object System.Collections.Generic.List[object]

foreach ($line in $rawLines) {
  if ([string]::IsNullOrWhiteSpace($line)) { throw 'Unexpected blank line in SWARM-BOARD.jsonl' }
  $o = $ser.DeserializeObject($line)
  $id = [string]$o['id']
  if ($seen.ContainsKey($id)) { throw "Duplicate id before update: $id" }
  $seen[$id] = $true

  switch ($id) {
    'VPS-AUDIT-CLAUDE-TEMPORAL-WIKI-PERMUTED-BPB' {
      $matched[$id] = ($matched[$id] + 1)
      $o['status'] = 'completed'
      $o['verdict'] = 'APPROVED WITH RESERVATIONS'
      $o['pytest'] = '146 passed, 0 failed, 0 skipped in 226.87s (0:03:46) (VPS CPU)'
      $o['updated_at'] = $now
      $o['notes'] = 'APPROVED WITH RESERVATIONS on local 2008cfc0 (freeze 5057e4bd): 0 Crit/High/Med, 3 non-blocking doc-level Low (rank-#1 counts & verification calc artifacts, unpaired directional +7.5 pp framing); all 10 SHA-256 digests & all held-out/dev tables verified on disk; 146 passed in 226.87s -> PR Draft #82'
    }
    'VPS-W20-CODEX-TEMPORAL-WIKI-PERMUTED-BPB' {
      $matched[$id] = ($matched[$id] + 1)
      $o['verdict'] = 'APPROVED WITH RESERVATIONS'
      $o['pr_draft'] = 'swarm/pr-drafts/82-temporal-wiki-permuted-bpb.md'
      $o['updated_at'] = $now
      $o['notes'] = 'APPROVED WITH RESERVATIONS via VPS-AUDIT-CLAUDE-TEMPORAL-WIKI-PERMUTED-BPB -> PR Draft #82 (146 passed in 226.87s; 0 Crit/High/Med, 3 non-blocking doc-level Low; Adaptive+prose 52.50%/47.50% vs Fixed 45.00%/44.17%, 98/128 rank #1, 11,473 B peak; honest missed 75%/65%/3.5 targets)'
    }
    'VPS-W23-FIX-TEMPORAL-WIKI-MULTI-SHIFT-T4' {
      $matched[$id] = ($matched[$id] + 1)
      $o['status'] = 'completed'
      $o['verdict'] = 'pending_reaudit'
      $o['commit'] = 'd70ea1adc57980057ca01725dcac4d70f409fda7'
      $o['pytest'] = '147 passed, 0 failed, 0 skipped in 339.48s (VPS CPU)'
      $o['updated_at'] = $now
      $o['notes'] = 'Completed docs-only remediation d70ea1ad over freeze ac4e840a (0-byte src/ test/ diff): closed Claude M1 & L1-L4, Sonnet review 7/10 no blockers, 147 passed in 339.48s -> VPS-REAUDIT-CLAUDE-TEMPORAL-WIKI-MULTI-SHIFT-T4'
    }
    'VPS-W22-CODEX-TEMPORAL-WIKI-MULTI-SHIFT-T4' {
      $matched[$id] = ($matched[$id] + 1)
      $o['updated_at'] = $now
      $o['notes'] = 'Docs-only remediation d70ea1ad completed (147 passed in 339.48s, Sonnet 7/10) -> final re-audit VPS-REAUDIT-CLAUDE-TEMPORAL-WIKI-MULTI-SHIFT-T4'
    }
    'R-AUDIT-CLAUDE-UNIFIED-CL-SUITE-V4' {
      $matched[$id] = ($matched[$id] + 1)
      $o['status'] = 'completed'
      $o['verdict'] = 'APPROVED WITH RESERVATIONS'
      $o['pytest'] = '269 passed, 0 failed, 0 skipped in 547.24s (0:09:07) (Host R WSL1 CPU)'
      $o['updated_at'] = $now
      $o['notes'] = 'APPROVED WITH RESERVATIONS on origin 6edf1684 (freeze 61527b1a): 0 Crit/High, 1 Med (M1 scripts/run-cl-suite-v4.ps1 hardcoded Host R paths), 4 Low (L1-L4 leave-one-doc qualifier, RNG state byte ratio, total-byte state layout, cross-branch commit citations); 269 passed in 547.24s -> R-W23-FIX-UNIFIED-CL-SUITE-V4'
    }
    'R-W21-CODEX-UNIFIED-CL-SUITE-V4' {
      $matched[$id] = ($matched[$id] + 1)
      $o['verdict'] = 'APPROVED WITH RESERVATIONS'
      $o['updated_at'] = $now
      $o['notes'] = 'Audited APPROVED WITH RESERVATIONS by R-AUDIT-CLAUDE-UNIFIED-CL-SUITE-V4 (M1 Host R launcher paths + L1-L4 docs; 269 passed in 547.24s Host R CPU) -> remediating via R-W23-FIX-UNIFIED-CL-SUITE-V4'
    }
  }
  $outRows.Add($o)
}

if ($matched.Count -ne 6) { throw "Expected 6 updated rows, got $($matched.Count)" }
foreach ($k in $matched.Keys) {
  if ($matched[$k] -ne 1) { throw "Row $k matched $($matched[$k]) times" }
}

$newRows = @(
  @{
    id = 'VPS-REAUDIT-CLAUDE-TEMPORAL-WIKI-MULTI-SHIFT-T4'
    host = 'VPS'
    environmentId = 'f0a6662e-c1c4-40e0-a011-9cfe95483785'
    projectId = 'mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5'
    threadId = 'mcp:launch:ea523ef75cae624b16e43cafed11cc1275289a66bc0a729e94ca336b87b08073'
    link = '[VPS-REAUDIT-CLAUDE-TEMPORAL-WIKI-MULTI-SHIFT-T4: Final Read-Only Re-Audit of Docs Remediation d70ea1a (Freeze ac4e840)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:ea523ef75cae624b16e43cafed11cc1275289a66bc0a729e94ca336b87b08073)'
    provider = 'claudeAgent'
    model = 'claude-sonnet-5-5'
    effort = 'high'
    kind = 'audit'
    wave = 23
    runtimeMode = 'full-access'
    status = 'running'
    verdict = 'pending'
    target_branch = 'feat/temporal-wiki-multi-shift-t4'
    target_commit = 'd70ea1adc57980057ca01725dcac4d70f409fda7'
    freeze_commit = 'ac4e840acd8c345f3b586fde45e8fa739c0085b8'
    worktreePath = '/home/clresearch/.t3/worktrees/test-model-thing/feat-temporal-wiki-mult-77a3a5f7741f7983'
    updated_at = $now
    notes = 'Final read-only VPS CPU re-audit of docs-only remediation d70ea1ad preserving freeze ac4e840a'
  },
  @{
    id = 'VPS-W23-CODEX-DILOCO-HETEROGENEOUS-CHAIN'
    host = 'VPS'
    environmentId = 'f0a6662e-c1c4-40e0-a011-9cfe95483785'
    projectId = 'mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5'
    threadId = 'mcp:launch:889624c6b7ab98c838596eda11b871a203b0506fb75f27abcc8e7510d03387c6'
    link = '[VPS-W23-CODEX-DILOCO-HETEROGENEOUS-CHAIN: Partner D#47 Asymmetric Pipeline Layer Chaining, Activation Compression & Nondeterminism-Safe Byzantine DiLoCo](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:889624c6b7ab98c838596eda11b871a203b0506fb75f27abcc8e7510d03387c6)'
    provider = 'codex'
    model = 'gpt-6.2-sol'
    effort = 'xhigh'
    serviceTier = 'ultrafast'
    kind = 'experiment'
    wave = 23
    discussion = 'D#47'
    runtimeMode = 'full-access'
    status = 'running'
    verdict = 'pending'
    branch = 'feat/diloco-heterogeneous-chain'
    baseRef = 'origin/feat/gdn-cms-block'
    updated_at = $now
    notes = 'Wave 23 Partner D#47 (doctor112-1, 7Sovaren, jrz97619761): 2+4 vs 3+3 heterogeneous layer chaining (tmt0/gdn), fp32/int8/int4/top-k activation compression & benign FP nondeterminism vs malicious peer DiLoCo on fresh seeds (4001..4045)'
  },
  @{
    id = 'R-W23-FIX-UNIFIED-CL-SUITE-V4'
    host = 'R'
    environmentId = 'b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7'
    projectId = 'mcp:cc82f554-d95b-4219-80af-a4d340f520d4'
    threadId = 'mcp:launch:211b261725f513ce04a4d6fa76571f98f334b20a2214e121c76eef916ac6856e'
    link = '[R-W23-FIX-UNIFIED-CL-SUITE-V4: Parameterize Host-R Launcher & Close Claude M1 & L1-L4 Preserving src/test Freeze 61527b1](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:211b261725f513ce04a4d6fa76571f98f334b20a2214e121c76eef916ac6856e)'
    provider = 'codex'
    model = 'gpt-6.2-sol'
    effort = 'high'
    serviceTier = 'ultrafast'
    kind = 'remediation'
    wave = 23
    runtimeMode = 'full-access'
    status = 'running'
    verdict = 'pending'
    branch = 'feat/integrated-cl-suite-v4-fix'
    target_branch = 'feat/integrated-cl-suite-v4-selective-lwf'
    baseRef = 'origin/feat/integrated-cl-suite-v4-selective-lwf'
    freeze_commit = '61527b1a0fbdc6e1ba543683ee470064c9f56e4e'
    updated_at = $now
    notes = 'Parameterize scripts/run-cl-suite-v4.ps1 & close Claude M1 & L1-L4 preserving src/ test/ freeze 61527b1a'
  }
)

foreach ($nr in $newRows) {
  if ($seen.ContainsKey($nr['id'])) { throw "Duplicate new id: $($nr['id'])" }
  $seen[$nr['id']] = $true
  $outRows.Add($nr)
}

$serializedLines = New-Object System.Collections.Generic.List[string]
foreach ($r in $outRows) {
  $serializedLines.Add($ser.Serialize($r))
}
[IO.File]::WriteAllLines($boardPath, $serializedLines, [System.Text.UTF8Encoding]::new($false))
Write-Output "UPDATED_BOARD ROWS=$($serializedLines.Count)"
