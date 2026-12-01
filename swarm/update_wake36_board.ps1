$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Web.Extensions
$ser = New-Object System.Web.Script.Serialization.JavaScriptSerializer
$ser.MaxJsonLength = 67108864

$boardPath = 'C:\Users\15126\test-model-thing-ops\swarm\SWARM-BOARD.jsonl'
$rawLines = [IO.File]::ReadAllLines($boardPath, [System.Text.UTF8Encoding]::new($false))

$now = '2026-12-01T23:49:00Z'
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
    'VPS-AUDIT-CLAUDE-THREE-TIER-HARD-UNSATURATED' {
      $matched[$id] = ($matched[$id] + 1)
      $o['status'] = 'completed'
      $o['verdict'] = 'APPROVED'
      $o['pytest'] = '206 passed, 0 failed, 0 skipped in 163.14s (0:02:43) (VPS CPU)'
      $o['updated_at'] = $now
      $o['notes'] = 'APPROVED on local 3fbfb4f1 (freeze 279903ff): 0 Crit/High/Med, 2 optional doc-wording Low (33.75% held-out Online & -0.63/-0.625 label); all 48 Holm cells & 6 SHA-256 digests verified; 206 passed in 163.14s VPS CPU -> PR Draft #80'
    }
    'VPS-W21-CODEX-THREE-TIER-HARD-UNSATURATED' {
      $matched[$id] = ($matched[$id] + 1)
      $o['verdict'] = 'APPROVED'
      $o['pr_draft'] = 'swarm/pr-drafts/80-three-tier-hard-unsaturated.md'
      $o['updated_at'] = $now
      $o['notes'] = 'APPROVED via VPS-AUDIT-CLAUDE-THREE-TIER-HARD-UNSATURATED -> PR Draft #80 (206 passed in 163.14s; Mask-Only vs No-Titans rev +18.125/+21.25 pp, beta=0.5 unresolved, 600/600 exact 0.0 drift, 0 B replay)'
    }
    'VPS-AUDIT-CLAUDE-TEMPORAL-WIKI-MULTI-SHIFT-T4' {
      $matched[$id] = ($matched[$id] + 1)
      $o['status'] = 'completed'
      $o['verdict'] = 'APPROVED WITH RESERVATIONS'
      $o['pytest'] = '147 passed, 0 failed, 0 skipped in 212.20s (0:03:32) (VPS CPU)'
      $o['updated_at'] = $now
      $o['notes'] = 'APPROVED WITH RESERVATIONS on local e62cc352 (freeze ac4e840a): 0 Crit/High, 1 Med (M1 2-pt rate grid edge 0.006 on 4/7 arms), 4 Low (L1 ties, L2 weight-mass & T4>T0 extra exposure, L3 0-byte interrupted-dev.jsonl, L4 unadjusted n=5 intervals); all T1-T4 CIs, 3 SHA-256 & 0-leakage verified; 147 passed in 212.20s -> VPS-W23-FIX-TEMPORAL-WIKI-MULTI-SHIFT-T4'
    }
    'VPS-W22-CODEX-TEMPORAL-WIKI-MULTI-SHIFT-T4' {
      $matched[$id] = ($matched[$id] + 1)
      $o['verdict'] = 'APPROVED WITH RESERVATIONS'
      $o['updated_at'] = $now
      $o['notes'] = 'Audited APPROVED WITH RESERVATIONS (M1 2-pt rate grid + L1-L4 docs wording; 147 passed in 212.20s) -> docs-only remediation VPS-W23-FIX-TEMPORAL-WIKI-MULTI-SHIFT-T4'
    }
    'VPS-W23-FIX-RECURRENT-TITANS-SELF-LOCALIZE' {
      $matched[$id] = ($matched[$id] + 1)
      $o['status'] = 'completed'
      $o['verdict'] = 'pending_reaudit'
      $o['commit'] = 'c23a00e291c62b7a70e410c25f17d033ada0f368'
      $o['pytest'] = '159 passed, 0 failed, 0 skipped in 289.65s (0:04:49) (VPS CPU)'
      $o['updated_at'] = $now
      $o['notes'] = 'Completed docs-only remediation c23a00e2 over freeze f15ce92f (0-byte src/ test/ diff): closed Claude M1 & 3 Low, Sonnet review 8/10 no blockers, 159 passed in 289.65s -> VPS-REAUDIT-CLAUDE-RECURRENT-TITANS-SELF-LOCALIZE'
    }
    'VPS-W21-CODEX-32NIGHT-TRIPLE-REV-LWF' {
      $matched[$id] = ($matched[$id] + 1)
      $o['status'] = 'completed'
      $o['verdict'] = 'pending_audit'
      $o['branch'] = 'feat/selective-lwf-32night-triple-rev'
      $o['freeze_commit'] = '59cab9ff91c384670bdbb094094fee39faffdabb'
      $o['commit'] = 'f60bb57b215d5a7e0f12cfef10682eed0d8b0577'
      $o['pytest'] = '261 passed, 0 failed, 0 skipped in 1756.38s (VPS CPU)'
      $o['pushed'] = $false
      $o['updated_at'] = $now
      $o['notes'] = 'Local VPS freeze 59cab9ff / docs f60bb57b (34.84m held-out, 52 conditions, 88 paired rows, 5120 budgets): schedule superiority unresolved (tmt0 replay12-strong vs Online triple-rev +47.27 pp [33.27, 61.26] Holm p=0.000369, H2H vs replay16-plastic min p=0.30352; dev picked replay24-strong; 1,172 B selective vs 1,110,912 B Uniform KL); 261 passed in 1756.38s -> audited by VPS-AUDIT-CLAUDE-32NIGHT-TRIPLE-REV-LWF'
    }
    'VPS-W23-CODEX-DIFFUSION-BLOCKS-NON-TRANSFORMER' {
      $matched[$id] = ($matched[$id] + 1)
      $o['status'] = 'running'
      $o['freeze_commit'] = 'e7e14c5e4bdc813eb3b3b55fe5dc4eb4d4fa6867'
      $o['pytest'] = '287 passed, 0 failed, 0 skipped (VPS CPU)'
      $o['updated_at'] = $now
      $o['notes'] = 'Wave 23 Partner D#51 resumed ordinal 2 (ultrafast): dev calibrated & frozen at e7e14c5e (all 4 stacks 69,540 params, 287 passed); paused on global zero-reuse check for 1001/1012 and authorized replacement fresh cohort (2001, 2012, 2023, 2034, 2045)'
    }
    'R-AUDIT-CLAUDE-MLX-MAXSIM-PROSE-ROUTER' {
      $matched[$id] = ($matched[$id] + 1)
      $o['status'] = 'completed'
      $o['verdict'] = 'APPROVED WITH RESERVATIONS'
      $o['pytest'] = '289 passed, 24 skipped [Metal], 0 failed in 797.03s (0:13:17) (Host R WSL1 CPU)'
      $o['updated_at'] = $now
      $o['notes'] = 'APPROVED WITH RESERVATIONS on origin 479e2766 (freeze a97cfc40): 0 Crit/High, 3 Med (M1 template-invariant name-bag matching wording, M2 Save in-sample label, M3 no CIs/unmatched compute vs baselines), 4 Low (L1 5 .local ancestors, L2 untracked Metal runs/, L3 diagnose command, L4 non-causal training gate + guard test); 289 passed, 24 skipped in 797.03s -> R-W23-FIX-MLX-MAXSIM-PROSE-ROUTER'
    }
    'MAC-W21-CODEX-MLX-MAXSIM-PROSE-ROUTER' {
      $matched[$id] = ($matched[$id] + 1)
      $o['verdict'] = 'APPROVED WITH RESERVATIONS'
      $o['updated_at'] = $now
      $o['notes'] = 'Audited APPROVED WITH RESERVATIONS by R-AUDIT-CLAUDE-MLX-MAXSIM-PROSE-ROUTER (M1-M3, L1-L4; 289 passed, 24 skipped in 797.03s Host R CPU) -> remediating via R-W23-FIX-MLX-MAXSIM-PROSE-ROUTER'
    }
    'VPS-W20-CODEX-TEMPORAL-WIKI-PERMUTED-BPB' {
      $matched[$id] = ($matched[$id] + 1)
      $o['updated_at'] = $now
      $o['notes'] = 'Local VPS freeze 5057e4bd / docs 2008cfc0; held-out (352..396) 458.20s: Adaptive+prose 52.50+/-9.13% unch / 47.50+/-3.73% rev / 5.106 unseen BPB / 1.733 learned vs Fixed 45.00/44.17/5.029/1.734; 98/128 vs 24/128 rank-#1 answer rows; 11,473 B peak (8.848% raw / 18.201% compact CE / 0.292% Full KL, 84.3 MiB RSS); missed 75%/65%/3.5 targets -> audited by VPS-AUDIT-CLAUDE-TEMPORAL-WIKI-PERMUTED-BPB'
    }
    'R-AUDIT-CLAUDE-TITANS-WAKE-TO-SLEEP-TRANSFER' {
      $matched[$id] = ($matched[$id] + 1)
      $o['status'] = 'completed'
      $o['verdict'] = 'APPROVED'
      $o['pytest'] = '205 passed, 0 failed, 0 skipped in 195.83s (0:03:15) (Host R WSL1 CPU)'
      $o['updated_at'] = $now
      $o['notes'] = 'APPROVED on origin ac86e618 (freeze 18c2efca): 0 Crit/High/Med, 2 non-blocking Low (+0.07 pp margin & 6.64 pp gap note); both SHA-256 digests verified on sibling disk & df=7 Student-t CIs recomputed; 224/224 + 168/168 exact 0.0 drift; 205 passed in 195.83s -> PR Draft #81'
    }
    'R-W22-CODEX-TITANS-WAKE-TO-SLEEP-TRANSFER' {
      $matched[$id] = ($matched[$id] + 1)
      $o['verdict'] = 'APPROVED'
      $o['pr_draft'] = 'swarm/pr-drafts/81-titans-wake-to-sleep-transfer.md'
      $o['updated_at'] = $now
      $o['notes'] = 'APPROVED via R-AUDIT-CLAUDE-TITANS-WAKE-TO-SLEEP-TRANSFER -> PR Draft #81 (205 passed in 195.83s; 98.75%/98.78% morning latest, +15.63 pp 4N rev vs W16, 224/224 exact 0.0 drift)'
    }
    'MAC-W20-CODEX-MLX-STRONG-T0-TEMPORAL-WIKI' {
      $matched[$id] = ($matched[$id] + 1)
      $o['updated_at'] = $now
      $o['notes'] = 'Pushed origin/feat/mlx-metal-strong-t0-temporal-wiki @ 045fb026 (freeze 32467c13): honest negative — strong T1 (>=75%) not met on held-out (308..330) (25%-53.125%; only cms/256 cleared 75% dev); exploratory micro-replay 1,168-1,280 B (26.6-29.1% CE / ~0.068-0.074% Full Sleep); 3 .local ancestors noted -> audited by R-AUDIT-CLAUDE-MLX-STRONG-T0-TEMPORAL-WIKI'
    }
  }
  $outRows.Add($o)
}

if ($matched.Count -ne 13) { throw "Expected 13 updated rows, got $($matched.Count)" }
foreach ($k in $matched.Keys) {
  if ($matched[$k] -ne 1) { throw "Row $k matched $($matched[$k]) times" }
}

$newRows = @(
  @{
    id = 'VPS-W23-FIX-TEMPORAL-WIKI-MULTI-SHIFT-T4'
    host = 'VPS'
    environmentId = 'f0a6662e-c1c4-40e0-a011-9cfe95483785'
    projectId = 'mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5'
    threadId = 'mcp:launch:894468ce72bb24a0686d4b9ef96383cb451a85fed7719069e5315dc8af96c026'
    link = '[VPS-W23-FIX-TEMPORAL-WIKI-MULTI-SHIFT-T4: Docs-Only Remediation of Claude M1 & L2-L4 Preserving Freeze ac4e840](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:894468ce72bb24a0686d4b9ef96383cb451a85fed7719069e5315dc8af96c026)'
    provider = 'codex'
    model = 'gpt-6.2-sol'
    effort = 'high'
    serviceTier = 'ultrafast'
    kind = 'remediation'
    wave = 23
    runtimeMode = 'full-access'
    status = 'running'
    verdict = 'pending'
    branch = 'feat/temporal-wiki-multi-shift-t4'
    target_branch = 'feat/temporal-wiki-multi-shift-t4'
    baseRef = 'e62cc352aec9712431eb36362628de9cab771b20'
    freeze_commit = 'ac4e840acd8c345f3b586fde45e8fa739c0085b8'
    worktreePath = '/home/clresearch/.t3/worktrees/test-model-thing/feat-temporal-wiki-mult-77a3a5f7741f7983'
    updated_at = $now
    notes = 'Docs-only remediation on local feat/temporal-wiki-multi-shift-t4 closing Claude M1 (2-pt rate grid edge) & L1-L4 over freeze ac4e840a'
  },
  @{
    id = 'VPS-REAUDIT-CLAUDE-RECURRENT-TITANS-SELF-LOCALIZE'
    host = 'VPS'
    environmentId = 'f0a6662e-c1c4-40e0-a011-9cfe95483785'
    projectId = 'mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5'
    threadId = 'mcp:launch:d37116ade75d2df324bb51ceef7522a7540dee99d2b023439abf6c8c53c681b7'
    link = '[VPS-REAUDIT-CLAUDE-RECURRENT-TITANS-SELF-LOCALIZE: Final Read-Only Re-Audit of Docs Remediation c23a00e (Freeze f15ce92)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:d37116ade75d2df324bb51ceef7522a7540dee99d2b023439abf6c8c53c681b7)'
    provider = 'claudeAgent'
    model = 'claude-sonnet-5-5'
    effort = 'high'
    kind = 'audit'
    wave = 23
    runtimeMode = 'full-access'
    status = 'running'
    verdict = 'pending'
    target_branch = 'feat/self-localized-recurrent-titans'
    target_commit = 'c23a00e291c62b7a70e410c25f17d033ada0f368'
    freeze_commit = 'f15ce92fa4513542dcdc456de4f0424eb13fc2d3'
    worktreePath = '/home/clresearch/.t3/worktrees/test-model-thing/feat-self-localized-rec-4488039ff7e0671b'
    updated_at = $now
    notes = 'Final read-only VPS CPU re-audit of docs-only remediation c23a00e2 preserving freeze f15ce92f'
  },
  @{
    id = 'VPS-AUDIT-CLAUDE-32NIGHT-TRIPLE-REV-LWF'
    host = 'VPS'
    environmentId = 'f0a6662e-c1c4-40e0-a011-9cfe95483785'
    projectId = 'mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5'
    threadId = 'mcp:launch:3472000ffa695047b27ec1b37036d0956d2a1d1cf46ddb20e7c0ec34ccaae12d'
    link = '[VPS-AUDIT-CLAUDE-32NIGHT-TRIPLE-REV-LWF: Read-Only Cross-Family Audit of 32-Night Triple-Rev Selective LwF f60bb57 (Freeze 59cab9f)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:3472000ffa695047b27ec1b37036d0956d2a1d1cf46ddb20e7c0ec34ccaae12d)'
    provider = 'claudeAgent'
    model = 'claude-sonnet-5-5'
    effort = 'high'
    kind = 'audit'
    wave = 21
    runtimeMode = 'full-access'
    status = 'running'
    verdict = 'pending'
    target_branch = 'feat/selective-lwf-32night-triple-rev'
    target_commit = 'f60bb57b215d5a7e0f12cfef10682eed0d8b0577'
    freeze_commit = '59cab9ff91c384670bdbb094094fee39faffdabb'
    worktreePath = '/home/clresearch/.t3/worktrees/test-model-thing/feat-selective-lwf-32ni-38041c62e5c93d57'
    updated_at = $now
    notes = 'Read-only VPS CPU audit of local feat/selective-lwf-32night-triple-rev @ f60bb57b (freeze 59cab9ff)'
  },
  @{
    id = 'VPS-AUDIT-CLAUDE-TEMPORAL-WIKI-PERMUTED-BPB'
    host = 'VPS'
    environmentId = 'f0a6662e-c1c4-40e0-a011-9cfe95483785'
    projectId = 'mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5'
    threadId = 'mcp:launch:cfab4135767c10bd1fd1ed64d2a071dbc58f79adc855f6afd71711cd55750064'
    link = '[VPS-AUDIT-CLAUDE-TEMPORAL-WIKI-PERMUTED-BPB: Read-Only Cross-Family Audit of Permuted-Template TemporalWiki 2008cfc (Freeze 5057e4b)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:cfab4135767c10bd1fd1ed64d2a071dbc58f79adc855f6afd71711cd55750064)'
    provider = 'claudeAgent'
    model = 'claude-sonnet-5-5'
    effort = 'high'
    kind = 'audit'
    wave = 20
    runtimeMode = 'full-access'
    status = 'running'
    verdict = 'pending'
    target_branch = 'feat/temporal-wiki-permuted-bpb'
    target_commit = '2008cfc059feff27e6208a2eee7f280251833838'
    freeze_commit = '5057e4bd358b41d19af7c7854d3d5739875431f8'
    worktreePath = '/home/clresearch/.t3/worktrees/test-model-thing/feat-temporal-wiki-perm-833734b8d2676771'
    updated_at = $now
    notes = 'Read-only VPS CPU audit of local feat/temporal-wiki-permuted-bpb @ 2008cfc0 (freeze 5057e4bd)'
  },
  @{
    id = 'R-W23-FIX-MLX-MAXSIM-PROSE-ROUTER'
    host = 'R'
    environmentId = 'b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7'
    projectId = 'mcp:cc82f554-d95b-4219-80af-a4d340f520d4'
    threadId = 'mcp:launch:ceab44625beb860f223c3c241e17d01b2bbdce9d1a3fc04e0b4e6b7f7715bf2c'
    link = '[R-W23-FIX-MLX-MAXSIM-PROSE-ROUTER: Docs & Guard-Test Remediation of Claude M1-M3 & L3-L4 Preserving src/ Freeze a97cfc4](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:ceab44625beb860f223c3c241e17d01b2bbdce9d1a3fc04e0b4e6b7f7715bf2c)'
    provider = 'codex'
    model = 'gpt-6.2-sol'
    effort = 'high'
    serviceTier = 'ultrafast'
    kind = 'remediation'
    wave = 23
    runtimeMode = 'full-access'
    status = 'running'
    verdict = 'pending'
    branch = 'feat/mlx-metal-maxsim-prose-router-fix'
    target_branch = 'feat/mlx-metal-maxsim-prose-router'
    baseRef = 'origin/feat/mlx-metal-maxsim-prose-router'
    freeze_commit = 'a97cfc4056a71937e48fd7a2245170dd05cb07bd'
    updated_at = $now
    notes = 'Docs & CPU value-digit gate-suppression guard test remediation over src/ freeze a97cfc40 closing Claude M1-M3 & L1-L4'
  },
  @{
    id = 'R-AUDIT-CLAUDE-MLX-STRONG-T0-TEMPORAL-WIKI'
    host = 'R'
    environmentId = 'b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7'
    projectId = 'mcp:cc82f554-d95b-4219-80af-a4d340f520d4'
    threadId = 'mcp:launch:14e9f1eed7d5a3c1f24e7550102e2fa0498952a390c44ecc83adfda55c66c226'
    link = '[R-AUDIT-CLAUDE-MLX-STRONG-T0-TEMPORAL-WIKI: Read-Only Cross-Family Audit of Strong-T0 Metal BPE TemporalWiki 045fb02 (Freeze 32467c1)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:14e9f1eed7d5a3c1f24e7550102e2fa0498952a390c44ecc83adfda55c66c226)'
    provider = 'claudeAgent'
    model = 'claude-sonnet-5-5'
    effort = 'high'
    kind = 'audit'
    wave = 20
    runtimeMode = 'full-access'
    status = 'running'
    verdict = 'pending'
    target_branch = 'feat/mlx-metal-strong-t0-temporal-wiki'
    target_commit = '045fb0266cd9689a65d6f95c1e30a4bb5c49ba95'
    freeze_commit = '32467c134ae984dc53c2a80e52b6a272a4c4a303'
    updated_at = $now
    notes = 'Read-only Host R CPU audit of origin/feat/mlx-metal-strong-t0-temporal-wiki @ 045fb026 (freeze 32467c13)'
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
