$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Web.Extensions
$ser = New-Object System.Web.Script.Serialization.JavaScriptSerializer
$ser.MaxJsonLength = 67108864

$boardPath = 'C:\Users\15126\test-model-thing-ops\swarm\SWARM-BOARD.jsonl'
$rawLines = [IO.File]::ReadAllLines($boardPath, [System.Text.UTF8Encoding]::new($false))

$now = '2026-12-02T00:15:00Z'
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
    'VPS-REAUDIT-CLAUDE-RECURRENT-TITANS-SELF-LOCALIZE' {
      $matched[$id] = ($matched[$id] + 1)
      $o['status'] = 'completed'
      $o['verdict'] = 'APPROVED'
      $o['pytest'] = '159 passed, 0 failed, 0 skipped in 189.13s (0:03:09) (VPS CPU)'
      $o['updated_at'] = $now
      $o['notes'] = 'APPROVED on local c23a00e2 (freeze f15ce92f): 0 Crit/High/Med/Low; closed M1 & 3 Low; all 8 SHA-256 & CIs verified on disk; 159 passed in 189.13s -> PR Draft #83'
    }
    'VPS-W21-CODEX-RECURRENT-TITANS-SELF-LOCALIZE' {
      $matched[$id] = ($matched[$id] + 1)
      $o['verdict'] = 'APPROVED'
      $o['commit'] = 'c23a00e291c62b7a70e410c25f17d033ada0f368'
      $o['pr_draft'] = 'swarm/pr-drafts/83-self-localized-recurrent-titans.md'
      $o['updated_at'] = $now
      $o['notes'] = 'APPROVED via VPS-REAUDIT-CLAUDE-RECURRENT-TITANS-SELF-LOCALIZE -> PR Draft #83 (c23a00e2 over freeze f15ce92f; 159 passed in 189.13s; 0 Crit/High/Med/Low)'
    }
    'VPS-W23-FIX-RECURRENT-TITANS-SELF-LOCALIZE' {
      $matched[$id] = ($matched[$id] + 1)
      $o['verdict'] = 'APPROVED'
      $o['updated_at'] = $now
      $o['notes'] = 'Docs-only fix c23a00e2 APPROVED with 0 findings by VPS-REAUDIT-CLAUDE-RECURRENT-TITANS-SELF-LOCALIZE -> PR Draft #83'
    }
    'VPS-REAUDIT-CLAUDE-TEMPORAL-WIKI-MULTI-SHIFT-T4' {
      $matched[$id] = ($matched[$id] + 1)
      $o['status'] = 'completed'
      $o['verdict'] = 'APPROVED'
      $o['pytest'] = '147 passed, 0 failed, 0 skipped in 200.88s (0:03:20) (VPS CPU)'
      $o['updated_at'] = $now
      $o['notes'] = 'APPROVED on local d70ea1ad (freeze ac4e840a): 0 Crit/High/Med/Low; closed M1 & L1-L4; all 3 SHA-256 verified on disk; 147 passed in 200.88s -> PR Draft #84'
    }
    'VPS-W22-CODEX-TEMPORAL-WIKI-MULTI-SHIFT-T4' {
      $matched[$id] = ($matched[$id] + 1)
      $o['verdict'] = 'APPROVED'
      $o['commit'] = 'd70ea1adc57980057ca01725dcac4d70f409fda7'
      $o['pr_draft'] = 'swarm/pr-drafts/84-temporal-wiki-multi-shift-t4.md'
      $o['updated_at'] = $now
      $o['notes'] = 'APPROVED via VPS-REAUDIT-CLAUDE-TEMPORAL-WIKI-MULTI-SHIFT-T4 -> PR Draft #84 (d70ea1ad over freeze ac4e840a; 147 passed in 200.88s; 0 Crit/High/Med/Low)'
    }
    'VPS-W23-FIX-TEMPORAL-WIKI-MULTI-SHIFT-T4' {
      $matched[$id] = ($matched[$id] + 1)
      $o['verdict'] = 'APPROVED'
      $o['updated_at'] = $now
      $o['notes'] = 'Docs-only fix d70ea1ad APPROVED with 0 findings by VPS-REAUDIT-CLAUDE-TEMPORAL-WIKI-MULTI-SHIFT-T4 -> PR Draft #84'
    }
    'VPS-AUDIT-CLAUDE-32NIGHT-TRIPLE-REV-LWF' {
      $matched[$id] = ($matched[$id] + 1)
      $o['status'] = 'completed'
      $o['verdict'] = 'APPROVED'
      $o['pytest'] = '261 passed, 0 failed, 0 skipped in 779.28s (0:12:59) (VPS CPU)'
      $o['updated_at'] = $now
      $o['notes'] = 'APPROVED on local f60bb57b (freeze 59cab9ff): 0 Crit/High/Med, 1 info Low (cms p=0.0484 secondary transfer); all 52 condition & 88 paired Holm rows, 5120 budgets & 4 SHA-256 recomputed; 261 passed in 779.28s -> PR Draft #85'
    }
    'VPS-W21-CODEX-32NIGHT-TRIPLE-REV-LWF' {
      $matched[$id] = ($matched[$id] + 1)
      $o['verdict'] = 'APPROVED'
      $o['pr_draft'] = 'swarm/pr-drafts/85-selective-lwf-32night-triple-rev.md'
      $o['updated_at'] = $now
      $o['notes'] = 'APPROVED via VPS-AUDIT-CLAUDE-32NIGHT-TRIPLE-REV-LWF -> PR Draft #85 (f60bb57b over freeze 59cab9ff; 261 passed in 779.28s; schedule superiority unresolved, 1,172 B vs 1,110,912 B Uniform KL)'
    }
    'VPS-W23-CODEX-DIFFUSION-BLOCKS-NON-TRANSFORMER' {
      $matched[$id] = ($matched[$id] + 1)
      $o['status'] = 'completed'
      $o['verdict'] = 'pending_audit'
      $o['freeze_commit'] = 'c9d626b07e252d4addc594d4d45f4849df810140'
      $o['commit'] = '7bad91330e0f9698e570b0b21507462d551b9ceb'
      $o['pytest'] = '287 passed, 0 failed, 0 skipped (VPS CPU)'
      $o['pushed'] = $false
      $o['updated_at'] = $now
      $o['notes'] = 'Wave 23 Partner D#51 completed on local feat/diffusion-blocks-recurrent-tmt (240 runs on fresh replacement cohort; 69,540 params; 0 cross-stage grad): E2E lower BPB 7/8, Diffusion lower than Local CE 7/8, single-peer contrasts unresolved vs Holm; 39-51% throughput cost; K=3 RSS -1.5..-5.4%; 2-peer TMT1 K=2 int8 +0.0047 BPB p=0.0286 -> audited by VPS-AUDIT-CLAUDE-DIFFUSION-BLOCKS-D51'
    }
    'VPS-W23-CODEX-RECURRENCE-STARVATION-SMT-CMS' {
      $matched[$id] = ($matched[$id] + 1)
      $o['status'] = 'completed'
      $o['verdict'] = 'pending_audit'
      $o['freeze_commit'] = 'bcac0d90046796f6ee15d39ee7446eb5045abab0'
      $o['commit'] = '96bae67466cfdf44501c0c54072473d507742f31'
      $o['pytest'] = '287 passed, 0 failed, 0 skipped (VPS CPU)'
      $o['pushed'] = $false
      $o['updated_at'] = $now
      $o['notes'] = 'Wave 23 Partner D#49 completed on local feat/recurrence-starvation-smt-cms (21 variants x 5 seeds, 17,948 params; 5,133 CIs reproduced, review 7/10): inconclusive due to weak zero-delay/8-32-64 floor (~25%); pooled 32/64 GDN -3.85 pp [-8.06,+0.35], CMS-FFN stable +8.5 pp [-0.2,17.3] -> audited by VPS-AUDIT-CLAUDE-RECURRENCE-STARVATION-D49 & Wave 24 follow-up VPS-W24-CODEX-NONDEGEN-STARVATION-SMT-D49'
    }
    'R-AUDIT-CLAUDE-MLX-STRONG-T0-TEMPORAL-WIKI' {
      $matched[$id] = ($matched[$id] + 1)
      $o['status'] = 'completed'
      $o['verdict'] = 'NEEDS FIXES'
      $o['pytest'] = '1 failed, 293 passed, 0 skipped in 296.43s (0:04:56) (Host R WSL1 CPU)'
      $o['updated_at'] = $now
      $o['notes'] = 'NEEDS FIXES on origin 045fb026 (freeze 32467c13): 0 Crit/High, 1 Med (M1 test_held_out_marker_rejects_a_second_attempt fails off-Metal due to Metal device check before marker/freeze guard), 3 Low (L1 exploratory T2 wording, L2 7-55 degenerate BPB, L3 tee log shared SHA-256 + 3 .local ancestors) -> R-W23-FIX-MLX-STRONG-T0-TEMPORAL-WIKI'
    }
    'MAC-W20-CODEX-MLX-STRONG-T0-TEMPORAL-WIKI' {
      $matched[$id] = ($matched[$id] + 1)
      $o['verdict'] = 'NEEDS FIXES'
      $o['updated_at'] = $now
      $o['notes'] = 'Audited NEEDS FIXES by R-AUDIT-CLAUDE-MLX-STRONG-T0-TEMPORAL-WIKI (1 failed test_held_out_marker_rejects_a_second_attempt off-Metal, 293 passed in 296.43s Host R CPU; M1 + L1-L3) -> remediating via R-W23-FIX-MLX-STRONG-T0-TEMPORAL-WIKI'
    }
    'R-W23-FIX-MLX-MAXSIM-PROSE-ROUTER' {
      $matched[$id] = ($matched[$id] + 1)
      $o['status'] = 'completed'
      $o['verdict'] = 'pending_reaudit'
      $o['commit'] = '799c823ef884863cbc3d89dfc31dd4c34b4aaa0f'
      $o['pytest'] = '290 passed, 24 skipped [Metal], 0 failed in 587.67s (0:09:47) (Host R WSL1 CPU)'
      $o['pushed'] = $true
      $o['updated_at'] = $now
      $o['notes'] = 'Pushed 799c823e to origin/feat/mlx-metal-maxsim-prose-router (0-byte src/ diff vs a97cfc40): closed M1-M3 & L1-L4 + added CPU value-digit gate-suppression test; 290 passed, 24 skipped in 587.67s -> R-REAUDIT-CLAUDE-MLX-MAXSIM-PROSE-ROUTER'
    }
    'MAC-W21-CODEX-MLX-MAXSIM-PROSE-ROUTER' {
      $matched[$id] = ($matched[$id] + 1)
      $o['updated_at'] = $now
      $o['notes'] = 'Remediation 799c823e pushed (290 passed, 24 skipped in 587.67s Host R CPU; M1-M3 & L1-L4 closed preserving src/ freeze a97cfc40) -> final re-audit R-REAUDIT-CLAUDE-MLX-MAXSIM-PROSE-ROUTER'
    }
    'R-W21-CODEX-R10-STABILITY-MULTITOKEN' {
      $matched[$id] = ($matched[$id] + 1)
      $o['status'] = 'completed'
      $o['verdict'] = 'pending_audit'
      $o['freeze_commit'] = '86e04a3f6764be1b6d11a44871539fb586f7921f'
      $o['commit'] = 'f89cffb3df6e94aad237541c824322a8c8a5f6c3'
      $o['pytest'] = '120 passed, 0 failed in 1068.13s (Host R WSL1 CPU)'
      $o['pushed'] = $true
      $o['updated_at'] = $now
      $o['notes'] = 'Pushed origin/feat/jack-r10-stability-multitoken @ f89cffb3 (freeze 86e04a3f): M2/L1/L2 met (Mixed fixed rej 99.92% min 99.58%, Mixed novel 100.00% +52.50 pp, Hard IFR 1.1727, leaky R9 caught), M1 single-seed floor open (seed 451 90% Hard, seed 462 90% Mixed; mean 97.00%); 120 passed in 1068.13s -> audited by R-AUDIT-CLAUDE-R10-STABILITY-MULTITOKEN'
    }
    'R-W22-CODEX-BPE-PROSE-GENERAL-CONFLICT' {
      $matched[$id] = ($matched[$id] + 1)
      $o['status'] = 'completed'
      $o['verdict'] = 'pending_audit'
      $o['freeze_commit'] = '57dd06b8134244d00d1d5f2a39918101dbfb917b'
      $o['commit'] = '6db8108d0136267db7bafbd0c82a18f85b38fecb'
      $o['pytest'] = '141 passed in 195.33s (Host R WSL1 CPU)'
      $o['pushed'] = $true
      $o['updated_at'] = $now
      $o['notes'] = 'Pushed origin/feat/jack-bpe-prose-general-conflict @ 6db8108d (freeze 57dd06b8): 0/31,104 wrong & 0/8,064 stale writes across 6 fresh seeds; R11 recalled 158/384 fresh (+41.146 pp [34.532,47.759]) & 152/384 repeated-stale (+39.583 pp [33.304,45.863]) vs R8/R8-Conflict 0; verified-source ingestion assumption disclosed; 141 passed in 195.33s -> audited by R-AUDIT-CLAUDE-BPE-PROSE-GENERAL-CONFLICT'
    }
    'R-W22-CODEX-ADAPTER-OOD-NEAR-COLLISION' {
      $matched[$id] = ($matched[$id] + 1)
      $o['status'] = 'completed'
      $o['verdict'] = 'pending_audit'
      $o['freeze_commit'] = '95d9028872ccce7f503218e97a13d5697837c61f'
      $o['commit'] = '23e0cc88434f92816bee3528a94427f1076287c8'
      $o['pytest'] = '304 passed, 19 skipped in 408.13s (Host R WSL1 CPU)'
      $o['pushed'] = $true
      $o['updated_at'] = $now
      $o['notes'] = 'Pushed origin/feat/adapter-ood-margin-near-collision @ 23e0cc88 (freeze 95d90288): calibrated contextual routes 159->291/384 (256) & 67->342/384 (512) at sharp near-collision false-activation cost (363->1,434 & 47->948/1,536; AUROC 0.597->0.595 / 0.713->0.713); 5,376/5,376 exact 0.0 detach parity; 304 passed, 19 skipped in 408.13s -> audited by R-AUDIT-CLAUDE-ADAPTER-OOD-NEAR-COLLISION'
    }
    'MAC-W23-CODEX-MLX-MOE-TRACES-COHERENCE' {
      $matched[$id] = ($matched[$id] + 1)
      $o['status'] = 'completed'
      $o['verdict'] = 'incomplete_partial_90_of_108'
      $o['freeze_commit'] = 'c4889f629061557f5977cf8e90a5fcaeaf3697a6'
      $o['commit'] = '8948923209a0237a46728043675972de47b40bf7'
      $o['pytest'] = '316 passed, 0 failed, 0 skipped (Metal GPU & forced CPU)'
      $o['pushed'] = $true
      $o['updated_at'] = $now
      $o['notes'] = 'Wave 23 Partner D#41 incomplete 90/108 (pushed origin/feat/mlx-moe-traces-coherence @ 89489232, freeze c4889f62): stopped at seed 1223 on tokenizer UnicodeDecodeError; MoE B=64 12,185 vs 316,743 tok/s (tmt0), BPB 5.261 vs 4.764, 0 exact/AST completion at 8 updates -> superseded by Wave 24 MAC-W24-CODEX-MLX-MOE-TRACES-V2'
    }
    'MAC-W23-CODEX-MLX-ROBIN-FUNCTION-RECALL' {
      $matched[$id] = ($matched[$id] + 1)
      $o['status'] = 'running'
      $o['pytest'] = '326 passed, 0 failed, 0 skipped (Metal GPU Device(gpu, 0) + guard focused)'
      $o['updated_at'] = $now
      $o['notes'] = 'Wave 23 Partner D#52 resumed ordinal 3: 22/24 (256) & 23/24 (512) dev counterfactual flips, 326 Metal tests passing; authorized proceeding with equal payload/input-token budgets, explicit latency/compute overhead telemetry, and fresh held-out cohort (2101..2145)'
    }
  }
  $outRows.Add($o)
}

if ($matched.Count -ne 19) { throw "Expected 19 updated rows, got $($matched.Count)" }
foreach ($k in $matched.Keys) {
  if ($matched[$k] -ne 1) { throw "Row $k matched $($matched[$k]) times" }
}

$newRows = @(
  @{
    id = 'MAC-W24-CODEX-MLX-MOE-TRACES-V2'
    host = 'MAC'
    environmentId = '96b0305f-4135-48fe-b9c5-766041200d08'
    projectId = 'mcp:9809a8a2-e205-4373-863d-709b05d46c44'
    threadId = 'mcp:launch:0c333b0cee006a1c60e787aa7f6db77bc9e38c86fcfe212ec530f52c1ce25bfb'
    link = '[MAC-W24-CODEX-MLX-MOE-TRACES-V2: Partner D#41 Vectorized Metal MoE-for-Traces, UTF-8 Safe Scoring & Longer-Budget Code Coherence](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:launch:0c333b0cee006a1c60e787aa7f6db77bc9e38c86fcfe212ec530f52c1ce25bfb)'
    provider = 'codex'
    model = 'gpt-6.1-terra'
    effort = 'xhigh'
    kind = 'experiment'
    wave = 24
    discussion = 'D#41'
    runtimeMode = 'full-access'
    status = 'running'
    verdict = 'pending'
    branch = 'feat/mlx-moe-traces-coherence-v2'
    baseRef = 'origin/feat/mlx-moe-traces-coherence'
    updated_at = $now
    notes = 'Wave 24 Partner D#41 v2 on Metal GPU: fix UTF-8 scoring error, vectorize MoETraceBlock with batched MLX + mx.compile, raise update budget >=128 on fresh cohort (2201, 2212, 2223)'
  },
  @{
    id = 'VPS-AUDIT-CLAUDE-DIFFUSION-BLOCKS-D51'
    host = 'VPS'
    environmentId = 'f0a6662e-c1c4-40e0-a011-9cfe95483785'
    projectId = 'mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5'
    threadId = 'mcp:launch:27e9b5a6c2aa32015339317aeb7feb659066abb59268df5c6a0a84dea84fe404'
    link = '[VPS-AUDIT-CLAUDE-DIFFUSION-BLOCKS-D51: Read-Only Cross-Family Audit of Partner D#51 DiffusionBlocks 7bad913 (Freeze c9d626b)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:27e9b5a6c2aa32015339317aeb7feb659066abb59268df5c6a0a84dea84fe404)'
    provider = 'claudeAgent'
    model = 'claude-sonnet-5-5'
    effort = 'high'
    kind = 'audit'
    wave = 23
    discussion = 'D#51'
    runtimeMode = 'full-access'
    status = 'running'
    verdict = 'pending'
    target_branch = 'feat/diffusion-blocks-recurrent-tmt'
    target_commit = '7bad91330e0f9698e570b0b21507462d551b9ceb'
    freeze_commit = 'c9d626b07e252d4addc594d4d45f4849df810140'
    worktreePath = '/home/clresearch/.t3/worktrees/test-model-thing/feat-diffusion-blocks-r-41cede78632a970b'
    updated_at = $now
    notes = 'Read-only VPS CPU audit of local feat/diffusion-blocks-recurrent-tmt @ 7bad9133 (freeze c9d626b0)'
  },
  @{
    id = 'VPS-AUDIT-CLAUDE-RECURRENCE-STARVATION-D49'
    host = 'VPS'
    environmentId = 'f0a6662e-c1c4-40e0-a011-9cfe95483785'
    projectId = 'mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5'
    threadId = 'mcp:launch:bfa03c403dba1e137a663e74573b6129321f1f29e981b65021bb07f4a336549e'
    link = '[VPS-AUDIT-CLAUDE-RECURRENCE-STARVATION-D49: Read-Only Cross-Family Audit of Partner D#49 Starvation/SMT/CMS 96bae67 (Freeze bcac0d9)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:bfa03c403dba1e137a663e74573b6129321f1f29e981b65021bb07f4a336549e)'
    provider = 'claudeAgent'
    model = 'claude-sonnet-5-5'
    effort = 'high'
    kind = 'audit'
    wave = 23
    discussion = 'D#49'
    runtimeMode = 'full-access'
    status = 'running'
    verdict = 'pending'
    target_branch = 'feat/recurrence-starvation-smt-cms'
    target_commit = '96bae67466cfdf44501c0c54072473d507742f31'
    freeze_commit = 'bcac0d90046796f6ee15d39ee7446eb5045abab0'
    worktreePath = '/home/clresearch/.t3/worktrees/test-model-thing/feat-recurrence-starvat-bbafda09e8935990'
    updated_at = $now
    notes = 'Read-only VPS CPU audit of local feat/recurrence-starvation-smt-cms @ 96bae674 (freeze bcac0d90)'
  },
  @{
    id = 'VPS-W24-CODEX-NONDEGEN-STARVATION-SMT-D49'
    host = 'VPS'
    environmentId = 'f0a6662e-c1c4-40e0-a011-9cfe95483785'
    projectId = 'mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5'
    threadId = 'mcp:launch:cb39fb91dafed789ec9726d3cd998b51b7e35338438c423c32e2a26bb2e32357'
    link = '[VPS-W24-CODEX-NONDEGEN-STARVATION-SMT-D49: Wave 24 Partner D#49 Non-Degenerate (>=75% Zero-Delay) Titans Starvation, SMT & CMS-FFN Test](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:cb39fb91dafed789ec9726d3cd998b51b7e35338438c423c32e2a26bb2e32357)'
    provider = 'codex'
    model = 'gpt-6.2-sol'
    effort = 'xhigh'
    serviceTier = 'ultrafast'
    kind = 'experiment'
    wave = 24
    discussion = 'D#49'
    runtimeMode = 'full-access'
    status = 'running'
    verdict = 'pending'
    branch = 'feat/nondegen-starvation-smt-d49'
    baseRef = 'feat/recurrence-starvation-smt-cms'
    updated_at = $now
    notes = 'Wave 24 Partner D#49 non-degenerate >=75% 0/8-tok dev recall starvation + SMT/CMS-FFN test on fresh cohort (4101..4145)'
  },
  @{
    id = 'VPS-W24-CODEX-HYBRID-RECURRENT-ATTENTION-I48'
    host = 'VPS'
    environmentId = 'f0a6662e-c1c4-40e0-a011-9cfe95483785'
    projectId = 'mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5'
    threadId = 'mcp:launch:cb3e1edd0288bf8703c6ad307117e77831aa4e671a9a0d48f1543045b3b797d2'
    link = '[VPS-W24-CODEX-HYBRID-RECURRENT-ATTENTION-I48: Partner I#48/I#7 Hybrid Recurrent-Attention (GDN/TMT0 + Sliding-Window Attention) vs Pure Recurrent Stack](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:cb3e1edd0288bf8703c6ad307117e77831aa4e671a9a0d48f1543045b3b797d2)'
    provider = 'codex'
    model = 'gpt-6.2-sol'
    effort = 'xhigh'
    serviceTier = 'ultrafast'
    kind = 'experiment'
    wave = 24
    discussion = 'I#48/I#7'
    runtimeMode = 'full-access'
    status = 'running'
    verdict = 'pending'
    branch = 'feat/hybrid-recurrent-attention'
    baseRef = 'origin/feat/gdn-cms-block'
    updated_at = $now
    notes = 'Wave 24 I#48/I#7 parameter-matched 4-layer GDN/TMT0 + sliding-window causal attention vs pure recurrent stacks on fresh cohort (4201..4245)'
  },
  @{
    id = 'VPS-W24-CODEX-T4-3POINT-PROSE-ANCHOR'
    host = 'VPS'
    environmentId = 'f0a6662e-c1c4-40e0-a011-9cfe95483785'
    projectId = 'mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5'
    threadId = 'mcp:launch:7725ec508b768ec92041868886b2e32220dd21bdfa420af83efe10a6df9fd3c2'
    link = '[VPS-W24-CODEX-T4-3POINT-PROSE-ANCHOR: Wave 24 3-Point Interior Rate Grid & <=25KB Prose-Anchor T0->T4 TemporalWiki Stabilization](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:7725ec508b768ec92041868886b2e32220dd21bdfa420af83efe10a6df9fd3c2)'
    provider = 'codex'
    model = 'gpt-6.2-sol'
    effort = 'xhigh'
    serviceTier = 'ultrafast'
    kind = 'experiment'
    wave = 24
    runtimeMode = 'full-access'
    status = 'running'
    verdict = 'pending'
    branch = 'feat/temporal-wiki-t4-3point-prose'
    baseRef = 'feat/temporal-wiki-multi-shift-t4'
    updated_at = $now
    notes = 'Wave 24 3-pt {0.003,0.006,0.012} LR grid + <=25KB prose-anchor + equal-weight control for T0->T4 TemporalWiki on fresh cohort (4301..4345)'
  },
  @{
    id = 'R-REAUDIT-CLAUDE-MLX-MAXSIM-PROSE-ROUTER'
    host = 'R'
    environmentId = 'b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7'
    projectId = 'mcp:cc82f554-d95b-4219-80af-a4d340f520d4'
    threadId = 'mcp:launch:bcd09c314072a3f0c7233ad1b5946e784851778b4a9c540fabcdddc7e4c74bea'
    link = '[R-REAUDIT-CLAUDE-MLX-MAXSIM-PROSE-ROUTER: Final Read-Only Re-Audit of Remediation 799c823 (src/ Freeze a97cfc4)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:bcd09c314072a3f0c7233ad1b5946e784851778b4a9c540fabcdddc7e4c74bea)'
    provider = 'claudeAgent'
    model = 'claude-sonnet-5-5'
    effort = 'high'
    kind = 'audit'
    wave = 23
    runtimeMode = 'full-access'
    status = 'running'
    verdict = 'pending'
    target_branch = 'feat/mlx-metal-maxsim-prose-router'
    target_commit = '799c823ef884863cbc3d89dfc31dd4c34b4aaa0f'
    freeze_commit = 'a97cfc4056a71937e48fd7a2245170dd05cb07bd'
    updated_at = $now
    notes = 'Final read-only Host R CPU re-audit of remediation 799c823e preserving src/ freeze a97cfc40'
  },
  @{
    id = 'R-W23-FIX-MLX-STRONG-T0-TEMPORAL-WIKI'
    host = 'R'
    environmentId = 'b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7'
    projectId = 'mcp:cc82f554-d95b-4219-80af-a4d340f520d4'
    threadId = 'mcp:launch:506e0bf581856035041784d79c6a157f06931525dd274524238554ef2d6a70b1'
    link = '[R-W23-FIX-MLX-STRONG-T0-TEMPORAL-WIKI: Fix Off-Metal Marker Test & Close Claude M1 & L1-L3 Preserving src/ Freeze 32467c1](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:506e0bf581856035041784d79c6a157f06931525dd274524238554ef2d6a70b1)'
    provider = 'codex'
    model = 'gpt-6.2-sol'
    effort = 'high'
    serviceTier = 'ultrafast'
    kind = 'remediation'
    wave = 23
    runtimeMode = 'full-access'
    status = 'running'
    verdict = 'pending'
    branch = 'feat/mlx-metal-strong-t0-fix'
    target_branch = 'feat/mlx-metal-strong-t0-temporal-wiki'
    baseRef = 'origin/feat/mlx-metal-strong-t0-temporal-wiki'
    freeze_commit = '32467c134ae984dc53c2a80e52b6a272a4c4a303'
    updated_at = $now
    notes = 'Fix test_held_out_marker_rejects_a_second_attempt off-Metal (M1) & close L1-L3 in docs preserving src/ freeze 32467c13'
  },
  @{
    id = 'R-AUDIT-CLAUDE-R10-STABILITY-MULTITOKEN'
    host = 'R'
    environmentId = 'b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7'
    projectId = 'mcp:cc82f554-d95b-4219-80af-a4d340f520d4'
    threadId = 'mcp:launch:759ea2ae0897d4b9d62fb74b6a2fd9c85466bd9d1d5aa1bc0a1d409c761741e6'
    link = '[R-AUDIT-CLAUDE-R10-STABILITY-MULTITOKEN: Read-Only Cross-Family Audit of Seed-Stable R10 Content Gate f89cffb (Freeze 86e04a3)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:759ea2ae0897d4b9d62fb74b6a2fd9c85466bd9d1d5aa1bc0a1d409c761741e6)'
    provider = 'claudeAgent'
    model = 'claude-sonnet-5-5'
    effort = 'high'
    kind = 'audit'
    wave = 21
    runtimeMode = 'full-access'
    status = 'running'
    verdict = 'pending'
    target_branch = 'feat/jack-r10-stability-multitoken'
    target_commit = 'f89cffb3df6e94aad237541c824322a8c8a5f6c3'
    freeze_commit = '86e04a3f6764be1b6d11a44871539fb586f7921f'
    updated_at = $now
    notes = 'Read-only Host R CPU audit of origin/feat/jack-r10-stability-multitoken @ f89cffb3 (freeze 86e04a3f)'
  },
  @{
    id = 'R-AUDIT-CLAUDE-BPE-PROSE-GENERAL-CONFLICT'
    host = 'R'
    environmentId = 'b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7'
    projectId = 'mcp:cc82f554-d95b-4219-80af-a4d340f520d4'
    threadId = 'mcp:launch:6f73165d7cbcfcb4aa015b0a3d397117583c8d1863c5bf7f368409fac84e0dbf'
    link = '[R-AUDIT-CLAUDE-BPE-PROSE-GENERAL-CONFLICT: Read-Only Cross-Family Audit of General BPE Prose R11 Gate 6db8108 (Freeze 57dd06b)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:6f73165d7cbcfcb4aa015b0a3d397117583c8d1863c5bf7f368409fac84e0dbf)'
    provider = 'claudeAgent'
    model = 'claude-sonnet-5-5'
    effort = 'high'
    kind = 'audit'
    wave = 22
    runtimeMode = 'full-access'
    status = 'running'
    verdict = 'pending'
    target_branch = 'feat/jack-bpe-prose-general-conflict'
    target_commit = '6db8108d0136267db7bafbd0c82a18f85b38fecb'
    freeze_commit = '57dd06b8134244d00d1d5f2a39918101dbfb917b'
    updated_at = $now
    notes = 'Read-only Host R CPU audit of origin/feat/jack-bpe-prose-general-conflict @ 6db8108d (freeze 57dd06b8)'
  },
  @{
    id = 'R-AUDIT-CLAUDE-ADAPTER-OOD-NEAR-COLLISION'
    host = 'R'
    environmentId = 'b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7'
    projectId = 'mcp:cc82f554-d95b-4219-80af-a4d340f520d4'
    threadId = 'mcp:launch:b82a470ac0e57d3abf6ffb0027ba1050290e4892d04f85f6ddd3c4fa8079ca68'
    link = '[R-AUDIT-CLAUDE-ADAPTER-OOD-NEAR-COLLISION: Read-Only Cross-Family Audit of Adapter OOD Margin Calibration 23e0cc8 (Freeze 95d9028)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:b82a470ac0e57d3abf6ffb0027ba1050290e4892d04f85f6ddd3c4fa8079ca68)'
    provider = 'claudeAgent'
    model = 'claude-sonnet-5-5'
    effort = 'high'
    kind = 'audit'
    wave = 22
    runtimeMode = 'full-access'
    status = 'running'
    verdict = 'pending'
    target_branch = 'feat/adapter-ood-margin-near-collision'
    target_commit = '23e0cc88434f92816bee3528a94427f1076287c8'
    freeze_commit = '95d9028872ccce7f503218e97a13d5697837c61f'
    updated_at = $now
    notes = 'Read-only Host R CPU audit of origin/feat/adapter-ood-margin-near-collision @ 23e0cc88 (freeze 95d90288)'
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
