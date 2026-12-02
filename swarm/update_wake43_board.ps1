$ErrorActionPreference = 'Stop'
$boardPath = 'C:\Users\15126\test-model-thing-ops\swarm\SWARM-BOARD.jsonl'
$utf8NoBom = [System.Text.UTF8Encoding]::new($false)
$lines = [System.IO.File]::ReadAllLines($boardPath, $utf8NoBom)
Add-Type -AssemblyName System.Web.Extensions
$ser = [System.Web.Script.Serialization.JavaScriptSerializer]::new()

$updates = @{
  'R-REAUDIT-CLAUDE-BPE-PROSE-GENERAL-CONFLICT' = @{
    status = 'completed'
    verdict = 'APPROVED (0/0/0/0; PR Draft #92)'
    pytest = '141 passed in 480.62s (0:08:00) Host R WSL1 CPU'
    pr_draft = 'swarm/pr-drafts/92-jack-bpe-prose-general-conflict.md'
    notes = 'Final Claude re-audit APPROVED (0 Crit/High/Med/Low): 141 passed in 480.62s (0:08:00), HEAD a051b510, 0B src/ test/ diff vs freeze 57dd06b, M1 & L1-L3 closed -> PR Draft #92'
    updated_at = '2026-12-02T01:42:38Z'
  }
  'R-W22-CODEX-BPE-PROSE-GENERAL-CONFLICT' = @{
    verdict = 'APPROVED (0/0/0/0; PR Draft #92)'
    pr_draft = 'swarm/pr-drafts/92-jack-bpe-prose-general-conflict.md'
    updated_at = '2026-12-02T01:42:38Z'
  }
  'R-W24-FIX-BPE-PROSE-GENERAL-CONFLICT' = @{
    verdict = 'APPROVED (0/0/0/0; PR Draft #92)'
    pr_draft = 'swarm/pr-drafts/92-jack-bpe-prose-general-conflict.md'
    updated_at = '2026-12-02T01:42:38Z'
  }
  'R-REAUDIT-CLAUDE-UNIFIED-CL-SUITE-V4' = @{
    status = 'completed'
    verdict = 'APPROVED (0 blocking; PR Draft #93)'
    pytest = '269 passed in 177.90s (0:02:57) Host R WSL1 CPU'
    pr_draft = 'swarm/pr-drafts/93-integrated-cl-suite-v4-selective-lwf.md'
    notes = 'Final Claude re-audit APPROVED (0 blocking): 269 passed in 177.90s (0:02:57), 0 PS parser errors, HEAD 35d5500a, 0B src/ test/ diff vs freeze 61527b1, M1 & L1-L4 closed -> PR Draft #93'
    updated_at = '2026-12-02T01:49:28Z'
  }
  'R-W21-CODEX-UNIFIED-CL-SUITE-V4' = @{
    verdict = 'APPROVED (0 blocking; PR Draft #93)'
    pr_draft = 'swarm/pr-drafts/93-integrated-cl-suite-v4-selective-lwf.md'
    updated_at = '2026-12-02T01:49:28Z'
  }
  'R-W24-RESCUE-GROK-UNIFIED-CL-SUITE-V4' = @{
    verdict = 'APPROVED (0 blocking; PR Draft #93)'
    pr_draft = 'swarm/pr-drafts/93-integrated-cl-suite-v4-selective-lwf.md'
    updated_at = '2026-12-02T01:49:28Z'
  }
  'R-REAUDIT-CLAUDE-R10-STABILITY-MULTITOKEN' = @{
    status = 'completed'
    verdict = 'PASS WITH FINDINGS (0 blockers; PR Draft #94)'
    pytest = '120 passed in 367.81s (0:06:07) Host R WSL1 CPU'
    pr_draft = 'swarm/pr-drafts/94-jack-r10-stability-multitoken.md'
    notes = 'Final Claude re-audit PASS WITH FINDINGS (0 blockers): 120 passed in 367.81s (0:06:07), HEAD 90ea6860, 0B src/ test/ diff vs freeze 86e04a3, 84 table lines & 97 SHA-256 unchanged, M1/M2 & L1-L3 accurately framed -> PR Draft #94'
    updated_at = '2026-12-02T01:52:36Z'
  }
  'R-W21-CODEX-R10-STABILITY-MULTITOKEN' = @{
    verdict = 'PASS WITH FINDINGS (0 blockers; PR Draft #94)'
    pr_draft = 'swarm/pr-drafts/94-jack-r10-stability-multitoken.md'
    updated_at = '2026-12-02T01:52:36Z'
  }
  'R-W24-RESCUE-HYDROGEN-R10-STABILITY-DOCS' = @{
    verdict = 'PASS WITH FINDINGS (0 blockers; PR Draft #94)'
    pr_draft = 'swarm/pr-drafts/94-jack-r10-stability-multitoken.md'
    updated_at = '2026-12-02T01:52:36Z'
  }
  'R-W24-RESCUE-CLAUDE-BPE-REV-AWARE-R8' = @{
    status = 'completed'
    target_commit = '83d78608779934d65c4825b7ea23bae30d6aac1a'
    freeze_commit = 'd0d4a6a19c981c6bb016b82d628a02d158106839'
    pytest = '152 passed in 292.99s Host R WSL1 CPU'
    verdict = 'completed -> cross-family Grok audit R-AUDIT-GROK-BPE-REV-AWARE-R8 active'
    notes = 'Pushed 83d78608 over freeze d0d4a6a1 (0B src/ test/ diff, 152 passed in 292.99s); R11 beat R8-RevAware +19..+36 pp in 3 clean regimes (2/6 Holm) with 55.6-60.6% obsolete answers & -9.7 pp unchanged drop, 0/38 IFR Holm-sig, R11 broke on stripped/false-high metadata -> Grok audit & Wave 25 R-W25-CLAUDE-BPE-UNLEARNING-TRUST-GATE launched'
    updated_at = '2026-12-02T01:48:12Z'
  }
  'R-W24-CLAUDE-ADAPTER-OOD-NEGATIVE-MARGIN-V2' = @{
    status = 'completed'
    target_commit = '5fd388b0f3a7755863962a6981c02dcfb98b44c8'
    freeze_commit = 'd44391dc5079f8bafcdcae5b14af9ac6ec0f461d'
    pytest = '326 passed, 19 skipped in 233.58s Host R WSL1 CPU'
    verdict = 'completed -> cross-family Hydrogen audit R-AUDIT-HYDROGEN-ADAPTER-OOD-V2 active'
    notes = 'Pushed 5fd388b0 over freeze d44391dc (0B src/ test/ diff, 326 passed 19 skipped in 233.58s, 5 .local ancestors disclosed); exact 0.0 detach over 448 probes/seed; new_read trained-OOD 0.80 & bg 0.97 AUROC but failed near-collision (AUPRC -0.079, 0/96 paraphrase); forced recall 80/96 > LwF 62/96 (+18.75 pp) -> Hydrogen audit active'
    updated_at = '2026-12-02T01:45:10Z'
  }
  'VPS-W24-RESCUE-CLAUDE-NONDEGEN-D49' = @{
    status = 'completed'
    target_commit = 'db0b72aac01e6e35b572e4d3948f6c9693744d95'
    freeze_commit = '794bd105d8ccd20caaeea8018f8342daf19e965a'
    pytest = '308 passed in 293.11s VPS CPU'
    verdict = 'completed local-only (ceiling-saturated >=99.5%; Wave 25 hard-span active)'
    notes = 'Committed db0b72aa over freeze 794bd105 (0B src/ test/ diff, 308 passed in 293.11s); held-out 4101..4145 ceiling-saturated (11/14 >=99.5%, 0/59 Holm, min raw p=0.071); GDN mix raised local residual norm +0.74/+0.69 without reducing Titans read norm; local-only awaiting VPS push creds -> Wave 25 R-W25-CLAUDE-D49-HARD-SPAN-STARVATION launched'
    updated_at = '2026-12-02T01:55:04Z'
  }
  'VPS-W24-RESCUE-CLAUDE-D47-DILOCO' = @{
    status = 'completed'
    target_commit = '944563b'
    freeze_commit = '9bfb6330a53f39826bef7f9551461eb8521e9e51'
    pytest = '128 passed in 9.88s VPS CPU'
    verdict = 'completed local-only (40/40 attacker reject; 0 compression Holm-sig)'
    notes = 'Committed 944563b over freeze 9bfb6330 (0B src/ test/ diff, 128 passed in 9.88s, held-out 1084s on 4001..4045); 3+3/2+4 matched single-node fp32 BPB; gdn int8 3.76x & int4 6.4x smaller; tmt0 2+4 +31% bytes from trace rows; Byzantine filter 40/40 attacker reject (0 honest); local-only awaiting VPS push creds & cross-family audit'
    updated_at = '2026-12-02T01:54:38Z'
  }
  'VPS-W24-RESCUE-CLAUDE-I48-HYBRID-ATTN' = @{
    status = 'completed'
    target_commit = '32478145f020707caf10f19266b54c60602d1af4'
    freeze_commit = 'da29b879f067fea1bef466df66c219329453d460'
    pytest = '134 passed in 8.07s VPS CPU'
    verdict = 'completed local-only (near-chance 0.23-0.31 recall; Wave 25 Neon active)'
    notes = 'Committed 32478145 over freeze da29b879 (0B src/ test/ diff, 134 passed in 8.07s, held-out 5201..5245); recall 0.23-0.31 near 0.25 chance; CMS lowest mean score 2.448; TMT0x3+attn -0.58 (4/5 seeds); local-only awaiting VPS push creds -> Wave 25 R-W25-NEON-I48-HYBRID-RECALL-HEADROOM launched'
    updated_at = '2026-12-02T01:38:39Z'
  }
  'VPS-W24-RESCUE-CLAUDE-T4-3POINT-PROSE' = @{
    status = 'completed'
    target_commit = 'e0d4e84439eb1965650fc4abba1170f83ac532a5'
    freeze_commit = '2ddfb5abe6421946bf778dbc3f57ea6d80d704cb'
    pytest = '152 passed in 210.73s (0:03:30) VPS CPU'
    verdict = 'completed local-only (prose-anchor +4.74 pp Holm p=1, hurt unseen BPB -> Wave 25 KL active)'
    notes = 'Committed e0d4e844 over freeze 2ddfb5ab (0B src/ test/ diff, 152 passed in 210.73s); T4 macro Orig 53.18%, EqWeight 57.14%, ProseAnchor 57.92% (+4.74 pp Holm p=1) but CE prose-anchor raised unseen BPB 7.046 vs 5.256 (Holm p=0.003 T2) & hit 0.012 rate ceiling; local-only -> Wave 25 VPS-W25-CLAUDE-T4-KL-ANCHOR-V2 launched'
    updated_at = '2026-12-02T01:55:57Z'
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
    id = 'R-AUDIT-GROK-BPE-REV-AWARE-R8'
    wave = 24
    host = 'R'
    environmentId = 'b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7'
    projectId = 'mcp:cc82f554-d95b-4219-80af-a4d340f520d4'
    provider = 'cursor'
    model = 'grok-4.7'
    effort = 'medium'
    runtimeMode = 'full-access'
    kind = 'audit'
    status = 'running'
    verdict = 'pending'
    target_branch = 'feat/jack-bpe-rev-aware-r8-control'
    target_commit = '83d78608779934d65c4825b7ea23bae30d6aac1a'
    freeze_commit = 'd0d4a6a19c981c6bb016b82d628a02d158106839'
    threadId = 'mcp:launch:a3ae787bbaac8e06309053e4cbd98cbacc828040a54b8c98563f072a1ddcb87d'
    link = '[R-AUDIT-GROK-BPE-REV-AWARE-R8: Read-Only Cross-Family Audit of Wave 24 Revision-Aware R8 Control 83d7860 (Freeze d0d4a6a)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:a3ae787bbaac8e06309053e4cbd98cbacc828040a54b8c98563f072a1ddcb87d)'
    updated_at = '2026-12-02T02:03:45Z'
    notes = 'Cross-family read-only Cursor Grok 4.7 audit of Wave 24 revision-aware R8 control 83d78608 preserving freeze d0d4a6a1'
  },
  [ordered]@{
    id = 'R-AUDIT-HYDROGEN-ADAPTER-OOD-V2'
    wave = 24
    host = 'R'
    environmentId = 'b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7'
    projectId = 'mcp:cc82f554-d95b-4219-80af-a4d340f520d4'
    provider = 'antigravity'
    model = 'gemini-4-hydrogen'
    effort = 'medium'
    runtimeMode = 'full-access'
    kind = 'audit'
    status = 'running'
    verdict = 'pending'
    target_branch = 'feat/adapter-ood-negative-margin-v2'
    target_commit = '5fd388b0f3a7755863962a6981c02dcfb98b44c8'
    freeze_commit = 'd44391dc5079f8bafcdcae5b14af9ac6ec0f461d'
    threadId = 'mcp:launch:7220ad290a7165b7808d60b4c016513d9d7e2421e1def57e9a4d828e131625ac'
    link = '[R-AUDIT-HYDROGEN-ADAPTER-OOD-V2: Read-Only Cross-Family Audit of Wave 24 Negative-Margin OOD & Adapter Recall 5fd388b (Freeze d44391d)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:7220ad290a7165b7808d60b4c016513d9d7e2421e1def57e9a4d828e131625ac)'
    updated_at = '2026-12-02T02:03:52Z'
    notes = 'Cross-family read-only Antigravity Gemini 4 Hydrogen audit of Wave 24 adapter OOD v2 5fd388b0 preserving freeze d44391dc'
  },
  [ordered]@{
    id = 'R-W25-CLAUDE-BPE-UNLEARNING-TRUST-GATE'
    wave = 25
    host = 'R'
    environmentId = 'b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7'
    projectId = 'mcp:cc82f554-d95b-4219-80af-a4d340f520d4'
    provider = 'claudeAgent'
    model = 'claude-sonnet-5-5'
    effort = 'high'
    runtimeMode = 'full-access'
    kind = 'experiment'
    status = 'running'
    verdict = 'pending'
    target_branch = 'feat/bpe-unlearning-trust-gate'
    baseRef = 'origin/feat/jack-bpe-rev-aware-r8-control'
    threadId = 'mcp:launch:184c90bf2853cb5bd5840d7945fd513af44494e1e7f72dad2b0402691a23d204'
    link = '[R-W25-CLAUDE-BPE-UNLEARNING-TRUST-GATE: Wave 25 Active Unlearning of Obsolete BPE Revisions & Rollback-Safe Metadata Quorum Gate](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:184c90bf2853cb5bd5840d7945fd513af44494e1e7f72dad2b0402691a23d204)'
    updated_at = '2026-12-02T02:03:56Z'
    notes = 'Wave 25 active obsolete-value unlearning & multi-jump/spoof-resilient metadata quorum gate R12-TrustUnlearn on seeds 7101..7145'
  },
  [ordered]@{
    id = 'R-W25-CLAUDE-D49-HARD-SPAN-STARVATION'
    wave = 25
    host = 'R'
    environmentId = 'b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7'
    projectId = 'mcp:cc82f554-d95b-4219-80af-a4d340f520d4'
    provider = 'claudeAgent'
    model = 'claude-sonnet-5-5'
    effort = 'high'
    runtimeMode = 'full-access'
    kind = 'experiment'
    status = 'running'
    verdict = 'pending'
    discussion = 'D#49'
    target_branch = 'feat/d49-hard-span-starvation'
    baseRef = 'origin/feat/gdn-cms-block'
    threadId = 'mcp:launch:62aa1e4a79fda421117adc22e747cc1d46df4c46273bb1aeef3adfa1e17d22a8'
    link = '[R-W25-CLAUDE-D49-HARD-SPAN-STARVATION: Partner D#49 Non-Saturating Hard-Span Recurrence Starvation (GDN vs TMT0 vs SMT vs CMS-FFN)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:62aa1e4a79fda421117adc22e747cc1d46df4c46273bb1aeef3adfa1e17d22a8)'
    updated_at = '2026-12-02T02:03:55Z'
    notes = 'Partner D#49 Wave 25 non-saturating hard-span starvation (50-82% interior dev target for gdn) on seeds 7201..7245'
  },
  [ordered]@{
    id = 'R-W25-NEON-I48-HYBRID-RECALL-HEADROOM'
    wave = 25
    host = 'R'
    environmentId = 'b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7'
    projectId = 'mcp:cc82f554-d95b-4219-80af-a4d340f520d4'
    provider = 'antigravity'
    model = 'gemini-4-neon'
    effort = 'high'
    runtimeMode = 'full-access'
    kind = 'experiment'
    status = 'running'
    verdict = 'pending'
    discussion = 'I#48/I#7'
    target_branch = 'feat/i48-hybrid-recall-headroom'
    baseRef = 'origin/feat/gdn-cms-block'
    threadId = 'mcp:launch:149b130897c6bd1a5cf7e4778e7f7a3e3b65ddb29b32846645dc6ee589d5c501'
    link = '[R-W25-NEON-I48-HYBRID-RECALL-HEADROOM: Partner I#48/I#7 Non-Chance Hybrid Recurrent-Attention vs Pure Recurrent & CMS Stack](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:149b130897c6bd1a5cf7e4778e7f7a3e3b65ddb29b32846645dc6ee589d5c501)'
    updated_at = '2026-12-02T02:03:51Z'
    notes = 'Partner I#48/I#7 Wave 25 calibrated non-chance (>=65% dev recall) CausalSWABlock mixed vs pure TMT0/GDN/CMS stacks on seeds 7301..7345'
  },
  [ordered]@{
    id = 'VPS-W25-CLAUDE-T4-KL-ANCHOR-V2'
    wave = 25
    host = 'VPS'
    environmentId = 'f0a6662e-c1c4-40e0-a011-9cfe95483785'
    projectId = 'mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5'
    provider = 'claudeAgent'
    model = 'claude-sonnet-5-5'
    effort = 'high'
    runtimeMode = 'full-access'
    kind = 'experiment'
    status = 'running'
    verdict = 'pending'
    target_branch = 'feat/temporal-wiki-t4-kl-anchor-v2'
    baseRef = 'feat/temporal-wiki-t4-3point-prose'
    threadId = 'mcp:launch:aa42e3fcac01373975979b5ddf4c85822035fae077a0eb5793b6e421d85e7de4'
    link = '[VPS-W25-CLAUDE-T4-KL-ANCHOR-V2: Wave 25 Upper-Interior Rate Grid & T0-Logit KL Prose Anchor T0->T4](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:aa42e3fcac01373975979b5ddf4c85822035fae077a0eb5793b6e421d85e7de4)'
    updated_at = '2026-12-02T02:03:47Z'
    notes = 'Wave 25 VPS expanded upper-interior rate grid (0.006..0.024) & T0-logit KL prose anchor on <=25KB memory budget across seeds 7401..7445'
  }
)

foreach ($nr in $newRows) {
  $out.Add($ser.Serialize($nr))
}

[System.IO.File]::WriteAllLines($boardPath, $out, $utf8NoBom)
Write-Output ("UPDATED_BOARD ROWS=" + $out.Count)
