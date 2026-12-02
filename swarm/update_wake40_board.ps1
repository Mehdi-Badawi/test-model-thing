$ErrorActionPreference = 'Stop'
$boardPath = 'C:\Users\15126\test-model-thing-ops\swarm\SWARM-BOARD.jsonl'
$utf8NoBom = [System.Text.UTF8Encoding]::new($false)
$lines = [System.IO.File]::ReadAllLines($boardPath, $utf8NoBom)
Add-Type -AssemblyName System.Web.Extensions
$ser = [System.Web.Script.Serialization.JavaScriptSerializer]::new()

$updates = @{
  'R-REAUDIT-CLAUDE-MLX-STRONG-T0-TEMPORAL-WIKI' = @{
    status = 'completed'
    verdict = 'APPROVED (0/0/0/0; PR Draft #90)'
    pytest = '294 passed in 298.99s (0:04:58) Host R WSL1 CPU'
    notes = 'Final Claude re-audit APPROVED (0 Crit/High/Med/Low): 294 passed in 298.99s (0:04:58) with Host R MLX CPU compile env vars, clean 229a530, 0B src/ diff vs 32467c1 -> PR Draft #90'
    updated_at = '2026-12-02T00:48:47Z'
  }
  'MAC-W20-CODEX-MLX-STRONG-T0-TEMPORAL-WIKI' = @{
    verdict = 'APPROVED (0/0/0/0; PR Draft #90)'
    updated_at = '2026-12-02T00:48:47Z'
  }
  'R-W23-FIX-MLX-STRONG-T0-TEMPORAL-WIKI' = @{
    verdict = 'APPROVED (0/0/0/0; PR Draft #90)'
    updated_at = '2026-12-02T00:48:47Z'
  }
  'MAC-W24-CODEX-MLX-MOE-TRACES-V2' = @{
    status = 'completed'
    target_commit = '9ded5a8d1c08b4f21d9b66df69d76b1ea47213ea'
    freeze_commit = '7fcaf4c510b7a9f2e769d879bf7809fec7e8ef33'
    verdict = 'PASS (0/0/1/2; PR Draft #91)'
    notes = '108/108 held-out rows on (2201, 2212, 2223), gather_mm B=64 105,351 tok/s (~9x v1; 227/227 contended, below 246,899/175,563 dense), 0 exact/AST at 128 updates, 324 passed Metal + CPU; audited PASS (0/0/1/2) by R-AUDIT-CLAUDE-MLX-MOE-TRACES-V2 -> PR Draft #91'
    updated_at = '2026-12-02T00:50:08Z'
  }
  'R-W24-FIX-BPE-PROSE-GENERAL-CONFLICT' = @{
    status = 'completed'
    target_commit = 'a051b5108fdb73b0b8fcd600257fd9068ed2b97a'
    verdict = 'remediated (141 passed in 541.74s) -> re-audit active'
    notes = 'Docs-only M1 & L1-L3 remediation pushed a051b510 to origin/feat/jack-bpe-prose-general-conflict, 0B src/ test/ diff vs 57dd06b, 141 passed in 541.74s (0:09:01) -> final Claude re-audit R-REAUDIT-CLAUDE-BPE-PROSE-GENERAL-CONFLICT active'
    updated_at = '2026-12-02T00:40:26Z'
  }
  'R-W22-CODEX-BPE-PROSE-GENERAL-CONFLICT' = @{
    target_commit = 'a051b5108fdb73b0b8fcd600257fd9068ed2b97a'
    verdict = 'remediated a051b51 -> final re-audit active'
    updated_at = '2026-12-02T00:40:26Z'
  }
  'MAC-W23-CODEX-MLX-ROBIN-FUNCTION-RECALL' = @{
    status = 'failed'
    freeze_commit = 'b5cc1b62d302baa3e1370a48081d16db6f42d5af'
    verdict = 'failed (Codex weekly quota 00:41:17Z; 1,176.93s held-out + docs uncommitted on MacBook Air)'
    notes = 'Finished 1,176.93s Metal held-out (25 configs, exact 0.0 detach, 97.5%@256 / 92.5%@512 text indexes, 100% Robin parser-backed write rule) & drafted docs/mlx-robin-function-recall.md before Codex quota hit; uncommitted on MacBook Air awaiting claude auth login or Codex credits'
    updated_at = '2026-12-02T00:41:17Z'
  }
  'R-W23-FIX-UNIFIED-CL-SUITE-V4' = @{
    status = 'failed'
    verdict = 'failed (Codex weekly quota exhausted) -> rescued by R-W24-RESCUE-GROK-UNIFIED-CL-SUITE-V4'
    notes = 'Docs & launcher edits written in worktree before Codex quota hit -> rescued via existing_worktree by R-W24-RESCUE-GROK-UNIFIED-CL-SUITE-V4'
    updated_at = '2026-12-02T00:41:30Z'
  }
  'R-W24-FIX-R10-STABILITY-MULTITOKEN' = @{
    status = 'failed'
    verdict = 'failed (Codex weekly quota 00:41:28Z) -> rescued by R-W24-RESCUE-HYDROGEN-R10-STABILITY-DOCS'
    notes = 'Docs-only M1-M2 & L1-L3 edits written (84 table lines & 97 SHA-256 intact) before Codex quota hit -> rescued via existing_worktree by R-W24-RESCUE-HYDROGEN-R10-STABILITY-DOCS'
    updated_at = '2026-12-02T00:41:28Z'
  }
  'R-W24-CODEX-BPE-REV-AWARE-R8-CONTROL' = @{
    status = 'failed'
    freeze_commit = 'd0d4a6a19c981c6bb016b82d628a02d158106839'
    verdict = 'failed (Codex weekly quota; freeze d0d4a6a + live held-out) -> rescued by R-W24-RESCUE-CLAUDE-BPE-REV-AWARE-R8'
    notes = 'Freeze d0d4a6a1 committed and background held-out active before Codex quota hit -> rescued via existing_worktree by R-W24-RESCUE-CLAUDE-BPE-REV-AWARE-R8'
    updated_at = '2026-12-02T00:47:00Z'
  }
  'R-W24-CODEX-R10-FACTORED-ABLATION-CADENCE' = @{
    status = 'failed'
    verdict = 'failed (Codex weekly quota 00:41:23Z) -> rescued by R-W24-RESCUE-GROK-R10-FACTORED-ABLATION'
    notes = 'Hit Codex quota during dev calibration matrix -> rescued via existing_worktree by R-W24-RESCUE-GROK-R10-FACTORED-ABLATION'
    updated_at = '2026-12-02T00:41:23Z'
  }
  'VPS-W23-CODEX-DILOCO-HETEROGENEOUS-CHAIN' = @{
    status = 'failed'
    verdict = 'failed (Codex weekly quota 00:43:33Z) -> rescued by VPS-W24-RESCUE-CLAUDE-D47-DILOCO'
    notes = 'Preflight review done before Codex quota hit -> rescued via existing_worktree by VPS-W24-RESCUE-CLAUDE-D47-DILOCO'
    updated_at = '2026-12-02T00:43:33Z'
  }
  'VPS-W24-CODEX-NONDEGEN-STARVATION-SMT-D49' = @{
    status = 'failed'
    verdict = 'failed (Codex weekly quota 00:43:32Z; dev gate & freeze 794bd105d8cc done) -> rescued by VPS-W24-RESCUE-CLAUDE-NONDEGEN-D49'
    notes = 'Dev gate 100% live recall & clean freeze 794bd105d8cc (308 passed) done before Codex quota hit -> rescued via existing_worktree by VPS-W24-RESCUE-CLAUDE-NONDEGEN-D49'
    updated_at = '2026-12-02T00:43:32Z'
  }
  'VPS-W24-CODEX-D51-DIFFUSION-HIGH-POWER-N12' = @{
    status = 'failed'
    freeze_commit = '18eaa87beb129f8f1a7da6072dd19c0a26233320'
    verdict = 'failed (Codex weekly quota; freeze 18eaa87 & held-out 232/232 done) -> rescued by VPS-W24-RESCUE-CLAUDE-D51-HIGH-POWER'
    notes = 'Clean freeze 18eaa87b & 232/232 held-out finished right before/at Codex quota -> harvested & completed by VPS-W24-RESCUE-CLAUDE-D51-HIGH-POWER (e49288e)'
    updated_at = '2026-12-02T00:43:00Z'
  }
  'VPS-W24-CODEX-T4-3POINT-PROSE-ANCHOR' = @{
    status = 'failed'
    verdict = 'failed (Codex weekly quota 00:41:59Z; 152 tests & dev panel done) -> rescued by VPS-W24-RESCUE-CLAUDE-T4-3POINT-PROSE'
    notes = '152 tests & dev panel done before Codex quota hit -> rescued via existing_worktree by VPS-W24-RESCUE-CLAUDE-T4-3POINT-PROSE'
    updated_at = '2026-12-02T00:41:59Z'
  }
  'VPS-W24-CODEX-KG-MEMORY-ROUTING-I15' = @{
    status = 'failed'
    verdict = 'failed (Codex weekly quota 00:41:10Z; 119 tests & fairness review done) -> rescued by VPS-W24-RESCUE-CLAUDE-I15-KG-PPR'
    notes = '119 tests & adversarial fairness review done at 00:40:27Z before Codex quota hit -> rescued via existing_worktree by VPS-W24-RESCUE-CLAUDE-I15-KG-PPR'
    updated_at = '2026-12-02T00:41:10Z'
  }
  'VPS-W24-CODEX-HYBRID-RECURRENT-ATTENTION-I48' = @{
    status = 'failed'
    verdict = 'failed (Codex weekly quota 00:41:09Z; causality/parity tests done) -> rescued by VPS-W24-RESCUE-CLAUDE-I48-HYBRID-ATTN'
    notes = 'Causality/parity tests & CLI mixed-stack training passed before Codex quota hit -> rescued via existing_worktree by VPS-W24-RESCUE-CLAUDE-I48-HYBRID-ATTN'
    updated_at = '2026-12-02T00:41:09Z'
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
    id = 'MAC-W24-CODEX-MLX-MAXSIM-RECALL-OOD-V2'
    wave = 24
    host = 'MAC'
    environmentId = '96b0305f-4135-48fe-b9c5-766041200d08'
    projectId = 'mcp:9809a8a2-e205-4373-863d-709b05d46c44'
    provider = 'codex'
    model = 'gpt-6.1-terra'
    effort = 'high'
    runtimeMode = 'full-access'
    kind = 'experiment'
    status = 'failed'
    verdict = 'failed (Codex weekly quota on launch 00:43:41Z, reset Dec 7th 2026)'
    target_branch = 'feat/mlx-metal-maxsim-recall-ood-v2'
    baseRef = 'origin/feat/mlx-metal-maxsim-prose-router'
    threadId = 'mcp:launch:3bc2bf59cade12ead243c1ffc6174f158e454611643e840aa9426e0f431a47fa'
    link = '[MAC-W24-CODEX-MLX-MAXSIM-RECALL-OOD-V2: Wave 24 Metal MaxSim Multi-Token Recall Closure & Negative-Margin Near-Collision OOD Rejector](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:launch:3bc2bf59cade12ead243c1ffc6174f158e454611643e840aa9426e0f431a47fa)'
    updated_at = '2026-12-02T00:43:41Z'
    notes = 'Failed on launch from Codex global weekly usage limit (reset Dec 7th, 2026); Host R CPU continuation launched via R-W24-CLAUDE-ADAPTER-OOD-NEGATIVE-MARGIN-V2'
  },
  [ordered]@{
    id = 'R-AUDIT-CLAUDE-MLX-MOE-TRACES-V2'
    wave = 24
    host = 'R'
    environmentId = 'b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7'
    projectId = 'mcp:cc82f554-d95b-4219-80af-a4d340f520d4'
    provider = 'claudeAgent'
    model = 'claude-sonnet-5-5'
    effort = 'high'
    runtimeMode = 'full-access'
    kind = 'audit'
    status = 'completed'
    verdict = 'PASS (0/0/1/2; PR Draft #91)'
    discussion = 'D#41'
    target_branch = 'feat/mlx-moe-traces-coherence-v2'
    target_commit = '9ded5a8d1c08b4f21d9b66df69d76b1ea47213ea'
    freeze_commit = '7fcaf4c510b7a9f2e769d879bf7809fec7e8ef33'
    pytest = '324 passed in 269.61s (0:04:29) Host R WSL1 CPU'
    pr_draft = 'swarm/pr-drafts/91-mlx-moe-traces-coherence-v2-d41.md'
    threadId = 'mcp:launch:b85aca449efb18ead00715fb96d7ddb1ecadc990eaf743dd0d9f7d468a3fa968'
    link = '[R-AUDIT-CLAUDE-MLX-MOE-TRACES-V2: Read-Only Cross-Family Audit of Partner D#41 Vectorized MoE-for-Traces v2 9ded5a8 (Freeze 7fcaf4c)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:b85aca449efb18ead00715fb96d7ddb1ecadc990eaf743dd0d9f7d468a3fa968)'
    updated_at = '2026-12-02T00:50:08Z'
    notes = 'Cross-family read-only Claude audit PASS: 0 Crit/High, 1 Med (3 .local ancestors 84cfb17/f9e217d/e50a855 requiring owner squash pre-upstream), 2 Low (untracked runs/, prose dense baseline note), 324 passed in 269.61s Host R WSL1 CPU, 0B src/ test/ diff vs 7fcaf4c -> PR Draft #91'
  },
  [ordered]@{
    id = 'R-REAUDIT-CLAUDE-BPE-PROSE-GENERAL-CONFLICT'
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
    target_branch = 'feat/jack-bpe-prose-general-conflict'
    target_commit = 'a051b5108fdb73b0b8fcd600257fd9068ed2b97a'
    freeze_commit = '57dd06b8134244d00d1d5f2a39918101dbfb917b'
    threadId = 'mcp:launch:810f8e7cf80ec3adc9709f3c9178ca315f3cf632df0fc1ea8a2458f0226682ab'
    link = '[R-REAUDIT-CLAUDE-BPE-PROSE-GENERAL-CONFLICT: Final Read-Only Re-Audit of Docs Remediation a051b51 (Freeze 57dd06b)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:810f8e7cf80ec3adc9709f3c9178ca315f3cf632df0fc1ea8a2458f0226682ab)'
    updated_at = '2026-12-02T01:01:00Z'
    notes = 'Final read-only Host R CPU re-audit of docs-only remediation a051b510 preserving freeze 57dd06b'
  },
  [ordered]@{
    id = 'R-W24-RESCUE-GROK-UNIFIED-CL-SUITE-V4'
    wave = 24
    host = 'R'
    environmentId = 'b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7'
    projectId = 'mcp:cc82f554-d95b-4219-80af-a4d340f520d4'
    provider = 'cursor'
    model = 'grok-4.7'
    effort = 'high'
    runtimeMode = 'full-access'
    kind = 'remediation'
    status = 'running'
    verdict = 'pending'
    target_branch = 'feat/integrated-cl-suite-v4-selective-lwf'
    branch = 'feat/integrated-cl-suite-v4-fix'
    freeze_commit = '61527b1a0fbdc6e1ba543683ee470064c9f56e4e'
    threadId = 'mcp:launch:d6802f436fdb2c6ef47c81db61dd8528db19dfa15af4934f290b2dad0833c32e'
    link = '[R-W24-RESCUE-GROK-UNIFIED-CL-SUITE-V4: Rescue Docs & Launcher Remediation Preserving src/test Freeze 61527b1](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:d6802f436fdb2c6ef47c81db61dd8528db19dfa15af4934f290b2dad0833c32e)'
    updated_at = '2026-12-02T01:01:00Z'
    notes = 'Grok 4.7 existing_worktree rescue finishing launcher & docs remediation on feat/integrated-cl-suite-v4-fix (269 passed expected)'
  },
  [ordered]@{
    id = 'R-W24-RESCUE-HYDROGEN-R10-STABILITY-DOCS'
    wave = 24
    host = 'R'
    environmentId = 'b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7'
    projectId = 'mcp:cc82f554-d95b-4219-80af-a4d340f520d4'
    provider = 'antigravity'
    model = 'gemini-4-hydrogen'
    effort = 'medium'
    runtimeMode = 'full-access'
    kind = 'remediation'
    status = 'running'
    verdict = 'pending'
    target_branch = 'feat/jack-r10-stability-multitoken'
    branch = 'fix/jack-r10-stability-docs'
    freeze_commit = '86e04a3f6764be1b6d11a44871539fb586f7921f'
    threadId = 'mcp:launch:647ef9dc915c5b75f34d5224bb8a4ab592732e470f8e0568f2a9c35d7728080e'
    link = '[R-W24-RESCUE-HYDROGEN-R10-STABILITY-DOCS: Rescue Docs-Only Remediation of Claude M1-M2 & L1-L3 Preserving Freeze 86e04a3](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:647ef9dc915c5b75f34d5224bb8a4ab592732e470f8e0568f2a9c35d7728080e)'
    updated_at = '2026-12-02T01:01:00Z'
    notes = 'Gemini 4 Hydrogen existing_worktree rescue (ordinal:2) running synchronous 120-test WSL pytest & pushing docs remediation for feat/jack-r10-stability-multitoken'
  },
  [ordered]@{
    id = 'R-W24-RESCUE-CLAUDE-BPE-REV-AWARE-R8'
    wave = 24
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
    target_branch = 'feat/jack-bpe-rev-aware-r8-control'
    freeze_commit = 'd0d4a6a19c981c6bb016b82d628a02d158106839'
    threadId = 'mcp:launch:716edee5a85308d45954c1b4bbf764e17e1b80bc1647f76a3557d52d4b3520b7'
    link = '[R-W24-RESCUE-CLAUDE-BPE-REV-AWARE-R8: Rescue Held-Out Completion & Report on Freeze d0d4a6a](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:716edee5a85308d45954c1b4bbf764e17e1b80bc1647f76a3557d52d4b3520b7)'
    updated_at = '2026-12-02T01:01:00Z'
    notes = 'Claude existing_worktree rescue awaiting live background held-out (~50% done on freeze d0d4a6a1), then writing docs & pushing feat/jack-bpe-rev-aware-r8-control'
  },
  [ordered]@{
    id = 'R-W24-RESCUE-GROK-R10-FACTORED-ABLATION'
    wave = 24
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
    target_branch = 'feat/jack-r10-factored-ablation-cadence'
    threadId = 'mcp:launch:9b18af22ed4821c7345f0b1dad0e2fe26b2e8d06fe93e10aa5d4d2e7faa9862c'
    link = '[R-W24-RESCUE-GROK-R10-FACTORED-ABLATION: Rescue Wave 24 Single-Factor R10-Stable Ablation & Cadence-Matched Chatter Control](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:9b18af22ed4821c7345f0b1dad0e2fe26b2e8d06fe93e10aa5d4d2e7faa9862c)'
    updated_at = '2026-12-02T01:01:00Z'
    notes = 'Grok 4.7 existing_worktree rescue completing dev calibration, freeze commit, held-out & report on feat/jack-r10-factored-ablation-cadence'
  },
  [ordered]@{
    id = 'R-W24-CLAUDE-ADAPTER-OOD-NEGATIVE-MARGIN-V2'
    wave = 24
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
    target_branch = 'feat/adapter-ood-negative-margin-v2'
    baseRef = 'origin/feat/adapter-ood-margin-near-collision'
    threadId = 'mcp:launch:4e364ffc3c8c8886082f86eadfbdb11e5f5084846fcc0b5199de586bce5aa369'
    link = '[R-W24-CLAUDE-ADAPTER-OOD-NEGATIVE-MARGIN-V2: Negative-Margin Near-Collision OOD Rejector & Multi-Token Adapter Recall Closure](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:4e364ffc3c8c8886082f86eadfbdb11e5f5084846fcc0b5199de586bce5aa369)'
    updated_at = '2026-12-02T01:01:00Z'
    notes = 'Host R CPU continuation replacing failed Codex MAC launch: IDF/negative-margin OOD rejector & fact-weighted multi-token recall closure on (6601, 6612, 6623)'
  },
  [ordered]@{
    id = 'VPS-W24-RESCUE-CLAUDE-NONDEGEN-D49'
    wave = 24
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
    discussion = 'D#49'
    target_branch = 'feat/nondegen-starvation-smt-d49'
    threadId = 'mcp:launch:cee0b7db28c7f82304cbfaf3669a8473a7dd79aa7151e7b03f0bab2c18078f5a'
    link = '[VPS-W24-RESCUE-CLAUDE-NONDEGEN-D49: Rescue Partner D#49 Held-Out (4101..4145) & Report on Freeze 794bd105](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:cee0b7db28c7f82304cbfaf3669a8473a7dd79aa7151e7b03f0bab2c18078f5a)'
    updated_at = '2026-12-02T01:01:00Z'
    notes = 'Claude existing_worktree rescue for Partner D#49 running held-out (4101..4145) strictly on freeze 794bd105d8cc'
  },
  [ordered]@{
    id = 'VPS-W24-RESCUE-CLAUDE-D51-HIGH-POWER'
    wave = 24
    host = 'VPS'
    environmentId = 'f0a6662e-c1c4-40e0-a011-9cfe95483785'
    projectId = 'mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5'
    provider = 'claudeAgent'
    model = 'claude-sonnet-5-5'
    effort = 'high'
    runtimeMode = 'full-access'
    kind = 'experiment'
    status = 'completed'
    verdict = 'completed (290 passed; local-only awaiting push & audit)'
    discussion = 'D#51'
    target_branch = 'feat/diffusion-blocks-high-power-d51'
    target_commit = 'e49288ee354a156bdaba0a4ecac297b27f32ca54'
    freeze_commit = '18eaa87beb129f8f1a7da6072dd19c0a26233320'
    pytest = '290 passed in 200.64s (0:03:20) VPS CPU'
    threadId = 'mcp:launch:9660cfdb7d9908c8dab6267bdfce39ea9b81ec2dd8e09352a0986a4f5deae70c'
    link = '[VPS-W24-RESCUE-CLAUDE-D51-HIGH-POWER: Rescue Partner D#51 High-Power Held-Out & Report](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:9660cfdb7d9908c8dab6267bdfce39ea9b81ec2dd8e09352a0986a4f5deae70c)'
    updated_at = '2026-12-02T00:59:23Z'
    notes = 'Harvested 232/232 held-out on freeze 18eaa87b: Diffusion beat local CE in 5/8 Holm contrasts (-0.077 to -0.193 BPB, p=0.0032..0.0413), all 8 E2E contrasts Holm p=1, 39.7-53.5% throughput cost, K=3 1.4-5.3% RSS / 3.6-15.4% MLX peak savings; docs/diffusion-blocks-high-power-d51.md committed e49288e (0B src/ test/ diff), 290 passed, local-only on VPS (no origin push creds)'
  },
  [ordered]@{
    id = 'VPS-W24-RESCUE-CLAUDE-T4-3POINT-PROSE'
    wave = 24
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
    target_branch = 'feat/temporal-wiki-t4-3point-prose'
    threadId = 'mcp:launch:b6709f6c86f022c7c2fd528d7ca5ce6b52c5eeda95052e5b05e405e4dc1b2686'
    link = '[VPS-W24-RESCUE-CLAUDE-T4-3POINT-PROSE: Rescue Wave 24 3-Point Interior Rate Grid & <=25KB Prose-Anchor T0->T4](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:b6709f6c86f022c7c2fd528d7ca5ce6b52c5eeda95052e5b05e405e4dc1b2686)'
    updated_at = '2026-12-02T01:01:00Z'
    notes = 'Claude existing_worktree rescue completing seed scan, freeze commit, held-out & report on feat/temporal-wiki-t4-3point-prose'
  },
  [ordered]@{
    id = 'VPS-W24-RESCUE-CLAUDE-D47-DILOCO'
    wave = 24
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
    discussion = 'D#47'
    target_branch = 'feat/diloco-heterogeneous-chain'
    threadId = 'mcp:launch:ce908525014b636ff9ee7dc4f25ecc08698ace6f158262ae5a69aa64c5e8daa7'
    link = '[VPS-W24-RESCUE-CLAUDE-D47-DILOCO: Rescue Partner D#47 Asymmetric Pipeline Chaining & Byzantine DiLoCo](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:ce908525014b636ff9ee7dc4f25ecc08698ace6f158262ae5a69aa64c5e8daa7)'
    updated_at = '2026-12-02T01:01:00Z'
    notes = 'Claude existing_worktree rescue for Partner D#47 committing clean freeze & running held-out (4001..4045)'
  },
  [ordered]@{
    id = 'VPS-W24-RESCUE-CLAUDE-I15-KG-PPR'
    wave = 24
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
    discussion = 'I#15'
    target_branch = 'feat/kg-ppr-memory-routing-i15'
    threadId = 'mcp:launch:bd02acd95bef2f9bb5154feccddeb7f0836cacf0df289995cd65f05d0ea501de'
    link = '[VPS-W24-RESCUE-CLAUDE-I15-KG-PPR: Rescue Partner I#15 Deep Personalized-PageRank KG Memory Routing](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:bd02acd95bef2f9bb5154feccddeb7f0836cacf0df289995cd65f05d0ea501de)'
    updated_at = '2026-12-02T01:01:00Z'
    notes = 'Claude existing_worktree rescue for Partner I#15 applying fairness fixes, committing freeze & running held-out (6501..6545)'
  },
  [ordered]@{
    id = 'VPS-W24-RESCUE-CLAUDE-I48-HYBRID-ATTN'
    wave = 24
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
    discussion = 'I#48/I#7'
    target_branch = 'feat/hybrid-recurrent-attention'
    threadId = 'mcp:launch:99295620277d9fc8c60edd76cce894d5647856d2a4b57da4aca9d8e11df9f303'
    link = '[VPS-W24-RESCUE-CLAUDE-I48-HYBRID-ATTN: Rescue Partner I#48/I#7 Hybrid Recurrent-Attention vs Pure Recurrent Stack](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:launch:99295620277d9fc8c60edd76cce894d5647856d2a4b57da4aca9d8e11df9f303)'
    updated_at = '2026-12-02T01:01:00Z'
    notes = 'Claude existing_worktree rescue for Partner I#48/I#7 finishing dev calibration, freeze commit, held-out & report'
  }
)

foreach ($nr in $newRows) {
  $out.Add($ser.Serialize($nr))
}

[System.IO.File]::WriteAllLines($boardPath, $out, $utf8NoBom)
Write-Output ("UPDATED_BOARD ROWS=" + $out.Count)
