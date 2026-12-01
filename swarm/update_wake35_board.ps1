Add-Type -AssemblyName System.Web.Extensions
$ser = New-Object System.Web.Script.Serialization.JavaScriptSerializer
$ser.MaxJsonLength = 67108864
$boardPath = "C:\Users\15126\test-model-thing-ops\swarm\SWARM-BOARD.jsonl"
$lines = Get-Content -Path $boardPath -Encoding UTF8

$updates = @{
    "VPS-AUDIT-CLAUDE-ENTITY-FREE-SURPRISAL-GATE" = @{
        status = "completed"
        verdict = "APPROVED"
        pytest = "218 passed, 0 failed, 0 skipped in 77.63s (VPS CPU)"
        pr_draft = "swarm/pr-drafts/79-titans-entity-free-surprisal-gate.md"
        updated_at = "2026-12-01T23:31:00Z"
        notes = "APPROVED on local 0551a085 (freeze bc46a8d9; 0 Crit/High/Med, 3 non-blocking Low; pure-Python recompute matched +19.83/+18.03 pp F1 vs gate-off & +24.27/+22.37 pp vs W17, 134->0 / 309->4 novel false flags, beta=1.0 on 56/56, 0.0 drift across 224+84 arm-nights, dev 3d22be79 / held-out 4e62fe11 SHA256 matched; 218 passed in 77.63s VPS CPU) -> PR Draft #79"
    }
    "VPS-AUDIT-CLAUDE-RECURRENT-TITANS-SELF-LOCALIZE" = @{
        status = "completed"
        verdict = "APPROVED WITH RESERVATIONS"
        pytest = "159 passed, 0 failed, 0 skipped in 167.27s (VPS CPU)"
        updated_at = "2026-12-01T23:32:22Z"
        notes = "APPROVED WITH RESERVATIONS on local b22e23c1 (freeze f15ce92f; 0 Crit/High, 1 Med [seed-11 hard-argmax diagnostic not backed by artifact], 3 Low; all 8 SHA256 & 7 Student-t CIs recomputed exact incl. -0.8642 [-1.2268,-0.5016] Salience-DF drift; 159 passed in 167.27s VPS CPU) -> docs fix VPS-W23-FIX-RECURRENT-TITANS-SELF-LOCALIZE"
    }
    "VPS-W22-CODEX-TEMPORAL-WIKI-MULTI-SHIFT-T4" = @{
        status = "completed"
        verdict = "pending_audit"
        freeze_commit = "ac4e840acd8c345f3b586fde45e8fa739c0085b8"
        commit = "e62cc352aec9712431eb36362628de9cab771b20"
        pytest = "147 passed, 0 failed, 0 skipped in 436.68s (VPS CPU)"
        pushed = $false
        updated_at = "2026-12-01T23:28:49Z"
        notes = "BREAKTHROUGH local VPS freeze ac4e840a / docs e62cc352: T4 Salience Micro-Replay 17,955 B peak (<=25kB, 13.846% CE / 0.457% Full KL) beat row-matched Joint CE Online (1,800 arrivals / 5,400 slow rows / 1,800 slow updates/shift) on all 3 accuracy metrics: 61.67% unch (+36.46 pp [29.68,43.24]), 57.36% rev (+9.72 pp [1.33,18.12]), 58.75% re-rev (+14.79 pp [11.44,18.14]), prose BPB 5.425 (+0.624) / 3.657 (+0.504); 147 passed in 436.68s -> audited by VPS-AUDIT-CLAUDE-TEMPORAL-WIKI-MULTI-SHIFT-T4"
    }
    "R-W21-CODEX-UNIFIED-CL-SUITE-V4" = @{
        status = "completed"
        verdict = "pending_audit"
        branch = "feat/integrated-cl-suite-v4-selective-lwf"
        freeze_commit = "61527b1a0fbdc6e1ba543683ee470064c9f56e4e"
        commit = "6edf1684c229713087709dd4d891c9979097524d"
        pytest = "269 passed, 0 failed, 0 skipped in 657.85s (Host R WSL1 CPU)"
        pushed = $true
        updated_at = "2026-12-01T23:34:12Z"
        notes = "Pushed origin/feat/integrated-cl-suite-v4-selective-lwf @ 6edf1684 (freeze 61527b1a): 5 shards reverse-merge byte-identical; 320/320 exact 0.0 detach deltas; all 6 N8 latest CIs vs Online crossed 0; at 2 shift epochs CE Replay beat Selective Rolling LwF (+2.94 pp [-5.01,-0.87] inverted) & Salience Micro-Replay (+5.50 pp [-9.32,-1.68]); Salience 200 B aux (5.67% CE aux); 269 passed in 657.85s -> audited by R-AUDIT-CLAUDE-UNIFIED-CL-SUITE-V4"
    }
    "R-W22-CODEX-TITANS-WAKE-TO-SLEEP-TRANSFER" = @{
        status = "completed"
        verdict = "pending_audit"
        branch = "feat/titans-wake-to-sleep-transfer"
        freeze_commit = "18c2efcaa3e32f73a2e8b9d1ccb46709ab760837"
        commit = "ac86e618bd1f5053d9a14a00b107a0779f167b14"
        pytest = "205 passed, 0 failed, 0 skipped in 177.74s (Host R WSL1 CPU)"
        pushed = $true
        updated_at = "2026-12-01T23:34:21Z"
        notes = "Pushed origin/feat/titans-wake-to-sleep-transfer @ ac86e618 (freeze 18c2efca; dev b37d6cc2 / held-out 246a0ee8): temp 0.10 / 99% answer-mass / pooled replay narrowed Wake->morning gap vs W16 by 6.64 pp (4N) & 3.91 pp (8N); morning latest 98.75%/98.78% (+2.50/-0.46..+5.46 & +3.47/-0.40..+7.35 spanning 0 vs W16), 4N rev +15.63 pp [+0.07,+31.18]; Online led morning 100%/99.83%; 224/224 exact 0.0 drift -> audited by R-AUDIT-CLAUDE-TITANS-WAKE-TO-SLEEP-TRANSFER"
    }
    "MAC-W23-CODEX-MLX-ROBIN-FUNCTION-RECALL" = @{
        updated_at = "2026-12-01T23:35:00Z"
        notes = "Wave 23 Partner D#52 (jnh08xx, reyvvon & jrz97619761): resumed in-place at ordinal 2 after initial turn left uncommitted function_recall generator + 8 passing focused tests (321 Metal suite prior); completing 4-arm comparison, dev calibration, freeze, held-out (1101..1145) & origin push"
    }
    "MAC-W23-CODEX-MLX-MOE-TRACES-COHERENCE" = @{
        updated_at = "2026-12-01T23:37:40Z"
        notes = "Wave 23 Partner D#41 (reyvvon & jrz97619761 + D#49 CMS-FFN): resumed in-place at ordinal 2 after initial turn built uncommitted moe_trace.py + coherence.py + 303 passing Metal/CPU tests; completing Model integration, B=1/16/64 & AST code benchmarks, freeze, held-out (1201..1223) & origin push"
    }
}

$updatedLines = New-Object System.Collections.Generic.List[string]
$seenIds = New-Object 'System.Collections.Generic.HashSet[string]'

foreach ($line in $lines) {
    if ([string]::IsNullOrWhiteSpace($line)) { continue }
    $obj = $ser.DeserializeObject($line)
    $id = [string]$obj["id"]
    [void]$seenIds.Add($id)
    if ($updates.ContainsKey($id)) {
        $patch = $updates[$id]
        foreach ($k in $patch.Keys) {
            $obj[$k] = $patch[$k]
        }
        $updatedLines.Add($ser.Serialize($obj))
    } else {
        $updatedLines.Add($line)
    }
}

$newEntries = @(
    [ordered]@{
        id = "VPS-AUDIT-CLAUDE-TEMPORAL-WIKI-MULTI-SHIFT-T4"
        host = "VPS"
        environmentId = "f0a6662e-c1c4-40e0-a011-9cfe95483785"
        projectId = "mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5"
        threadId = "mcp:d90294eb-79db-4da7-85c2-f87801298a22"
        link = "[VPS-AUDIT-CLAUDE-TEMPORAL-WIKI-MULTI-SHIFT-T4: Read-Only Cross-Family Audit of 4-Shift TemporalWiki Breakthrough e62cc35 (Freeze ac4e840)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:d90294eb-79db-4da7-85c2-f87801298a22)"
        provider = "claudeAgent"
        model = "claude-sonnet-5-5"
        effort = "high"
        kind = "audit"
        wave = 22
        runtimeMode = "full-access"
        status = "running"
        verdict = "pending"
        target_branch = "feat/temporal-wiki-multi-shift-t4"
        target_commit = "e62cc352aec9712431eb36362628de9cab771b20"
        freeze_commit = "ac4e840acd8c345f3b586fde45e8fa739c0085b8"
        worktreePath = "/home/clresearch/.t3/worktrees/test-model-thing/feat-temporal-wiki-mult-77a3a5f7741f7983"
        updated_at = "2026-12-01T23:35:00Z"
        notes = "Read-only VPS CPU audit of local feat/temporal-wiki-multi-shift-t4 @ e62cc352 (freeze ac4e840a)"
    }
    [ordered]@{
        id = "VPS-AUDIT-CLAUDE-THREE-TIER-HARD-UNSATURATED"
        host = "VPS"
        environmentId = "f0a6662e-c1c4-40e0-a011-9cfe95483785"
        projectId = "mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5"
        threadId = "mcp:9bf25bb0-d4e0-43b2-8895-d806eaea3ee6"
        link = "[VPS-AUDIT-CLAUDE-THREE-TIER-HARD-UNSATURATED: Read-Only Cross-Family Audit of Non-Saturated 8/16-Night 3-Tier Unified CL 3fbfb4f (Freeze 279903f)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:9bf25bb0-d4e0-43b2-8895-d806eaea3ee6)"
        provider = "claudeAgent"
        model = "claude-sonnet-5-5"
        effort = "high"
        kind = "audit"
        wave = 21
        runtimeMode = "full-access"
        status = "running"
        verdict = "pending"
        target_branch = "feat/three-tier-hard-unsaturated"
        target_commit = "3fbfb4f19f7e68075b994ea62829956745e7f4ac"
        freeze_commit = "279903ffa78fd94b40686afc76a20dd3047468a1"
        worktreePath = "/home/clresearch/.t3/worktrees/test-model-thing/feat-three-tier-hard-un-10022606969cc68d"
        updated_at = "2026-12-01T23:35:00Z"
        notes = "Read-only VPS CPU audit of local feat/three-tier-hard-unsaturated @ 3fbfb4f1 (freeze 279903ff)"
    }
    [ordered]@{
        id = "VPS-W23-FIX-RECURRENT-TITANS-SELF-LOCALIZE"
        host = "VPS"
        environmentId = "f0a6662e-c1c4-40e0-a011-9cfe95483785"
        projectId = "mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5"
        threadId = "mcp:1c2f5182-0058-4bec-a5b0-da8ec22c0054"
        link = "[VPS-W23-FIX-RECURRENT-TITANS-SELF-LOCALIZE: Docs-Only Remediation of Claude M1 & Audit Provenance Preserving Freeze f15ce92](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:1c2f5182-0058-4bec-a5b0-da8ec22c0054)"
        provider = "codex"
        model = "gpt-6.2-sol"
        effort = "high"
        serviceTier = "ultrafast"
        kind = "remediation"
        wave = 23
        runtimeMode = "full-access"
        status = "running"
        verdict = "pending"
        branch = "feat/self-localized-recurrent-titans"
        target_branch = "feat/self-localized-recurrent-titans"
        baseRef = "b22e23c1cc64310faba33d7455889c8ce233f38b"
        freeze_commit = "f15ce92fa4513542dcdc456de4f0424eb13fc2d3"
        worktreePath = "/home/clresearch/.t3/worktrees/test-model-thing/feat-self-localized-rec-4488039ff7e0671b"
        updated_at = "2026-12-01T23:35:00Z"
        notes = "Docs-only remediation on local feat/self-localized-recurrent-titans closing Claude M1 & 3 Low notes over freeze f15ce92f"
    }
    [ordered]@{
        id = "R-AUDIT-CLAUDE-UNIFIED-CL-SUITE-V4"
        host = "R"
        environmentId = "b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7"
        projectId = "mcp:cc82f554-d95b-4219-80af-a4d340f520d4"
        threadId = "mcp:91bef09e-c9f5-488e-9b89-d0ca0b417dec"
        link = "[R-AUDIT-CLAUDE-UNIFIED-CL-SUITE-V4: Read-Only Cross-Family Audit of Unified CL Suite v4 6edf168 (Freeze 61527b1)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:91bef09e-c9f5-488e-9b89-d0ca0b417dec)"
        provider = "claudeAgent"
        model = "claude-sonnet-5-5"
        effort = "high"
        kind = "audit"
        wave = 21
        runtimeMode = "full-access"
        status = "running"
        verdict = "pending"
        target_branch = "feat/integrated-cl-suite-v4-selective-lwf"
        target_commit = "6edf1684c229713087709dd4d891c9979097524d"
        freeze_commit = "61527b1a0fbdc6e1ba543683ee470064c9f56e4e"
        updated_at = "2026-12-01T23:38:00Z"
        notes = "Read-only Host R CPU audit of origin/feat/integrated-cl-suite-v4-selective-lwf @ 6edf1684 (freeze 61527b1a)"
    }
    [ordered]@{
        id = "R-AUDIT-CLAUDE-TITANS-WAKE-TO-SLEEP-TRANSFER"
        host = "R"
        environmentId = "b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7"
        projectId = "mcp:cc82f554-d95b-4219-80af-a4d340f520d4"
        threadId = "mcp:a7ebcbc3-521a-4d9d-bfc7-f53b585320b3"
        link = "[R-AUDIT-CLAUDE-TITANS-WAKE-TO-SLEEP-TRANSFER: Read-Only Cross-Family Audit of Calibrated Wake-to-Sleep Consolidation ac86e61 (Freeze 18c2efc)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:a7ebcbc3-521a-4d9d-bfc7-f53b585320b3)"
        provider = "claudeAgent"
        model = "claude-sonnet-5-5"
        effort = "high"
        kind = "audit"
        wave = 22
        runtimeMode = "full-access"
        status = "running"
        verdict = "pending"
        target_branch = "feat/titans-wake-to-sleep-transfer"
        target_commit = "ac86e618bd1f5053d9a14a00b107a0779f167b14"
        freeze_commit = "18c2efcaa3e32f73a2e8b9d1ccb46709ab760837"
        updated_at = "2026-12-01T23:38:00Z"
        notes = "Read-only Host R CPU audit of origin/feat/titans-wake-to-sleep-transfer @ ac86e618 (freeze 18c2efca)"
    }
)

foreach ($entry in $newEntries) {
    $eid = [string]$entry["id"]
    if ($seenIds.Contains($eid)) {
        throw "Duplicate entry detected: $eid"
    }
    [void]$seenIds.Add($eid)
    $updatedLines.Add($ser.Serialize($entry))
}

$utf8NoBom = [System.Text.UTF8Encoding]::new($false)
[System.IO.File]::WriteAllLines($boardPath, $updatedLines, $utf8NoBom)
Write-Output ("UPDATED_ROWS=" + $updatedLines.Count)
