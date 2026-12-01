Add-Type -AssemblyName System.Web.Extensions
$ser = New-Object System.Web.Script.Serialization.JavaScriptSerializer
$ser.MaxJsonLength = 67108864
$boardPath = "C:\Users\15126\test-model-thing-ops\swarm\SWARM-BOARD.jsonl"
$lines = Get-Content -Path $boardPath -Encoding UTF8

$completedUpdates = @{
    "R-REAUDIT-CLAUDE-MLX-TRAINED-OOD-8NIGHT" = @{
        status = "completed"
        verdict = "APPROVED"
        target_branch = "feat/mlx-metal-trained-ood-8night"
        target_commit = "1455bc19bd721291add3e94698c5a3fcee9519d9"
        freeze_commit = "91759de6185dd004ec6d4951d5ab3793018fb78a"
        pytest = "290 passed, 19 skipped [Metal], 0 failed in 714.06s (Host R WSL1 CPU)"
        pr_draft = "swarm/pr-drafts/78-mlx-metal-trained-ood-8night.md"
        updated_at = "2026-12-01T23:15:30Z"
        notes = "APPROVED on origin/feat/mlx-metal-trained-ood-8night @ 1455bc19 (empty src/ diff vs freeze 91759de; 0 Crit/High/Med/Low; all 6/6 M1-M2/L1-L4 closed; all 6 SHA-256 identical; 290 passed, 19 skipped [Metal], 0 failed in 714.06s; .local ancestor squash & Metal reproduction disclosed) -> PR Draft #78"
    }
    "VPS-W20-CODEX-TEMPORAL-WIKI-PERMUTED-BPB" = @{
        status = "completed"
        verdict = "pending_audit"
        freeze_commit = "5057e4bd358b41d19af7c7854d3d5739875431f8"
        commit = "2008cfc059feff27e6208a2eee7f280251833838"
        pytest = "146 passed, 0 failed, 0 skipped in 434.60s (VPS CPU)"
        pushed = $false
        updated_at = "2026-12-01T23:05:40Z"
        notes = "Local VPS freeze 5057e4bd / docs 2008cfc0; held-out (352..396) 458.20s: Adaptive+prose 52.50+/-9.13% unch / 47.50+/-3.73% rev / 5.106 unseen BPB / 1.733 learned vs Fixed 45.00/44.17/5.029/1.734; 98/128 vs 24/128 rank-#1 answer rows; 11,473 B peak (8.848% raw / 18.201% compact CE / 0.292% Full KL, 84.3 MiB RSS); missed 75%/65%/3.5 targets -> queued for Claude audit"
    }
    "VPS-W21-CODEX-RECURRENT-TITANS-SELF-LOCALIZE" = @{
        status = "completed"
        verdict = "pending_audit"
        freeze_commit = "f15ce92fa4513542dcdc456de4f0424eb13fc2d3"
        commit = "b22e23c1cc64310faba33d7455889c8ce233f38b"
        pytest = "159 passed, 0 failed, 0 skipped in 371.52s (VPS CPU)"
        pushed = $false
        updated_at = "2026-12-01T23:04:54Z"
        notes = "BREAKTHROUGH local VPS freeze f15ce92f / docs b22e23c1 (held-out SHA256 3070811fd926aec829af6f1b6e6a8086c81374cb29385ec0aecbcacffe88520a, 84.77s on 638..682, self-audit 9/10): Softsign router (cal NLL 0.267792) broke one-hot DF tie! Unlocalized DF changed 48/48 rows (32 wrappers, 33.33/100/50.00% P/R/F1, 0.864 drift) vs Wake Salience 100%/100% N4, 100/100/100% P/R/F1, 0.000 drift (Salience-DF -0.864 [-1.227,-0.502] logits; +5.045/+5.625 pp vs Fixed top-16) -> audited by VPS-AUDIT-CLAUDE-RECURRENT-TITANS-SELF-LOCALIZE"
    }
    "VPS-W21-CODEX-THREE-TIER-HARD-UNSATURATED" = @{
        status = "completed"
        verdict = "pending_audit"
        freeze_commit = "279903ffa78fd94b40686afc76a20dd3047468a1"
        commit = "3fbfb4f19f7e68075b994ea62829956745e7f4ac"
        pytest = "206 passed, 0 failed, 0 skipped in 356.56s (VPS CPU)"
        pushed = $false
        updated_at = "2026-12-01T23:16:02Z"
        notes = "Local VPS freeze 279903ff / docs 3fbfb4f1 (310.08s 8-seed held-out): non-saturated 8/16-night range achieved; Mask-Only vs No-Titans rev +18.12 pp [8.93,27.32] p=.0139 (8N) & +21.25 pp [9.27,33.23] p=.0203 (16N); Active Erasure (beta=0.5) vs Mask-Only +2.50 pp [-1.37,6.37] p=.341 / -0.63 pp [-3.30,2.05] p=.598; Wake Gate rej 79.90%/79.99% unseen-wrapper chatter; 0.0 prior drift across 600 arm-nights -> queued for Claude audit"
    }
    "VPS-W22-CODEX-ENTITY-FREE-SURPRISAL-GATE" = @{
        status = "completed"
        verdict = "pending_audit"
        freeze_commit = "bc46a8d9632c4c5b3ecebfdd8e677c3e88a03043"
        commit = "0551a08592d215668f06beb47064c277a0317685"
        pytest = "218 passed, 0 failed, 0 skipped in 259.54s (VPS CPU)"
        pushed = $false
        updated_at = "2026-12-01T23:16:53Z"
        notes = "BREAKTHROUGH local VPS freeze bc46a8d9 / docs 0551a085 (dev 3d22be79...fb74 / held-out 4e62fe11...2306): Dual-signal entity-free detector hit 81.36% F1 (4N, +19.83 pp [18.59,21.06] vs tuned gate-off, +24.27 pp vs Wave 17) & 74.78% F1 (8N, +18.03 pp [16.43,19.64] vs gate-off, +22.37 pp vs W17); novel false flags cut 134->0 / 309->4; dev-selected beta=1.0 changed M on 56/56 arm-nights (morning recall +3.12/-4.69 pp CI spans 0); 0.0 drift across 224 arm-nights -> audited by VPS-AUDIT-CLAUDE-ENTITY-FREE-SURPRISAL-GATE"
    }
    "MAC-W20-CODEX-MLX-STRONG-T0-TEMPORAL-WIKI" = @{
        status = "completed"
        verdict = "pending_audit"
        freeze_commit = "32467c134ae984dc53c2a80e52b6a272a4c4a303"
        commit = "045fb0266cd9689a65d6f95c1e30a4bb5c49ba95"
        pytest = "294 passed, 0 failed, 0 skipped in 66.44s (Metal GPU)"
        pushed = $true
        updated_at = "2026-12-01T23:05:27Z"
        notes = "Pushed origin/feat/mlx-metal-strong-t0-temporal-wiki @ 045fb026 (freeze 32467c13): honest negative — strong T1 (>=75%) not met on held-out (308..330) (25%–53.125%; only cms/256 cleared 75% dev); exploratory micro-replay 1,168-1,280 B (26.6-29.1% CE / ~0.068-0.074% Full Sleep); 3 .local ancestors noted -> queued for Host R Claude audit"
    }
    "MAC-W21-CODEX-MLX-MAXSIM-PROSE-ROUTER" = @{
        status = "completed"
        verdict = "pending_audit"
        freeze_commit = "a97cfc4056a71937e48fd7a2245170dd05cb07bd"
        commit = "479e276654bbae8aa039ff8bec980e2e83c94642"
        pytest = "313 passed, 0 failed, 0 skipped (Metal GPU)"
        pushed = $true
        updated_at = "2026-12-01T23:10:55Z"
        notes = "Pushed origin/feat/mlx-metal-maxsim-prose-router @ 479e2766 (freeze a97cfc40): paraphrase routing 91/96 (dim=256) & 93/96 (dim=512), 48/48 exact 0.0 detach parity, Adapter 32.81%/35.94% vs baselines 24.74-25.26%, honest OOD overlap limitation (8/48 trained-OOD & 12/48 untrained-OOD activations) -> audited by R-AUDIT-CLAUDE-MLX-MAXSIM-PROSE-ROUTER"
    }
}

$updatedLines = New-Object System.Collections.Generic.List[string]
$seenIds = New-Object 'System.Collections.Generic.HashSet[string]'

foreach ($line in $lines) {
    if ([string]::IsNullOrWhiteSpace($line)) { continue }
    $obj = $ser.DeserializeObject($line)
    $id = [string]$obj["id"]
    [void]$seenIds.Add($id)
    if ($completedUpdates.ContainsKey($id)) {
        $patch = $completedUpdates[$id]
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
        id = "R-AUDIT-CLAUDE-MLX-MAXSIM-PROSE-ROUTER"
        host = "R"
        environmentId = "b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7"
        projectId = "mcp:cc82f554-d95b-4219-80af-a4d340f520d4"
        threadId = "mcp:80b4b902-d111-46c1-9062-351b45859768"
        link = "[R-AUDIT-CLAUDE-MLX-MAXSIM-PROSE-ROUTER: Read-Only Cross-Family Audit of Token-Level MaxSim Prose Router 479e276 (Freeze a97cfc4)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:80b4b902-d111-46c1-9062-351b45859768)"
        provider = "claudeAgent"
        model = "claude-sonnet-5-5"
        effort = "high"
        kind = "audit"
        wave = 21
        runtimeMode = "full-access"
        status = "running"
        verdict = "pending"
        target_branch = "feat/mlx-metal-maxsim-prose-router"
        target_commit = "479e276654bbae8aa039ff8bec980e2e83c94642"
        freeze_commit = "a97cfc4056a71937e48fd7a2245170dd05cb07bd"
        updated_at = "2026-12-01T23:28:00Z"
        notes = "Read-only Host R CPU audit of origin/feat/mlx-metal-maxsim-prose-router @ 479e2766 (freeze a97cfc40)"
    }
    [ordered]@{
        id = "VPS-AUDIT-CLAUDE-RECURRENT-TITANS-SELF-LOCALIZE"
        host = "VPS"
        environmentId = "f0a6662e-c1c4-40e0-a011-9cfe95483785"
        projectId = "mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5"
        threadId = "mcp:ef10a4c1-4df3-4b23-a09e-10ac060864d8"
        link = "[VPS-AUDIT-CLAUDE-RECURRENT-TITANS-SELF-LOCALIZE: Read-Only Cross-Family Audit of Self-Localized Recurrent Titans Breakthrough b22e23c (Freeze f15ce92)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:ef10a4c1-4df3-4b23-a09e-10ac060864d8)"
        provider = "claudeAgent"
        model = "claude-sonnet-5-5"
        effort = "high"
        kind = "audit"
        wave = 21
        runtimeMode = "full-access"
        status = "running"
        verdict = "pending"
        target_branch = "feat/self-localized-recurrent-titans"
        target_commit = "b22e23c1cc64310faba33d7455889c8ce233f38b"
        freeze_commit = "f15ce92fa4513542dcdc456de4f0424eb13fc2d3"
        worktreePath = "/home/clresearch/.t3/worktrees/test-model-thing/feat-self-localized-rec-4488039ff7e0671b"
        updated_at = "2026-12-01T23:28:00Z"
        notes = "Read-only VPS CPU audit of local feat/self-localized-recurrent-titans @ b22e23c1 (freeze f15ce92f)"
    }
    [ordered]@{
        id = "VPS-AUDIT-CLAUDE-ENTITY-FREE-SURPRISAL-GATE"
        host = "VPS"
        environmentId = "f0a6662e-c1c4-40e0-a011-9cfe95483785"
        projectId = "mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5"
        threadId = "mcp:f6e1bc50-1a68-4906-b573-b1bf76ac03e1"
        link = "[VPS-AUDIT-CLAUDE-ENTITY-FREE-SURPRISAL-GATE: Read-Only Cross-Family Audit of Dual-Signal Entity-Free Titans Conflict Detector 0551a08 (Freeze bc46a8d)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:f6e1bc50-1a68-4906-b573-b1bf76ac03e1)"
        provider = "claudeAgent"
        model = "claude-sonnet-5-5"
        effort = "high"
        kind = "audit"
        wave = 22
        runtimeMode = "full-access"
        status = "running"
        verdict = "pending"
        target_branch = "feat/titans-entity-free-surprisal-gate"
        target_commit = "0551a08592d215668f06beb47064c277a0317685"
        freeze_commit = "bc46a8d9632c4c5b3ecebfdd8e677c3e88a03043"
        worktreePath = "/home/clresearch/.t3/worktrees/test-model-thing/feat-titans-entity-free-4af6f7f1969d48db"
        updated_at = "2026-12-01T23:28:00Z"
        notes = "Read-only VPS CPU audit of local feat/titans-entity-free-surprisal-gate @ 0551a085 (freeze bc46a8d9)"
    }
    [ordered]@{
        id = "VPS-W23-CODEX-DIFFUSION-BLOCKS-NON-TRANSFORMER"
        host = "VPS"
        environmentId = "f0a6662e-c1c4-40e0-a011-9cfe95483785"
        projectId = "mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5"
        threadId = "mcp:84917a43-b97f-4b0e-a1e4-ce5cc19ef8da"
        link = "[VPS-W23-CODEX-DIFFUSION-BLOCKS-NON-TRANSFORMER: Partner D#51 Decoupled DiffusionBlocks vs End-to-End Backprop Across Non-Transformer TMT Blocks (tmt0/tmt1/gdn/cms)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:84917a43-b97f-4b0e-a1e4-ce5cc19ef8da)"
        provider = "codex"
        model = "gpt-6.2-sol"
        effort = "xhigh"
        serviceTier = "ultrafast"
        kind = "experiment"
        wave = 23
        discussion = "D#51"
        runtimeMode = "full-access"
        status = "running"
        verdict = "pending"
        branch = "feat/diffusion-blocks-recurrent-tmt"
        baseRef = "origin/feat/integrated-cl-suite-v3-8night"
        updated_at = "2026-12-01T23:28:00Z"
        notes = "Wave 23 Partner D#51 (koda-dernet & jrz97619761): decoupled DiffusionBlocks vs E2E vs Greedy Local-CE & int8 DiLoCo across tmt0/tmt1/gdn/cms on fresh seeds 1001..1045"
    }
    [ordered]@{
        id = "VPS-W23-CODEX-RECURRENCE-STARVATION-SMT-CMS"
        host = "VPS"
        environmentId = "f0a6662e-c1c4-40e0-a011-9cfe95483785"
        projectId = "mcp:d560c410-d7f7-4fad-905f-d4d00ade3fb5"
        threadId = "mcp:6e693828-8a62-4a06-9a74-b496a306d8de"
        link = "[VPS-W23-CODEX-RECURRENCE-STARVATION-SMT-CMS: Partner D#49 Local-Recurrence Titans Starvation Test, CMS-FFN Augmentation & Self-Modifying Titans (SMT)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:6e693828-8a62-4a06-9a74-b496a306d8de)"
        provider = "codex"
        model = "gpt-6.2-sol"
        effort = "xhigh"
        serviceTier = "ultrafast"
        kind = "experiment"
        wave = 23
        discussion = "D#49"
        runtimeMode = "full-access"
        status = "running"
        verdict = "pending"
        branch = "feat/recurrence-starvation-smt-cms"
        baseRef = "origin/feat/integrated-cl-suite-v3-8night"
        updated_at = "2026-12-01T23:28:00Z"
        notes = "Wave 23 Partner D#49 (Goshujinsama): local-recurrence Titans starvation test across tmt0/tmt1/gdn/cms + SMT & CMS-FFN augmentation on fresh seeds 1056..1100"
    }
    [ordered]@{
        id = "MAC-W23-CODEX-MLX-ROBIN-FUNCTION-RECALL"
        host = "MAC"
        environmentId = "96b0305f-4135-48fe-b9c5-766041200d08"
        projectId = "mcp:9809a8a2-e205-4373-863d-709b05d46c44"
        threadId = "mcp:96c1bdbe-b6e2-4a26-8df9-aa1b2951f87c"
        link = "[MAC-W23-CODEX-MLX-ROBIN-FUNCTION-RECALL: Partner D#52 Function-Definition Long-Range Recall Benchmark (Base vs Raw-Text Index vs Summary Tree vs Internal Robin Module) on Metal GPU](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:96c1bdbe-b6e2-4a26-8df9-aa1b2951f87c)"
        provider = "codex"
        model = "gpt-6.1-terra"
        effort = "xhigh"
        kind = "experiment"
        wave = 23
        discussion = "D#52"
        runtimeMode = "full-access"
        status = "running"
        verdict = "pending"
        branch = "feat/mlx-robin-function-recall"
        baseRef = "origin/feat/mlx-metal-maxsim-prose-router"
        updated_at = "2026-12-01T23:28:00Z"
        notes = "Wave 23 Partner D#52 (jnh08xx, reyvvon & jrz97619761): Metal GPU made-up function-definition long-range recall comparing base vs raw-text index vs summary tree vs internal Robin module on fresh seeds 1101..1145"
    }
    [ordered]@{
        id = "MAC-W23-CODEX-MLX-MOE-TRACES-COHERENCE"
        host = "MAC"
        environmentId = "96b0305f-4135-48fe-b9c5-766041200d08"
        projectId = "mcp:9809a8a2-e205-4373-863d-709b05d46c44"
        threadId = "mcp:5cd0e06e-3c46-4128-a8f8-60c0fa81cae1"
        link = "[MAC-W23-CODEX-MLX-MOE-TRACES-COHERENCE: Partner D#41 Sparse MoE-for-Traces Scaling, Output Coherence & Code-Completion Benchmark on Metal GPU](t3-thread://v2/96b0305f-4135-48fe-b9c5-766041200d08/mcp:5cd0e06e-3c46-4128-a8f8-60c0fa81cae1)"
        provider = "codex"
        model = "gpt-6.1-terra"
        effort = "xhigh"
        kind = "experiment"
        wave = 23
        discussion = "D#41"
        runtimeMode = "full-access"
        status = "running"
        verdict = "pending"
        branch = "feat/mlx-moe-traces-coherence"
        baseRef = "origin/feat/mlx-metal-strong-t0-temporal-wiki"
        updated_at = "2026-12-01T23:28:00Z"
        notes = "Wave 23 Partner D#41 (reyvvon & jrz97619761 + D#49 CMS-FFN): Metal GPU sparse MoE-for-traces B=1/16/64 scaling, prose coherence & deterministic Python AST code-completion benchmark on fresh seeds 1201..1223"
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
