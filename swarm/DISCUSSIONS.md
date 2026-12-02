# Upstream TMT GitHub Discussions & Partner Ideas Log (`jrz97619761/test-model-thing`)

> **Last Checked:** `2026-12-02T03:25Z` (`2026-12-01 21:25 CST`) via read-only GitHub GraphQL query on `jrz97619761/test-model-thing` (`DISCUSSIONS=8`, `OPEN_ISSUES=18`, `OPEN_PRS=2`; `0` new discussion/PR updates since `2026-12-01T23:18Z`).
> **Policy:** **Strictly Read-Only Monitoring.** Never post comments, open discussions, open PRs, or push to `upstream` (`jrz97619761/test-model-thing`) without explicit owner approval. All continual-learning and architecture work we developed is unrestricted TMT work and is actively directed to test and advance our partners' ideas across the swarm.

---

## Active Partner-Idea -> Wave 23 Swarm Experiment Mapping

| Upstream Thread | Partner(s) | Core Question / Hypothesis | Swarm Thread & Branch | Environment / Status |
|---|---|---|---|---|
| **D#51** | `koda-dernet`, `jrz97619761`, `reyvvon` | Does `SakanaAI/DiffusionBlocks` (`arXiv:2506.14202`) + DiLoCo work on **non-transformer** architectures without inter-block backprop? | `VPS-W23-CODEX-DIFFUSION-BLOCKS-NON-TRANSFORMER` -> `VPS-W24-RESCUE-CLAUDE-D51-HIGH-POWER` (`feat/diffusion-blocks-high-power-d51`) | v1 **APPROVED (`7bad9133`, `0/0/0/1`, `287 passed`, PR Draft `#87`)** + Wave 24 `n=10` high-power **COMPLETED by Claude rescue (`e49288e`, freeze `18eaa87b`, `232/232` held-out, `5/8` Holm vs local CE, E2E Holm `p=1`, `290 passed in 200.64s`, local-only on VPS awaiting push & cross-family audit)** |
| **D#49** | `Goshujinsama`, `jrz97619761` | Does strong local recurrence (`gdn`/Mamba-like) **starve Titans core memory**, and do **CMS-FFN** & **Self-Modifying Titans (SMT)** mitigate it? | `VPS-W24-RESCUE-CLAUDE-NONDEGEN-D49` -> `R-W25-CLAUDE-D49-HARD-SPAN-STARVATION` (`feat/d49-hard-span-starvation`) | v1 **APPROVED (`96bae674`, `0/0/0/2`, `287 passed`, PR Draft `#88`, near-chance v1)** + Wave 24 **COMPLETED local-only (`db0b72aa`, freeze `794bd105`, `308 passed in 293.11s`; ceiling-saturated `11/14 >=99.5%`, `0/59` Holm; GDN mix raised local residual norm `+0.74`/`+0.69` without lowering Titans read norm)** -> Wave 25 non-saturating hard-span (`50%–82%` dev target) **RUNNING on Host R** |
| **D#52** | `jnh08xx`, `reyvvon`, `jrz97619761` | Multi-seed **made-up function definition recall** over long distractor spans: base model alone vs raw-text index vs hierarchical summary tree vs **internal "Robin" module** at matched retrieval budget. | `MAC-W23-CODEX-MLX-ROBIN-FUNCTION-RECALL` (`feat/mlx-robin-function-recall`) | MacBook Air Metal GPU (`gpt-6.1-terra`, freeze `b5cc1b62d302`): **1,176.93s held-out COMPLETED** (`25` configs, `0.0` detach, `97.5%`@256 / `92.5%`@512 text indexes, `100%` Robin parser-backed write rule) & `docs/mlx-robin-function-recall.md` drafted before Codex quota hit (`00:41:17Z`); **uncommitted on MacBook Air** awaiting `claude auth login` or Codex credits |
| **D#41** (+ `D#49`) | `reyvvon`, `jrz97619761`, `Goshujinsama` | Vectorized sparse **"MoE for traces"** (`B=1/16/64` scaling), **output grammar/coherence**, **synthetic code writing/AST validity**, and `CMS-FFN`. | `MAC-W24-CODEX-MLX-MOE-TRACES-V2` (`feat/mlx-moe-traces-coherence-v2`) | v2 **PASS (`9ded5a8d`, freeze `7fcaf4c5`, `108/108` rows, `gather_mm` `105,351 tok/s` B=64 [`~9x` vs v1], `0` exact/AST @ 128 updates)**; Claude audit `R-AUDIT-CLAUDE-MLX-MOE-TRACES-V2` **`0/0/1/2` (`324 passed in 269.61s`, `M1` = `3` `.local` ancestors) -> PR Draft `#91`** |
| **D#47** | `doctor112-1`, `7Sovaren`, `jrz97619761` | Heterogeneous pipeline layer chaining (`2+4` asymmetric "4060+4090" vs `3+3`), inter-node activation compression (`int8`/`int4`/top-k), and distinguishing hardware FP nondeterminism from malicious peers. | `VPS-W23-CODEX-DILOCO-HETEROGENEOUS-CHAIN` -> `VPS-W24-RESCUE-CLAUDE-D47-DILOCO` (`feat/diloco-heterogeneous-chain`) | **COMPLETED local-only (`944563b`, freeze `9bfb6330`, `128 passed in 9.88s`, `1,084 s` held-out `(4001..4045)`; `3+3`/`2+4` matched single-node fp32 BPB, `gdn` `int8` `3.76x`/`int4` `6.4x` fewer bytes, `tmt0` `2+4` `+31%` trace bytes, Byzantine filter `40/40` attacker reject w/ `0` honest rejections, `0` compression contrasts Holm-sig; awaiting VPS push creds & audit)** |
| **I#48 / I#7** | `ShadowKingYT444`, `jrz97619761` | Hybrid recurrent-attention (`gdn`/`tmt0` + sliding-window causal attention) vs pure recurrent stacks at matched parameters on long-span recall, BPB & CL. | `VPS-W24-RESCUE-CLAUDE-I48-HYBRID-ATTN` -> `R-W25-NEON-I48-HYBRID-RECALL-HEADROOM` (`feat/i48-hybrid-recall-headroom`) | Wave 24 **COMPLETED local-only (`32478145`, freeze `da29b879`, `134 passed in 8.07s`; `0.23–0.31` near-chance recall on `(5201..5245)`, `CMS` lowest mean `2.448`, `TMT0x3+attn` `-0.58` `4/5` seeds)** -> Wave 25 calibrated non-chance (`>=65%` dev target) `CausalSWABlock` **RUNNING on Host R (`gemini-4-neon`, sync revival)** |
| **I#15** | `ProfessionalBeginner` | Deep internal hidden-state Personalized PageRank KG lookup & confidence-gated reinjection without overcrowding weights or degrading OOD prose (`flat_rag` / `naive_add` vs `gated`). | `VPS-W24-RESCUE-CLAUDE-I15-KG-PPR` -> `R-W25-GROK-I15-KG-PPR-GDN-2HOP` (`feat/kg-ppr-gdn-2hop-i15`) | Wave 24 **COMPLETED local-only (`dfbdb783`, freeze `29b35a0f`, `123 passed in 4.41s`; `TMT0` `kg_ppr_gated` `77.5%/77.5%/73.8%` [`4` Holm wins, 2-hop non-sig], `GDN` failure [`30.0%/17.5%/21.2%`, `+3.96` nats worse after Holm])** -> Wave 25 LayerNorm-scaled gated KG-PPR & `2`-hop PPR **RUNNING on Host R (`cursor/grok-4.7`)** |
| **I#10** | `dino65-dev`, `jrz97619761` | Strictly-online (`0` BPTT, `O(1)` state) log-spaced multi-timescale 2D rotational/complex recurrence & exact persistent `2x2` structured RTRL eligibility traces vs `tmt0`, multiscale real decay, diagonal-trace complex recurrence, and `gdn`. | `R-W25-HYDROGEN-I10-COMPLEX-RTRL` (`feat/i10-complex-rtrl-traces`) | **RUNNING on Host R (`gemini-4-hydrogen`, synchronous execution)** on clean base `origin/feat/gdn-cms-block` (`62e0a46`), seeds `7601..7645` |

---

## All Upstream Discussions Snapshot (`8` Total)

1. **`D#51` [Ideas] (`koda-dernet`, updated `2026-12-01T23:11:23Z`, 3 comments) — *Diffusion Blocks as a training paradigm for decentralized compute.***
   - `koda-dernet` proposed combining **DiLoCo** (low-communication inner/outer sync, refs: `2311.08105`, `2501.18512`, `2502.12996`, `2407.07852`, `2606.22768`) with **DiffusionBlocks** (`SakanaAI/DiffusionBlocks`, `arXiv:2506.14202v1`, ICLR 2026 — splitting noise ranges across decoupled blocks so there is zero inter-block backprop and lower per-node VRAM).
   - **`jrz97619761` (`23:11Z`) directly asked:** *"whether DiffusionBlocks would work well with non-transformer-based architectures given it was built on transformers in the original paper. If we don't know the answer to that yet we gotta test it."*
   - **Action:** Launched `VPS-W23-CODEX-DIFFUSION-BLOCKS-NON-TRANSFORMER` (`feat/diffusion-blocks-recurrent-tmt`) across `tmt0`/`tmt1`/`gdn`/`cms` (`K=2,3` `stop_gradient`, E2E vs DiffusionBlocks vs Greedy Local-CE + 2-peer `int8` DiLoCo) on fresh seeds `(1001..1045)`.

2. **`D#52` [Ideas] (`jnh08xx`, updated `2026-12-01T23:15:04Z`, 2 comments) — *RNN/Model Memory Support.***
   - `jnh08xx` proposed a dual-model **"Batman & Robin"** hierarchical summary tree external memory.
   - `reyvvon` (`21:23Z`) referenced RAPTOR / Engram / TMT Issue #3 and proposed an exact multi-seed benchmark: recall made-up function definitions after increasingly long distractor spans, comparing **model alone**, **simple raw-text index**, and **hierarchical summary tree** at the **same retrieval budget**.
   - **`jrz97619761` (`23:15Z`) replied:** preferred an **internal "Robin" module inside the Batman model** rather than two separate models.
   - **Action:** Launched `MAC-W23-CODEX-MLX-ROBIN-FUNCTION-RECALL` (`feat/mlx-robin-function-recall`) implementing `reyvvon`'s exact function-recall benchmark comparing all 4 families at matched byte/compute budgets on seeds `(1101..1145)`.

3. **`D#41` [General] (`jrz97619761`, updated `2026-12-01T23:16:54Z`, 1 top thread / 10 replies) — *Model output megathread.***
   - `reyvvon` scaled a `17.3M` (`dim=1024, 8L, spread=32, BPE=4353`) `tmt0`, reported **`38x` batching speedup at `B=64`**, proposed **`"MoE for traces"`** (dispatch/scatter/all-gather across traces), and observed grammar/coherence limits even on deduped Kaggle text.
   - **`jrz97619761` (`13:32Z`, `13:56Z`, `23:16Z`) stated:** *"MoE for traces sounds great! Would be cool to test it for myself"*, *"we need to work on output coherence then"*, and *"it would be fun to try getting the model to write code"*.
   - **Action:** Launched `MAC-W23-CODEX-MLX-MOE-TRACES-COHERENCE` (`feat/mlx-moe-traces-coherence`) evaluating sparse `MoETraceBlock` (`B=1,16,64`, iso-active & iso-total param baselines) + `CMS-FFN` on throughput, coherence metrics, and deterministic Python code-completion AST validity across seeds `(1201..1223)`.

4. **`D#49` [Ideas] (`Goshujinsama`, updated `2026-12-01T07:41:44Z`, 1 comment) — *Lessons Learned.***
   - `Goshujinsama` (linking `toward-a-cognitive-core`) warned that strong short/medium-range local recurrence (Mamba2 / H-Net) can **starve a Titans core memory system** on NIAH, and recommended investigating **Continuum Memory System (CMS)** as MLP/FFN augmentation and **Self-Modifying Titans (SMT)** (`jrz97619761` replied `07:41Z`).
   - **Action:** Launched `VPS-W23-CODEX-RECURRENCE-STARVATION-SMT-CMS` (`feat/recurrence-starvation-smt-cms`) measuring `live M - reset M` starvation across `tmt0`/`tmt1`/`gdn`/`cms + Titans` and testing `SMT` + `CMS-FFN` on seeds `(1056..1100)`.

5. **`D#50` [Ideas] (`reyvvon`, updated `2026-12-01T09:30:23Z`, 1 comment) — *Implement CI/CD checks to run.***
   - Proposed `.github/workflows/ci.yml` covering Python `3.13/3.14` `pytest -q` and wheel packaging smoke test (`tmt --version`, `tmt help`), queued behind `PR#44` (`test-cleanup -> experiments`).
   - **Next-Wave Alignment:** Keep our tests CPU-safe (with guarded Metal tests) and ensure `commands.md` / CLI packaging remains intact when staging PR drafts.

6. **`D#47` [Ideas] (`doctor112-1`, updated `2026-12-01T07:42:21Z`, 3 comments) — *Decentralized Training.***
   - `doctor112-1`, `7Sovaren`, and `jrz97619761` discussed heterogeneous layer chaining (4090 vs 4060), inter-node activation compression without precision loss, ZK/PoW spam prevention, and hardware kernel non-determinism vs malicious nodes.
   - **Action:** Launched **`VPS-W23-CODEX-DILOCO-HETEROGENEOUS-CHAIN`** (`feat/diloco-heterogeneous-chain`, stacked on `origin/feat/gdn-cms-block`) benchmarking heterogeneous `2+4` vs `3+3` layer chaining (`tmt0`/`gdn`), boundary `fp32`/`int8`/`int4`/top-k compression, and `4`-peer `int8` DiLoCo separation of benign `1e-4`/`1e-3` FP nondeterminism vs corrupt peers on fresh seeds `(4001..4045)` (building on `APPROVED` `feat/diloco-p2p-proto` PR Draft `#6`).

7. **`D#45` [Ideas] (`Mehdi-Badawi`, updated `2026-11-30T00:22:03Z`, 1 comment) — *Offering compute and continual-learning evaluation for TMT.***
   - Collaboration kickoff between `Mehdi-Badawi` and `jrz97619761`.

8. **`D#40` [Announcements] (`jrz97619761`, updated `2026-11-19T11:39:12Z`, 0 comments) — *I'm adding discussions!***
   - Launch announcement for repository Discussions.

---

## Upstream Open PRs & Relevant Issues Context (`2026-12-02T00:09Z`)
- **Open PRs:** `PR#44` (`reyvvon`: *Test cleanup*, `test-cleanup -> experiments`, `2026-12-01`), `PR#39` (`jrz97619761`: *Code cleanup before final merge*, `experiments -> main`, `2026-11-30`).
- **Highlighted Open Issues Alignment:** `I#53` (*Reach out for GPUs* — `beepbop-robotymop` offer + `jrz97619761` reply on non-X contact), `I#48` (*Consider prioritizing hybrid recurrent-attention architectures* — active in **`R-W25-NEON-I48-HYBRID-RECALL-HEADROOM`**), `I#15` (*Knowledge graph without overcrowding weights* — active in **`R-W25-GROK-I15-KG-PPR-GDN-2HOP`**), `I#10` (*structured eligibility traces, multi-timescale complex recurrence, and bounded associative memory* — active in **`R-W25-HYDROGEN-I10-COMPLEX-RTRL`**), `I#9` (*Parallel training processes* — addressed in PR Draft `#3`), `I#8` (*Collaborative p2p training* — PR Draft `#6` & `D#47`), `I#7` (*Attention integration* — active in `I#48` hybrid sprint).
