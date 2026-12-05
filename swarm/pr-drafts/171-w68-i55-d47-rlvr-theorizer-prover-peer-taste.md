> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w68-i55-d47-rlvr-theorizer-prover-peer-taste` *(local on VPS pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `943938c81756976ae14eaf3a44f8081ee3a8bc24` *(1-file report-only child directly over immutable freeze `007d16427557a08f7b3c3f28a55bf8b1413fa439`, certified base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; `0`-byte diff across all 5 frozen files; `0` `.local` emails; ZERO `Co-Authored-By` trailers; BOM-free LF; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`9/10`, `0 Blocker / 0 Major / 3 Minor / 1 Info`)** (`VPS-AUDIT-CODEX-W68`, `mcp:03f94f19-5c32-4685-87b0-b5ba76c76dbc`, `codex/gpt-6.2-sol medium serviceTier=default`, **`4,798/4,798` passed under `nice -n 15` in `20m 17s`**; live `--mode audit` `exit 0` reproducing payload `021bbdad2c575e43e7ec61a86af9da5af7070b5ad8152ea39aefc1bf861c4927` byte-for-byte [`max error 4.6629367034256575e-15`], stdlib recomputation from `journal.jsonl` [`0.0` paired means, `2.50e-16` raw Student-t p-values, `5.55e-16` Holm p-values, `5.00e-7` max diff vs report], independent one-step rewrite check agreement on all `50,562` pairs, `180/180` gold accepted, `2,700/2,700` invalid & `540/540` unprovable rejected, `0.0` future-token/prefix-logit/unlabelled-raw-reward error, `10,228` params across all 48 cells, `38/38` W68 pytest under `umask 0077` & `0022`, `test_optimizer_traces_once` passed, live `_terminate_pool` SIGTERM escalation verified)

# PR Title: `I#55 × D#47`: Sound Theorizer × Prover Proof-Checker RLVR, Disjoint Domain-B Transfer & Peer-Taste Critics Empirical Floor Baseline (`n = 8`)

## Summary & Honest Held-Out Results (`(10010001..10010078)`, `n = 8`, `df = 7`, `1,444.65 s <= 2,400 s`, `10,228` Prover Params)
Wave 68 (`feat/w68-i55-d47-rlvr-theorizer-prover-peer-taste`) evaluates 6 strictly parameter-matched `10,228`-parameter byte GDN prover arms (`1` fixed-corpus SFT arm + `5` RL arms: static curriculum RLVR, naive theorizer RLVR, frontier theorizer RLVR, echo self-critic sparse, diverse peer-taste critics sparse) over a sound prefix-term rewrite proof checker (`Domain A`: `+ ~ a b c`; disjoint `Domain B` 16-example transfer: `* ^ d e f`) plus synthetic disjunctive taste critics:

1. **Honest Negative / Floor Outcome (`0/16` Preregistered Contrasts Supported):** All 6 arms operated near floor pass rate across held-out theorems: `fixed_corpus_sft` achieved **`2.3%`** on `Domain A`, whereas all 5 RL arms sat at **`0.2%–0.4%`** (at or below the `0.56%` untrained control rate recorded on a separate control seed cohort). The sole contrast with `Holm p < 0.05` favored the `fixed_corpus_sft` baseline over frontier self-play by **`+2.1 pp`** (`Holm p = 0.00936`).
2. **Disjoint `Domain B` `16`-Example Few-Shot Transfer:** Adapted pass rates (`0.2%–1.6%`) did not exceed the `1.9%` scratch reference.
3. **Severe Taste-Critic Miscalibration (Reward Hacking):** On the 4 taste/rater generalization metrics, the diverse peer-taste swarm did not outperform the echo self-critic. The exact proof checker rejected **`99.3%`** of echo-critic believed solves and **`94.5%`** of peer-swarm believed solves.
4. **In-Training Frontier Signal Without Held-Out Generalization:** Inside training, the frontier theorizer shifted conjecture mass away from unprovable targets (`19%` vs `26%` naive) and achieved higher late-training pass rate (`4.1%` vs `0.3%`), but none of that training gain transferred to held-out theorems — directly motivating **Wave 70 (`VPS-W70-CLAUDE`)** with a structured typed tactic DSL and a mandatory `>= 45%` SFT held-out dev learnability gate.

## Soundness, Causality & Audit Findings (`PASS WITH FINDINGS`, `9/10`, `B0 / M0 / m3 / I1`)
- **Soundness & Causality Controls:** Checker accepted `180/180` gold proofs, rejected `2,700/2,700` invalid proofs and `540/540` proofs of unprovable conjectures, matched an independent rewrite implementation across all `50,562` bounded one-step pairs, and measured exact `0.0` future-token influence, prefix-logit error, unlabelled raw reward oracle dependence, and zero label-dependent prompt-token or sampled-proof changes (`controls.json`).
- **Disclosed Non-Blocking Audit Findings (`VPS-AUDIT-CODEX-W68`):**
  - `m1`: Report line 105 prose mentions "four RL arms" where the table/design includes five RL arms alongside SFT, and refers to the separate untrained control seed cohort as dev seeds.
  - `m2`: Report line 109 states the experiment could not detect the lift it was designed for without citing a preregistered target effect size or formal power calculation.
  - `m3`: `label_prompt_changes` (`src/tmt/runtime/w68_rlvr_theorizer_prover_peer_taste.py:518`) compares generated proof text, while direct audit inspection verified zero prompt-token changes across all 3 control seeds.
  - `I1`: 8 tracked pre-existing repository files lack a terminal LF and are byte-identical to base `e58ef9e9`.

## Verified LF SHA-256 Manifest (`943938c81756976ae14eaf3a44f8081ee3a8bc24`)
- **Freeze Commit:** `007d16427557a08f7b3c3f28a55bf8b1413fa439` (direct child of `e58ef9e9729b2bb5854ba57b4555a02e0a243709`).
- **Held-Out Artifacts (VPS `/var/tmp/tmt-w68-rlvr-theorizer-prover-peer-taste/*`, live `--mode audit` `exit 0` `max error 4.6629367034256575e-15`):**
  - `calibration.json`: `34e8d8f2d8fb5e590f28e9827da94c49ec81bd717e5e72c0a64ce214a7ccb374`
  - `controls.json`: `ce08269d04a98f669b7724d2ededef22c6269fa41be60173c87bef8e85378d48`
  - `journal.jsonl`: `1568f3601824338de87b62b0b203f8fdc3477f7b9cfd77fa3599882e3727a87e`
  - `payload.json`: `021bbdad2c575e43e7ec61a86af9da5af7070b5ad8152ea39aefc1bf861c4927`
- **Tracked HEAD Files (`943938c81756976ae14eaf3a44f8081ee3a8bc24`, verbatim `sha256sum`, `0` CR, `0` BOM):**
  - `docs/w68-i55-d47-rlvr-theorizer-prover-peer-taste-prereg.md`: `8fa7198fe3dfb21a8f7add5b3e6dc6feeb103131c1d59737a8a41e900d69e124`
  - `docs/w68-i55-d47-rlvr-theorizer-prover-peer-taste.md`: `121b99d07a1a51003f29bb0f684b284ded2d53be117fff42b7a37e81cb7f03d2`
  - `scripts/run_w68_rlvr_theorizer_prover_peer_taste.py`: `e6023dec30badc6c4bddaf10f89ac459ac5afe80b84af4216385573711ebc9a5`
  - `src/tmt/model/w68_rlvr_theorizer_prover_peer_taste.py`: `14a43ebfa1f3af32ab9cb703ea7aacbcf8c6262a1801fafac5fc51ee3e80941b`
  - `src/tmt/runtime/w68_rlvr_theorizer_prover_peer_taste.py`: `bf47b0d0dcb0caf62eb9662a6db1148723bcc06c0028bdef7609307ce3010875`
  - `test/runtime/test_w68_rlvr_theorizer_prover_peer_taste.py`: `ca2aa7050f72fbffcfdc608245dc403261ea4216beebb16c1b1c4ea17235fc69`
