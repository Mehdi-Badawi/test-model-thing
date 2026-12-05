> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w70-i55-nondegen-rlvr-theorizer-peer-taste-v2` *(local on VPS pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `dc8c283e538471f29d2263fcaf1f9be3287b00c4` *(1-file report-only child directly over immutable freeze `ce7d7f7a3613f8fca772d51c7bd004b701bf942b`, certified base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; `0`-byte diff across all 5 frozen files vs both freeze & prior `192a9d1a`; `0` `.local` emails; ZERO Co-Authored-By trailers; BOM-free LF; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`9/10`, `0 Blocker / 0 Major / 1 Minor / 0 Info`)** (`VPS-REAUDIT-CODEX-W70`, `mcp:fdefef1f-9d21-4349-b40c-6cba617643d1`, `codex/gpt-6.2-sol medium serviceTier=default`, closing prior `M1` & `m2` from `VPS-AUDIT-CODEX-W70` `mcp:6a00af33-bd6d-4ced-9e62-607d30b2cb2b` where `4,816/4,816` full Linux CPU pytest passed in `27m 04s` on the identical 5 frozen files; live `--mode audit` `exit 0` directly on `audit/w70-v2-dc8c283e` [`2.1649348980190553e-15`, SHA `d0ff7b80e2aba3437afdbb10a47f0bdb40c30dc910a79c33a1b1fa2463cef3d1`], `--mode audit --out ''` `exit 2`, `56/56` W70 runtime tests `0077`/`0022`, `test_optimizer_traces_once` `1/1`, stdlib recompute max error `4.44e-16` across `12` p-values)

# PR Title: `I#55`: Non-Degenerate Proof-Checker Theorizer-Prover RLVR (`>= 45%` SFT Dev Gate) & Individualized Peer-Taste Critics (`n = 8`)

## Summary & Honest Held-Out Results (`(10012001..10012078)`, `n = 8`, `df = 7`, `1,159.76 s <= 2,400 s`, `24,336` Trainable Params)
Wave 70 (`feat/w70-i55-nondegen-rlvr-theorizer-peer-taste-v2`) establishes a non-degenerate exact proof-checker benchmark across Domain A and compositional Domain B (`7:1` depth-1/depth-2 mix), clearing the mandatory SFT learnability floor (`54.17%` held-out Domain A vs Wave 68's `2.3%` SFT / `0.2–0.4%` RL floor) and testing `jrz97619761`/`opfromthestart`'s peer-taste critic mechanism on `10%` exact labels + `90%` unlabelled conjectures (`Domain B scratch = 28.28%`):

| Arm | Domain A Greedy | Domain A Sampled | Domain B Zero-Shot | Domain B Adapted | Domain B Δ vs Scratch | Unseen-Rater Alignment | Hacked Share (Pooled / Seed Mean) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Fixed-corpus SFT` | `54.17%` | `46.52%` | `13.44%` | `27.81%` | `-0.47` | — | — |
| `Static curriculum RLVR` | `28.70%` | `28.71%` | `19.38%` | `26.41%` | `-1.88` | — | — |
| `Naive theorizer RLVR` | `20.57%` | `20.56%` | `9.22%` | `27.34%` | `-0.94` | — | — |
| `Frontier theorizer RLVR` | `10.78%` | `10.79%` | `9.06%` | `25.47%` | `-2.81` | — | — |
| `Echo critic` | `11.20%` | `11.20%` | `7.03%` | `24.69%` | `-3.59` | `0.0571` | `0.9198` / `0.9599` |
| `Diverse peer critics` | `11.77%` | `11.80%` | `9.06%` | `28.13%` | `-0.16` | `0.4407` | `0.4389` / `0.1584` |

1. **Non-Degenerate Learning & Frontier Theorizer Tradeoff:** `Fixed-corpus SFT` reached `54.17%` Domain A greedy solve rate (beating `Frontier theorizer RLVR` by `+43.39 pp`, `Holm p = 0.00009`), while `Static curriculum RLVR` (`28.70%`) outperformed `Frontier theorizer RLVR` (`+17.92 pp`, `Holm p = 0.020`). Zero Domain B transfer contrast reached statistical significance (and constant `A0.` baseline solves `22.34%` of Domain B, disclosed transparently).
2. **Diverse Peer Critics vs Echo Critic (`M1` Estimands Explicitly Separated):**
   - **Unseen-rater alignment:** `0.4407` vs `0.0571` (`+0.383611`, `Holm p = 0.0357923`).
   - **Believed-rollout hacked share:** Descriptive pooled rates across active believed rollouts were `0.4389` (swarm; active seeds `380/956` and `80/92`) vs `0.9198` (echo), whereas the registered paired statistical test assigns equal weight to all `8` seeds with abstaining seeds coded as `0`, yielding `0.1584` vs `0.9599` (`Δ = −0.801516`, `Holm p = 0.000328095`), where `6` abstaining swarm seeds account for `89.3%` of the paired difference. Better critic calibration did not translate into higher prover pass (`0.118 vs 0.112`, `Holm p = 0.928812`).
3. **Abstention Centering (`m2` Closed) & Checker Soundness:** Swarm abstention zeroes raw rewards on unaccepted unlabelled rollouts, while per-conjecture centering (`r - mean(r)`, groups of 4, verified `[1, 0, 0, 0] -> [0.75, -0.25, -0.25, -0.25]`) retains gradient weight on those rollouts. Prior and closure checks reproduced `180/180` gold proofs, `918/918` corrupted rejections, `24/24` unreachable conjectures, `3,060/3,060` malformed rejections, and `360/360` false-conjecture rejections (`0.0` leakage controls across all 48 cells).

## Audit Findings & Closure Summary (`PASS WITH FINDINGS`, `9/10`, `B0 / M0 / m1 / I0`)
- **Closed from Prior Audit (`VPS-REAUDIT-CODEX-W70`):**
  - `M1` (estimand separation) & `m2` (per-conjecture abstention centering wording) closed cleanly in the 1-file report child `dc8c283e`.
- **Remaining Non-Blocking Finding (`m1`) & Method Disclosures:**
  - `m1`: Descriptive table (`line 52`) and inference table (`line 86`) leave pooled vs equally-weighted seed aggregation implicit in column headers (while Interpretation explains both clearly; note wording `"mixes two estimands"` in opening interpretation sentence).
  - Pre-freeze calibration disclosed two failed temperature-1 attempts (`0.382`, `0.449`) before greedy attempt 3 (`0.5111` dev A) and pre-freeze removal of an unsound Domain B negation-parity generator check used only on unprovable false conjectures.

## Verified LF SHA-256 Manifest (`dc8c283e538471f29d2263fcaf1f9be3287b00c4`)
- **Freeze Commit:** `ce7d7f7a3613f8fca772d51c7bd004b701bf942b` (direct child of `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; prior report commit `192a9d1afe7c40f9fb35b33fcb12917fcb48d246`).
- **Held-Out Artifacts (VPS `/var/tmp/tmt-w70-i55-nondegen-rlvr-theorizer-peer-taste/*`, `0700` dir, `0600` files, `--mode audit` `exit 0` `max_error = 2.1649348980190553e-15`):**
  - `calibration.json`: `6e7b531e5184cbf76d4ddecae88257addf7e875d46e1ae708134c6339fbb9085`
  - `controls.json`: `b4abdfd1122d8a87fc12bc0222eceaccc24402d7a2132dae5641a23274e17214`
  - `journal.jsonl`: `49296dfa664b8a1271702136a722590c06bd4daecf47ad791fd4ceb9aff3f003`
  - `payload.json`: `d0ff7b80e2aba3437afdbb10a47f0bdb40c30dc910a79c33a1b1fa2463cef3d1`
- **Tracked HEAD Files (`dc8c283e538471f29d2263fcaf1f9be3287b00c4`, verbatim `sha256sum`, `0` CR, `0` BOM):**
  - `docs/w70-i55-nondegen-rlvr-theorizer-peer-taste-prereg.md`: `2fb6ff30014d2e165016d1d45d2645df6b7dee0b8ae44a9e8a7010b4c309d27d`
  - `docs/w70-i55-nondegen-rlvr-theorizer-peer-taste.md`: `ab7f465c76d52d4e8c3d220a99845b444efb43a45fab47536847d89c77d49289`
  - `scripts/run_w70_i55_nondegen_rlvr_theorizer_peer_taste.py`: `4fcdf8e6abcef16ce3139cceea9af46819946a961198c342fb38f026755d4bc1`
  - `src/tmt/model/w70_i55_nondegen_rlvr_theorizer_peer_taste.py`: `42b26dd72cf821e2b97d62e6fff613bbd07fd1795176468e302f7075b622d868`
  - `src/tmt/runtime/w70_i55_nondegen_rlvr_theorizer_peer_taste.py`: `31aaf8f329fb97b23c1ad35c0ffdf74a35870a1a172f742214e0d7586345317a`
  - `test/runtime/test_w70_i55_nondegen_rlvr_theorizer_peer_taste.py`: `f6a81d0f5075633a407d7694106e7a74bb482e51c48f2bc4363d66be3756857a`
