> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/lwf-sleep-pareto` -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/buffer-free-lwf-ewc-sleep` `ff012d9`)*
> - **Commit SHA:** `1371a3dfaa6fdf77cdaacb4613a09b418effe378` *(freeze commit `e1a2925c0b3593aac66ca86272a9ad09c41cc472` strictly precedes the report commit)*
> - **Cross-Family Audit Verdict:** **APPROVE** (`claudeAgent/claude-sonnet-5-5`, 0 Critical / 0 High / 3 Medium doc-framing & cross-backend notes / 3 Low)

# PR Title: Evaluate buffer-free LwF-sleep and 10%-buffer hybrid Pareto tradeoffs on held-out seeds

## Summary
- Adds `src/tmt/runtime/lwf_sleep_benchmark.py` and `src/tmt/runtime/lwf_sleep_frozen.py` along with `docs/lwf-sleep-pareto.md`, tuning hyperparameters (`beta_anchor=4.0, T=0.5`) solely on dev seeds `(11, 22, 33)` and freezing `e1a2925c0b3593aac66ca86272a9ad09c41cc472` prior to single held-out evaluation on seeds `(44, 55, 66, 77, 88)`.
- Benchmarks buffer-free arms (`Online`, `Plain LwF`, `Rolling Plain LwF`, `Tuned Buffer-Free LwF-Sleep`) alongside a strict `10%` episodic cap (`6` whole episodes, `6,312 B` via `checkpoint_tensors()`, `9.375%` of the `67,328 B` full buffer) for `10%-Buffer Raw-Only Sleep KL`, `10%-Buffer CE Replay`, `10%-Buffer Hybrid LwF-Sleep`, `Full Sleep Uniform KL (100%)`, and `FormatControl` under exact `64` slow updates per night.

## Diff Scope vs `experiments`
- Stacked on `ff012d9`, adding `src/tmt/runtime/lwf_sleep_benchmark.py`, `src/tmt/runtime/lwf_sleep_frozen.py`, `docs/lwf-sleep-pareto.md`, unit tests under `test/`, and `README.md` index links (`git diff --name-only e1a2925..HEAD -- src test` is empty). `LICENSE.md` untouched (MIT). Zero PII, local paths, or artifacts committed.

## Verification
- **Full Pytest Suite:** `126 passed in 66.35s` (independent CPU audit).
- **Independent Audit Invariants:** Verified zero prior-buffer reads on buffer-free arms, exact `6`-episode (`6,312 B`) buffer cap on reduced-buffer arms, exact `64` slow updates per night across all 9 arms, zero held-out wrapper leakage, deterministic dev selection (`beta_anchor=4.0, T=0.5`), and exact reproduction via an independent primitive re-implementation.
- **Held-Out 5-Seed (`44, 55, 66, 77, 88`) Results:**
  - `Plain LwF` (`0 B` buffer + `26,420 B` anchor): **`77.500 ± 5.590%`** prior / **`68.750 ± 6.250%`** new.
  - `10%-Buffer Hybrid LwF-Sleep` (`6,312 B` + `26,420 B`, `-51.4%` payload vs Full KL): **`75.000 ± 17.678%`** prior / **`67.500 ± 14.252%`** new.
  - `Full Sleep Uniform KL (100%)` (`67,328 B` buffer): `75.000 ± 19.764%` prior / `61.250 ± 16.771%` new.
  - `Tuned Buffer-Free LwF-Sleep` (`0 B` + `26,420 B`): `75.000 ± 8.839%` prior / `52.500 ± 10.458%` new.
- **4-Night Dev Probe (`N4`):** `Online` `70.83% / 100.00%`, `Rolling Plain LwF` `68.23% / 100.00%`, `10% Hybrid` `64.58% / 91.67%`, `Tuned Buffer-Free` `65.10% / 81.25%`, `Full Sleep KL` `63.54% / 72.92%`.

## Audit Disclosures
1. **Held-out variance at `n=5`:** Paired Hybrid minus Full Sleep KL differences are within noise (`mean = 0.0` prior, SD `14–20` pp), and untuned zero-buffer `Plain LwF` exceeds `10%-Buffer Hybrid LwF-Sleep` on both held-out means (`77.50% / 68.75%` vs `75.00% / 67.50%`).
2. **4-night ordering:** At `N4` in the drift probe, buffer-free `Online` (`70.83% / 100.00%`) and `Rolling Plain LwF` (`68.23% / 100.00%`) match or exceed the buffered arms on prior recall (with label-alternation caveats already noted).
3. **Cross-backend float sensitivity:** Borderline `Hybrid N3` drift cells shift slightly across CPU backends (`64.583 -> 65.278` prior, `58.333 -> 54.167` new), while all 5-seed held-out recall and `N1/N2/N4` recall reproduce to the digit.
