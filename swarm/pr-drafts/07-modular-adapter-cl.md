> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `feat/modular-adapter-cl` (local commit pending push/sync to `Mehdi-Badawi/test-model-thing`) -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `ee9a6f524c964e4d19f01507cf235d5f8b74716d`
> - **Cross-Family Audit Verdict:** **APPROVE** (`claude-sonnet-5-5` re-audit, **0 Critical / 0 High / 0 Medium / 0 Low open**)

# PR Title: Add revocable modular adapter block (`modular_cl`) with slot isolation and selective freezing

## Summary
- Introduces a modular continually-learned adapter block (`src/tmt/model/modular_cl.py`, abstract `Block` extraction in `src/tmt/model/block.py`, registry hook in `src/tmt/model/blocks.py`, optimizer moment masking in `src/tmt/model/model.py`):
  - **Isolated Slot Parameters & Additive Composition:** Allocates per-slot low-rank adapters with selective freezing and AdamW moment masking (`constrain_update` clears `m` and `v` for frozen/inactive slots across compiled and uncompiled optimizer paths).
  - **Slot-Local Revocation (`revoke_slot`):** Cleanly reverts a specific slot's fallback contribution (documented honestly that shared trunk/encoder/decoder drift can still remain when un-frozen).
  - **Strict Runtime Validation:** Enforces `validate_runtime` across `Block.restore`, pre-mutation `Model.restore`, and `checkpoint.load`, rejecting `NaN`/`Inf` in `accepted_down` and `accepted_up` while keeping snapshots unchanged on rejected restores.

## Diff Scope vs `experiments`
- 5 files touched: `src/tmt/model/block.py`, `src/tmt/model/blocks.py`, `src/tmt/model/model.py`, `src/tmt/model/modular_cl.py`, and `test/model/test_modular_cl.py`.

## Verification
- **Full Pytest Suite:** `84 passed in 12.73s` (all 8 prior audit findings verified resolved; **0 open High/Medium/Low issues**).
- **Verified Invariants:** Deterministic slot isolation & additive binding checks, frozen/inactive AdamW moment clearing, and non-finite restore/checkpoint rejection.

## Honest Mixed Empirical Results (`seeds=[11, 22, 33]`, Multi-Token `tmt0` Loss, Matched `0.05x` Trunk LR)
Matched parameter budget within `1.3%` (`6,689` vs `6,605` params), comparing oracle-routed `modular_oracle`, cosine-routed `modular_cosine`, and parameter/LR-matched `tmt0_matched`:

| Metric / Seed Group | `modular_oracle` | `modular_cosine` | `tmt0_matched` |
|---|---|---|---|
| Retained B top-1 target | Kept across all 3 seeds | Kept across all 3 seeds | Kept across all 3 seeds |
| B NLL before -> after (nats, seeds `11 / 22 / 33`) | `0.0589->0.0501` / `0.0213->0.0296` / `0.0319->0.1614` | `0.0589->0.0501` / `0.0142->0.0574` / `0.0273->0.0610` | `0.0354->0.1926` / `0.0116->0.0438` / `0.0189->0.0616` |
| D revised top-1 (`Yes/No`, seeds `11 / 22 / 33`) | `No / Yes / Yes` (`P=0.0610 / 0.9759 / 1.0000`) | `No / No / Yes` (`0.0610 / 0.0961 / 0.7371`) | `Yes / Yes / Yes` (`0.5756 / 0.8106 / 0.9339`) |

*(Audit Note: `test_synthetic_retention_and_propagation` prints full per-seed JSON metrics and asserts individual A/B target checks; cross-arm trade-offs remain mixed—better B preservation on some seeds with weaker D revision—and are preserved transparently above.)*
