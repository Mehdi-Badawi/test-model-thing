> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `feat/sleep-dreaming-diverse` (local commit stacked on `197c40a`; push/sync to `Mehdi-Badawi/test-model-thing` before opening) -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `fb91c27dfb172e0c9da6551effb65e50f53ac24e`
> - **Cross-Family Audit Verdict:** **APPROVE** (`claude-sonnet-5-5`, 0 Critical / 0 High / 0 Medium, 3 Low informational notes)

# PR Title: Add deduplicated diverse generative dreaming sleep and matched 25%-buffer raw-only controls

## Summary
- Resolves buffer-free dreaming mode's context collapse (`3–8 -> 144` unique generated dream contexts per seed with `SD = 0`) by adding seeded deduplicated diverse branch sampling (`_diverse_dream_sample`), while strictly excluding held-out evaluation wrappers from dream prefixes, sampled targets, and diverse-mode KL logits.
- Adds missing matched **`25%`-buffer raw-only control arms** (`replay_25pct`, `uniform_25pct`, `surprise_gated_25pct`) sharing the exact `64`-update schedule (`16` prior + `32` new + `16` remaining/dream slots) and identical `memory_state` payload (`16,832 B` prior / `84,160 B` resident raw) to isolate what generative dreaming contributes beyond a reduced raw buffer.
- Documents an **honest negative / exploratory finding**: once deduplicated and compared fairly against matched `25%` raw-only controls, `Hybrid Diverse Dreaming + 25% Buffer` (`50.0 ± 12.5%` prior / `70.8 ± 7.2%` new) ties or trails raw-only `25%` controls (`50.0–54.2%` prior / `77.1–83.3%` new), while `Pure Diverse Dreaming (0% buffer)` (`27.1 ± 9.5%` / `89.6 ± 9.5%`) stays close to Online forgetting.

## Diff Scope vs `experiments`
- 7 files changed (`README.md`, `blocks.py`, `model.py`, `checkpoint.py`, `consolidation.py`, `runtime.py`, `test_sleep_consolidation.py`; 3 files changed over `197c40a`). `LICENSE.md` untouched (MIT). Zero PII, host strings, or run artifacts committed.

## Verification
- **Full Pytest Suite:** `114 passed in 46.60s` (independent CPU audit).
- **Independent Audit Reproduction (`scoped_overlap`, `seeds=[11, 22, 33]`, exact `64` slow updates/arm, mean +/- SD):**

| Arm | Prior accuracy (%) | New accuracy (%) | Prior buffer (eps / B) |
|---|---:|---:|---:|
| Online | `25.0 ± 12.5` | `100.0 ± 0.0` | `0 / 0` |
| CE Replay 25% | `54.2 ± 7.2` | `83.3 ± 19.1` | `16 / 16,832` |
| Sleep Uniform KL 25% (raw only) | `54.2 ± 7.2` | `77.1 ± 18.0` | `16 / 16,832` |
| Sleep Surprise-Gated KL 25% (raw only) | `50.0 ± 12.5` | `79.2 ± 26.0` | `16 / 16,832` |
| Pure Diverse Dreaming (`0%` buffer) | `27.1 ± 9.5` | `89.6 ± 9.5` | `0 / 0` (`152,640 B` dreams) |
| Hybrid Diverse Dreaming + 25% Buffer | `50.0 ± 12.5` | `70.8 ± 7.2` | `16 / 16,832` (`152,640 B` dreams) |
| Sleep Uniform KL 100% | **`79.2 ± 7.2`** | `62.5 ± 12.5` | `64 / 67,328` |

- **Audit Slot & Isolation Probes:** Verified exact non-dream slot alignment (`NDNP` repeated), identical `memory_state` across all `25%` arms, exact optimizer `step == prior_updates + 64`, `0` leakage of held-out wrapper `[` in sampling or KL, and reproducible `144` generated / `32` (`pure`) or `16` (`hybrid`) used contexts on every seed.

## Transparent Notes from Audit (Informational Low Items)
1. *(Statistical power)* With `n=3` seeds and `8` evaluation facts, keep the README's exploratory framing (do not overclaim significance across `25%` arms).
2. *(Empty-dream guard)* `_split_replay` could hit `StopIteration` if `dream_sample` ever returned empty with `sleep_steps > 1` (unreachable today; optionally add `require(dreams, ...)`).
3. *(Scope note)* Only `DIVERSE_DREAMING_MODES` slice `dream_excluded_tokens` out of the KL calculation in `_distill_dream`; plain `dreaming` excludes them during prefix/target sampling (documented).
