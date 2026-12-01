> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `feat/bpe-merge-perf` (local commit pending push/sync to `Mehdi-Badawi/test-model-thing`) -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `795b2d223be614e39bacac9b3905034ab911c4ad`
> - **Cross-Family Audit Verdict:** **APPROVE** (`claude-sonnet-5-5`, 0 Critical / 0 High, 2 non-blocking Medium transparency notes, 5 Low notes)

# PR Title: Optimize BPE merge & encoding throughput via interaction-run segmentation and bit-packed heap merge

## Summary
- Optimizes `BPE.encode`, static `BPE.merge`, and `BPEConverter` (`tiktoken` / `huggingface`) initialization while preserving exact compatibility on standard integer-rank vocabularies:
  - **Interaction-Run Segmentation (`_interaction_runs`):** Splits long byte streams (`>= 1024` bytes) along non-interacting boundaries whose adjacent byte pairs cannot merge (including nested merge operand pairs via token byte boundaries), capping segment merges cleanly at 1024 before fallback.
  - **Bit-Packed Heap Ordering & Linked Sentinels:** Replaces tuple heap ordering with packed `(rank << shift) | index` integers and `-1`/`-2` link sentinels instead of separate liveness state.
  - **Mutated `ranks` Safety Guard:** Checks `ranks != self._original_ranks` and falls back cleanly if a caller mutates `ranks` after construction.
  - Preserves public `BPE.merge(data, ranks)` signature and `ValidationError` conditions/messages.

## Verification
- **Full Pytest Suite:** `86 passed in 2.81s`.
- **Independent Audit Fuzzing (3 seeds, 0 mismatches vs baseline `experiments` `BPE.merge`):**
  - 30,000 random static merge tables (including non-unique, negative, and `+/- 2^70` ranks, self-pairs, lengths 0–200).
  - 6,000 random valid merge graphs across boundary sizes (`0, 1, 2, 8, 9, 1023, 1024, 1025, 2048, 2049, 12000`), `bytearray` inputs, dense alphabets, multi-byte UTF-8, and post-init `ranks` edits.
- **Verified Benchmarks (`scripts/benchmark_bpe.py`, 5 repeats):**

| Workload | Baseline | PR Branch | Speedup |
|---|---:|---:|---:|
| Sparse-interaction prose `encode` (1 MB) | `3,004 ms` | `169 ms` | **`17.8x`** *(best-case fixture)* |
| Static `BPE.merge` (1 MB prose) | `2,881 ms` | `2,293 ms` | `1.26x` |
| Binary `encode` (1 MB) | `1,486 ms` | `444 ms` | `3.4x` |
| Dense `encode` (1 MB) | `6,265 ms` | `3,350 ms` | `1.9x` |
| `BPE.__init__` | `143.9 ms` | `12.7 ms` | **`11x`** |
| `BPEConverter.tiktoken` | `57.9 ms` | `33.3 ms` | `1.7x` |
| `BPEConverter.huggingface` | `90.8 ms` | `12.5 ms` | **`7.3x`** |

- **Independent Audit Real Code-Text BPE Vocab (`.py` corpus):**

| Merges | `1 KB` Speedup | `4 KB` Speedup | `100 KB` Speedup | `1 MB` Speedup |
|---:|---:|---:|---:|---:|
| 500 | `1.1x` | `2.2x` | `3.8x` | **`9.9x`** |
| 5,000 | `1.1x` | `1.8x` | `4.9x` | **`8.7x`** |

## Transparent Notes & Pre-Open Checklist from Audit
1. *(Medium #1 — Adversarial Dense / Large-Vocab Regression)* On an adversarial 50k-merge random-graph vocab where nearly every byte pair interacts, `ranks != self._original_ranks` dict comparisons (~1.3 ms at 50k merges on `>= 1 KB` inputs) plus regex matching were slower than baseline on random bytes (`1 KB: 0.20 -> 2.3 ms`, `8 KB: 1.8 -> 12.1 ms`, `100 KB: 22 -> 93 ms`). Future optimization could use a lightweight version stamp or bypass the interaction regex when most adjacent pairs are active.
2. *(Medium #2 — Workload Framing)* While the sparse-interaction prose fixture hits `17.8x` (`~18.5x` reported on initial run), realistic code vocabularies show `8.7x–9.9x` at 1 MB and `~1.1x` at 1 KB, and static `BPE.merge` is `~1.26x`.
3. *(Low notes)* Non-integer float ranks in the static API (`BPE.merge(b'a'*10, {(97,97): 0.5})`) raise `TypeError` due to bit shifting (`float << int`), whereas real callers use integer IDs; mutating `bpe.vocab` directly without mutating `ranks` is not tracked; existing `ranks: dict[BytePair]` annotation on `BPEConverter.tiktoken` is pre-existing; `scripts/benchmark_bpe.py --profile` relies on repo git history for the hardcoded baseline comparison commit.
