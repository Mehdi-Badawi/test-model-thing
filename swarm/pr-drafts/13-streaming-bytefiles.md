> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `feat/streaming-bytefiles` (local commit pending push/sync to `Mehdi-Badawi/test-model-thing`) -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `eba00bf753b293c5328e45b450734a3fba24fd32`
> - **Cross-Family Audit Verdict:** **APPROVE** (`claude-sonnet-5-5`, 0 Critical / 0 High, 1 non-blocking Medium note, 3 Low notes)

# PR Title: Add memory-bounded streaming `ByteFiles` iteration and step-exact byte/BPE checkpoint resume

## Summary
- Replaces whole-corpus memory eager loading during training with bounded streaming (`64 KiB` file-aligned chunks) and checkpointed `(file_index, offset)` resume in both byte and BPE modes:
  - **Constant Memory Footprint:** Streaming `iter_chunks` and `validate` hold constant `137,042 B` `tracemalloc` peak (`137,130 B` full pipeline benchmark) regardless of `2 MiB` vs `16 MiB` corpus size (compared to linear `2,102,378 B -> 16,782,442 B` growth for legacy `get()`).
  - **Step-Exact Resume Across Byte & BPE Modes:** Confines BPE merges cleanly to file-aligned `64 KiB` windows and encodes only unconsumed window suffixes on resume; preserves full backward compatibility for Checkpoint v2 files (older checkpoints without a cursor start a clean corpus pass).
  - **Legacy API Compatibility:** Preserves legacy `ByteFiles.get` / `validate` / `load` behavior cleanly with additive keyword-only `corpus=` parameters on `save` and `dump_headers`.

## Diff Scope vs `experiments`
- 5 files changed under `src/` and `test/`. `LICENSE.md` untouched.

## Verification
- **Full Pytest Suite:** `97 passed in 1.64s` (independent CPU audit).
- **Independent Audit Probes Passed:**
  - **Exact Step-for-Step Resume:** `0` mismatches across `10` adversarial matrices covering byte & BPE modes, chunk sizes `{1, 2, 5, 7, 64}`, empty/1-byte/malformed-UTF8 files, chained multi-interrupts, and periodic save crash-recovery, plus real `tmt train` `SIGINT` CLI resume matching uninterrupted runs across `43/43` tensors.
  - **BPE Suffix Property:** `0` mismatches across `85,254` token boundaries over `3,000` random merge tables.
  - **Corpus & Checkpoint Fuzzing:** Identical legacy `ByteFiles` outputs across `300` random corpora × `11` budgets, bidirectional Checkpoint v2 compatibility, `16` truncated/corrupt checkpoint cases matching baseline errors, and `20` forged cursor variants.

## Transparent Notes & Pre-Open Checklist from Audit
1. *(Medium — Signature Portability)* `ByteFiles.signature` hashes resolved absolute file paths, sizes, and `mtime_ns`, so copying, rsyncing, or `touch`ing an identical corpus triggers a safe fail-closed `ValidationError` rather than resuming across paths/timestamps (a follow-on portable-signature improvement is already underway).
2. *(Low #1)* Hand-crafted forged headers with `chunk_size >= 2^63` raise raw `OverflowError` rather than `ValidationError`.
3. *(Low #2)* Hand-crafted forged cursor `(len(files), 0)` fails during stream iteration rather than at load time.
4. *(Low #3)* BPE tokens no longer cross `64 KiB` file-aligned window boundaries on files larger than `64 KiB` (documented in `commands.md`).
