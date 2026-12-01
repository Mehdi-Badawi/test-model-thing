> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `feat/streaming-portable-sig` (local commit stacked on `eba00bf`; resolves PR Draft #13's Medium portable-signature caveat — push/sync to `Mehdi-Badawi/test-model-thing` before opening) -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `bb2ebb5c601d42c743cf5ce4619a32093e4d5349`
> - **Cross-Family Audit Verdict:** **APPROVE** (`claude-sonnet-5-5`, 0 Critical / 0 High / 0 Medium, 3 Low documentation/runtime notes)

# PR Title: Use portable content+relative-path SHA-256 corpus signatures and harden forged stream cursor bounds

## Summary
- Upgrades `ByteFiles.signature()` (follow-on to `eba00bf`, [PR Draft #13](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/13-streaming-bytefiles.md)) to compute bounded-memory SHA-256 digests (`v2:` + ordered relative path, file size, and streamed content digest via `hashlib.file_digest`) with **zero timestamp/absolute-path dependence**.
- Enables seamless `--resume` across timestamp updates (`touch`), corpus copies, and directory moves while immediately detecting mid-file same-size/same-mtime byte edits, truncation, added/reordered files, and legacy path+mtime signatures.
- Hardens forged header and cursor deserialization bounds (`byte_offset >= 2**63`, past-EOF offsets, invalid negative/bool/None/float fields, `chunk_size == 0`, out-of-range `file_index`) to raise clean `ValidationError` atomically without mutating checkpoints.

## Diff Scope vs `experiments`
- 3 files changed on top of `eba00bf` (`checkpoint.py`, `runtime.py`, tests; 5 files vs `experiments`). `LICENSE.md` untouched (MIT). Zero PII, hostnames, local paths, or artifacts committed.

## Verification
- **Full Pytest Suite:** `113 passed in 64.98s` (independent CPU audit on Python 3.12).
- **Independent Audit Probes Passed:**
  - **Portable Chained Resume:** Chained resume sequence across `touch` (+5s mtime shift), corpus copy, and directory move matched uninterrupted 40-step training **bit-identically across all 27 parameter + optimizer tensors** in both byte and BPE modes (`opt_step 40`, `done 18`).
  - **Adversarial Tampering & Forged Header Rejection:** Same-size/same-mtime byte edit at byte `150,000`, truncation, extra file, reordered files, legacy 64-hex signature, `byte_offset = 2**63`, past-EOF offset, negative/bool/None/float indices, and `chunk_size = 0` ALL raised clean `ValidationError` while preserving original checkpoint SHA-256 bytes untouched.
  - **Constant `O(1)` Memory Scaling (`tracemalloc`):**
    - `2 MiB` corpus: `signature` peak `267,877 B`, `iter_chunks` `137,117 B`, `validate` `137,117 B`
    - `16 MiB` corpus: `signature` peak `267,879 B`, `iter_chunks` `137,118 B`, `validate` `137,118 B`
    - `64 MiB` corpus: `signature` peak `267,879 B`, `iter_chunks` `137,118 B`, `validate` `137,118 B`

## Transparent Notes from Audit (Informational Low Items)
1. *(Startup I/O)* Hashing full file contents reads `O(corpus bytes)` once per `TrainingRun` construction (memory remains constant ~`268 KiB` via `hashlib.file_digest`).
2. *(Python requirement)* Relies on Python `3.11+` `hashlib.file_digest` (document minimum version if project targets older Python).
3. *(Intentional scope)* Signatures key on paths relative to the glob root; renaming internal files or changing the glob root fails closed with `ValidationError`.
