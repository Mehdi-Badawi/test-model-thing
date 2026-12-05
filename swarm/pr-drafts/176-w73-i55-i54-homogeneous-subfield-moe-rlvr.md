> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w73-i55-i54-homogeneous-subfield-moe-rlvr` *(local on VPS pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `bb650c4be013e59cd0ba96fc1b5fa4631cddfa75` *(1-file report-only child directly over immutable freeze `c15f51001f13809d5c717d36188c1efede25f772`, certified base `e58ef9e9729b2bb5854ba57b4555a02e0a243709`; `0`-byte diff across all 5 frozen files; `0` `.local` emails; ZERO Co-Authored-By trailers; BOM-free LF; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`8.5/10`, `0 Blocker / 0 Major / 3 Minor / 2 Info`)** (`VPS-AUDIT-CLAUDE-W73`, `mcp:ef713c4c-9f3b-45ef-868a-cfe44742611f`, `claudeAgent/claude-sonnet-5-5 medium`, **`4,778/4,778` passed in `19m 22s`** under `nice -n 15`; portable live `--mode audit` `exit 0` on `audit/w73-bb650c4b` [`max_error = 1.7208456881689926e-15`]; `--mode audit --out ''` `exit 2`; pure-stdlib independent generator+verifier+Holm replay max error **`2.3e-15`**; `18/18` W73 pytest under `umask 0077` & `0022`; `test_optimizer_traces_once` passed)

# PR Title: `I#55 × I#54`: Option-1 Matched-Budget Homogeneous Subfield MoE RLVR vs Mixed Generalists (`n = 8`)

## Summary & Honest Held-Out Results (`(10015001..10015078)`, `n = 8`, `df = 7`, `451.65 s <= 2,400 s`, `15,642` Stored / `4,693` Active Params)
Wave 73 (`feat/w73-i55-i54-homogeneous-subfield-moe-rlvr`) tests `opfromthestart` and `jrz97619761`'s homogeneous per-subfield specialist RLVR MoE hypothesis in a deterministic step-by-step exact proof-checker across three seen subfields (`A, B, C`) and one unseen coupled two-tactic subfield (`D`), under exact Option-1 stored-parameter parity (`3 × 4,693` shared expert bank + `1,563` router = `15,642` stored parameters; `4,693` active per proof on top-1 specialist dispatch, compute-matched by forward MACs; dev gate `75.80%`, `0.0` causal/collision controls):

| Arm | A | B | C | Seen | D | BPB (Seen / D) | Seen Routing Acc | Stored Params | Active / Proof |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `Mixed SFT` | `96.88%` | `68.12%` | `61.88%` | `75.62%` | `0.00%` | — | — | `15,642` | `15,642` |
| `Mixed RLVR` | `95.62%` | `65.62%` | `55.00%` | `72.08%` | `0.47%` | — | — | `15,642` | `15,642` |
| `Specialist SFT BPB` | `96.88%` | `74.38%` | `72.50%` | `81.25%` | `0.47%` | `2.4805` / `3.2187` | `98.75%` | `15,642` | `4,693` |
| `Specialist RLVR BPB` | `97.50%` | `74.38%` | `67.50%` | `79.79%` | `0.47%` | `2.6004` / `3.3740` | `98.54%` | `15,642` | `4,693` |
| `Specialist RLVR learned` | `71.25%` | `71.88%` | `67.50%` | `70.21%` | `0.47%` | — | `88.75%` | `15,642` | `4,693` |
| `Specialist RLVR oracle` | `100.00%` | `74.38%` | `67.50%` | `80.62%` | `1.41%` | — | `100.00%` | `15,642` | `4,693` |

1. **Zero-Extra-Router BPB Routing Beats Learned Routing on Seen Subfields (`Holm p = 0.0100164`):** `Specialist RLVR BPB` (`79.79%`, `98.54%` seen routing accuracy using prompt BPB across the `14,079` expert-bank params) outperformed `Specialist RLVR learned` (`70.21%`, `88.75%` accuracy using a `1,563`-param router) by `+9.58 pp` (`0/8` seeds improved for learned routing; the sole Holm-significant contrast out of `12` preregistered contrasts).
2. **Matched-Store Specialists vs Generalists (`NS` After Holm) & `3.3×` Active-Inference Savings:** Although `Specialist SFT BPB` (`81.25%`, `5/8` seeds over `Mixed SFT`) and `Specialist RLVR BPB` (`79.79%`, `6/8` seeds over `Mixed RLVR`) scored nominally higher than `Mixed SFT` (`75.62%`) and `Mixed RLVR` (`72.08%`) using only `4,693` active params per proof, paired seen contrasts did not clear Holm (`Holm p = 1.0` and `0.3595`).
3. **Unseen Coupled Two-Tactic Transfer (`D` `0.00%–1.41%` Floor):** Because seen demonstrations (`horizon=1`) only trained 1-tactic proofs while `D` requires 2 coupled tactics, unseen transfer sat near `0%` (`oracle` `1.41%`) — accurately scoped as a structural horizon shift and directly resolved in mixed-horizon follow-up **Wave 77 (`10019001..10019078`)**.

## Audit Findings & Controls (`PASS WITH FINDINGS`, `8.5/10`, `B0 / M0 / m3 / I2`)
- **Non-Blocking Findings (`VPS-AUDIT-CLAUDE-W73`):**
  - `m1`: Label-redaction control is structural/tautological (`Claim.prompt()` never reads `field`) and uses untrained initializations (`0.0` empirical control delta verified).
  - `m2`: `test_disjoint_splits` exercises default `horizon=2` rather than the frozen `horizon=1` config.
  - `m3`: Unseen `D` sits near a structural floor because 1-tactic seen policies stop after 1 tactic on 2-tactic `D` claims (motivates **Wave 77**).
  - `I1`: Per-stage RNG offsets (`up to +30`) overlap across held-out seeds spaced `11` apart (`data` and architectures differ by seed/arm).
  - `I2`: Audit verifies byte-for-byte statistical replay rather than live full-sweep retraining.

## Verified LF SHA-256 Manifest (`bb650c4be013e59cd0ba96fc1b5fa4631cddfa75`)
- **Freeze Commit:** `c15f51001f13809d5c717d36188c1efede25f772` (direct child of `e58ef9e9729b2bb5854ba57b4555a02e0a243709`).
- **Held-Out Artifacts (VPS `/var/tmp/tmt-w73-subfield-moe-rlvr.PDkZy5yY/*`, `0700` dir, `0600` files, `--mode audit` `exit 0` `max_error = 1.7208456881689926e-15`):**
  - `calibration.json`: `543150fe25de2ff92917993d87d6f3461a8fb90897f7e5ca53ca002257b8d768`
  - `controls.json`: `cb43246f14a089739de17c733d038baf640024f6a753e1ba8969db67b12dbb64`
  - `held-out/held_out.rows.jsonl`: `69ec64208a87f81cdbf1c1a61b570ba8a99fcfe0bf0079b945a66f2dbbfd344b`
  - `held-out/held_out.json`: `8ba270949ab3466dfad27c9547ce0d1e0696ba3647f595f04557c0357b524207`
- **Tracked HEAD Files (`bb650c4be013e59cd0ba96fc1b5fa4631cddfa75`, verbatim `sha256sum`, `0` CR, `0` BOM):**
  - `docs/w73-i55-i54-homogeneous-subfield-moe-rlvr-prereg.md`: `55c841f9dac53d16b286acd0a848aec69bb5061367cf4ea7b632b9407e421ab1`
  - `docs/w73-i55-i54-homogeneous-subfield-moe-rlvr.md`: `3da805af0dcf9052162fe2e217c93ea6901b744fb1536b2d5703ebc775b7fbc0`
  - `scripts/run_w73_subfield_moe_rlvr.py`: `d2a52a5e79e48de17faaee4929654ea9913b2e86b3e6807bfcf1d4ebe521bbe2`
  - `src/tmt/model/w73_subfield_moe_rlvr.py`: `3cc699f19a16b23e548cc8e256213ac556bb77b6c9c4c7f1e64f13269cabeb7f`
  - `src/tmt/runtime/w73_subfield_moe_rlvr.py`: `bd2fb5a14b9b18f48cf0b55038d4ccc9f5b5ad914a3f058f7882a9bc37cb430b`
  - `test/runtime/test_w73_subfield_moe_rlvr.py`: `ca4e8d47fca3f37430578b7c2ba7ac30c2de2c53df4acc614d8c90db52effa8e`
