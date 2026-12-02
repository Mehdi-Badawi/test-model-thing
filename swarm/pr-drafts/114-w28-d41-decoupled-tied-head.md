> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w28-d41-decoupled-tied-head` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `50d76c0e33104f4246d80431ed447ff603a03a02` *(docs-only `M1`/`L2` fix over `33b9cd3d206c46edff27cffbacadf9e84df658c4` and freeze `73a7982f3bb1df05aa0ea76672bc7e3b49c32c5f`; built cleanly on [PR Draft #109](file:///C:/Users/15126/test-model-thing-ops/swarm/pr-drafts/109-w27-d41-weight-tying-batch.md) `97871bdcd` without modifying Wave 27 frozen files; `git diff --binary 73a7982f3bb1df05aa0ea76672bc7e3b49c32c5f..HEAD -- src/ test/ scripts/ docs/w28-d41-decoupled-tied-head-prereg.md` is `0` bytes; `0` `.local` emails across `origin/experiments..HEAD`; `0` tracked `runs/`)*
> - **Cross-Family Audit Verdict:** **`APPROVED` (`0 Critical / 0 High / 0 Medium / 0 Low`)** (`VPS-REAUDIT-CLAUDE-W28-D41-DECOUPLED-TIED-HEAD`, `claudeAgent/claude-sonnet-5-5`, **`180 passed, 0 failed, 0 skipped in 15.56s`** on VPS Linux CPU with `PYTHONPATH=$PWD/src`, closing initial audit `VPS-AUDIT-CLAUDE-W28-D41-DECOUPLED-TIED-HEAD` [`0/0/1/3`, `180 passed in 15.35s`] by updating `"10 metric families"` and adding `§5.10 tput_b1_tok_s` + `Protocol Note (L2)`; `8/8` LF SHA-256 freeze digests verified)

# PR Title: Partner `D#41`: Decoupled Tied Output Heads `< 2%` Follow-Up (`docs/w28-d41-decoupled-tied-head.md` — Honest Negative)

## Summary
Building cleanly on `feat/w27-d41-weight-tying-batch` (`97871bdcd`) without modifying any Wave 27 frozen files or changing `tie_weights=False` / `tied_head_mode="plain"` defaults, this PR adds two opt-in output-side decoupling heads (`<= 2%` extra parameters vs `untied`, preserving `> 40%` `bpe1025` savings without double-counting tied weights):
- **`tied_rmsnorm_scale`:** pre-head `nn.RMSNorm(dim)` + per-token logit bias before transposed shared $E^T$ (`+0.87%` to `+0.98%` extra params vs `untied`; `45.00%` / `42.14%` `bpe1025` savings).
- **`tied_lowrank_proj` (`r=4`):** residual low-rank rotation $h + (hA)B$ + per-token bias before $E^T$ (`+1.27%` to `+1.85%` extra params vs `untied`; `44.70%` / `41.85%` `bpe1025` savings).

## Honest Scientific Verdict (`(27101..27145)`, `80` Runs, `wall = 2,364.80 s`, `opt_step = 320`)
**Neither decoupled tied head resolved the combined Wave 28 task target under the `< 2%` extra-parameter constraint** (`rmsnorm_init_scale = 1.5`, `lowrank_rank = 4`, `lowrank_init_scale = 0.5`, `10` statistical families, `m = 24` Holm per family, `exact_choice_mismatches = 1/80` on `seed=27101 byte:tmt0x3+swa:tied_plain`):

| Question | `tied_rmsnorm_scale` Result | `tied_lowrank_proj` (`r=4`) Result | Verdict |
| --- | --- | --- | --- |
| **`> 40%` `bpe1025` savings & `<= 2%` extra?** | Yes (`45.00%` / `42.14%`; `+0.87%` to `+0.98%`) | Yes (`44.70%` / `41.85%`; `+1.27%` to `+1.85%`) | **Pass** |
| **Closes `byte` prose BPB gap vs `untied`?** | Improved `byte:tmt0` vs `tied_plain` `5/5` (`2.980 -> 2.799`, `-0.182`, `p_raw=0.01822`, `p_holm=0.34611`, still `+0.218` vs `untied` `2.581`); flat on `tmt0x3+swa` (`2.831` vs `2.855`) | **Regressed** vs `untied` (`+0.668` on `tmt0` `5/0/0` `p_raw=0.01438`; `+0.480` on `tmt0x3+swa` `5/0/0` `p_raw=0.01483`) | **Partial / Negative** |
| **Closes `bpe1025:tmt0x3+swa` live recall drop?** | **Worse:** `49.22%` vs `55.00%` `tied_plain` (`-5.78 pp`, `p_holm=0.76210`) & `92.66%` `untied` (`-43.44 pp`, `p_holm=0.00138`) | **Null vs `tied_plain`:** `56.56%` vs `55.00%` (`+1.56 pp`, `p_holm=1.00000`, `2/3/0`; still `-36.09 pp` vs `untied`, `p_raw=0.00417`) | **Negative / Null** |
| **Preserves `byte:tmt0x3+swa` live recall?** | **Severe collapse:** `58.75%` (`1h=72.5% / 2h=45.0%`) vs `97.81%` `tied_plain` (`multihop -50.94 pp`, `p_holm=0.00354`) & `100.00%` `untied` (`-55.00 pp`, `p_holm=0.00530`) | **Preserved:** `98.59%` (`1h=100.0% / 2h=97.2%`, `+0.78 pp` vs `tied_plain`, `p_holm=1.00000`) | **`rmsnorm` collapses / `lowrank` safe** |
| **Memory & throughput impact (`bpe1025`)?** | Preserved `param+opt` (`0.687–0.728` vs `1.250–1.251 MB`) & `B32` peak savings; hurt `bpe1025` BPB (`1.182` vs `0.973`; `1.170` vs `1.025`) | Preserved `param+opt` & `B32` peak savings (`-0.68` / `-0.85 MB` vs `untied`, `p_holm<=0.03618`); matched `tied_plain` `bpe1025` BPB (`0.978`/`1.044`); `tput_b1_tok_s` `0/24` Holm diff (`p_holm>=0.98`) | **Memory/BPE-BPB preserved (`lowrank`)** |

## Verification & LF-Normalized SHA-256 Manifest (`73a7982f3bb1df05aa0ea76672bc7e3b49c32c5f`)
- **Pytest:** `180 passed, 0 failed, 0 skipped` (`16.40s` Host R WSL1 CPU post-docs; `15.56s` VPS Linux CPU final re-audit `VPS-REAUDIT-CLAUDE-W28-D41-DECOUPLED-TIED-HEAD`); `0.0` prefix causality across both modes and architectures; checkpoint round-trip + atomic finite checks verified.
- **LF SHA-256 digests (`8/8` verified at freeze and `HEAD`):**
  - `src/tmt/model/model.py` (`dee7f4f53df935a4714ff4eab3b0e56040369e3ce541da1a4e0c0ffdaa1cd7e0`)
  - `src/tmt/model/hybrid.py` (`9110ae9a13524fa655368e8b05701f5f54199cf82cbf2c513c92eacbda7c8c16`)
  - `src/tmt/runtime/checkpoint.py` (`2f9a6f7710070d4237460930b11e0fda4236cec9207ed0ed84213f6dfecbf675`)
  - `src/tmt/runtime/w28_decoupled_tied_head_benchmark.py` (`53fdbfb9a7691f5747631507d3743183b9b55cd0914c5991bcd5af92252493c0`)
  - `test/model/test_decoupled_tied_head.py` (`a289037d93cdd85aa47b1cc32e24c8f85c849f3c69b24117d3d32a76f61d1bfd`)
  - `scripts/w28_d41_report.py` (`818db98b45f79059e95140af40eae27e58ab6614da3864a51f6f7fd086224506`)
  - `scripts/w28_d41_digests.py` (`f6f70b2008b52be78014ee866dd47dc02e9e81c57fdae2f7f02077d27a6e77b1`)
  - `docs/w28-d41-decoupled-tied-head-prereg.md` (`a3eb28b3dbc945e929fb0147e2a427aba793347e69bef3b9e23222ae31ae9234`)
- *(Note: Raw held-out JSON SHA-256 `f4d25539288ad97ec071ddeff854ebb1d20bc51f801fabecf97f763d52a42354` is gitignored on Host R.)*
