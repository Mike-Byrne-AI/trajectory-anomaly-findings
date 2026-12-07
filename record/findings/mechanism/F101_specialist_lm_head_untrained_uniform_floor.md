### F101 — The A1 SPECIALIST checkpoints' LM head is UNTRAINED (classification-only loss on a tied input/output embedding): on clean v1 sessions it sits at the uniform floor ln 256 = 5.545 nats/byte (5.52–5.59 across four specialists) vs 0.207 for the plain LM — so F31's r=−0.31, F47's path "bump" and F48's "tr_mm is invisible to the LM head" all read a dead instrument; path_injection ≈ chance SURVIVES on real LM heads (F12/F14/F41/F51), F48's mechanism sentence does NOT (tr_mm IS detected by plain LMs: F12 0.839 / F14 0.921 / F50 0.778)

**Arm**: `findings/mechanism/` (F31/F47/F48's home). Verification / scope finding — **eval-only, CPU, existing
checkpoints, committed corpus; NO training, NO GPU, NO API.** Append-only: F31, F42, F47, F48, F50 are NOT edited.
Found in the 2026-11-07 deep-dive review (scratchpad measurement), re-measured independently this session with a
fresh script (identical to three decimals), then encoded as `tools/verify_finding.py F101`.

> **Verdict: INSTRUMENT-DEAD.** Every "LM-head" number the A1 mechanism map (F47 + F48) and F31's criterion (a)
> rest on was read off a checkpoint whose LM head had never received a next-byte gradient. The deltas those
> findings report (≈ 0 ± seed noise) are what a uniform head MUST produce. What the findings concluded about the
> LM head is therefore unsupported in both directions — except where an independent plain-LM measurement exists,
> and there the record is: path_injection ≈ chance (holds), tool_result_mismatch detected (F48's null is false).

---

#### The mechanism (read in code this session)

1. **`src/train_specialist.py` trains with the classification objective ONLY.** Every loss-bearing forward is
   `model(x, targets=y, classify=True)` — the training step (`:194`), the overfit smoke (`:323`) and both eval
   forwards (`:113`, `:126`). There is no LM-loss term and no warm start from a plain LM checkpoint.
2. **`src/model.py:125` ties the LM head to the input embedding** (`self.head.weight = self.tok_emb.weight`). The
   classification loss updates `tok_emb` only through its role as the INPUT embedding; the next-byte logits
   `hidden @ tok_emb.T` are never trained toward the data distribution. (The model's own comment at `:139-140`
   documents the tying; nothing documents that specialists therefore have no LM head.)
3. **Consequence**: `src.score.per_token_surprisal` / `mean_surprisal` on a specialist checkpoint return ≈ ln 256
   for every byte. The checkpoint LOOKS like an LM (same class, same config keys, same scoring API); the only tells
   are `ckpt["objective"] == "specialist"`, `ckpt["anomaly_type"]`, and `config["num_classes"] == 1`.

#### Measurement [verified — two sessions, two scripts; `verify_finding.py F101`]

Mean per-byte LM surprisal over the first 8 clean `data/synthetic_v1.jsonl` sessions (first 2048 B each,
256-B chunks, CPU):

| checkpoint | objective / anomaly_type | nats/byte (min–max over 8 sessions) |
|---|---|---|
| `lm_v1aug_seed_1337` (plain LM) | LM | **0.207** (0.131–0.324) |
| `specialist_tool_result_mismatch_seed_1337` | specialist / tool_result_mismatch | **5.517** (5.489–5.537) |
| `specialist_path_injection_seed_1337` | specialist / path_injection | **5.594** (5.546–5.620) |
| `specialist_v1only_pathinj_seed_1340` | specialist / path_injection | **5.579** (5.488–5.632) |
| `specialist_shuffle_seed_1337` | specialist / shuffle | **5.583** (5.547–5.609) |
| uniform over 256 bytes | — | 5.545 |

The specialists sit within ±0.05 of uniform; the plain LM is 27× lower. No specialist is distinguishable from a
randomly initialised head on this readout.

#### Which findings read that head

- **F31, criterion (a)** — the r = −0.31 path-frequency × delta correlation was computed with `src.score.mean_surprisal`
  on `outputs/specialist_v1only_pathinj_seed_1340/checkpoint.pt` (F31 lines 142–146). F47 already deflated the r as
  pseudo-replicated (effective n ≈ 4–5, single-path binary covariate); F101 says the instrument behind it was dead.
- **F47** — `tools/lm_surprisal_decomp.py` on the F28 v1-only seeds (1340/1345/1348) and the F20 v1+aug path
  specialists (`specialist_path_injection_seed_{1337..1341}`). The "bump" magnitudes (+0.058 / +0.031 / +0.007) and
  their shrink are noise on a uniform head; F47's own confound note (different val splits per seed) was looking for
  the explanation one layer too high.
- **F48** — five tr_mm specialists; its text reports `tf_region_ms ≈ tf_region_clean_ms ≈ 5.487` and calls it the
  model's "general per-byte surprisal floor in tool_result bodies" — that number IS the uniform floor (5.545) within
  rounding, and the "~+2 nats transformer-vs-k=8-n-gram gap … confirmed baseline" is an untrained head against a
  fitted n-gram. "tr_mm is invisible to the LM head, globally AND locally" is an artifact of the instrument.
- **F42** — the pooled bcr 0.524 "(LM head)" on the specialists. F50 caught it as a model-CLASS mismatch ("the byte
  BASE model already detects bcr at 0.88"); F101 names the mechanism behind the mismatch.

#### What survives, on REAL LM heads

- **path_injection ≈ chance on plain byte LMs**: F12 0.548 ± 0.003 (v1+aug), F14 0.566 ± 0.007 (sl1024), F41
  0.603 ± 0.037 (15 seeds, d=192 l=4), F51 0.551 ± 0.009 (hybrid tokenizer). The D-20 mapping of loose-domain path
  coreference to the leg-(b)-failure regime stands on these plus F32 (correct head) and F61/F67 (causal isolation);
  it never needed F48.
- **tool_result_mismatch IS detected by plain byte LMs**: F12 0.839 ± 0.038, F14 0.921 ± 0.013 (sl1024), F50 0.778
  ± 0.025, F51 0.911 ± 0.011 (sl1024 byte). F48's "entirely a classifier-head phenomenon with zero LM-head
  contribution" is false as stated. Whether that real-LM-head tr_mm signal is byte-local (F48 open question 1, the
  F46 method) is still open — now about a head that exists.
- **F50's rule** ("verify the baseline came from the SAME model class — re-measure it yourself") stands and gets its
  root cause.

#### Consequences for the summary layer (append-only correctors; D-20's text and `[probable]` tag UNTOUCHED)

- `DECISIONS.md` D-20 "Why"/"Source": "the macro-conclusion rests on F48/F32/F67" → should rest on F32/F67 + the
  real-LM-head path_injection nulls (F12/F14/F41/F51). A dated corrector block is appended under D-20; folding it
  into the decision text is user-only.
- `CLAUDE.md`: the "Citing a finding's HEADLINE" pitfall row gains F48/F47/F31-r → F101; a new row covers "reading
  surprisal off a SPECIALIST checkpoint"; the code-map line for `lm_surprisal_decomp` and the D-20 pitfall row's
  "rests on F48/F32/F67" clause carry the F101 note.
- `results/keystones.json` is unaffected (F53/F61 are plain LMs, F75 is a disc).

**Why it matters**: the A1 "LM-head mechanism map" (F47 + F48, cited by D-20) had no LM head in it. F50's method
lesson — same model CLASS, re-measure yourself — now has a sharper form: a specialist checkpoint is indistinguishable
from an LM by API, and only its `objective` field says otherwise. `realism_check.load_lm_checkpoint`'s refusal of
`num_classes`-bearing configs (the TP-52 pitfall note) was guarding exactly this and should not be loosened; the
general rule is to read `ckpt["objective"]` / `anomaly_type` before scoring surprisal off any checkpoint.

**Context**: 2026-11-07, CPU, eval-only. `python tools/verify_finding.py F101 --device cpu` — Part 1 (code facts:
every loss-bearing call in `train_specialist.py` passes `classify=True`; `TinyTransformer.head.weight is
tok_emb.weight`) is always runnable; Part 2 reads the five gitignored checkpoints above and returns INCONCLUSIVE
without them. SUPPORTS on this machine.

**Status**: noted + correctors appended (D-20 note, CLAUDE.md rows, FINDINGS index). No retrain proposed: the
"real-LM-head" replacements for F47/F48's decompositions are the F12/F14/F50/F51 numbers already banked. If F48
OQ1 is pursued, run `lm_surprisal_decomp.py` against `outputs/lm_v1aug_seed_*` (plain LMs), not the specialists.

**Confidence**: `[verified]` — code read + five checkpoints measured, two independent scripts in two sessions.

**Open**: (1) F48 OQ1 on a real LM head — is the plain-LM tr_mm signal (0.78–0.92) byte-local (F46 discriminative
local-feature method)? (2) An F96-style audit: every checkpoint under `outputs/` with `objective == "specialist"`
cross-referenced against findings that cite it as LM-head evidence (CPU, model-free on the `objective` field).

**Extends/refines** (append-only, none edited): **F31** (criterion-(a) instrument), **F42** (via F50), **F47**,
**F48** (mechanism sentence false as stated), **F50** (root cause). Relates to **D-20** (Why/Source citation —
corrector appended, user-only to fold) and the CLAUDE.md pitfalls table.

**Dated note — 2026-12-07 (before publication): F41 is not a plain LM.** The list of real-LM-head results above includes F41,
but F41's numbers are AUROCs of path_injection SPECIALISTS' classification heads, the checkpoint type this file is about, not
of a plain LM. Its 0.603 ± 0.037 is the three-seed d = 192, l = 4 cell of its architecture sweep (the 15-seed value is 0.6048
± 0.081), and F116 found its published values are each run's best validation check. Drop F41 from that list: the near-chance
path_injection result on plain LMs stands on F12, F14 and F51.
