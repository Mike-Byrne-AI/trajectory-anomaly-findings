### F97 — The counting DISC leg's headline cells are reproduced by a DECLARED-DIGIT MARGINAL shortcut the arm's floors cannot see: a digit-only classifier scores 1.000 on F75's n=3 and n=max buckets and 0.80 overall on F57's protocol; the trained F57 discs fall to 0.52–0.59 under a digit-BALANCED corrupt draw, and the F75 discs INVERT at the unseen +1 gap

**Arm**: `findings/json_validator/`. Verification / scope finding — **eval-only, CPU, existing checkpoints,
committed corpora; NO training, NO GPU, NO API.** Append-only: F57, F74, F75, F94 are NOT edited. Revises the
DISCRIMINATIVE leg of F57 and the per-count magnitude readout of F75. Does NOT measure F57/F94's graded
P(`]`) probe on VALID docs, and does not touch the coreference or depth pillars.

> **Verdict: SHORTCUT-REPRODUCES-HEADLINE.** Every published counting-disc cell reproduces exactly (the rig is
> faithful; the numbers were real). But a one-feature classifier that sees ONLY the declared `n` digit — no
> array, no constraint — scores **1.000 on exactly the buckets F75 headlines** (v8 n=8, v10 n=12, plus n=3 in
> both) and **0.802 overall on F57's protocol** against floors the finding reports at **0.500**. The trained
> discs behave like that classifier: perfect where the digit suffices, weak-to-erratic where counting would be
> required, **inverted** when the digit's label-conditional marginal is flipped. The claim that survives is
> narrow: at the trained 1-off gap the disc detects INTERIOR cells weakly (v10 n=8 0.68/0.75/0.88). "Counting
> is not magnitude-bounded", "n=12 detected best", and "the disc beats every floor at 0.90–0.96" do not survive.

---

#### The leak (mechanism — read in code, then measured)

1. **`cardinality_mismatch` changes ONE byte: the declared digit.** `src/anomalies.py:1160` (`new_obj["n"] =
   new_n`; array and key order preserved). So the only byte that differs between a pair's members is `n`.
2. **The forced 1-off gap (F75) makes the range edges label-pure.** With `force_offset=-1` the corrupt digit is
   `n-1`; `n = min` is skipped because the offset lands out of range (`:1153-1154`). Consequence: **digit == max
   appears only on VALID docs, digit == min only on CORRUPT docs.** In the bucket keyed on true count `max`, every
   valid doc reads `max` and every corrupt doc reads `max-1` — separable by the digit alone. Same at `min+1`.
3. **A FIXED anomaly seed pins the corrupt digit per true count (F57).** `build_balance_pairs` passes ONE
   `anomaly_seed` to every doc (`src/balance.py:105`); the generator does `rng = random.Random(seed)` then
   `rng.choice(candidates)` (`src/anomalies.py:1157-1158`). Identical RNG state → the same list index for every
   doc → the corrupt digit is a deterministic function of `n`. **Measured on F57's protocol: corrupt digits
   {4: 105, 5: 295} of 400 val pairs; P(corrupt | digit) on the train split = {2: 0.00, 3: 0.00, 4: 0.50,
   5: 0.75}.** F57's stated premise — *"the corrupt-`n` is redrawn uniformly from [2,5]∖{true count}, so … the
   corrupt-`n` marginal EQUALS the valid-`n` marginal (both uniform over [2,5])"* — is **FALSE as run**. The
   docstring's "deterministic per (text, seed)" describes a per-doc seed the code never derives.
4. **Why no existing floor saw it.** The count-local logistic reads features near `items` and *"CANNOT see the
   far `n`"* by design (`src/balance.py:464-467`); the length baseline and the n-gram-ORDER guard are equally
   blind to a label-conditional marginal of the far digit. The permutation-null floor (F65/F73) shuffles labels
   at fixed marginal, which **destroys the leak along with the label** — a shortcut-driven head passes it
   (F73's 0.86 vs ≤0.53 is consistent with this finding, not evidence against it). D-19 guards LOCALITY leaks;
   this is a MARGINAL leak, and the arm had no control for it.

#### Measurements [verified — run this session; raw table `outputs/f97/counting_digit_control_results.json`]

**Digit-only floor** = P(corrupt | digit) fit on the TRAIN split, scored on val, AUROC per true-count bucket.
**Pairs** = `build_balance_pairs(val_fraction=0.2, seed=42, anomaly_seed=42, coref_min_separation=0,
card_min_count=2, card_max_count=cmax, card_force_offset=…)` — byte-identical to `verify_F75`'s call.

**Table 1 — F75 protocol (forced −1 gap), the on-disk TP-57 off1 discs (the keystone's own checkpoints):**

| corpus | bucket | digit-only | disc 1337 / 1338 / 1339 | F75 published |
|---|---|---|---|---|
| v8 [2,8] | n=3 | **1.000** | **1.000 / 1.000 / 1.000** | — |
| v8 [2,8] | n=4..7 (interior) | 0.000 / 1.000 (prior sign) | 0.66/0.33/0.32 · 0.78/0.80/0.78 · 0.86/0.33/0.52 · 0.80/0.63/0.65 | n=7 0.69 |
| v8 [2,8] | **n=8 (max)** | **1.000** | **1.000 / 1.000 / 1.000** | **1.000/1.000/1.000** ✓ |
| v10 [2,12] | n=3 | **1.000** | **1.000 / 0.712 / 1.000** | — |
| v10 [2,12] | n=8 (interior) | 1.000 (prior sign) | **0.682 / 0.747 / 0.884** | **0.68/0.75/0.88** ✓ exact |
| v10 [2,12] | n=7 (interior) | 0.000 | 0.354 / 0.000 / 0.073 | 0.14 |
| v10 [2,12] | **n=12 (max)** | **1.000** | **1.000 / 1.000 / 1.000** | **1.000** ✓ |
| overall | v8 / v10 | 0.667 / 0.616 | 0.86/0.72/0.77 · 0.68/0.59/0.71 | "0.6–0.85" ✓ |

Interior digit-only cells read exactly 0.000 or 1.000 only because the smoothed train priors differ by a few
hundredths between adjacent digits (e.g. v10 P(corrupt|7)=0.57 vs P(corrupt|8)=0.48); their SIGN, not their
magnitude, is the information a digit reader has there. The disc's interior values co-move with that sign
in most cells (v10 n=7 ↓, n=8/n=10/n=12 ↑) — noted, not quantified.

**Table 2 — the SAME off1 discs at the UNSEEN +1 gap** (same val docs; corrupt = `n+1`; a sign-agnostic
"n ≠ len" detector would hold, a digit-prior or directional rule would invert):

| corpus | overall 1337 / 1338 / 1339 | n=2 | n=max−1 |
|---|---|---|---|
| v8 | **0.169 / 0.322 / 0.258** | 0.000 ×3 | n=7: 0.000 ×3 |
| v10 | **0.331 / 0.421 / 0.309** | 0.000 / 0.283 / 0.000 | n=11: 0.000 ×3 |

**Table 3 — F57 protocol ([2,5], random in-range corrupt), the on-disk F57 discs (2026-06-08):**

| protocol | corrupt-digit marginal (val) | digit-only overall | disc 1337 / 1338 / 1339 | per bucket (disc) |
|---|---|---|---|---|
| (a) fixed `anomaly_seed=42` — **the training protocol** | {4: 105, 5: 295} | **0.802** | **0.901 / 0.888 / 0.978** (F57 band 0.90–0.96 ✓) | n=2,3: 1.000 ×3 (digit-only 1.000) · n=4: 0.73/0.99/0.95 · n=5: 0.62/0.14/0.87 (digit-only 0.000) |
| (b) fixed `anomaly_seed=7` — a different constant mapping | {3: 204, 4: 196} | 0.753 | 0.553 / 0.401 / 0.370 | n=2,3: 1.000 ×3 · **n=4,5: 0.000 ×3** |
| (c) **per-doc seeds — balanced marginal** | {2: 101, 3: 98, 4: 107, 5: 94} | **0.496** | **0.591 / 0.527 / 0.519** | n=2: 0.74/0.73/0.86 · n=3: 0.97/0.99/0.82 · n=4: 0.23/0.30/0.28 · n=5: 0.19/0.05/0.28 |

Under (b) the per-bucket pattern (n=2,3 → 1.000; n=4,5 → 0.000) is exactly what a classifier carrying
seed-42's P(corrupt | digit) table predicts when the corrupt digits move to {3,4}. Under (c) the discs are
right at low counts and inverted at high counts — a "high declared digit ⇒ corrupt" rule (seed-42's digit 5 was
75% corrupt), not a count comparison; the overall lands at chance.

#### Reading

1. **Anti-regression PASSED, so this is about interpretation, not arithmetic.** F75's v8 n8 (1.000 ×3), v10 n8
   (0.68/0.75/0.88 — per-seed exact), v10 n12 (1.000) and F57's 0.90–0.98 all reproduce on the committed
   corpora with the committed checkpoints. The CLAUDE.md re-measure rule was applied before any contrast.
2. **The endpoint perfects are the digit floor.** The discs are perfect exactly where a digit reader is perfect
   and mediocre where counting is required. A model that compared `n` to the array length would find 5-vs-4 no
   harder than 8-vs-7 or 12-vs-11.
3. **F57's disc leg collapses when the marginal is balanced** — 0.52–0.59 ≈ chance, with the digit floor at
   0.496 beside it. The 0.90–0.96 headline was earned against a true shortcut floor of ~0.80, not 0.50, and the
   residual did not survive protocol (c).
4. **The +1 inversion shows the F75 discs did not learn "n ≠ len".** Scope, stated honestly: a disc trained only
   on `n = len−1` could legitimately learn a *directional* rule and invert at `+1` without using the marginal, so
   Table 2 alone does not separate "directional counting" from "digit prior". The endpoint/interior asymmetry at
   the TRAINED gap (point 2) and the F57 collapse under balance (point 3) are what carry the shortcut reading;
   Table 2 adds that the F75 keystone's "resolves array-length 8 vs 7" is at most "flags `n = len−1` at the
   trained gap" and is not a general mismatch detector.
5. **F74→F75 was one layer short.** F75 correctly identified the fixed-seed CORRUPT-GAP confound and removed it;
   the fix (force −1) introduced the range-edge marginal leak, and the fixed seed's second face — a
   label-conditional DIGIT marginal — was never named. D-16 / F30 / F75 catalogue the fixed-anomaly-seed
   confound as a gap and strategy problem; this adds the marginal.

#### What changes, what does not

- **F57, DISC leg**: 0.90–0.96 is against a 0.80 digit floor, and the same heads score ≈0.5 under a balanced
  draw → **the disc leg is NOT evidence of counting.** F57's **graded P(`]`) probe on VALID docs is not measured
  here** and stands on its own terms (F74's control-2 objection — the LM's P(`]`) at the close slot is independent
  of `n`, i.e. a positional prior — remains the open counter-reading; F94's multi-init reproduction of the graded
  n5 band is untouched).
- **F75 keystone**: v8 n8 = 1.000 and v10 n12 = 1.000 are **shortcut cells**; "LARGEST count detected BEST = no
  magnitude trend" rests on an endpoint. **F74's INVALIDATION stands** (its n=8 collapse was a gap artifact);
  **F75's positive replacement does not.** `results/keystones.json` bands `v8_2to8_controlled_gap_n8_auroc_3seed`
  and `v10_2to12_n12_max_count_auroc` still reproduce — they measure a real number whose meaning is the digit.
  Proposal (owner): re-band the keystone on INTERIOR cells (v10 n8 0.68–0.88 at the trained gap) and add the
  digit-only floor as a registered band ≈0.5 under a balanced draw, or retire F75 as a keystone.
- **D-20 counting leg**: the pillar now rests on the graded probe alone. **No promotion/demotion proposed; user's
  call.** `docs/RESULTS.md` §3 ("n=8 non-collapse + absence of a magnitude trend … n=12") and §5 cite the shortcut
  cells; flagged in the 2026-10-09 dated note at the top of that doc, not edited in place.
- **Depth and coreference are not implicated by this mechanism**: their corruptions are not value redraws with a
  label-pure range edge (depth: over-close; coreference: tag↔payload with K−1 candidates). Whether
  `type_value_mismatch` under a fixed seed carries a weaker version (K−1 candidates, same constant-index draw) is
  an open one-hour audit with this instrument (below).

#### Promotion-eligible / decision note (proposal only — user-only to promote)

- **D-24 candidate `[imagined]` — a LABEL-MARGINAL control is mandatory for every discriminative gate on a
  value-redraw corruption**: before any "detects X" claim, score a classifier that sees ONLY the redrawn field's
  value (here the declared digit), fit on train and read per bucket; and never use a fixed anomaly seed as the
  default for a value redraw — draw per doc, or balance the marginal by construction. This is Hewitt & Liang's
  control-task logic applied to the CONSTRUCTION rather than the probe (probelab's rigor gate 3 is the sibling
  rule). D-19's same-locality floor stays necessary; it is not sufficient.

**Context**: CPU, eval-only, 2026-10-09. Surfaced by a code-reading pass during a writeup-readiness review (the
endpoint shortcut was first DERIVED from `anomalies.py`/`balance.py`, then measured; the fixed-seed marginal was
found by the measurement). Instrument `tools/digit_marginal_floor.py` (new; also drives `--disc-template`
scoring) + `tests/test_digit_marginal_floor.py` (new, 8 tests, model-free, two pin the committed-corpus numbers)
+ `python tools/verify_finding.py F97 --device cpu` (new; INCONCLUSIVE without the gitignored F57 discs).
Checkpoints: `outputs/cardinality_disc_{v8,v10}_off1_d192_l4_seed_{1337,1338,1339}` (TP-57 keystone retrain,
2026-06-30 @ 95e3154) and `outputs/cardinality_disc_d192_l4_seed_{1337,1338,1339}` (F57, 2026-06-08). Corpora
`data/json_v7_cardinality.jsonl`, `json_v8_cardinality_large.jsonl`, `json_v10_cardinality_interior.jsonl`
(committed; sha256 per `results/keystones.json`). Protocol (c) regenerates each val doc's corrupt with
`cardinality_mismatch_anomaly(text, seed=10000+i, min_separation_bytes=0, min_count=2, max_count=5)` (train:
20000+i). Scoring via `src.balance.classifier_auroc` on `load_model` checkpoints — the arm's own readout.

**Status**: noted. Proposes (a) re-band / retire the F75 keystone (owner), (b) D-24 (owner), (c) the decisive
follow-up: **retrain the F57 and F75 discs under a per-doc-seed (balanced) draw** — GPU, minutes — and read the
same tables; if a disc trained WITHOUT the marginal still floors in the interior, the counting-disc pillar is
closed; if it holds, counting is real and only the published evidence was contaminated. No prior finding edited.

**Confidence**: every number above `[verified]` (run this session, deterministic). "The discs learned the
digit marginal rather than a count comparison" `[probable]` — strongly supported by Tables 1–3 jointly but not
an input-ablation; (c) above is the decisive test. "F57's surface-balance premise is false as run" `[verified]`
(the marginal was measured). "F75's n=max cells are shortcut-achievable" `[verified]` (the digit floor is 1.000
there by construction and by measurement).

**Open**: (1) the balanced-draw retrain (c). (2) F74 ctrl-2 vs the F57/F94 graded probe — is the LM-native
graded P(`]`) effect a positional prior? Unresolved and now the only leg under the counting pillar. (3) Audit
`type_value_mismatch` / the binding generators for the fixed-seed constant-index marginal with this instrument
(K−1 candidates; the leak, if present, is weaker but the same shape). (4) Whether `train_balance.py`'s in-loop
best-val selection on the same val split (F11 lineage) adds a second inflation on top of the marginal — not
separated here.

**Extends/refines** (append-only, none edited): **F57** (disc leg revised; graded leg untouched), **F74** (its
invalidation stands; its control-2 gains weight), **F75** (headline cells re-scoped; interior cells are the
honest residue), **F94** (disc-side references inherit this scope; graded reproduction untouched), **F73**
(the permutation null is passed by a shortcut head — it floors the SELECTION, not the CONSTRUCTION), **F30 /
D-16** (the fixed-anomaly-seed confound has a third face: label-conditional marginal, beside gap and strategy),
**D-19** (locality floors are not marginal floors), **F65** (same scope note as F73). Relates to **D-20**
(unchanged, not promoted) and `results/keystones.json` (unchanged; re-band proposed).
