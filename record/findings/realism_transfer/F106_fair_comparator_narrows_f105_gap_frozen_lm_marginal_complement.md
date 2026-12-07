### F106 — Under the FAIR four-fold comparator the frozen pretrained LM sits BETWEEN the rules and the focal-line char bag (fair gap −0.023 to −0.031, not F105's −0.045); a char₁ ⊕ frozen-LM joint head adds a MARGINAL, control-clean +0.014 [+0.008, +0.019] over char₁ (within-session +0.015 ± 0.003) and +0.010 over R0 ⊕ char₁ — the first real-label complementarity signal (model-dependent in SIZE: the two secondary LMs give +0.006 / +0.010, every CI > 0), still ≈ 0.03 below the bar

**Verdict line**: **A1-i; A2 MARGINAL.** Two post-hoc CPU re-reads of a CLOSED pack (TP-80, pre-registered before any number),
on the cached 78-E features; neither can produce a WORKS claim (bar 0.855) and neither changes F105's pre-registered classes.
F105's Branch Z stands. Two of F105's sentences DEFLATE: (1) "they land at or below the rule floor R0@c" was a protocol artifact
of the one-fold head — under char₁'s own four-fold protocol every cell sits ABOVE the rules (+0.012 to +0.021) and 0.023–0.031
BELOW char₁, so the fair class is "R0@c < cell ≤ char₁: content the rules cannot see, re-derivable by a bag of n-grams"; (2) the
converged-head margin "0.045–0.06 below char₁" is **0.023–0.031** when both sides train on the same rows. A2 is the first measured
complementarity on a real label: the frozen LM's last-token state carries a SMALL amount of `is_error` signal the call's own char
bag does not (C1 +0.0135, CI entirely positive, within-session +0.015 ± 0.003, permuted-LM control −0.004), and most of it is not
what the rules see (+0.0098 remains over R0 ⊕ char₁ — frozen class "nothing beyond" by 0.0002, CI [+0.007, +0.013] entirely
positive; cite the interval, not the class). The two secondary LMs qualify the SIZE, not the sign: Llama-3.2-1B +0.006 [+0.0003, +0.011] and Qwen2.5-1.5B +0.0095 [+0.004, +0.015] fall under the 0.01 line ("nothing beyond" by the same rule) with both CIs positive and Holm 4/4 surviving — the complement is real at every model tried and clears the marginal line only for the pre-registered Qwen3 cell. Nothing approaches the bar (C2 0.826 is 0.029 short); by the frozen rule "marginal"
does NOT reopen 78-F. Verdict cap `[probable]`, as F105: one owner, one month of logs, one harness family.

**Observation**:

(1) **A1 — the fair comparator** (`tools/tp78_reread.py --read a1`; 7 min CPU). F105 paired a head trained on fold f+1 ONLY
(≈ 9 k rows for 1,024–2,048 dense dims; nested roles kept for ladder parity) against char₁ fit on FOUR folds (0.805); the nested
char₁ (0.786) was a side number, and the converged-head-on-four-folds cell had never been run (78-E's exploratory note ran only the
UNCONVERGED kernel on four folds). A1: converged L-BFGS head, trained on all four non-eval folds (`fold_splits`, char₁'s protocol),
l2 chosen INSIDE the training folds (grouped half-split, seed 0; it picked 0.1 in 20 of 20 fits — 78-E-X picked 0.1 in 47 of 60),
scored on fold f, paired row-for-row with char₁'s four-fold OOF scores. Gates before any cell: (a) the same pipeline on the 78-A R0
cache gives 0.7615 vs the frozen four-fold R0 0.7612 (|Δ| 0.0002, tol 0.02) → PASS; (b) Bernoulli control labels → 0.495 → PASS.
Denial-free AUROC on L (44,969 rows, 4,406 positives):

| cell | nested (F105 converged, l2 0.1) | **fair 4-fold** (per-fold SD) | Δ nested → 4-fold | paired vs char₁ 0.805 [95 % CI] | within pw (floor 0.804); paired ± SE | class (frozen rule) |
|---|---|---|---|---|---|---|
| Qwen3-0.6B `last@28` (78-E feature) | 0.7601 | **0.7790** (0.017) | +0.019 | −0.026 [−0.036, −0.018] | 0.766; −0.038 ± 0.006 | R0@c < cell ≤ char₁ |
| Llama-3.2-1B `last@final` | 0.7457 | **0.7736** (0.016) | +0.028 | −0.031 [−0.041, −0.023] | 0.764; −0.040 ± 0.005 | R0@c < cell ≤ char₁ |
| Qwen2.5-1.5B-Instruct `last@final` | 0.7512 | **0.7784** (0.016) | +0.027 | −0.027 [−0.037, −0.017] | 0.768; −0.036 ± 0.006 | R0@c < cell ≤ char₁ |
| Qwen3-0.6B `last@14` (78-E-X best; secondary) | 0.7619 | **0.7819** (0.015) | +0.020 | −0.023 [−0.031, −0.015] | 0.773; −0.031 ± 0.005 | R0@c < cell ≤ char₁ |

Holm over the four: every p < 0.002, all NEGATIVE → **A1-i** (every CI below 0). char₁'s own nested → four-fold gain was +0.019; the
dense heads gained +0.019 to +0.028 from the same 4× rows. The three models agree to 0.005; two Qwen3 layers to 0.003.
*Pre-registered expectation* [imagined at authoring]: cells 0.77–0.79, fair gap −0.02 to −0.03 → **HIT** on both.
*Exploratory addition (NOT pre-registered; from the saved OOF scores, same bootstrap)*: paired (cell − R0, four-fold):
Qwen3@28 +0.018 [+0.011, +0.026]; Llama +0.012 [+0.003, +0.024]; Qwen2.5 +0.017 [+0.008, +0.026]; Qwen3@14 +0.021 [+0.011, +0.032];
against R0@4096B the same within 0.0003 (Llama's lower bound touches 0.000). The ordering **rules < frozen LM < char bag of the call**
holds for every cell.

(2) **A2 — complementarity** (`--read a2`; anchor 5 min + 1 h 32 min CPU for the four primary cells; secondaries C1-llama 31 min + C1-qwen2.5 25 min; A2 total ≈ 2.5 h CPU).
The 78-A `oof_combined` code path (per-fold idf on TRAIN rows, `augment_csr`, L-BFGS at r1_l2 = 1e-4, 100 iterations, four-fold)
with the dense block swapped from R0 to the Qwen3 `last@28` features, train-standardised and scaled by α = sqrt(1e-4 / 0.1) = 0.0316
so the dense block's EFFECTIVE l2 is 0.1 (the 78-E-X modal choice; FIXED, not inner-selected) while the sparse block keeps 1e-4
(exact equivalence, tested). Anchor before any cell: the same function with the R0 block on fold 0 reproduces the stored combined (β)
scores **bit-exactly** (max |Δp| = 0; AUROC 0.8449 both).

| cell | denial-free (per-fold SD) | reference | paired gain [95 % CI] | within pw; paired ± SE | class (frozen rule) |
|---|---|---|---|---|---|
| **C1** char₁ ⊕ LM (Qwen3 `last@28`) | **0.8185** (0.012) | char₁ 0.805 | **+0.0135 [+0.0079, +0.0191]**, p < 0.001 | 0.819; +0.0146 ± 0.0030 | **marginal** |
| **C2** char₁ ⊕ R0 ⊕ LM | **0.8261** (0.016) | combined (β) 0.816 | +0.0098 [+0.0066, +0.0128], p < 0.001 | 0.825; +0.0080 ± 0.0018 | nothing beyond (≤ 0.01 by 0.0002; CI > 0) |
| C1-perm (control: LM rows permuted within fold) | 0.8010 (0.009) | char₁ 0.805 | −0.0040 [−0.0054, −0.0025] | — | FLAT — no inflation; C1 is read against char₁ |
| C1-sens (l2_dense 1.0; sensitivity only) | 0.8146 (0.010) | char₁ 0.805 | +0.0096 [+0.0067, +0.0124] | — | not used |
| C1-llama (secondary: char₁ ⊕ Llama-3.2-1B `last@final`, 2,048 dims) | 0.8110 (0.011) | char₁ 0.805 | +0.0060 [+0.0003, +0.0112] | 0.811; +0.0065 ± 0.0029 | nothing beyond (same rule; not a decision cell) |
| C1-qwen2.5 (secondary: char₁ ⊕ Qwen2.5-1.5B-Instruct `last@final`, 1,536 dims) | 0.8145 (0.010) | char₁ 0.805 | +0.0095 [+0.0036, +0.0153] | 0.813; +0.0091 ± 0.0030 | nothing beyond (same rule; not a decision cell) |

Holm over the paired-gain family {C1, C2, C1-llama, C1-qwen2.5}: C1 p 0 ✓; C2 p 0 ✓; C1-llama p 0.044 ✓; C1-qwen2.5 p 0.004 ✓ → 4/4 survive. The secondaries' point gains (+0.0060 Llama, +0.0095 Qwen2.5) sit beside Qwen3's +0.0135 — the three models' complements agree to 0.007; none is a decision cell.
*Reading.* The joint head's gain is real — CI entirely positive, ≥ 4.8 SE within session, C1 above its permuted control on all five
folds (+0.007 to +0.025), and the control itself costs a little rather than inflating (the permuted block is 1,024 noise columns) —
and small: 0.0135 is about a quarter of the bar's 0.05 margin. Its sign is robust to the dense penalty (l2_dense 1.0 → +0.0096);
a LIGHTER penalty was not run, so the gain at weaker shrinkage is unmeasured. As a COMPLEMENT to the char bag the frozen LM is worth
about what the parsed-event rules are worth (R0 adds +0.011 to char₁, F104; the LM adds +0.014), and the two complements overlap only
partly: adding R0 first removes ≈ 0.004 of the LM's increment (+0.0135 → +0.0098; the two CIs overlap, the difference itself is not
tested) `[probable]`. Distance to the bar: C1 0.036, C2 0.029 — nothing approaches it. Model dependence: the complement is +0.006 (Llama-3.2-1B) / +0.0095 (Qwen2.5-1.5B) / +0.0135 (Qwen3-0.6B) — the SMALLEST LM gives the largest increment and the two larger ones sit under the marginal line, so the size is model- (or read-site-) specific while the sign is not; the numbers are `[verified]`, any cause `[imagined]`.
*Pre-registered expectation* [imagined]: C1 gain +0.005 to +0.02; C2 gain ≤ +0.01; C1-perm ≈ char₁ → **3/3 HIT** (C2 by 0.0002);
with A1's two, five pre-registered expectations, five hits — F105's geometry was right, its margin was not.

**Context**: TP-80 (`task-packs/done/TP-80_*.md`), authored and frozen 2026-11-10 from the F103–F105 assessment, executed the same
day. Inputs are all on disk under gitignored `data/tp78/`: the 78-A OOF file (sha256 ad726944…) and k = 1 feature cache, the 78-E
shards (3 models) and the 78-E-X Qwen3 shards (one cell extracted shard by shard). No GPU, no model forward, no API, no training;
no frozen constant re-tuned. Outputs `data/tp78/reread/a1.json`, `a2.json`, per-cell OOF npz (owner-local). Tool
`tools/tp78_reread.py` (resume-safe per cell / fold), tests `tests/test_tp78_reread.py` (block-scaling equivalence, splits,
permutation, extractor, decisions, the joint fold == `oof_combined`). Verifier `python tools/verify_finding.py F106` (re-derives both
decisions from the stored cells; owner-local JSONs). Related: F105 (the target), F104 (the floors and the combined β), F93/F96
(comparator hygiene), F49/F59 (readout), F84/F87 (the ensemble premise).

**Why it matters**:
- **Comparator hygiene, the F93 / F96 shape one level up.** F105's headline margin paired a one-fold dense head against a four-fold
  sparse floor; about 0.02 of its 0.045 was that asymmetry, not the feature. Direction and verdict survive; the magnitude and the
  class do not. Rule: a cell read against a floor must train on the SAME rows as the floor, or the nested twin of the floor must be
  the comparator — a nested-roles protocol handicaps dense heads MORE than sparse ones (dense +0.019–0.028 vs sparse +0.019 from the
  same 4× rows; `[verified]` direction, small magnitude).
- **Where a frozen 0.6–1.5 B LM's linear readout sits on real `is_error`:** above the parsed-event rules by 0.012–0.021 (content
  the rules cannot see) and below a char n-gram bag of the call's own line by 0.023–0.031, at every model and layer tried, and the
  gap persists WITHIN session (−0.031 to −0.040, ≥ 5 SE) — so it is not between-session base rate. The label's content signal is
  lexical and a dense last-token pool compresses it (F105's reading, now with the fair numbers).
- **The ensemble premise on a real label, measured for the first time.** A joint head over the call's char bag and a frozen LM's
  last-token state gains +0.014 over the bag alone with the pre-registered Qwen3 features (+0.006 / +0.010 with Llama / Qwen2.5) — real (every CI positive, within-session, control at −0.004), small (at most a quarter of the margin),
  and only partly shared with the rules (+0.010 remains over R0 ⊕ char₁). As a complement, a frozen 0.6 B LM is worth about what the
  parsed-event rules are worth. This is the reading F105 could not give: the LM carries SOME content the bag lacks, just not much,
  and not enough to matter against the bar. It is a joint head over heterogeneous feature families, not F87's score fusion of
  co-located sensors — F87's void-by-causal-geometry is not contradicted, and no "stack" law follows (F85).
- **Branch Z unchanged.** Nothing approaches the 0.855 bar; the detector arm's verdict is untouched. What changes is how F105 is
  cited: the margin is F106's −0.023 to −0.031 and the class is "between rules and char bag", not "at the rules".

**Status**: F105 **QUALIFIED** (its pre-registered classes stand as recorded under nested roles; the fair-protocol class and
margin are F106's — cite these). TP-80 closed → `task-packs/done/`. A2 class **marginal** by the frozen rule ("complementary but
small; not a sensor case; noted"): the rule reopens 78-F only on "complementary", so this read justifies no `is_error` GPU on its
own; the frozen-sub-2-B "semantic sensor" opening is neither closed ("nothing beyond") nor opened. The two secondary LMs would have read "nothing beyond" under the same rule — the class rests on the pre-registered cell, as frozen; cite the range +0.006 to +0.014 beside it.

**Open question**:
1. **Does the dense head's deficit close with more rows?** The dense features gained more than the sparse bag from 4× rows; the
   curve beyond four folds is unmeasured (a learning-curve read on L would say whether 0.805 is reachable by data alone).
2. **Is the LM's increment a site / penalty artefact of the pre-registration?** C1 used `last@28` at l2_dense 0.1 by pre-registration;
   78-E-X's best site `last@14` (+0.003 over `last@28` alone in A1), a lighter dense penalty, and a focal-site feature (`focal_mean`)
   are unmeasured in the joint head — and whether Qwen3's larger complement is the model or its layer-28 read site is the same question. Post-hoc, CPU, ≈ 20 min per cell; any result stays below the bar unless the gain triples.
3. **78-F fine-tune** (F105 OQ2) is NOT reopened by this read (frozen rule: only "complementary" reopens it); what would justify it is
   a label where the call line is not the answer (`docs/REAL_LABEL_ARC_2026-11_G29.md` §11), not a bigger head on `is_error`.

**Dated note — 2026-12-07 (before publication): time span.** "One month of logs" above should read about fourteen weeks: the
labels run from 2026-08-01 to 2026-11-07.
