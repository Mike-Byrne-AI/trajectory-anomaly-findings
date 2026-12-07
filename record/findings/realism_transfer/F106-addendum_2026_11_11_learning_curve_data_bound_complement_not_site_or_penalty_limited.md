### F106-addendum (2026-11-11) — F106's two open questions measured (TP-81, post-hoc CPU, pre-registered): the frozen-LM dense head is DATA-BOUND at 36 k training rows (3/3 primaries still rising on the last doubling, +0.009 / +0.017 / +0.022 AUROC per doubling; the fitted line meets char₁ 0.805 at 2.1–6.6× the rows and the bar 0.855 at 11–272× — beyond an archive whose positives L already exhausts), and the +0.0135 complement is NOT a read-site or penalty artefact (`last@14` −0.0003 vs C1, `focal_mean@7` −0.0045 n.s., a 10× lighter dense penalty −0.0072 significantly WORSE)

**Verdict line**: **81-A DATA-BOUND; 81-B NOT LIMITED.** Two more post-hoc CPU re-reads of the cached 78-E / 78-E-X features
(`tools/tp78_reread.py --read a3` / `--read a4`; TP-81, frozen in writing and committed before any number; no GPU, no training,
no API, no new forward pass). By the pack's filing rule this is an ADDENDUM, not F107: neither trigger fired — no 81-B cell reads
"complementary" vs char₁ (max +0.0132, marginal), and no 81-A fit puts char₁ within ONE doubling (closest 1.09 doublings,
Qwen2.5; 1.5 under its own last-doubling slope). F105's and F106's classes, Branch Z, and the "78-F not reopened" status are all
unchanged. What the arc gains is two measured answers where F106 had two questions: (OQ1) the dense head's deficit to char₁ DOES
close with rows — direction real, slope crude, reach NOT available from this archive; (OQ2) the complement belongs to the model
at the pre-registered site and penalty, not to the site/penalty the pack happened to freeze. Verdict cap `[probable]`, as F106:
one owner, one month of logs, one harness family; the extrapolations below are `[imagined]` beyond the measured four points.

**Observation**:

(1) **81-A — the learning curve in training folds** (`--read a3`; ≈ 20 min CPU, 16 cells). For eval fold f and k ∈ {1, 2, 3, 4}
the converged L-BFGS head trains on the first k folds of the NESTED order [head, backbone…] (k = 1 = the one head fold = F105's
nested cell under inner l2; k = 4 = every non-eval fold = TP-80 A1), l2 chosen inside the training rows (grouped half-split,
seed 0), scored on fold f; denial-free AUROC on L (44,969 rows / 4,406 positives), paired cluster bootstrap over 834 sessions
(B = 1000, seed 0). **Anchor**: every k = 4 cell reproduces its stored A1 cell BIT-EXACTLY (|Δ AUROC| = 0, max |Δ score| = 0 on all
four cells) — the new ladder code path is the frozen A1 path. **Soft check**: Qwen3 `last@28` k = 1 = 0.7601 = 78-E-X's inner-l2
one-fold read 0.7601 (same protocol, same number).

| cell | k=1 (8,994 rows / 881 pos) | k=2 (17,988 / 1,762) | k=3 (26,981 / 2,644) | k=4 (35,975 / 3,525) = A1 | gain k=4 vs k=2 [95 % CI] | gain k=4 vs k=1 | slope / doubling (OLS, R²) | doublings to char₁ 0.805 (× rows) | to bar 0.855 | rule |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B `last@28` (primary) | 0.7601 | 0.7723 | 0.7753 | **0.7790** | **+0.0068 [+0.0040, +0.0092]** | +0.0189 [+0.0135, +0.0235] | +0.0093 (0.974) | 2.72 (6.6×) | 8.09 (272×) | RISING |
| Llama-3.2-1B `last@final` (primary) | 0.7404 | 0.7562 | 0.7698 | **0.7736** | **+0.0175 [+0.0112, +0.0224]** | +0.0332 [+0.0255, +0.0427] | +0.0173 (0.989) | 1.75 (3.4×) | 4.65 (25×) | RISING |
| Qwen2.5-1.5B-Instruct `last@final` (primary) | 0.7372 | 0.7607 | 0.7757 | **0.7784** | **+0.0177 [+0.0114, +0.0238]** | +0.0412 [+0.0326, +0.0487] | +0.0216 (0.981) | 1.09 (2.1×) | 3.41 (10.7×) | RISING |
| Qwen3-0.6B `last@14` (secondary, reported only) | 0.7619 | 0.7744 | 0.7788 | **0.7819** | +0.0075 [+0.0044, +0.0101] | +0.0200 [+0.0121, +0.0279] | +0.0101 (0.981) | 2.20 (4.6×) | 7.17 (144×) | — |

Every curve is monotone non-decreasing in k (4/4) and every consecutive step has a paired CI above 0 (the smallest, k = 3 → 4 for
Qwen2.5, is +0.0028 [+0.0006, +0.0050]). The paired gap to char₁ 0.805 shrinks with k but never closes: Qwen3 −0.045 → −0.033 →
−0.030 → −0.026; Llama −0.065 → −0.049 → −0.035 → −0.031; Qwen2.5 −0.068 → −0.044 → −0.029 → −0.027 (k = 4 values = F106). The
within-session positive-weighted read moves in step (Qwen3 0.748 → 0.761 → 0.764 → 0.766; Llama 0.734 → 0.747 → 0.759 → 0.764;
Qwen2.5 0.737 → 0.751 → 0.763 → 0.768). The inner l2 choice was 0.1 in 50 of 60 fits of the primaries; at k = 1 and k = 2 the two
larger LMs picked 1.0 in 8 of 20 fits (the small-row regime wants more shrinkage), at k ≥ 3 the choice is 0.1 in 29 of 30.
**Curvature**: per DOUBLING the second gain is below the first for Qwen3 (+0.0122 then +0.0068) and Qwen2.5 (+0.0235 then +0.0177)
and about flat for Llama (+0.0158 then +0.0175), so the OLS line over the four points is the OPTIMISTIC reading for two of three
primaries; under each cell's LAST-doubling slope alone char₁ sits 3.8 / 1.8 / 1.5 doublings away (≈ 14× / 3.5× / 2.8× the rows).
**Decision (frozen)**: 3 of 3 primaries RISING (k = 4 vs k = 2: CI lo > 0 AND point ≥ +0.005) → **DATA-BOUND**. Pre-stated
caveat applies: L holds EVERY T1 main positive in the archive snapshot, so real additional rows would add negatives only; this curve
scales both, hence it is an UPPER bound on what more L-like data could give at this snapshot.

(2) **81-B — the joint head at the better site / a lighter penalty** (`--read a4`; 18 + 16 + 39 min CPU). The 78-A
`oof_combined` path (`fit_joint_fold`, frozen T1 constants) with char₁ ⊕ one Qwen3 block, every cell paired row-for-row against
char₁ (the class) AND against the stored C1 OOF scores (the question). Pre-conditions held: A2 anchor PASS (max |Δp| = 0), C1 =
0.8185 (+0.0135 vs char₁), C1-perm −0.0040 → control clean. Holm over the 3 cells.

| cell | block | effective l2_dense (α) | denial-free (per-fold SD) | within pw | vs char₁ 0.805 [95 % CI] → frozen class | **vs C1 0.8185 [95 % CI]**, Holm p | MOVES? |
|---|---|---|---|---|---|---|---|
| C1-l14 (78-E-X best site) | `last@14` | 0.1 (0.0316) | 0.8182 (0.011) | 0.8174 | +0.0132 [+0.0081, +0.0184] → marginal | **−0.0003 [−0.0047, +0.0041]**, 0.89 | no |
| C1-focal7 (78-E-X best focal cell) | `focal_mean@7` | 0.1 (0.0316) | 0.8140 (0.009) | 0.8134 | +0.0090 [+0.0057, +0.0126] → nothing beyond | **−0.0045 [−0.0094, +0.0002]**, 0.12 | no |
| C1-light (10× lighter penalty) | `last@28` (the 78-E feature) | **0.01** (0.1) | 0.8113 (0.014) | 0.8095 | +0.0063 [−0.0009, +0.0132] → nothing beyond | **−0.0072 [−0.0098, −0.0044]**, < 0.001 (WORSE) | no |

Within-session positive-weighted paired vs C1: −0.0012 ± 0.0025 / −0.0053 ± 0.0030 / −0.0092 ± 0.0016 — same ordering, same
verdicts. **Decision (frozen)**: 0 of 3 cells MOVE (a MOVE is a POSITIVE Holm-surviving gain ≥ +0.005 vs C1) → **NOT LIMITED**;
no cell reads "complementary" vs char₁ → nothing is flagged POST-HOC complementary; 78-F stays closed.

**Expectations vs results** (pre-registered in TP-81 before any number):

| # | expectation | result | hit? |
|---|---|---|---|
| E1 | every k = 4 anchor hits (tol 1e-4) | 4/4 bit-exact (|Δ| = 0, max |Δ score| = 0) | HIT |
| E2 | point estimates non-decreasing in k for every primary | 3/3 (and the secondary) | HIT |
| E3 | gain k = 1 → 4 ≥ +0.015 for every primary | +0.0189 / +0.0332 / +0.0412 | HIT |
| E4 | slope per doubling in [+0.005, +0.015] | Qwen3 +0.0093 in band; Llama +0.0173 and Qwen2.5 +0.0216 ABOVE it | MISS (1/3) |
| E5 | ≥ 2 doublings to 0.805 for every primary | Qwen3 2.72; Llama 1.75 and Qwen2.5 1.09 BELOW 2 (1.8 / 1.5 under the last-doubling slope) | MISS (1/3) |
| E6 | C1-l14 within ±0.005 of C1 | −0.0003 | HIT |
| E7 | C1-focal7 ≤ C1 | −0.0045 | HIT |
| E8 | C1-light within ±0.005 of C1 | −0.0072, CI entirely below 0 (significantly worse) | MISS |
| — | net 81-B NOT LIMITED | NOT LIMITED | HIT |

Five of eight hit. The three misses point one way: the two LARGER frozen LMs (1 B / 1.5 B) learn faster from rows than the 0.6 B
whose curve the expectations were modelled on (F106 A1 had already shown the dense heads gaining more than the sparse bag from the
same 4× rows), and a lighter dense penalty is not neutral but harmful — the inner-selected 0.1 (47/60 in 78-E-X, 50/60 here) is
the right shrinkage for a 1–2 k-dim block on ≈ 36 k rows.

**Interpretation**:

- **OQ1 — direction yes, reach no.** At 36 k training rows the converged dense head on frozen last-token states is still learning:
  the deficit to the call's own char bag closes at +0.009 (0.6 B) to +0.022 (1.5 B) AUROC per doubling of rows. Taken at face value
  (a straight line in log rows — `[imagined]` beyond the four points, and optimistic for two of three curves), the 1–1.5 B LMs
  would meet char₁ 0.805 at roughly 2–3.5× the rows (≈ 9–15 k positives against the archive's 4,415) and the 0.6 B at ≈ 6.6×; the
  bar 0.855 sits at 11–272× — "not reachable by data alone from this archive" by any of the readings, and the archive gains
  positives at roughly 1.5 k per month of the owner's use, so even the char₁ crossing is months of logging under the assumption that
  new rows behave like L. This is the only fact that could ever have justified another `is_error` run, and it says: a bigger
  labelled set would help a frozen-LM head, but not toward the bar, and not within this arc.
- **OQ2 — no.** F106's +0.0135 reproduces at the 78-E-X best site (`last@14`, +0.0132, −0.0003 vs C1), so "is Qwen3's larger
  complement the model or its layer-28 read site" resolves to the MODEL — the two best `last` layers carry the same complement. The
  focal-line mean state carries LESS of it (+0.009; the C1 − C1-focal7 gap −0.0045 does not survive Holm, p 0.12): the complement
  lives in the last-token state's view of the whole 1,024-token tail, not in a re-read of the labelled line the char bag already
  owns. A 10× lighter dense penalty costs −0.007 with a CI entirely below zero — the pre-registered choice was right, and a
  site/penalty search would not have found a bigger complement.
- **Status unchanged**: F105 Branch Z; F106 A1-i and MARGINAL; the frozen-sub-2-B "semantic sensor" opening neither closed nor
  opened; 78-F not reopened. The real-label arc now has its two open questions measured and closes.

**Method notes** (small; no new CLAUDE.md row proposed — both are instances of existing rows):
- A four-point OLS over NESTED training sets treats non-independent points as independent and smooths a decelerating curve into a
  line; report the LAST-doubling slope beside the OLS slope, as above (the pack's "≥ 2 doublings" phrasing was written against the
  OLS; the conservative reading is given beside it).
- The `--read a4` close crashed on a summary-dict key (`KeyError: 'lm'`, a label TP-80's C1 cell never stored) AFTER all three cells
  and their OOF scores were on disk; a one-line fix and the resume path re-derived the decision in 1 s. Run a close-path smoke
  (decision + summary on stub cells) before a multi-hour read — the TP-78 unattended-run lesson, one layer up.

**Open question**:
1. The learning curve measured here scales positives AND negatives; the archive can supply only negatives beyond L. A curve that
   holds positives fixed and adds within-session negatives (what more real rows would actually add) is unmeasured and would need a
   fresh vetting draw — cheap on CPU, but it answers a question no frozen rule currently asks.
2. Whether the complement's SIZE tracks model size (0.6 B +0.0135 vs 1 B +0.006 vs 1.5 B +0.0095 in F106 — not monotone) or model
   family stays unmeasured; the slope-per-doubling ordering here (1.5 B > 1 B > 0.6 B) is n = 3 and `[probable]` at best.

**Provenance / re-derivation**: `python tools/tp78_reread.py --read a3` and `--read a4` reload the cached cells
(`data/tp78/reread/a3/*.json` + `*_k{1..4}.npz`, `data/tp78/reread/a4/*.json` + `*_oof.npz`; owner-local, gitignored) and re-apply
the frozen decision functions `decide_a3` / `decide_a4`; the cell-level cache check precedes any feature load, so both re-derive
after the 78-E / 78-E-X shards were deleted (TP-81 81-D, owner-approved 2026-11-11). Summaries `data/tp78/reread/a3.json` /
`a4.json`; run log `data/tp78/reread/reread.log`; `runs/RUNS.md` § TP-78 (TP-81 rows). Tests `tests/test_tp78_reread.py` (TP-81
block: `nested_train_order` / `ladder_splits` / `loglinear_fit` / `decide_a3` / `decide_a4` / `A4_CELLS`). Pack
`task-packs/done/TP-81_f106_open_questions_learning_curve_and_site_reread.md`. `verify_finding.py F106` unchanged (SUPPORTS; its
inputs are TP-80's `a1.json` / `a2.json`, untouched).

**Dated note — 2026-12-07 (before publication): time span.** "One month of logs" above should read about fourteen weeks: the
labels run from 2026-08-01 to 2026-11-07. The rate of roughly 1.5 k positives a month given above agrees with that span.
