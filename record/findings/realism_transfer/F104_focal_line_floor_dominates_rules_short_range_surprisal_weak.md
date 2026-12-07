### F104 — On real prospective `is_error` the strongest zero-parameter detector is the labeled call's OWN LINE (char TF-IDF over one event: 0.811 on TP-78's row set L, 0.804 on the full set) — F103's 0.730 was the same content DILUTED over a six-event bag; the rule floor is short-range (the last 6 events ≈ the whole prefix); zero-parameter sequence surprisal carries ≤ 0.60; on L the TP-78 WORKS bar becomes 0.855 denial-free; erratum: F103's R0 0.7922 → 0.7928 (one two-folder session)

**Arm**: `findings/realism_transfer/`. TP-78 Task 78-A (goldprint G-29), 2026-11-09, CPU only — **no model trained**. It files the
vetting calculator round (`task-packs/TP-78_VETTING_2026-11-08.md` §7, C-1..C-8) as a finding, with every load-bearing number
RE-MEASURED this session by committed instruments: `src/prefix_rows.py` (row set L, inherited folds, nested roles),
`tools/tp77_floors.py` (TP-78 flags `--rows-file / --r1-k-events / --window-* / --combined / --nested-roles`, the (folder, session)
loader fix), `tools/tp78_surprisal_floors.py`, `tools/ladder.py --freeze`. Pre-registration committed before any number on L
was read (`a79b4a6`). Results are owner-local and gitignored under `data/tp78/`; this file quotes counts and AUROCs only — no
transcript text, folder name or path. Verifier: `python tools/verify_finding.py F104` (reads the owner-local result JSONs).
Append-only: F103 is not edited; §8 is its addendum.

> **Verdict.** (1) The labeled call's own rendered line is the strongest zero-parameter floor on every line read — pooled,
> denial-free, within-session, full set and L: char TF-IDF at `r1_k_events` = 1 reads **0.811 pooled / 0.805 denial-free /
> 0.804 within-session (positive-weighted) on L**, vs **0.720 / 0.703 / 0.710 for F103's frozen six-event bag** on the same rows
> and folds. F103's TF-IDF floors (0.724 / 0.730) were the focal-line signal diluted by up to 5 × 512 B of results and assistant
> text — the F49 / F59 / F77 mean-dilution shape, now inside a zero-parameter floor. (2) The parsed-event rule floor is short-range:
> R0 over the last 6 events reads 0.777 of the full prefix's 0.793 (full set) and 0.762 of 0.761 denial-free (L); a 256-B window
> reads 0.70 (and, per the vetting's C-1 visibility count, holds no prior error for any row). (3) Zero-parameter sequence surprisal is weak: best event n-gram 0.576, best
> byte n-gram 0.597 (focal line) on L; last-6-event byte surprisal is at chance. (4) Consequence for TP-78 (frozen in
> `config/tp78_frozen.json`, DRAFT until 78-B): **FLOOR_L = char₁ 0.805 denial-free, margin 0.05, WORKS bar 0.855**; the
> within-session floor is char₁'s 0.804. (5) Erratum: F103's full-prefix R0 is **0.7928**, not 0.7922 — 533 rows / 10 positives of
> one session id living under two folders had been cut against the smaller copy; F103's Gate 1 verdict stands.
> [all numbers verified — this session, committed code; readings marked]

---

#### 1. Construction

- **Rows.** Full set = F103's 193,481 T1 main-thread rows / 4,415 positives / 872 sessions. **Row set L** (TP-78's ladder rows,
  frozen rule): every positive + up to 10 within-session negatives per positive (seed 0, the vetting draw — reproduced exactly:
  44,984 drawn), minus 3 groups / 9 sessions (all harness_test) of byte-identical sessions that straddle folds →
  **44,969 rows / 4,406 positives / 40,563 negatives / 863 sessions**; 877 positives carry a permission decision.
- **Folds.** TP-77's `grouped_kfold(session_id, 5, 0)` on the FULL set (realised positives 961 / 948 / 942 / 758 / 806 asserted),
  INHERITED by L — `grouped_kfold` balances sessions by row count, so re-folding L would silently move sessions (pinned by
  `tests/test_prefix_rows.py`; `--rows-file` exits 6 on any disagreement). "Nested" twins train on fold f+1 only and score fold f
  (the head-training role a TP-78 head will have).
- **Floors.** R0 = the 66 parsed-event rule features + standardized logistic; R0@c = the same features computed only over the
  events visible in the last c bytes / c events (port of the vetting C-1 semantics; at w = 0 identical to `prefix_features` on every
  test row, and it reproduces C-1's full-set table to four decimals — §3); word / char TF-IDF at `r1_k_events` k ∈ {1, 6}
  (k = 6 is F103's frozen setting; k = 1 = the labeled call's own line, 512-B head cap); tool-name-only (F97); combined = R0 ⊕ char₁
  in one logistic. Pooled = grouped OOF AUROC; denial-free = positives without a permission decision vs all negatives; within =
  per-session AUROC over sessions holding both classes, unweighted and POSITIVE-weighted (A7).

#### 2. The focal-line floor and the dilution

| floor | full set: pooled / denial-free / within (unw · pos-w) | L: pooled / denial-free / within (unw · pos-w) | L boot95 |
|---|---|---|---|
| **char TF-IDF, k = 1 (focal line)** | **0.804 / 0.798 / 0.775 · 0.779** | **0.811 / 0.805 / 0.802 · 0.804** | [0.799, 0.823] |
| word TF-IDF, k = 1 | 0.798 / 0.788 / 0.770 · 0.771 | 0.805 / 0.797 / 0.798 · 0.797 | [0.792, 0.817] |
| char TF-IDF, k = 6 (F103 frozen) | 0.730 / 0.713 / 0.657 · 0.678 | 0.720 / 0.703 / 0.709 · 0.710 | [0.705, 0.736] |
| word TF-IDF, k = 6 (F103 frozen) | 0.725 / 0.705 / 0.650 · 0.676 | 0.716 / 0.695 / 0.700 · 0.704 | [0.700, 0.730] |
| R0 rules, full prefix (corrected) | 0.793 / 0.786 / 0.652 · 0.730 | 0.764 / 0.761 / 0.709 · 0.753 | [0.743, 0.784] |
| tool name only (F97) | 0.670 / 0.682 / 0.647 · 0.666 | 0.677 / 0.689 / 0.647 · 0.666 | [0.646, 0.706] |
| combined R0 ⊕ char₁ (TP-78 β: a TAG) | — | 0.823 / 0.816 / 0.806 · 0.817 | [0.809, 0.836] |

- **Full set, re-measured with committed code:** char₁ 0.8038 [0.789, 0.817] (the vetting C-8 read 0.8033 before the loader fix of
  §8 — the +0.0005 is that one session); paired within-session char₁ − R0 +0.123 (SE 0.008) unweighted / +0.049 (SE 0.008)
  positive-weighted over 824 sessions — the vetting's values. [verified]
- **Paired within-session (L, per-session differences, n = 822 sessions):** char₁ − R0 **+0.093 (SE 0.008) unweighted, +0.051 (SE
  0.007) positive-weighted**; char₁ − tool-only +0.156 / +0.138; combined − char₁ +0.004 (SE 0.005) / +0.013 (SE 0.004). Once the
  call line is read, the rules add ≈ 0.01. [verified]
- **Permuted-grouping twin (L):** char₁ 0.839 and word₁ 0.839 under a session-straddling split vs 0.811 / 0.805 grouped; R0 0.767 vs
  0.764. Content memorizes sessions (+0.03), the rules do not — as F103 saw for k = 6. The grouped numbers are the honest ones.
- **Nested (train fold f+1 only):** char₁ 0.793 pooled / 0.786 denial-free, R0 0.757 / 0.753 — the head-sized-training handicap is
  ≈ 0.01–0.02. [verified]
- **Reading [probable].** What the line carries is the command / path / arguments of the call — a test command, a path pattern, a
  permission-rule match. This is "which calls fail", not "which trajectories go wrong": it is the real-label, discriminative form of
  the per-call content signal F2 / F31 called content novelty. It is still the right floor, because a byte LM at any context reads
  these bytes first, and a 256-B window sees little else (§3).

#### 3. The rule floor's reach (R0@c; reproduces vetting C-1 exactly from committed code)

| window | full set: pooled / denial-free / within pos-w | L: pooled / denial-free / within pos-w |
|---|---|---|
| tool name only | 0.670 / 0.682 / 0.666 | 0.677 / 0.689 / 0.666 |
| 256 B | 0.702 / 0.715 / 0.680 | 0.704 / 0.716 / 0.682 |
| 1,024 B | 0.759 / 0.767 / 0.730 | 0.748 / 0.756 / 0.734 |
| 4,096 B | 0.774 / 0.777 / 0.727 | 0.757 / 0.761 / 0.735 |
| 6 events | 0.777 / 0.778 / 0.742 | 0.760 / 0.762 / 0.745 |
| 64 events | 0.791 / 0.784 / 0.732 | — |
| 256 events | 0.793 / 0.787 / 0.730 | 0.766 / 0.763 / 0.749 |
| full prefix | 0.793 / 0.786 / 0.730 | 0.764 / 0.761 / 0.753 |

Every full-set cell equals the vetting's C-1 table (0.7021 / 0.7594 / 0.7742 / 0.7772 / 0.7907 / 0.7928 pooled; 0.6802 / 0.7302 /
0.7265 / 0.7416 / 0.7315 / 0.7300 positive-weighted) — the C-1 numbers are now reproducible from `tools/tp77_floors.py`, not a
scratch script. Readings: nothing the rules use lies beyond ~64 events; on L the 6-event window matches the full prefix; the byte
axis is live only between 256 B and ~4 kB — a Branch-R threshold for TP-78, if any, lives there. [verified; reading probable]

#### 4. What the within-session statistic can resolve

Full set, per-session differences over the 824 two-class sessions: R0 − tool-only = **+0.005 (SE 0.007) unweighted** but **+0.064
(SE 0.007) positive-weighted**. In the unweighted mean R0's history adds nothing over tool identity; weighted by positives it adds
+0.06 — the unweighted mean is dominated by single-positive sessions (293 of 824; vetting C-7). TP-78 therefore reads the
POSITIVE-weighted mean, with a 2 × paired-SE tag margin (reference SE char₁ − R0 on L: 0.007). [verified]

#### 5. Row set L shifts the floor's composition

Capping negatives at 10 per positive within each session removes most of the between-session base rate F103 flagged: re-fitted on
L, R0 falls 0.793 → 0.764 while the focal-line floor stays at 0.81, and R0's unweighted within-session value RISES 0.652 → 0.709. The
vetting's L anchors (R0 0.752, char₁ 0.780) were full-set scores READ on L; re-fitting on L raises both (0.764 / 0.811) — which is
why TP-78's bar is 0.855, not the ≈ 0.83 the pack carried. k_neg is a between-/within-session dial, not only a compute knob.
[verified]

#### 6. The permission-denial stratum

884 of 4,415 full-set positives (877 on L) carry a permission decision (820 permission-rule, 59 user-rejected, 2 automode-blocked,
2 cancelled, 1 interrupted); no negative row carries one. They are predictable from the call text and the permission rules, not the
trajectory. TP-78's primary WORKS line is denial-free; the all-positives number is reported beside it. [verified]

#### 7. Zero-parameter sequence surprisal (L, nested roles: fit on fold f's backbone sessions, score fold f)

- **Events** (Witten-Bell token n-gram, per-fold vocabulary of 311–321 symbols, unseen rate 0.016–0.081 %): best readout k = 4
  mean over the last 6 symbols, **0.576 pooled** / 0.581 denial-free / 0.556 within pos-w; held-out NLL 2.47–2.62 nats/token
  (k = 3 best in every fold) — the R2 backbone bar.
- **Bytes** (`BackoffNgramScorer` order 8, fit capped at 24–40 MB per fold — order-8 count tables cost ~0.3 GB host RAM per MB of
  text; every byte scored in its true in-session context): best readout k = 3 mean over the focal line, **0.597 pooled** / 0.606 /
  0.610 (reproduces C-3's 0.588 / 0.597 / 0.609); every last-6-event readout ≤ 0.537; mean effective order 6.4 of 8 (coverage live,
  F92 rule). Held-out NLL on whole held-out sessions 1.61–2.00 nats/byte (k = 5 best in 4 of 5 folds: the F95 λ over-trust on a
  capped fit) — the R3 backbone bar, taken at the BEST order per fold.
- Reading: generative surprisal of the call line is a weak, within-session-positive signal; of the surrounding events, none.
  TP-78's P4 ("every native surprisal readout < 0.65") is the project's own law (F59: a generative readout dilutes) applied in
  advance. [verified; reading probable]

#### 8. F103 addendum and erratum (append-only — F103 is not edited)

- **Addendum.** The content floor at the labeled position is 0.804 (char TF-IDF, k = 1), not F103's 0.730 (k = 6): F103's
  Gate 1 PASS stands and is stronger, and its winning floor would be the focal-line content floor rather than R0 had k = 1 been
  frozen. F103's "most of the pooled margin is between-session" reading holds for R0 (§4) but NOT for the focal-line floor, which is
  the only zero-parameter floor that is strong within a session (0.80 positive-weighted on L).
- **Erratum.** `tools/tp77_floors.py::_jobs_t1` keyed main transcripts by session id; one id lives under two folders (names differing
  by drive-letter case; the smaller transcript is a byte-prefix of the larger), and the last manifest row — the smaller copy — was
  loaded for both, so **533 rows / 10 positives** had R0 / R1 features cut against a truncated prefix. Re-measured with the fixed
  loader (keyed by (folder, session id); `LOADER_VERSION` in the feature-cache key): **R0 0.7928** [0.7757, 0.8080] (F103 0.7922),
  word₆ 0.7247 (0.724), char₆ 0.7302 (0.730), tool-only 0.6702 (0.670). Gate 1's rule on the corrected numbers: margin 0.293 ≥ M =
  0.05, CI lower bound 0.776 > 0.5, Holm survives — PASS unchanged. No other session is affected (row-by-row comparison of the
  two feature matrices: 533 differing rows, all in that one session). [verified]

#### 9. What this does to TP-78 (frozen in `config/tp78_frozen.json`; status DRAFT until the 78-B smoke)

FLOOR_L = char₁ (0.8050 denial-free, 0.8113 all-positives; SD_fold 0.0090) → margin 0.05 → **bar 0.855 denial-free**; within-session
floor 0.804 (char₁); comparators per cell: R0@256 B 0.716, R0@1 kB 0.756, R0@4 kB 0.761, R0@256 ev 0.763 (denial-free); surprisal
floors 0.576 (events) / 0.597 (bytes); NLL bars per fold as above; n_family 33. Predictions P1–P7 are frozen with these values. A
TP-78 cell must therefore beat a bag of character n-grams over the call line by 0.05 to WORK — the pack's own outcome classes
already name a cell at 0.78–0.82 as "re-derived a bag of n-grams".

#### 10. Open items

1. The focal-line floor's strata (project class, origin kind, prefix-length bins, no-match) on L — computed by `tp77_floors` (in
   `floors_L_k1.json`), to be read in F105's strata table, not here.
2. A fit-uncapped byte n-gram (a numpy count-table implementation) would tighten the R3 bar; the capped bar is LENIENT (easier to
   beat), which the pack states.
3. F103's two Gate-0 re-derivations (lenient 0b, recall-anchored 0c) still await owner confirmation; nothing here depends on them
   beyond what TP-78 already does.

**Dated note — 2026-12-07 (before publication): "zero-parameter".** Here, in F103 and in F111 the term means no learned
representation and no neural network. The floors are either rules and hashed n-gram TF-IDF bags (the idf fitted per fold) read
by a logistic regression whose weights are fitted per fold, or an n-gram model's surprisal used as the score (section 7).
