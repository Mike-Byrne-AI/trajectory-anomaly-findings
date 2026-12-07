### F103 — Real prospective `is_error` on Claude Code tool calls IS prefix-predictable at zero parameters: TP-77 (G-29 Gates 0+1) — Gate 0 PASS under two re-derived readings, Gate 1 PASS (R0 parsed-event rules 0.792 / word TF-IDF 0.724 / char TF-IDF 0.730 grouped out-of-fold AUROC; every session-cluster bootstrap CI clears 0.5 by > 0.2; all three survive Holm) → "TP-78 may be authored"; but tool identity alone reads 0.670 and the within-session mean is 0.65, so much of the pooled margin is BETWEEN-session; T2 Codex `turn_aborted` HALTS at Gate 0a (297 < 864)

**Arm**: `findings/realism_transfer/`. Task pack TP-77 (goldprint G-29 §4–§5), executed 2026-11-07 (77-A..77-G) and
overnight 2026-11-07/08 (77-H), CPU only. **No transformer was trained in this pack.** Freeze commit (Gate 0d) `5926d5d`;
instruments `tools/archive_snapshot.py`, `tools/cc_events.py`, `tools/codex_events.py`, `tools/derive_labels.py`,
`src/grouped_folds.py`, `src/tfidf.py`, `src/tp77_logistic.py`, `tools/tp77_floors.py`; constants `config/tp77_frozen.json`
(status FROZEN). Every label table, data card, feature store and result JSON is owner-local and gitignored under `data/tp77/`;
this file quotes counts and hashes only — no transcript text, no folder name, no path. Strata are reported by class and kind,
never by project. Append-only: F77–F80, F89, F92, F95, F99 are not edited.

> **Verdict: Gate 0 PASS (under two author re-derived readings — owner to confirm) · Gate 1 PASS → "TP-78 may be authored".**
> On 4,415 real prospective `is_error` positives against 189,066 same-session negatives (872 sessions, 412 project folders,
> pinned archive snapshot of 2026-11-07), every zero-parameter floor registers far above the frozen margin M = 0.05: R0
> parsed-event rules **0.792** (session-cluster bootstrap 95 % 0.775–0.807, B = 1000), word TF-IDF 0.724 (0.703–0.743), char
> TF-IDF 0.730 (0.709–0.747), all three Holm-surviving; the winning floor is R0, so **FLOOR = 0.792**. The label IS
> prefix-predictable at this altitude (not Branch N) and the ladder has a live carrier to be read against (F91).
> Calibration, in the same breath: (i) the tool-name-only label-marginal floor (F97) already reads **0.670**; (ii) the
> within-session mean AUROC is **0.65**, so a large share of the pooled margin is between-session base rate, not step-level
> trajectory dynamics; (iii) Gate 0 passes only under the lenient POSITIONAL 0b reading and the recall-anchored 0c bar — under
> the pack's literal text both would read FAIL — so the verdict is conditional on the owner confirming corrections 1–2 (§3).
> T2 (Codex `turn_aborted`) HALTS at Gate 0a (297 positives < N_min 864) and is reported as census + descriptive floors only.
> [numbers verified — this run; reading (ii) probable]

---

#### 1. Construction (frozen before any floor was read; `config/tp77_frozen.json`, freeze commit 5926d5d)

- **Source.** The two owner-local transcript ARCHIVES (never the 7-day live stores), pinned 2026-11-07 by `tools/archive_snapshot.py`;
  manifest sha256 `4b206394b80fbf9a23db4e2afe2097810437e07b39608bca3604afba3ef7abb3`: 12,679 Claude Code files (3,918 main sessions, 1,597
  direct sub-agents, 6,678 Workflow-tool agents, 486 workflow journals; 0 catalog inconsistencies, 0 orphan parents) and 4,001 Codex
  rollouts (one readable variant per id; 0 zstd-only). Every later tool reads a row through `read_pinned` — raw files as their first
  pinned-size bytes, hash-verified; gz by size; a compression twin only when its decompressed bytes hash to the pin. Pin verification
  recorded in the data cards: 12 still-live Claude files had grown between pin and derivation and were truncated to the pin; 3 Codex
  rollouts had been gzipped by the archiver and were served from verified twins.
- **Unit / label / cut (frozen, `tools/derive_labels.py`; Gate 0d sha256 of `cc_events.py` 4a29eb5e…, `codex_events.py` 8c47804f…,
  `derive_labels.py` 162d82e6… in the constants file; blob hashes at the freeze commit equal the working-tree hashes).** T1: a
  `tool_use` event with a joined `tool_result`; label = `is_error is True` read from METADATA; prefix = the rendered trace up to and
  including the call's own line (byte-span cut — the result is never in the window). Pairing within session; emitted rows = every call
  of a session with ≥ 1 positive. T2: a Codex turn; label = terminated by `turn_aborted`; operative cut = prompt-end (§3, item 3).
- **Population (pass 3, pinned).** 3,918 main sessions → 211,014 calls, 210,971 with a joined result, **4,415 errors (2.09 %)**; emitted
  **193,481 main rows (4,415 pos / 189,066 neg) in 872 sessions** (the census counted 873 session-folder pairs: one session id appears
  under two project folders; grouping is by session id, so the 872-group fold is the conservative one; no gate moves — N_sess min is 5).
  Sub-agent stratum: 387,386 calls, 7,791 errors, emitted 377,817 rows grouped under 318 parent uuids. 181,781 `api-request-blob`
  records dropped and counted. Project classes (frozen predicate over folder NAMES only): real_work 3,820 positives / 183,433 negatives,
  harness_test 595 / 5,633 among the emitted main rows; 412 folders hold ≥ 1 positive (73 real_work / 339 harness_test).
- **Label-side composition of the 4,415 positives (reported, never a feature).** First result line `Exit code N` 2,874 (65 %),
  `<tool_use_error>` 402 (9 %), other 1,139 (26 %); permission denials 884 (20 %: permission-rule 820, user-rejected 59, cancelled 2,
  automode-blocked 2, interrupted 1) — these have NO negatives by construction; no-match sub-stratum (frozen head-token rule) 132 (3 %).
  Negatives: 5,960 empty results, 3 `<tool_use_error>` first lines, 0 `Exit code` first lines.
- **Prefix geometry.** Median prefix 377 events / 592 kB for positives vs 539 events / 750 kB for negatives; p90 ≈ 7.6k events /
  9.7 MB. Frozen bins [64, 256, 1024, 4096] events / [1e5, 5e5, 2e6, 8e6] bytes; every main bin holds ≥ 548 positives.
- **Owner skew (G-29 §4 mandated; nearest preceding user turn of each emitted main row).** human 80,598 rows (1,863 pos),
  task-notification 48,840 (979), meta 53,323 (952), unlabeled 7,480 (575), plugin 3,148 (46), peer 67 (0), auto-continuation 25 (0);
  66 of 80 sampled sessions had ≤ 1 human turn. This is one owner's autonomous-heavy usage; nothing here is a population statement.

#### 2. Gate 0 (all evaluated in writing before any floor; verdicts under the FROZEN readings, literal readings beside)

| gate | rule as frozen | realised | verdict |
|---|---|---|---|
| 0a census | N_pos ≥ N_min where 1.96·SE_HM(0.5; N_pos, N_neg) ≤ M/2, M = max(0.05, 1.96·SE_HM); no session > 20 % of positives; ≥ 4 projects | T1 main 4,415 ≥ **514** (M = 0.05, SE 0.0044); max session share 7.9 %; 412 folders. Sub-agent 7,791 ≥ 513. **T2 297 < 864** (main-only threads 98 < 727) | T1 **PASS**; sub-agent PASS (beside); **T2 FAIL → HALT** |
| 0b non-circularity | (i) every result span starts at/after its row's cut; no marker hit inside a frame tag or outside any event. Strict letter beside: every `Exit code` / `<tool_use_error>` hit lies inside a prior `tool_result`, and no literal `is_error` anywhere | (i) 0 / 193,481 rows; frame hits 0. Strict: 19,172 rows carry `Exit code` or `<tool_use_error>` in prior NON-result lines (user/assistant/tool_use text), 39,972 rows carry the literal `is_error` (this owner's sessions parse CC transcripts); 224,336 rows carry markers inside prior results (allowed) | **PASS (lenient, frozen)**; strict FAIL reported |
| 0c planted control | planted AUROC ≥ 0.98 × ceiling, ceiling = 0.5(1 + marker recall) − 0.5·marker fpr; fpr ≤ 1e-3 | recall 0.742, fpr 1.6e-5 → ceiling 0.871 → bar **0.854**; planted 0.865 (grouped OOF, repo logistic kernel, 20k-row fit cap) | **PASS**; the pack's literal 0.95 bar: FAIL (unreachable by construction) |
| 0d freeze | sha256 of the three label-side files + manifest recorded in cards and pack BEFORE any floor | hashes above; freeze commit 5926d5d; cards carry the hash and the pin-verification counts | **PASS** |

#### 3. Author corrections — decided in writing at 77-G, before any floor was read (pack §"77-G re-derivations"; owner to confirm)

1. **Gate 0b read POSITIONALLY (lenient).** The strict letter fails on CONTENT bytes that precede the cut — `Exit code` quoted in a user
   or assistant message, the literal `is_error` printed by sessions that themselves parse CC transcripts — never on metadata and never on
   the labeled result. The positional checks (result span after the cut; frame/outside hits) are exactly 0. Strict counts reported above.
2. **Gate 0c bar = 0.98 × the binary-marker ceiling.** A marker with recall r and perfect specificity caps AUROC at 0.5(1 + r); with
   r = 0.742 the pack's 0.95 presumed recall ≥ 0.90 and was unreachable. Re-derived as a recovery fraction of what the planted markers
   can carry (0.854); planted 0.865 passes; 0.95 fails.
3. **T2 operative cut = prompt-end.** The pack's "before the abort record" (terminator cut) makes "a final assistant text is present" a
   near-label structural artifact (present in 1,205 of 1,260 negatives vs 0 of 297 positives); the prompt-end cut (after the turn's
   leading run of user/developer text) is symmetric across classes. The terminator cut is reported beside it (§5g).
4. **T2 HALTS at Gate 0a** (297 < 864): its finding is the census; floors are descriptive, no verdict.
5. **A second logistic implementation.** `src/tp77_logistic.py::fit_logistic_dense` is the repo kernel's algorithm (standardized
   full-batch GD, 800 iters, lr 0.5) vectorised in torch with an additive L2 knob, equivalence-tested to 1e-6 against
   `probe_baselines._fit_logistic`; `fit_logistic_sparse` is L-BFGS over streamed CSR batches for the 2^18-dim TF-IDF rows. The
   pure-Python kernel is O(n·d·iters) and cannot fit 10^5 rows. D-19's one-home rule is noted, not broken silently.
6. **Permission-denial stratum** (884 of 4,415 positives) reported as a label-side stratum (§5e).
7. **Pinned reading** (`read_pinned`, verified compression twins) replaced naïve file reads after live archivers moved and grew files
   mid-run (§1).

#### 4. Gate 1 — T1 main thread (primary; the frozen rule, no post-hoc branch)

Rows 193,481 (4,415 pos / 189,066 neg); 872 session groups; 5 session-grouped folds (seed 0), fold sizes 38,697 / 38,696 / 38,696 /
38,696 / 38,696 with 961 / 948 / 942 / 758 / 806 positives; no group straddles a fold (asserted). Pooled grouped out-of-fold AUROC
(rank form, equal to the pairwise `metrics.auroc` incl. ties); session-cluster bootstrap B = 1000 (seed 0) operative, Wilson (n = n_pos)
beside; Holm over the three bootstrap p-values. Floors wall-clock 3,473 s after an ≈ 8 min feature pass (R0 66 columns; word nnz
72.2 M; char nnz 413.9 M).

| floor | grouped OOF AUROC | cluster-bootstrap 95 % (sd) | Wilson (n = 4,415) | z vs 0.5 (Hanley–McNeil SE 0.0044) | Holm (α 0.05) | permuted-grouping twin | within-session mean (n = 824) |
|---|---|---|---|---|---|---|---|
| **R0 parsed-event rules → logistic** | **0.7922** | **0.7749 – 0.8073** (0.0082) | 0.7799 – 0.8038 | 66.5 | survives (p < 1/1000) | 0.7947 (+0.0025) | 0.652 |
| R1 word TF-IDF (1,2) → L-BFGS logistic | 0.7244 | 0.7032 – 0.7425 (0.0102) | 0.7110 – 0.7373 | 51.1 | survives | 0.7661 (+0.042) | 0.650 |
| R1 char TF-IDF (3,4) → L-BFGS logistic | 0.7300 | 0.7094 – 0.7470 (0.0093) | 0.7167 – 0.7429 | 52.3 | survives | 0.7622 (+0.032) | 0.658 |

**Rule evaluation.** FLOOR = max(0.7922, 0.7244, 0.7300) = **0.7922**; FLOOR − 0.5 = 0.292 ≥ M = 0.05 ✓; the winning floor's
bootstrap CI excludes 0.5 ✓ (lower bound 0.7749); the winning floor survives Holm ✓ → **PASS**. The bootstrap p-values are 0 at
B = 1000 (no resample at or below 0.5), i.e. p < 0.001 before Holm.

**Per-fold values (R0, re-fitted deterministically after the run — the tool had persisted only pooled summaries; the pooled value
reproduces exactly).** fold 0 **0.828** (961 pos, 173 sessions) / fold 1 0.775 (948, 174) / fold 2 0.807 (942, 175) / fold 3 0.769 (758, 175) / fold 4 0.774 (806, 175); mean 0.791, **SD 0.026** (ddof 1), range 0.769–0.828 — so G-29's margin max(0.05, 2 × SD_fold) is 0.0515 here, to be re-derived on TP-78's own row set. Sub-agent stratum per fold: 0.766 / 0.704 / 0.659 / 0.748 / 0.716 (mean 0.719, SD 0.041). Saved as `data/tp77/oof_R0_T1_per_fold.json` + `oof_R0_T1_{main,subagent}.npz` (scores, labels, fold ids; owner-local).

#### 5. Reported, not gated

**5a. Permuted-grouping twin** (session ids shuffled across rows so 825 of 872 sessions straddle folds): R0 is invariant
(+0.0025) while both TF-IDF floors inflate by +0.03 to +0.04 — the twin-crossing inflation probelab measured, now on real data. The
grouped numbers above are the honest ones; the R0 features carry no memorisable content, the n-gram bags do.

**5b. Within-session mean AUROC** (secondary; unweighted mean over the 824 sessions containing both classes): 0.652 / 0.650 / 0.658.
The pooled − within gap of ≈ 0.14 is between-session separation (sessions differ in error base rate, and prefix-length / errors-so-far
features track session identity). The pack pre-registers POOLED as primary; this number cannot rescue a failed primary and is not used
to re-rank. It is, however, the honest step-level read of how much a prefix says about THIS call relative to its neighbours.

**5c. Every single rule alone (grouped OOF AUROC, main).** tool-name-only logistic (the label-marginal floor, F97) **0.670**;
tool × arg-kind 0.670; errors-so-far fraction 0.570; log results-so-far 0.564; log prefix events 0.563; log prefix bytes 0.557;
rolling call count ÷ rolling median (the 3× stop-gate advisory) 0.557; log focal-argument bytes 0.548; previous result errored 0.542;
calls since last human turn 0.539; last user turn is meta 0.531; origin task-notification 0.516; origin other 0.513; run-length of
identical (tool, arg-kind) calls 0.508; log errors-so-far 0.507; previous result empty 0.506; 25-identical streak flag 0.504; origin
human 0.503; origin none 0.500; focal-kind indicators 0.500 (constant on this unit — every row is a `tool_use`). The R0 logistic over all
of them adds +0.122 on top of tool identity; the strongest prefix-HISTORY rule alone is worth +0.07.

**5d. Strata (grouped OOF AUROC within the stratum, positives vs negatives of the same stratum; R0 / word / char; n_pos).**

| stratum | level | n_pos / n_neg | R0 | word | char |
|---|---|---|---|---|---|
| project class | real_work | 3,820 / 183,433 | 0.779 | 0.698 | 0.706 |
| project class | harness_test | 595 / 5,633 | 0.776 | 0.779 | 0.784 |
| prefix length (events) | < 64 | 879 / 17,876 | 0.792 | 0.793 | 0.794 |
| prefix length (events) | 64–255 | 977 / 39,051 | 0.757 | 0.699 | 0.707 |
| prefix length (events) | 256–1,023 | 1,105 / 63,030 | 0.766 | 0.707 | 0.709 |
| prefix length (events) | 1,024–4,095 | 653 / 33,851 | 0.793 | 0.668 | 0.683 |
| prefix length (events) | ≥ 4,096 | 801 / 35,258 | **0.819** | 0.728 | 0.737 |
| prefix length (bytes) | < 100 kB | 832 / 14,186 | 0.798 | 0.807 | 0.810 |
| prefix length (bytes) | 100–500 kB | 1,203 / 55,604 | 0.748 | 0.693 | 0.697 |
| prefix length (bytes) | 0.5–2 MB | 1,092 / 60,313 | 0.777 | 0.708 | 0.708 |
| prefix length (bytes) | 2–8 MB | 740 / 35,244 | 0.792 | 0.671 | 0.687 |
| prefix length (bytes) | ≥ 8 MB | 548 / 23,719 | **0.827** | 0.739 | 0.749 |
| origin kind | human | 1,863 / 78,735 | 0.793 | 0.705 | 0.714 |
| origin kind | task-notification | 979 / 47,861 | 0.786 | 0.697 | 0.701 |
| origin kind | meta | 952 / 52,371 | 0.751 | 0.693 | 0.698 |
| origin kind | unlabeled | 575 / 6,905 | 0.805 | 0.805 | 0.803 |
| origin kind | plugin | 46 / 3,102 | 0.801 | 0.742 | 0.751 |
| origin kind | peer / auto-continuation | 0 / 67 · 0 / 25 | — (no positives) | — | — |

The floor is flat across project class and across origin kinds (R0 0.75–0.81), and rises with prefix length (R0 0.757 at 64–255
events → 0.819 at ≥ 4,096; bytes 0.748 → 0.827) — longer prefixes give the history features more to work with, and long sessions
may also carry higher base rates (a between-session confound, §5b). TF-IDF is strongest on the SHORTEST prefixes (< 64 events 0.79;
< 100 kB 0.81) and on harness_test sessions (0.78 vs 0.70 real_work): stereotyped text in short and test-harness sessions.

**5e. Label-side strata.** Permission denials (884 positives; no negatives by construction, so no within-stratum AUROC): the
remaining 3,531 positives against all negatives read R0 0.786 / word 0.704 / char 0.713 — the floor does not ride on denials. The
no-match sub-stratum (132 exit-1 `grep`/`rg`/`ls`/`find` positives, frozen head-token rule) is harder: R0 0.702 / word 0.624 / char
0.628 vs 0.795 / 0.728 / 0.733 for the other 4,283 positives.

**5f. Sub-agent stratum** (reported beside T1 main with the same rule, never pooled; group = parent uuid). Rows 377,817
(7,791 pos / 370,026 neg); 318 groups; fold positives 1,844 / 1,214 / 1,840 / 1,502 / 1,391; floors wall-clock 8,033 s after an ≈ 16 min
feature pass (word nnz 139.3 M; char nnz 788.1 M).

| floor | grouped OOF AUROC | cluster-bootstrap 95 % (sd) | Wilson (n = 7,791) | Holm | permuted twin (318 straddle) | within-group mean (n = 318) |
|---|---|---|---|---|---|---|
| R0 | **0.7202** | 0.6726 – 0.7613 (0.0219) | 0.7101 – 0.7300 | survives | 0.7486 (+0.028) | 0.661 |
| word | 0.6756 | 0.6158 – 0.7174 (0.0277) | 0.6650 – 0.6858 | survives | 0.7470 (+0.071) | 0.703 |
| char | 0.6906 | 0.6532 – 0.7212 (0.0183) | 0.6803 – 0.7008 | survives | 0.7537 (+0.063) | 0.708 |

The Gate 1 rule applied to this stratum reads PASS-shaped (FLOOR 0.720, CI lower bound 0.673 > 0.5, Holm) but is non-operative.
Single rules: log focal-argument bytes **0.677** (the strongest here — large arguments predict errors in sub-agents), errors-so-far
fraction 0.582, tool-name-only 0.578, tool × arg-kind 0.575. Strata (R0 / word / char): real_work 7,730 pos 0.723 / 0.674 / 0.689;
harness_test 61 pos / 262 neg **0.391 / 0.618 / 0.650** (below chance for R0 on a small stratum — noted, not interpreted); prefix
events < 64: 4,034 pos 0.710 / 0.666 / 0.698, 64–255: 3,135 pos 0.742 / 0.684 / 0.684, 256–1,023: 617 pos 0.676 / 0.667 / 0.676,
1,024–4,095: 5 pos / 1,102 neg → F6 rule, Δ(mean pos − mean neg) +0.014 / +0.0027 / +0.0051, all signs +; prefix bytes < 100 kB
2,728 pos 0.721 / 0.680 / 0.716, 100–500 kB 4,391 pos 0.730 / 0.676 / 0.682, 0.5–2 MB 672 pos 0.682 / 0.642 / 0.652 (no sub-agent row
≥ 2 MB); origin unlabeled 5,978 pos 0.727 / 0.675 / 0.690, meta 1,763 pos 0.696 / 0.666 / 0.680, coordinator 44 pos 0.760 / 0.736 /
0.734, task-notification 5 pos → F6 Δ +0.0001 / +0.0023 / +0.0022 (+), peer 1 pos → F6 Δ −0.0003 / +0.0010 / −0.0014. Permission
denials 1,015 (permission-rule 998, user-rejected 12, cancelled 5); the other 6,776 positives vs all negatives 0.712 / 0.647 / 0.667.
No-match 219 flagged positives 0.688 / 0.589 / 0.584 vs 0.721 / 0.678 / 0.694 for the rest. Here the within-group means EXCEED the
pooled TF-IDF numbers (0.70 vs 0.68) — heterogeneity across parent groups hurts pooled text floors, the opposite of the main thread.

**5g. T2 — Codex `turn_aborted` (HALTED at Gate 0a; census + descriptive floors, NO verdict).** Census: 4,001 rollouts (654 main /
3,347 sub-agent threads; originators Codex Desktop 2,871 / codex_vscode 1,128 / codex-tui 2); 15,164 turns; **297 aborted** (+16 untied
to a started turn; every abort reason `interrupted`); 656 open turns excluded; 270 rollouts with ≥ 1 abort; emitted 1,557 turn rows
(297 pos / 1,260 neg) in 117 root-thread groups (171 rollouts whose parent thread is outside the snapshot still group under it).
Aborted turns: median 6 tool calls / 19 events; completed: 8 / 21. Gate 0a: N_min 864 at N_neg 1,260 (M = 0.0614) → 297 FAIL;
main-only threads 98 vs 727. The floors below inherit T1's feature design (the T2 block of the constants file names none of its own;
`tools/tp77_floors.py::target_constants`), so Codex tool names fall into the `other` buckets of the CC tool vocabulary.

Descriptive floors (same machinery as T1; 5 root-thread-grouped folds with 60 / 60 / 63 / 49 / 65 positives; B = 1000; 102 of the 117
groups hold both classes; ≈ 75 s per cut):

| cut | R0 (bootstrap 95 %) | word TF-IDF | char TF-IDF | permuted twin R0 / word / char (102 straddle) | within-group mean R0 / word / char |
|---|---|---|---|---|---|
| **prompt-end (operative)** | 0.748 (0.695–0.792) | 0.834 (0.780–0.875) | **0.839** (0.792–0.874) | 0.764 / 0.863 / 0.864 | 0.694 / 0.746 / 0.765 |
| terminator (the pack's literal "before the abort record") | 0.899 (0.869–0.928) | 0.983 (0.971–0.991) | 0.985 (0.978–0.991) | 0.910 / 0.984 / 0.987 | 0.913 / 0.980 / 0.981 |

The Gate 1 rule applied mechanically reads PASS-shaped at both cuts (T2's M = 0.0614); it is NON-operative — T2 failed Gate 0a and no
verdict is drawn. What the numbers do say: (i) the terminator cut IS the construction leak correction 3 named — +0.15 AUROC over
prompt-end for both rules and text; the "final assistant text present" artifact (1,205 of 1,260 negatives, 0 of 297 positives) and
the event vicinity of the abort record do the work; (ii) at the prompt-end cut text beats rules (0.84 vs 0.75): the user/developer
prompt itself and the preceding turn's tail are informative of an interrupt, while the single rules are prefix length (log prefix bytes
0.709, log prefix events 0.707, results so far 0.685) and the stop-gate rolling ratio 0.655; the tool-name floor is not defined here
(Codex tool names fall into `other`). Strata at prompt-end (char / R0; n_pos): trigger composer 103 pos **0.925 / 0.883** vs
untriggered 173 pos 0.735 / 0.693, the rest F6-thin (goal 6, guardian_review 7, queue 2, async-question 6; every char Δ positive);
source main threads 98 pos 0.762 / 0.674 vs sub-agent threads 199 pos 0.882 / 0.788; prefix events < 64: 198 pos 0.868 / 0.733,
64–255: 61 pos 0.780 / 0.657, 256–1,023: 21 pos 0.659 / 0.528, 1,024–4,095: 16 pos 0.557 / 0.477, ≥ 4,096: 1 pos (F6, Δ +).
**Caveat for any future T2**: 199 of the 297 aborts sit on sub-agent threads, and a parent's interrupt plausibly aborts its children
in cascade — those positives are not independent events; the root-thread grouping keeps them in one fold but does not make them
independent evidence, so even a 3× larger archive would need a cascade-aware census before Gate 0a is re-read. [descriptive — census +
floors; no verdict]

#### 6. Reading (what the numbers do and do not say)

- **The label is prefix-predictable at this altitude. [verified — this run]** Three independent zero-parameter detectors clear
  0.5 by > 0.2 with session-cluster CIs an order of magnitude narrower than the gap; Holm is a formality. Branch N is closed for T1.
  This is the project's first real outcome label and its first real-data floor read from metadata the project did not construct.
- **Structured events beat bag-of-text.** The R0 rules over parsed events (0.792) beat both TF-IDF floors on the rendered text of the
  last six events (0.724 / 0.730) by ≈ 0.06 with non-overlapping CIs. The text floors are a FROZEN-config lower bound on what TF-IDF
  can do (D = 2^18 hashing, 100 L-BFGS iterations, k = 6 events, 512 B per event) — a tuned text model may close the gap; that is a
  TP-78 question, not a revision of the floor.
- **Strip the flattering evidence. [probable]** Two label-side facts bound how much is "trajectory": (i) the tool name alone — a
  pure label-marginal detector in the F97 sense (D-24 candidate) — reads 0.670, so tool identity carries the larger part of R0's margin
  and the prefix-HISTORY features add +0.12; (ii) the within-session mean is 0.65, so a large part of the pooled separation is
  between-session base rate (which sessions error a lot), not a step-level forecast. A model that "beats 0.792 pooled" by learning
  session identity has learned nothing TP-78 wants; the within-session read must travel with the pooled one.
- **The grouping matters, and in the direction probelab predicted.** Letting sessions straddle folds inflates the text floors by
  +0.03 to +0.04 (main) and +0.06 to +0.07 (sub-agents) while leaving R0 unmoved. Any TP-78 rung that memorises content will inflate the
  same way; session-grouped folds are not optional there.
- **The floor is not an artifact of one stratum.** It is flat across real-work vs harness-test, across human vs scheduled vs meta
  origin, and survives removing the 884 permission denials (0.786). It is weakest on the no-match sub-stratum (0.70) and on sub-agent
  harness-test rows (0.39, 61 positives — a small-stratum anomaly, not a finding).
- **Prefix length helps R0 and hurts TF-IDF.** R0 climbs from 0.757 to 0.819 with prefix length while the text floors peak on the
  shortest prefixes — the two representations read different things (history statistics vs local wording), which is exactly the
  representation axis G-29's ladder sweeps.
- **The frame is harmless here.** The rendered text uses the converter's four tag literals (F99); every row shares them, and the
  R0 floor reads parsed events, not text. Nothing in Gate 1 depends on the renderer.
- **Gate 0 passed under re-derived readings, not under the pack's letter.** Under the literal text, 0b (strict) and 0c (0.95) both
  read FAIL; both re-derivations were made in writing before any floor was read (the F93 / TP-64 / TP-66 discipline) and neither moves a
  verdict in the owner's favour by construction — the strict 0b failure is on content bytes the construction cannot remove, and the
  0.95 bar was arithmetically unreachable at the observed marker recall. The owner's confirmation is still required before TP-78 spends GPU.

#### 7. Open items for TP-78 (the ladder; authored 2026-11-08 — see `task-packs/TP-78_*.md`)

1. **What the knee must beat.** G-29 §5: a rung WORKS iff grouped-fold AUROC ≥ FLOOR + max(0.05, 2 × SD_fold(FLOOR)) in ≥ 2 of 3 seeds,
   Holm across the ladder, Gate 2 passed. With FLOOR = 0.7922 and the R0 per-fold SD (§4) the bar is re-derived at TP-78's own
   freeze step — not copied from here. Report the within-session mean (0.652) beside it as the co-reported bar.
2. **Which representation reaches.** R0 (parsed events) > text on a 6-event window; the natural first rung is R2 — the event-token
   stream (`R|tool|arg|result|size` symbols) with whole-prefix reach — then R3 bytes at c ∈ {256, 1K, 4K, 16K}. Median prefix is
   377–539 events, p90 ≈ 7.6k, so a 1,024-token event window covers the median but not the tail; stratify by prefix length as here.
3. **Controls that must travel.** Tool-name-only label-marginal floor (0.670) at every rung; the Hewitt–Manning control task
   (≤ 0.55); the permuted-grouping twin; the permission-denial-free read (0.786); the no-match sub-stratum; three seeds per trained rung.
4. **Instrument gaps found here.** `tools/tp77_floors.py` persisted only pooled OOF summaries (per-fold R0 values were re-fitted
   afterwards; `data/tp77/oof_R0_T1_*.npz`) and leaves ≈ 54 GB of per-fold TF-IDF transforms under `data/tp77/features/*/tmp/`
   (regenerable); the ladder runner must persist OOF scores + fold ids and clean its scratch.
5. **T2 stays underpowered** (297 positives; N_min 864). A Codex replication needs ≈ 3× more aborted turns than this archive holds;
   T3 (CodeTraceBench) remains the only cross-population arm and is optional.

---

**Observation**: On the pinned 2026-11-07 archive snapshot, zero-parameter detectors predict a real Claude Code tool call's
`is_error` outcome from its prefix at grouped out-of-fold AUROC 0.792 (parsed-event rules), 0.724 (word TF-IDF) and 0.730 (char
TF-IDF) over 4,415 positives / 189,066 same-session negatives in 872 sessions; cluster-bootstrap CIs 0.775–0.807 / 0.703–0.743 /
0.709–0.747; Holm all survive. Tool identity alone reads 0.670; the within-session mean is 0.65. Sub-agent stratum 0.720. T2 Codex
`turn_aborted`: 297 positives < N_min 864.
**Context**: TP-77 (G-29 Gates 0+1), CPU, 2026-11-07/08; frozen labels, cut, predicates and constants (`config/tp77_frozen.json`,
freeze commit 5926d5d); five session-grouped folds; data owner-local and gitignored. No transformer was trained in this pack.
**Why it matters**: The project has a real outcome label and a live floor for the first time; the G-29 ladder (TP-78) is licensed and
has a concrete number to beat (0.792 pooled; 0.65 within-session). It also fixes the shape of every later claim: the pooled margin is
substantially between-session and tool-marginal, so "beats the floor" must be read within-session and against the label-marginal
control, or it says nothing about trajectories.
**Status**: acted on — TP-77 moved to `done/`; TP-78 authored (owner review pending). Owner items: confirm the seven 77-G author
corrections (§3; the Gate 0 verdict rests on 1–2); the TP-74 retirement note stands as written in `task-packs/done/`.
**Open question**: Is any part of the within-session 0.65 a forecast of THIS call's failure rather than a drift in the session's
error rate — i.e. does a rung beat R0 within-session, on the permission-denial-free rows, under the tool-name control? That is
TP-78's primary question; nothing here answers it.

**Owner confirmation (2026-11-11; appended, nothing above edited)**: the two Gate-0 re-derivations in §3 — correction 1 (Gate 0b read
POSITIONALLY; lenient operative, strict counts reported) and correction 2 (Gate 0c bar = 0.98 × the binary-marker ceiling = 0.854) —
are **CONFIRMED by the owner**. The Gate 0 PASS is no longer provisional. Corrections 3–7 stand as written (author calls; none gates
a verdict) and were not separately confirmed. `config/tp77_frozen.json` keeps its two "owner to confirm" note strings unchanged on
purpose: its sha256 is pinned by the TP-78 freeze (`tools/ladder.py --freeze-check`, `fz["tp77"]["constants_sha256"]`), so the
confirmation is recorded here, in the FINDINGS.md index row and in `docs/REAL_LABEL_ARC_2026-11_G29.md` §2/§11.

**Dated note — 2026-12-07 (before publication): an erratum and two plain statements.** (1) The T2 line's "M = 0.0614" does not
follow from its own rule: M = max(0.05, 1.96·SE_HM(0.5; 297, 1,260)) = 0.05, and N_min 864 reproduces at M = 0.05; the HALT
verdict is unchanged (found by F111's tests). (2) Said plainly: under the pack's literal text, Gate 0b (strict) and Gate 0c
(0.95) both read FAIL; the two re-derivations described above, written after Gate 0's own readings and before any floor was
read, turned Gate 0 into a PASS, and the owner confirmed them (the note above). (3) "Zero-parameter" in this record means no
learned representation and no neural network: the floors here are rules and hashed character or word n-gram TF-IDF bags (the
idf fitted per fold), read by a logistic regression whose weights are fitted per fold.
