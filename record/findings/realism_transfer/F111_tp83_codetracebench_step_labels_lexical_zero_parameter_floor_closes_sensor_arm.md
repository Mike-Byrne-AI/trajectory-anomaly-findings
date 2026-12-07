### F111 — TP-83 / G-8 / active-plan item 1: CodeTraceBench's human step-level failure labels (`incorrect` ∪ `unuseful`) on four foreign agent scaffolds are PREFIX-PREDICTABLE at zero parameters and **LEXICAL** — the labeled step's OWN action text is the strongest floor (char TF-IDF **0.774** task-grouped out-of-fold AUROC [0.740, 0.806]; word 0.769), the parsed-step rules read 0.753 with their history features adding nothing (R0 over the focal step alone = R0 over the whole prefix to 1e-4), six-step bags DILUTE (0.733–0.735), the step's own observation adds nothing (0.768), position alone 0.681; within-trajectory 0.75–0.79 (n = 346), so the signal is step-level, not trajectory base rate; Gate 1 PASS, locality LEXICAL, POSITIONAL flag off → the frozen stop rule **CLOSES the sensor arm** (plan item 2 stays gated for good). Strongly heterogeneous: SWE-bench / GPT-5 0.91, TerminalBench 0.65, Terminus2 0.61; a permuted-grouping twin inflates the content floors by +0.08 (task memorisation), vindicating task-grouped folds.

**Arm**: `findings/realism_transfer/` (the mission's external-label leg; G-8 → TP-74 (retired) → G-29's T3 clause → the 2026-11-11 preflight
→ TP-83). **CPU only; no LM read, no training, no GPU, no API.** Public MIT data (HF `NJU-LINK/CodeTraceBench`, verified split; manifest
sha256 `ae5926b4…9505`, 992 artifacts 0.144 GiB; `data/codetracebench/_intake/intake_manifest.json`). Pre-registration: the pack's rules;
`config/tp83_frozen.json` (status FROZEN, commit 5e64a4b) with Gate 0a–0d, the realised census, the vocabularies and the sha256 of the
adapter, the floors tool, the manifest, the intake manifest, the alignment file and the rows — committed before any floor number.
Instruments: `tools/ctb_adapter.py`, `tools/ctb_floors.py` (reusing `tools/tp77_floors.py`, `src/tfidf.py`, `src/grouped_folds.py`,
`src/metrics.py`, `src/tp77_logistic.py` unchanged); results under `data/codetracebench/tp83/` (gitignored; this file quotes counts and
AUROCs only). Append-only: F99, F103–F109 are not edited.

> **Verdict (frozen rule, `tools/ctb_floors.py --verdict`; `[probable]`).** FLOOR = **0.7743** (char₁, the labeled step's own action text),
> cluster-bootstrap 95 % [0.740, 0.806] over 558 task groups, Wilson [0.754, 0.794], Holm-surviving (p < 1/1000 for all three primaries);
> FLOOR − 0.5 = 0.274 ≫ M = 0.05 → **Gate 1 PASS**. Locality: the focal-text floors (0.774 / 0.769) are the maximum, the six-step floors
> (R0@6 0.745, char₆ 0.735, word₆ 0.733) and the full-prefix rules (0.753) sit BELOW them → **LEXICAL**; position-only 0.681 < FLOOR − M →
> POSITIONAL flag off. **Stop rule → "label is LEXICAL: the sensor arm stays CLOSED; item 2 not unlocked."**

---

#### 1. Construction (frozen before any floor number)

- **Steps and alignment.** A step is one executed command (action + observation, indexed 1..N — the paper's Appendix D). The adapter's four
  scaffold rules were fixed by exact alignment of the parsed count with the manifest's `step_count` over all 992 artifacts before any label
  was read: mini-SWE-agent = assistant messages carrying a ```bash block (**133 / 150**; 14 Claude trajectories have only `sessions/agent.log`,
  whose fence counts do not align, 3 mismatched); SWE-agent = trajectory entries (**106 / 108**); OpenHands = (i) SWE-bench artifacts:
  tool calls with a `tool` response over the union of all per-call logs (256 of 313), (ii) TerminalBench artifacts: event-stream
  observations carrying an int `cause` (178 of 199; CodeTracer's seed rule keeps only `run`/`run_ipython` — alignment chose the wider set) —
  **434 / 520** (78 SWE-bench artifacts hold fewer call files than steps; 8 rows have no artifact); Terminus2 = every command object of an
  episode's response JSON, in episode and list order (**180 / 222**; `task_complete`-based variants 125 / 168 / 113, `commands.txt` = steps +
  7 harness lines). **853 / 1,000 trajectories aligned** (14.7 % excluded, counted by reason). Exact count equality is necessary, not
  sufficient, for index agreement with the human labels — the per-scaffold table below is the check.
- **Frame and cuts.** Trajectories are rendered as `<<TASK>>` … `<<STEP k>>` / `<<ACTION kind=K>>` / `<<OBSERVATION>>` — a never-trained tag
  alphabet (F99 open item 3) — with per-step byte spans. The PROSPECTIVE cut is the end of the step's action text (its observation is never
  in the prefix); the RETROSPECTIVE cut (action + own observation) is reported only through `char1obs`. Terminus2 batches attach their
  terminal output to the batch's last command.
- **Rows and label.** 39,145 steps; label = step_id ∈ `incorrect_step_ids` ∪ `unuseful_step_ids` → **1,628 positives (1,429 incorrect +
  199 unuseful)**, 37,517 negatives, 4.2 %; 346 trajectories hold both classes; the largest trajectory holds 2.9 % of positives.
- **Gate 0.** 0a: N_pos 1,628 ≥ N_min **520** (M = 0.05; SE_HM(0.5) 0.0129); per scaffold only OpenHands clears N_min alone (545 / 16,753
  → 529), so per-scaffold reads are descriptive — PASS with that scope. 0b positional: 0 of 39,145 rows with an observation or a later step
  before the cut; the literals `incorrect_step_ids` / `unuseful_step_ids` / `<<PLANTED>>` absent from every rendered text — PASS. 0c planted
  control: `<<PLANTED>>` appended to every positive's action, read through the real pipeline (char₁ store, task folds, L-BFGS logistic) →
  **0.9995 ≥ 0.98** — PASS. 0d: hashes recorded; freeze commit 5e64a4b.
- **Folds and fit.** 5 folds grouped by **task** (558 tasks; 253 carry 2–6 trajectories from different models / scaffolds — re-derivation 3),
  seed 0, fold positives 272 / 379 / 322 / 308 / 347, no group straddles; trajectory-grouped and permuted-grouping twins beside. R0 =
  standardised logistic (800-step kernel, 30 dims); R1 = hashed TF-IDF 2^18, word (1,2) / char (3,4), idf on train rows, L-BFGS logistic
  l2 1e-4 (TP-77's constants). Floors ≈ 26 min CPU after a 2.5 min feature pass.

#### 2. The floors

| floor (prefix-only unless marked) | pooled AUROC (task-grouped OOF) | boot 95 % | within-trajectory (unw · pos-w, n 346) | per-fold SD | incorrect-only | unuseful-only |
|---|---|---|---|---|---|---|
| **char₁** — focal step's action text | **0.7743** | [0.740, 0.806] | 0.788 · 0.750 | 0.029 | 0.794 | 0.631 |
| word₁ | 0.7686 | [0.735, 0.800] | 0.782 · 0.751 | 0.031 | 0.785 | 0.652 |
| char₁ᵒᵇˢ — RETROSPECTIVE (action + own observation) | 0.7681 | [0.731, 0.804] | 0.788 · 0.754 | 0.031 | 0.787 | 0.630 |
| R0@all — rules over the whole prefix | 0.7525 | [0.720, 0.784] | 0.791 · 0.748 | 0.035 | 0.766 | 0.657 |
| R0@1 — the same rules, focal step only (history zeroed) | 0.7524 | [0.722, 0.782] | 0.792 · 0.752 | 0.030 | 0.767 | 0.648 |
| R0@6 — history over the last six steps | 0.7454 | [0.712, 0.778] | 0.790 · 0.748 | 0.041 | 0.760 | 0.643 |
| char₆ / word₆ — six-step bags (F103's setting) | 0.7348 / 0.7333 | [0.701, 0.769] / [0.702, 0.765] | 0.731 · 0.715 / 0.714 · 0.705 | 0.027 / 0.025 | 0.739 / 0.738 | 0.708 / 0.700 |
| kind-only (action kind + provenance) | 0.6846 | [0.656, 0.713] | 0.724 · 0.695 | 0.025 | 0.713 | 0.478 |
| position-only (log step index + provenance) | 0.6807 | [0.642, 0.713] | 0.727 · 0.697 | 0.022 | 0.681 | 0.680 |
| provenance-only (scaffold / model / bench) | 0.5918 | [0.539, 0.642] | 0.500 · 0.500 | 0.063 | 0.600 | 0.530 |

- **Twins.** Trajectory-grouped folds: char₁ 0.778, word₁ 0.780, R0 0.755 (+0.004 to +0.011). **Permuted grouping** (task ids shuffled, 523
  of 558 tasks straddle folds): char₁ **0.852**, word₁ 0.858, R0 0.772 — the content floors memorise task text across trajectories of the
  same task (+0.08), the rules barely (+0.02). The task-grouped numbers are the honest ones (the same shape as F103's +0.03 / +0.04 twin).
- **Single rules (pooled AUROC of the raw column).** observations-so-far 0.640, errors-so-far 0.637, prefix bytes 0.620, action bytes 0.610,
  kind = edit 0.595, step index 0.594, scaffold = mini-SWE-agent 0.576, errors-so-far fraction 0.576, kind = view 0.571 (inverse); the
  repeat features ≤ 0.55. Labels sit late and on long, editing steps — and none of this survives next to the action text: R0@1 = R0@all.
- **Holm** over the three primaries: all survive (bootstrap p = 0 at B = 1000).

#### 3. Strata (within-stratum AUROC; descriptive — only OpenHands clears N_min alone)

| stratum | n_pos / n_neg | char₁ | word₁ | R0@all | R0@6 | char₆ | position-only |
|---|---|---|---|---|---|---|---|
| OpenHands | 545 / 16,753 | 0.781 | 0.777 | 0.689 | 0.690 | 0.727 | 0.633 |
| SWE-agent (GPT-5 only) | 247 / 4,123 | **0.865** | 0.870 | 0.836 | 0.828 | 0.828 | 0.621 |
| mini-SWE-agent | 399 / 3,514 | 0.820 | 0.822 | 0.830 | 0.822 | 0.767 | 0.674 |
| Terminus2 | 437 / 13,127 | **0.610** | 0.587 | 0.656 | 0.632 | 0.603 | 0.606 |
| SWE-bench (= GPT-5) | 637 / 14,179 | **0.910** | 0.912 | 0.895 | 0.892 | 0.853 | 0.787 |
| TerminalBench | 991 / 23,338 | 0.646 | 0.631 | 0.651 | 0.643 | 0.636 | 0.612 |
| Claude Sonnet 4 / DeepSeek-V3.2 | 447 / 8,854 · 544 / 14,484 | 0.640 · 0.640 | 0.624 · 0.628 | 0.633 · 0.654 | 0.644 · 0.630 | 0.613 · 0.642 | 0.550 · 0.659 |
| solved True / False | 633 / 15,973 · 934 / 19,017 | 0.849 · 0.714 | 0.847 · 0.707 | 0.822 · 0.701 | 0.813 · 0.696 | 0.821 · 0.668 | 0.749 · 0.629 |
| difficulty easy / medium / hard | 228 · 734 · 666 | 0.869 · 0.740 · 0.764 | 0.864 · 0.734 · 0.758 | 0.814 · 0.717 · 0.757 | 0.816 · 0.702 · 0.756 | 0.806 · 0.723 · 0.703 | 0.708 · 0.687 · 0.643 |
| kind edit / shell | 543 / 5,353 · 793 / 18,010 | 0.703 · 0.716 | 0.704 · 0.705 | 0.671 · 0.618 | 0.666 · 0.609 | 0.684 · 0.679 | 0.644 · 0.644 |
| kind submit (102 / 184) · think (15 / 293) · view (60 / 6,738) · search (13 / 3,926) | | 0.569 · 0.675 · 0.620 · 0.732 | | 0.385 · 0.443 · 0.596 · 0.693 | | | |
| position quintile 0 → 4 (positives 99 → 605) | | 0.764 · 0.742 · 0.741 · 0.745 · 0.773 | | 0.754 · 0.706 · 0.678 · 0.699 · 0.735 | | | 0.665 · 0.556 · 0.577 · 0.601 · 0.668 |
| prefix < 10 kB / < 50 kB / < 200 kB / < 1 MB | 67 · 474 · 952 · 135 | 0.821 · 0.720 · 0.782 · 0.791 | | 0.811 · 0.708 · 0.744 · 0.721 | | | 0.755 · 0.624 · 0.674 · 0.447 |

#### 4. Reading

- **LEXICAL, the F104 shape on a human semantic label.** The strongest floor is the labeled step's own text; every floor that adds context
  reads LOWER: the six-step bags dilute the step line by 0.04 (F104's mechanism, F49/F59/F77's shape inside a floor), the rules' history
  features add exactly nothing (R0@1 0.7524 vs R0@all 0.7525 — the "last observation errored / errors so far / repeats" features carry no
  information the step's kind, length, position and provenance do not), and the step's own observation adds nothing either (0.768 vs 0.774;
  a bag model does not read the outcome). What a zero-parameter floor sees of "this step is incorrect or unuseful" is written in the
  action: the command, the edit, the path. `[verified numbers; reading probable]`
- **Step-level, not base rate.** Unlike `is_error` (F103: pooled 0.79 vs within-session 0.65), the within-trajectory read here is as strong
  as the pooled one (char₁ 0.788 unweighted / 0.750 positive-weighted over 346 trajectories; provenance alone is 0.50 within). Scaffold and
  model identity carry 0.59 pooled and nothing within.
- **Heterogeneity is the honest caveat.** SWE-bench (all GPT-5) labels are read at 0.91 and TerminalBench ones at 0.65; Terminus2 at
  0.61 is the weakest and is also the scaffold whose index agreement rests on count equality alone (its keystroke actions are short, which
  would also lower a text floor) — the alignment caveat the pack predicted; the per-scaffold rows are descriptive (N_min not met alone).
  `unuseful` steps (199, below any N_min) read 0.63–0.71 against all negatives — the closest thing here to a label the step text does not
  carry — against 0.79 for `incorrect`.
- **No surprisal or LM number was read, by design (re-derivation 1).** Any model read against this label would have to beat 0.774 from the
  step's own bytes on task-grouped folds, within trajectory; G-8's surprisal rule (TP-74) is not needed to close the question — the label's
  evidence is lexical and the project's three model reads on the real label (F105–F107) landed between the rules and the char bag.

#### 5. What moves

- **Active plan item 1 → item 2 CLOSED.** The stop rule fires LEXICAL: the sensor arm stays closed; P6 (≈ 8 GPU-h), 78-F fine-tuning and
  the tiny backbone's complementarity are not run, and the plan's §0 scope caveat ("no trajectory-level label ever reached Gate 0a") now
  reads: the one external semantic step label reachable at zero parameters is lexical, like the real `is_error`.
- **G-8 → done** (Branch-B analogue at zero parameters: content, not trajectory). TP-74 stays retired. Not a substitute for G-2 / TP-70 (no
  Claude Code scaffold here).
- **F99 open item 3** executed: the frame was never the training frame.
- **D-20**: untouched (no LM read). **F103 erratum candidate** (surfaced by `tests/test_ctb_floors.py`): F103's T2 line prints
  "M = 0.0614"; under its own rule M = max(0.05, 1.96·SE_HM(0.5; 297, 1,260)) = 0.05 and N_min 864 reproduces at M = 0.05 — the HALT verdict
  is unchanged.

**Status**: acted on — TP-83 executed in full on CPU (2026-11-12); G-8 → `goldprints/done/`. **Gate 0 PASS (0a with the per-scaffold scope,
0b, 0c 0.9995, 0d), Gate 1 PASS, locality LEXICAL, POSITIONAL off → CLOSED.** **[probable]**: four foreign scaffolds (not Claude Code),
one dataset, human labels of task-level judgment, 14.7 % of trajectories excluded, index agreement verified by count only (Terminus2 the
weak point), strata descriptive.

**Open questions**: (1) complete the 78 OpenHands SWE-bench and 40 Terminus2 misaligned trajectories from `swe_raw/` (≈ 1.7 GiB, owner
approval) — unlikely to change a 0.27 margin; (2) Terminus2 index agreement (a cast-based step split) — the only scaffold where a
misalignment could masquerade as weak signal; (3) a label the step text does not carry — `unuseful` is the candidate (0.63 vs 0.79) but
has 199 positives; (4) the within-trajectory positive-weighted 0.750 vs unweighted 0.788 gap (trajectories with many positives are harder).

**Citations**: G-8 (design), TP-74 (the retired surprisal arm; its 74-C locality stratification is this pack's locality classes),
F103 / F104 (the Gate-0 rules, the focal-line dilution lesson, N_min reproduction), F99 (frame caveat → the never-trained frame),
F105–F107 (why no model read was needed), F6 (strata rule), F46 / D-19 (same-locality discriminative floors), F49 / F59 / F77 (dilution),
D-20 (untouched), `docs/T3_CODETRACEBENCH_GATE0_PREFLIGHT_2026-11-11.md` (the census this reproduces on the aligned subset).

**Erratum, 2026-11-21 (found while packaging the floor as `tools/lexical_floor.py`; appended, the text above unchanged).** The
task counts in the verdict ("over 558 task groups"), the folds bullet ("558 tasks; 253 carry 2–6 trajectories") and the twins
bullet ("523 of 558 tasks straddle folds") are the manifest's: 558 tasks over its 1,000 trajectories, 253 of them with two to six.
The floors ran on the 853 aligned trajectories, which hold **523 tasks, 214 of them with two to six**; the folds, the cluster
bootstrap and the permuted control are over those 523, and the permuted control split all 523 (`data/codetracebench/tp83/floors.json`,
`perm_straddle` 523). No AUROC, interval or class changes: `tools/lexical_floor.py` on the rows `tools/ctb_rows.py` rebuilds (39,145
rows, 1,628 positives, byte for byte the frozen rows once line endings are set aside) prints char₁ 0.7743, 95 % interval 0.740 to 0.806, per fold 0.810 / 0.760 /
0.788 / 0.814 / 0.747, permuted control 0.8520. The rows hash frozen in `config/tp83_frozen.json` (`0b03c509…`) is of the CRLF bytes a
Windows checkout wrote; the same rows with LF line endings hash to `6077d402…`.

**Dated note — 2026-12-07 (before publication): two corrections.** (1) Not every model read on the real label landed between
the rules and the char bag: F107's event-token backbone landed below its rules floor (0.731 to 0.735 against R0@256ev 0.7625).
(2) "Zero-parameter" here means no learned representation and no neural network: the floors are rules and hashed n-gram TF-IDF
bags (the idf fitted per fold) read by a logistic regression whose weights are fitted per fold.
