### F2 — Top-K dominated by content novelty, NOT trajectory structure

This is the most important finding from run_001, and the one most worth
acting on.

All 20 of the most-surprising token positions clustered on rare *content*,
not on trajectory boundaries:

- syn_020: `N`, `O`, `S` inside `JSONDecodeError`, `JSON`, `JSONP`
- syn_019: `Y`, `M`, `D` inside `YYYY-MM-DD`
- syn_013: `*`, `(`, `,` inside math expressions (`** 2`, function calls)
- syn_017: `g` inside `logging`, `A` inside `FastAPI`

**Zero of the top-20 were at `[user]→[claude]` or `[tool_use:...]` transitions.**

In other words, the model's surprisal function is mostly behaving as a
"rare-bytes detector," not a "weird-trajectory detector." It finds it hard
to predict the specific character sequence of identifiers like
`JSONDecodeError`, because each character of an identifier is locally
uncommon, but it does NOT find it surprising when a tool_use block follows
an unrelated tool_result.

This explains why `shuffle` AUROC was a non-trivial 0.69 on val: shuffling
adjacent tool blocks does shift LOCAL byte adjacencies (the bytes
immediately after a `tool_use:str_replace` line are now those of an
unrelated `tool_result:view`, which is novel to the model). That novelty
shows up in surprisal even without any trajectory understanding.

**Status**: **[verified]** as of 2026-05-26 by user — promoted from
`[probable]` after F27 supplied the fourth independent confirmation of
revision-4's data-composition framing. Body PRESERVED for historical
record per append-only convention but the framing it embodies is
FALSIFIED. F2's serial revisions:
  v1 (original, "architecture can't represent"): falsified by F20
  v2 ("only with dedicated single-task training"): falsified by F23
  v3 ("dedicated training OR format scaffolding"): falsified by F24
  **v4 (data-composition framing — F24/F25/F26/F27): the verified
  framing as of 2026-05-26.**

The binding constraint on path_injection at this scale is NOT model
capacity or objective shape; it is **training-data scale**. Adding ANY
augmentation suppresses path_injection roughly proportional to the
number of added sessions, regardless of which augmentation strategy is
used. v1-only (25 sessions) gives path_inj 0.680 ± 0.109; v1+all_aug
(118 sessions) gives 0.521 ± 0.043; intermediate session counts give
intermediate AUROCs in a monotonic dose-response curve (F27). The
mechanism (best inference): more clean training sessions diffuses the
discriminator's per-session memorization, suppressing
path_injection's anomaly-specific channel since path_injection alone
preserves character distributions. Shuffle (byte-adjacency disruption)
and tool_result_mismatch (foreign body content) are NOT scale-
sensitive — confirming the data-scale mechanism is anomaly-specific.

Verification chain (four independent confirmations, threshold met):
F24 (v1-only baseline), F25 (matched-hyperparam reproduction of
F11/F12 floor), F26 (partial-removal intermediate), F27 (single-strategy
decomposition + dose-response curve).

**Original framing (now falsified):** "The architecture at this scale cannot
extract trajectory coherence signal needed for path_injection." Supported by
28 seeds × 6 conditions in F11/F12/F13/F14/F18, all in [0.483, 0.638]. F2
was promoted to `[verified]` 2026-05-24.

**Revised framing (supported by F11–F20 evidence):** "Path_injection signal
is extractable by this architecture at this scale, but ONLY when training is
focused exclusively on the path_injection task. Mixed-objective training
(binary F11, 3-class F19) and pretrain+probe (F-N-A, F-N-B, F-N-C) all
converge to feature sets dominated by the easier shuffle/TR_mismatch
anomalies; path_injection features fail to develop in those settings. With
single-task training pressure (F20 specialists), the architecture surfaces
meaningful path_injection signal (mean ~0.62 across 5 seeds) at a clear
ceiling well below the easy anomalies (~0.95)."

**Why probable, not verified:** F20 is one experiment with n=5 demonstrating
the revised claim. The new framing is well-supported but new; promotion to
`[verified]` should wait for independent confirmation (e.g., specialist +
real-text pretrain stacking, ensemble of specialists, larger architecture
showing the ceiling moves). The original promotion to `[verified]` was
overconfident — 28 seeds across 6 conditions weren't enough when none of
the 6 conditions had tested dedicated-objective training. Lesson recorded.

**Why it matters**: if this is left unaddressed and we scale to real data,
the "anomaly detector" will surface every novel identifier in your codebase
— not weird agent behavior. That's a glass-castle failure mode worth
disambiguating before investing more training data.

**Dated note — 2026-12-07 (before publication): which parts of this file stand.** The status block below the opening
observation is the file's latest state; the paragraph headed "Why probable, not verified" further down was written at an
earlier revision and is kept as written. The v4 framing the status block calls verified, that training-data scale suppresses
path_injection, was refuted by F83: at matched record count the arm with 25 distinct templates (byte-identical duplicates)
detects path_injection at 0.965 and the arm with 118 distinct augmented templates at 0.600, so template variation, not record
count, is the variable (the 0.965 is inflated by validation leakage, and F83, itself `[probable]`, says its refutation holds
despite that). The classifier AUROCs that revised this file (F20 to F27) come from checkpoints kept for their best validation
AUROC; F116 re-read the specialists' logs (the median checkpoint reads 0.501 where 0.605 is published), not the
discriminators'. Of the results behind the original framing, the plain LMs (F12, F14) select on validation loss and are not
affected; F11 (a discriminator) and F18 (a fine-tuned classifier head) were also kept for their best validation AUROC, and F13
trained no model. The observation this file opened with, that the highest-surprisal bytes sit on rare content rather than on
trajectory boundaries, is not revised by F83 or F116.
