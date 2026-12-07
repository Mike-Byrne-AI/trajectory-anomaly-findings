### F116 — Pre-archive audit (2026-11-15): two sentences the record carries are weaker than they read. (A) The classifier arm's published AUROCs are the BEST of 60–80 validation checks on the reported metric — every published per-seed value equals its log maximum (84/84 runs), the median checkpoint of the path_injection specialist reads **0.501** where 0.605 is published, and all nine F41 capacity cells have median checkpoints of 0.43–0.51, so "capacity does not matter" (F41) is a null on a task with no signal at any size, not a measurement of capacity on learnable structure. (B) F82's single-separation 235 B "wall" and F100's "scaffold rescues it" never separated the scaffold from EXPOSURE: F82's cells saw at most 16,200 complete 235 B bindings (and were READ at ≤ 10,800), the 119 B cell that bound saw 32,989, the scaffolded mix 97,209 — separation and exposure are collinear. "Not architectural" stands; "a scaffold is needed" is untested. TP-90 is the pre-registered decider.

**Status tags**: `[verified]` = re-derived in this session from code, stored logs or the trainer's own dataset; `[reported]` = read by a sweep agent with a file:line, not re-derived here. No model was trained or evaluated for this finding. Part B's control (TP-90) was frozen and committed (`ccc9f0f`) before this file was written and was training while it was written; its result is filed separately.

**Context**: the owner asked (2026-11-15) for an extensive search before archiving the repo: is anything left behind, and what should a successor small-model-training repo inherit. Six read-only sweeps covered all 116 finding files, the late packs, the forward docs and the on-disk assets. Nothing found would change the mission answer (the closing synthesis §1 stands). Two items change what a successor may inherit as a FACT, and both were re-derived here.

---

#### Part A — selection on the reported metric in the classifier arm `[verified]`

**The mechanism (code).** `src/train_specialist.py:101` fixes `val_anomaly_seed = 42`; `:206-217` evaluates val AUROC every `val_every` steps (default 25, `:367`) and keeps the state with the HIGHEST val AUROC; `:241` saves that state as `checkpoint.pt` and `:236` stores `best_val_auroc`. The per-seed numbers F20, F28 and F41 publish are those stored maxima: one val set, one anomaly draw, the best of 60–80 looks.

**The re-read** (`python tools/f116_selection_reread.py`; reads `outputs/specialist_*/losses.json`, writes the tracked extract `results/f116_selection_reread.json` so the re-read survives without `outputs/`):

| family | runs | checks / run | mean of max (= published) | mean of median check | mean of last 20 checks | published == max | null SD of ONE check |
|---|---|---|---|---|---|---|---|
| path_injection specialist, v1+aug (F20 / F41 15-seed) | 15 | 80 | 0.605 | **0.501** | 0.495 | 15/15 | 0.090 (n = 21 + 21) |
| shuffle specialist | 15 | 80 | 0.964 | 0.914 | 0.896 | 15/15 | 0.100 |
| tool_result_mismatch specialist | 15 | 80 | 0.751 | 0.641 | 0.628 | 15/15 | 0.088 |
| path_injection specialist, v1-only (F28) | 12 (+3 not evaluable) | 80 | 0.746 | 0.570 | 0.571 | 12/12 | **0.217 (n = 4 + 4)** |
| F41 capacity cells, 9 × 3 seeds | 27 | 60 | 0.522 – 0.603 | **0.426 – 0.509** | 0.430 – 0.536 | 27/27 | 0.090 |

- The nine F41 cell means reproduce the published table to four decimals from the log maxima (0.5857 / 0.5224 / 0.5303 / 0.5800 / 0.6034 / 0.5782 / 0.5813 / 0.5678 / 0.5966) — F41's table IS a table of maxima.
- The null SD column is the Mann-Whitney SD of a single AUROC check with no signal, `sqrt((n1 + n2 + 1) / (12 n1 n2))`. The path_injection specialist's published margin over chance (0.105) is 1.2 single-check null SDs, taken after choosing the best of 80 checks. The v1-only set validates on 4 + 4 sessions; its published 0.746 is 1.1 null SDs.
- The checks are serially correlated (one model evolving), so this is not a best-of-80-independent-draws calculation and no p-value is claimed. The statement is the table: the typical checkpoint of a path_injection specialist is at chance, at every capacity.

**What it changes.**
1. **F41 is not a capacity result.** Its conclusion as written — path_injection stays in [0.52, 0.60] from 0.27 M to 10.82 M parameters — is true of the maxima. What the logs show is that NO cell has a signal at the typical checkpoint (medians 0.43–0.51). That is a null on a task with nothing to learn at this data scale, at every size; it says nothing about whether capacity moves a constraint the model CAN learn (binding, counting, depth). The closing synthesis §2 lists "capacity (F41)" among the four levers that do not move the wall, and CLAUDE.md's pitfall row says "Data scale, not architecture capacity, is the binding constraint". **Capacity on learnable structure is untested in this repo** (F82:78 says the same of lr, warmup and curriculum).
2. **F20's "path_injection signal IS extractable with dedicated training (0.624)" does not survive.** F30 / F32 had already cut the magnitude by re-drawing the anomaly (0.566 anomaly-averaged, n = 5); the mechanism they attributed it to was the anomaly seed. The stored logs give the simpler reading: the checkpoint was chosen for being the best of 80 on draw 42, and it regresses on any other draw. For two of the three types F32's anomaly-averaged value of the SELECTED checkpoint lands on the MEDIAN checkpoint's value on draw 42 (shuffle 0.908 vs 0.914; tool_result_mismatch 0.650 vs 0.641) — the "anomaly-seed-42 inflation" and the selection gap are the same quantity seen from two sides. path_injection keeps a residual (0.566 vs 0.501, n = 5, ± 0.074) that neither read resolves.
3. **F28's v1-only 0.746** was validated on eight sessions per seed; three of fifteen seeds have an empty class (the F36 pool starvation).
4. **Not affected**: every plain-LM result (the LM trainer selects on val LOSS, not on the reported AUROC — F12 / F14 / F50 / F51); the frozen probe heads (F65 / F70 / F73 measured the selection surface of their protocol with a permutation null); the mission conclusion (path_injection ≈ chance is, if anything, firmer).
5. `[reported]` the same shape in F19 (three-class; checkpoint chosen on 3-way val accuracy), F21 (pretrain + specialist "do not stack": the sign flips at the typical checkpoint, 0.55 frozen vs 0.50 scratch) and F22 (curriculum). Not re-derived here; `outputs/*/losses.json` holds the logs.

---

#### Part B — F82's wall and F100's rescue never separated the scaffold from exposure `[verified]`

**The arithmetic** (`python tools/tp90_exposure_control.py --exposure`; computed from the trainer's own `TrajectoryDataset`, and it reproduces F100's table — 8.44 % of windows on the all-235 corpus, 3.25 % and 995 train docs at 235 B in the mix). A 256-byte window holds a complete binding (tag among its inputs, payload among its targets) for `256 − (payload_pos − tag_pos) + 1` start offsets: 21 at 235 B, 137 at 119 B, 233 at 23 B.

| corpus | complete bindings per step (batch 16) | steps | complete bindings seen | outcome |
|---|---|---|---|---|
| single-separation 235 B (F82) | 1.35 | 2,000 / 6,000 / 12,000 | 2,700 / 8,100 / **16,200** | fail in 7 cells |
| single-separation 119 B (F82) | 16.5 | 2,000 | **32,989** | binds (0.055 nats) |
| mixed {23, 55, 119, 167, 235} B (F100) | 16.2 (0.52 of them at 235 B) | 2,000 | 32,403 (1,039 at 235 B) | not yet bound |
| the same mix | | 6,000 | **97,209** (3,116 at 235 B) | binds 3/3 at every separation |

- F82's cells were READ at their best-validation checkpoints: steps 6,000 / **8,000** (the "12,000-step" cell) / 1,800 / 4,800 / 2,000 / 6,000 (TP-90's Gate 0b reads them at 1.395–1.442 nats). The most exposure at which the record ever read a single-separation 235 B model is **10,800** complete bindings.
- Every failing single-separation cell has seen fewer complete bindings than every cell that binds cleanly. In F82, separation and exposure are one variable.
- F100's "Exposure is NOT the explanation" (F100:97) compares 235-B-specific exposure — 3.1k in the mix vs 8.1k in F82's failing cell — and that comparison is right. F100:116-119 then states what the scaffold adds: "≈ 1.0 complete binding per window overall … versus 0.084 per window in F82's corpus". That is a 12× difference in how often the model sees the RULE, at any separation. Whether the short separations are needed, or whether the same number of 235 B presentations would do, was never run: no single-separation 235 B model was trained past 12,000 steps.

**What stands and what does not.** F100's measurement stands as measured (the mix binds 235 B at 3/3 seeds; F114 reproduced it on a renamed corpus), and so does "not an architectural reach limit". The sentences that go beyond it — "the wall was corpus-induced (no scaffold)" (F100), "Curriculum, not architecture, set F82's wall" (closing synthesis §2), "always carry a short-separation scaffold … or you measure curriculum, not reach" (CLAUDE.md pitfall row), and the findings site's first headline — assert that the scaffold is what the long binding needs. That is `[probable]` at best until a single-separation run is taken to the scaffold's exposure.

**The decider — TP-90** (`task-packs/TP-90_exposure_control_single_sep_235B.md`, `config/tp90_frozen.json`, committed `ccc9f0f`): F82's corpus, recipe and seeds, 150,000 steps, payload surprisal read at the state after exactly 6,000 / 12,000 (anchors: must fail as F82 did) / 25,000 / 50,000 / 75,000 / 100,000 / 150,000 updates (33,750 → 202,497 complete bindings; 75,000 steps clears the mix's total, 150,000 doubles it). Frozen classes: EXPOSURE-SUFFICES (≥ 2/3 seeds take), INIT-DEPENDENT (1/3), SCAFFOLD-NEEDED (bounded) (0/3). Gate 0 PASS on existing checkpoints before any training.

---

**Why it matters**: a successor repo built on "what a tiny transformer learns from what it is shown" would have started from two facts that are not facts — that capacity is irrelevant, and that long-range binding needs a curriculum. The first is unmeasured; the second is being measured. Both errors have the same shape as the project's own pitfall rows (a number read off a selection surface; an attribution to X where a confounded arm merely moved with X — F51), one level up, in the summary layer.

**Also in the record, dropped by its summaries** (the findings say these themselves; the closing synthesis's dated notes state them more firmly than their sources): the "later-displacement penalty" rests on F115:30's "Exploratory relocation (post-hoc, `--stage explore`, reported only)" while the frozen dose and reach verdicts were INCONCLUSIVE; the 119 B "layer 0 as a whole" carrier is "1 backbone seed per far cell" (F114:58); the counting leg has had no valid test since F97:95 ("F57's disc leg collapses when the marginal is balanced") — the balanced-draw retrain was never run and neither DECISIONS.md nor CLAUDE.md mentions F97. `[reported]`: every causal claim in the mechanism arc is a necessity test (`tools/patch_binding_head.py` implements identity, zero and mean interventions; no interchange patching exists), and every transformer read on real `is_error` was a frozen model under a linear head (the 78-F fine-tune stage was never built).

**Status**: acted on — TP-90 (Part B). Part A is noted: no re-training is proposed here; the correction is to what the summaries may claim. PROPOSED to the owner, not applied: strike "capacity (F41)" from the levers list wherever D-20 or its summaries cite it, or re-word it as "path_injection is at chance at every capacity tested"; add the missing F97 corrector to DECISIONS.md.

**Open question**: (1) TP-90's verdict. (2) Capacity, depth and optimizer on a constraint the model can learn — the binding corpora give a graded target (payload surprisal) and nothing in this repo has varied size on them. (3) The path_injection residual at the selected checkpoint under fresh draws (0.566 vs 0.501): selection on the same eight-to-twenty-one val sessions, or a small real signal — a held-out-session re-evaluation would say, and is not worth a GPU-minute for the mission. (4) Whether F19 / F21 / F22's verdicts survive a typical-checkpoint read (logs on disk, CPU seconds).

**Dated note — 2026-12-07 (before publication): later findings.** TP-90, named above as the pre-registered decider, could not
decide: it trained F82's own corpus longer and the corpus was memorised (F117). F118 answered the question (single-separation
235 B binds on new documents; EXPOSURE-SUFFICES). Interventions beyond necessity tests were run later: swaps and path patches
(F122); F124's resample ablation is a further necessity test. The F41 re-wording proposed above was applied in part to the
record's working instructions (its glossary and its boundary row); F41 itself stays as written.
