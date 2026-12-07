### F105 — No pretrained LM (0.6–1.5 B) clears the focal-line content floor on real `is_error`; the null survives a read-site × layer re-read → TP-78 closes on Branch Z by the ceiling check

**Verdict line**: **Branch Z, established by the CEILING CHECK, not by the ladder.** Three frozen pretrained LMs, read through a
linear head under TP-78's nested grouped protocol, do not clear FLOOR_L, the labeled call's own line under char TF-IDF (0.805
denial-free; bar 0.855). They land at or below the rule floor R0@c (0.761). The owner then trimmed 78-C/D under A6
(2026-11-10), so **no tiny-backbone rung was trained.** P1–P6 are UNTESTED and P7 is supported only by proxy. There is no knee,
so "the knee is / is not a within-session win" and "the knee does / does not clear the combined floor" both read: *no knee
exists; no cell is within-session confirmed (best 0.694 vs the 0.804 floor) and none clears the combined floor (0.816)*.
Verdict cap `[probable]`: one owner, one month of logs, one harness family (G-29 §5).

**Observation**:

(1) **78-E, pre-registered** (commit 803b467, run 2026-11-10). The feature is the final hidden state at the last of 1,024 model
tokens of the R3 byte tail, which ends at the focal call's closing `}`. The head is the nested R0 floor's own kernel: train on
fold f+1, score fold f. Values are denial-free AUROC on L (44,969 rows, 4,406 positives):

| model | params | denial-free (per-fold SD) | paired vs char₁ [95 % CI] | within-session pos-w (floor 0.804) | Gate 2 (a) / (b) | class |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | 596 M | 0.692 (0.051) | −0.113 [−0.144, −0.085] | 0.690 | PASS / 0.498 | ≤ R0@c |
| Llama-3.2-1B | 1,236 M | 0.696 (0.026) | −0.109 [−0.125, −0.092] | 0.694 | PASS / 0.493 | ≤ R0@c |
| Qwen2.5-1.5B-Instruct | 1,544 M | 0.633 (0.076) | −0.172 [−0.202, −0.141] | 0.661 | PASS / 0.497 | ≤ R0@c |

Comparators, denial-free: R0@4096B 0.761 (the window covering the median 3.4–3.6 kB reach), tool-only 0.689, combined (β) 0.816,
nested char₁ 0.786. Holm over the 3 measured family members gives p < 0.002 for each, all in the NEGATIVE direction. The 30
trimmed members carry no p-value. Because a WORKS needs a positive paired difference above the bar, no correction can create one.
Every model is a plain LM, so the F101 guard does not apply.

(2) **The pre-registered head was not converged; fixing it does not change the verdict** (exploratory, post-hoc;
`task-packs/TP-78_vetting_scripts/e_explore_head_{gd,lbfgs}.py`).
- The fixed-step kernel (800 iterations, lr 0.5) has an erratic L2 response on 1–2k-dim features (Qwen3 0.641 / 0.731 / 0.628 at
  l2 = 1e-3 / 1e-2 / 0.3), and its in-sample fit stalls at 0.77 on a fold where L-BFGS reaches 0.94.
- A converged L2 logistic peaks at l2 = 0.1: **Qwen3 0.760 / Llama 0.746 / Qwen2.5 0.751**. That is AT R0@4096B and still
  0.045–0.06 below char₁. The l2 was picked on the eval folds, so these values are optimistic.
- The three models agree to within 0.014.

(3) **78-E-X: the read-site × layer re-read** (exploratory; protocol pre-registered in commit d423a35 before any feature was
computed). Qwen3 on the identical input: the `last@28` features are bit-identical to 78-E's. The head is converged, with l2 chosen
INSIDE the head fold. The anchor reproduces 0.7601 exactly, and the control gives 0.493.
- `last` gives 0.760–0.762 at every depth (layers 7 / 14 / 21 / 28).
- `focal_mean`, the mean over the focal call's own line, falls from 0.755 at L7 to 0.728 at L28.
- `tail_mean` gives 0.620–0.641, below tool-only.
- All 12 cells sit below char₁ with the paired CI excluding 0 on the negative side, which is frozen **decision A**.

(4) **Strata** (`tools/tp78_table.py`, F6 rule). No model reaches 0.805 in any stratum with at least 10 positives. The maximum is
0.766: Llama, plugin-origin turns, 46 positives. harness_test reads above real_work for every model (0.748 vs 0.688 for Qwen3);
prefix length and chronology are flat. char₁'s per-stratum values were not recomputed, so this is not a paired per-stratum
comparison.

**Context**: TP-78 (goldprint G-29's ladder) on the real-labeled corpus TP-77 froze. The rows are L = all 4,406 main-thread T1
`is_error` positives plus up to 10 within-session negatives each. The folds are TP-77's session-grouped five, inherited, never
re-fit (CLAUDE.md pitfall row). FLOOR_L and every comparator are F104's.
- **Models:** local HF cache only, never a download; bf16 compute, float32 features; equal-length batches, no padding.
- **Runs:** 78-E ran detached and offline (Task Scheduler, `src/run_ledger.py`) 00:05→03:25Z with no interruption; 78-E-X ran
  04:48→05:59Z.
- **Outputs:** gitignored under `data/tp78/pretrained*/`. `data/tp78/table.json` is written by `python tools/tp78_table.py`.
- **Verifier:** `python tools/verify_finding.py F105` → SUPPORTS on all 6 legs. It reads the owner-local JSONs.

**Why it matters**:
- **The detector arm closes on Branch Z (G-29 §3).** On real prospective `is_error`, the strongest detector in reach is
  zero-parameter: a char n-gram bag of the call's own line (F104), not the trajectory. A 0.6–1.5 B pretrained LM's linear readout
  does no better than the parsed-event rules at the same reach, at any of 12 sites × layers. The tiny-model ladder was priced at
  11.4 GPU-h; the ceiling check that pre-empted it cost about 4.5 h of wall-clock, collection and CPU reads included.
- **It is NOT Branch N.** G-29's literal N clause, "the ceiling reference fails to beat TF-IDF and no rung does", matches on its
  face. But N's stated meaning is "the label is noise", and F103's Gate 1 contradicts that: the label is prefix-predictable, by
  the floor. The pack's operative rule (no WORKS cell → Z) decides.
- **Three instrument lessons, each now a CLAUDE.md rule or code:**
  - *An un-converged head reads as a feature null.* The fixed-step kernel cost 0.05–0.12 AUROC on dense ≥ 1k-dim features; it is
    still exact on R0's 66 dims.
  - *Tail means dilute below the tool marginal.* This is the F49 / F59 / F104 shape on a pretrained LM.
  - *A dense pool of the call underperforms a sparse char bag of the same call* (0.755 vs 0.805). The label's content signal is
    lexical — which command, path or rule — and the dense pool compresses that away (`[probable]`, mechanism not tested).
- **Same move as the earlier re-reads, different outcome.** Re-reading at the right site and layer is the F46→F59 / F43→F49 /
  F30→F32 / F77→F78 move. Unlike those four, this re-read did NOT flip the null. It is recorded as a re-read that held, not
  counted as another flip; the "re-read before filing a null" rule stands as a rule.

**Predictions (frozen at 78-A, `config/tp78_frozen.json`)**:
- P1–P6: **UNTESTED**, because 78-C/D were trimmed. P2 (R2 ≈ R0@256ev) and P5 (R3@256 ≈ char₁) remain the live predictions if
  the ladder is ever run.
- P7 (no R3 d192 cell clears FLOOR_L + margin): **SUPPORTED BY PROXY**. The best pretrained reference is 0.696 against
  0.805 / 0.855.

**Status**: acted on. TP-78 is closed (78-C/D trimmed under A6; 78-F not run) and moved to `task-packs/done/`. G-29 is closed on
its primary target (T1). The 78-C/D machinery stays in the repo, tested and FROZEN: `--stage backbones`, the recipe, the unattended
runner. Also landed in code: `src/tp77_logistic.fit_logistic_lbfgs` and the `tools/lm_features` 78-E-X readers.

**Open question**:
1. **Does an in-distribution tiny backbone differ from the out-of-distribution pretrained ceiling?** That is P2 and P5. F80 says
   in-distribution training desaturates content without revealing trajectory structure. Branch Z predicts no, but the question
   is unmeasured.
2. **Fine-tuning:** an end-to-end fine-tuned head (78-F, the secondary arm) was never run. A frozen linear read is not the
   ceiling of what a pretrained LM can learn from 9k labeled rows.
3. **Replication:** T2 (Codex `turn_aborted`) HALTED at Gate 0a (F103), and T3 (CodeTraceBench) was not run. The verdict is
   single-target, single-owner. G-2 / TP-70 (a second population) stays blocked on data.
4. **Larger frozen models:** the 4,096-token slice-P pass was not triggered, and no model above 1.5 B was in the local cache.
5. **The judge subsample:** G-29 §4's optional frontier-judge ceiling reference on a labeled subsample was not run. It needs API
   approval, and its circularity interlock is described in the goldprint.

**Dated note — 2026-12-07 (before publication): later findings.** (1) The margin here is partly protocol: with a converged
head trained on the same four folds as char₁, the frozen LMs sit between the rules and the char bag, 0.023 to 0.031 below
char₁, not 0.045 (F106). (2) P2 and P5 were measured: both came in below prediction, REFUTED-DOWN at 3 of 3 seeds (F107). (3)
The logs span about fourteen weeks (labels from 2026-08-01 to 2026-11-07), not one month. (4) "No pretrained LM" in the title
means the three frozen LMs read here (0.6 to 1.5 B) through a linear head; none was fine-tuned.
