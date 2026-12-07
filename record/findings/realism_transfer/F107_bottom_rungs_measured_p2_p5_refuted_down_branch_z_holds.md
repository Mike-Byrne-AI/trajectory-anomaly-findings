### F107 — The ladder's bottom rungs MEASURED: an in-distribution d192 @ 256 backbone (R2 events and R3 bytes, 3 seeds each, 30 units) reads real `is_error` BELOW both frozen predictions — P2 and P5 REFUTED-DOWN, the trained tiny LM lands where the frozen 0.6–1.5 B LMs landed, Branch Z holds at these rungs

**Verdict line**: **P2 REFUTED-DOWN, P5 REFUTED-DOWN (3/3 seeds each); P1 / P3 / P4 CONFIRMED; P7 HOLDS at these cells; P6 UNTESTED;
Branch Z at these rungs (no WORKS member among 13 measured).** Under the protocol TP-78 froze (`config/tp78_frozen.json`, sha
8d25a797…, not edited), the two cheapest cells of the G-29 ladder were trained on the real prefixes and read through the
pre-registered head: **R2 (event tokens, d192 @ 256) 0.731 / 0.735 / 0.732** denial-free AUROC against its band 0.7625 ± 0.02
(R0@256ev), and **R3 (bytes, d192 @ 256) 0.732 / 0.740 / 0.721** against 0.805 ± 0.02 (char₁). Every seed falls below its band.
The fair converged four-fold head (F106's comparator) lifts them to 0.749–0.752 and 0.755–0.763, still below both bands, every
paired CI against char₁ negative. The backbone's own surprisal readouts read 0.54–0.57 (P4). F105 is not edited; its A6 inference
for these two rungs is now a measurement, and it held. Verdict cap `[probable]`: one capacity, one context, three seeds, one
population (TP-82 §Filing).

**Observation**:

(1) **Training (82-C; P1 / P3).** 30 units = 2 cells × 5 folds × 3 seeds, detached (`tp78-backbones`, 00:03 → 02:14Z, 2 h 11 min
wall; R2 ≈ 1 min, R3 ≈ 7.5 min per unit). Every unit clears its fold's NLL bar, none is VOID:

| cell | best held-out val, per fold (seeds 1337 / 1338 / 1339) | bars | best_val_step |
|---|---|---|---|
| R2 d192 @256 ev (2,200 steps) | f0 2.234 / 2.242 / 2.248 · f1 2.327 / 2.323 / 2.333 · f2 2.290 / 2.295 / 2.300 · f3 2.298 / 2.293 / 2.305 · f4 2.321 / 2.319 / 2.320 | 2.624 / 2.520 / 2.473 / 2.502 / 2.524 nats/token | 1,400–1,800 |
| R3 d192 @256 B (15,150 steps) | f0 1.143 / 1.140 / 1.143 · f1 1.131 / 1.135 / 1.127 · f2 1.174 / 1.177 / 1.175 · f3 1.181 / 1.176 / 1.175 · f4 1.173 / 1.167 / 1.173 | 1.831 / 1.656 / 1.999 / 1.828 / 1.610 nats/byte | 14,800–15,150 |

R3's best step is the last or next-to-last check in 12 of 15 units (all 15 within the last three): under the frozen recipe (15,150 steps shared from the c = 1,024
reference, deviation 8) the 256-B curve is still descending — CAP-BOUND in TP-78's own term. Whether more steps would change the
READOUT is untested (open item 3).

(2) **Primary read (82-D; the frozen 78-D line).** Feature = `forward_hidden_at` at the last tail token (R3: the focal call's last
byte; R2: the focal symbol), head = `fit_logistic_dense` (l2 0, 800 iters, lr 0.5) trained on fold f+1 and scored on fold f with
backbone-f features, one value per seed; n = 44,969 rows of L, 834 session clusters. Gate 2 passes in every seed: (a) the pipeline
reproduces the frozen nested R0 exactly (|Δ| 0.000, tol 0.02); (b) the Bernoulli control reads 0.491–0.507 (≤ 0.55).

| cell · seed | denial-free | all-positives | within-session pos-w (floor 0.804) | paired vs char₁ 0.805 [95 % CI] | class | primary head converged? |
|---|---|---|---|---|---|---|
| R2 · 1337 | **0.7314** | 0.7325 | 0.7112 (−0.093 ± 0.010) | −0.0736 [−0.0949, −0.0567] | ≤ R0@c | no (fold-4 gap 0.013) |
| R2 · 1338 | **0.7350** | 0.7388 | 0.7198 (−0.084 ± 0.009) | −0.0700 [−0.0876, −0.0545] | ≤ R0@c | yes (max gap 0.004) |
| R2 · 1339 | **0.7318** | 0.7356 | 0.7182 (−0.086 ± 0.009) | −0.0732 [−0.0927, −0.0556] | ≤ R0@c | no (fold-4 gap 0.016) |
| R3 · 1337 | **0.7322** | 0.7137 | 0.7144 (−0.090 ± 0.006) | −0.0728 [−0.0859, −0.0612] | R0@c < cell ≤ char₁ | yes (max gap 0.005) |
| R3 · 1338 | **0.7397** | 0.7231 | 0.7217 (−0.082 ± 0.005) | −0.0652 [−0.0750, −0.0550] | R0@c < cell ≤ char₁ | yes (max gap 0.004) |
| R3 · 1339 | **0.7212** | 0.7113 | 0.7123 (−0.092 ± 0.005) | −0.0838 [−0.0949, −0.0738] | R0@c < cell ≤ char₁ | no (fold-4 gap 0.026) |

Comparators (denial-free, F104/F105): char₁ (FLOOR_L) 0.8050, bar 0.8550, R0@256ev 0.7625 (R2's R0@c), R0@256B 0.7156 (R3's),
tool-only 0.6886, combined β 0.8163, nested char₁ 0.7857. Per-fold SD of the denial-free value 0.009–0.031. The decision rules read:
P2 — 0 of 3 seeds in [0.7425, 0.7825], 3 below → **REFUTED-DOWN**; P5 — 0 of 3 in [0.785, 0.825], 3 below → **REFUTED-DOWN**.
The pack's reading order ("the convergence check is read first" for a DOWN result) is satisfied: the frozen head is converged to
within 0.005 nats/row on 26 of 30 units and the flagged gaps (0.013–0.026, fold 4 only) are an order of magnitude too small to
explain a 0.03–0.08 shortfall — and the converged fair head below confirms the direction. Tags: `combined_floor_cleared` false in
every seed; `tool_marginal_cleared` (≥ tool-only + 0.05 = 0.7386) true for R3 seed 1338 only; within-session confirmed in no seed.

(3) **Secondary read: the fair comparator (F106 A1 protocol; not in the frozen family).** Converged L-BFGS head on all four non-eval
folds with l2 chosen inside them (0.01 in 23 of 30 fold-fits), paired to char₁'s own four-fold scores. Caveat as pre-registered:
folds f+2..f+4 are the backbone's own LM-training sessions (in-sample for the LM, unseen by the head's eval fold).

| cell | fair denial-free per seed | paired vs char₁ (4-fold) per seed | within-session pos-w | vs the ± 0.02 band |
|---|---|---|---|---|
| R2 | 0.7520 / 0.7485 / 0.7510 | −0.0530 [−0.0673, −0.0402] / −0.0565 [−0.0708, −0.0432] / −0.0539 [−0.0670, −0.0428] | 0.731 / 0.730 / 0.735 | down / down / down (and 0.010–0.014 below R0@256ev) |
| R3 | 0.7615 / 0.7628 / 0.7550 | −0.0434 [−0.0563, −0.0322] / −0.0422 [−0.0511, −0.0346] / −0.0500 [−0.0607, −0.0403] | 0.741 / 0.744 / 0.741 | down / down / down |

Against F106's fair pretrained values (Qwen3 0.779 / Llama 0.774 / Qwen2.5 0.778; gaps −0.023 to −0.031), the trained R3 backbone's
fair read is **0.015–0.027 BELOW the frozen 0.6–1.5 B LMs**, with 300–800× fewer parameters and in-distribution training. Under
the primary nested protocol the order reverses (R3 0.72–0.74 vs pretrained 0.63–0.70, F105), because the one-fold fixed-step head
costs 1–2k-dim features far more than 192-dim ones (gap ≤ 0.026 here vs the 0.05–0.12 F105 measured). The comparable comparison
across models is the fair one.

(4) **Native surprisal readouts (P4; zero parameters on the trained backbone).** Scored higher = positive, each row by its eval
fold's own unit, first tail token skipped. Pooled AUROC per seed: R2 focal symbol (mean = max) 0.535 / 0.544 / 0.542, last-6 mean
0.560 / 0.561 / 0.561, last-6 max 0.572 / 0.573 / 0.572; R3 focal mean 0.562 / 0.562 / 0.562, focal max 0.559 / 0.561 / 0.556,
last-6 mean 0.541 / 0.541 / 0.540, last-6 max 0.544 / 0.543 / 0.538. Max 0.5679 < 0.65 in every cell × readout × seed → **P4
CONFIRMED**; flipped values 0.43–0.47. These sit in the same ≤ 0.60 range as F104's zero-parameter surprisal floors (event WB-3,
byte WB-8): how surprising the call is to a model of these prefixes, pretrained or in-distribution, carries little of the label.

(5) **Family, Holm, P7, branch.** The measured family is 13 members (3 pretrained heads + 2 cells × 5 readouts; the frozen 33 is
never grown); member p = the 2nd-smallest per-seed paired p (clarification i); every member's paired difference to char₁ is
negative with p = 0 → Holm trivially rejects in the NEGATIVE direction; no member reaches 0.855 in any seed; **no WORKS**, **P7
HOLDS at these cells**, knee none, **branch Z at these rungs**. `python tools/tp78_table.py` now tabulates the 13 members and
reads P1–P7 from `data/tp78/backbones/decision.json` (`tests/test_tp78_table.py`).

**Context**: TP-82 (`task-packs/done/TP-82_bottom_rungs_P2_P5_measured.md`), pre-registered and committed (8ae998e) before any
feature, head or readout existed; the readout tool `tools/tp78_readout.py` (82-B, stub-model tests) was committed with it.
- **Runs:** training detached and offline (Task Scheduler `tp78-backbones`, `--cells R2_d192_l4_h6_c256,R3_d192_l4_h6_c256`),
  no interruption, rc 0; features 8–10 s per unit on the GPU AFTER the runner finished (the tool refuses a live heartbeat); reads
  ≈ 90 s per seed on CPU; the whole read chain 02:15 → 02:30Z.
- **Rows / folds:** L (44,969 rows, 4,406 positives), TP-77's session-grouped folds inherited (F104 rule), nested roles eval f /
  head f+1 / backbone f+2..f+4; char₁ scores from the TP-80 a1 store.
- **Outputs:** gitignored `data/tp78/backbones/<cell>/` (`f{f}_s{s}_features.npz` with sha256, `read.json`), `decision.json`,
  `table.json`; checkpoints under `outputs/tp78/backbones/`.
- **What is NOT measured here:** c = 1,024 / 4,096 (P6), d384 / d768, the conditional tiers, 78-F fine-tuning, any population
  but the owner's archive.

**Why it matters**:
- **The inference that closed TP-78 is now a measurement at its weakest point.** F105 reached Branch Z by the ceiling check and
  left P1–P6 untested; the owner's A6 trim was a bet that an in-distribution tiny backbone would not do what 0.6–1.5 B frozen
  LMs could not. For the two rungs priced cheapest, the bet held — and not by landing ON the predictions: both rungs came in
  BELOW them. An event-token LM's last state reads less of the label than the parsed-event rules at the same reach (P2 down);
  a byte LM's state at the call's last byte reads less than a bag of char n-grams over the same 256 bytes (P5 down). TP-78's own
  framing ("refuting P2 / P5 is the interesting outcome") anticipated the up direction; the down direction is what happened.
- **In-distribution fit does not buy the label (F80's shape, now on a labeled target).** The R3 backbones reach 1.13–1.18
  nats/byte — far under their 1.61–2.00 bars, content thoroughly desaturated — and their frozen linear read still trails the
  char bag by 0.04–0.08. F80 found in-distribution training desaturates content without revealing trajectory structure for an
  unsupervised shuffle target; here the same holds for the real `is_error` label through a supervised linear head.
- **Pretraining scale and in-distribution training land in the same place.** Under the fair protocol a 1.9 M-parameter LM
  trained on these prefixes (0.755–0.763) sits just below three frozen 0.6–1.5 B pretrained LMs (0.774–0.782), all below char₁
  0.805. Whatever a frozen final-hidden-state linear read can extract about this label is lexical and shallow — which command,
  path or permission rule — and neither route recovers what the sparse bag keeps (F105's `[probable]` mechanism note, one more
  datum). The complement F106 found (+0.014 joint head) was measured for the pretrained LMs only; the tiny backbone's
  complementarity is untested.
- **Direction ≠ magnitude for the "smallest model that works" question.** G-29 asked where on the ladder a learned sensor earns
  its place. Every measured point — three pretrained references, two trained cells, 13 readouts, 3 seeds — is below the floor;
  the rungs above d192 @ 256 are untrained. The honest statement is "no measured rung works and the bottom rung is worse than
  predicted", not "no rung can work": P6 and the capacity axis remain logically open (open item 1), with a lower prior than before.
- **Two method notes, both now in CLAUDE.md:** (i) the frozen fixed-step head IS adequately converged at d192 (gap ≤ 0.005 on
  26/30 units, ≤ 0.026 on the rest) — the un-converged-head trap (F105, TP-78 78-E row) is a high-dimension problem, and the
  d192 row's "unmeasured" is now measured; (ii) a head protocol interacts with feature dimension — the nested one-fold head
  ranks the tiny backbone ABOVE the pretrained LMs and the fair four-fold head ranks it BELOW them; cross-model comparisons must
  use the same, converged head (the F106 comparator-hygiene rule, one level further).

**Predictions (frozen at 78-A, `config/tp78_frozen.json["predictions"]`; decided by TP-82's rules and nothing else)**:
- **P1** (every R2 unit below its bar): **CONFIRMED**, 15/15. **P3** (every R3 unit below its bar): **CONFIRMED**, 15/15.
- **P2** (R2 ≈ R0@256ev within ± 0.02, ≥ 2/3 seeds, no WORKS): **REFUTED-DOWN** — 0.7314 / 0.7350 / 0.7318 vs 0.7625, 3 below
  0.7425 (fair 0.7520 / 0.7485 / 0.7510, also below).
- **P5** (R3 @ 256 ≈ char₁ within ± 0.02, ≥ 2/3 seeds): **REFUTED-DOWN** — 0.7322 / 0.7397 / 0.7212 vs 0.8050, 3 below 0.785
  (fair 0.7615 / 0.7628 / 0.7550, also below).
- **P4** (every native readout < 0.65 pooled): **CONFIRMED**, max 0.5679.
- **P6** (the context curve c = 256 → 1,024 → 4,096): **UNTESTED** — no c > 256 cell was trained.
- **P7 at these cells** (no cell × readout WORKS): **HOLDS** — 0 members at the bar, 0 with a positive CI; Branch Z at these rungs.

**Status**: acted on. TP-82 → `task-packs/done/`; `tools/tp78_table.py` extended (additive loader; the 78-G output is unchanged
when no decision exists); `data/tp78/table.json` rewritten; F105 untouched; CLAUDE.md pitfall rows updated (convergence at d192
measured; head-protocol × dimension); the frozen file, `src/model.py`, `src/train.py` and the floors not edited.

**Open question**:
1. **The rungs above (P6; d384 / d768).** The 78-C machinery is frozen and tested; R3 @ 1,024 / 4,096 cost ≈ 8 GPU-h by the frozen
   step table. Both measured rungs came in below prediction, so the prior that a longer context or more capacity reaches 0.855 is
   lower than at F105 — but it is a prior, not a measurement.
2. **78-F fine-tuning** (end-to-end, the secondary arm) is still unrun; a frozen linear read is not the ceiling of what either a
   pretrained or an in-distribution model can learn from the 4,406 positives.
3. **R3 @ 256 is CAP-BOUND by the shared step budget** (12/15 units best at the last or next-to-last check, all 15 within the
   last three). More steps would
   lower NLL; the readout's response is untested and, on F80's and this finding's pattern, expected flat.
4. **Complementarity of the tiny backbone** (char₁ ⊕ R3 state, the F106 A2 move) is unmeasured; cheap and CPU-only on the cached
   features (`data/tp78/backbones/*/f*_features.npz`).
5. **One population** (same as F105 §3): single owner, single harness family, single label.

---

**Dated note — 2026-11-14 (TP-89 → F115): open question 4 MEASURED.** char₁ ⊕ the R3 byte-backbone state under the nested protocol adds
+0.0088 / +0.0098 / +0.0097 denial-free AUROC (CIs clear 0, every point gain ≤ 0.01) → NOTHING by the F106 rule; the permuted control −0.003 to
−0.004; the R2 event-backbone state adds +0.013 to +0.015 → MARGINAL 3/3, the size the frozen 1.5 B LM reached in F106. The class of this
finding does not move. See F115.

**Dated note — 2026-12-07 (before publication): a misattribution in the note above.** The note of 2026-11-14 says the R2 gain
is the size the frozen 1.5 B LM reached in F106. In F106 the +0.0135 joint-head gain is Qwen3-0.6B's; the 1.5 B model
(Qwen2.5-1.5B-Instruct) added +0.0095. See also F115's dated note.
