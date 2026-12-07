### F113 — TP-86: F112's loop TAIL repeat penalty is REPEAT-SPECIFIC — an UNSEEN native pair copied to an out-of-place site reads ≈ 0 on its tail (+0.008 / +0.004 / +0.005 nats/byte drift-adjusted, signs 0.50–0.67, 0.07 × the anchor), a FOREIGN pair reads +0.072 / +0.155 / +0.082 (24/24 in every seed), the verbatim copy +0.070 / +0.087 / +0.070 (anchor reproduced to 6e-7) — so the penalty needs a VISIBLE EARLIER COPY (H1), not an out-of-place position (H2). Post-hoc, the swap's two halves and the primary's variants split the same way: a pair whose content overlaps what the model has just seen reads MORE surprising (DOWN +0.042 / +0.071 / +0.043; `later_after` +0.028 / +0.036 / +0.030), one moved AWAY from the content it overlaps reads LESS (`later_before` −0.041 / −0.069 / −0.051, 0 of 15 positive) — a graded "already-seen content" penalty, descriptive only.

**Arm**: `findings/realism_transfer/` (F112's direct follow-up; F112 open question 2). Task pack `task-packs/done/TP-86_repeat_penalty_mechanism_control.md` (owner approval 2026-11-13: "do any finish up experiments"). **GPU scoring only on the TP-84/85 checkpoints, pools and floor; no training, no API, no new corpus; `src/anomalies.py` untouched.** Pre-registration: `config/tp86_frozen.json` — rules, cells, predictions and the filing rule committed as RULES_FROZEN (7f57326) before any control number; the loop anchor added as ANCHORED (ca9f57d) after the gate. Instruments: `tools/tp86_repeat_control.py` (gate / anchor / battery / verdict), results `outputs/tp86/{gate,verdict,battery_seed*}.json` (gitignored). Append-only: F109, F112, TP-84/85's frozen files and outputs are not edited.

> **Verdict (frozen rule, `tp86_repeat_control.py --verdict`; `[probable]` — one architecture, three plain-LM seeds, synthetic corpus, n = 18–24).** Four cells on the SAME seeded pair i as TP-84/85 (anomaly seed 42), every tail read under `sliding_surprisal` as "the copy's bytes beyond the first 20 at the new site minus the same bytes at their original site", with the ≤ 20-byte floor's tail delta **exactly 0 in every cell, seed and order** (by construction; |max| 0.0e+00, P2).
>
> | cell (n per seed) | what it tests | LM tail, seeds 1337 / 1338 / 1339 (sign+ per seed) | reads |
> |---|---|---|---|
> | `loop` (24) — anchor = F112 | verbatim copy of pair i right after it: repeat + out of place | **+0.0700 / +0.0865 / +0.0700** (1.00 / 0.96 / 0.92); max \|diff\| vs TP-85's rows 5.7e-7 | TAIL-POSITIVE (P1 hit) |
> | `insert_unseen` (18) — primary | the next pair j copied to an out-of-place site (after i if a block lies between, else before i; i copied before/after the previous pair if i is last) — UNSEEN at the copy, native content; drift-adjusted | raw +0.0081 / +0.0110 / +0.0142; **adjusted +0.0081 / +0.0043 / +0.0047** (0.67 / 0.50 / 0.61) | NOT beyond drift: 0.07 × the anchor |
> | `swap_nearest` (18) — secondary | pair i and its nearest neighbour exchange places; SUM = UP + DOWN cancels linear drift | SUM +0.0424 / +0.0634 / +0.0455 (0.72 / 0.67 / 0.72) | NOT positive by the 0.80 sign bar → concordant with the primary (P4 hit) |
> | `insert_foreign` (24) — calibration | a seeded pair from another P_val session after pair i: unseen, out of place, FOREIGN content | **+0.0717 / +0.1547 / +0.0816** (1.00 / 1.00 / 1.00) | positive (P3 hit): the readout registers a tail penalty when there is one |
>
> Drift control (TP-85's, recomputed): median +0.0069 / −0.0199 / −0.0285 → shift per ordinal 0 / 0.020 / 0.029, applied to the six one-ordinal displacements. **Branch: REPEAT-SPECIFIC** (primary not beyond drift, secondary not positive) → filing F113 by the frozen rule. Predictions P1–P4 all hit; no H1/H2 direction had been predicted (the author's prior leaned H2).

---

#### 1. The frozen answer

The verbatim repeat's +0.07 nats/byte tail penalty (F112) does not transfer to a pair that is merely out of place. An unseen session-native pair at a site where no pair belongs reads +0.004 to +0.008 nats/byte after the drift adjustment, with sign fractions at chance (0.50–0.67 of 18), seven to seventeen times smaller than the anchor; the swap of two neighbouring pairs sums to +0.04–0.06 but only 12–13 of 18 traces are positive, below the 0.80 bar. The foreign-pair cell shows the tail readout is not blind: a pair whose content comes from another session reads +0.07 to +0.15 nats/byte MORE surprising in its tail on every one of 24 traces in every seed (content novelty, F2/F31, now on the tail of a tool pair). So the penalty is about the copy having been SEEN, not about where it sits. `[probable]`

#### 2. The post-hoc shape (descriptive; not pre-registered, not deciding)

Two readouts that the rule only aggregated split the same way when opened:

- **Swap halves.** UP (the later pair moved EARLIER, ahead of the pair it originally followed): +0.0006 / −0.0079 / +0.0030 — nothing. DOWN (the earlier pair moved LATER, after the pair that originally followed it): **+0.0419 / +0.0713 / +0.0425**. Linear drift predicts DOWN ≈ −0.02 (later pairs read lower), so DOWN is beyond drift in the positive direction by 0.06–0.09.
- **Primary variants.** `later_after` (12 per seed: pair j copied right after pair i, closer to i's result than its original was): +0.0276 / +0.0363 / +0.0295, 11 / 9 / 11 positive. `later_before` (5 per seed: pair j, block-adjacent to i, copied BEFORE pair i): **−0.0407 / −0.0686 / −0.0514 adjusted, 0 of 5 positive in every seed** — the copy reads LESS surprising than the original, which sat right after i's result.

On this corpus a tool pair that follows another is generated conditioned on it — an edit's `old_str` quotes the preceding view's result, a test command names the file just read — so a pair placed AFTER content it overlaps shares bytes with its window, and a pair moved AWAY from that content does not. Every positive tail here is a pair sitting after content it overlaps (the verbatim copy is the limiting case: 100 % overlap); every zero or negative one is a pair whose overlap was removed. That reading — a graded penalty on content the model has already seen in its window, not an induction discount — is consistent with all seven numbers and with F112, and it is a hypothesis: no overlap was measured, and "a tool_use right after a claude block is the more probable frame position" would also lower the `later_before` tail (the HEAD, not the tail, carries the frame transition, which argues against it, but the test was not run). `[imagined → testable]`

#### 3. What moves

- **F112's capability sentence sharpens.** "The verbatim repeat reads LESS likely once visible; no induction discount" becomes: the sl256 byte LM carries a weak, sign-consistent penalty on content it has already seen in its window — repeat-specific, position-blind — the opposite sign of what an induction head would give. It is ≈ 10 nats per copied pair, never a detection win over a repeat rule (the floor's +1.02 on the 20-byte transition still dominates), and it is the project's only non-local-by-construction readout on the trajectory frame, now with a mechanism class.
- **The frame/position prior is absent at the tail.** An extra or misplaced pair is not penalised in its body; what the LM reads at the SITE of a frame violation (F109/F112, all DETECT-AT-FLOOR) lives in the header transition, where the local floor reads it too. F109 §6 and the closing synthesis §5/§6(3) stand; F112's dated note gains one line.
- **Method.** A control that only aggregates (the swap's SUM; the primary's pooled variants) can hide an asymmetry that decides the mechanism; report the halves. The pre-freeze eligibility probe (12 / 2 → 18 / 18 of 24, structure only, disclosed in the pack) is the cheap check that saved the primary cell from an F6-floor read.

**What this does NOT show.** No overlap dose was measured; one architecture, one capacity, synthetic traces, 18–24 traces per cell; the swap's secondary read failed the sign bar at 0.67–0.72 (12–13 of 18), so its positive SUM is suggestive, not established; the reach of the repeat penalty (a copy whose original lies beyond the 255-byte window) was not run.

**Status**: acted on — TP-86 executed in full on the GPU (2026-11-13; gate 15 s, battery 14 s per seed); pack → `task-packs/done/`; `verify_finding.py F113` re-derives the branch from the battery JSONs (CPU). D-20 untouched.

**Open questions**: (1) the overlap dose cell — insert an unseen pair after content it overlaps by a controlled number of bytes (0 → the pair's own length) and read the tail against overlap; CPU/GPU, minutes, closes §2; (2) the reach of the repeat penalty: a copy whose original sits 300–600 B back under `sliding_surprisal`; (3) whether the F77–F80 real traces show the same seen-content penalty on their (much longer) tool results — TP-87's content-channel read (P4) is the first look.

**Citations**: F112 (the penalty this classifies; its anchor, rule, HEAD/TAIL split, drift control and scorer reused verbatim), F109 (the loop cell and the site readout), F2 / F31 (content novelty — the foreign cell's expected positive), F42 / F79 / F95 (the local floor, whose tail delta is 0 by construction here), F6 (n < 10 rule, honoured by the pre-freeze eligibility probe), F61 (verify the anchor TAKES before reading the test arm), F108 / F110 (report per-member knock-outs beside a set — here, the swap halves beside the SUM), D-23 (GPU vs CPU tolerance, not bit-identity).

---

**Dated note — 2026-11-14 (TP-89 → F115): the mechanism is re-read.** The tail elevation survives when the original pair lies entirely outside the
255-B window (raw invisible-bin medians +0.074 / +0.083 / +0.042, sign 0.88–0.92), a pair MOVED later with no twin reads identically to the copy
(+0.083 / +0.075 / +0.026), and the NEXT pair moved earlier (the same two pairs inverted) reads ≈ 0. REPEAT-SPECIFIC stands as measured here —
the unseen pair of this finding's primary cell was placed in its natural order — but the penalty is a LATER-DISPLACEMENT effect, not repeat
recognition. The overlap-dose cell (open question 1) is construction-confounded at block granularity (a prepended use block breaks the
use/result alternation). See F115.
