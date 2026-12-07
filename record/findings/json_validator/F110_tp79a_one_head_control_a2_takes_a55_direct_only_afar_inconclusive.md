### F110 — TP-79a (F108 open item 4, active-plan item 3(a)): with a pre-registered ONE-HEAD control the A2 anchor TAKES on both original v1 seeds, so F108's sub-test (a) becomes DECIDING — **(a-55) DIRECT-ONLY 3/3** (the Layer-0 tag head is the only NECESSARY member in every seed: +4.30 / +2.09 / +3.89 nats; the 16–19-head reader sets ≤ 0.08) and **(a-far) INCONCLUSIVE** (119 B: no named route is necessary — knocking out EVERY named head moves 0.38 of B = 1.33; 135 B: RELAY-ONLY, R +2.14; 151 B: the direct head NECESSARY by the decode readout while the readers read PARTIAL). On single-separation backbones the direct head's necessity ends between 55 and 119 B and the frozen naming rule identifies no single successor route. TP-79's four-head control, re-measured, reads PARTIAL (+0.40) where its one-head replacements read ≤ 0.063 — the F108 control-cardinality lesson confirmed by measurement.

**Arm**: `findings/json_validator/` (F108's direct follow-up). **CPU eval-only on the TP-79 checkpoints and committed corpora; no training, no
GPU, no API.** Pre-registration: `config/tp79a_frozen.json` (status FROZEN, commit 57b613e) = `config/tp79_frozen.json` (3985d78) with ONE
change, `rule.control_cardinality = 1` and the control rule text below; every cell, WITH baseline, eligibility and reading constant is
copied unchanged (the source file's sha256 joins the inputs; measured WITH drift 0.00 in every cell). Instruments: `tools/tp79_run.py
--control-rule one-head` (additive; the default per-layer path is unchanged), `tools/g30_verdict.py --refreeze-one-head` and the
`control_cardinality` validity branch (`tests/test_g30_verdict.py::test_one_head_control_validity_tp79a`,
`tests/test_tp79_run.py::test_one_head_control_rule`). Cells and verdict under `outputs/tp79a/cells/` (gitignored); tables regenerable with
`tools/tp79_report.py --cells outputs/tp79a/cells --verdict outputs/tp79a/cells/verdict.json --frozen config/tp79a_frozen.json`.
Append-only: F62, F67, F82, F100, F102, F108 are not edited.

> **Verdict (frozen rule; `[probable]`, cap as in TP-79: existing checkpoints, one capacity, single backbone seed in (a-far)).**
> **A2 TAKES 2/2** (seed 1338 and 1339 v1 backbones: direct head NECESSARY, one-head controls NOT-NECESSARY, null arm ≤ 0.001, faithfulness
> 0) → sub-test (a) is DECIDING. **(a-55) → DIRECT-ONLY** (3 of 3 non-VOID cells). **(a-far) → INCONCLUSIVE** (INCONCLUSIVE / RELAY-ONLY /
> INCONCLUSIVE at 119 / 135 / 151 B — no category reaches 2/3). The 167 B seed-1339 cell (reported-only stratum) reads INCONCLUSIVE.
> F108's HALT on (a) is lifted and its reported-only readings are confirmed as the frozen branches, now under valid controls.

---

#### 1. The one change: the control's cardinality

TP-79's control was "for each knocked-out layer, the same-layer head with the least mass on T ∪ S", knocked out as ONE set. On seed 1338 the
rule named 15 readers across layers 1–3, so the control became four heads (L0H5, L1H0, L2H4, L3H2) whose joint knock-out moved the readout by
+0.402 nats ≥ 0.15·B = 0.201 → the cell was VOID and A2 FAILED, although each of the four heads alone moved ≤ 0.063 (F108, exploratory).

**TP-79a's frozen control rule** (`config/tp79a_frozen.json`, `rule.control_layer_rule`): one control head per knocked-out set — the layer
holding most of the set's members (ties → the lowest layer), that layer's frozen per-layer control head (non-U, least mass on T ∪ S); if that
layer has no free head, the nearest layer that has one (ties → the lower layer). Validity: EVERY knocked-out set's own control reads
NOT-NECESSARY (a missing control fails). Decided and committed 2026-11-12 BEFORE any one-head knock-out ran; `tp79_run.one_head_control`
implements it; the TP-79 per-layer set is still knocked out and REPORTED beside (`control`).

| cell | one-head controls (direct / R / U) | Δ one-head controls | Δ TP-79 per-layer set | reads |
|---|---|---|---|---|
| a55_s1337 (TP-57 retrain) | L0H3 / L2H0 / L2H0 | 0.000 / 0.000 / 0.000 | +0.002 (1 head) | all NOT-NECESSARY |
| a55_s1338 | L0H5 / L1H0 / L1H0 | −0.003 / +0.063 / +0.063 | **+0.402 (4 heads) → PARTIAL** | one-head NOT-NECESSARY → VALID |
| a55_s1339 | L0H3 / L0H3 / L0H3 | 0.000 / 0.000 / 0.000 | 0.000 (1 head) | NOT-NECESSARY |
| afar_119 / 135 / 151 | L0H2 / L0H4 / L0H4 (all three sets) | ≤ 0.0014 | ≤ 0.012 | NOT-NECESSARY |
| afar_167_s1339 | L0H5 / L2H1 / L2H1 | +0.004 / +0.007 / +0.007 | +0.005 | NOT-NECESSARY |

The 1338 cell's +0.402 is therefore a property of mean-substituting four heads across all four layers at once, not of any head in it — the
same instrument reads NOT-NECESSARY the moment its cardinality is fixed. On seed 1339 and the far cells every layer above 0 is entirely
inside U, so the rule falls back to a Layer-0 head for every set (documented, pre-registered).

#### 2. Anchor A2 (the two ORIGINAL v1 backbones, 2026-06-12)

| seed | direct head (mass_T, enrichment) | s_W → s_KO(direct) (Δ vs ½B) | decode a_W → a_KO | R (n heads) Δ | U Δ | null arm | result |
|---|---|---|---|---|---|---|---|
| 1338 | L0H2 (0.246, 22.7×) | 0.0464 → 2.137 (**+2.090** ≥ 0.670) | 1.000 → 0.754 | 15 heads −0.030 | 16 heads +1.225 | 1.3963 → 1.3964 | **TAKES** |
| 1339 | L0H5 (0.336, 35.3×) | 0.0132 → 3.904 (**+3.891** ≥ 0.687) | 1.000 → 0.368 | 18 heads +0.077 | 19 heads +1.915 | 1.4012 → 1.4024 | **TAKES** |

F67's canonical values (0.046 → 2.14, 0.013 → 3.90) reproduce. Both cells DIRECT-ONLY.

#### 3. Sub-test (a) — deciding

**(a-55), DIRECT-ONLY 3/3.** The TP-57 same-recipe seed-1337 retrain: L0H1 (0.426, 49.8×) 0.0141 → 4.317 (+4.303), R (16 heads) +0.057,
U +0.992, decode 1.000 → 0.205. In every seed exactly ONE member knock-out is NECESSARY and it is the direct head (0:1 / 0:2 / 0:5); every
reader member alone reads NOT-NECESSARY. F67's single-head mechanism holds on all three single-separation 55 B backbones under a valid control.

**(a-far), INCONCLUSIVE (n_top 2 of 3 non-VOID).**

| cell (sep) | primary | s_W (B) / a_W, f (D) | direct head | Δ direct | Δ R (n) | Δ U | members NECESSARY | category |
|---|---|---|---|---|---|---|---|---|
| 119 B | LM | 0.056 (B 1.330) | L0H1 (0.278, 49×) | +0.024 NOT-NEC | +0.435 (16) PARTIAL | +0.385 PARTIAL | none | **INCONCLUSIVE** (neither route; U < ½B) |
| 135 B | LM | 0.653 (B 0.733) | L0H1 (0.165, 28×) | +0.051 NOT-NEC | **+2.140 (18) NECESSARY** | +2.025 | none alone | **RELAY-ONLY** |
| 151 B | decode | 0.870 / a 0.927, f 0.539 (D 0.388) | L0H1 (0.148, 27×) | Δa **0.234 NECESSARY** | Δa 0.057 PARTIAL (17) | Δa 0.253 NECESSARY | 0:1 | **INCONCLUSIVE** (direct necessary, readers partial) |
| 167 B s1339 (reported) | decode | 1.085 / a 0.921, f 0.493 (D 0.428) | L0H3 (0.069, 13×) | Δa 0.011 NOT-NEC | Δa 0.167 PARTIAL (14) | Δa 0.076 PARTIAL | none (3:5 PARTIAL) | INCONCLUSIVE |

Reading `[probable]`: on single-separation backbones the direct Layer-0 head carries the binding at 55 B and is already dispensable by the
LM readout at 119 and 135 B (Δ 0.02 / 0.05 nats), as F108 reported; what replaces it is NOT one route. At 119 B knocking out every head the
rule names moves the readout by less than a third of B (the carrier is outside the named set — a diffuse or unnamed circuit), at 135 B a
reader set is necessary (the only RELAY-ONLY cell outside the scaffolded backbones), at 151 B the direct head is necessary again by the
decode readout while readers are partial. These are F82's weakly bound corners (s_W 0.65–1.08 nats vs 0.01–0.06 at 55–119 B), where the
curriculum never built a clean route — consistent with F108's statement that the mechanism follows the curriculum, and with the scaffolded
backbones being the only place a stable relay was found. No new mechanism is claimed for (a-far); its branch is INCONCLUSIVE by the frozen
rule and that is the result.

#### 4. What moves

- **F108**: the (a) HALT is lifted. Its two reported-only readings become the frozen branches: **(a-55) DIRECT-ONLY** (deciding, 3/3) and
  **(a-far) INCONCLUSIVE** (deciding). No other F108 verdict changes ((b), (c) were not re-run; their controls were valid).
- **F67 / F62 / F63**: the direct-head mechanism now holds on all three v1 seeds under a valid control (TP-79 had two valid cells).
- **The control-cardinality pitfall (CLAUDE.md row from F108)**: confirmed by measurement — the same cell is VOID under a set control that
  grows with the named set and VALID under a one-head control; the direct-head effect is identical in both readings.
- **D-20 leg (b)**: unchanged; the F108 PROPOSAL (predictive necessity gates whichever route the curriculum built) gains the single-separation
  side of its evidence — direct at 55 B, no single route at 119–151 B.

**Compute**: 7 binding cells on CPU, 16:19 → 18:27 (2 h 8 min; the extra three one-head knock-outs per cell on top of TP-79's set).

**Status**: acted on — active-plan item 3(a) DONE 2026-11-12. **[probable]** (TP-79's cap; the a-far stratum is one backbone seed per
separation and two of its three cells are decode-primary or weakly bound).

**Open questions**: (1) the 119 B carrier — no named head is necessary and U moves 0.38 of B; a per-layer residual decode (G-18, parked)
or an all-heads-per-layer knock-out would say whether it is diffuse across layers or outside attention; (2) F108's open items 1 (training-time
key rename) and 3 (a scaffolded coreference corpus) are unchanged.

**Citations**: F108 (the HALT and the control lesson this lifts), F67 / F62 / F63 (the direct-head mechanism), F82 (the single-separation
frontier the far cells sit on), F100 / F102 (the scaffolded relay, for contrast), F61 (verify the anchor TAKES — here, the control construction
tested on the anchor before the freeze), D-20 (untouched).

---

**Dated note — 2026-11-14 (TP-88 → F114): open item 1 CLOSED.** Whole-layer knock-outs at the query: at 119 B layer 0 AS A WHOLE is NECESSARY
(+2.20 nats vs B 1.33) where no single head was — the carrier is distributed over the layer-0 heads, not across layers or outside attention;
at 135 B layers 0 and 1 are each necessary (SERIAL); 151 B sits below the LM-eligibility bar. See F114.

**Dated note — 2026-12-07 (before publication): later findings.** The note of 2026-11-14 above says layer 0 is necessary at
119 B where no single head was; F121 withdrew that: knocked out alone, layer-0 head L0H0, which the stored cells had never
knocked out alone, costs +1.078 nats (B 1.330). The sentence that exactly one member is necessary in every seed at 55 B is
true of the members knocked out: with all 24 heads knocked out alone, the seed-1338 model has a second (L0H1 +2.04 beside L0H2
+2.09; F122). The rule here was committed before this file's own one-head knock-outs ran, but F108 had already reported
one-head values for the seed-1338 cell as an exploratory read (−0.003 and +0.063 among them).
