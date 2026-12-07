### F108 — G-30 relay generality (TP-79, CPU eval-only, frozen rules): the in-window binding MECHANISM follows the training CURRICULUM, not the separation — on the scaffolded sep-mix backbones the fixed-slot RELAY carries the binding at 235 B AND at 55 B (RELAY-ONLY 3/3 + 3/3, the direct Layer-0 head dispensable), on the single-separation v1 backbones the direct head carries it at 55 B (DIRECT-ONLY on every valid cell), the sl512 coreference backbone reads type → value through DIRECT heads at 21–125 B (DIRECT-ONLY 3/3) and is not bound enough to ask at ≥ 205 B (VOID); slot perturbation reads MIXED (re-routing across a ~50-slot mailbox, CONTENT in one seed); anchor A2 FAILS by the frozen rule, so sub-test (a) is HALTED and reported only

**Arm**: `findings/json_validator/` (F102's direct continuation; G-30 → TP-79). **CPU eval-only on existing checkpoints and
committed corpora; NO training, NO GPU, NO API.** Pre-registration: `config/tp79_frozen.json` (status FROZEN, commit 3985d78,
28 cells incl. the null arm; every constant derived from WITH baselines measured BEFORE any knock-out, trace or perturbation
touched a real checkpoint). Instruments (TP-79 79-A, default outputs byte-identical to F67/F102's): `binding_relay_trace.name_carriers`
(the frozen naming rule), `patch_binding_head --baseline-only/--json-out`, `patch_coref_head`, `perturb_slots`, `g30_verdict`,
`tp79_run`, `tp79_report`. Append-only: F54, F56, F62, F63, F67, F82, F100, F102 are NOT edited.

> **Verdict (frozen rules, `g30_verdict.py`; `[probable]`, cap stated in the pack: existing checkpoints only, one capacity, a
> single backbone seed in (a-far) and (b), two constructions, (c) an inference-time perturbation).**
> - **(a) single-separation binders — HALTED.** Anchor **A2 FAILS**: both ORIGINAL v1 seeds reproduce F67's direct head
>   (seed 1338 L0H2 0.046 → 2.137, seed 1339 L0H5 0.013 → 3.904, both NECESSARY; the 15–18-head reader set NOT-NECESSARY), but
>   seed 1338's control knock-out — four heads, one per layer, because the rule named 15 readers — moved the readout by 0.40 nats
>   ≥ 0.15·B, so that cell is VOID and the two-seed anchor rule is not met. Sub-test (a) therefore ran REPORTED-ONLY: every valid
>   55 B v1 cell is **DIRECT-ONLY** (seed 1339; the TP-57 same-recipe seed-1337 retrain L0H1 0.014 → 4.317), and F82's
>   single-separation 119 / 135 / 151 B cells read INCONCLUSIVE / RELAY-ONLY / INCONCLUSIVE (decode-primary) — the direct head is
>   already NOT-NECESSARY by the LM readout at 119 and 135 B (Δ 0.02 / 0.05 nats).
> - **(b) F56's sl512 coreference backbone — (b-short) DIRECT-ONLY 3/3** (21 / 62 / 125 B: the named direct heads {L0H5 + one
>   Layer-2 head} Δ 1.15 / 1.20 / 0.96 nats, L0H5 alone 1.29 / 1.37 / 0.96; the reader set, ≈ every head of layers 1–3, Δ ≤ 0.05;
>   control ≤ 0.016; null arm < 0.004). **(b-long) INCONCLUSIVE — all VOID by the frozen eligibility rule**: class surprisal at
>   205 / 285 / 365 / 445 B is 0.91 / 0.90 / 0.98 / 1.10 nats against the ln 4 = 1.386 no-binding ceiling (B 0.29–0.47 < 0.693),
>   too weakly bound to ask which mechanism carries it. Anchor **A3 TAKES** (all 24 heads at vp−1: 0.451 → 1.672). **A4**
>   (reported): on `json_v4_sepsweep` the frozen rule re-names F54's **L3H5** and its knock-out is NECESSARY (0.038 → 0.830,
>   Δ 0.79 ≥ ½B 0.674; the 17-head reader set Δ 0.12 NOT-NECESSARY) — the first causal test of F54's attribution is positive —
>   but the cell is VOID on validity because the readers cover every head of layers 1–3 and no control head exists.
> - **(c) TP-76 scaffolded backbones — (c-235) RELAY-ONLY 3/3.** Anchor **A1 TAKES** (seed 1337: R = {L3H1, L3H5}, 0.0098 → 1.968;
>   L3H5 alone 1.966, L3H1 alone 0.000; F102's L3H5 0.010 → 1.97 reproduced). Seeds 1338 / 1339: R = {L3H1} 0.018 → 1.903 and
>   R = {L2H0, L2H2, L3H4, L3H5} 0.015 → 2.344 (L2H0 alone +1.03); no direct head is nameable at 235 B (top tag mass 0.004–0.013,
>   enrichment ≤ 3.2×). **(c-55), reported-only in the pack: RELAY-ONLY 3/3** — at 55 B in the SAME models the named Layer-0 direct
>   head (mass_T 0.11 / 0.29 / 0.11, enrichment 7.5× / 27× / 8.1×) is NOT-NECESSARY (Δ 0.001 / 0.011 / 0.002) while the reader set
>   is NECESSARY (Δ 2.07 / 1.67 / 2.99), and ONE member carries it: L3H5 +2.59 / L3H1 +0.91 / L2H0 +0.73 — the same head that
>   carries 235 B in that seed (F102's "same heads at both distances", now causal in 3/3 at both).
> - **(c) slot perturbation — (c-235-slots) MIXED (2/3; one CONTENT).** Rewriting the slots the readers use (class-preserving,
>   seeded) moves the readout +0.038 / +0.539 / +1.579 nats while the readers' mass on those slots falls 1.21 → 0.16 / 0.92 → 0.09 /
>   2.01 → 0.85 (control Q +0.001 / +0.005 / +0.002; loose arm ≤ 0.002): seeds 1337 and 1338 re-route to other stamped slots
>   (MIXED), seed 1339 depends on the slot content (CONTENT); letter-only rewrites (`"f0"` → another key letter) cost
>   +0.007 / +0.105 / −0.001, delimiter-only +0.563 / +0.288 / +1.502. **(c-55-slots) INCONCLUSIVE — all VOID**: in a 67-B doc the
>   41-slot mailbox leaves no neutral positions, so the matched control Q itself moves the readout (Δs_Q 0.39 / 0.12 ≥ 0.10) and
>   seed 1339 cannot draw a same-class control at all.
> - **Mechanism, stated across all of it.** Same architecture, same 55 B geometry, same readout: a backbone trained on ONE separation
>   binds through a Layer-0 head that reads the tag directly (DIRECT-ONLY; the F62/F67 regime), a backbone trained on the
>   {23, 55, 119, 167, 235} B scaffold binds through Layer-0 stamping into the bytes after the tag plus one Layer-2/3 reader
>   (RELAY-ONLY; the F102 regime) — at 55 B as much as at 235 B. The scaffold does not add a relay beside the direct head; it
>   replaces the direct head's load-bearing role. The coreference backbone (sl512, one separation mix of its own) sits in the
>   direct-head regime at the separations where it binds.

**Observation**:

(1) **Anchors (79-C; reproductions, cite the canonical values).**

| anchor | cell | rule | measured | canonical | result |
|---|---|---|---|---|---|
| A1 relay | c235 seed 1337, ref 243 | R NECESSARY + valid | R = {L3H1, L3H5}: 0.0098 → 1.968 (Δ 1.958 ≥ ½B 0.688); L3H5 alone 1.966; control L3H0 Δ 0.000; null arm 1.3917 → 1.3917; faithfulness 0 | F102 L3H5 0.010 → 1.97 | **TAKES** |
| A2 direct | v1 seeds 1338 + 1339, ref 63 | direct NECESSARY + valid in BOTH | 1338: L0H2 (mass_T 0.246, 22.7×) 0.0464 → 2.137 (Δ 2.090 ≥ 0.670), R (15 heads) −0.030, **control {L0H5, L1H0, L2H4, L3H2} +0.402 ≥ 0.15·B 0.201 → invalid**; 1339: L0H5 (0.336, 35.3×) 0.0132 → 3.904 (Δ 3.891 ≥ 0.687), R (18 heads) +0.077, control L0H3 0.000 → valid | F67 0.046 → 2.14, 0.013 → 3.90 (F63 amplification 5.4–7.5×) | **FAILS** (1 of 2) |
| A3 coref site | json_v5 sl512, 21 B bucket, column vp−1 | all 24 heads NECESSARY + faithfulness | 0.451 → 1.672 (Δ 1.220 ≥ ½B 0.467); faithfulness 0 | — (plumbing) | **TAKES** |
| A4 coref mechanism | json_v4_sepsweep (TP-57 retrain), vp−1 | reported | direct re-named **L3H5** (F54's head): 0.038 → 0.830 (Δ 0.79 ≥ 0.674) NECESSARY; R (17 heads) Δ 0.12 NOT-NECESSARY; all heads Δ 3.08; no control head available → VOID on validity | F54 L3H5 attribution | **reported** (positive, VOID) |

Exploratory, non-deciding (session scratch): seed 1338's four control heads knocked out ONE AT A TIME move the readout by
−0.003 / +0.063 / +0.005 / −0.016 nats; the +0.402 is a non-additive effect of mean-substituting four heads across all four layers
at once, not a hidden necessary head. The frozen rule stands; this is context for reading it.

(2) **Sub-test (a) — HALTED; rows reported only (every cell `forced`).** Per-cell table below. The two valid 55 B v1 cells are
DIRECT-ONLY (seed 1339; the TP-57 retrain of seed 1337, L0H1 mass_T 0.426 / 49.8×, 0.0141 → 4.317 — F67's original seed-1337
value was 0.014 → 4.3). At 119 B (s_W 0.056, LM primary) the direct head L0H1 (0.278, 49×) knock-out moves 0.024 and the
16-head reader set 0.435 — PARTIAL both ways → INCONCLUSIVE. At 135 B (s_W 0.653, LM primary, B 0.734) the direct head moves
0.051 and the readers 2.140 → RELAY-ONLY (no single reader dominates: top members L1H2 +0.077, L0H1 +0.051). At 151 B (s_W 0.870
> 0.693 → decode primary, D = 0.927 − 0.539 = 0.388) the direct head's knock-out costs 0.234 of decode AUROC (≥ ½D 0.194,
NECESSARY) and the readers' 0.057 (PARTIAL) → INCONCLUSIVE by the frozen categories. F82's 167 B seed-1339 cell: s_W 1.085 > 0.693 → decode primary, D = 0.921 − 0.493 = 0.428: the direct head L0H3 (mass_T 0.069, 13.4×) costs 0.011 of decode AUROC (NOT-NECESSARY), the 14-head reader set 0.167 (PARTIAL: ≥ 0.10·D 0.043, < ½D 0.214), the union 0.076 → INCONCLUSIVE; by the secondary LM readout the direct head alone costs +0.89 nats and L2H5 +0.35, so what binding remains at 167 B still runs partly through the direct head.
The `if_counted` branches (what the strata would have read had the anchor taken): (a-55) DIRECT-ONLY 2/2 non-VOID, (a-far)
INCONCLUSIVE (1 RELAY-ONLY, 2 INCONCLUSIVE). Nothing in (a) decides.

(3) **Sub-test (b) — DIRECT-ONLY where bound, VOID where not.** The type-length stratification (re-derivation 5) names the direct
head per type length: `str`/`int` (3 letters) → L0H5 in every bucket; `bool`/`null` (4 letters) → L2H5 at 21 / 62 B, L2H1 at 125 B.
L0H5 alone collapses the readout at every short bucket (+1.29 / +1.37 / +0.96); no reader member exceeds +0.04. At 205–445 B the
rule names L2H3 (both lengths) but the cells are VOID before any knock-out: s_W 0.90–1.10 means the model's class prediction at
the value opener is barely better than the 4-way prior (F56's reach limit as this readout sees it; the F71 null arm reads 1.412
at the same site and never moves under knock-out, 1.412 → 1.414–1.419). F56's "weaker distributed binder" reading at long
separation is therefore neither confirmed nor refuted here — there is too little binding to attribute.

(4) **Sub-test (c) — the relay, causal at both distances in 3/3 seeds.** At 235 B the naming rule is selective (1, 2 and 4 readers
for seeds 1338 / 1337 / 1339, out of 24 heads) and the knocked-out set collapses the readout by 1.9–2.3 nats with one member
carrying it (L3H1 / L3H5 / L2H0; F102's trace heads). At 55 B in the same models the rule names 13–16 readers (the 67-B doc is
almost all mailbox), yet the same single head carries the collapse (L3H1 +0.91 / L3H5 +2.59 / L2H0 +0.73) and the Layer-0
direct head — present, named, 7.5–27× enriched — costs ≤ 0.011 nats when removed. Decode AUROC moves with the LM readout
(1.000 → 0.27–0.43 at 235 B); every control is ≤ 0.029; the loose arm and the null arm never move; faithfulness 0 throughout.

(5) **Slot perturbation (c-235-slots).** P (the slots a named reader puts ≥ 0.10 of its mass on): seed 1337 [9, 12] (the tag's
closing quote and the `f` of `"f0"`), seed 1338 [11, 12, 27], seed 1339 [9, 11, 12]. All-slot rewrite: Δs_P +0.038 / +0.539 /
+1.579 against ½B 0.688 and 0.15·B 0.206; readers' mass on P 1.21 → 0.16 / 0.92 → 0.09 / 2.01 → 0.85; matched control Q
+0.001 / +0.005 / +0.002; loose arm +0.0001 / +0.002 / −0.001. Readings MIXED / MIXED / CONTENT → stratum MIXED. Hop-1 stamp
mass at P after the rewrite falls at Layer 0 (3.10 → 1.47 in seed 1337) — the stamping itself is content-dependent — while the
readers' mass re-distributes over the other ~50 stamped slots in two seeds. Sub-cells: delimiter-only +0.563 / +0.288 / +1.502,
letter-only +0.007 / +0.105 / −0.001 — the key-letter rename (`"f0"` → `"g0"`) is nearly free in every seed; the delimiter
rewrite is what hurts.

(6) **How the frozen naming rule behaved (method).** The mailbox criterion (summed-head stamp mass ≥ 0.25 at some layer, outside the
8-byte local window) names 37–73 slots on the 67–163-B single-separation docs and 49–52 on the 247-B scaffolded docs — nearly every
post-tag position — because Layer 0 attends to the tag from everywhere. The reader criterion (≥ 0.25 mass on slots stamped below
the head's layer) is then selective only where the query attends sparsely (235 B: 1–4 readers) and names ≈ all later-layer heads
where it attends broadly (55 B, coref: 13–18 readers). Consequences: R-knock-outs at short separations test "all attention above
Layer 0", the per-layer control becomes a multi-head set whose size depends on how many layers keep a non-reader head (1 head at
seed 1339, 4 at seed 1338), and that control's cumulative knock-out can fail validity for a reason unrelated to the hypothesis.
That is how A2 failed. The result readings themselves are robust to it (the member knock-outs identify the carrier in every
RELAY-ONLY cell), but the next pack pre-registers the control's cardinality (one head, matched by layer to the knocked-out set's
largest member) and tests the control construction on the anchor before freezing.

**Per-cell tables** (generated: `python tools/tp79_report.py --cells outputs/tp79/cells --verdict outputs/tp79/cells/verdict.json`; Δ = s_KO − s_W in nats on the LM readout, or a_W − a_KO on the decode readout for decode-primary cells; `reported-only` = written under `--force` after its anchor failed):

#### Binding cells (a), (c)

| cell | stratum | n | s_W | a_W | f | B | primary | direct head (mass_T, enrich) | mailbox slots | readers | control | Δ direct | Δ R | Δ U | Δ control | valid | category | reported-only |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a55_s1337 | a-55 | 600 | 0.0141 | 1.000 | 0.490 | 1.372 | LM | L0H1 (0.426, 49.8×) | 43 | 16 (L1H0,L1H1,L1H3,…) | L0H3,L1H2,L2H0 | 4.303 | 0.057 | 0.992 | 0.002 | yes | DIRECT-ONLY | yes |
| a55_s1338 | a-55 | 600 | 0.0464 | 1.000 | 0.490 | 1.340 | LM | L0H2 (0.246, 22.7×) | 37 | 15 (L1H1,L1H2,L1H3,…) | L0H5,L1H0,L2H4,L3H2 | 2.090 | -0.030 | 1.225 | 0.402 | no | VOID | no |
| a55_s1339 | a-55 | 600 | 0.0132 | 1.000 | 0.490 | 1.373 | LM | L0H5 (0.336, 35.3×) | 41 | 18 (L1H0,L1H1,L1H2,…) | L0H3 | 3.891 | 0.077 | 1.915 | 0.000 | yes | DIRECT-ONLY | no |
| afar_119 | a-far | 600 | 0.0563 | 1.000 | 0.495 | 1.330 | LM | L0H1 (0.278, 49.1×) | 71 | 16 (L1H0,L1H1,L1H2,…) | L0H2,L2H2 | 0.024 | 0.435 | 0.385 | 0.006 | yes | INCONCLUSIVE | yes |
| afar_135 | a-far | 600 | 0.6528 | 1.000 | 0.492 | 0.734 | LM | L0H1 (0.165, 28.2×) | 73 | 18 (L1H0,L1H1,L1H2,…) | L0H4 | 0.051 | 2.140 | 2.025 | -0.000 | yes | RELAY-ONLY | yes |
| afar_151 | a-far | 600 | 0.8702 | 0.927 | 0.539 | 0.516 | decode | L0H1 (0.148, 27.1×) | 69 | 17 (L1H0,L1H1,L1H2,…) | L0H4,L2H4 | 0.234 | 0.057 | 0.253 | 0.012 | yes | INCONCLUSIVE | yes |
| afar_167_s1339 | a-far-167 | 600 | 1.0846 | 0.921 | 0.493 | 0.302 | decode | L0H3 (0.069, 13.4×) | 71 | 14 (L1H0,L1H3,L1H4,…) | L0H5,L1H2,L2H1 | 0.011 | 0.167 | 0.076 | 0.005 | yes | INCONCLUSIVE | yes |
| c235_s1337 | c-235 | 241 | 0.0098 | 1.000 | 0.490 | 1.376 | LM | L3H4 (0.007, 2.8×) not named | 50 | 2: L3H1,L3H5 | L3H0 | — | 1.958 | 1.958 | 0.000 | yes | RELAY-ONLY | no |
| c235_s1338 | c-235 | 241 | 0.0178 | 1.000 | 0.490 | 1.368 | LM | L3H2 (0.013, 3.2×) not named | 49 | 1: L3H1 | L3H0 | — | 1.885 | 1.885 | 0.000 | yes | RELAY-ONLY | no |
| c235_s1339 | c-235 | 241 | 0.0149 | 1.000 | 0.490 | 1.371 | LM | L3H5 (0.004, 1.0×) not named | 52 | 4: L2H0,L2H2,L3H4,L3H5 | L2H1,L3H0 | — | 2.329 | 2.329 | 0.029 | yes | RELAY-ONLY | no |
| c55_s1337 | c-55 | 259 | 0.0086 | 1.000 | 0.501 | 1.378 | LM | L0H1 (0.113, 7.5×) | 41 | 16 (L1H0,L1H1,L1H3,…) | L0H3,L1H2,L3H0 | 0.001 | 2.074 | 2.723 | 0.000 | yes | RELAY-ONLY | no |
| c55_s1338 | c-55 | 259 | 0.0141 | 1.000 | 0.501 | 1.372 | LM | L0H2 (0.288, 27.1×) | 39 | 14 (L1H1,L1H2,L1H3,…) | L0H4,L1H0,L2H5,L3H0 | 0.011 | 1.667 | 2.348 | 0.003 | yes | RELAY-ONLY | no |
| c55_s1339 | c-55 | 259 | 0.0115 | 1.000 | 0.501 | 1.375 | LM | L0H5 (0.109, 8.1×) | 41 | 13 (L1H0,L1H3,L1H4,…) | L0H3,L1H2,L2H3,L3H0 | 0.002 | 2.986 | 2.728 | 0.004 | yes | RELAY-ONLY | no |

#### Hop-1 / hop-2 trace (binding cells)

| cell | hop-1 mailbox: n slots (offsets r, first 6) | min stamp layer | hop-2 readers (mass on slots below their layer) | slots P named for perturbation |
|---|---|---|---|---|
| a55_s1337 | 43 (1,2,3,4,5,6…) | 0 | 16: L1H0 0.62, L1H1 0.70, L1H3 0.53, L1H4 0.58, L1H5 0.64, L2H1 0.60, L2H2 0.26, L2H3 0.48… | [10, 41, 43] |
| a55_s1338 | 37 (1,2,3,4,5,6…) | 0 | 15: L1H1 0.53, L1H2 0.45, L1H3 0.29, L1H4 0.66, L1H5 0.58, L2H0 0.54, L2H1 0.85, L2H2 0.49… | [11, 25, 27, 41, 43] |
| a55_s1339 | 41 (1,2,3,4,5,6…) | 0 | 18: L1H0 0.58, L1H1 0.28, L1H2 0.58, L1H3 0.41, L1H4 0.60, L1H5 0.63, L2H0 0.70, L2H1 0.26… | [43] |
| afar_119 | 71 (1,2,3,4,5,6…) | 0 | 16: L1H0 0.80, L1H1 0.48, L1H2 0.65, L1H3 0.73, L1H4 0.42, L1H5 0.56, L2H0 0.94, L2H1 0.56… | [11, 27, 43, 59, 91, 107] |
| afar_135 | 73 (1,2,3,4,5,6…) | 0 | 18: L1H0 0.76, L1H1 0.52, L1H2 0.73, L1H3 0.42, L1H4 0.45, L1H5 0.70, L2H0 0.67, L2H1 0.58… | [123] |
| afar_151 | 69 (1,2,3,4,5,6…) | 0 | 17: L1H0 0.69, L1H1 0.51, L1H2 0.56, L1H3 0.72, L1H4 0.34, L1H5 0.72, L2H0 0.79, L2H1 0.54… | [44, 60, 123, 139, 142, 144] |
| afar_167_s1339 | 71 (1,2,3,4,5,6…) | 0 | 14: L1H0 0.40, L1H3 0.38, L1H4 0.48, L1H5 0.42, L2H0 0.52, L2H2 0.55, L2H4 0.44, L2H5 0.43… | [] |
| c235_s1337 | 50 (1,2,3,4,5,6…) | 0 | 2: L3H1 0.33, L3H5 1.00 | [9, 12] |
| c235_s1338 | 49 (1,2,3,4,5,6…) | 0 | 1: L3H1 0.96 | [11, 12, 27] |
| c235_s1339 | 52 (1,2,3,4,5,6…) | 0 | 4: L2H0 1.00, L2H2 0.78, L3H4 0.27, L3H5 0.30 | [9, 11, 12] |
| c55_s1337 | 41 (1,2,3,4,5,6…) | 0 | 16: L1H0 0.63, L1H1 0.71, L1H3 0.34, L1H4 0.62, L1H5 0.29, L2H0 0.32, L2H1 0.64, L2H2 0.45… | [9, 12, 27, 28, 43, 44, 46] |
| c55_s1338 | 39 (1,2,3,4,5,6…) | 0 | 14: L1H1 0.71, L1H2 0.60, L1H3 0.57, L1H4 0.31, L1H5 0.73, L2H1 0.76, L2H2 0.72, L2H3 0.64… | [9, 11, 12, 27, 29, 43, 44, 46, 48] |
| c55_s1339 | 41 (1,2,3,4,5,6…) | 0 | 13: L1H0 0.37, L1H3 0.36, L1H4 0.36, L1H5 0.44, L2H0 0.98, L2H2 0.81, L2H4 0.63, L2H5 0.56… | [9, 11, 12, 25, 28, 29, 40, 41, 44, 48] |

#### Coreference cells (b), A4

| cell | bucket | n | s_W | B | primary | direct heads | readers | control | Δ direct | Δ R | Δ U | Δ control | Δ all heads | null arm (s_W → s_KO) | valid | category |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b_21 | 21 | 82 | 0.4512 | 0.935 | LM | L0H5,L2H5 | 4: L1H2,L2H1,L3H3,L3H5 | L0H1,L1H1,L2H4,L3H2 | 1.145 | 0.040 | 1.340 | 0.008 | 1.220 | 1.4122 → 1.4141 | yes | DIRECT-ONLY |
| b_62 | 62 | 67 | 0.3954 | 0.991 | LM | L0H5,L2H5 | 18 | L0H1,L1H0,L2H4 | 1.196 | 0.045 | 1.370 | 0.016 | 1.521 | 1.4122 → 1.4160 | yes | DIRECT-ONLY |
| b_125 | 125 | 70 | 0.5000 | 0.886 | LM | L0H5,L2H1 | 17 | L0H1,L1H0,L2H4 | 0.963 | -0.004 | 1.121 | 0.008 | 1.005 | 1.4122 → 1.4153 | yes | DIRECT-ONLY |
| b_205 | 205 | 66 | 0.9128 | 0.474 | VOID | L2H3 | 15 | L1H0,L2H5 | 0.011 | 0.021 | 0.027 | -0.157 | 0.817 | 1.4122 → 1.4178 | — | VOID |
| b_285 | 285 | 68 | 0.9017 | 0.485 | VOID | L2H3 | 13 | L1H0,L2H5,L3H0 | 0.023 | 0.086 | 0.107 | -0.129 | 0.778 | 1.4122 → 1.4186 | — | VOID |
| b_365 | 365 | 65 | 0.9800 | 0.406 | VOID | L2H3 | 12 | L1H0,L2H5,L3H0 | 0.019 | -0.019 | 0.001 | -0.073 | 0.747 | 1.4122 → 1.4180 | — | VOID |
| b_445 | 445 | 82 | 1.0992 | 0.287 | VOID | L2H3 | 6: L1H1,L1H4,L2H0,L2H1,L3H2,L3H3 | L1H0,L2H5,L3H0 | 0.033 | 0.029 | 0.064 | -0.083 | 0.281 | 1.4122 → 1.4151 | — | VOID |
| a4_json_v4 | None | 400 | 0.0383 | 1.348 | LM | L3H5 | 17 | — | 0.791 | 0.120 | 1.233 | — | 3.084 | 1.4122 → 1.4185 | no | VOID |

#### Slot-perturbation cells (c)

| cell | parent | P | class mix | B | rigid ds_P all / delimiter / letter | readers' mass on P (all) before → after | ds_Q | loose ds_P all | readings all / delimiter / letter | deciding | reported-only |
|---|---|---|---|---|---|---|---|---|---|---|---|
| c235_s1337_slots | c235_s1337 | [9, 12] | delim 1, letter 1 | 1.376 | 0.038 / 0.563 / 0.007 | 1.209 → 0.160 | 0.0013 | 0.0001 | MIXED / MIXED / MIXED | MIXED | no |
| c235_s1338_slots | c235_s1338 | [11, 12, 27] | delim 2, letter 1 | 1.368 | 0.539 / 0.288 / 0.105 | 0.918 → 0.093 | 0.0049 | -0.0001 | MIXED / MIXED / MIXED | MIXED | no |
| c235_s1339_slots | c235_s1339 | [9, 11, 12] | delim 2, letter 1 | 1.371 | 1.579 / 1.502 / -0.001 | 2.011 → 0.852 | 0.0024 | -0.0001 | CONTENT / CONTENT / POSITION | CONTENT | no |
| c55_s1337_slots | c55_s1337 | [9, 12, 27, 28, 43, 44, 46] | delim 4, letter 3 | 1.378 | 1.908 / 0.676 / 1.155 | 3.503 → 1.986 | 0.3898 | 0.0004 | VOID / VOID / VOID | VOID | no |
| c55_s1338_slots | c55_s1338 | [9, 11, 12, 27, 29, 43, 44, 46, 48] | delim 6, letter 2, digit 1 | 1.372 | 0.485 / 0.482 / -0.002 | 4.758 → 1.267 | 0.1231 | 0.0016 | VOID / VOID / VOID | VOID | no |
| c55_s1339_slots | c55_s1339 | [9, 11, 12, 25, 28, 29, 40, 41, 44, 48] | — | 1.375 | — / — / — | — → — | — | — | — / — / — | VOID | no |

#### Branches and anchors

- stratum a-55: **HALTED** (reason anchor FAILED; 1 of 3 cell(s) reported-only; forced_cells ['a55_s1337']; if_counted {'branch': 'DIRECT-ONLY', 'n_top': 2, 'n_non_void': 2}; non_forced {'branch': 'INCONCLUSIVE', 'reason': '1 non-VOID cell(s) < 2', 'n_non_void': 1})
- stratum a-far: **HALTED** (reason anchor FAILED; 3 of 3 cell(s) reported-only; forced_cells ['afar_119', 'afar_135', 'afar_151']; if_counted {'branch': 'INCONCLUSIVE', 'n_top': 2, 'n_non_void': 3}; non_forced {'branch': 'INCONCLUSIVE', 'reason': '0 non-VOID cell(s) < 2', 'n_non_void': 0})
- stratum b-long: **INCONCLUSIVE** (reason 0 non-VOID cell(s) < 2; n_non_void 0)
- stratum b-short: **DIRECT-ONLY** (n_top 3; n_non_void 3)
- stratum c-235: **RELAY-ONLY** (n_top 3; n_non_void 3)
- stratum c-235-slots: **MIXED** (n_top 2; n_non_void 3)
- stratum c-55-slots: **INCONCLUSIVE** (reason 0 non-VOID cell(s) < 2; n_non_void 0)
- anchor A1: **TAKES** (c235_s1337 TAKES)
- anchor A2: **FAILS** (a55_s1338 FAILS, a55_s1339 TAKES)
- anchor A3: **TAKES** (b_21 TAKES)
- anchor A4: **reported** (a4_json_v4 REPORTED)


**Context**: TP-79 (`task-packs/done/TP-79_*.md`; G-30 → TP-79, owner-confirmed re-derivations 1–10). 79-A instruments
(f69faf2; legacy outputs byte-identical), 79-B inventory + guards (all OK: provenance dates, split seeds, corpus sha256 vs
`run_manifest`) + WITH baselines (`config/tp79_baselines/`, 22 records) + FREEZE (3985d78), 79-C anchors, 79-D/E/F stages (CPU,
2026-11-12 01:00–03:15Z; cell JSONs under `outputs/tp79/cells/{anchors,a,b,c}/`, owner-local), 79-G this finding. Readouts: binding
= payload surprisal at ref_pos+1 from column ref_pos (F67) + the frozen probe's macro-AUROC; coref = class surprisal of the declared
type's openers at vp from column vp−1 (F54's site; openers per re-derivation 6). Knock-out = mean substitution (F67's mode) with the
SDPA-faithful hook, faithfulness gate 0.0 everywhere. n docs: 600 (v1 and 119–151 B), 241 / 259 (sepmix at ref 243 / 63), 65–82 per
coref bucket, 400 (A4), 200 (null arm). Pipeline fixes during the run, none touching a frozen constant: the stage-c cell order (slot
cells listed before their parents were skipped and resumed), an undrawable matched control written as VOID instead of a crash, and
the verdict's HALTED marking for forced strata.

**Why it matters**:
- **G-30's question is answered in the direction F102 predicted, with one correction.** G-30 asked whether the relay is THE in-window
  mechanism once a scaffold exists and whether the direct head is load-bearing only where no relay was learnable. On the
  scaffolded backbones the relay is the mechanism at every distance tested (3/3 seeds × 2 distances, the direct head a no-op at
  55 B) — F102 is general across its three seeds and both separations. On single-separation backbones the direct head is the
  carrier at 55 B (F62/F67 reproduced on every valid cell), and the "no scaffold ⇒ direct head" half of the hypothesis stops
  holding by 119–135 B (reported only: the direct head is NOT-NECESSARY there). So the clean statement is about the CURRICULUM:
  a scaffold selects the relay and demotes the direct head even at the shortest separation; without a scaffold the direct head
  carries only the shortest separation, and the partially-bound longer cells are carried by something the LM readout calls a
  reader set but the member knock-outs do not localise.
- **F56 is not re-read.** The coreference backbone binds through direct heads where it binds (21–125 B) and is too weakly bound at
  ≥ 205 B for a mechanism question under the frozen eligibility rule. The RELAY-PRESENT prior at ≥ 285 B could not be tested.
  A4 adds the first causal confirmation of F54's L3H5 attribution (Δ 0.79 nats on json_v4), VOID on validity for want of a
  control head.
- **Key-rename robustness (the realism question G-30 §3 attached to (c)): mixed.** Renaming the key letter costs ≤ 0.1 nats in
  every seed; rewriting the delimiter slots costs 0.3–1.5 nats; rewriting both lets two of three seeds re-route to other stamped
  slots and breaks the third. The relay is content-addressed to the delimiter structure around the tag and redundant across the
  many slots Layer 0 stamps — not to the key name. The inference-time read cannot say what a training-time rename would do
  (G-30 (d), untested).
- **D-20 leg (b), stated as the data allow (proposal, not an edit):** which hop predictive necessity gates is curriculum-dependent —
  hop 2 (the reader) on scaffolded backbones at both distances (rigid-only readers; the loose arm never moves), the direct head on
  single-separation backbones at 55 B. F62/F63's "predictive necessity gates the strength of a tag-reading head" is the
  single-separation 55 B case of a more general statement: it gates WHICHEVER route the curriculum built.
- **Method (pack-preregistration rule, extended).** The gates were re-derived per construction, so the readings are comparable
  across cells (re-derivation 1); the mechanism anchors were run before the sub-tests and one failed — on the CONTROL construction,
  not the hypothesis (G-30 §7's kill condition names "the instruments, not the hypothesis"). The exploratory per-head split shows
  which. Lesson rows: a per-layer control whose cardinality depends on the named set is not a fixed instrument; test the control on
  the anchor before freezing; a permissive mailbox criterion makes "R" mean "all later attention" on short documents — report the
  member knock-outs beside every set knock-out, as the pack required.

**Re-derivations vs the goldprint (verbatim from the pack, decided before any knock-out, trace or perturbation number; owner-confirmed):**

1. **The goldprint's NECESSARY gate cannot be met on any (a) cell.** G-30 §5 asks for rigid payload surprisal to rise from
   below 0.05 to at least 0.693 nats. F82's measured rigid baselines are 0.055 (119 B), 0.661 (135 B) and 0.884 (151 B)
   [verified, F82 table]. So no 119 B result could count, and 151 B already sits above the "necessary" bar before any
   knock-out. **Fix:** every gate is set relative to the cell's own baseline (§Pre-registration). At F102's baselines
   (s ≈ 0.01) the relative gates reproduce F102's absolute ones (0.69 / 0.21 vs 0.693 / 0.20).
2. **The goldprint's (a) anchor backbone no longer exists.** G-30 anchors (a) on "F67's own seed-1337 v1 backbone". That
   checkpoint, its loose twin and its seed-1337 probe were overwritten on 2026-06-30 by TP-57's keystone `--retrain`
   [verified: file dates 2026-06-30, `results/keystone_retrain_log.md` §F61; F67 was committed 2026-06-17]. The seed-1338 and
   seed-1339 v1 backbones are the originals [verified: dated 2026-06-12]. **Fix:** the direct-head anchor runs on seeds 1338 and
   1339 (F67 reference values 0.046 → 2.14 and 0.013 → 3.90). The seed-1337 file is used as a test cell, labelled
   "TP-57 same-recipe retrain".
3. **(a) gains a 55 B single-separation stratum.** F102's own follow-up (a) named F82's single-separation 55 B backbones, and
   F67's three v1 backbones are the only multi-seed single-separation binders on disk. The 119/135/151 B cells each exist for
   backbone seed 1337 only [verified on disk: the other `seed_133x` suffixes there are probe seeds]. F82's 167 B seed-1339 cell
   is the only other single-separation binder; it is added as a **reported-only** cell.
4. **The relay's "slot window" is defined by hop 1, not by adjacency.** G-30 says "determinant-adjacent slot window". Here the
   mailbox is instead the set of positions that actually read the determinant at a layer below the reader. This automatically
   excludes positions before the determinant, which causal attention cannot have stamped. Example: F102's seed-1337 L3H1 read
   byte 7, the quote BEFORE the tag at 8, and was not necessary on its own.
5. **Coreference slots do not sit at fixed positions.** In `json_v5_reachsweep` the type value is 3 or 4 letters, so the
   declaration's closing quote is at byte 12 for `str`/`int` and byte 13 for `bool`/`null` [verified on all 2,500 docs]. The
   `"f00"` key shifts by one byte to match, so position alone carries one bit of the type. **Fix:** the coref trace works in
   coordinates relative to the declaration and is stratified by type length. Binding's bytes 9/11/12/27 are NOT reused.
6. **Coref readout and its ceiling.**
   - The readout is class-level surprisal at the val opener: −ln of the summed probability of the declared type's openers.
     The openers are `str` → `"`, `null` → `n`, `bool` → `t`/`f`, `int` → digits 0–9; no `-` occurs [verified on the corpus].
   - It is read from query column vp−1 (F54's site).
   - The no-binding ceiling is ln 4, because the four types are balanced (612–641 docs each) [verified].
7. **No mechanism anchor exists on the coref construction.**
   - A **site/plumbing anchor** is the HALT gate for (b): knocking out every head at vp−1 must collapse the readout. This
     catches a wrong query column, which is the F62 query-site trap.
   - F54's direct head is knocked out on `json_v4_sepsweep` as a **reported** mechanism anchor. That backbone was also
     retrained by TP-57 on 2026-06-30 [verified], so the head is re-named by the frozen rule. L3H5 is NOT assumed.
8. **One category added: SERIAL.** This covers the case where the direct head and the relay set are each necessary on their own.
   The goldprint's rule left that case unclassified.
9. **(c)'s specificity control is symmetric.** G-30 perturbs "non-slot filler bytes", which are random letters and therefore
   in-distribution. Swapping the quotes in the slots is out-of-distribution. So the control instead substitutes bytes of the
   SAME class at non-mailbox structural positions. Delimiter-only and letter-only perturbations are reported separately; the
   letter swap (`f` of `"f0"`) is the key-rename realism case.
10. **The coref null arm** is F71's `json_v3_long_sl512_d192_l4_seed_1337`: the same seed and architecture, its own corpus, and
    it does not bind at ~285 B (F71: per-byte Δ ≈ 0) [on disk, dated 2026-06-06, before F71]. In (b) it plays the role the loose
    twin plays in binding.

**Status**: acted on. TP-79 → `task-packs/done/`; G-30 → `goldprints/done/` with its banner; no D-20 edit (the leg-(b) re-statement
above is a proposal); F56 not re-read; CLAUDE.md gains the control-cardinality / permissive-mailbox rows.

**Open question**:
1. **G-30 (d), the training-time rename.** The inference-time slot rewrite says the relay is delimiter-addressed and redundant; only a
   retrain with renamed keys says whether the readers re-form on new slots (one sepmix corpus with `"g0"`/`"g1"` keys, ≈ 6 GPU-min
   per seed).
2. **F102 open item 4 / the single-separation 119–151 B cells.** Reported-only here: the direct head is already dispensable at
   119–135 B without a scaffold and the member knock-outs do not localise a carrier. A pack with a FIXED one-head control and the
   relative gates would make these deciding; F82's 135 B cell is the natural anchor (RELAY-ONLY, Δ 2.14).
3. **The coref relay at long separation** needs a backbone that binds there (B ≥ 0.693); F56's sl512 json_v5 model does not under
   this readout. A scaffolded coref corpus (the F100 move on coreference) is the prerequisite.
4. **The A2 control construction.** Re-freeze with a one-head control (the same-layer least-mass head of the knocked-out set's
   largest member) and re-run (a) as deciding; the exploratory split predicts it would TAKE on both seeds (each single-head control
   ≤ 0.06 nats).

---

**Dated note — 2026-11-14 (TP-88 → F114): open item 1 CLOSED.** Retrained from scratch on the scaffolded corpus with every key letter renamed, all
three backbones rebuild the relay (RELAY-ONLY 3/3 at 235 B and at 55 B; the direct head not even named) through the same delimiter positions
{9, 11, 12, 27} (slot Jaccard median 0.50 at 235 B — RELAY-REFORMS at the bar; the reader heads are seed-specific). See F114.

**Dated note — 2026-12-07 (before publication): later findings narrow the curriculum sentences.** Two sentences above, that
the scaffold replaces the direct head's load-bearing role and that without a scaffold the direct head carries only the
shortest separation, describe the models read here. Since then: a single-separation model trained without a scaffold binds 235
B through one layer-0 head (F119, seed 1339); at 119 B one layer-0 head is necessary alone (F121); the mix gave a relay in 4
of 5 seeds, the fifth DIRECT-ONLY at 55 B (F123); and the RELAY-ONLY cells here read documents that start at byte 0 of the
window, where under a document shift the readers of seeds 1338 and 1339 are not necessary alone at many shifts (F122).
