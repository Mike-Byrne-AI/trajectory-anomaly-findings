### F115 — TP-89 (readout closers, no training): the trained d192 backbone adds NOTHING beyond the call-line char bag (the event backbone MARGINAL); the F112 "repeat penalty" is a LATER-DISPLACEMENT penalty that needs neither a visible twin nor a repeat; the real-trained LM's content surprisal is FLAT under full context (its marker delta falls a quarter)

**Observation** (three pre-registered sub-tests, `config/tp89_frozen.json` RULES_FROZEN before any number; every anchor reproduces its
parent to 0.0; 2026-11-14):

1. **89-A, char₁ ⊕ trained-backbone state, nested protocol (F107 OQ4) → NOTHING (primary R3), MARGINAL (secondary R2).** The sparse
   path with no dense block reproduces the stored nested char₁ OOF (0.7857 denial-free) with max |Δp| = 0.0 on every fold. Byte backbone
   R3 @ 256 B: paired denial-free gain +0.0088 [+0.0049, +0.0121], +0.0098 [+0.0067, +0.0128], +0.0097 [+0.0048, +0.0143] (backbone seeds
   1337/1338/1339; joint head 0.7945–0.7955) — every CI clears 0, every point gain sits under the 0.01 "nothing beyond" edge; within-session
   positive-weighted +0.0044 to +0.0057. Control (state permuted within fold): −0.0041 / −0.0033 / −0.0041, "nothing beyond" 3/3. Event
   backbone R2 @ 256 events: +0.0146 [+0.0088, +0.0196], +0.0136 [+0.0083, +0.0183], +0.0129 [+0.0070, +0.0177] → MARGINAL 3/3 (joint head
   0.7986–0.8004; within-session +0.007 to +0.009) — the size the 1.5 B frozen LM reached in F106 (+0.014).
2. **89-B, overlap dose and copy reach under the sliding scorer (F113 OQ1/OQ2) → dose INCONCLUSIVE / SPAN-LOCAL; reach INCONCLUSIVE by
   the frozen rule, PERSISTS on the raw column; exploratory relocation cells resolve the mechanism.** Anchors: D0 = TP-86 `insert_unseen`
   and R0 = TP-86 `loop` rows reproduced with max |Δ| = 0.0; the backoff floor's tail is 0.0 on every row of every cell.
   - Dose, USE-block tail (n 18 per seed, medians, drift-adjusted): D0 +0.013 / +0.002 / +0.015; D1 +0.163 / +0.026 / +0.084 (sign 0.94 /
     0.67 / 0.78); D2 +0.019 / +0.004 / +0.009. D1 breaks the monotonicity clause (D2 < D1 in 3/3) → INCONCLUSIVE. **D1 is a construction
     confound:** prepending only the USE block puts a `[tool_use]` directly after another `[tool_use]`, one of F109's frame violations;
     its elevation is the broken alternation, not overlap. RESULT-block tail flat at every level (|median| ≤ 0.019; signs 0.11–0.56) →
     SPAN-LOCAL. The two clean points, D0 (no overlap) and D2 (the full pair repeated at the site), differ by ≈ +0.01 nats/byte at the
     pair level (means +0.008 / +0.011 / +0.014 vs +0.022 / +0.033 / +0.018).
   - Reach, drift-adjusted tail pooled over R0–R2 per seed: VISIBLE (twin byte inside the 255-B window; n 17) +0.053 / +0.082 / +0.055
     (sign 1.00 / 1.00 / 0.88); INVISIBLE (n 26) +0.074 / +0.067 / +0.032 (0.88 / 0.85 / 0.62) → seed 1339 fails both clauses → INCONCLUSIVE.
     **Disclosed sign deviation:** the frozen adjustment copied TP-86's rule (written for a copy displaced EARLIER); the reach copies sit
     LATER, so for the two seeds with negative drift (−0.020 / −0.029 per pair) the subtraction points the wrong way. RAW invisible medians
     +0.074 / +0.083 / +0.042 (0.88 / 0.92 / 0.92); correctly signed +0.074 / +0.091 / +0.056 (0.88 / 0.92 / 1.00) — PERSISTS by the rule's own
     thresholds on either column. Inside INVISIBLE: PARTIAL (the original's suffix still in the window, n 19) +0.098 / +0.093 / +0.061 vs NONE
     (nothing of the original in reach, n 7) +0.041 / +0.058 / +0.010 (signs 1.00 / 1.00 / 0.86). Within R0 itself the 7 long pairs whose twin is
     out of reach read +0.071 / +0.091 / +0.046 vs +0.053 / +0.082 / +0.055 for the 17 whose twin is visible.
   - **Exploratory relocation (post-hoc, `--stage explore`, reported only):** pair i MOVED later with NO twin left behind (X1 after the
     next pair, n 17; X2 n 2): +0.083 / +0.075 / +0.026 (sign 0.84 / 0.95 / 0.89) — the same values as the copy cells R1 (+0.083 / +0.066 /
     +0.026). The NEXT pair j moved BEFORE pair i (the same two pairs inverted, earlier placement, no twin, n 17): −0.002 / −0.008 / −0.001
     (sign 0.41 / 0.41 / 0.47). Pair i moved earlier was possible on 2 traces only (below the F6 floor).
3. **89-C, the F80 real-trained LM on its 14 held-out sessions, chunked vs sliding (F112-addendum OQ2) → FLAT.** Gate: the chunked path
   reproduces F80's table exactly (marker +0.0932 / +0.1007 / +0.0831, 14/14; content +0.0004 / +0.0002 / +0.0006 with 9 / 9 / 11 positive).
   Content ORIGINAL mean chunked → sliding: 1.5744 → 1.5651 (−0.59 %, 14/14 sessions fell), 1.5712 → 1.5711 (−0.01 %, 5/14 fell), 1.5586 →
   1.5511 (−0.48 %, 14/14 fell) — every |change| < 1 % → FLAT (prediction CONTENT-FALLS refuted; the OOD rise of the addendum does not appear
   in-distribution). Beside it: the shuffle MARKER delta falls under full context, +0.0932 → +0.0691 (−26 %), +0.1007 → +0.0762 (−24 %),
   +0.0831 → +0.0771 (−7 %), still 14/14; the CONTENT shuffle delta stays tiny but becomes sign-consistent, +0.0004 → +0.0007 (13/14),
   +0.0002 → +0.0005 (14/14), +0.0006 → +0.0009 (14/14), vs the pre-registered n-gram content floor +0.0002 (F80).

**Context**: `tools/tp89_readout_closers.py`; 89-A on the TP-82 cached features (`data/tp78/backbones/{R3,R2}_d192_l4_h6_c256/f*_s*_features.npz`)
with the k = 1 char TF-IDF cache on L rebuilt under its pinned name `T1_main_call_ef5adb587cc0` (`tools/tp77_floors.py --rows-file … --r1-k-events 1
--window-bytes 256,1024,4096 --window-events 6,256 --features-dir data/tp78/features`; the window flags are part of the cache key — a first rebuild
without them produced a different directory), `tp78_reread.fit_joint_fold` with alpha_for(r1_l2, L2_DENSE 0.1), bootstrap B 1000 / seed 0 from
`config/tp78_frozen.json`; 89-B on P_val (24 traces), anomaly seed 42, LM seeds 1337/1338/1339 (`lm_v1aug`), `sliding_surprisal`, HEAD 20 B,
TP-86's rule constants, the backoff floor fit on the LM-train sessions read at k = 8/12/20; 89-C on `outputs/real_lm_seed_{1337,1338,1339}`,
`data/real_train_v1.jsonl` val_session_ids (14, shared by the three seeds), anomaly seed 42, mask full, per-text cache `outputs/tp89/cache/`.
Outputs `outputs/tp89/` (complement/, dose_seed*.json, reach_seed*.json, explore_relocate_seed*.json, real_lm_seed*.json, verdict.json).
Eligibility probe (structure only, before freezing): dose 18; reach VISIBLE 17 / INVISIBLE 26 pooled per seed.

**Why it matters**:
- **The real-label arc's last open margin is closed.** A 1.9 M-parameter transformer trained in-distribution on the archive's own bytes
  adds +0.009 to +0.010 to the call-line character bag — real (CIs clear 0, control negative) and below the pre-registered edge; the event-level
  twin adds +0.013 to +0.015, equal to what a frozen 1.5 B LM added (F106). The complementarity of learned sequence models on this label is
  bounded at ≈ +0.01 to +0.015 AUROC whatever their size or provenance; the F105–F107 class does not move.
- **F112's "repeat penalty" is re-read.** It is not copy recognition: it survives when the original is entirely outside the window, and a pair
  MOVED later with no copy at all reads identically. It is not order inversion per se: the same two pairs inverted by moving the LATER pair
  earlier read ≈ 0. It is a LATER-DISPLACEMENT penalty — a tool-call pair whose dependent successor (the edit after the view, the test after
  the edit) now precedes it in the window reads +0.03 to +0.08 nats/byte higher on its content bytes, a mid-range (one pair back, ≤ 255 B)
  context readout the 20-byte floor cannot make by construction. F113's REPEAT-SPECIFIC classification stands as measured (the unseen pair
  placed near its predecessor was in its natural order) but its "repeat" label does not; F112's "no induction discount" stands.
- **The OOD content rise is OOD-specific, and full context does not help a model on its own real distribution either.** The in-distribution
  LM's content surprisal is flat to within 0.6 % between 128 B of mean context and 255 B; what the longer window changes is the MARKER delta,
  which falls a quarter — F80's +0.09 marker control was a quarter chunked-scorer inflation, as F112-addendum found for the synthetic LM on real
  traces (−5–7 %). The content shuffle delta turns sign-consistent under full context but stays within 5× the n-gram content floor.

**Status**: acted on — TP-89 DONE 2026-11-14 (pack → done/). Dated notes appended to F107 (OQ4 measured), F113 (the mechanism re-read) and
F112-addendum (OQ2 measured). `[verified]` numbers; `[probable]` readings. A pitfalls row for the two construction lessons (block-granular
partial prefixes break the use/result alternation; drift corrections carry a displacement-direction sign).

**Open questions**: (1) the confirmatory later-displacement cell — pair i placed after an UNRELATED later pair vs after its own dependent
successor, pre-registered, to separate "dependency inverted" from "placed later"; and the same on the 20 real traces; (2) a per-head
cumulative ladder is the companion for the layer result in F114, not this finding; (3) whether the event backbone's +0.014 and the frozen
LM's +0.014 are the SAME information (a joint head over both would say; cheap, CPU); (4) the sign-consistent content delta under full
context (13–14/14 at +0.0005–0.0009) — a within-5×-floor effect that F80 read as chance under the chunked scorer; a longer-window real LM
would say whether it grows.

**Citations**: F107 (OQ4 closed), F106 (the A2 complementarity rule and the +0.014 reference), F104 (nested char₁ and the dilution lesson),
F112 / F113 (the penalty re-read; their anchors reproduced to 0.0), F109 (the frame violations D1 fell into; dependency inversion), F80 (the
real LM, its table reproduced exactly), F112-addendum (OQ2 closed), F79 / F95 / F42 (the local floor; its tail is 0 by construction here),
F6 (n < 10 → signs and deltas; the earlier-relocation cell at n 2 is not read), F61 (verify the anchor TAKES), D-23 (tolerance + rank, not
bit-identity), D-20 (untouched).

**Dated note — 2026-12-07 (before publication): a misattributed number, and the status of the mechanism.** At lines 12 and 55
this file gives the +0.014 joint-head gain of F106 to a 1.5 B frozen LM. In F106 that gain, +0.0135, is Qwen3-0.6B's; the 1.5
B model (Qwen2.5-1.5B-Instruct) added +0.0095. F107's dated note of 2026-11-14 repeats the same attribution. The
later-displacement reading of the repeat penalty rests on exploratory relocation cells read after the frozen dose and reach
verdicts came back INCONCLUSIVE (F116 notes this). The headline's "falls a quarter" holds for two of the three seeds; the
third fell 7 % (+0.0831 to +0.0771).
