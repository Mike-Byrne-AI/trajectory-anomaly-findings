### F79 — F78's marker-channel transfer is SUBSTANTIALLY local block-transition statistics: a same-locality n-gram floor reproduces ≥52% on real (98% on synthetic) → DEFLATE

**Observation**: F78's +0.349 marker-channel shuffle delta — the project's one positive mission deliverable
("trajectory STRUCTURE transfers to real CC traces") — never faced the project's same-locality baseline gate
(D-19 / F60 / F46 / F45). TP-48 applies it. A high-order byte n-gram (the F45 grammar-vs-local-statistics
instrument) fit on the **SAME data the LM saw** (`synthetic_v1_plus_aug`, the 94 LM-TRAIN sessions, FULL byte
stream — not marker-only), scored to per-byte surprisal (`NgramScorer.per_byte_surprisal`), and restricted to
the **same `byte_labels` marker mask the LM uses**, computes the marker-channel shuffle delta exactly as the LM
does (`tools/realism_recover.py --floor`). Same 20 real traces + synthetic_v1 reference, checkpoint
`lm_v1aug_seed_1337`, anomaly_seed 42. The LM positive control reproduced F78 byte-identical (+0.3488, 20/20).

| marker-channel shuffle Δ | REAL (n=20) | % of LM | | SYNTHETIC (n=17) | % of LM |
|---|---|---|---|---|---|
| **LM (F78)** | **+0.3488** (20/20) | — | | +0.3822 (17/17) | — |
| n-gram k=3 | −0.0000 (8/20) | 0% | | +0.0000 (9/17) | 0% |
| n-gram k=5 | +0.0498 (20/20) | 14% | | +0.0939 (16/17) | 25% |
| n-gram k=8 | +0.0633 (20/20) | 18% | | +0.2090 (17/17) | 55% |
| **n-gram k=12** | **+0.1806** (20/20) | **52%** | | **+0.3742** (17/17) | **98%** |

**Pre-registered rule** (written before the run, mirrors F57/F74): for the STRONGEST order, on REAL traces,
D_ng ≥ 0.50·D_lm (≈0.17) → REPRODUCES → DEFLATE; D_ng ≪ that → FLOORS → HARDEN. The strongest order k=12 gives
**+0.1806 = 51.8%** of the LM's +0.349 — over the line. **Verdict per the pre-registered rule: DEFLATE.** The
line is held as written (51.8% is marginal, but not moved post-hoc); two facts make the DEFLATE robust and
sharpen it past the binary:

1. **In-distribution, the marker signal is ~100% local.** On synthetic the k=12 n-gram reproduces **98%** of
   the LM's marker delta (+0.374 vs +0.382). A purely local model trained on the same data captures essentially
   ALL of the synthetic marker-channel shuffle signal. This is F42 ("shuffle preserves / breaks LOCAL `\n[`
   block-transition statistics") confirmed on the marker channel directly: the +0.38 is local block-transition
   statistics, not a non-local trajectory-grammar readout.
2. **The local fraction is a LOWER BOUND, and the delta is the REAL signal.** The reproduced fraction rises
   monotonically with order (0% → 14% → 18% → 52% on real; 0% → 25% → 55% → 98% on synthetic) and is still
   climbing at k=12 — a longer context would reproduce more. The high baseline at k=12 on OOD real data
   (marker mean_orig 4.87, near the 5.55-nat uniform fallback) does NOT inflate the delta: an unseen context
   scores the constant uniform 1/256 in BOTH orig and shuffled, contributing exactly 0 to the delta. So the
   +0.18 is genuine learned local-transition signal, and ≥52% is a floor on the local-reproducible fraction.

**The residual, refined**: on REAL (OOD) data the LM still carries ~2× the strongest local model (+0.349 vs
+0.181), where on synthetic the gap nearly vanishes (+0.382 vs +0.374). The LM's edge is LARGER off-distribution
— because a literal high-order n-gram's contexts span content bytes, which break when content goes OOD, while
the LM has learned a content-GENERALIZING version of the same block-transition grammar. So the LM's value-add
over local statistics on real traces is **generalization of a local grammar across the content distribution
shift, NOT non-locality.** What transfers is a (content-robust) local block-transition detector, not non-local
trajectory understanding.

**Context**: Eval-only, no training, no API, GPU (CPU-fine). `tools/realism_recover.py --floor` (additive flag,
default OFF → F78 output byte-identical; anti-regression verified — LM control reproduced +0.3488/20-of-20,
+0.0013 content). Floor reuses the existing `NgramScorer.per_byte_surprisal` (no new method needed; the earlier
audit's "NgramScorer lacks per-byte surprisal, add per_token_surprisal" premise was a mis-read — the method has
existed since TP-22/F45). New tests `tests/test_realism_floor.py` (8: n-gram floor readout finite + shares LM
eligibility + unfitted-guard; fit-corpus train-split restriction; the 48-A byte_labels ASCII verification).
**48-A**: the `byte_labels` marker/content split's documented ASCII assumption (`chars == bytes` within the
`[tag]`) was VERIFIED correct — 5037 markers across real + synthetic + train corpora, 0 violations — so it is a
documented assumption that never fires, NOT a bug; the optional non-ASCII hardening was skipped-and-recorded
(surgical discipline). Marker mask includes the `[tag]` tool-NAME bytes (F77's OOD channel), but BOTH the LM
and the floor are restricted to the identical mask, so the name channel leaks into both equally and does not
bias the comparison. Same corpus as F77/F78 (`data/realism_check/real_v1.jsonl`, 20 faithful real traces,
gitignored). Fit corpus `data/synthetic_v1_plus_aug.jsonl` restricted to the checkpoint's `train_session_ids`.

**Why it matters**: F60 is the precedent that made this gate mandatory — a new readout must beat the strongest
same-locality baseline before "more than local statistics" is allowed (F60: a single raw uppercase-run feature
TIED the secrets model at 1.0). F78 had the exact next-walk-back signature (a positive `[probable]` unlock, n=20
< F6, single seed/checkpoint, shuffle-only, no same-locality floor), and the project's measured error model is
"fast-confident-then-deflate" (F23→F24, F30→F32, F44→F45, F74→F75). The floor confirms the pattern: F78's
"trajectory grammar transfers" re-scopes to **"a (content-generalizing) LOCAL block-transition detector
transfers"** — substantially F42/F2/F31, not non-local trajectory understanding. This re-collapses the optimistic
pole toward the project's central content-novelty result. The honest residual (the LM's content-generalization
edge on OOD data) is real but is generalization-of-local-grammar, not evidence of non-local readout. F78 still
stands as a TRUE positive (the structural channel DOES carry transferable, sign-unanimous signal where the
whole-session mean dilutes it — the F49/F59 readout-geometry lesson holds); what changes is the INTERPRETATION
of what that signal IS.

**Consequence for the synthesis layer (NOTE for TP-50 / NEXT_LEGS — NOT edited here, append-only discipline)**:
RESULTS.md §4/§5 and the glossary present F78 as "trajectory grammar usefully transfers"; that should carry the
F79 qualifier (the marker signal is ≥52%-local on real, ~100%-local on synthetic; the LM's edge is
content-generalization of a local grammar). The forward chapter's "structural concept sensors"
(`docs/NEXT_LEGS_2026-06_ensemble_orchestrator.md`) are, consistent with F60, local-pattern detectors — the
ensemble premise is unchanged but its framing as "non-local trajectory understanding" is not supported by F79.
Do not edit those docs here.

**Status**: acted on — TP-48 (the deep-review #1 follow-up). **DEFLATE per the pre-registered rule.**
**[probable]** — the synthetic 98% reproduction is decisive; the real 52% is marginal (right at the
pre-registered 50% line) and order-dependent, and carries every F78 caveat: n=20 < F6 floor, a per-channel
DELTA not an AUROC (gate contract), single anomaly seed, single checkpoint, shuffle-only. The order sweep
stopped at k=12 (still rising → 52% is a lower bound; a higher order is untested). No prior finding edited
(F77/F78 stand as written; this finding records the gate outcome).

**Open question**: (1) The local fraction on real is still rising at k=12 — a k∈{16,20} sweep would bound how
much of the +0.349 is local-reproducible (it may approach the synthetic ~100%). (2) The LM's ~2× OOD edge is
attributed to content-generalization of a local grammar; a frame-only readout (exclude the tool-name span) +
a position-resolved readout (first-byte-after-tag) would test whether the residual is a sharper local
transition or genuinely longer-range. (3) Shuffle only; other structural anomalies on the marker channel
(block_content_rotate, tool_result_mismatch) are untested against this floor. (4) n=20, single seed/checkpoint
(carried from F78). Cites F78 (the result gated), F77 (the transfer gate), F60 (the same-locality-floor
precedent), F46 (discriminative-baseline-of-same-locality), F45 (the high-order n-gram instrument), F42
(shuffle byte-local block-transition signal), F2/F31 (content-novelty central result), F6 (small-n floor),
TP-48.

**Dated note — 2026-12-07 (before publication): the extrapolation was measured.** The expectation above that a longer context
would reproduce more was refuted by F92: the plain n-gram's share falls to 23.5 % of the LM's delta at k = 16 and 1.3 % at k =
20, because its seen-context coverage collapses on real traces. The lower bound of 52 % stands; a backoff n-gram tightened it
to 59 % (F95), and the full-context scorer to 63 % (F112-addendum).
