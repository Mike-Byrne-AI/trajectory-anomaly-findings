### F112-addendum (2026-11-13) — TP-87: the realism arm (F78 / F79 / F95) re-read under the full-left-context scorer. **DEFLATE-STANDS, and the local lower bound TIGHTENS: ≥ 59 % → ≥ 63 %.** With every byte given its full 255-byte left window, the real marker-channel shuffle delta FALLS 5–7 % on all three anomaly seeds and both masks (seed 42 full **+0.3488 → +0.3256**, 20/20; 43 +0.3227 → +0.3054; 44 +0.3230 → +0.3073; frame −3.7 … −5.3 %), the backoff floor is scorer-independent (k = 12 +0.2062), so the local share rises 0.591 → **0.633** (0.635 / 0.651; frame 0.644–0.649). F112's direction prediction — "the LM side would rise a few percent, the ≥ 59 % bound would loosen slightly" — is REFUTED on real traces: the mean-128-byte chunked scoring had been INFLATING the LM's real marker delta, not handicapping it. The ALL-bytes delta is unchanged (+0.006); the real CONTENT channel's original mean is HIGHER under full context (5.155 vs 5.008 nats/byte, +2.9 %). Filed as an addendum by the frozen rule (no class changes; the LM moved < 10 %).

**Arm**: `findings/realism_transfer/` (F112 open question 1; the F77–F79 / F92 / F95 rig). Task pack `task-packs/done/TP-87_realism_arm_under_sliding_scorer.md` (owner approval 2026-11-13: "do any finish up experiments"). **GPU scoring only; no training, no API; owner-local real traces (gitignored).** Pre-registration: `config/tp87_frozen.json` — rules, primary readout, bars, predictions and the filing rule committed as RULES_FROZEN (444911f) before any sliding number; the chunked reproduction added as ANCHORED (6989708) after the gate. Instrument `tools/tp87_realism_sliding.py` (gate / anchor / read / verdict; `realism_recover.py` untouched, its `_channel_deltas` is the one delta body for both readouts, F79's same-mask symmetry); results `outputs/tp87/{gate,verdict,read_seed*}.json` (gitignored). Append-only: F78, F79, F95, F112 are not edited.

**Observation.** Same rig as F78/F79/F95: checkpoint `lm_v1aug_seed_1337`, the 20 real traces (22–384 KB, median 235 KB), `synthetic_v1` as the reference (17 eligible), the Witten-Bell backoff floor fit on the checkpoint's 94 train sessions and read at k = 8 / 12 / 20 on the identical byte mask.

*Gate (the driver's CHUNKED path, seed 42, full mask):* real marker +0.3488 (20/20), all +0.0062, content +0.0013; synthetic +0.3822 (17/17); floor k = 12 +0.2062, k = 8 +0.0683 — every F78/F95 number within 5e-5 nats (GPU vs the findings' CPU; D-23). PASS → anchored, chunked share 0.591.

| seed / mask | LM marker chunked → sliding (sign) | floor k = 8 / 12 / 20 | share k = 12 chunked → sliding | LM all Δ | content Δ | content orig chunked → sliding |
|---|---|---|---|---|---|---|
| **42 full (primary)** | +0.3488 → **+0.3256** (−6.6 %; 20/20) | +0.068 / **+0.206** / +0.068 | 0.591 → **0.633** | +0.0063 | +0.0019 | 5.008 → **5.155** |
| 43 full | +0.3227 → +0.3054 (−5.4 %; 20/20) | +0.061 / +0.194 / +0.065 | 0.601 → 0.635 | +0.0061 | +0.0021 | 5.008 → 5.155 |
| 44 full | +0.3230 → +0.3073 (−4.9 %; 20/20) | +0.068 / +0.200 / +0.066 | 0.619 → 0.651 | +0.0060 | +0.0018 | 5.008 → 5.155 |
| 42 / 43 / 44 frame | −5.3 / −4.5 / −3.7 % (20/20) | k = 12 +0.267 / +0.252 / +0.259 | 0.644 / 0.649 / 0.648 (max over k 0.665–0.672) | — | — | 5.013 → 5.161 |

Where the fall comes from: the ORIGINAL marker bytes read the same under both scorers (real orig marker mean 1.996 sliding vs 2.003 chunked), so the delta shrinks because the SHUFFLED marker bytes read easier with full context (2.322 vs 2.352 nats) — a misplaced block tag is a little less surprising when the model can see more of what precedes it, and the sign stays 20/20. Synthetic reference marker: +0.3822 → +0.3565 (−6.7 %), +0.4237 → +0.4259, +0.3633 → +0.3616. The floor's effective order at real marker bytes 7.28 of 12 (unchanged — scorer-independent). Seeds 43/44 re-corrupt the same 20 traces (n stays 20; no pooled test).

**Verdict (frozen rule, seed 42 / full / k = 12): share 0.633 ≥ 0.50 → DEFLATE-STANDS; |LM move| 6.6 % ≤ 10 % → addendum.** Both spread seeds stand (0.635 / 0.651); the frame mask stands (0.644–0.649). Predictions: P1 hit (gate), **P2 MISS** (the LM fell; predicted a 0–10 % rise), **P3 MISS** (share 0.633 lies above the predicted [0.50, 0.59] — STANDS held, the range did not), P4 hit (real content original mean higher under sliding, as the one-session pilot read).

**Why it matters.**

1. **F79/F95's lower bound tightens.** The deflation of F78 — "a content-generalizing LOCAL block-transition detector transfers; ≥ 59 % of the marker signal is reproduced by a ≤ 12-byte local model" — now reads **≥ 63 %** (k = 12; 0.633–0.651 across seeds, 0.644–0.649 with the tool-name span excluded). The LM's real-data edge over the strongest local floor is 1.5× rather than 1.7×. The closing synthesis §4/§6 citations of the 59 % figure should be read as 63 %.
2. **F112's "why it matters 3" was an imagined direction, and it was wrong on real data.** F112 argued from the synthetic header cells (where full context raised the LM 1–8 %) that the realism numbers would rise a few percent. On 235-KB real traces the opposite happened on all three seeds and both masks. The chunk geometry does not simply handicap the LM: short-context chunk starts make a MISPLACED tag read more surprising than it does with full context, so the chunked delta was inflated. Direction ≠ magnitude, and a direction does not carry across data sets — the pitfalls row for F112 now says so.
3. **Content under full context reads 2.9 % MORE surprising.** On the real traces the model's content surprisal rises from 5.008 to 5.155 nats/byte when every byte gets its full window — the same sign the pilot read on one session. Short chunk starts, where the model predicts from near-nothing, are closer to a byte-unigram prior and are *safer* on OOD content; a full window lets the model commit to continuations that real content does not follow. That mechanism is a hypothesis (no test here); the measurement is the sign and size. It also means F77/F80's "≈ 5 nats/byte OOD-saturated content" numbers were slightly LOW at the scoring readout, not high.
4. **Nothing in the realism arm changes class.** F78 positive (20/20 everywhere), F79 DEFLATE, F95 Gate-1 HALT on the range dial — all stand; only the bound's number moves, in the deflating direction.

**What this does NOT show.** One checkpoint (F78's single-checkpoint rig), 20 traces from one owner, three anomaly seeds re-corrupting the same traces; the frame-mask shares and the max-over-k shares are reported, not deciding; the content-channel mechanism is untested; the k = 20 floor's share (0.21 full / 0.67 frame) is the F95 λ-over-trust pattern, not a range read.

**Status**: acted on — TP-87 executed in full on the GPU (2026-11-13; gate 891 s, read 1,749 / 900 / 900 s per seed, every scored text cached under `outputs/tp87/cache/`); pack → `task-packs/done/`. `tools/tp87_realism_sliding.py --verdict` re-derives the branch from the read JSONs (CPU); no `verify_finding` entry (the F106-addendum precedent). Index row + arm bullet; CLAUDE.md pitfalls row and code map; RUNS block; closing synthesis dated note; HANDOFF.

**Open questions**: (1) the content-channel mechanism — read the per-position surprisal profile within a chunk on real content (does the rise concentrate at positions > 128?) and on synthetic content (does it appear at all?); CPU, minutes on the cached tensors; (2) whether F80's in-distribution real LM (trained ON real traces) shows the same content rise under full context — if not, the rise is an OOD effect; (3) the per-trace spread of the marker move (all 20 fell, or a few large ones?) — the cached tensors answer it.

**Citations**: F112 (the scorer correction this measures on real data; its direction prediction refuted), F78 (the +0.3488 reproduced to 5e-5 and re-read), F79 / F95 (the DEFLATE and its lower bound, ≥ 52 % → ≥ 59 % → ≥ 63 %), F92 (coverage discipline — the floor is unchanged here, so coverage is not in question), F77 / F80 (the content-saturation numbers, slightly low at the chunked readout), F6 (n = 20: deltas and signs, no AUROC), D-23 (tolerance + rank, not bit-identity), D-3 (the NaN-at-boundary convention the chunked scorer implements).

---

**Post-filing descriptive reads (2026-11-13, same session; appended, not edited in — open questions 1 and 3 above, read off the cached `outputs/tp87/cache/` tensors on CPU, no new scoring; descriptive, not pre-registered, no class moves).**

*OQ3 — the per-trace spread of the marker move (seed 42, full mask).* The mean fall is not uniform: the sliding marker delta is LOWER than the chunked one on **13 of 20** traces (median move −0.017 nats, relative median −4.9 %), with the mean carried by a few large falls (−0.150 / −0.074 / −0.069 / −0.066 on four traces, −26 % to −19 %) while **7 of 20 traces RISE** (+0.001 … +0.031, up to +9.2 %). Every trace stays positive (20/20 under both scorers). So "falls 5–7 %" above is a statement about the mean over traces; per trace the scorer correction is two-sided with a negative centre.

*OQ1 — where the content rise lives: the position-in-chunk profile of ORIGINAL texts (mean surprisal of CONTENT bytes at position i mod 256 under the chunked scorer vs the same bytes under sliding; positions 1–255 of each text's FIRST chunk are identical under both scorers by construction — ≈ 0.1 % of real bytes, ≈ 10 % of synthetic, which dilutes the synthetic rows toward 0):*

| position in chunk | REAL chunked → sliding (20 traces) | SYNTHETIC_v1 chunked → sliding (17 eligible) |
|---|---|---|
| [1, 8) | 3.819 → 5.165 (**+1.346**) | 1.463 → 0.242 (**−1.220**) |
| [8, 20) | 4.458 → 5.146 (+0.687) | 0.639 → 0.353 (−0.286) |
| [20, 64) | 4.893 → 5.161 (+0.268) | 0.151 → 0.140 (−0.011) |
| [64, 128) | 5.060 → 5.148 (+0.088) | 0.078 → 0.114 (+0.035) |
| [128, 256) | 5.13–5.16 → 5.16 (+0.004 … +0.031) | 0.07–0.09 → 0.09–0.11 (+0.02) |
| all positions ≥ 1 | 5.010 → 5.156 | 0.163 → 0.128 |

The whole +2.9 % content rise sits in the first ~64 bytes of each chunk — exactly the positions where the chunked scorer predicts from near-nothing — and it has the **opposite sign in-distribution**: on synthetic content the first bytes of a chunk are the HARDEST under the chunked scorer (1.46 nats, no context) and the easiest with full context (0.24), while on real content the same positions are the EASIEST under the chunked scorer (3.82) and read 5.17 with full context. Reading: with no context the model's prediction is close to a byte-marginal prior, which on OOD content is *safer* than its full-context conditionals (the model commits to continuations real content does not follow); in-distribution the conditionals are right and context helps. The profile is the shape the hypothesis predicted on both data sets; it is still a hypothesis about mechanism (no intervention — e.g. no comparison against a fitted byte-unigram at those positions), and it is one checkpoint. `[probable]` for the shape; `[imagined → testable]` for the mechanism.

*Marker bytes, same profile (originals):* real markers at chunk positions < 20 read HARDER with full context (+0.31 / +0.37) and at positions ≥ 64 slightly EASIER (−0.06), netting to the unchanged original mean reported above (2.030 → 2.023); synthetic markers read easier everywhere early (−0.16 / −0.05). So the real marker channel carries the same early-position OOD signature as content, at a smaller size — consistent with the marker bytes being partly content (the tool-name span, F77/F95) and partly frame.

*Consequence for the F77/F80 numbers:* the realism arm's "real content ≈ 5 nats/byte" was a chunked-scorer mean; at full context it is 5.16 (F77's whole-session OOD-saturation conclusion unchanged). These reads add no open question beyond the mechanism test named in OQ1 (a byte-unigram comparison at early chunk positions; CPU, minutes).

---

**Dated note — 2026-11-14 (TP-89 → F115): open question 2 MEASURED.** The F80 real-trained LM on its 14 held-out real sessions is FLAT under the
sliding scorer — content original mean −0.59 % / −0.01 % / −0.48 % (3 seeds) — so the +2.9 % rise above is OOD-specific and full context does not
help a model on its own real distribution either; its shuffle-MARKER delta falls 26 % / 24 % / 7 % (still 14/14), a larger chunked-scorer
inflation than the 5–7 % measured here for the synthetic LM. See F115.
