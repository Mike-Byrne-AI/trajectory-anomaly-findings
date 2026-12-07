### F78 — A structure-restricted readout RECOVERS the real-trace trajectory signal: marker-channel shuffle delta transfers at near-synthetic strength (F77's dilution mechanism confirmed)

**Observation**: F77 left open whether the structural shuffle signal — buried to +0.006 nats in the
whole-session mean on real CC traces — is RECOVERABLE with a non-diluting readout (the F49→F59 move). It is.
Decomposing the per-trace shuffle delta BY CHANNEL (`tools/realism_recover.py`: aggregate mean surprisal over
ALL bytes vs structural `[tag]` MARKER bytes vs CONTENT bytes, orig-vs-shuffled), on the same 20 real traces +
synthetic_v1 reference, checkpoint lm_v1aug_seed_1337, anomaly_seed 42:

| channel | REAL Δ (shuffle) | pos/elig | median \|Δ\| | | SYNTHETIC Δ | pos/elig |
|---|---|---|---|---|---|---|
| all bytes | +0.0062 | 19/20 | 0.0064 | | +0.1451 | 17/17 |
| **MARKER** | **+0.3488** | **20/20** | 0.3445 | | +0.3822 | 17/17 |
| CONTENT | +0.0013 | 13/20 | 0.0030 | | +0.1011 | 17/17 |

Two facts make this decisive:
1. **The structural signal transfers almost intact.** The MARKER-channel shuffle delta on REAL traces
   (+0.349, 20/20 UNANIMOUS) ≈ on SYNTHETIC (+0.382, 17/17). The model's learned block-sequence grammar —
   a shuffled trace puts block tags in implausible positions (e.g. a `[tool_result:X]` not preceded by its
   `[tool_use:X]`), raising surprisal AT the marker — generalizes off-distribution at near-synthetic strength.
2. **F77's mean-dilution mechanism is CONFIRMED.** On real data the CONTENT channel is DEAD to shuffle
   (+0.0013, 13/20 ≈ coin-flip) because content is already saturated at ~5 nats and cannot get *more*
   surprised. The whole-session mean (+0.006) is the 99%-content mass dragging the marker signal (+0.349, 1%
   of bytes) down to ~0 — the F49/F59 dilution, now isolated on real traces. On synthetic the content channel
   still carries signal (+0.101) because content is in-distribution, so its whole-session mean stays healthy
   (+0.145); the divergence between real and synthetic is ENTIRELY in the content channel, NOT the structural one.

So a structure-restricted (non-diluting) readout RECOVERS the trajectory signal on real data: ~56× the
whole-session delta, unanimous in sign, matching synthetic. This is the project's closest thing to a positive
deliverable on the mission question — the model's learned trajectory grammar does usefully transfer to real CC
traces when read out off the structural channel rather than the diluting whole-session mean.

**Context**: Eval-only, no training, no API, GPU (CPU-fine). `tools/realism_recover.py` (new; reuses the gate's
verified loader + `shuffle_anomaly` + `byte_labels`; the testable units `channel_means` / `byte_labels` /
`render_session` are covered by `tests/test_realism_tools.py`, 11 tests). Same corpus as F77
(`data/realism_check/real_v1.jsonl`, 20 faithful real traces, gitignored). Checkpoint
`outputs/lm_v1aug_seed_1337/checkpoint.pt`; reference `data/synthetic_v1.jsonl`.

**Why it matters**: Together F77+F78 give the honest, complete answer to "does synthetic learning transfer to
real traces?" — (F77) trajectory STRUCTURE transfers / CONTENT novelty dominates the naive metric; (F78) and
the structural signal is RECOVERABLE with the right readout, at near-synthetic strength. It is the third
consecutive vindication of the read-it-out-at-the-right-place discipline (F46→F59, F43→F49, and now the
whole-session→marker-channel move on real data): a "weak/dead" signal under the native aggregator is a
READOUT-GEOMETRY limit, not an absence. The mechanism is content-independent (block-sequence plausibility at
the tags), which is exactly why it survives the content distribution shift that kills the whole-session mean.

**Status**: acted on — TP-24 follow-up (no pack; user-requested after F77). Answers F77 open question #3
(recoverability) AFFIRMATIVELY. **[probable]** — 20/20 unanimous and ≈ synthetic is a strong qualitative
signal, but n=20 < F6 floor, a per-channel DELTA not an AUROC (gate contract), single anomaly seed, single
checkpoint, shuffle-only (the byte-local structural anomaly). No prior finding edited.

**Open question**: (1) The marker channel includes tool-NAME bytes (F77's OOD component); the +0.349 delta is
[probable] frame/transition-driven not name-driven (synthetic, with in-distribution names, shows the same
+0.382), but a frame-only readout (exclude the name span) would isolate it cleanly. (2) Still a MEAN over
marker bytes — a per-position max / boundary-transition readout (first-byte-after-tag) might sharpen it
further. (3) Shuffle only; whether other structural anomalies (block_content_rotate, tool_result_mismatch)
recover on the marker channel is untested. (4) n=20, single seed/checkpoint — a multi-seed shuffle + a second
checkpoint would firm the magnitude. (5) A per-channel AUROC is out of scope (n < F6 floor, gate contract).
Cites F77 (the gate + open question it answers), F49/F59 (the dilution → re-read-at-the-right-place
discipline), F42 (shuffle byte-local transition signal), F6 (small-n floor), TP-24.

**Dated note — 2026-12-07 (before publication): later findings.** The reason given above for the dead content channel, that
content is already saturated near 5 nats, was tested by F80: a byte LM trained on real traces read the content of its 14
held-out sessions at a median of 1.02 nats, against 5.43 for the synthetic-trained LM on F77's 20 traces, and its content
shuffle delta stayed at the n-gram floor, so saturation alone does not explain the dead channel. The transfer of trajectory
grammar claimed here was deflated by F79 (a same-locality n-gram reproduces at least 52 % of the marker delta; at least 59 %
in F95 and 63 % in the F112-addendum) and re-scoped by F99 (the bracket tags of the frame are written by the converter). The
+0.349 marker delta itself stands as measured; under the full-context scorer it reads +0.326 (6.6 % lower), and over three
anomaly seeds and two masks the fall is 3.7 to 6.6 % (F112-addendum).
