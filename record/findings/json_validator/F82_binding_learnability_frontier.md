### F82 — Within-window binding learnability frontier: a graded learnability decay (clean ≤135 B → init-sensitive ~167 B → HARD WALL by 235 B), and the leg-(b) gap DECAYS with binding strength BEFORE the cliff (qualifies F81)

**Observation**: TP-58 resolves F81's open sep235 thread by LOCALIZING where the within-window rigid binding stops being
learnable, CHARACTERIZING that boundary (soft/budget vs hard wall), and MAPPING the leg-(b) gap up to it. All corners are
K=4, payload_len=1, F61 backbone (d192-l4), split-seed 42; every doc fits one 256-window (tag@8, ref@≤243).

**(1) LOCALIZE** — rigid payload-byte surprisal vs separation at the base budget (seed 1337, 2000 steps):

| sep (B) | 119 | 135 | 151 | 167 | 184 | 201 | 218 | 235 |
|---|---|---|---|---|---|---|---|---|
| rigid surprisal | 0.055 | 0.661 | 0.884 | 1.413 | 1.404 | 1.411 | 1.401 | 1.423 |
| took? (<1.317) | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ |

The binding takes with **smoothly rising** surprisal through 151 B (S\* = 151), then jumps to the chance plateau (~1.41 ≈
log 4) from 167 out to 235. best-val loss barely moves across the jump (1.453 → 1.472), so the model fits the overall
distribution comparably — the failure is **binding-specific**, not global under-fitting. (The Phase-1 "non-monotone" flag is
a false alarm: ±0.01 jitter *within* the chance plateau, not real structure.)

**(2) CHARACTERIZE** — seed × steps escalation of the transition point (167) and the far anchor (235):

- **sep167 = INIT-LOTTERY**: seed 1339 @ 2000 **takes** (surprisal 1.107) while 1337 (1.413) and 1338 (1.392) fail. 167 is
  learnable — it was an unlucky seed. So the frontier is **soft / probabilistic**: the take-*probability over seeds* declines
  with separation (≈1 below 151, ≈1/3 at 167), not a knife-edge cliff.
- **sep235 = HARD WALL**: the full pre-registered budget — 3 seeds × {2000, 6000} + best-seed @ 12000, **7 cells** — ALL fail
  (surprisal 1.39–1.45). 3× steps (6000) and 6× steps (12000 → 1.397) buy nothing at any seed, while best-val loss plateaus
  (~1.49). Not init, not under-training: a genuine optimization wall (the plateau-diagnostic's binding-specific case). The wall
  is bracketed to **(167, 235]** (184/201/218 fail at seed 1337 @ 2000 but their init/step recoverability was not escalated).

**(3) MAP THE GAP** — leg-(b) gap (rigid − loose macro AUROC) at the taking seps, causal floor + rigid anchor per point:

| sep (B) | rigid surprisal | rigid AUROC | loose AUROC | **gap** | causal floor |
|---|---|---|---|---|---|
| 119 (F81) | 0.055 | **1.000** | 0.583 | **0.417** | 0.490 |
| 135 | 0.661 | **1.000** | 0.666 | **0.334** | 0.492 |
| 151 | 0.884 | 0.931 | 0.640 | **0.290** | 0.539 |
| 167 (seed 1339) | 1.107 | 0.929 | 0.634 | **0.294** | 0.493 |

The gap **decays monotonically** (0.417 → 0.334 → 0.290) and crosses the F61 band floor (0.30) between **135 and 151 B** —
exactly where the **rigid decode falls off its 1.000 ceiling** (1.000 at ≤135 → 0.93 at 151–167). The gap tracks **binding
strength**: robust (≥0.33) while the binding is *perfectly* learned (rigid = 1.000, sep ≤ ~135 B), decayed (~0.29) once the
binding weakens (rigid ~0.93, sep 151–167), gone at the wall (≥235 B). The loose arm stays the F61 "unusable trace" throughout
(AUROC 0.58–0.67, decode *accuracy* ≈ chance 0.29–0.36). Causal floor floors (0.49–0.54) everywhere — the decode is non-local.

**Verdict**: the within-window binding has TWO coupled boundaries that both decay with separation: **binding STRENGTH**
(rigid decode / payload surprisal — clean ≤135, weakening 151–167, WALL ≥235) and the **leg-(b) GAP** (tracks strength —
≥0.33 at ≤135, ~0.29 at 151–167). F81's "GAP-ROBUST wherever learnable" is **QUALIFIED**: the clean ≥0.30 gap is a
**short-separation phenomenon (≤~135 B)**; beyond it the gap decays *while the binding is still (marginally) learnable*, before
the hard wall at ~235 B. This is the pre-registered GAP-DECAYS-BEFORE-THE-CLIFF outcome (flagged loudly).

**Context**: GPU (RTX 3080 Ti). New: additive driver subcommands `frontier-generate/localize/escalate/gap` + pure
`localize_frontier`/`classify_learnability`/`classify_frontier` in `tools/run_binding_sep_arity_sweep.py` (the TP-53
`generate/floor/plan/run/collect` paths stay byte-identical — the F81 `collect` reproduction is the anti-regression guard);
6 committed intermediate corpora `data/binding_{rigid,loose}_sep{135,151,167,184,201,218}_k4.jsonl`;
`tests/test_binding_frontier.py` (+27). Backbones/probe heads gitignored. The (seed 1337, 2000-step) cells reuse the TP-53
checkpoints where present (sep119/sep235). Escalation: sep235 trained at 3 seeds × {2000,6000} + 12000; sep167 at 3 seeds @
2000; gap heads (3 rigid + 3 loose probe seeds) at sep {135,151,167}.

**Why it matters**: This turns F81's single open thread into a measured within-window boundary on the central law (D-20,
`range × predictive-necessity`, `[probable]`). For **leg (a) reach**: even *inside* the 256-window the LEARNABILITY of a
predictive binding decays with separation and hits a genuine HARD WALL by ~235 B (at d192-l4 / ≤12000 steps) — "reach" is not
"anywhere in the window," it is a graded, capacity/budget-bounded frontier that connects the *training-stage* decay to F53's
*readout-stage* coreference range-decay. For **leg (b)**: the predictive-necessity gap is **not** robust to the learnability
edge — it decays with binding strength, so F81's GAP-ROBUST is re-scoped to short separation (≤~135 B). This is the one TP-58
outcome that qualifies leg (b); it does so by *grading* it (gap ∝ binding strength), not by refuting the mechanism (F62/F63:
predictive-necessity gates the STRENGTH of the binding readout — the gap decaying with a weakening binding is exactly that
mechanism at the margin). **No D-20 promotion** (user-only); the law's statement is unchanged, leg (a) gains a measured
within-window frontier and leg (b) a short-separation scope.

**Status**: acted on — TP-58. Resolves F81's sep235 open thread (localizes the frontier, characterizes the wall, maps the gap);
qualifies F81's GAP-ROBUST to short separation. Edits no prior finding (append-only). New corpora committed; checkpoints
gitignored.

**Open question**: (1) The sub-0.30 gap values (151 = 0.290, 167 = 0.294) are **single backbone seed** and marginally below the
0.30 band — F63 says magnitudes are an init-lottery; the ROBUST claim is the monotone DECLINE (0.417 → 0.334 → 0.290, driven by
the rigid decode leaving 1.000), not the exact sub-0.30 crossing. A 3-backbone-seed band at 135/151 would firm the crossing
point (the pack's ambiguous-near-floor escape; deferred). (2) The WALL is bracketed to **(167, 235]** only — 184/201/218 were not
escalated, so the wall could sit anywhere in that band; a finer escalation localizes it. (3) The frontier is **at d192-l4 /
≤12000 steps**; capacity (F41 is a separate axis), lr, warmup, and curriculum are untested levers that could move the wall.
(4) sep167's take is a single seed (1339) at a marginal surprisal (1.107); its gap 0.294 shares the caveat. (5) n=600 val per
gap point (F6). Cites F81 (the frontier/gap this resolves + qualifies), F61/F63 (the gap + init variance + necessity-gates-
strength mechanism), F53 (readout-stage range-decay, the likely same boundary), F41 (capacity separate), F6.

**Dated note — 2026-12-07 (before publication): the 235 B wall was revised three times.** F100: one corpus that mixes
separations from 23 to 235 B binds 235 B at 3 of 3 seeds from 6,000 steps, so the wall read here belongs to single-separation
corpora. F117: this corpus trained 12.5 times longer is memorised and never binds. F118: the same single-separation recipe on
a corpus of new documents ten times larger binds 235 B at 2 of 3 seeds with no scaffold, first read bound at the 150,000-step
checkpoint (one seed already at 120,000). The cells here were read about an order of magnitude too early for such a corpus,
and this corpus is too small to train that long without being memorised (F117, F118). The sentence calling the wall an
optimisation wall does not stand.
