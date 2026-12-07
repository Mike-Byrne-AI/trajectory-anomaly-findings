# F61 — Predictive-necessity is the lever: a matched loose-vs-rigid retrain isolates leg (b)

**Arm**: json_validator (rigid-domain coreference line, F52–F59)
**Pack**: TP-34 (supersedes TP-33's eval-only refs_A audit, which was data-starved — see below)
**Date**: 2026-06-10
**Status**: noted. Verdict **LEG-(b) CONFIRMED — as the dominant causal axis, refined to a strength
gate, not a hard on/off switch.**

## Headline

Two byte LMs trained on corpora that are **byte-marginally identical and matched on everything
except the mutual information I(tag; payload)** — `log K` in the RIGID corpus (payload = a fixed
bijection of an earlier tag, so the binding is predictively necessary) vs `0` in the LOOSE corpus
(payload drawn independently of the tag). A frozen per-position probe (the F59 readout) reading the
hidden at the ref site decodes the declared tag at:

| backbone | decode acc (chance 0.25) | macro AUROC (chance 0.5) | same-locality floor AUROC | payload-byte surprisal |
|---|---|---|---|---|
| **RIGID** (anchor) | **1.000 ± 0.000** | **1.000 ± 0.000** | 0.490 | **0.014 nats** |
| **LOOSE** (leg-b test) | 0.333 ± 0.033 | **0.654 ± 0.003** | 0.490 | 1.395 nats (≈ log 4) |

(3 probe-head seeds 1337/1338/1339; `--split-seed 42` so the probe-val == the LM's held-out val,
F57/F58.) Since the corpora differ in **nothing but predictive-necessity**, the rigid↔loose gap is
attributable to that single variable. **Predictive-necessity drives the binding from a weak passive
linear trace (AUROC 0.654, accuracy ≈ chance — unusable) to a clean, fully-decodable representation
(AUROC 1.000, accuracy 1.000).** This is the first matched-control isolation of leg (b) of the
F31→F60 boundary (`a non-local constraint is representable IFF (a) in attention reach AND (b)
predictively load-bearing`), and it **vindicates leg (b) as a real, dominant causal axis** — while
**refining the "IFF" framing**: the binding is not *absent* without predictive pressure (loose
AUROC 0.654 robustly > floor 0.490, Δ +0.16, σ 0.003), only not *cleanly/usably* represented.

## Setup

- **Corpus** (`tools/generate_binding.py`, programmatic, no API, committed): each doc
  `{"tag":"<A..D>","f0":"…",…,"f2":"…","v":"<a..d>"}`. Tag = a single uppercase letter (K=4);
  payload = a single determining lowercase byte. `tag→ref` separation 55 B (safely in-reach, F53
  bound to ~234 B); doc length 67 B (in the seq_len=256 window). 3000 docs/corpus.
  - RIGID: payload = TABLE[tag] (A→a, B→b, …). LOOSE: payload = uniform(a..d) ⟂ tag.
  - **Matched by construction**: tag and fillers from `rng_struct` (seed 1337), the loose payload
    from a disjoint `rng_payload`, so the two corpora share the IDENTICAL tag sequence, fillers,
    positions, and doc lengths — verified: identical tag stream, identical prefix-through-opener,
    equal lengths, uniform payload marginals in both. **MI(tag;payload) = 1.386 ≈ log 4 (rigid) vs
    0.001 (loose)** — the sole difference.
- **Backbones** (GPU, matched: same config d=192/l=4/sl=256, seed, 2000 steps): plain LMs on each
  corpus. Positive control (the manipulation took): rigid predicts the single determining payload
  byte at **0.014 nats**, loose at **1.395 ≈ log 4** (chance). The whole-doc val losses are nearly
  identical (rigid 1.172, loose 1.187) — this 1-byte effect is *diluted* across 67 bytes (the
  F49/F59 readout-geometry lesson, here applied to my own pre-registered control, which had naively
  used whole-doc loss).
- **Probe** (`src/binding_probe.py`): frozen backbone + a fresh K-way `forward_classify_at` head
  (the specialist/backbone pooled head is discarded), reading the hidden at `ref_pos` (the `"`
  opener before the payload — a tag-independent byte). Same-locality floor = a 1-vs-rest logistic on
  a **causal** local window at `ref_pos` (causal because the probe is causal; a symmetric window
  would read the payload, which in rigid encodes the tag — the bug that first surfaced this).

## Pre-registered predictions (recorded before the gate output)

- Positive control: rigid payload surprisal ≪ log K, loose ≈ log K. **Met** (0.014 vs 1.395).
- RIGID decode (anchor): ≫ 1/K. **Met** (1.000).
- LOOSE decode (leg-b): boundary predicts ≈ 1/K (LEG-(b) CONFIRMED) vs ≈ rigid (REOPENING).
  **Outcome: neither extreme** — 0.654 AUROC / 0.333 acc, much closer to the floor than to rigid,
  but robustly above the floor. → CONFIRMED with a weak-trace refinement.

## Verified mechanism (not assumed)

1. **The gap is caused by predictive-necessity alone.** The corpora are matched on every other axis
   (verified byte-identical except the payload; MI is the only difference). So the 0.346-AUROC
   rigid↔loose gap cannot be a content/length/separation/marginal artifact.
2. **The rigid anchor is real and clean** (AUROC 1.000, σ 0 across 3 seeds), and the LM *uses* the
   binding (payload-byte surprisal 0.014) — so the readout has full power; a loose null would not be
   a broken pipeline.
3. **The loose trace is robust, not probe noise** (AUROC 0.654 ± 0.003 across 3 head seeds) and
   generalizes to LM-held-out docs (split-42), so it is a genuine — if weak — property of the loose
   representation, not memorization (no contamination: probe-val == LM-val).
4. **But the loose trace is unusable**: accuracy 0.333 ≈ chance 0.25 (Δ +0.08). The in-context tag
   leaves a faint *linearly-accessible* trace (F18 lens) that ranks slightly better than chance but
   cannot classify — exactly the "represented-but-not-shaped-by-the-objective" regime.

## Verdict and placement on the boundary (F31→F60)

**LEG-(b) CONFIRMED as the dominant causal axis, refined.** Predictive-necessity is *the* lever that
turns an in-reach binding into a clean, usable representation (1.000 vs 0.654 / 1.00 vs 0.33 acc), in
a matched control that rules out every other explanation. This is the strongest positive evidence to
date that the boundary's predictive-necessity conjunct is real and not a confound of reach.

**Refinement to the "IFF" framing**: "represented IFF predictively load-bearing" overstates the loose
side. The correct reading is **"*cleanly/usably* represented IFF predictively load-bearing; a weak
linearly-accessible trace of the in-context value persists regardless."** The boundary is a *strength*
gate on representation, not a binary present/absent switch.

**For F31** (the motivating null): F31's loose-domain path-coreference null maps to the LOOSE regime.
F61 says that null is **representational in the sense that matters** — without predictive pressure the
binding is not cleanly or usably encoded (loose accuracy ≈ chance) — confirming the predictive-
necessity reading, while adding that "not represented" should be read as "no *usable* binding," not
"zero information" (a weak trace can exist). This is consistent with, and a controlled strengthening
of, F31/F52/F53 — and it is the cleaner test TP-33 set out to do but could not (refs_A yields only 6
trained-probe pairs; this generated corpus controls data scale).

## Glass-castle notes

- **Construction difficulty is load-bearing (v1 failed).** The first corpus (8-way, 6-byte arbitrary
  table, 152 B separation, 1000 steps) was NOT learned even in rigid — the LM predicted the first
  payload byte at 1.98 nats vs chance 2.08, i.e. **no positive anchor**. An arbitrary K-way table
  recalled across 152 B is far harder than F53's 4-way 1-byte grammatical type→opener. Eased to K=4 /
  1 determining byte / 55 B / 2000 steps (F53's proven regime) → rigid binds at 0.014 nats. Lesson:
  a loose-vs-rigid manipulation needs the rigid anchor to actually take; verify it at the *payload*,
  not whole-doc.
- **The same-locality floor must be CAUSAL.** A symmetric ±k window read forward into the payload,
  which in rigid encodes the tag (payload byte 0 is tag-determined) → the "floor" hit 0.935 on rigid.
  The probe is causal (cannot see the payload); the fair baseline must be too. Causal window → floors
  at 1/K on both corpora.
- **Whole-doc loss diluted the control.** My pre-registered positive control used whole-doc val loss
  (rigid 1.172 ≈ loose 1.187 — looked null); the real signal is the single payload byte (0.014 vs
  1.395). The F49/F59 readout-geometry lesson applied to my own methodology.

## Caveats / scope

- **n_seeds = 1 on the BACKBONES** (one rigid LM, one loose LM); the 3 seeds vary only the probe
  head. An independent-retrain of the backbones (F7/F58 axis) would test whether the loose 0.654
  trace and the rigid 1.000 are init-stable. Lower priority: the rigid↔loose *gap* is enormous and
  matched-controlled, so the qualitative verdict is robust; the precise loose-trace magnitude is the
  seed-sensitive part.
- **One separation (55 B) and one arity (K=4), single determining byte.** Whether the weak loose
  trace grows/shrinks with separation or arity is untested (a documented secondary sweep).
- **Copy-like binding.** TABLE is a near-copy (A→a); F53/F54 established the coreference mechanism IS
  content-addressed copying, so this is faithful, but a more arbitrary in-reach binding (if made
  learnable) could differ.
- **Toy domain**, not real traces — like the rest of the boundary program.

## Artifacts

- New: `tools/generate_binding.py`, `data/binding_{rigid,loose}_v1.jsonl` (committed),
  `src/binding_probe.py`, `tools/eval_binding_gate.py`, `tests/test_generate_binding.py`,
  `tests/test_binding_probe.py`. Checkpoints (gitignored): `outputs/binding_{rigid,loose}_d192_l4_seed_1337`,
  `outputs/binding_probe_{rigid,loose}_seed_{1337,1338,1339}`.
- Reproduce: `python -m tools.eval_binding_gate`.
- Relationship: extends/refines F53 (rigid anchor), F31/F52 (the loose null this isolates),
  F59/F49 (readout-geometry / per-position readout), F51 (matched-control discipline), F18
  (linearly-accessible). Append-only: edits none.

**Dated note — 2026-12-07 (before publication): scope.** The matched control here is one rigid and one loose backbone (see the
caveats above); F63 retrained independent backbones and the decode gap held. The weak trace in the loose arm is a measurement
at the distance read here: on the scaffolded corpus of F100 the loose arm's decode at 235 B reads 0.494 to 0.552 against a
causal floor of 0.490 (6,000 steps, three seeds).
