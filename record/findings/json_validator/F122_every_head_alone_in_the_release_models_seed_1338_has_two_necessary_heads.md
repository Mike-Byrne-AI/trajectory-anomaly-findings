### F122 — Every head knocked out ALONE in the 21 models of the backbone release (63 reads, pre-registered, CPU): no route class of the record changes (19 of 19 classed cells consistent), and the one-gap 55 B model of seed 1338 has TWO first-layer heads that are each NECESSARY alone (L0H1 +2.04, L0H2 +2.09 nats; B 1.34) and carry the tag jointly: swapped together the answer follows the donor in every document under all twelve tag pairs, swapped alone each moves it for some pairs and never for others. Also new: the renamed-key mix model of seed 1339 has NO head necessary alone at any gap; a capital `A` or `C` written at byte 12 of the shipped model overrides the tag; the "MLP of layer 0 alone" path patch is pair-specific; with each document moved later in the 256-byte window (every shift, 18 units) the frozen class is FOLLOWS-DOCUMENT in 8 units and DOES-NOT in 10: in the mix models from 55 B on the answer stays right (lowest 0.981) and the reader keeps looking at the same byte of the document, but in those of seeds 1338 and 1339 its knock-out alone falls under half of B at up to 155 of 193 shifts with no other head reaching half of B, and at 23 B all three mix models get moved documents wrong at some shifts (lowest 0.750 to 0.824); the MLPs of layers 0 to 2 at byte 12 are NECESSARY together at every gap by mean ablation, the MLP of layer 0 alone too, while by zero ablation the same knock-out leaves 0.894 to 1.000 of the documents right from 55 B on.

**Status**: pre-registered (`config/backbone_release_frozen.json`, committed in `072dcc7` before any model not yet swept was read; its
`disclosure` block lists what had been read on 2026-11-28 and what had not), CPU eval-only, nothing trained, each sweep run once (three units of A-5 were run again after a fault of the tool, said below; A-7 was added after the package gained an MLP knock-out, with its rule written first). Tool
`tools/backbone_release_sweeps.py`; tracked extract `results/backbone_release_sweeps.json`; units in gitignored
`outputs/backbone_release/`. Phase A of `docs/BACKBONE_PLAN_2026-11-28.md`. 2026-12-03.

**Why it was run.** F121 knocked out every head alone at one cell and found the necessary head was not the one the naming rule had
picked; it left the same coverage gap open at the 55 B cells, where the record had knocked out one first-layer head and the control
alone in each seed. The backbone release ships models and a note that says how many heads each depends on, so every head was knocked
out alone in every model named for release before a sentence about heads is published.

**Instrument and gate.**
- The module's `KnockOuts` (`modules/source/binding-backbone`): a head's output at the query replaced by its average over the documents
  read (mean ablation). B = ln 4 minus the intact surprisal at the answer; a head is NECESSARY alone at a cost of at least 0.5 B,
  NOT-NECESSARY under 0.15 B, PARTIAL between (the record's thresholds, `config/tp79a_frozen.json`); read only where B is at least
  0.5 ln 4. Zero ablation is reported beside it and never classed.
- Models: 21 checkpoints. Mix rigid and loose (seeds 1337 to 1339, five gaps each), one-gap 55 B rigid and loose (three seeds),
  renamed-key mix rigid (three seeds, five gaps), one-gap 235 B on new documents at steps 100,000 and 150,000 (three seeds). Documents:
  each model's own held-out documents (the trainer's split, checked equal to the checkpoint's stored ids); the one-gap 235 B models on
  F82's 600 held-out documents (the record's set) and on the first 600 of their own 6,000.
- Agreement gate (frozen): every number a stored cell file of the record also holds (the intact surprisal, every head knocked out
  alone there) within 1e-5 nats, or 1e-5 relative above one nat. **PASS**: 28 of 28 cell arms on 19 checkpoints, 388 comparisons,
  largest gap 7.5e-07 nats.

**Observation, every head alone (A-1).** Cost in nats of the heads that read NECESSARY; "tag" is the head's attention on the tag from
the query.

| model | 23 B | 55 B | 119 B | 167 B | 235 B |
|---|---|---|---|---|---|
| mix, seed 1337 (shipped) | L3H5 +2.112 | L3H5 +2.588 | L3H5 +2.341 | L3H5 +1.675 | L3H5 +1.956 |
| mix, seed 1338 | L3H1 +1.125 | L3H1 +0.914 | L3H1 +1.786 | L3H1 +1.677 | L3H1 +1.885 |
| mix, seed 1339 | none (L2H0 +0.602, PARTIAL) | L2H0 +0.726 | L2H0 +1.239 | L2H0 +0.927 | L2H0 +1.031 |
| renamed-key mix, seed 1337 | L3H1 +0.708 | L3H1 +1.049 | L3H1 +1.767 | L3H1 +1.776 | L3H1 +1.869 |
| renamed-key mix, seed 1338 | L3H0 +1.380 | L3H0 +1.330 | L3H0 +2.173 | L3H0 +2.687 | L3H0 +2.927 |
| renamed-key mix, seed 1339 | none | none | none | none | none |

| model | documents | necessary alone | next largest |
|---|---|---|---|
| one-gap 55 B, seed 1337 | own, 600 | L0H1 +4.303 (tag 0.425) | +0.012 |
| one-gap 55 B, seed 1338 | own, 600 | **L0H1 +2.037 (tag 0.221) and L0H2 +2.090 (tag 0.244)** | L1H0 +0.063 |
| one-gap 55 B, seed 1339 | own, 600 | L0H5 +3.891 (tag 0.331) | +0.002 |
| one-gap 235 B, seed 1338, step 150,000 | F82's 600 / own 600 | L2H1 +1.882 / +1.928 (tag 0.000) | L2H3 +0.149 / +0.147 |
| one-gap 235 B, seed 1339, step 150,000 | F82's 600 / own 600 | L0H4 +3.694 / +3.800 (tag 0.870 / 0.866) | +0.001 |

- Every reading head of a mix model holds 0.000 to 0.002 of its attention on the tag. B is 1.340 to 1.384 in every bound model.
- Seed 1339 of the mix: L2H0 costs 0.53 to 0.90 B at 55 to 235 B and 0.44 B at 23 B, so at 23 B no head is necessary alone.
- Seed 1339 of the renamed-key mix: PARTIAL readings only. L2H0 +0.340 and L3H4 +0.254 at 55 B, L3H4 +0.313 at 119 B and +0.302 at
  167 B, L2H0 +0.336 and L3H4 +0.300 at 235 B; at 23 B the largest cost is +0.089. The record's cell for this model holds the same two
  heads knocked out together at 235 B: +2.15 nats, 1.57 B (`outputs/tp88/cells/k235_s1339.json`; F114's table prints
  +2.16).
- Not eligible (B between −0.015 and +0.006), 26 reads: every loose twin (18 reads; no head moves the surprisal by more than 0.0012
  nats), every step-100,000 checkpoint of the one-gap 235 B models and seed 1337's step-150,000 checkpoint (8 reads; at most 0.0022).
- Counts over the 37 eligible reads: one necessary head in 30, none in 6, two in 1.
- Class check (frozen; the stop rule of phase A): of the 19 reads whose route class the note states, none contradicts it. A relay
  cell has no necessary head with 0.05 or more of its attention on the tag; a direct cell has one. Two of the 19 (renamed-key mix,
  seed 1339, at 55 and 235 B) pass with no necessary head at all: their class rests on the record's reader set knocked
  out together, two heads at 235 B and thirteen at 55 B.
- Zero ablation disagrees with mean ablation in both directions. In the one-gap model of seed 1338 it costs +6.90 for L0H4 and +5.82
  for L1H3, which cost −0.004 and +0.003 by their average. In that model's LOOSE twin, which has no link to lose (intact 1.396 nats),
  zero-ablating L0H2 costs +8.60.

**Observation, the two heads of seed 1338 (A-2).** 600 held-out documents, B 1.340; control L0H5, the record's one-head control for
this cell.

| knocked out | by average | by zero |
|---|---:|---:|
| L0H1 | +2.037 | +4.422 |
| L0H2 | +2.090 | +9.335 |
| both | +4.793 | +10.332 |
| control L0H5 | −0.003 | +0.503 |

Swap: the head's output at the query replaced by its output in a document with another tag. Share of documents that then answer the
donor's letter, per ordered pair of tags (own > donor), twelve pairs, donor draws with seed 0.

| swapped | A>B | A>C | A>D | B>A | B>C | B>D | C>A | C>B | C>D | D>A | D>B | D>C | median | class |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---:|---|
| L0H1 | 17/156 | 156/156 | 156/156 | 0/155 | 155/155 | 155/155 | 0/157 | 157/157 | 157/157 | 0/132 | 132/132 | 132/132 | 1.000 | FOLLOWS |
| L0H2 | 156/156 | 0/156 | 65/156 | 155/155 | 0/155 | 155/155 | 0/157 | 0/157 | 4/157 | 104/132 | 132/132 | 0/132 | 0.221 | PARTLY |
| both | all | all | all | all | all | all | all | all | all | all | all | all | 1.000 | FOLLOWS |
| control L0H5 | 4/156 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000 | DOES-NOT |

- L0H1 alone is classed FOLLOWS by the frozen median rule, and the class hides the pattern: its swap never moves the answer to `a`
  (0 of 444 documents over three pairs) and moves it from `a` to `b` in 17 of 156. L0H2 alone almost never moves the answer into `c` or out
  of it (4 of 914 over six pairs, the four from `c` to `d`) and moves it between `a` and `b` in every document.
- Both heads put their most attention on the tag (byte 8: 0.221 and 0.244). The loose twin: mean ablation of either or both moves the
  surprisal by at most 0.0004 nats (null arm passes).

**Observation, donor rules on the shipped model (A-3).** Every swap and path patch of the quick start under all twelve ordered tag
pairs, at all five gaps. Route: reader L3H5, slot byte 12, first-hop head L0H1; controls L2H2 at the slot and L3H1 at the query.

| row | 23 B | 55 B | 119 B | 167 B | 235 B |
|---|---|---|---|---|---|
| swap first hop L0H1 at byte 12, lowest pair | 1.000 | 0.378 (A>D 31/82) | 0.818 (A>D 36/44) | 1.000 | 1.000 |
| the same, all pairs pooled | 1.000 | 0.919 | 0.985 | 1.000 | 1.000 |
| swap reader L3H5 at the query, lowest pair | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| both controls, highest pair | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| path: L0H1's own write, highest pair | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| path: the MLP of layer 0 alone, all pairs pooled | 0.178 | 0.115 | 0.172 | 0.236 | 0.214 |
| path: the MLP of layer 1 alone, highest pair | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| path: the MLP of layer 2 alone, all pairs pooled | 0.079 | 0.064 | 0.068 | 0.064 | 0.091 |
| path: the MLPs of layers 0 to 2 together, lowest pair | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| path: every attention head of layers 0 to 2 together, highest pair | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| path: the whole residual stream, lowest pair | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

- The MLP of layer 0 alone moves the answer in two or three pairs, wholly or in part, and not at all in the others: at 235 B, B>C 50/50, D>A 66/66, C>B 39/64
  and 0 for the other nine; at 55 B, B>C 51/51, D>A 38/63 and 0 for the other ten. The next-tag rule (A>B, B>C, C>D, D>A) holds two
  of the pairs that move, which is where the note's 0.481 and 0.344 come from (116 of 241; 89 of 259).
- At 55 and 235 B the MLP of layer 2 alone moves one pair, D>B (50/63 and 66/66), and no other.

**Observation, byte 12 renamed on the shipped model (A-4).** Byte 12 (an `f` in every document) replaced by each of the 95 printable
bytes, at 55 B (259 documents) and 235 B (241).

| byte 12 | right, 55 B | answers given, 55 B | right, 235 B | answers given, 235 B |
|---|---:|---|---:|---|
| `A` | 0.317 | `a` 259 | 0.253 | `a` 241 |
| `B` | 0.375 | `c` 189, `b` 70 | 0.473 | `c` 125, `b` 116 |
| `C` | 0.263 | `c` 254, `a` 5 | 0.266 | `c` 241 |
| `D` | 1.000 | the document's own | 1.000 | the document's own |
| `9` | 0.197 | `b` 252, `d` 7 | 0.212 | `b` 234, `d` 7 |
| any lower-case letter (26) | 1.000 | the document's own | 1.000 | the document's own |

- Frozen question: when byte 12 is a capital A to D, does the model answer that letter in lower case? Among documents with another
  tag: `A` 1.000 / 1.000, `B` 0.173 / 0.346, `C` 0.974 / 1.000, `D` 0.000 / 0.000 (55 B / 235 B). Median 0.574 / 0.673: class
  **COMPETES** at both gaps.
- 18 of the 95 bytes leave fewer than 0.95 of the documents right at 55 B and 15 at 235 B: the digits `1` and `3` to `9`, `=`, the
  capitals `A`, `B`, `C`, `K`, `O`, `P` at both gaps, and the space, `N` and `Q` at 55 B only.

**Observation, documents moved later in the window (A-5).** Every held-out document moved k bytes later, for every k that keeps
its answer inside the 256 bytes the model reads, by putting in front of it the end of the held-out documents that follow it, joined
by a blank line as the training stream is; every head knocked out alone at each k. Frozen rule: a shift FAILS if fewer than 0.99 of
the documents are right or the set of heads NECESSARY alone is not the set at k = 0; a unit is FOLLOWS-DOCUMENT if no shift fails.
18 units: the three mix models at their five gaps and the three one-gap 55 B models.

| model | gap | shifts | failing | right, lowest | necessary alone at k = 0 | its cost as a share of B: at k = 0, lowest, median | shifts where no head reaches half of B | where none reaches 0.15 B | class |
|---|---:|---:|---:|---:|---|---|---:|---:|---|
| mix, seed 1337 (shipped) | 23 B | 225 | 5 | 0.824 | L3H5 | L3H5 1.53, 0.49, 1.08 | 1 | 0 | DOES-NOT |
| mix, seed 1337 (shipped) | 55 B | 193 | 0 | 1.000 | L3H5 | L3H5 1.88, 0.60, 1.08 | 0 | 0 | FOLLOWS-DOCUMENT |
| mix, seed 1337 (shipped) | 119 B | 129 | 0 | 1.000 | L3H5 | L3H5 1.70, 1.04, 1.49 | 0 | 0 | FOLLOWS-DOCUMENT |
| mix, seed 1337 (shipped) | 167 B | 81 | 0 | 1.000 | L3H5 | L3H5 1.22, 1.04, 1.33 | 0 | 0 | FOLLOWS-DOCUMENT |
| mix, seed 1337 (shipped) | 235 B | 13 | 0 | 1.000 | L3H5 | L3H5 1.42, 1.27, 1.85 | 0 | 0 | FOLLOWS-DOCUMENT |
| mix, seed 1338 | 23 B | 225 | 184 | 0.777 | L3H1 | L3H1 0.82, 0.21, 0.49 | 115 | 0 | DOES-NOT |
| mix, seed 1338 | 55 B | 193 | 156 | 0.981 | L3H1 | L3H1 0.67, 0.08, 0.33 | 155 | 12 | DOES-NOT |
| mix, seed 1338 | 119 B | 129 | 0 | 1.000 | L3H1 | L3H1 1.30, 0.56, 0.99 | 0 | 0 | FOLLOWS-DOCUMENT |
| mix, seed 1338 | 167 B | 81 | 23 | 1.000 | L3H1 | L3H1 1.22, 0.30, 0.62 | 23 | 0 | DOES-NOT |
| mix, seed 1338 | 235 B | 13 | 0 | 1.000 | L3H1 | L3H1 1.38, 1.21, 1.34 | 0 | 0 | FOLLOWS-DOCUMENT |
| mix, seed 1339 | 23 B | 225 | 132 | 0.750 | none | none to follow | 95 | 3 | DOES-NOT |
| mix, seed 1339 | 55 B | 193 | 106 | 1.000 | L2H0 | L2H0 0.53, 0.05, 0.46 | 106 | 10 | DOES-NOT |
| mix, seed 1339 | 119 B | 129 | 30 | 1.000 | L2H0 | L2H0 0.90, 0.12, 0.62 | 30 | 1 | DOES-NOT |
| mix, seed 1339 | 167 B | 81 | 13 | 1.000 | L2H0 | L2H0 0.68, 0.16, 0.68 | 13 | 0 | DOES-NOT |
| mix, seed 1339 | 235 B | 13 | 2 | 1.000 | L2H0 | L2H0 0.75, 0.43, 0.69 | 2 | 0 | DOES-NOT |
| one-gap 55 B, seed 1337 | 55 B | 193 | 0 | 1.000 | L0H1 | L0H1 3.14, 2.33, 2.99 | 0 | 0 | FOLLOWS-DOCUMENT |
| one-gap 55 B, seed 1338 | 55 B | 193 | 11 | 0.948 | L0H1, L0H2 | L0H1 1.52, 0.49, 1.46; L0H2 1.56, 1.03, 1.51 | 0 | 0 | DOES-NOT |
| one-gap 55 B, seed 1339 | 55 B | 193 | 0 | 1.000 | L0H5 | L0H5 2.83, 2.10, 3.22 | 0 | 0 | FOLLOWS-DOCUMENT |

- 8 units read FOLLOWS-DOCUMENT and 10 DOES-NOT. The shipped model follows at 55, 119, 167 and 235 B: L3H5 is necessary alone at every shift
  (lowest 0.60 B).
- From 55 B on the answer stays right. Over the twelve mix units there, one shift has fewer than 0.99 of the documents right
  (seed 1338, 55 B, k = 192: 0.981).
- What a failing shift is from 55 B on: in 329 of the 330 failing shifts (6 units, seeds 1338 and 1339) the documents are right and NO
  head is necessary alone. The head that was necessary at k = 0 costs less than half of B there (as little as
  0.08 B for seed 1338 and 0.05 B for seed 1339), and no other head costs half of B.
- The reader keeps looking at the same byte of the document. In 13 of the 14 mix units with a named route, its largest attention
  is on that byte at every shift (the exception: seed 1338 at 23 B, 120 of 225 shifts). From 55 B on, the least attention it puts
  on the slot at any shift is, by gap, 0.79 to 0.91 for seed 1337, 0.37 to 0.46 for seed 1338 and 0.61 to 0.89 for seed 1339.
- The first-hop head named at k = 0, knocked out alone at the moved slot, costs 0.49 to 4.41 nats over the shifts in
  seed 1337 from 55 B on, 0.04 to 3.53 in seed 1338, and in seed 1339 as little as 0.001 nats or less at some shift of
  every gap (at most 0.93 at any shift, and at most 0.035 at 235 B).
- At 23 B the answer itself depends on the place. Shifts with fewer than 0.99 right: 4, 127 and 13 of 225 for seeds 1337, 1338 and
  1339; lowest 0.824 (k = 217), 0.777 (k = 155) and 0.750 (k = 212); the intact surprisal rises to 0.42, 0.60
  and 0.60 nats. Seed 1339 has no necessary head at k = 0 there; L2H0 is the only necessary head at 113 of its 132 failing shifts and one
  of two or more at 14 others.
- The one-gap models: seeds 1337 and 1339 follow, each with its one first-layer head necessary at every shift (lowest
  2.33 B and 2.10 B) and 0.225 to 0.464 and 0.173 to 0.340 of its attention on the tag. Seed 1338 does
  not: at 10 of 193 shifts fewer than 0.99 of the documents are right (lowest 0.948, k = 108) with both heads still necessary,
  and at k = 3 L0H1 costs 0.49 B, so only L0H2 is necessary. Both heads' largest attention is on the tag at every shift.
- Control, reported: with k spaces in front, which training never showed, every unit is right on every document at k = 1, and
  every unit but one falls under 0.99 at some larger k (the one: seed 1339 of the mix at 235 B, where k goes no further than 10).
  At 55 B and k = 60 the mix models are right on 0.000, 0.548 and 0.656 of the documents and the one-gap models on
  0.000, 0.375 and 0.000.
- A fault of the tool, and one re-run. The three units at 23 B stopped with an error at k = 186 on the first run: five documents of
  that gap are 185 bytes with their separators, so the text in front was shorter than k. The tool was amended (further documents are
  put before the five, which leaves the text in front unchanged for every k that five cover) and the three units were run again
  from k = 0; the other fifteen were not run again. Logged in the plan on 2026-12-03.

**Observation, every head but the reader (A-6).** For each mix model and gap with one necessary head, the other 23 heads knocked out
together at the query.

| model | intact | other 23 by average | right | other 23 by zero | all 24 by average |
|---|---|---|---|---|---|
| seed 1337, five gaps | 0.0086 to 0.0102 | 0.0089 to 0.0103 | 1.000 | 10.9 to 12.1 | 1.67 to 2.77 |
| seed 1338, five gaps | 0.0141 to 0.0178 | 0.0179 to 0.0769 | 1.000 | 10.7 to 10.9 | 1.90 to 2.37 |
| seed 1339, four gaps (23 B has no single necessary head) | 0.0115 to 0.0165 | 0.0395 to 0.0859 | 1.000 | 10.7 to 11.2 | 1.69 to 2.50 |

**Observation, the MLPs at byte 12 knocked out (A-7).** The shipped model at its five gaps. The rule was written in the plan's log
before any MLP was knocked out: an MLP's output at byte 12 replaced by its average over the held-out documents of the gap (classed
by the thresholds above) and by zero (reported, never classed); the same at byte 9 as a control. One cell was seen ahead of the
stage: a usage check of the package, run after the rule was committed, printed the surprisal with the three together knocked out at 235 B (2.19 nats,
which is the stage's cost of +2.180 over the intact 0.010).

| knocked out at byte 12 | 23 B | 55 B | 119 B | 167 B | 235 B |
|---|---|---|---|---|---|
| MLP of layer 0, by average | +2.388 (1.73 B), right 0.285 | +1.630 (1.18 B), right 0.560 | +2.214 (1.61 B), right 0.293 | +1.486 (1.08 B), right 0.490 | +2.221 (1.61 B), right 0.266 |
| MLP of layer 1, by average | +0.031, right 1.000 | +0.005, right 1.000 | +0.009, right 1.000 | +0.008, right 1.000 | +0.019, right 1.000 |
| MLP of layer 2, by average | +0.054, right 1.000 | +0.008, right 1.000 | +0.014, right 1.000 | +0.013, right 1.000 | +0.031, right 1.000 |
| layers 0 to 2 together, by average | +2.265 (1.65 B), right 0.277 | +1.797 (1.30 B), right 0.556 | +2.315 (1.68 B), right 0.289 | +1.478 (1.07 B), right 0.490 | +2.180 (1.58 B), right 0.266 |
| MLP of layer 0, by zero | +0.778, right 0.473 | +0.009, right 1.000 | +0.017, right 1.000 | +0.067, right 1.000 | +0.018, right 1.000 |
| layers 0 to 2 together, by zero | +1.022, right 0.465 | +0.118, right 0.985 | +0.244, right 0.894 | +0.354, right 1.000 | +0.177, right 0.996 |

- Frozen reading: the three together are NECESSARY at every gap (1.07 to 1.68 B), as predicted. Not predicted: the MLP of layer 0
  alone is NECESSARY at every gap (1.08 to 1.73 B), and the MLPs of layers 1 and 2 alone are NOT-NECESSARY (at most 0.04 B).
- Control: the same knock-outs at byte 9 move the surprisal by at most 0.0004 nats by average and 0.015 by zero.
- Zero ablation reads differently. With the three MLPs' outputs at byte 12 set to zero, 0.894 to 1.000 of the documents are still
  right from 55 B on (0.465 at 23 B), and the MLP of layer 0 alone by zero costs at most 0.067 nats from 55 B on. By average, the
  three together leave 0.266 to 0.556 right.

**Interpretation.**
- [verified] In the one-gap 55 B model of seed 1338 two first-layer heads are each necessary alone, and the answer follows a donor
  under every tag pair only when both are swapped. The record's cell named L0H2, the head with the most attention on the tag, and
  knocked out in layer 0 only it and the control alone; L0H1, with the second most, costs as much. The class of the cell (direct)
  stands: both heads read the tag.
- [probable] The two heads hold different parts of the tag. L0H1's swap does not produce `a` (0 of 444), rarely turns `a` into `b`
  (17 of 156) and follows in every other pair; L0H2's swap moves the answer between `a` and `b` in every document and into or
  out of `c` in 4 of 914. What the model answers when a one-head swap does not follow
  was not stored, and no probe was fitted, so this is a description of twelve pair counts, not a decoded code.
- [verified] On every model read, the direct and relay classes of the record survive a knock-out of every head alone. The count of
  necessary heads does not: it is one in 30 of 37 eligible reads, two in one, and none in six (the renamed-key mix of seed 1339 at all
  five gaps, and the mix of seed 1339 at 23 B). In the first, the record knocked out two readers together at 235 B and they
  are necessary as a pair there; no pair was knocked out at its other gaps.
- [verified] Zero ablation is not a second reading of the same thing on these models. It costs 8.6 nats in a model with no link and
  more than B for heads whose average-ablation cost is zero. The record's choice of mean ablation is what the classes rest on.
- [verified] On the shipped model the reader takes the answer from what is written at byte 12 through the MLPs of layers 0 to 2
  together (1.000 for every pair at every gap) and through neither set of attention heads that was patched (L0H1's own write;
  every head of layers 0 to 2 together: 0.000). Which single MLP carries it depends on the pair of tags; the next-tag rule
  holds two of the pairs that move for the MLP of layer 0 (at 23, 55, 119 and 235 B its two highest; not at 167 B).
- [verified] The content of byte 12 can override the tag: `A` there gives `a` in every document and `C` gives `c` in all or nearly
  all, whatever the tag is. It is not a clean echo: `B` gives `c` more often than `b`, `D` changes nothing, and `9` gives `b`. So the
  note's sentence that the `9` result "has no explanation here" is replaced by a narrower one: some bytes at the slot write an answer
  of their own, and which answer is not predicted by the byte's letter.
- [verified] With the other 23 heads knocked out together by their average at the query, the reader alone leaves every document right
  in all three mix models. This is a statement about the query position; the same heads still act at every earlier position, so it
  is not sufficiency of the route.
- [verified] Under a shift of the document in the window the relay's attention follows the document: the reader keeps its largest
  attention on the same byte of the document at every shift in 13 of 14 units.
- [verified] Necessity alone does not follow in two of the three mix seeds. "One necessary head" (30 of the 37 reads above) is a
  statement about a document that starts at byte 0 of the window. In seeds 1338 and 1339 the same reader, moved with its
  document, costs less than half of B at 329 shifts of six units from 55 B on, while the documents are right and no other head is
  necessary alone: something else carries the answer when the reader is out. Which heads do was not read (no pair or set of heads
  was knocked out under a shift). The shipped model is the seed where the reader stays necessary at every shift from 55 B on.
- [verified] At 23 B the answer depends on where the document sits, in all three mix models. [probable] Several whole documents of
  that gap, each with a tag of its own, fit in front of the moved one inside what the model reads; nothing was traced.
- [verified] By the record's instrument the MLPs at byte 12 are needed as well as enough (A-3's path patch showed enough), and the
  MLP of layer 0 alone is needed. By zero ablation the three together cost 0.09 to 0.26 of B from 55 B on, under the half
  that NECESSARY asks, and 0.894 to 1.000 of the documents stay right. Both are measurements; the frozen class uses the
  first. [probable] The reader takes what the MLPs write at byte 12 when it is there, so an averaged write gives a wrong
  letter, and in most documents the letter still arrives when those writes are set to zero. That second path was not traced.

**What this qualifies.** Nothing below is edited.
- F110's headline says of the 55 B cells "the Layer-0 tag head is the only NECESSARY member in every seed". That is true of the
  members the cell knocked out. With all 24 heads knocked out alone, seed 1338 has a second.
- F121's open item ("the 55 B anchors knocked out two layer-0 heads each. Whether a per-head read changes a class there is open") is
  closed for 55 B: no class changes. The 135 and 151 B cells are not in the release and were not read.
- F114's renamed-key cells for seed 1339 read RELAY-ONLY through a reader set knocked out together (two heads at 235 B,
  thirteen at 55 B); that no single head is necessary there is now measured over all 24 heads, at all five gaps.
- F119's two one-gap 235 B routes reproduce, with one necessary head each over all 24.
- Every RELAY-ONLY cell of F102, F108, F110 and F114 read documents that start at byte 0 of the window. Their classes stand at
  that place. Under a shift the readers of seeds 1338 and 1339 are not necessary alone at many shifts, so F108's "one reader per
  seed carries both distances" holds for the shipped seed at every place read and for the other two at byte 0.
- `docs/writeup/MECHANISM_NOTE.md`, section 4 ("In every model exactly one named head is necessary alone") and section 5.3 (the
  0.481 / 0.344 row and the `9` paragraph) are corrected in phase E of the plan.

**Open.**
- Why seed 1338 built two heads where the other two seeds built one is not known; it is one model of three. The fresh seeds of the
  plan's phase D report how many first-layer heads each one-gap model needs.
- What byte 12's override does inside the model (which MLP, which direction) was not traced.
- What carries the answer in the mix models of seeds 1338 and 1339 when the reader is knocked out under a shift; why documents
  of the 23 B gap are answered wrong at some shifts; by what path the answer survives zeroed MLP outputs at byte 12.
- The one-gap 119, 135 and 151 B models are outside the release and keep F121's coverage gap at 135 and 151 B.

**Outside check**: one, on 2026-12-03, of every number above against the tracked extract, the unit files and the two record
cells cited; more than 600 agreed. It changed two numbers (+2.16 to +2.15 in a bullet of A-1; 10.8 to 10.7 in A-6's table),
said what two others count (the 113 shifts; the 2.19 nats), scoped the headline's 0.981 to the mix models, and narrowed
the sentences its nine other items name. Nothing was sent again.

**Verifier**: none added. `tests/test_backbone_release_sweeps.py` checks the tool's pure pieces, the frozen file against the tool,
and the classes and counts above, those of A-5 and A-7 among them, against the tracked extract.

**Dated note — 2026-12-07 (before publication): who checked.** The outside check named above was a separate Claude (Opus)
session given the finding and its sources, not a person.
