### F119 — TP-92 (pre-registered, CPU, nothing trained): the two unscaffolded 235 B models use DIFFERENT circuits. Seed 1338 is **RELAY-ONLY** — no head attends to the tag from the query (largest mass 0.002) and one layer-2 reader is necessary (+1.88 nats alone, +3.16 with its set; B 1.38). Seed 1339 is **DIRECT-ONLY** — one layer-0 head puts **0.88** of its attention on the tag 235 bytes back and knocking it out costs **+3.69 nats**, while its six "readers" together cost +0.001. Frozen class: **SEED-SPLIT.** The relay does not need a scaffold, a direct head can span 235 B, and under single-separation training which one forms is decided by the run.

**Status tags**: `[verified]` = measured here under `config/tp92_frozen.json` (RULES_FROZEN, committed `21406a8` before any attention trace or knock-out on a TP-91 checkpoint); `[reported-only]` = pre-declared in the frozen file as outside the verdict; `[post-hoc]` = `--stage curve`, added after the verdict; `[probable]` = interpretation.

**Context**: TP-92 (`task-packs/done/TP-92_route_of_the_unscaffolded_235B_models.md`), owner-approved 2026-11-15; F118 open question 1. Instrument unchanged from TP-79a / TP-88: `tools.tp79_run.binding_cell_run` (attention trace over 400 documents → `name_carriers` → knock-outs at the query, mode mean, one control head per knocked-out set) evaluated by `tools.g30_verdict.evaluate_cell` under `config/tp79a_frozen.json['rule']`; LM readout only (B = ln 4 − s_W; NECESSARY ≥ 0.5 B, NOT-NECESSARY < 0.15 B; valid iff the hook is faithful, every set's own control head reads NOT-NECESSARY and the null arm moves < 0.10 nats). Documents: the 600 split-42 held-out documents of F82's corpus `data/binding_rigid_sep235_k4.jsonl`, the set TP-90 and TP-91 read. Null arm of a test cell: the SAME run's step-100,000 checkpoint (no loose single-separation twin exists); of an anchor cell: the loose scaffolded backbone of the same seed. Test cells: `outputs/tp91/n30000_seed{1338,1339}/checkpoint_step150000.pt` (sha256 frozen). About 55 minutes of CPU for the cells and ladders, a few more for the traces.

---

#### 1. Gate 0 and the anchor `[verified]`

Gate 0: every knocked-out model binds on the read documents (0.0098 / 0.0184 / 0.0151 for the scaffolded backbones, 0.0051 / 0.0026 for the test models, 0.0113 for seed 1338 at step 120,000) and every null arm sits at chance (1.389 – 1.399). PASS.

The anchor — F108's (c-235) result re-derived on the documents read here — **takes 3/3**:

| cell | category | B | reader set Δ | the member that carries it | every control | null arm |
|---|---|---|---|---|---|---|
| scaffolded, seed 1337 | RELAY-ONLY | 1.377 | +1.975 | L3H5 +1.976 | 0.000 | 0.000 |
| scaffolded, seed 1338 | RELAY-ONLY | 1.368 | +1.741 | L3H1 +1.741 | 0.000 | 0.000 |
| scaffolded, seed 1339 | RELAY-ONLY | 1.371 | +3.010 | L2H0 +0.876 (set of three; the others +0.012 / −0.001) | ≤ 0.027 | 0.000 |

No scaffolded backbone has a named direct head: the strongest tag-attending head holds 0.004 – 0.013 of its mass on the tag. Disclosed in the frozen file: 12 of the 600 documents also occur in the scaffolded corpus and were in these backbones' training split (anchor arm only).

#### 2. The frozen read `[verified]`

| | seed 1338 (`t_s1338`) | seed 1339 (`t_s1339`) |
|---|---|---|
| s_W / B | 0.0051 / 1.381 | 0.0026 / 1.384 |
| strongest tag-attending head from the query | L1H3, mass 0.002, enrichment 0.6 — **not named** | **L0H4, mass 0.880, enrichment 1,812 — named** |
| direct head knocked out | — | **+3.694 → NECESSARY** |
| reader set knocked out | **+3.156 → NECESSARY** (L2H1, L2H3, L2H5, L3H1, L3H5) | +0.001 → NOT-NECESSARY (six heads in layers 1 – 3) |
| union | +3.156 | +3.800 |
| per-member | L2H1 **+1.882**, L2H3 +0.149, the other three ≤ 0.006 | L0H4 +3.694, the six readers 0.000 each |
| one-head controls | L2H2: 0.000 | L0H3: 0.000; L2H1: +0.001 |
| null arm (the run at step 100,000) | 0.000 | 0.000 |
| faithfulness | 0.0 | 0.0 |
| slots read from the query (P) | 9, 14, 25, 29, 30, 46 | — (the three positions named are not read by anything necessary) |
| **category (valid)** | **RELAY-ONLY** | **DIRECT-ONLY** |

**Frozen verdict: SEED-SPLIT** — two valid, classed cells with different categories; the anchor took.

Predictions: **P1 hit** (anchor 3/3). **P2**: the outcome fell in the author's "anything else, 0.45" bucket, for a reason the author did not give — the stated reason was that a named set might read PARTIAL; instead both cells are clean and they disagree. **P3 missed**: layer 0 as a whole is necessary on one test cell, not both (§3). **P4 hit and uninformative**: the mailbox criterion fires at step 100,000 in all three seeds (42 / 47 / 90 slots) and at step 150,000 in the seed that never bound (50 slots); it marks layer 0 attending to the tag from nearby bytes, which every model does, not a relay in formation.

#### 3. Reported only, as pre-declared `[reported-only]`

- **Whole-layer ladder at the query** (TP-88's rule; all three cells valid — every head together NECESSARY, null arm moves ≤ 0.001): scaffolded seed 1337 **SINGLE-LAYER(3)** (L3 +1.96); seed 1338 **SINGLE-LAYER(2)** (L2 +2.66; L3 +0.04; L0 and L1 0.00); seed 1339 **SINGLE-LAYER(0)** (L0 +3.73; L1 – L3 ≤ 0.008). The ladder agrees with the named sets: the relay's query-side read is one late layer, the direct route is layer 0. Layer 0 reads "not necessary" for the relay models because the knock-out is applied at the query column only; the relay's first hop happens at other positions.
- **Seed 1338 at step 120,000** (its best-validation checkpoint, 30,000 steps earlier): RELAY-ONLY, valid, the same carrier — L2H1 +2.427 of a set that costs +3.326. The route did not change between the two checkpoints.
- **Overlap with the scaffolded backbone of the same seed**: slot positions share nothing (Jaccard 0.0 in both seeds; scaffolded P = {11, 12, 27} and {9, 11, 12}); reader sets overlap 0.20 / 0.29, and in seed 1338 the shared head (L3H1, the scaffolded model's carrier) is not the unscaffolded model's carrier. Seed 1338 built a relay of the same kind through different positions and one layer earlier.
- **The naming rule on pre-formation checkpoints**: at step 100,000 seed 1339's L0H4 — the head that carries its binding at 150,000 — already holds 0.072 of its mass on the tag (enrichment 18; named by the rule) while the payload reads 1.389. Seeds 1337 and 1338 have no head above 0.015. §4 shows why this is not a precursor.

#### 4. Each carrier traced back through its run `[post-hoc]`

`python tools/tp92_unscaffolded_route.py --stage curve`: mean attention over 400 documents at every saved checkpoint.

| step | seed 1339: payload nats | L0H4 mass on the tag | seed 1338: payload nats | L2H1 mass on its final slots | seed 1337 (never binds): strongest tag head, mass |
|---|---|---|---|---|---|
| 6,000 | 1.398 | 0.010 | 1.405 | 0.028 | L3H0 0.051 |
| 12,000 | 1.391 | 0.011 | 1.395 | 0.025 | L3H0 0.098 |
| 18,000 | 1.395 | 0.048 | 1.390 | 0.024 | L3H5 0.042 |
| 25,000 | 1.398 | 0.060 | 1.394 | 0.010 | L0H4 0.014 |
| 35,000 | 1.393 | 0.013 | 1.398 | 0.002 | L3H3 0.004 |
| 50,000 | 1.395 | 0.001 | 1.387 | 0.068 | L0H4 0.003 |
| 75,000 | 1.392 | 0.001 | 1.390 | 0.040 | L3H0 0.011 |
| 100,000 | 1.389 | 0.072 | 1.392 | 0.018 | L3H0 0.015 |
| 150,000 | **0.003** | **0.880** | **0.005** | **0.760** | L0H1 0.002 |

- Weak tag attention (0.04 – 0.10 of one head's mass) appears and disappears in all three runs from the first checkpoints, including the run that never binds. Seed 1339's L0H4 reached 0.06 at step 25,000, fell to 0.001 by 50,000 and was back at 0.07 at 100,000. **The step-100,000 value is inside that head's earlier range, so at this spacing it is not evidence of a precursor.** What marks the bound state is a mass near 0.8 – 0.9.
- The same head recurs within a run (L0H4 in seed 1339 at 18k, 25k, 100k and then as the carrier; L3H0 in seed 1337 at 6k, 12k, 75k, 100k without success). A weak, recurrent candidate exists long before the binding; whether its final rise is gradual over the last few thousand steps or a jump is what dense checkpoints would show.

#### 5. What this does and does not license

- **Does:** a relay does not require a scaffold. A single-separation model built one from 235 B documents alone.
- **Does:** a single attention head can read the tag directly across 235 bytes. Every 235 B model read before this was scaffolded and none had such a head (F102: no head above 1.3 % on the tag); the earlier absence was a property of those models, not of the distance.
- **Does:** F108's sentence needs a narrower subject. What the record supports now: scaffolded training yields the relay in every model read (three original backbones at two distances, three renamed-key retrains, and the three anchors here are those same originals on new documents); single-separation training yields a direct head at 55 B in every valid cell (F108, F110); single-separation training at 235 B yields a relay in one run and a direct head in the other. The mix selects the relay; removing the mix does not select the direct head.
- **Does not:** give a rate. Two bound models, one of each. Whether single-separation 235 B runs split evenly, or one route is the rare one, is unmeasured.
- **Does not:** show sufficiency, or test the relay's first hop in the unscaffolded model. "RELAY-ONLY" is the frozen rule's category: no head attends to the tag from the query, and the heads that read stamped positions near the tag are necessary. That the positions 9 – 46 carry the tag was not perturbed here (F108's slot perturbation needed neutral control positions and a loose twin).
- **Does not:** say what decides the route. The two runs share the corpus, the recipe and the code and differ in the seed, which sets both the initial weights and the order of the training windows. The scaffolded backbone of each seed (the same seed, a different corpus) built a relay in both — so seed 1339's direct head is not a property of that seed's initialisation alone `[probable; the initial weights of same-seed runs on different corpora were not compared]`.
- F100, F102, F108, F114 and F118 are untouched as measurements.

**Why it matters**: (i) The mechanism result this project carries forward changes shape: the relay and the direct head are both solutions this architecture reaches for the same dependency at the same distance, and a short-separation mix is what makes the choice consistent. (ii) The formation experiment a successor inherits now has two different objects to watch: seed 1338 forms a relay between steps 100,000 and 120,000, seed 1339 forms a direct head between 110,000 and 150,000; both runs replay. (iii) A method note: a one-checkpoint trace read as a precursor would have been wrong — the pre-declared read at step 100,000 named seed 1339's future carrier, and only the full trace showed the same head at the same strength 75,000 steps earlier. A "precursor" needs the series, not the point.

**Status**: noted — closes F118's open question 1. Verifier `python tools/verify_finding.py F119` (owner-local `outputs/tp92/`). The two test checkpoints, the pre-formation checkpoints and the six scaffolded backbones were copied to the successor workspace (`Model-Training/artifacts/`, sha256 manifest) on 2026-11-15.

**Open question**: (1) The split's rate and cause: more seeds (each about 45 minutes of GPU, two in three bind), or the same seed with a different window order. (2) The two formation windows at dense checkpoints (F118 open question 3), now one per route. (3) Whether the unscaffolded relay's slots carry the tag (a slot perturbation needs a matched control position set; 53 of 226 candidate positions are stamped). (4) Whether the direct-head model and the relay model differ in anything a user of the model would see: robustness to a shifted tag position, to a longer filler, to a second tag.

**Dated note — 2026-12-07 (before publication): narrowed by F123 and F126.** The sentences that a short-separation mix makes
the route consistent and selects the relay rest on the scaffolded models of three seeds read by then (original backbones and
renamed-key retrains). Two fresh seeds of the mix recipe, under a class rule frozen before any run, gave one RELAY-ONLY model
and one that reads BOTH at 235 B and is DIRECT-ONLY at 55 B, so the mix gave a relay in 4 of 5 seeds (F123). At matched
documents and step budget the route still follows the gap mix (F126: the one-gap arms DIRECT-ONLY 3 of 3, the mix arm
RELAY-ONLY 3 of 3).
