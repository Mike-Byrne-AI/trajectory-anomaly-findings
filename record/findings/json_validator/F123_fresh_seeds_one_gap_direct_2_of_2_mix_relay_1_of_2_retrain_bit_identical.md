### F123 — Fresh seeds of the two recipes, read under a rule frozen before any run (pre-registered; 9 training runs, each once): OVERALL **SPLIT**. The one-gap 55 B recipe CONFIRMS (both new models DIRECT-ONLY at 55 B, one first-layer head necessary alone in each). The mix recipe is SPLIT, 1 of 2: seed 1341 is RELAY-ONLY at 235 B, seed 1340 reads **BOTH** (a first-layer head with 0.23 of its attention on the tag 235 B back and the reader set are each PARTIAL, all named heads together NECESSARY) and is DIRECT-ONLY at 55 B. So "the mix gives a relay" is 4 of 5 seeds, not a rule, and a mix model can hold a head that reads the tag across 235 B. The seed 1337 retrain with the package's trainer equals the shipped model bit for bit (43 of 43 tensors).

**Status**: pre-registered (`config/backbone_fresh_seeds_frozen.json`, sha256 `1d841929…`, committed in `a495298` before any anchor was
read or any run made; the tool that made the reads, `tools/backbone_fresh_seeds.py`, is unchanged since `623748d`). Nine training runs
on the build box's GPU, each made once, none failed, launched detached at the owner's go-ahead; every read on CPU, each once. Tracked
extract `results/backbone_fresh_seeds.json` (written by `tools/backbone_fresh_collect.py`); runs, cells and units in gitignored
`outputs/backbone_fresh/`. Phase D of `docs/BACKBONE_PLAN_2026-11-28.md` (D-1 and D-2). 2026-12-03.

**Why it was run.** F108 and F119 describe six models: three trained on a mix of five gaps, all relays; three trained on one gap of
55 B, all direct heads. A description of six models is not a prediction. The backbone release ships those six with a trainer, so the
sentence "the mix gives a relay, one gap gives a direct head" was written down as a prediction for two seeds that did not exist, with
the classes and the anchors fixed first, and the result was to be published whatever it read.

**Design, as frozen.**
- Runs: the one-gap 55 B recipe (3,000 documents, 2,000 steps) and the mix recipe (6,000 documents over gaps of 23, 55, 119, 167 and
  235 B, 6,000 steps) at seeds 1340 and 1341, each rigid (the answer set by the tag) and loose (the answer drawn at random); and the
  mix recipe, rigid, at seed 1337 again (D-1, the model the package ships). Trainer and generator: the `binding-backbone` package's
  (`train.py`, `generate.py`, `model.py`, `tokenizer.py`, their sha256 pinned by the freeze; every run's manifest holds the same
  four). Nothing is selected: every run that finishes is read at its best-validation-loss state, which is the record's convention.
- Read: `tools.tp79_run.binding_cell_run` (trace, naming rule, knock-outs at the query by mean ablation, one-head control) classed by
  `tools.g30_verdict` under the rule block of `config/tp79a_frozen.json`, unchanged. Language-model readout only. Each model on its
  own held-out documents (split seed 42); the loose twin of the same seed is the null arm.
- Anchors: the record's three models of each recipe through the same read. A recipe counts only if at least two of three give the
  predicted class.
- Deciding cells: the new mix models at 235 B (predicted RELAY-ONLY); the new one-gap models at 55 B (predicted DIRECT-ONLY). Any other
  valid category counts as not as predicted. Recipe class CONFIRMS (2 of 2), SPLIT (1), REFUTES (0), VOID, HALTED; overall CONFIRMS
  only if both recipes confirm.
- Reported and deciding nothing: the mix models at 55 B; every head knocked out alone in every new model at every gap it was trained
  on (the instrument of F122); how many first-layer heads a one-gap model needs.
- Retrain gates (D-1): the corpus has the shipped corpus's sha256; under 0.05 nats at 235 B; its 235 B cell valid and RELAY-ONLY.
  Equality of the weights with the shipped checkpoint: reported, not gated.

**Observation, the runs.** Each made once (`attempts` 1 for all nine in the ledger).

| run | steps | best step | validation loss there | seconds | of which validation |
|---|---|---|---|---|---|
| `one-gap-55_1340` | 2,000 | 1,400 | 1.1713 | 211 | 169 |
| `one-gap-55-loose_1340` | 2,000 | 1,400 | 1.1869 | 353 | 303 |
| `one-gap-55_1341` | 2,000 | 1,600 | 1.1716 | 374 | 300 |
| `one-gap-55-loose_1341` | 2,000 | 1,600 | 1.1870 | 254 | 208 |
| `mix_1337` (retrain) | 6,000 | 5,600 | 1.3989 | 1,899 | 1,791 |
| `mix_1340` | 6,000 | 5,400 | 1.3988 | 1,740 | 1,639 |
| `mix-loose_1340` | 6,000 | 5,400 | 1.4043 | 1,711 | 1,611 |
| `mix_1341` | 6,000 | 4,800 | 1.3989 | 1,731 | 1,630 |
| `mix-loose_1341` | 6,000 | 5,800 | 1.4046 | 1,748 | 1,646 |

The seconds are of a detached task on a shared machine, started by Task Scheduler at below-normal priority and raised to normal by
hand during the fifth run (the plan's log, 2026-12-03); they are an upper bound on what a run costs there, and 94 % of a mix run is
the validation pass over every held-out window every 200 steps.

**Observation, the retrain (D-1).** All three gates pass: the corpus sha256 is the shipped corpus's; 0.0098 nats at 235 B; the cell is
valid and RELAY-ONLY (readers L3H1 and L3H5 together +1.958, L3H5 alone +1.956, as the shipped model's anchor cell). Reported: the
retrain's weights equal the shipped checkpoint's in 43 of 43 tensors, largest difference 0.0; every training loss and every
validation loss of the two logs is equal; the same step is saved as best (5,600); the same documents are held out. The shipped model
was trained on 2026-11-07 by the record's `src/train.py` from a tree with uncommitted changes; the retrain used the package's forked
trainer on 2026-12-03.

**Observation, the cells.** n = held-out documents at that gap; s = intact surprisal at the answer in nats; B = ln 4 − s; costs are
the rise in s when the set is knocked out; "tag" is the named direct head's attention on the tag from the query. Every cell is valid:
the one-head controls of the 16 cells move at most 0.063 nats (0.001 in the seven new ones) and the null arms at most 0.0011.

| cell | role | n | s | B | direct head (tag) | cost: direct | readers | cost: readers | cost: all named | category |
|---|---|---|---|---|---|---|---|---|---|---|
| mix 1337, 235 B | anchor | 241 | 0.0098 | 1.376 | none named | n/a | L3H1, L3H5 | +1.958 | +1.958 | RELAY-ONLY |
| mix 1338, 235 B | anchor | 241 | 0.0178 | 1.368 | none named | n/a | L3H1 | +1.885 | +1.885 | RELAY-ONLY |
| mix 1339, 235 B | anchor | 241 | 0.0149 | 1.371 | none named | n/a | L2H0, L2H2, L3H4, L3H5 | +2.329 | +2.329 | RELAY-ONLY |
| one-gap 1337, 55 B | anchor | 600 | 0.0141 | 1.372 | L0H1 (0.426) | +4.303 | 16 heads | +0.057 | +0.992 | DIRECT-ONLY |
| one-gap 1338, 55 B | anchor | 600 | 0.0464 | 1.340 | L0H2 (0.246) | +2.090 | 15 heads | −0.030 | +1.225 | DIRECT-ONLY |
| one-gap 1339, 55 B | anchor | 600 | 0.0132 | 1.373 | L0H5 (0.336) | +3.891 | 18 heads | +0.077 | +1.915 | DIRECT-ONLY |
| **mix 1340, 235 B** | test | 241 | 0.0318 | 1.355 | L0H4 (0.232) | +0.240 | 9 heads | +0.541 | +2.045 | **BOTH** |
| **mix 1341, 235 B** | test | 241 | 0.0158 | 1.370 | none named | n/a | L3H1 to L3H5 | +2.503 | +2.503 | **RELAY-ONLY** |
| **one-gap 1340, 55 B** | test | 600 | 0.0204 | 1.366 | L0H4 (0.553) | +4.709 | 16 heads | +0.020 | +2.267 | **DIRECT-ONLY** |
| **one-gap 1341, 55 B** | test | 600 | 0.0137 | 1.373 | L0H0 (0.212) | +2.778 | 14 heads | +0.038 | +2.079 | **DIRECT-ONLY** |
| mix 1337, 55 B | reported | 259 | 0.0086 | 1.378 | L0H1 (0.113) | +0.001 | 16 heads | +2.074 | +2.723 | RELAY-ONLY |
| mix 1338, 55 B | reported | 259 | 0.0141 | 1.372 | L0H2 (0.288) | +0.011 | 14 heads | +1.667 | +2.348 | RELAY-ONLY |
| mix 1339, 55 B | reported | 259 | 0.0115 | 1.375 | L0H5 (0.109) | +0.002 | 13 heads | +2.986 | +2.728 | RELAY-ONLY |
| mix 1340, 55 B | reported | 259 | 0.0104 | 1.376 | L0H4 (0.745) | +1.650 | 16 heads | +0.048 | +2.001 | DIRECT-ONLY |
| mix 1341, 55 B | reported | 259 | 0.0083 | 1.378 | L0H5 (0.157) | +0.001 | 15 heads | +1.515 | +1.830 | RELAY-ONLY |
| mix 1337 retrain, 235 B | retrain | 241 | 0.0098 | 1.376 | none named | n/a | L3H1, L3H5 | +1.958 | +1.958 | RELAY-ONLY |

- The nine record cells give the record's classes through this read (the anchors were read before any training run): both anchors
  take, 3 of 3 each.
- BOTH is the frozen rule's name for a cell where neither the direct head nor the reader set is NECESSARY and all named heads
  together are. In the seed 1340 cell the direct head costs 0.18 B and the nine readers 0.40 B (both PARTIAL), the ten together
  1.51 B. Of the named heads knocked out alone there, L3H4 costs +0.346 and L0H4 +0.240; no other costs more than 0.013.
- Both new mix models learn the 235 B link within 6,000 steps (0.0318 and 0.0158 nats), as the record's three did.

**Observation, the classes.**
- one-gap 55 B: **CONFIRMS**, 2 of 2 DIRECT-ONLY (anchor 3 of 3).
- mix: **SPLIT**, 1 of 2 RELAY-ONLY; the other is BOTH (anchor 3 of 3).
- overall: **SPLIT**.

**Observation, every head alone in the new models (reported).** The heads that read NECESSARY (cost at least 0.5 B) or PARTIAL (0.15 B
to 0.5 B) alone; cost in nats, with the head's attention on the tag in brackets. The loose twins are not learned at any gap (0.227 to
0.295 of the documents right, B between −0.013 and +0.010) and are not read.

| model | 23 B | 55 B | 119 B | 167 B | 235 B |
|---|---|---|---|---|---|
| mix 1340 | L0H4 +1.804 (0.792) | L0H4 +1.650 (0.745) | partial: L0H4 +0.593 (0.637) | partial: L0H4 +0.270 (0.536) | partial: L0H4 +0.240 (0.232), L3H4 +0.346 (0.000) |
| mix 1341 | partial: L3H3 +0.631 | partial: L3H3 +0.478 | L3H3 +0.971 | L3H3 +1.102 | L3H3 +1.057 |
| mix 1337 retrain | L3H5 +2.112 | L3H5 +2.588 | L3H5 +2.341 | L3H5 +1.675 | L3H5 +1.956 |
| one-gap 1340 | | L0H4 +4.709 (0.554) | | | |
| one-gap 1341 | | L0H0 +2.778 (0.214) | | | |

- Seed 1340's mix model answers every held-out document right at every gap. Its first-layer head L0H4 holds 0.79, 0.75, 0.64, 0.54
  and 0.23 of its attention on the tag at the five gaps and costs 1.32, 1.20, 0.43, 0.20 and 0.18 of B alone: necessary at the two
  short gaps, partial at the three long ones. At 235 B the last-layer head L3H4, whose largest attention is on byte 11 (0.233), is
  partial beside it (0.26 B); at the four shorter gaps L3H4 costs at most 0.061 nats.
- Seed 1341's mix model has one reader, L3H3, with 0.91 to 0.92 of its attention on byte 27 from 55 B on. It is necessary alone at
  119, 167 and 235 B and partial at 23 and 55 B, where no head is necessary alone; the 55 B cell is RELAY-ONLY because its reader set
  together is necessary (+1.515) and the direct head is not (+0.001).
- Each new one-gap model has one first-layer head necessary alone; the second-costliest head costs 0.002 and 0.013 nats. With the
  record's three (F122: one, two, one), one of five one-gap 55 B models has two such heads.
- For comparison, from `results/backbone_release_sweeps.json`: in the record's six mix models (three original, three with renamed
  keys) the largest attention any head holds on the tag from the query is 0.004 to 0.013 at 235 B, 0.11 to 0.29 at 55 B and 0.20 to
  0.46 at 23 B. Seed 1340 has 0.232, 0.745 and 0.792.

**The guesses written at the freeze, scored.** P1, both anchors take (about 0.9): right. P2, the mix recipe confirms (about 0.75):
wrong; its "against" line had named a new seed that builds a direct head beside the relay. P3, the one-gap recipe confirms (about
0.75): right. P4, overall confirms (about 0.55): wrong. P5, the retrain passes its gates (about 0.9): right; its weights equal the
shipped ones (about 0.6): right.

**Interpretation.**
- [verified] The one-gap half of the prediction held on two seeds that did not exist when it was written: at 55 B the one-gap recipe
  has given a direct head in 5 of 5 models, under a valid control each time.
- [verified] The mix half did not hold as a rule. At 235 B the mix recipe has given RELAY-ONLY in 4 of 5 seeds; the fifth carries
  the link with a direct head at 23 and 55 B and with a direct head and later heads that back each other up at 235 B (each alone
  PARTIAL, together NECESSARY). At 55 B it is likewise 4 of 5 RELAY-ONLY and one DIRECT-ONLY. Two new seeds give no rate.
- [verified] A direct head across 235 B is not kept out by the mix. F102 found no head with more than 1.3 % of its attention on the
  tag at 235 B in the three mix models and F119 called its absence a property of mix-trained models; seed 1340's L0H4 holds 23 % there
  and its knock-out is PARTIAL. What F119 showed for one-gap training at 235 B (the route is left to the run) is now seen under the
  mix as well, at a lower rate in the eight mix-recipe models read so far (seven relays counting F114's three renamed-key models,
  one not).
- [verified] The mix still does what F100 measured: all five seeds learn the 235 B link within 6,000 steps, whichever route they
  build.
- [verified] The package's trainer reproduces the shipped model exactly on this machine, 26 days later and from another tree. This
  extends F120's replay result from the record's trainer to the fork, over 6,000 GPU steps of the mix recipe, for one seed.
- [probable] Seed 1340's first-layer head is unusually strong at the short gaps (0.79 of its attention on the tag at 23 B against at
  most 0.46 in the six record models). One reading is that a direct head that forms early and reaches far leaves less for a relay to
  do. [imagined] Nothing here tests it: the runs save the best state only, so the order in which the two routes formed was not seen.
- [verified] What the frozen rule calls BOTH was read on one model at one gap. The reader set of that cell is nine heads named by the
  permissive mass rule on a document with 92 stamped slots (the F108 trap); only one of the nine costs more than 0.013 nats alone.
  No pair of heads was knocked out, and no swap or path patch was made on this model.

**What this qualifies.** Nothing below is edited.
- F108's headline, "the mechanism follows the training CURRICULUM": true of the three mix models and three one-gap models it read.
  With two more seeds of each, the one-gap side holds 5 of 5 and the mix side 4 of 5.
- F108's "(c-55) RELAY-ONLY 3/3; one reader per seed carries both distances; the Layer-0 direct head a no-op": in seed 1340 the
  first-layer head is the carrier at 55 B (+1.650) and the readers are not (+0.048).
- F119's "the mix selects the relay (every scaffolded model)" and "its absence in F102 was a property of scaffolded models, not of
  the distance": every scaffolded model read by then. A scaffolded model with a head reading the tag at 235 B now exists.
- F102's "the direct Layer-0 head is DISPENSABLE and absent at 235 B": of those three models.
- F122: unchanged. Its count of first-layer heads necessary alone in one-gap 55 B models (one, two, one) gains two models with one.
- `docs/writeup/MECHANISM_NOTE.md` (result 2 of its summary, sections 5 and 7) and the `binding-backbone` package's README and NOTES,
  wherever they say what a mix of gaps gives, are corrected in phase E and in build 3 of the plan. The six models the package ships
  are the record's and are unchanged.
- The pitfalls row of `CLAUDE.md` on relays (F102, F108, F119) gains a sentence.

**Open.**
- The rate. Five seeds of the mix, one not a relay; two more seeds would not settle a rate either.
- What seed 1340's model does at 119 to 235 B: which heads besides L0H4 and L3H4 carry the link there, and whether they are a relay
  through stamped slots or something else. Pairs of heads were not knocked out.
- Why seed 1340 differs. The trainer is bit-reproducible on this machine (F120, and the retrain above), so its run can be made again
  with a checkpoint at every stretch of steps and each route watched forming, as F120 did for the one-gap 235 B runs.
- Whether the new models' necessary heads stay necessary with the document moved later in the window (F122's shift test) was not
  read.
- The new models are not in the released package, and where they would live is the owner's decision (D1 of the plan).

**Verifier**: none added. `tests/test_backbone_fresh_seeds.py` (41 tests) holds the tool's pure pieces and the frozen file against
the tool, and the tracked extract against the freeze: nine runs made once by the pinned trainer, every cell's class made again from
its stored knock-outs, the stored cells' checkpoint hashes against the stored runs', the every-head-alone classes against the
thresholds, and the retrain's equality.

**Dated note — 2026-12-07 (before publication): F124, and the quoted passages.** The description above of seed 1340's mix
model at 235 B, a direct head and later heads that back each other up, was not tested as redundancy: no pair of heads was
knocked out, as this file says. Under resample ablation F124 found two of its heads each necessary alone at 235 B, the
first-layer head L0H4 and the last-layer head L3H4. Under "What this qualifies", the passage quoted for F108 and the first
quoted for F119 ("the mix selects the relay (every scaffolded model)") follow the record's summary wording (the json_validator
line of FINDINGS.md and the record's working instructions), not the finding files' bodies; the second quoted for F119 restates
F119's own "the earlier absence was a property of those models, not of the distance".
