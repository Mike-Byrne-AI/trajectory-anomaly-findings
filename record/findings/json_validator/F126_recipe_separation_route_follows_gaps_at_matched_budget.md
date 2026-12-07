### F126 — The recipe separation (pre-registered, nine training runs): at a matched number of training documents and a matched 6,000-step budget, the binding route still follows the gap mix. **ROUTE-FOLLOWS-GAPS**: the two new one-gap arms (as many documents as the mix, or trained as long) read DIRECT-ONLY 3 of 3 each, the mix arm with as few documents as the one-gap recipe reads RELAY-ONLY 3 of 3 (at 55 B and at 235 B), and both matched pairs separate. What the design does NOT match is the SAVED step: best-validation selection saved the mix side later in both pairs, and the og-long arm is the shipped one-gap model plus at most 1,000 steps (seed 1339's saved weights ARE the shipped model's).

**Status**: pre-registered. `config/backbone_recipe_separation_frozen.json` (sha256 `96b31ae5…`) was written at 06:31:35 UTC on
2026-12-04 and the first run started at 06:32:20 UTC; the frozen file was NOT committed before the runs (it records `git_dirty: true`
over commit `9fae56e`), so the order rests on those times and on no model of any arm existing at the freeze (its disclosure). Nine runs
with the `binding-backbone` package's trainer on the build box's GPU, each once; the three seed-1339 runs were launched a second time
under the plan's rule 3 (see the runs). Every cell read once; every new model's every-head sweep read once. Tool
`tools/backbone_recipe_separation.py` (`--stage train|cells|heads`, `--verdict`); collector `tools/backbone_separation_collect.py`;
tracked extract `results/backbone_recipe_separation.json`; run, cell and head files in gitignored `outputs/backbone_separation/`.
Item H1 of `docs/BACKBONE_FOLLOWUPS_2026-12-04.md`. 2026-12-04.

**Why it was run.** The two recipes of the backbone release differ in more than the gaps: the one-gap 55 B recipe trains on 2,400
documents for 2,000 steps, the mix recipe on 4,800 documents of five gaps for 6,000 steps. F108 / F123 tie the route to the recipe
(one gap: a first-layer head carries the tag; mix: a relay), and both outside readers of the backbone plan's phase F named "which of
those differences matters" among their first three changes. This experiment varies the number of documents and the step budget
with the gap mix held fixed.

**Design, as frozen.**
- Arms (each at seeds 1337, 1338, 1339, rigid only, the package trainer's defaults: batch 16, AdamW 3e-4, clip 1.0, validation
  every 200 steps on every held-out window, the best-validation state saved; a fifth of the documents held out, split seed 42):
  - `og-long`: the release's one-gap 55 B corpus (3,000 documents, 2,400 trained on), 6,000 steps;
  - `og-big`: a one-gap 55 B corpus of 6,000 documents (4,800 trained on; its first 3,000 are og-long's), 6,000 steps;
  - `mix-fewdocs`: the first 3,000 documents of the mix corpus (2,400 trained on), 6,000 steps.
- Pairs, matched on documents trained on and on the step budget: A = `og-long` against `mix-fewdocs` (2,400; 6,000);
  B = `og-big` against the shipped mix models (4,800; 6,000), whose side is F123's three anchor cells at 55 B (not read again;
  sha256 frozen).
- Read: the record's one-head rule (`tools.tp79_run.binding_cell_run` evaluated by `tools.g30_verdict.evaluate_cell` under
  `config/tp79a_frozen.json`, unchanged; language-model readout only) on each model's held-out documents at 55 B, three seeds an arm.
- Classes: an arm's majority is a category held by at least 2 of its 3 cells; it KEEPS if that is its family's shipped class
  (one gap DIRECT-ONLY, mix RELAY-ONLY), MOVES if another valid category. A pair SEPARATES iff its one-gap side is DIRECT-ONLY and
  its mix side RELAY-ONLY. Overall: ROUTE-FOLLOWS-GAPS if every arm keeps; BUDGET-MOVES-ROUTE if any arm moves; VOID; INCONCLUSIVE.
- Flag: an og-long cell whose saved state is from step 2,000 or earlier is STEPS-NOT-USED (trained no longer than the shipped
  recipe); it still counts by its category.
- Reported only: mix-fewdocs at 235 B; every head alone in every new model (phase A's `sweep_read` and thresholds); per run the
  saved step, the passes over the training stream, and for og-long the first training step whose loss differs from the shipped
  one-gap run's and whether its weights equal the shipped model's.
- Bound, as frozen: three seeds per arm; one corpus per arm; 6,000 steps; necessity by mean ablation at the query; documents at byte
  0 of the window; what comes with the gap mix (bindings per window at each gap, passes over the stream, stream length) is not
  separated from it.

**Observation, the runs.** Saved step = the best-validation step (the state read); passes = training targets presented by that step
(16 × 256 per step) over the training stream's length.

| run | attempts | saved step | validation | passes at saved step | og-long: first step whose loss differs from the shipped run | weights = shipped |
|---|---|---|---|---|---|---|
| og-long_1337 | 1 | 2200 | 1.1717 | 54.4 | none in its 2,000 steps | no |
| og-big_1337 | 1 | 4600 | 1.1688 | 56.9 | – | – |
| mix-fewdocs_1337 | 1 | 3200 | 1.4074 | 40.6 | – | – |
| og-long_1338 | 1 | 2600 | 1.1713 | 64.3 | none in its 2,000 steps | no |
| og-big_1338 | 1 | 3000 | 1.1689 | 37.1 | – | – |
| mix-fewdocs_1338 | 1 | 3800 | 1.4073 | 48.2 | – | – |
| og-long_1339 | 2 | 1600 | 1.1710 | 39.6 | none in its 2,000 steps | **yes** (STEPS-NOT-USED) |
| og-big_1339 | 2 | 4000 | 1.1694 | 49.5 | – | – |
| mix-fewdocs_1339 | 2 | 3800 | 1.4072 | 48.2 | – | – |

The shipped models, for the pairs (`binding_backbone/models.json`, and the checkpoints' own `best_val_step`): one-gap 55 B saved at
step 1,600 in all three seeds, mix at 5,600 / 5,000 / 5,000.

The second attempts: at 08:16:32 UTC `og-long_1339` failed after step 4,400 (`CUBLAS_STATUS_EXECUTION_FAILED`) while other sessions'
process pools held nearly all of the box's commit memory, and the runner went on to `og-big_1339` and `mix-fewdocs_1339`, which
failed within three seconds (CUDA out of memory, the CUDA context already broken) without training. Each of the three was launched
once more (08:18 UTC; 19:44 UTC; 20:02 UTC), the runner stopped by its STOP file after each of the first two so that a second fault
could not use up a later run's last attempt. All three finished; the runner's ledger ends `finished, failed 0`. The trainer is
deterministic, so a first attempt that trained part way changes nothing in the second.

**Observation, the cells.** n = held-out documents at that gap; s = the intact surprisal at the answer; B = ln 4 − s; knock-out = rise
in surprisal at the answer (nats; N necessary ≥ 0.5 B, n not); R = the named relay readers (their count), U = direct ∪ R; control =
the largest of the cell's one-head controls (one control head for each knocked-out set, TP-79a). "Direct" = the head the naming
rule names (the highest mean attention on the tag at the query over all layers, named only if at least 0.05 and enriched at least
3 times against the filler), with its attention share on the tag. The last column is the every-head sweep.

| cell | n | s | B | class | direct (tag share) | knock-out direct | R (count) | U | control | heads necessary alone |
|---|---|---|---|---|---|---|---|---|---|---|
| og-long 55 B s1337 | 600 | 0.0099 | 1.376 | DIRECT-ONLY | L0H1 (0.447) | +5.201 N | +0.185 n (17) | +0.991 N | +0.001 n | L0H1 |
| og-big 55 B s1337 | 1200 | 0.0033 | 1.383 | DIRECT-ONLY | L0H1 (0.453) | +4.584 N | +0.001 n (13) | +3.186 N | +0.000 n | L0H1 |
| mix-fewdocs 55 B s1337 | 127 | 0.0477 | 1.339 | RELAY-ONLY | L0H1 (0.111) | +0.005 n | +3.142 N (14) | +3.108 N | +0.000 n | L3H1 |
| mix-fewdocs 235 B s1337 | 131 | 0.0648 | 1.322 | RELAY-ONLY | none | – | +2.946 N (3) | +2.946 N | −0.000 n | L3H1 |
| og-long 55 B s1338 | 600 | 0.0057 | 1.381 | DIRECT-ONLY | L0H2 (0.336) | +1.078 N | +0.001 n (15) | +0.131 n | +0.000 n | L0H1, L0H2 |
| og-big 55 B s1338 | 1200 | 0.0050 | 1.381 | DIRECT-ONLY | L0H2 (0.509) | +3.640 N | +0.000 n (14) | +2.684 N | +0.000 n | L0H2 |
| mix-fewdocs 55 B s1338 | 127 | 0.0226 | 1.364 | RELAY-ONLY | L0H2 (0.209) | +0.043 n | +2.040 N (16) | +2.527 N | +0.000 n | L3H4 |
| mix-fewdocs 235 B s1338 | 131 | 0.0369 | 1.349 | RELAY-ONLY | none | – | +2.355 N (4) | +2.355 N | −0.000 n | L3H4 |
| og-long 55 B s1339 | 600 | 0.0132 | 1.373 | DIRECT-ONLY | L0H5 (0.336) | +3.891 N | +0.077 n (18) | +1.915 N | +0.000 n | L0H5 |
| og-big 55 B s1339 | 1200 | 0.0037 | 1.383 | DIRECT-ONLY | L0H5 (0.373) | +5.526 N | +0.005 n (16) | +2.950 N | +0.000 n | L0H5 |
| mix-fewdocs 55 B s1339 | 127 | 0.0176 | 1.369 | RELAY-ONLY | L0H5 (0.159) | +0.007 n | +2.919 N (14) | +3.571 N | −0.000 n | L2H0 |
| mix-fewdocs 235 B s1339 | 131 | 0.0231 | 1.363 | RELAY-ONLY | none | – | +2.327 N (2) | +2.327 N | +0.000 n | L2H0 |

Every cell is valid (faithfulness, control, null arm). No head reads PARTIAL in any sweep. The table was written by a script from the
cell files and the extract.

**Observation, the classes.** og-long DIRECT-ONLY 3 of 3, KEEPS; og-big DIRECT-ONLY 3 of 3, KEEPS; mix-fewdocs RELAY-ONLY 3 of 3,
KEEPS; the shipped mix (F123's anchors at 55 B) RELAY-ONLY 3 of 3. Pair A separates, pair B separates. **OVERALL ROUTE-FOLLOWS-GAPS.**
The stored verdict file and the collector's recomputation from the cells agree. One og-long cell is STEPS-NOT-USED (seed 1339).

**The guesses written at the freeze, scored.** P1, og-big keeps (about 0.65): right. P2, mix-fewdocs keeps (about 0.65): right.
P3, og-long keeps (about 0.85): right. P4, overall ROUTE-FOLLOWS-GAPS (about 0.4): right. P5, og-long saves a state after step 2,000
in at least 2 of 3 runs (about 0.5): right, 2 of 3. P6, every new model learns the link at 55 B, B ≥ ln 4 / 2 (about 0.9): right
(B 1.339 to 1.383). P5's note in the frozen file ("about 170 passes over a 146 KB stream by step 6,000") does not match the frozen
file's own exposure table (148.4 passes over a 165,598-byte stream); the guess is scored on its stated condition, which does not
depend on that arithmetic.

**Interpretation.**
- `[verified]` At these seeds, neither the number of training documents nor the step budget moved a route. A one-gap model with as
  many documents as the mix and its full budget (og-big) uses a first-layer head, like the shipped one-gap models; a mix model with as
  few documents as the one-gap recipe (mix-fewdocs) uses a relay, at 55 B and at 235 B, like the shipped mix models.
- `[verified]` The saved step is not matched, and it differs in the same direction in both pairs: pair A one-gap side 1,600 to 2,600,
  mix side 3,200 to 3,800; pair B one-gap side 3,000 to 4,600, mix side 5,000 to 5,600. So the design separates the gap mix from the
  number of documents and from the step budget, NOT from "the mix's best state comes later". The two cannot be pulled apart by
  more of the same runs: F100's 2,000-step tier of the mix recipe was VOID (seed 1337 did not take at 55 B), so a mix model stopped as
  early as the one-gap models may not bind at all.
- `[verified]` og-long varies the steps very little. Its training losses equal the shipped one-gap run's at every one of the shipped
  run's 2,000 steps in all three seeds (the trainer is deterministic and the corpus and seed are the shipped ones), the validation
  loss rose again after steps 1,600 to 2,600, and the state read is the shipped model's (seed 1339) or that model, kept at step 1,600, trained
  600 or 1,000 steps further (seeds 1337, 1338). Pair A is in effect "the shipped one-gap model against a mix model with as few documents"; pair
  B carries the matched documents and budget.
- `[verified, post hoc]` Within each seed, all three arms name the same first-layer head as the tag head (seed 1337 L0H1, 1338 L0H2,
  1339 L0H5), with 0.34 to 0.51 of its attention on the tag in the one-gap arms and 0.11 to 0.21 in mix-fewdocs; it is necessary
  alone in all six one-gap cells and in none of the three mix-fewdocs cells (at most 0.043 nats). The three arms of a seed start from
  the same weights: the trainer calls `torch.manual_seed(seed)` and builds the model before anything else draws from torch (read in
  the code; the initial tensors were not compared). The one-gap arms' necessary heads are among the shipped one-gap models' of the same
  seed (F124's table: L0H1; L0H1 and L0H2; L0H5); og-big_1338 needs only L0H2 of seed 1338's two. The relay reader is less fixed: mix-fewdocs's reader equals the shipped mix model's of the same seed
  in 1 of 3 (seed 1339, L2H0; seeds 1337 and 1338: L3H1 against L3H5, L3H4 against L3H1).
- `[probable]` A reading of the last point: the initial weights choose which first-layer head attends to the tag, and the gap mix
  decides whether the model comes to rely on it. Not pre-registered; three seeds.
- `[verified]` As in the record's three one-gap anchors (direct 4.303 / 2.090 / 3.891 against U 0.992 / 1.225 / 1.915), knocking out
  U costs less than knocking out the direct head alone in all six new one-gap cells; in og-long_1338 U falls below the threshold
  (0.131 against the direct head's 1.078). Mean ablation of the later-layer heads together with the direct head partly undoes the
  direct head's cost. Seen, not explained; the class rule does not use U for DIRECT-ONLY.

**What this qualifies.** Nothing below is edited.
- F108 / F123's tie of route to recipe: of the three things the recipes differ in, the number of documents and the step budget do
  not carry it at these seeds; the gap mix does, together with what comes with it (bindings per window at each gap, passes, stream
  length) and the later saved step.
- F123's "the mix selects the relay in 4 of 5 seeds": unchanged; mix-fewdocs adds 3 of 3 with fewer documents. Three seeds an arm
  cannot see a minority like F123's seed 1340.
- The `binding-backbone` README's "nothing here says which of those differences matters" and "no run here separates those": the
  plan's H5 replaces them with this result and its bound.

**Open.**
- A mix model read at the one-gap models' saved steps (exact-step checkpoints, `train.py --checkpoint-steps` in the record) would
  test the saved-step leg directly; not run.
- Seeds 1340 and 1341 in the three arms; whether mix-fewdocs's route at 235 B holds at more seeds.
- Bindings per window and passes against the gap mix: not separated here.

**Verifier**: none added. `tests/test_backbone_recipe_separation.py` holds the tool's pure pieces and the collector.

**Dated note — 2026-12-07 (before publication): who read.** The outside readers of the backbone plan's phase F named above
were two new Claude (Opus) sessions, not people.
