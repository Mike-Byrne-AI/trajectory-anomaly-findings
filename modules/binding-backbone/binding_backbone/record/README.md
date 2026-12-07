# The record's result files: what the keys mean

Nine files: the record's own measurements on the six models inside this package, copied as the record wrote them
(with LF line endings).

| Files | Model (its name in `../models.json`) | Documents measured |
|---|---|---|
| `c235_s1337.json`, `c55_s1337.json` | `mix/1337`, the model in `../backbone/` | its held-out documents with the query 235 bytes after the tag (241) or 55 bytes after it (259) |
| `c235_s1338.json`, `c55_s1338.json` | `mix/1338` | the same documents |
| `c235_s1339.json`, `c55_s1339.json` | `mix/1339` | the same documents |
| `a55_s1337.json`, `a55_s1338.json`, `a55_s1339.json` | `one-gap-55/1337`, `one-gap-55/1338`, `one-gap-55/1339` | the 600 held-out documents of the one-gap corpus, the query 55 bytes after the tag |

In every file the tag is at byte 8 and the query (the byte just before the answer) is 235 or 55 bytes after it, at
byte 243 or 63. Every `s` is the model's surprisal at the answer byte in nats, averaged over those documents: near 0
when it knows the answer, ln 4 = 1.386 when it guesses among the four letters. The quick start reads the two files of
`mix/1337`; `python -m binding_backbone.contrast` reads all nine. Both read only `n_docs`, `with.s` and, under
`interventions`, the `s` of each entry and the `groups` of each set; the quick start also reads `named.readers` and
`faithfulness`. Two things the files mention are not in this folder: the small trained readout ("probe") behind every
`a` and `acc`, and the second model behind `loose` and `null_arm`.

## Top level

| Key | Meaning |
|---|---|
| `cell`, `stratum`, `kind` | the run's name; the layout (`c-235`: a mix model, query 235 bytes after the tag; `a-55`: a one-gap model, 55 bytes); the task (`binding`) |
| `n_docs`, `K` | how many held-out documents were measured; how many tags there are (4) |
| `with` | the model with nothing knocked out. `s`: surprisal at the answer. `a`: how well the probe recovers the tag from the model's state at the query, as a macro one-vs-rest AUROC (1.0 perfect, 0.5 chance). `f`: the same score for a floor that reads only the 9 bytes ending at the query and so cannot see the tag (about 0.5) |
| `named` | the heads the record's naming rule picked from attention alone; see below |
| `slot_positions_P` | bytes (absolute positions) in the mailbox on which some named reader puts at least 0.10 of its attention from the query |
| `interventions` | knock-outs at the query, by set; see below |
| `null_arm` | the set `U` knocked out in the second model, trained on documents where the tag does not decide the answer: `s_w` its surprisal with nothing knocked out, `s_ko` with `U` knocked out. Both sit near ln 4, because that model cannot know the answer; a knock-out that moved them would be doing harm unrelated to the tag |
| `loose` | the second model's full results, laid out like the top level (`label`, `n_docs`, `K`, `with`, `faithfulness`, `interventions`) |
| `faithfulness` | the largest difference between the attention the knock-out code recomputes and the model's own (0.0: exact). Checked before any knock-out is trusted |
| `trace_n_docs` | how many documents the attention under `named` was averaged over |
| `mode` | `mean`: a knocked-out head's output at the query is replaced by its average over the documents |
| `utc` | when the file was written |
| `frozen_sha256` | sha256 of the record's frozen rules file (the naming rule and its thresholds, fixed before any knock-out ran); the file is not shipped |
| `forced` | `false`: the run was not forced. `true` would mark a run made with the record's `--force`, past a failed check on its anchor cells, and reported only |
| `control_rule`, `one_head_controls` | in the three `a55` files only. `one-head`: beside the control described below, each knocked-out set has a control of one head, named here as `[layer, head]` for the sets `direct`, `R` and `U` |

## `interventions`

Each entry is one knock-out: `s` surprisal at the answer, `a` the probe's AUROC with the heads knocked out, and for the
sets also `acc` (the probe's top-1 accuracy, 0.25 is chance) and `groups` (`{"layer": [heads]}`, the heads knocked out
together).

| Key | What was knocked out |
|---|---|
| `members` | each named head alone, keyed `"layer:head"` (`s`, `a` only) |
| `R` | the named readers together (`named.readers`) |
| `U` | every named head together: the direct head, when it was named, and the readers |
| `direct` | the direct head alone; present only when it was named (the three `c55` and the three `a55` files) |
| `control` | per layer of `U`, the head of that layer outside `U` with the least attention on the tag and the mailbox, all knocked out together: what removing heads that play no part does |
| `control_direct`, `control_R`, `control_U` | in the three `a55` files only: the one-head control of each set. It is the control head (as in `control`) of the layer that holds most of the set's heads; if every head of that layer is in `U`, of the nearest layer that has one outside it |

## `named`

| Key | Meaning |
|---|---|
| `mailbox` | bytes after the tag that look at it, where a later head can pick the tag up. Each entry: `r` the offset from the tag (`r` = 4 is byte 12, the `f` of `"f0"`); `stamp_mass` per layer, that byte's attention on the tag summed over the layer's heads (so up to 6); `stamp_layers` the layers where that sum is at least 0.25; `min_layer` the first of them; `n_docs` 1, because the rule runs on the attention averaged over the documents. Bytes in the last 8 before the query are never mailbox bytes |
| `direct` | the head with the most attention on the tag from the query. `mass_T`: that attention. `enrich`: its attention per byte on the tag divided by its attention per byte on the filler between the tag and the query. `named`: whether it passed `mass_T` at least 0.05 and `enrich` at least 3 |
| `readers` | heads (other than a named direct head) whose attention from the query on mailbox bytes written in a lower layer is at least 0.25 (`mass_mailbox_below`) |
| `union` | the direct head, if named, then the readers, as `[layer, head]` |
| `controls` | `{"layer": head}`, the control head of each layer in `union` |
| `per_head` | every head, keyed `L<layer>H<head>`: `mass_T`, `enrich`, `mass_mailbox_below`, and `mass_mailbox_all` (the same as below, counting mailbox bytes written in any layer) |
| `params` | the rule's thresholds: `local_window` (the 8 bytes before the query left out of the mailbox), `stamp_thresh`, `direct_min_mass`, `direct_min_enrich`, `reader_thresh` |

The rule names heads from attention only, and the files hold a knock-out only for the heads it named. Which heads
the answer depends on is what knocking out every head measures. Two cases where that differs from the naming: in
`c235_s1337.json` the rule named L3H1 and L3H5 as readers, and only knocking out L3H5 moves `s`; in `a55_s1338.json`
it named L0H2 as the direct head, the one with the most attention on the tag, and the file holds no knock-out of
L0H1, which has the second most and costs as much when knocked out alone (`python -m binding_backbone.contrast`
prints both).
