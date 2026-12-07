### F114 — TP-88 (mechanism closers): under a training-time key rename the scaffolded relay RE-FORMS on the same delimiter slots (RELAY-ONLY 3/3 at 235 B and 55 B; the direct head not even named); on single-separation backbones the 119 B carrier is LAYER 0 AS A WHOLE (necessary where no single head was), 135 B is layers 0 + 1 in series, 151 B is below the LM bar

**Observation** (two pre-registered sub-tests, `config/tp88_frozen.json` RULES_FROZEN before any training, GATED after the bind gate; 2026-11-14):

**88-A — the training-time rename (G-30 (d), F108 open item 1).**
- Corpora: the TP-76 scaffolded separation-mix corpora regenerated with `key_letter="g"` (`"f0"`→`"g0"`, same length). Gate 0a PASS: the renamed
  rigid and loose corpora differ from the originals at exactly 41,815 key-letter bytes each and nowhere else; the D-21 rigid/loose match holds.
- Backbones: six 6,000-step runs at the F100 recipe (3 seeds × rigid/loose). Best val 1.3990 / 1.3988 / 1.3988 (rigid) and 1.4049 / 1.4045 / 1.4047
  (loose) — within 0.0003 of the TP-76 twins. Gate 0b PASS 3/3 by the G-28 rule: 235 B payload surprisal 0.031 / 0.014 / 0.012 nats (take < 1.317),
  decode macro-AUROC 1.000 at ref_pos 243 and 63 (floor 0.49), tier verdict SCAFFOLD-RESCUES; per-stratum surprisal 0.009–0.037 at every separation.
- Relay read (TP-79a one-head rule; `tools/tp79_run.binding_cell_run`; faithfulness < 1e-5; every one-head control NOT-NECESSARY; loose null arms
  unmoved):

  | cell | B | direct head | R (readers) knock-out Δs | U | controls | category | slots P (renamed vs original) | Jaccard P | readers (renamed vs original) | Jaccard readers |
  |---|---|---|---|---|---|---|---|---|---|---|
  | k235_s1337 | 1.356 | not named | +1.78 NEC | +1.78 | ≤ 0.002 | RELAY-ONLY | [11] vs [9, 12] | 0.00 | (2,0) (3,1) (3,3) vs (3,1) (3,5) | 0.25 |
  | k235_s1338 | 1.372 | not named | +3.00 NEC | +3.00 | ≤ 0.001 | RELAY-ONLY | [11, 12] vs [11, 12, 27] | 0.67 | (2,3) (3,0) (3,3) (3,4) vs (3,1) | 0.00 |
  | k235_s1339 | 1.374 | not named | +2.16 NEC | +2.16 | 0.000 | RELAY-ONLY | [9, 11, 27] vs [9, 11, 12] | 0.50 | (2,0) (3,4) vs (2,0) (2,2) (3,4) (3,5) | 0.50 |
  | k55_s1337 | 1.368 | named, +0.002 NOT | +1.70 NEC | +1.55 | ≤ 0.001 | RELAY-ONLY | 10 slots vs 7 | 0.42 | 17 heads vs 16 | 0.83 |
  | k55_s1338 | 1.377 | named, 0.000 NOT | +2.45 NEC | +2.41 | ≤ 0.001 | RELAY-ONLY | 8 vs 9 | 0.42 | 14 vs 14 | 0.65 |
  | k55_s1339 | 1.375 | named, 0.000 NOT | +1.91 NEC | +2.10 | 0.000 | RELAY-ONLY | 3 vs 10 | 0.18 | 13 vs 13 | 0.62 |

- **Frozen verdict: k-235 → RELAY-REFORMS** (RELAY-ONLY 3/3; Jaccard(P) median 0.50, exactly at the pre-registered ≥ 0.5 bar); **k-55
  (reported-only) → RELAY-RELOCATES** (RELAY-ONLY 3/3; Jaccard(P) median 0.42). Predictions: P1 (bind 3/3) confirmed; P2 (RELAY-REFORMS) confirmed
  at the bar; P3 (Jaccard ≥ 0.7 per seed) refuted — 0.00 / 0.67 / 0.50; P4 (reader identity): 0.00–0.50 at 235 B, 0.62–0.83 at 55 B.

**88-B — the carrier by layer (F110 open item 1).** Whole-layer (L_ℓ), cumulative (C_ℓ) and ALL-head mean-ablations at the query, both arms,
both readouts, on the TP-79a cells (validity: faithfulness < 1e-5, ALL NECESSARY, every loose non-ALL set < 0.1 nats — all PASS):

  | cell | s_W | B | L0 | L1 | L2 | L3 | C1 | ALL | class | decode AUROC after L0 / ALL (with: 1.000) |
  |---|---|---|---|---|---|---|---|---|---|---|
  | a55_s1337 (anchor) | 0.014 | 1.372 | +4.35 NEC | +0.004 | +0.002 | +0.011 | +4.23 | +1.58 | SINGLE-LAYER(0) — anchor PASS | 0.22 / 0.50 |
  | afar_119 | 0.056 | 1.330 | +2.20 NEC | +0.27 PART | +0.004 | +0.060 | +2.86 | +2.07 | SINGLE-LAYER(0) | 0.69 / 0.50 |
  | afar_135 | 0.653 | 0.734 | +0.56 NEC | +0.44 NEC | +0.018 | +0.108 | +0.81 | +0.77 | SERIAL [0, 1] | 0.82 / 0.50 |
  | afar_151 | 0.870 | 0.516 (< ln 2) | +0.23 PART | +0.052 | +0.005 | +0.003 | +0.50 NEC | +0.54 | INCONCLUSIVE (not LM-eligible) | 0.64 / 0.50 |

  Predictions: P5 (anchor) confirmed; P6 (afar_119 DIFFUSE, ℓ* ≤ 2) refuted in form — ONE layer is necessary, no single head in it is; P7 (afar_135 a
  late layer) refuted — layers 0 and 1; P8 (afar_151 SINGLE-LAYER(0) or SERIAL) not decidable, B below the bar.

**Context**: `tools/tp88_mechanism_closers.py` (+ `tools/generate_binding.py --key-letter`, `tools/run_g28_scaffold.py --suffix`, both additive and
byte-identical by default); corpora `data/binding_{rigid,loose}_sepmix_k4_keyg.jsonl` (committed); backbones `outputs/binding_*_sepmix_k4_keyg_*_st6000`
+ 36 probe heads; original cells read from `outputs/tp79/cells/{anchors,c}/`; readings by `config/tp79a_frozen.json`'s rule through `tools/g30_verdict`;
outputs `outputs/tp88/` (corpus_gate.json, bind.json, cells/, layers/, verdict.json). Two instrument notes: the bind gate's first run read 0/3 because
collect.json stringifies the per-position keys the G-28 reader looks up as ints (fixed, tested; the rule is untouched); the relay trace is CPU-only.
Wall: 5,044–5,277 s per backbone with the GPU shared by three jobs; cells 3–7 min; layer cells ≈ 15 min each on CPU.

**Why it matters**:
- **The relay is a property of the curriculum, not of the key bytes.** Retrained from scratch with every key letter changed, all three scaffolded
  backbones rebuild a Layer-0 stamp → Layer-2/3 reader relay through the same handful of delimiter positions (9 = the tag's closing quote, 11–12 = the
  first key's letter and digit, 27 = the second key's letter), and the direct tag-reading head is not even named. This closes F108 open item 1 in
  the direction the inference-time rewrite predicted (key rename ≤ 0.1 nats) and makes D-20 leg (b)'s restatement — predictive necessity gates
  whichever route the curriculum built — hold under a retrain, not just an edit. Which particular slots and which reader heads carry it is
  seed-specific (Jaccard 0.0–0.67 for slots, 0.0–0.5 for readers at 235 B): the TOPOLOGY reproduces, the INSTANCE does not.
- **The 119 B carrier that no head-level instrument could find is layer 0 as a whole.** F108/F110 named no necessary head there (every named head
  together moved 0.38 B); the six layer-0 heads together move 1.66 B. The binding past the direct head's range on single-separation backbones is an
  early-layer MULTI-HEAD carry whose single members are dispensable — a third mechanism class beside the one-head direct route (55 B) and the
  scaffolded relay (readers in layers 2–3). Head-granular knock-outs cannot see it (pitfalls row).
- Both results are on one capacity, synthetic grammar, 3 seeds (88-A) / 1 backbone seed per far cell (88-B). `[probable]`.

**Status**: acted on — TP-88 DONE 2026-11-14 (pack → done/); verifier `verify_F114` re-derives both classifications (SUPPORTS). D-20 untouched
(the leg-(b) restatement remains PROPOSED). Dated notes: F108 (open item 1 closed), F110 (open item 1 closed).

**Open questions**: (1) a per-head cumulative ladder inside layer 0 at 119 B (knock out the top-k layer-0 heads by mass on the tag and on the
stamped slots) — within-layer relay vs distributed code; (2) a length-CHANGING rename (`"f0"`→`"key0"`) moves the slot positions and breaks the D-21
byte match — the test of whether the relay follows positions or delimiters; (3) the 151 B cell needs a backbone that binds (B ≥ ln 2) before its
layer class can be read; (4) F108 open item 3 (a scaffolded coreference corpus) is unchanged.

**Citations**: F108 (open item 1 closed; the relay and its slots), F110 (open item 1 closed; the one-head control rule applied), F102 (the relay
found), F100 (the recipe and the bind rule reproduced on the renamed corpus), F62 / F67 (the direct head this generalises against), F61 (verify the
anchor TAKES — the layer anchor), F93 / TP-64 / TP-66 (re-derive, never copy, a gate number), F6 (n: 3 seeds per stratum, 1 backbone seed per far
cell), D-20 (untouched; leg-(b) restatement still PROPOSED), D-21 (the byte-matched twins under the rename).

**Dated note — 2026-12-07 (before publication): withdrawn in part by F121.** The 119 B result above, layer 0 necessary as a
whole where no single head was, is wrong in its second half. Layer 0 as a whole is still necessary (+2.204 in F121), but the
stored cells had knocked out only two of layer 0's six heads alone, and F121, knocking out every head alone, found L0H0
necessary by itself (+1.078 nats, B 1.330). The "third mechanism class" is withdrawn (F121). Each far cell here is one
backbone seed (88-B). In the rename cells the direct head was not named at 235 B; at 55 B it was named and was not necessary
(the table's k55 rows).
