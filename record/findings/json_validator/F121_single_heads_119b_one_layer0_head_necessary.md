### F121 — Every head knocked out ALONE at the 119 B single-separation cell (the single-head half of F114 open item 1): **ONE-HEAD** — layer-0 head L0H0 is NECESSARY by the LM readout (+1.078 nats, 0.81 of B 1.330), every other head NOT-NECESSARY (≤ 0.031). The record's "layer 0 is necessary where no single head was" at 119 B (F110's dated note, F114, the synthesis note of 2026-11-14) is WRONG: the stored cells had knocked out only two of layer 0's six heads alone (L0H1, L0H2), and never L0H0.

**Status**: pre-registered (`config/f121_frozen.json`, committed in `0948f85` before any read), CPU eval-only, nothing trained. Tool
`tools/f121_single_heads_119.py`; tracked extract `results/f121_single_heads_119.json`; raw arms in gitignored `outputs/f121/`. 2026-11-21.

**Why it was run.** A re-check of the findings site on 2026-11-21 found that both stored cell files for the 119 B cell
(`outputs/tp79/cells/a/afar_119.json`, `outputs/tp79a/cells/a/afar_119.json`) knock out only two of layer 0's six heads alone: L0H1, the
head the frozen naming rule picked as the direct head, and L0H2, the one-head control. `outputs/tp88/layers/afar_119.json` holds whole-layer,
cumulative and all-head sets only. So "no single head is necessary" had been measured for two heads of six in layer 0.

**Observation.**
- Cell `afar_119` (F82's single-separation 119 B rigid / loose backbones, seed 1337, the cell spec of `config/tp79a_frozen.json`): 600
  split-42 held-out documents, payload surprisal at the query (LM readout, primary) and the frozen decode probe (secondary), mean
  substitution of one head's output at the query (TP-88's `layer_arm` body with one-head sets), both arms, all 24 heads, plus layer 0 and ALL.
- Gate (frozen): faithfulness 0.0 in both arms; TP-88's layer-0 set (+2.204) and ALL set (+2.071) reproduced exactly (+2.204 / +2.071);
  ALL reads NECESSARY; every one-head set moves the loose arm by at most 0.0002 nats (bar 0.1). **PASS.**
- Rigid arm, Δ payload surprisal in nats (s_W 0.0563; B 1.330; NECESSARY ≥ 0.665, NOT-NECESSARY < 0.199):

  | layer | H0 | H1 | H2 | H3 | H4 | H5 |
  |---|---|---|---|---|---|---|
  | 0 | **+1.078 NEC** | +0.024 | +0.001 | +0.002 | +0.001 | +0.000 |
  | 1 | +0.004 | −0.000 | +0.022 | +0.008 | −0.001 | +0.004 |
  | 2 | +0.005 | −0.000 | +0.004 | −0.001 | −0.000 | −0.000 |
  | 3 | +0.003 | −0.001 | −0.001 | +0.031 | +0.006 | +0.004 |

  Layer 0 as a set +2.204 (NECESSARY); ALL +2.071 (NECESSARY).
- Secondary readout: with L0H0 knocked out the frozen decode probe still ranks the tag at the query (macro-AUROC 0.99993 vs 1.000 intact;
  accuracy 0.748 vs 1.000); by the g30 decode rule (NOT-NECESSARY below 0.1 D = 0.050) no single head is necessary by the decode readout.
  Removing all of layer 0 drops it to 0.692 (accuracy 0.305; TP-88).
- Coverage before this run: TP-79 / TP-79a had knocked out 17 heads alone at this cell (L0H1 and 16 readers in layers 1–3) plus the
  control L0H2; never alone were L0H0, L0H3, L0H4, L0H5, L2H2 and L2H4.
- **Frozen verdict: ONE-HEAD** (exactly one head reads NECESSARY alone; gate passed).

**Post-hoc, descriptive (not part of the rule).** The stored trace of the same cell (`outputs/tp79a/cells/a/afar_119.json`, `per_head`, 400
documents) gives each layer-0 head's attention mass on the tag at the query: L0H1 0.278 (49× enriched), **L0H0 0.153 (22×)**, L0H3 0.068,
L0H4 0.042, L0H2 0.020. The naming rule takes the one head with the most tag mass as the direct head (an argmax,
`tools/binding_relay_trace.py`); L0H0 had the second most and was never knocked out alone in TP-79, TP-79a or TP-88.

**Interpretation.**
- [verified] Knocked out alone, one layer-0 head (L0H0) costs 0.81 of B by the LM readout; the head with the most attention on the tag
  (L0H1) costs +0.024. Highest attention mass did not pick out the necessary head.
- [probable] L0H0 reads the tag directly (its attention), so the 119 B link depends on a direct layer-0 head, as at 55 B on the same
  family of single-separation backbones (F67, F110), for necessity. Unlike 55 B, where knocking out the direct head also erased the tag
  from the decode (0.205 / 0.754 / 0.368, F67), at 119 B the tag survives L0H0's removal in the decode (0.99993, accuracy 0.748): what the
  knock-out removes is mainly the model's use of the tag, not every trace of it. The synthesis note of 2026-11-14 called the 119 B carrier
  "an early-layer multi-head carry, a third mechanism class"; that reading is withdrawn.
- [probable] The rest of layer 0 also carries tag information: the decode falls to 0.692 with the whole layer out and stays at 0.99993 with
  L0H0 out. The LM readout cannot apportion the link between L0H0 and the rest: with layer 0 out the payload surprisal is 2.26, past chance
  (ln 4 = 1.386), so the layer's +2.204 exceeds B. The five other layer-0 heads were not knocked out together. Redundancy, downstream
  self-repair and the known non-additivity of multi-head mean substitution on this instrument (F110's four-head control) are not separated by
  this design.
- [verified] F110's sentence "the direct head's necessity ends between 55 and 119 B" holds for the NAMED head at 119 and 135 B by the LM
  readout (+0.024 / +0.051); at 151 B F110 read the named head NECESSARY by the decode readout.

**What this corrects.** F110's dated note of 2026-11-14 ("at 119 B layer 0 AS A WHOLE is NECESSARY … where no single head was"); F114's
headline ("necessary where no single head was") and its P6 line ("ONE layer is necessary, no single head in it is"); the synthesis note of
2026-11-14 (the "third mechanism class"). Those files stay as written; the synthesis carries a dated note pointing here.

**Open.**
- [verified] The same coverage gap exists at the other single-separation cells: at 135 B L0H0, L0H2, L0H3 and L0H5 were never knocked out
  alone, at 151 B the same and L2H4, and the 55 B anchors knocked out two layer-0 heads each. Whether a per-head read changes a class
  there is open [imagined]. Also open: layer 0 without L0H0 as a set, and F114's cumulative top-k ladder.
- One seed. Whether L0H0's counterpart carries 119 B in other initialisations is not measured.
- Rule for later cells: on a model of 24 heads, knock out every head alone (about 8 minutes of CPU per arm here) before stating that no
  single head is necessary; a naming rule that takes the one head with the most attention can miss the necessary one.

**Verifier**: none added. The extract `results/f121_single_heads_119.json` and `tests/test_f121_single_heads.py` check the classes
against the stored readings.

**Revision, 2026-11-21 (same day, before release).** A separate check found the first version overstated: it said only L0H1 and L0H2 had
been knocked out alone (17 heads had, plus the control; the gap was four of layer 0's six heads), called L0H0 the head that "carries most of
the link" (measured: necessary, 0.81 of B, with the tag still decodable), apportioned the layer's cost between L0H0 and the rest on a
readout that saturates, and compared the pattern with the Hydra effect, which this design does not test. The measurement and the class are
unchanged. The first version is in git history (`7b09c17`). A later check the same day found the revised headline cut off after
"and L0H0 never"; it was completed to "and never L0H0." with no other change.
