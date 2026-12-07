### F102 — On the SCAFFOLDED (sep-mix) backbones the F62/F67 direct Layer-0 tag head is DISPENSABLE: knocking it out at the 55 B anchor is a no-op (3/3 seeds — payload surprisal 0.009→0.009 / 0.014→0.025 / 0.012→0.014 nats, decode stays 1.000, where F67's identical knock-out on single-separation backbones went 0.014→4.3 and 1.000→0.21), and at 235 B NO head reads the tag byte directly (top tag mass ≤ 1.3 %, 3/3) — the full-window binding F100 measured is carried by a two-hop RELAY: Layer 0 stamps the tag into the fixed-position delimiter/key bytes right after it (bytes 7/9/11/12/27; present in rigid AND loose), and rigid-only Layer-2/3 heads at the query read those slots at EVERY distance. Frozen pre-registered rule → INCONCLUSIVE (its premise — the direct head carries the anchor — is false here); post-hoc knock-out of the relay-reading head(s) DESTROYS the binding at BOTH distances — LM payload surprisal 0.010→1.97 / 0.018→1.90 / 0.015→3.35 nats at 235 B and 0.009→2.60 / 0.014→0.93 / 0.012→3.09 at 55 B (3/3 seeds; frozen decode 1.000→0.34–0.51 at 235 B), control heads and the loose arm inert in every cell

**Arm**: `findings/json_validator/` (F100's follow-up; F100 open item 1). **Eval-only, CPU, existing TP-76 checkpoints,
committed corpora; NO training, NO GPU, NO API.** Instruments: `tools/attention_attribution.py --corpus binding
--ref-pos {243,63}` (F62 method; +`--ref-pos` stratum filter this session), `tools/patch_binding_head.py --ref-pos
{243,63}` (F67 method; +per-arm path overrides, `--heads` cumulative knock-out this session), and the NEW exploratory
`tools/binding_relay_trace.py` (full attention tensor averaged over held-out docs). Append-only: F54, F55, F56, F62,
F63, F67, F100 are NOT edited.

> **Verdict (frozen rule): INCONCLUSIVE — and informatively so.** The pre-registered categories all assumed the
> binding's carrier is a head with high direct tag attention at the query (F62/F67's mechanism), with the 55 B
> anchor as the positive control. On the scaffolded backbones that premise fails at the anchor itself: the top
> Layer-0 tag head's knock-out is a no-op at 55 B in 3/3 seeds, and at 235 B no head has ≥ 1.3 % direct tag mass.
> **Mechanism (exploratory trace, 3/3 seeds, then post-hoc knock-out): a position-fixed RELAY.** Layer-0 heads at
> the bytes immediately after the tag (its closing quote at 9, the `"f0"` key at 11–13, later `"f1"` at 27) attend
> back to the tag byte in every model — rigid and loose alike (hop 1, generic). Only in the RIGID models do one or two
> Layer-2/3 heads at the query attend to exactly those slots (hop 2: seed 1337 L3H5→byte 12 at 0.91 + L3H1→bytes 7/9
> at 0.75; seed 1338 L3H1→bytes 27/12/11 at 0.90; seed 1339 L2H0→byte 9 at 0.96 + L2H2→bytes 9/11 at 0.70), and the
> SAME heads do so at 55 B. Predictive necessity gates hop 2, not the direct head. **The post-hoc knock-out makes
> the relay causal**: removing the relay-reading head (or its two-head set where the trace showed two) destroys
> the LM's payload prediction in 3/3 seeds at 235 B (1.97 / 1.90 / 3.35 nats) AND at 55 B (2.60 / 0.93 / 3.09),
> and drives the frozen decode to or below the floor at 235 B (0.34 / 0.51 / 0.36); the control heads are
> no-ops and the loose arm never moves. On the scaffolded backbones the relay, not the direct head, IS the
> binding — at every distance.

---

#### Pre-registration (written before any number was read; verbatim text in the Appendix, sha256 `a3a76a752b1f0a1ba654b059f5b05163cacf6b3b297fd820507523fe414c34e9`)

Per cell (backbone seed × ref_pos ∈ {243, 63}): **HEAD-PRESENT** = top rigid head by tag enrichment has enrichment
≥ 10× AND rigid/loose ratio ≥ 2× (F62/F63 reference at 55 B: rigid 20.9–48.9×, loose 3.9–6.5×). **SAME-HEAD** = the
top head at 243 is the same (layer, head) as at 63. **NECESSARY** = mean-substitution knock-out of that head at the
query raises rigid payload surprisal from < 0.05 to ≥ 0.693 nats (½ ln 4) AND decode macro-AUROC ≤ 0.90, with the
control-head knock-out < 0.10 nats / decode ≥ 0.95 and the faithfulness gate PASS; **NOT-NECESSARY** = knock-out
< 0.20 nats AND decode ≥ 0.95; else PARTIAL. **LOOSE-INERT** = the same knock-out moves loose by < 0.10. Verdict
(≥ 2/3 seeds): ONE-HEAD-RANGE-FLAT (HEAD-PRESENT ∧ SAME-HEAD ∧ NECESSARY at both sites); DIFFERENT-HEAD
(NECESSARY at 243, head ≠ the 63 head); DISTRIBUTED-AT-RANGE (NOT-NECESSARY/PARTIAL at 243 while NECESSARY at 63);
else INCONCLUSIVE. Layer not pre-constrained to 0. Backbones: the six TP-76 tier-6000 checkpoints; probe heads =
the TP-76 rp243/rp63 heads (probe seed 1337); split 42; CPU.

#### Results 1 — F62-style attribution at the query (direct attention onto the tag byte; held-out stratum docs)

| seed | site | n | top RIGID head | tag mass | enrich | LOOSE same head: mass / enrich | HEAD-PRESENT? |
|---|---|---|---|---|---|---|---|
| 1337 | 63 (55 B) | 259 | L0H1 | 0.113 | 7.6× | 0.070 / 5.0× | ✗ (7.6× < 10×) |
| 1338 | 63 | 259 | L0H2 | 0.288 | 24.7× | 0.059 / 4.1× | ✓ |
| 1339 | 63 | 259 | L0H5 | 0.109 | 7.6× | 0.052 / 3.3× | ✗ (7.6× < 10×) |
| 1337 | 243 (235 B) | 241 | L3H4 | 0.007 | 2.8× | 0.000 / 0.13× | ✗ |
| 1338 | 243 | 241 | L3H2 | 0.013 | 3.2× | 0.008 / 2.1× | ✗ |
| 1339 | 243 | 241 | L3H5 | 0.004 | 1.0× | — / 1.6× | ✗ |

At 55 B the F62 head exists in every seed (Layer 0, rigid > loose) but is below the pre-registered bar in 2/3; at
235 B no head reads the tag directly — the top heads are Layer 3 with ≈ 1 % mass, and SAME-HEAD fails 3/3 (Layer 0
at 63 vs Layer 3 at 243). The F63 init-band at 55 B on these backbones (7.6×/24.7×/7.6×) sits BELOW F63's
single-separation band (20.9×–48.9×) in two seeds.

#### Results 2 — frozen-rule knock-outs (mean-substitution at the query; faithfulness gate PASS in every cell, diff 0.0)

| seed | site | knocked-out head (rule) | rigid surprisal WITH → KO | rigid decode WITH → KO | control head KO (surp / dec) | loose WITH → KO | cell |
|---|---|---|---|---|---|---|---|
| 1337 | 63 | L0H1 (top L0, 7.6×) | 0.0086 → **0.0092** | 1.000 → **1.000** | 0.0087 / 1.000 | 1.399 → 1.399 | **NOT-NECESSARY** |
| 1338 | 63 | L0H2 (top L0, 24.7×) | 0.0141 → **0.0249** | 1.000 → **1.000** | 0.0141 / 1.000 | 1.392 → 1.392 | **NOT-NECESSARY** |
| 1339 | 63 | L0H5 (top L0, 7.6×) | 0.0115 → **0.0135** | 1.000 → **1.000** | 0.0117 / 1.000 | 1.397 → 1.397 | **NOT-NECESSARY** |
| 1337 | 243 | L3H4 (top by tag enrich) | 0.0098 → **0.0099** | 1.000 → **1.000** | 0.0098 / 1.000 | 1.392 → 1.392 | **NOT-NECESSARY** |
| 1338 | 243 | L3H2 (top by tag enrich) | 0.0178 → **0.0179** | 1.000 → **1.000** | 0.0178 / 1.000 | 1.395 → 1.395 | **NOT-NECESSARY** |
| 1339 | 243 | L3H5 (top by tag enrich) | 0.0149 → **0.0140** | 1.000 → **1.000** | 0.0150 / 1.000 | 1.381 → 1.380 | **NOT-NECESSARY** |

F67's reference on the single-separation v1 backbones, same tool, same intervention: L0 head knock-out 0.014 → 4.32 /
0.046 → 2.14 / 0.013 → 3.90 nats and decode 1.000 → 0.205 / 0.754 / 0.368 (3 seeds). Here the same head is
redundant: even seed 1338's 24.7×, 0.29-mass head carries at most 0.011 nats of the binding.

**Frozen-rule verdict**: no cell is NECESSARY, so ONE-HEAD-RANGE-FLAT, DIFFERENT-HEAD and DISTRIBUTED-AT-RANGE
(which needs NECESSARY at 63) are all unreachable → **INCONCLUSIVE**. Glass-castle on the pre-registration: it
copied F62/F67's mechanism as the anchor's positive control and F63's single-separation enrichment band as the
HEAD-PRESENT bar — both measured on a different corpus construction. The `[[pack-preregistration-self-consistency]]`
lesson, one more time: a positive-control mechanism is not portable across constructions any more than a gate number
is. The rule did its job — it refused to let the exploratory story below be filed as the pre-registered verdict.

#### Results 3 — EXPLORATORY: where the tag's information travels (`binding_relay_trace.py`, 40 held-out docs per cell)

Hop 1 ("who reads the tag byte", sum over heads of A[q, 8] per layer) is the same in all six models: at Layer 0 the
query positions 9, 11, 12, 14, 16, 19, 20, 25, 27 — the tag's closing quote and the `"f0"`/`"f1"` key bytes — attend
back to byte 8 with summed mass 0.7–1.9 (rigid 1337: q=9 1.72, q=11 1.36, q=12 1.35; loose 1337: 1.69 / 1.24 / 1.20).
That is generic local-context attention; it writes the tag identity into those positions' residual streams in rigid
and loose alike.

Hop 2 (from the query, which key positions get the mass) is rigid-only:

| seed | site | rigid heads at the query reading tag-adjacent slots (key:mass) | mass on bytes 7–10, rigid / loose | loose heads reading those slots |
|---|---|---|---|---|
| 1337 | 243 | L3H5 → 12:0.91, 28:0.09; L3H1 → 7:0.46, 9:0.29; L3H2 → 1:0.21, 7:0.12 | 0.97 / 0.14 | none (L3H5 → self 1.00) |
| 1338 | 243 | L3H1 → 27:0.48, 12:0.22, 11:0.20 | 0.31 / 0.14 | none |
| 1339 | 243 | L2H0 → 9:0.96; L2H2 → 9:0.51, 11:0.19 | 1.65 / 0.06 | none |
| 1337 | 63 | L3H5 → 12:0.79, 28:0.19; L3H1 → 9:0.44, 7:0.35 (same heads as at 243) | 1.73 / 1.06 | L3H1 → 29:0.29 (filler) |
| 1338 | 63 | L0H2 → 8:0.28 (the direct head) AND L3H1 → 27:0.60, 12:0.20, 11:0.15 (same relay head) | 1.57 / 0.92 | none |
| 1339 | 63 | L0H5 → 8:0.11 (direct) AND L2H0 → 9:0.83, 11:0.12; L2H2 → 9:0.35, 11:0.26 (same relay heads) | 2.33 / 0.55 | L3H5 → 0:0.58 (bos) |

Within a seed the relay-reading heads are the SAME at 55 B and 235 B (1337: L3H5+L3H1; 1338: L3H1; 1339: L2H0+L2H2);
across seeds the head AND the layer are init-specific (Layer 3, 3, 2). The slots they read are fixed-content,
fixed-position bytes (`"` at 7 and 9, `"` at 11, `f` at 12, `"` at 27), so the reader can address them identically
from any query distance — which is exactly the range-flat profile F100 measured (0.009–0.018 nats at 23 → 235 B).
At 55 B the direct Layer-0 head and the relay coexist; at 235 B only the relay is present.

#### Results 4 — POST-HOC (not pre-registered; the heads were chosen FROM Results 3): knock-out of the relay-reading heads

Same tool, same intervention (mean-substitution at the query column), same faithfulness gate (diff 0.0 in every
cell), same control heads as Results 2. Single relay heads first:

| seed | site | relay head knocked out (what it reads) | rigid surprisal WITH → KO | rigid decode WITH → KO | control head KO | loose WITH → KO | reading |
|---|---|---|---|---|---|---|---|
| 1337 | 243 | **L3H5** (byte 12 = `f` of `"f0"`, 0.91) | 0.0098 → **1.966** | 1.000 → **0.431** (acc 0.266) | 0.0098 / 1.000 | 1.392 → 1.392 | **NECESSARY** (surprisal > ln 4; decode below the 0.490 floor) |
| 1337 | 243 | L3H1 (bytes 7/9, the tag's quotes, 0.75) | 0.0098 → 0.0102 | 1.000 → 1.000 | 0.0098 / 1.000 | 1.392 → 1.392 | not necessary alone (redundant with L3H5) |
| 1338 | 243 | **L3H1** (bytes 27/12/11, 0.90) | 0.0178 → **1.903** | 1.000 → **0.514** (acc 0.274) | 0.0178 / 1.000 | 1.395 → 1.395 | **NECESSARY** |
| 1339 | 243 | **L2H0** (byte 9 = the tag's closing quote, 0.96) | 0.0149 → **1.046** | 1.000 → 0.995 (acc 0.726) | 0.0150 / 1.000 | 1.381 → 1.381 | **PARTIAL** by the frozen criteria: the LM readout loses ¾ of ln 4, the linear decode survives |
| 1339 | 243 | L2H2 (bytes 9/11, 0.70) | 0.0149 → 0.0269 | 1.000 → 1.000 | 0.0150 / 1.000 | 1.381 → 1.381 | not necessary alone (backup for L2H0) |

Knocking out ONE relay-reading head destroys the LM's own payload prediction in 3/3 seeds (0.01–0.02 → 1.05–1.97
nats; two of the three overshoot ln 4 = 1.386 exactly as F67's knock-outs did) and the frozen linear decode in 2/3
(1.000 → 0.43 / 0.51, i.e. to or below the causal floor). The control heads are no-ops and the loose arm is inert in
every cell (LOOSE-INERT ✓). In the two seeds whose trace showed TWO relay readers, the second head is a backup: its
single knock-out is near-null, and in seed 1339 it keeps the tag linearly decodable at the query (0.995) after the
primary reader is removed, while the LM readout still collapses — the same "residual linear decode after LM collapse"
F67 saw on its seed 1338.

Cumulative sets (`--heads`, one HeadPatch per layer with a head list) for the two-reader seeds, and the 55 B anchor:

| seed | site | knocked out | rigid surprisal WITH → KO | rigid decode WITH → KO | loose WITH → KO | reading |
|---|---|---|---|---|---|---|
| 1337 | 243 | {L3H5, L3H1} | 0.0098 → **1.968** | 1.000 → **0.345** | 1.392 → 1.392 | set ≈ L3H5 alone for the LM readout; decode falls further below floor |
| 1339 | 243 | {L2H0, L2H2} | 0.0149 → **3.354** | 1.000 → **0.359** | 1.381 → 1.380 | the pair collapses BOTH readouts — L2H2 was the linear backup |
| 1337 | 63 | L3H5 alone / {L3H5, L3H1} | 0.0086 → **2.597** / 2.476 | 1.000 → 0.774 / 0.888 | 1.399 → 1.399 | the relay reader is necessary at 55 B too; a linear trace survives |
| 1338 | 63 | L3H1 (relay) vs L0H2 (direct; Results 2) | 0.0141 → **0.928** vs 0.0249 | 1.000 → 0.938 vs 1.000 | 1.392 → 1.392 | at 55 B the relay carries ⅔ ln 4 of the LM readout; the 24.7× direct head ≤ 0.011 |
| 1339 | 63 | L2H0 alone / {L2H0, L2H2} | 0.0115 → 0.738 / **3.093** | 1.000 → 1.000 / 0.783 | 1.397 → 1.397 | pair necessary at 55 B as well |

At 55 B the frozen decode does NOT fall to the floor after the relay knock-out (0.77–0.94): a weak linear trace of
the tag persists at the query — plausibly via the direct Layer-0 head, whose own knock-out is a no-op for the LM
readout (Results 2). The LM's native readout depends on the relay at both distances; the direct head is at most a
linear backup. Raw logs for every cell: `outputs/f102/` (gitignored, machine-local).

#### What is and is not claimed

- **Claimed [verified]**: on the three scaffolded rigid backbones the F62/F67 direct Layer-0 tag head is NOT
  necessary for the binding at 55 B (knock-out Δ ≤ 0.011 nats, decode 1.000, 3/3), and no head reads the tag byte
  directly at 235 B (≤ 1.3 % mass, 3/3). F62/F67 stand as measured for their single-separation corpora; their
  mechanism is NOT the mechanism of the scaffolded model.
- **Claimed [verified, exploratory instrument]**: the attention route at 235 B is a two-hop relay through
  tag-adjacent fixed-position bytes, with the same reader heads at 55 B and 235 B within a seed, and the second hop
  present only in rigid models (3/3 seeds, 40 docs per cell).
- **Claimed [verified, post-hoc]**: the relay-reading head(s) are causally NECESSARY for the LM's payload prediction
  at 235 B AND at 55 B in 3/3 seeds (knock-out 0.9–3.4 nats from 0.01–0.02; the two-reader seeds need the pair for a
  full collapse), with the control heads and the loose arm inert; the direct Layer-0 head is dispensable at both.
  Post-hoc because the heads were chosen from the exploratory trace; the intervention, faithfulness gate, controls
  and readouts are exactly the pre-registered ones.
- **Not claimed**: that the relay is the only route to a LINEAR trace — at 55 B a weak decode (0.77–0.94) survives
  the relay knock-out, plausibly via the direct head, while the LM readout does not; that the
  F62 head's rigid > loose amplification is meaningless — it persists here (7.6×/24.7×/7.6× vs 5.0×/4.1×/3.3×) but is
  not load-bearing; anything about other K, payload lengths, capacities or mix designs; anything beyond 256 B.

**Why it matters**: (1) F100 open item 1 is answered in the negative — the scaffolded full-window binding is NOT read by
the F62/F67 content-addressed tag head; the scaffold changes the MECHANISM, not just the learnability. (2) The method
lesson generalizes F62's query-site trap: attention attribution restricted to the tag SPAN is blind to a relay — the
information sits in neighbouring bytes that Layer 0 stamped, and a late-layer head reads THOSE. Trace hop 1 ("who reads
the tag") and hop 2 ("what does the query read") before concluding a head is absent, and never let a span-attribution
null stand in for a knock-out (`CLAUDE.md` pitfalls gains a row). (3) The relay's fixed-slot addressing is a concrete
mechanism for F100's range-flat curve and for F56's "reach ≈ window given a scaffold": the reader never needs to find
the tag — it reads the mailbox at a fixed address. (4) Leg (b) of D-20 acts here on hop 2 (the rigid-only reader), not
on the strength of a pre-existing tag head (F62's single-separation picture); both are "predictive necessity gates the
USE of a trace that exists in loose too" (F89's phrasing), with the gated head differing by construction.

**Context**: 2026-11-07, CPU, eval-only. Backbones `outputs/binding_{rigid,loose}_sepmix_k4_d192_l4_seed{1337,1338,1339}_st6000`,
probe heads `outputs/binding_probe_{mode}_sepmix_k4_bb{seed}_st6000_rp{243,63}_seed1337` (gitignored, TP-76).
Commands: `attention_attribution.py --corpus binding --ref-pos R --rigid-checkpoint … --loose-checkpoint …
--rigid-data data/binding_rigid_sepmix_k4.jsonl --loose-data data/binding_loose_sepmix_k4.jsonl --device cpu`;
`patch_binding_head.py --ref-pos R [--layer L --head H] [--heads "L:H,L:H"] …same path flags…`;
`binding_relay_trace.py --seed S [--query 63 --doc-len 67]`. New tests: `test_patch_binding_head_paths.py` (5),
`test_patch_binding_head_multi.py` (7), `test_binding_relay_trace.py` (5); legacy tool paths byte-identical
(`test_patch_binding_head.py` green).

**Status**: noted; F100 open item 1 closed (negative). Candidate follow-ups, CPU: (a) F62 attribution + F67 knock-out
of the direct head on F82's single-separation 55 B backbones vs these — is the direct head only load-bearing when no
relay was learnable? (b) the relay on F56's scaffolded sl512 coreference backbone (does "weaker distributed binder"
= this relay?); (c) hop-1 slot identity — are bytes 9/11/12 chosen because they are the first constant bytes after
the tag (positional) or because of their content (`"`, `f`)? A poscontrol-style decoy (F68) would separate them.

**Confidence**: direct-head dispensability and the absence of direct tag attention at 235 B `[verified]` (3 seeds,
frozen instruments, faithfulness gate 0.0); the relay ROUTE `[verified]` as attention mass (exploratory instrument,
40 docs per cell); relay NECESSITY `[verified, post-hoc]` (3 seeds, both distances, the pre-registered intervention,
gate and controls; only the head CHOICE came from the trace); generalization beyond this pair/recipe `[probable]`.

**Open**: (1)–(3) above; (4) whether the relay is learned FIRST on short bindings and then reused (F100's "short
bindings bind first" snapshot suggests so — a per-step trace during training would show it; needs a retrain); (5)
whether single-separation backbones that DID bind (F82's 119–151 B cells) use the direct head or a relay.

**Extends/refines** (append-only, none edited): **F100** (open item 1: mechanism identity → NOT the F62 head),
**F62/F63/F67** (mechanism scoped to single-separation corpora; the rigid > loose amplification of the direct head
persists but is not load-bearing when a relay exists), **F54/F55/F56** (fixed-slot relay as the concrete
range-flat mechanism given a scaffold), **F89** (leg (b) = gated USE, here of hop 2). Relates to **D-20** leg (b).

---

#### Appendix — the pre-registration, verbatim (session scratchpad `prereg_F102.md`, sha256 above)

```
# Pre-registration — F102 (F100 open item 1: mechanism identity of the scaffolded 235 B binding)

Written 2026-11-07 BEFORE any attribution or knock-out number on the TP-76 checkpoints was read.
Instruments: `tools/attention_attribution.py --corpus binding --ref-pos {243,63}` (F62 method, query = ref_pos)
and `tools/patch_binding_head.py --ref-pos {243,63}` (F67 method, mean-substitution knock-out at the query column,
no-op faithfulness gate must PASS). Backbones: `outputs/binding_{rigid,loose}_sepmix_k4_d192_l4_seed{1337,1338,1339}_st6000`
(the tier that decided F100). Probe heads for readout (2): the TP-76 rp243 / rp63 heads (probe seed 1337). Split 42.
CPU, eval-only, no training. Loose arm = same-seed loose backbone.

## Per-cell criteria (cell = backbone seed × ref_pos ∈ {243, 63})

- **HEAD-PRESENT**: the top rigid head by tag enrichment has enrichment ≥ 10× AND rigid/loose enrichment ratio ≥ 2×
  on the same (layer, head). (F62/F63 reference at 55 B: rigid 20.9–48.9×, loose 3.9–6.5×, ratio 5.4–7.5×.)
- **SAME-HEAD**: the top rigid head at ref_pos 243 is the same (layer, head) as at ref_pos 63 for that backbone seed.
- **NECESSARY** (knock-out of the top rigid head at the query column): rigid payload surprisal rises from the WITH value
  (< 0.05 nats) to ≥ 0.693 nats (= ½·ln 4) AND decode macro-AUROC falls to ≤ 0.90 (loses the F61 bar), while the
  control-head knock-out stays < 0.10 nats and decode ≥ 0.95, and the faithfulness gate PASSES.
  **NOT-NECESSARY**: knock-out surprisal < 0.20 nats AND decode ≥ 0.95. Anything else = **PARTIAL**.
- **LOOSE-INERT**: the same knock-out on the loose backbone moves payload surprisal by < 0.10 nats (it sits at ln 4).

## Verdict rule (no pooling across seeds; ≥ 2/3 backbone seeds decide)

- **ONE-HEAD-RANGE-FLAT**: ≥ 2/3 seeds are HEAD-PRESENT ∧ SAME-HEAD ∧ NECESSARY at BOTH 243 and 63.
  → the scaffolded 235 B binding is read by the same content-addressed tag head that reads 55 B (F54/F55/F62/F67's
  mechanism, range-flat as F100's flat curve suggested).
- **DIFFERENT-HEAD**: ≥ 2/3 seeds NECESSARY at 243 but the necessary head differs from the 63 head.
- **DISTRIBUTED-AT-RANGE**: ≥ 2/3 seeds NOT-NECESSARY or PARTIAL at 243 while NECESSARY at 63 (F56's "weaker
  distributed binder" reading).
- **INCONCLUSIVE**: anything else (report every cell).

Layer is NOT pre-constrained to 0 (F63 found Layer 0 on single-sep corpora; a different layer here is a result, not
a failure). Report per-seed values; magnitudes are init-lottery (F63), the ordering and the gates are the claim.
```

**Dated note — 2026-12-07 (before publication): scope.** "At every distance" above rests on the two distances read here, 55 B
and 235 B. Later findings narrow the sentence that the scaffold changes the mechanism: a single-separation model trained
without a scaffold can also use a relay at 235 B (F119, seed 1338), and the mix gave a relay in 4 of 5 seeds, the fifth
reading a direct head at 55 B (F123). The pre-registration in the appendix was kept in a session scratch file, not in a
commit; its sha256 is given above. The name in double brackets in the text points to a private working note that is not
published.
