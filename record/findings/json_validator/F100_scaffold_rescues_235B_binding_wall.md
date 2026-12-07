### F100 — SCAFFOLD-RESCUES: on ONE matched rigid/loose corpus mixing separations {23, 55, 119, 167, 235} B, the F82 backbone (d192-l4, split-seed 42) learns the 235 B rigid binding at **3/3 seeds** from the 6000-step tier (payload surprisal 0.010 / 0.018 / 0.015 nats; frozen ref-site decode 1.000 vs causal floor 0.490; anchors 1.000; split guards pass) — with FEWER complete 235 B binding windows than F82's failing single-separation cells — so F82's "HARD WALL by 235 B" was corpus-induced (no scaffold), not architectural; leg (a) reverts to F56's statement for the binding construction; D-20's reach caveat is PROPOSED for re-scope (user-only)

**Arm**: `findings/json_validator/`. GPU run (TP-76, the pack that expands goldprint G-28, which F98 reserved).
Pre-registration: `goldprints/done/G-28_binding_wall_scaffold_sep_mix.md` §5, frozen before the corpus
was generated; applied unchanged by `tools/run_g28_scaffold.py collect` (verdict logic unit-tested on
synthetic rows in `tests/test_g28_driver.py`). Append-only: F56, F81, F82, F98 are NOT edited. No D-20
edit (user-only).

> **Verdict: SCAFFOLD-RESCUES at tier 6000 (first deciding tier), 3/3 rigid seeds; tier 2000 VOID
> (anchor under-trained, by the frozen rule); tier 12000 SCAFFOLD-RESCUES 3/3 (confirmatory only — see
> the checkpoint-identity caveat).** F82's observation stands as measured for single-separation corpora.
> What it was generalized into — "a HARD optimization wall bracketed (167, 235]" as a property of the
> model and the window (D-20 reach caveat, RESULTS §3/§6) — is not a property of the model: give the
> same backbone short bindings in the same corpus and it binds the full window.

---

#### Design (as pre-registered; G-28 §4–§5)

- **Corpus**: `data/binding_{rigid,loose}_sepmix_k4.jsonl` — 6000 docs each, K=4, filler_len 8,
  payload_len 1, `--n-filler-mix 1,3,7,10,14` → realized separations 23/55/119/167/235 B (n = 1220 /
  1217 / 1210 / 1117 / 1236; doc lengths 35 / 67 / 131 / 179 / 247 B, every doc one 256-window;
  tag@8, ref@31/63/127/175/243). Per-doc `n_filler` is drawn from the STRUCTURE RNG before the tag
  and fillers, so rigid and loose stay byte-identical except the payload (D-21 matching invariant:
  6000/6000 pairs, 4475 differ only at ref_pos+1, the rest coincide by chance in a 4-way payload). The
  235 B stratum's docs are the same construction as F82's `binding_rigid_sep235_k4.jsonl` docs (247 B,
  tag@8, ref@243) — only the TRAINING corpus differs.
- **Backbones**: `src.train` defaults (d192-l4-h6, sl256, batch 16, lr 3e-4 constant, split 42), 2 modes
  × 3 seeds {1337, 1338, 1339} × tiers {2000, 6000, 12000} = 18 backbones, F82's exact recipe.
- **Readouts (F61/F82 rig, filtered to one stratum AFTER the full-file split)**: payload-byte surprisal
  at ref_pos+1 over the held-out docs of each stratum; `src.binding_probe --ref-pos 243` (3 probe seeds
  per backbone) = frozen K-way head at the ref byte, macro 1-vs-rest AUROC; `local_decode_floor` +
  `assert_binding_floor_causal` on the same stratum; the 55 B stratum (`--ref-pos 63`) as the anchor.
  Split guard: probe `val_session_ids` ⊆ backbone `val_session_ids` (F96 subset test).
- **Rule**: take = rigid surprisal(235 B) < 0.95·ln 4 = 1.3170; decode ≥ 0.90 AND ≥ floor + 0.30 with
  floor ∈ [0.44, 0.54]; anchor must take and decode ≥ 0.90 (else VOID); guard must pass (else VOID);
  SCAFFOLD-RESCUES at the first tier with ≥ 2/3 seeds passing; WALL-HOLDS only if ≥ 2/3 fail take at
  all three tiers; INIT-LOTTERY if exactly one passes at the final tier.

#### Results — payload-byte surprisal by separation (held-out; n_val 256 / 259 / 246 / 198 / 241)

| mode | seed | steps | best val | best step | 23 B | 55 B | 119 B | 167 B | **235 B** | take (235)? |
|---|---|---|---|---|---|---|---|---|---|---|
| loose | 1337 | 2000 | 1.407 | 2000 | 1.409 | 1.414 | 1.429 | 1.448 | 1.424 | — |
| loose | 1338 | 2000 | 1.407 | 2000 | 1.405 | 1.406 | 1.398 | 1.399 | 1.402 | — |
| loose | 1339 | 2000 | 1.408 | 1800 | 1.411 | 1.419 | 1.419 | 1.407 | 1.424 | — |
| rigid | 1337 | 2000 | 1.407 | 2000 | 1.411 | 1.378 | 1.426 | 1.409 | 1.404 | ✗ |
| rigid | 1338 | 2000 | 1.405 | 2000 | 1.064 | 0.888 | 1.134 | 1.118 | 1.362 | ✗ |
| rigid | 1339 | 2000 | 1.406 | 1800 | 0.961 | 0.842 | 1.078 | 1.077 | 1.402 | ✗ |
| loose | 1337 | 6000 | 1.405 | 5600 | 1.390 | 1.399 | 1.393 | 1.389 | 1.392 | — |
| loose | 1338 | 6000 | 1.405 | 5600 | 1.390 | 1.392 | 1.389 | 1.398 | 1.395 | — |
| loose | 1339 | 6000 | 1.405 | 5800 | 1.397 | 1.396 | 1.392 | 1.387 | 1.381 | — |
| **rigid** | **1337** | **6000** | 1.399 | 5600 | 0.009 | 0.009 | 0.010 | 0.009 | **0.010** | **✓** |
| **rigid** | **1338** | **6000** | 1.399 | 5000 | 0.016 | 0.014 | 0.015 | 0.015 | **0.018** | **✓** |
| **rigid** | **1339** | **6000** | 1.399 | 5000 | 0.013 | 0.012 | 0.016 | 0.016 | **0.015** | **✓** |
| loose | 1337 | 12000 | 1.405 | 5600 (same ckpt) | 1.390 | 1.399 | 1.393 | 1.389 | 1.392 | — |
| loose | 1338 | 12000 | 1.404 | 7200 | 1.388 | 1.404 | 1.395 | 1.388 | 1.410 | — |
| loose | 1339 | 12000 | 1.405 | 7400 | 1.391 | 1.394 | 1.390 | 1.392 | 1.377 | — |
| rigid | 1337 | 12000 | 1.399 | 5600 (same ckpt) | 0.009 | 0.009 | 0.010 | 0.009 | 0.010 | ✓ |
| rigid | 1338 | 12000 | 1.399 | 5000 (same ckpt) | 0.016 | 0.014 | 0.015 | 0.015 | 0.018 | ✓ |
| rigid | 1339 | 12000 | 1.399 | 6800 | 0.016 | 0.009 | 0.008 | 0.011 | 0.007 | ✓ |

"(same ckpt)" = the best-val checkpoint is **bit-identical** to the same seed's 6000-step checkpoint
(torch.equal on every tensor) — see the caveat below. Per-stratum SD of the rigid surprisal at tier 6000
is 0.003–0.011 nats: every held-out 235 B doc is bound, not an average over a bimodal population.

#### Results — frozen decode at 235 B (ref_pos 243) and the 55 B anchor (ref_pos 63); 3 probe seeds each

| mode | seed | steps | dec 243 (3 probe seeds) | floor 243 | dec 63 (3 probe seeds) | floor 63 | guard | causal floor | cell |
|---|---|---|---|---|---|---|---|---|---|
| rigid | 1337 | 2000 | 0.564 / 0.594 / 0.598 | 0.490 | 0.761 / 0.746 / 0.774 | 0.501 | ✓ | ✓ | VOID (anchor: no take, decode 0.76) |
| rigid | 1338 | 2000 | 0.752 / 0.752 / 0.757 | 0.490 | 0.890 / 0.890 / 0.884 | 0.501 | ✓ | ✓ | VOID (anchor took 0.888 but decode 0.888 < 0.90) |
| rigid | 1339 | 2000 | 0.727 / 0.737 / 0.734 | 0.490 | 0.929 / 0.922 / 0.928 | 0.501 | ✓ | ✓ | no-take (anchor OK; 235 B = 1.402) |
| loose | 1337–1339 | 2000 | 0.49–0.54 | 0.490 | 0.57–0.74 | 0.501 | ✓ | ✓ | (loose) |
| **rigid** | **1337** | **6000** | **1.000 / 1.000 / 1.000** | 0.490 | 1.000 / 1.000 / 1.000 | 0.501 | ✓ | ✓ | **PASS** |
| **rigid** | **1338** | **6000** | **1.000 / 1.000 / 1.000** | 0.490 | 1.000 / 1.000 / 1.000 | 0.501 | ✓ | ✓ | **PASS** |
| **rigid** | **1339** | **6000** | **1.000 / 1.000 / 1.000** | 0.490 | 1.000 / 1.000 / 1.000 | 0.501 | ✓ | ✓ | **PASS** |
| loose | 1337 | 6000 | 0.494 / 0.498 / 0.504 | 0.490 | 0.482 / 0.541 / 0.623 | 0.501 | ✓ | ✓ | (loose) |
| loose | 1338 | 6000 | 0.521 / 0.535 / 0.552 | 0.490 | 0.752 / 0.736 / 0.735 | 0.501 | ✓ | ✓ | (loose) |
| loose | 1339 | 6000 | 0.498 / 0.495 / 0.504 | 0.490 | 0.511 / 0.538 / 0.556 | 0.501 | ✓ | ✓ | (loose) |
| rigid | 1337–1339 | 12000 | 1.000 ×9 | 0.490 | 1.000 ×9 | 0.501 | ✓ | ✓ | PASS ×3 |
| loose | 1337–1339 | 12000 | 0.48–0.53 | 0.490 | 0.53–0.75 | 0.501 | ✓ | ✓ | (loose) |

Floors are corpus properties (same docs, no model) — 0.490 at 243 and 0.501 at 63 sit inside the F61
band [0.44, 0.54]; `assert_binding_floor_causal` passed for every cell. Decode accuracy (4-way) at 243:
rigid 1.000 vs loose 0.27–0.29 at tiers 6000/12000.

**Leg-(b) gap at 235 B** (rigid − loose macro AUROC, same backbone seed): tier 2000 +0.056 / +0.252 /
+0.201; **tier 6000 +0.501 / +0.464 / +0.501**; tier 12000 +0.501 / +0.484 / +0.503. On this corpus the
gap at 235 B is as large as F61's at 55 B (F61: 1.000 − 0.654 = 0.346; here the loose arm sits at
chance, so the gap is larger).

**Tier verdicts (frozen rule, no pooling)**: 2000 → **VOID** (2/3 anchors fail: seed 1337 does not take
at 55 B, seed 1338 decodes 0.888 at the anchor; the one valid cell, seed 1339, is a no-take at 235 B =
1.402). 6000 → **SCAFFOLD-RESCUES** (3/3 pass). 12000 → SCAFFOLD-RESCUES (3/3 pass).

#### Exposure is NOT the explanation — and a glass-castle on the pre-registered arithmetic

**Glass-castle.** G-28 §4's exposure note ("≈ 6.4k presentations of 235 B docs here vs ≈ 32k in F82's
all-235 corpus at 2000 steps") counted DOCS per batch. `src/dataset.py` does not present docs: it
concatenates the split with a two-newline separator and samples 256-byte windows uniformly over every
stream offset (`DataLoader(shuffle=True)` over `len(tokens) − seq_len` items). A window contains a
COMPLETE binding (tag in the input, payload byte as a target) only when it starts within (256 − sep)
offsets of the doc start: **21 offsets at 235 B vs 233 at 23 B**. Corrected arithmetic [verified from
`dataset.py` / `train.py` and the measured corpus lengths]:

| corpus | train stream | complete 235 B bindings per sampled window | per step (×16) | 2000 steps | 6000 | 12000 |
|---|---|---|---|---|---|---|
| mixed (this run): 995 train docs @ 235 B of 4800; stream ≈ 644 kB | 644k offsets | 995 × 21 / 644k = **3.25 %** | 0.52 | **≈ 1.0k** | **≈ 3.1k** | ≈ 6.2k |
| F82 `sep235_k4`: 2400 train docs, all @ 235 B; stream ≈ 598 kB | 598k offsets | 2400 × 21 / 598k = **8.4 %** | 1.35 | ≈ 2.7k (fail ×3) | ≈ 8.1k (fail ×3) | ≈ 16k (fail ×1) |

So tier 6000 here saw ≈ 3.1k complete 235 B bindings — about F82's 2000-step cell (≈ 2.7k, 3/3 fail)
and **2.6× fewer than F82's 6000-step cell (3/3 fail)** — and bound at 3/3 seeds. Under the original
per-doc arithmetic the ratio was 19.8k vs 96k; both arithmetics put this run BELOW F82's failing exposure,
so the pre-registered conclusion ("a take at any tier ≤ 12000 with a scaffold is the scaffold's effect")
survives the correction with a larger margin. What the scaffold adds is not more 235 B bindings but
**≈ 1.0 complete binding per window overall** (23 B 35.5 %, 55 B 30.6 %, 119 B 20.7 %, 167 B 12.4 %,
235 B 3.2 % of windows) versus 0.084 per window in F82's corpus — the tag-reading mechanism is learned
on the dense short bindings and then reads at 235 B.

#### Cross-corpus check (added the same day, before commit; independent re-scoring, not the driver)

The scaffolded tier-6000 rigid backbones were scored DIRECTLY (one forward on the 244-byte prefix,
−log p at byte 244 — a fresh script, not `run_g28_scaffold.py collect`) on F82's own
`binding_rigid_sep235_k4.jsonl` docs: the exact construction and tag table F82's backbones were trained
on and failed on. The 53 docs that coincide by content with the sep-mix corpus (47 of them in the
sep-mix train split) were removed:

| sepmix rigid seed (st6000) | own 235 B held-out (n=241) | F82's sep235 docs, content-unseen (n=2,953) |
|---|---|---|
| 1337 | 0.0098 | **0.0098** |
| 1338 | 0.0178 | **0.0186** |
| 1339 | 0.0149 | **0.0152** |

Scored the same way, F82's single-separation checkpoints on their OWN held-out docs: seeds 1338/1339
st2000 1.442 / 1.420; seeds 1337/1338/1339 st6000 1.396 / 1.408 / 1.395; seed 1337 st12000 1.397 — every
cell above the 1.317 take threshold (≈ ln 4 = 1.386). Same docs, same recipe, same A→a table; only the
training corpus differs. This closes the "different held-out docs" loophole the frozen design left open
and is the sharpest single line of evidence that the wall was corpus-induced. Encoded as
`python tools/verify_finding.py F100 --device cpu` (model-free legs: the five strata, the D-21 matching
invariant, the shared table; checkpoint legs: the three rows above + F82's three 6000-step cells). The
train-doc count in the exposure table was corrected from 989 to 995 at the same time (the backbone's
`train_session_ids` ∩ the 247 B stratum; val = 241 = 1236 − 995) — immaterial to the arithmetic.

#### Checkpoint-identity caveat (tier 12000 is not an independent tier for 3/6 backbones)

`train.py` has a constant LR (AdamW 3e-4, no scheduler) and seeds the sampler, so a 12000-step run
REPLAYS the 6000-step run's trajectory bit-for-bit for its first 6000 steps; wherever the val minimum
fell before step 6000, the two tiers save the SAME best-val checkpoint. Measured: rigid 1337 (best step
5600), rigid 1338 (5000) and loose 1337 (5600) are **identical** at tiers 6000 and 12000 (torch.equal on
every tensor, max |Δw| = 0); rigid 1339 (5000 → 6800), loose 1338 (5600 → 7200), loose 1339 (5800 →
7400) are genuinely different (max |Δw| 0.06–0.08). The frozen rule decided at tier 6000, so nothing
rests on tier 12000; its three PASS cells are confirmatory for one new checkpoint (rigid 1339: 0.007 at
235 B) and a re-read of the other two. F82's own sep235 cells were checked for the same property from
their on-disk checkpoints: its rigid-1337 6000-step (best step 6000) and 12000-step (best step 8000)
cells are different checkpoints, so F82's 7-cell wall count is not inflated by replay. [verified]

#### Secondary observations (free; not branches)

- **No within-window decay once scaffolded.** At tier 6000 the rigid surprisal is flat across all five
  separations (0.009–0.018), where F82's single-separation sweep showed a graded decay 0.055 (119) →
  0.661 (135) → 0.884 (151) → ~1.41 (≥167). The decay F82 measured was the learnability of an ISOLATED
  binding at that distance, not a readout-range property; given the mechanism, every in-window distance
  reads equally (consistent with F54/F55's range-flat content-addressed head and F56's reading).
  [verified for the curve; the mechanism identity is untested here — open item 1]
- **Short bindings bind first.** The two rigid seeds that had begun to bind at tier 2000 (1338, 1339)
  show the lowest surprisal at 55 B (0.888 / 0.842), then 23 / 119 / 167 B (0.96–1.13), with 235 B
  last and not taken (1.362 / 1.402). A single snapshot of two seeds; consistent with the bootstrap
  ordering F56 described, not a test of it. [probable]
- **F82's ~167 B init band disappears with a scaffold** (F98 open item 2): 167 B binds at 3/3 seeds
  from tier 6000 (0.009 / 0.015 / 0.016). The band was a single-separation-corpus phenomenon.
- **Leg (b)'s "unusable trace" is range-limited; the predictive binding is not.** The loose arm decodes
  above chance only at the 55 B anchor and only for some seeds (1338: 0.74–0.75; 1337: 0.48–0.62) and is
  at chance at 235 B for every seed and tier (0.48–0.55). F61's loose 0.654 at 55 B is the same
  phenomenon. [probable — 3 seeds, one K/payload geometry]
- **Whole-stream val loss is a diluted readout** of the single-byte effect (rigid 1.399 vs loose 1.405
  at tiers 6000/12000; payload bytes are 0.75 % of positions) — the same mean-dilution as F49/F61; the
  per-stratum payload surprisal is the readout, as pre-registered.

#### What is and is not claimed

- **Claimed [verified]**: on a matched corpus pair carrying a short-separation scaffold, the F82
  backbone recipe learns the 235 B rigid binding at 3/3 seeds by the 6000-step tier, with fewer
  complete 235 B binding windows than F82's failing cells; F82's wall is therefore a property of
  single-separation corpora at this capacity/budget, not of the model or the window. F82's numbers
  stand as measured for its corpora (F98's "not claimed: that the wall is an artifact" is now resolved:
  it IS a construction artifact for the generalized statement, while remaining correct as a measurement).
- **Claimed [verified, scoped]**: the leg-(b) predictive-necessity gap at 235 B is +0.46 to +0.50 at
  3 backbone seeds on the scaffolded corpus. F82's "the gap DECAYS with binding strength before the
  cliff" and F81's GAP-ROBUST-only-≤~135 B scoping are single-separation-corpus statements: the gap
  tracked binding strength, and binding strength was itself corpus-limited. With a scaffold there is no
  cliff inside the window and the gap is full-size at the far edge.
- **Consequence for leg (a) [verified as the frozen branch; wording is a proposal]**: "reach within
  seq_len ≈ the window given a scaffold" (F56, coreference construction) now holds for the binding
  construction too; "HARD WALL by 235 B / bracketed (167, 235]" must be read as "on single-separation
  corpora at ≤12000 steps".
- **Not claimed**: anything beyond 256 B (sl512 is G-20/G-21/G-24's territory; F56 reached 445 B on
  coreference); that the scaffolded binding uses the same content-addressed head as F62/F67 (open item
  1); other capacities, K, payload lengths or mix designs (verdict cap `[probable]` for generalization
  beyond this pair, per G-28 §5); the exact take point inside (2000, 6000] steps (the ladder is coarse);
  that the result holds for an ARBITRARY tag→payload table — both corpora use the near-copy lowercase map
  (A→a, B→b, …) and F64's derangement arm closed the copy caveat at 55 B only, so "binds the full window"
  for a derangement at 235 B is `[probable]`, untested; and that "scaffold" is separable from doc-LENGTH
  diversity — in this design they are ONE manipulation (open item 2, the minimal scaffold, is what would
  separate them).

**Proposed D-20 re-scope (PROPOSAL ONLY — the owner edits/promotes).** In the reach caveat, replace
"hits a HARD optimization wall bracketed in (167, 235] even at 12000 steps — the gap is a within-window
learnability limit" with: "on SINGLE-separation corpora the binding is not learned past ~151–167 B at
≤12000 steps (F82); with a short-separation SCAFFOLD in the same corpus it is learned to 235 B — the full
window — at 3/3 seeds (F100), so within-window reach ≈ the window given a scaffold (F56, F100). Leg (a)
is a curriculum/learnability condition, not an architectural reach limit." And in the leg-(b) sentence,
scope "qualifies F81's GAP-ROBUST to ≤~135 B" to single-separation corpora (F100: gap +0.46–0.50 at 235 B
when scaffolded). Also quoted and now stale (flagged, NOT edited here): `docs/RESULTS.md` §3/§6 lines
182/203 ("hard wall by 235") and the TP-58 blurb in `CLAUDE.md` (the pitfalls table gains a row instead).

**Why it matters**: leg (a) of the central law can now be stated in ONE sentence (F56's), for both
constructions tested. The forward chapter's sl512 goldprints (G-20/G-21/G-24) do not need sl512 to
escape a within-256-B reach confound — there is none given a scaffold — but any separation sweep, at
any window, must carry a scaffold or it measures curriculum (F98 open item 3: yes, by default). The two
method traps surfaced here (window-containment exposure arithmetic on a sliding-window stream; constant-LR
best-val ladders replaying lower tiers) are codified in `CLAUDE.md` pitfalls.

**Context**: 2026-11-07, GPU (RTX 3080 Ti, owner-approved for the session), `tools/run_g28_scaffold.py
generate | train --steps {2000,6000,12000} | collect --tiers 2000,6000,12000`; 18 backbones
`outputs/binding_{rigid,loose}_sepmix_k4_d192_l4_seed{1337,1338,1339}_st{2000,6000,12000}` + 108 probe
heads `outputs/binding_probe_{mode}_sepmix_k4_bb{seed}_st{steps}_rp{243,63}_seed{1337,1338,1339}` (all
gitignored), gated on checkpoint-exists 42/42 per tier (no silent non-saves); `outputs/g28/collect.json`
holds every number above. Corpora committed. Wall-clock ≈ 7.5 h total, ~95 % of it the full-val-stream
pass every 200 steps (~41 s each; `--val-max-batches` deliberately not used to keep F82's recipe exact).
New code: `generate_binding.py --n-filler-mix`, `binding_probe.py --ref-pos` (post-split stratum
filter, saved in the head checkpoint), the driver; default paths byte-identical (the committed
`binding_rigid_v1.jsonl` head regenerates byte-for-byte; `tests/test_generate_binding.py`). Tests:
`test_generate_binding.py` (+3), `test_binding_probe_ref_pos.py` (5), `test_g28_driver.py` (6).
Verifier: `python tools/verify_finding.py F100 --device cpu` (direct payload-byte scoring, independent of
the driver; SUPPORTS 2026-11-07 on this machine; INCONCLUSIVE without the gitignored backbones).

**Status**: acted on — TP-76 (done). Resolves F98 open items (1) the run, (2) the ~167 B init band
(scaffold-dependent), (3) scaffold-by-default for sl512 designs (yes). Extends F56 to the binding
construction; re-scopes F81/F82 (append-only, neither edited). D-20 re-scope PROPOSED above, not applied.

**Confidence**: the verdict and every number `[verified]` (collect.json, three tiers, 3 × 3 × 2 heads
per tier); "exposure is not the explanation" `[verified]` under the dataset mechanics read from the code;
"the wall is corpus-induced" `[verified]` for this pair/recipe, `[probable]` as a general statement
(one capacity, one mix design, K=4, payload_len 1 — the G-28 cap); mechanism identity `[imagined]`.

**Open**: (1) MECHANISM — is the scaffolded 235 B binding read by the same content-addressed tag head
(F62 attribution / F67 activation patch at ref_pos 243 on the saved tier-6000 checkpoints; CPU eval-only,
no training)? F56 reported a weaker distributed binder on its scaffolded sl512 corpus; the flat curve here
argues against a weaker binder but does not identify the head. (2) MINIMAL scaffold — one short
separation vs a range; same-corpus mix vs a short→long curriculum; whether the scaffold must share the
tag alphabet. (3) The take point inside (2000, 6000] steps (a 3000/4000 tier, or per-stratum surprisal
logged during training). (4) F82's 184/201/218 B single-separation cells were never escalated; moot for
the law after this result, still correct as measured. (5) Whether the leg-(b) "unusable trace" is
range-limited in general or only at this K/payload (3 seeds here).

**Extends/refines** (append-only, none edited): **F82** (wall scoped to single-separation corpora;
gap-decay likewise), **F81** (GAP-ROBUST scope), **F98** (its reserved run; items 1–3 resolved), **F56**
(scaffold variable confirmed on the binding construction), **F71**, **F53**. Relates to **D-20** (reach
caveat: re-scope PROPOSED, unchanged), **D-21** (matched method reused unchanged), **F63** (per-seed
reporting), **F96** (split guard), **F1** (best-val step diagnostic — the replay caveat).

**Dated note — 2026-12-07 (before publication): exposure.** The heading and the confidence line above say exposure is not the
explanation. Later findings narrow that. F116 found the 235 B comparison made here right (3.1 k complete 235 B bindings in the
mix against 8.1 k in F82's failing cell), but the mix shows the rule about twelve times as often per window at any separation
(about 1.0 complete binding per window against 0.084), and F82's cells were trained on at most 16,200 complete 235 B bindings
(and read at no more than 10,800) against the mix's 97,209 across its separations, so separation and exposure were collinear.
F117 showed that F82's corpus is memorised when trained longer, and F118 found that single-separation 235 B binds with no
scaffold at 2 of 3 seeds on a corpus of new documents ten times larger (frozen class EXPOSURE-SUFFICES). The measurements in
this file stand; the scaffold is an accelerator (F118: at least 18 times fewer steps), not a requirement.
