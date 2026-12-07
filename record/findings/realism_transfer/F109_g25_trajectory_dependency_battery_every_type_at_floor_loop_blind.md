### F109 — TP-84 / G-25: the first battery of TRAJECTORY-DEPENDENCY violations — dependency inversion, orphan result, tool-NAME coreference mismatch, redundant loop, role-sequence break — read AT the violation site on held-out synthetic traces against the F95 backoff floor: **every detected type is DETECT-AT-FLOOR** (a ≤ 20-byte local model reproduces 102–333 % of the LM's site signal; shuffle anchor 136 %), the **redundant loop is BLIND in both directions** (the verbatim copy is NOT cheaper for the LM: +0.05–0.07 nats, sign 0.58–0.75), and the NAME-coreference "D-20 cell" is **confounded by construction** — the result header's name is locally predictable from the use block's argument tail, so the frozen k = 20 floor reads it (f = 1.15) while the k ≤ 12 floors are blind (negative). F79's "local block-transition detector" verdict extends from `shuffle` to the whole trajectory-frame family; F14's open question 4 is answered: byte-preserving trajectory anomalies ARE detected, and all of them locally.

**Arm**: `findings/realism_transfer/`. Task pack `task-packs/done/TP-84_g25_trajectory_dependency_battery.md` (goldprint G-25, owner-approved
2026-11-12, `docs/ACTIVE_PLAN_2026-11-12.md` §7 item 2). **CPU eval-only; no training, no GPU, no API, no new corpus.** Pre-registration:
`config/tp84_frozen.json` — rules + the F42 byte-invariant table committed as RULES_FROZEN (effa3e7) before any LM number on a new type; the
Gate-0/1 values and the shuffle anchor added as ANCHORED (d3ee3c3) before the battery ran. Instruments: `src/anomalies.py` (five new functions,
`TRAJ_ANOMALY_TYPES`, `apply_traj_anomaly`), `tools/tp84_traj_battery.py` (gate / anchor / battery / verdict), results `outputs/tp84/`
(gate.json, battery_seed{1337,1338,1339}.json, verdict.json; gitignored). Append-only: F2, F14, F42, F48, F78, F79, F92, F95, F99 are not edited.

> **Verdict (frozen rule, `tp84_traj_battery.py --verdict`; `[probable]` per type).** Primary readout = the per-trace delta of mean surprisal
> over the violation SITE (the `[tag]` bytes of the blocks the corruption touched), on the 24 HELD-OUT sessions P_val, three plain-LM seeds,
> against one Witten-Bell backoff floor (`BackoffNgramScorer(order=20)`, fit on the LMs' 94 training sessions) read at k = 20 (primary; 8 / 12
> reported). Anchor `f_shuffle(20)` = D_ng/D_lm on `shuffle` = **1.357**.
>
> | type | n | D_lm^site, seeds 1337 / 1338 / 1339 (sign +) | D_ng^site k = 8 / 12 / 20 | f(20) | branch (predicted) |
> |---|---|---|---|---|---|
> | shuffle (anchor) | 18 | +0.423 / +0.421 / +0.462 (18/18 ×3) | +0.034 / +0.227 / +0.574 | 1.357 | AT-FLOOR by definition (DETECTED) |
> | (a) dependency_inversion | 24 | +0.753 / +0.731 / +0.746 (24/24 ×3) | +0.154 / +0.530 / +1.167 | 1.565 | **DETECT-AT-FLOOR** (AT-FLOOR) |
> | (b) orphan_result | 24 | +1.012 / +0.998 / +0.982 (24/24 ×3) | +0.009 / +0.440 / +1.022 | 1.024 | **DETECT-AT-FLOOR** (AT-FLOOR or BLIND) |
> | (c) name_mismatch | 24 | +0.257 / +0.268 / +0.274 (23 / 24 / 22 of 24) | −0.047 / −0.038 / +0.307 | 1.148 | **DETECT-AT-FLOOR** (the D-20 cell: ABOVE or BLIND) |
> | (d) redundant_loop | 24 | +0.073 / +0.053 / +0.062 (17 / 14 / 18 of 24) | +0.029 / +0.056 / +0.116 | 1.882 | **BLIND** (AT-FLOOR / INVERSION) |
> | (e) role_sequence | 24 | +1.034 / +1.266 / +1.232 (23 / 24 / 24 of 24) | +1.761 / +2.551 / +4.102 | 3.331 | **DETECT-AT-FLOOR** (AT-FLOOR) |
>
> ABOVE-FLOOR needed f ≤ 0.5 · f_shuffle = 0.68; no type reached it. Four of five predictions in the pre-registered table held; the one
> genuinely open cell, (c), read AT-FLOOR for a reason the table did not anticipate (§4).

---

#### 1. Construction (frozen before any number; re-derivations vs the goldprint are in the pack)

- **Pools.** P_val = the 24 sessions of `synthetic_v1_plus_aug` in the three checkpoints' `val_session_ids` (identical across seeds, asserted;
  HELD-OUT — re-derivation 1: G-25 named `synthetic_v1`, 20 of whose 25 sessions are LM-train, and F58's rule is that contamination inflates
  detection). P_v1 = `synthetic_v1`, kept as the F78 comparability anchor and reported beside. Floor fit = the 94 train sessions, full byte
  stream (F79/F95 `load_fit_sessions`). Checkpoints `outputs/lm_v1aug_seed_{1337,1338,1339}` (plain LMs: no `objective`, no `anomaly_type`,
  no `num_classes` — the F101 guard).
- **Battery** (`src/anomalies.py`, one seeded pair = a `[tool_use:X]` block immediately followed by `[tool_result:X]`): (a) swap the pair's
  two blocks; (b) delete the pair's use block; (c) rename the pair's result header to a different corpus tool name; (d) insert one verbatim
  copy of the pair after it; (e) relabel the FIRST `[claude]` header as `[user]` (every P_val session has exactly one `[user]`, so the
  goldprint's "two users with no claude between" cannot be made by reordering — re-derivation 3). Every P_val session is eligible for all
  five; 18 of 24 for shuffle (≥ 4 tool blocks). Byte-invariants per type are tested literally (`tests/test_traj_anomalies.py`).
- **Readouts.** SITE (primary; re-derivation 2 — a one-block violation among 7–12 blocks is diluted ~10× in a whole-channel mean, the
  F49/F59/F77 shape): marker bytes of the touched blocks in corrupt vs original; for (d) ALL bytes of the inserted copy vs the original pair.
  Beside it: the whole MARKER channel (`byte_labels`, full and frame masks), ALL bytes, and for (c) the NAME-span bytes of the renamed header.
  Floor = the same byte positions under `per_byte_surprisal(text, max_order=k)` of ONE fitted scorer (F95 exact one-fit-many-orders).
- **Rule.** sign+ iff ≥ 80 % of eligible traces are positive in EACH seed (re-derivation 5); f(t) = D_ng^site(t) / median_seeds D_lm^site(t);
  ABOVE iff sign+ ∧ f ≤ 0.5 · f_shuffle; AT-FLOOR iff sign+ otherwise; INVERSION iff sign−; else BLIND. k = 20 primary because the backoff
  floor is monotone in k in-distribution (F95), so it is the STRONGEST same-locality baseline (D-19; re-derivation 4).

#### 2. Gates (PASS; `outputs/tp84/gate.json`)

| gate | rule | measured |
|---|---|---|
| 0 — F78 reproduction | P_v1, seed 1337, anomaly seed 42, whole marker channel = +0.3822 (17/17) ± 1e-3 | **+0.3822 (17/17)** — the same code path (`shuffle_channel_deltas`), reproduced to 1e-4 |
| 0 — dead instrument | P_val shuffle site delta > 0 with sign ≥ 90 % per seed | +0.4227 / +0.4210 / +0.4620, **18/18 in every seed** |
| 1 — floor coverage (F92/F95) | mean orig at marker positions under k = 20 ≤ 4.5 nats | **0.065 nats** (fallback 5.5452); effective order **19.10 / 20** |
| anchor | f_shuffle(k) = D_ng^site / median D_lm^site | k = 8 **0.081**, k = 12 **0.536**, k = 20 **1.357**; whole marker channel: LM +0.343 vs floor +0.189 / +0.365 / +0.710 |

The anchor itself restates F79 on the held-out pool: at k = 12 the local floor reproduces 54 % of the LM's shuffle site signal (F79's 98 % was
the whole-channel number on P_v1 at k = 12 — here the whole-channel ratio is 0.365 / 0.343 = 106 %), and at k = 20 it exceeds the LM.

#### 3. The four detected types are local

- **(a) dependency inversion** — a `[tool_result:X]` before its `[tool_use:X]`. The LM fires on the two swapped headers in 24/24 traces in every
  seed (+0.73–0.75 nats at the site); the k = 20 floor fires harder (+1.17). The violation is a locally rare header bigram
  (`]…\n[tool_use:` after a result), exactly as the F42 table predicted. Whole-channel: LM +0.42–0.46 (24/24) vs floor +0.89.
- **(b) orphan result** — the predecessor → `[tool_result:` transition is locally rare; LM +0.98–1.01 at the orphan header (24/24 ×3), floor
  +1.02 (f = 1.02). The set-level reading "X was never called" is not needed to detect it. On the whole marker channel the LM (+0.32–0.34)
  exceeds the floor (+0.29 at k = 20; −0.001 at k = 8) — the only whole-channel cell where it does — but the site rule is primary and the
  pre-registered reading is AT-FLOOR.
- **(e) role-sequence break** — `[user]` at a non-initial transition is UNSEEN in the fit corpus, so the floor over-fires (+4.10 at k = 20,
  +1.76 already at k = 8) at 3.3× the LM's +1.03–1.27 (23–24 of 24). AT-FLOOR; the LM's smaller response is the content-generalizing
  smoothing F79 described, not a different signal.
- All three on P_v1 (reference, mostly LM-train): the same picture (LM +0.69–0.73 / +0.86–0.90 / +0.94–1.24; 25/25 each; floor k = 20 +1.24 /
  +1.08 / +4.45).

#### 4. (c) NAME coreference — detected, but the floor reads the name from the argument tail

- The LM reads the renamed result header at +0.257 / +0.268 / +0.274 (sign 23 / 24 / 22 of 24) and the renamed NAME bytes at **+0.643 / +0.660
  / +0.683** (23 / 24 / 22 of 24): the use → result name agreement IS predicted, at every seed. Use → result header separation on P_val:
  35–264 B (median 50 B; 23 traces ≤ 128 B, 1 at 264 B, which still reads +0.43–0.50 — in reach of the 256-B window at the pair, the
  F53/F89 regime).
- The k = 8 and k = 12 floors are **negative** on the site (−0.047 / −0.038) and on the name span (−0.205 / −0.204): a ≤ 12-byte local model
  cannot see the agreement. The k = 20 floor reads it (+0.307 site, **+0.763 name span**, f = 1.15 → AT-FLOOR under the frozen primary order).
- Per trace (seed 1337), the k = 20 floor's site delta is a near-constant **+0.431** for every `view → str_replace` rename whose use block ends
  in a `"path": "x.py"}` tail, +0.137 for three others, +0.21–0.33 for `bash →` and +0.36–0.46 for `str_replace → view`: the floor's 19-byte
  context at the result-header NAME position spans `…"a.py"}\n[tool_result:` — the END of the use block's arguments identifies the tool
  (`view` args end in a path, `str_replace` in `new_str`, `bash` in a command), so the result name is locally predictable WITHOUT reading the
  use header. The LM's own site signal is reproduced by that cue (f = 1.15), so this cell cannot count as a non-local readout, and the
  pre-registered ABOVE / BLIND dichotomy for the D-20 cell does not apply: the construction's local cue was the confound the F42 table missed.
- Two traces fail for the LM: the only `web_search` pairs (`web_search → str_replace`, 6 of 468 headers in the corpus) read +0.04 / −0.01 at the
  site and +0.08 / −0.06 at the name — the binding for a rare tool is weakly learned, the F61 predictive-necessity (b) shape in miniature.
  [numbers verified; reading probable]

#### 5. (d) redundant loop — BLIND, no copy discount

The inserted verbatim copy of a (use, result) pair is NOT cheaper for the LM: mean surprisal over the copy's bytes is **+0.073 / +0.053 / +0.062**
nats ABOVE the original pair's (sign + in 17 / 14 / 18 of 24; per-trace deltas −0.20…+0.70 at seed 1337), against an original-pair level of
0.214 nats/byte. The two-sided rule reads BLIND; INVERSION (the G-8 Branch-D hypothesis — a looping agent is LOW-surprisal) does not occur for
this model: a 1.9 M-parameter, 4-layer, 256-byte LM trained on 94 sessions shows no in-context copy / induction advantage on a repeated
~100-byte span. The floor reads +0.03–0.12 (it cannot see a within-document repeat either). On P_v1 the copy reads slightly MORE positive
(+0.10–0.12, 21–23 of 25). A repeat RULE detects the loop at 1.0 by construction (re-derivation 6), so even an INVERSION would not have been a
detection win. [verified]

#### 6. What moves

- **F79 / F42 harden from shuffle to the trajectory-frame FAMILY.** Every trajectory-dependency violation whose detection the pack
  pre-registered as AT-FLOOR read AT-FLOOR, with f = 1.02–3.33 at k = 20: on this frame the LM's structural signal is local header-transition
  statistics with content-generalizing smoothing, and a ≤ 20-byte backoff model reproduces or exceeds it on every type. F79's "the marker
  channel is a local block-transition detector" was measured on one anomaly; it now holds on five (six with shuffle).
- **F14 open question 4** ("are there other byte-preserving trajectory anomalies that DO work?") — yes, all of them are detected (sign ≥ 0.92
  on four types), and none above the same-locality floor.
- **F48's sibling.** The NAME-level mismatch is detected by the plain LM head (+0.26 header / +0.64 name span), unlike F48's content-mismatch
  null — but F48 read an untrained specialist head (F101), so the honest contrast is with F12/F14/F50's real-LM-head tr_mm detection:
  header-name and body mismatches are both detected, both locally.
- **D-20 — no edit, one PROPOSAL and one method note.** The frame's use → result NAME binding is in reach (median 50 B) and predictive (every
  synthetic pair matches), and the LM reads it out sign-consistently — consistent with the law. But on `synthetic_v1` the binding is locally
  CUED by the argument tail, so this corpus cannot deliver the in-reach non-local test G-25 §8 wanted; a clean test needs tool-neutral argument
  tails (or a padding scaffold between the args end and the result header), which is the light-GPU item G-25 §6 deferred. PROPOSAL: record in
  D-20's commentary that a coreference test is only non-local if the determinant is not recoverable from the ≤ k bytes before the query — the
  F79 floor discipline applied to the CONSTRUCTION, not just the readout.
- **Mission statement (`docs/ACTIVE_PLAN_2026-11-12.md` §0).** The trajectory-level "no" no longer rests on reach alone: with injected
  trajectory-frame violations IN reach, the instrument detects them and a local model reproduces every detection. The synthesis can state the
  trajectory-frame result as measured. The scope stays synthetic (G-2 / G-8 territory for real traces).

#### 7. Method notes (not new pitfall rows; the existing F42 / F79 / F95 rows cover them)

- The SITE readout was the right primary: on the whole marker channel the same violations read +0.03–0.46 (10× diluted for one-block types);
  on the site they read +0.26–1.27. The pre-registration chose it before any number.
- A pre-registered byte-invariant table can miss a local cue that is not a byte INVARIANT but a byte CORRELATE (the argument tail ↔ tool name).
  Before calling a coreference cell non-local, check what the k-byte floor can read at the query — here the k = 8 / 12 / 20 sweep made it
  visible (negative, negative, positive).
- Compute: the whole battery (5 types × 2 pools × 3 seeds + gates) ran in under two minutes of CPU.

**Status**: acted on — TP-84 executed in full on CPU (2026-11-12); G-25 → `goldprints/done/`. **Four DETECT-AT-FLOOR, one BLIND, no
ABOVE-FLOOR, no INVERSION.** No prior finding edited; D-20 untouched (proposal above). **[probable]** per type: synthetic distribution; one
corpus family (P_val sessions are augmentations of base sessions the fit corpus also contains — both readouts see that equally); n = 24
(18 for shuffle) per type, so deltas and sign counts lead and no AUROC is reported; three LM seeds, one architecture; eval-only. The gate
record, the per-type numbers and the branch assignments are `verified` from run output.

**Open questions**: (1) A tool-neutral-tail (or padded) NAME-coreference corpus to run the (c) cell as a genuine in-reach non-local test
(G-25 §6's light-GPU item; the construction, not the instrument, is the gap). (2) The copy / induction null at this scale: does a wider or
deeper LM show the INVERSION on repeated spans? (a one-seed sl1024 read is cheap: `outputs/lm_v1aug_sl1024_seed_*` exist). (3) Real traces:
the same five constructions on `data/realism_check/real_v1.jsonl` through the same site readout and backoff floor (G-22-adjacent, owner-local
data; F99's frame caveat applies). (4) The orphan type's whole-channel LM > floor (0.33 vs 0.29) is reported, not read; a per-position
decomposition would say whether a non-adjacent effect exists.

**Citations**: G-25 (the design), F42 (byte-invariant discipline; block-type-sequence detection is local), F78 WITH F79 / F95 / F99 (the
restrict-the-readout method and its deflation), F92 / F95 (coverage check, backoff scorer, effective order), F14 (OQ4), F48 → F101 (the
untrained-head caveat), F53 / F61 / F89 (the D-20 coreference precedent), F49 / F59 / F77 (dilution → site readout), F58 (contamination
inflates detection → held-out pool), F6 / F7 (deltas + sign counts + seed spread), F91 (dead-instrument gate), D-19 (strongest same-locality
baseline), D-20 (untouched).

**Dated note — 2026-12-07 (before publication): a miscount, and F112.** The table above shows three of its five predictions
held, not four: (c) was predicted ABOVE or BLIND and read AT-FLOOR, and (d) was predicted AT-FLOOR or INVERSION and read
BLIND. The redundant loop's BLIND class is a chunked-scorer result: under the full-left-context scorer F112 re-classes it
DETECT-AT-FLOOR, with a tail repeat penalty of +0.070 to +0.087 nats/byte across the three seeds. The copied span is a median
of 169 B (range 78 to 444; F112), not about 100 B.
