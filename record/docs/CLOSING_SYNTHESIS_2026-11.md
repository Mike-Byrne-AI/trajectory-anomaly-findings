# trajectory-anomaly — closing synthesis (2026-11-12)

*The entry point. It supersedes `docs/RESULTS.md` (banked at F86, dated notes to F108) as the one document that states what this
project asked, what it established, and what it never tested. F-numbers resolve through `FINDINGS.md`; decisions through
`DECISIONS.md`; the method through `CLAUDE.md`'s pitfalls table. Status tags: `[verified]` = measured in this repo under a
pre-registered rule; `[probable]` = inferred from measured mechanism or scoped by sample size; `[imagined]` = designed, not built.*

> Written 2026-11-12 after the last three results of the active plan landed the same day: F109 (the trajectory-dependency battery), F110
> (the one-head-control re-run of F108's sub-test (a)) and F111 (the CodeTraceBench locality leg). Every number below is quoted from a
> finding; nothing here is new measurement.

---

## 1. The question, and the answer

**The question** (CLAUDE.md §Mission): *can per-token surprisal from a tiny char-level transformer trained on Claude Code traces flag
genuinely anomalous agent trajectories — or does the signal collapse into a "rare bytes detector" at this scale?*

**The answer is no, for every instrument and every label this project could test** `[verified]`, and the interesting content is
*where* the no comes from:

| what was pointed at the instrument | result | findings |
|---|---|---|
| injected byte / JSON structure violations (shuffle, path injection, JSON grammar, coreference, counting, depth, binding) | detected **iff** in reach and predictive — the boundary law; the detections that survive are read out by a targeted head, not by the whole-document surprisal mean | F2–F76, D-20 |
| the same law's mechanism | one direct tag-reading head on single-separation corpora; a two-hop relay through fixed delimiter slots on scaffolded corpora — the route follows the training curriculum | F62/F67, F100, F102, F108 |
| injected **trajectory-frame dependency** violations (result before its call, orphan result, tool-name mismatch, repeated call, role break) | every one detected, every one **at the same-locality floor**: a ≤ 20-byte backoff n-gram reproduces 102–333 % of the LM's site signal; the repeated call is blind in both directions | F109 |
| real Claude Code traces, structure channel | the marker-channel "transfer" is ≥ 59 % reproducible by a ≤ 12-byte local model, and the frame it predicts is the converter's own | F77/F78 → F79, F92, F95, F99 |
| real Claude Code traces, content channel, trained in-distribution | content desaturates and stays dead to structure | F80 |
| the one real outcome label at scale — prospective `is_error` on 211,014 real tool calls | predictable at 0.805 AUROC from a char n-gram bag of **the call's own line**; no transformer read — surprisal (≤ 0.60), a trained 1.9 M-parameter LM at d192 @ 256 (0.72–0.76), or 0.6–1.5 B frozen LMs (0.77–0.78) — beats it; a joint head adds +0.014 | F103–F107 |
| a trajectory-LEVEL anomaly label | none reached Gate 0a on the owner's data (interrupts 98 markers, Codex aborts 297 < 864); the one external candidate — CodeTraceBench's human `incorrect` / `unuseful` step labels on four foreign scaffolds — is **lexical at zero parameters**: the labeled step's own action text reads 0.774, every context floor reads lower | F103, F111 |

So the "rare bytes detector" reading of the question is right at this scale and *also* too coarse: the model reads out genuinely
non-local constraints when they are in reach and predictively load-bearing, it does so through identifiable circuits, and none of
that reaches the altitude of a trajectory anomaly — because the dependencies that make a trajectory anomalous sit far beyond any
window this instrument has (§6), and because, where a label does exist, the lexical content of the labeled step already carries it.

**The deliverable** is therefore not a detector. It is (i) the boundary law and its mechanism, (ii) the pre-registered negative on real
labels, and (iii) the method that produced both without a single headline surviving un-deflated when it should have been deflated
(§7). `docs/ACTIVE_PLAN_2026-11-12.md` §5 holds the publishing / reuse assessment.

---

## 2. The boundary law

**D-20 (`[probable]`, owner-confirmed re-scope 2026-11-07).** A tiny byte-level LM **usably reads out** a non-local constraint —
coreference, counting, depth, binding — **if and only if** (a) the constraint is within attention **reach** and (b) it is
**predictively load-bearing** in training. A weak, linearly accessible but *unusable* trace can persist without (b). The axis is
range × predictive necessity; it is not byte-locality (F53 falsified that), not constraint type (F57/F59 unify three), and not
magnitude (F75 invalidated F74's ceiling).

What each leg means after the full record:

- **Leg (a), reach, is a within-window learnability condition, not a context-window limit.** On single-separation corpora the
  binding is learned cleanly to ≈ 135 B and not past ≈ 167 B at ≤ 12,000 steps (F82); with a short-separation scaffold in the same
  corpus it is learned to 235 B, the full window, at 3/3 seeds from 6,000 steps (F100). "Reach ≈ the window given a scaffold" (F56,
  F100) is the operative sentence. Curriculum, not architecture, set F82's wall.
- **Leg (b), predictive necessity, is the causal lever**, isolated by a matched loose-vs-rigid retrain on corpora byte-identical except
  for I(tag; payload): decode 1.000 when predictive vs 0.654 when not, floor 0.490 (F61); gap-robust across separation × arity (F81).
- **The verb is "reads out", not "represents".** Every representational null re-read at the position with the right head flipped,
  3/3 (F46 → F59, F43 → F49, F30 → F32); the representation was there, the native whole-document readout diluted it.
- **Four levers do not move the wall**: capacity (F41), data scale (F12/F27), context without reach (F14/F51), tokenization
  (F50/F51). Data *distribution* (training on real traces) was pulled too and did not reveal content structure (F80).
- **What the law does not claim.** The counting pillar is weaker than its headline: a declared-digit marginal shortcut reproduces
  F57/F75's discriminative cells (F97), so counting stands as the graded in-reach direction, not as a measured per-count capability.
  Depth is over-close-verified to d = 8, not fine-resolved (F76). Most LM backbones are single-init per corner (F63/F69 de-risk the two
  highest-stakes legs).

---

## 3. The mechanism — the route follows the curriculum

`[probable]`; causal knock-outs, 3 seeds per stratum, relative gates frozen before any intervention (F108).

- **Single-separation corpora (F62/F63/F67, reproduced F108):** predictive necessity gates the *strength* of a pre-existing Layer-0
  tag-reading head (loose 6.5× → rigid 21–49× enrichment; the init-robust quantity is the 5.4–7.5× amplification ratio). Knocking that
  head out destroys the readout at 55 B (0.013–0.046 → 2.1–4.3 nats). It is already dispensable at 119–135 B on the same kind of
  corpus (F108, reported-only).
- **Scaffolded corpora (F102, F108):** that head is a no-op even at 55 B. The binding travels a **two-hop relay**: Layer 0 stamps the
  tag into the fixed-position delimiter bytes right after it (rigid and loose alike); rigid-only Layer-2/3 readers read those slots from
  the query. One reader per seed carries both 55 B and 235 B (RELAY-ONLY 3/3 at both distances). The slots are delimiter-addressed and
  redundant: rewriting the readers' slots re-routes across a ~50-slot mailbox (MIXED); a key-letter rename costs ≤ 0.1 nats.
- **Coreference on the sl512 backbone (F54, F108):** direct heads at 21–125 B (DIRECT-ONLY 3/3; F54's L3H5 is causally necessary on
  its original corpus, A4); not bound enough to ask beyond 205 B (VOID).
- **D-20 leg (b), restated (PROPOSED, not applied):** predictive necessity gates *whichever route the curriculum built* — hop 2 of the
  relay on scaffolded backbones, the direct head on single-separation ones.
- **Control-construction lesson (F108):** a per-layer control whose cardinality grows with the named set is not a fixed instrument;
  F108's anchor A2 failed on exactly that (a four-head control moved 0.40 nats while each head alone moved ≤ 0.06), so sub-test (a) was
  reported-only. **TP-79a (F110)** re-froze a one-head control (`config/tp79a_frozen.json`) and re-ran (a): **A2 TAKES on both original seeds**
  (the one-head controls move ≤ 0.063 nats; the old four-head set still +0.40), so (a) is deciding — **(a-55) DIRECT-ONLY 3/3** (the Layer-0
  tag head is the only necessary member among 16–19 in every seed: +4.30 / +2.09 / +3.89 nats) and **(a-far) INCONCLUSIVE** (119 B: no named
  route necessary, every named head together moves 0.38 of B; 135 B RELAY-ONLY; 151 B direct-by-decode with partial readers). On
  single-separation backbones the direct head's necessity ends between 55 and 119 B and no single route replaces it — F82's weakly bound
  corners, where the curriculum built no clean route.

---

## 4. The real-label result and its floor

`[verified]` numbers; `[probable]` scope — one owner, about fourteen weeks of transcript archives (labels from 2026-08-01 to 2026-11-07), one harness family (F103–F107).

| detector | real prospective `is_error`, grouped-fold AUROC | note |
|---|---|---|
| tool name alone | 0.670 | the label-marginal floor |
| parsed-event rules over the whole prefix (R0) | 0.79 (full set) / 0.76 (ladder rows) | short-range: the last 6 events ≈ the whole prefix |
| **char n-gram bag of the call's own line (char₁)** | **0.805** denial-free, 0.804 within-session | the strongest zero-parameter detector; F103's 0.730 was this signal diluted over a six-event bag |
| zero-parameter sequence surprisal (event / byte n-gram) | ≤ 0.60 | the project's original instrument |
| tiny LM trained in-distribution (d192 @ 256 events / bytes), hidden state → head | 0.73 nested / 0.75–0.76 fair | both rungs BELOW their frozen predictions (F107) |
| frozen 0.6–1.5 B LMs, hidden state → converged head | 0.774–0.782 | between the rules and the char bag (F106) |
| char₁ ⊕ frozen LM joint head | +0.014 [+0.008, +0.019] over char₁ | marginal, control-clean; the dense head is data-bound at 36 k rows (F106-addendum) |
| native surprisal of every trained or frozen model | 0.54–0.60 | dead as a detector |

Reading: on the one real label at scale, the signal is *which calls fail* (command, path, permission rule), not *which trajectories go
wrong*; the trajectory adds ≈ 0.01 on top of the call line; no transformer read beats a bag of character n-grams over the same bytes.
This is F2/F31/F80's pessimistic pole at the mission's terminal altitude, measured rather than extrapolated. The comparison detector
(char₁ + rules) is a usable pre-execution risk prior at 0.80 AUROC on a 2 % base rate, not an alarm, and says nothing about trajectory
anomalies (`docs/ACTIVE_PLAN_2026-11-12.md` §5).

---

## 5. The trajectory-level question — injected and labeled

**Injected (F109, synthetic, held-out traces, 3 LM seeds, CPU).** The five rule-labelable trajectory-dependency violations were the
first time the instrument was pointed at the mission's own noun. All four order / reference / role violations are detected at the
violation site with sign ≥ 0.92 and all are **at the floor** (f = D_ng/D_lm at k = 20: 1.57 / 1.02 / 1.15 / 3.33 vs the shuffle anchor
1.36); the repeated call is **blind** — the verbatim copy reads +0.05–0.07 nats *above* the original, so there is no induction discount
at this scale and no "looping is low-surprisal" signal; the tool-NAME coreference cell — the one in-reach predictive binding on the
frame — is read by the LM (+0.64 nats on the name span) but is *locally cued*: the use block's argument tail identifies the tool, so a
20-byte floor reproduces it while 8- and 12-byte floors are blind. F79's "local block-transition detector" verdict therefore holds for
the whole trajectory-frame family, and F14's open question 4 is answered: byte-preserving trajectory anomalies are detected, locally.

**Labeled (TP-83, CodeTraceBench, foreign scaffolds).** 853 of 1,000 human-verified trajectories aligned to the manifest's step counts
under adapter rules fixed by alignment before any label was read (mini-SWE-agent 133/150, SWE-agent 106/108, OpenHands 434/520 across
two artifact layouts, Terminus2 180/222); 39,145 steps, 1,628 labeled anomalous (1,429 `incorrect` + 199 `unuseful`), N_min 520 at
M = 0.05, planted control 0.9995 (`config/tp83_frozen.json`, FROZEN before any floor). The pre-registered question was the label's
LOCALITY under the project's zero-parameter floors (the step's own text, the last six steps, the full prefix) with task-grouped folds
(F111): **Gate 1 PASS** — FLOOR **0.774** [0.740, 0.806] is the char n-gram bag of **the labeled step's own action text** (word 0.769);
every floor that adds context reads lower (six-step bags 0.733–0.735, the full-prefix rules 0.753 — and the rules over the focal step alone
read 0.7524 vs 0.7525 with the whole history, so the history features add nothing; the step's own observation adds nothing, 0.768);
position alone 0.681, scaffold / model alone 0.592; within-trajectory 0.75–0.79 over 346 trajectories, so the signal is step-level, not
trajectory base rate. **Locality LEXICAL, POSITIONAL off → the frozen stop rule closes the sensor arm; plan item 2 stays gated for good.**
Caveats carried: four foreign scaffolds, 14.7 % of trajectories excluded by alignment, SWE-bench/GPT-5 0.91 vs TerminalBench 0.65
(Terminus2 0.61, where index agreement rests on count equality alone), `unuseful` (199 positives) at 0.63 vs `incorrect` 0.79; a permuted
grouping inflates the content floors by +0.08 (task memorisation), which is why the folds were grouped by task.

---

## 6. The reach argument

Why the trajectory-level "no" is more than the absence of a label `[probable]`:

1. **Natural non-local dependencies in real traces sit far beyond any window this instrument has.** In the owner's Claude Code logs the
   Read(X) → Edit(X) path coreference has a median separation of ≈ 72 kB; 0.9994 of the pairs lie beyond a 256-byte window, 1 of 1,669
   inside it (F89). Under a *controlled* in-reach separation the same binding IS read out (F89, Branch A confirmed, the project's first
   real-data non-local readout) — so the limit is reach, not representability.
2. **Extending reach by representation did not help on the real label.** The event-token rung gave the model 256 *events* of context —
   the rule floor's own reach — and it still read less of `is_error` than the rules (F107, P2 refuted-down). The 1,024- and 4,096-token
   rungs (P6) were never trained; their predictions are untested, and both measured rungs missed on the far side of theirs.
3. **Where a dependency IS in reach on the trajectory frame, a local model reproduces the LM's signal** (F109). Reach alone would not
   have converted the frame violations into a non-local readout; the frame's grammar is short.
4. **The one remaining external label** (CodeTraceBench) read LEXICAL (§5, F111): a human judgment of "this step is incorrect or
   unuseful" is carried by the step's own action text at zero parameters, and no prefix-context floor rises above it. A longer-context
   instrument has nothing to add here; the label a learned model could still earn its keep on — one the step line does not carry — was not
   found in this corpus (`unuseful`, 199 positives, is the nearest candidate and is below any N_min).

---

## 7. The method, and what it caught

Every load-bearing result came from four disciplines; every one of the project's fast-confident claims that later deflated was caught
by one of them (CLAUDE.md's pitfalls table is the operational form, 40-odd rows):

1. **Read the signal out where it lives.** Whole-document means dilute single-byte and thin-channel effects: F46 → F59, F43 → F49,
   F30 → F32, F77 → F78, and inside a zero-parameter floor F103 → F104 (the six-event bag diluted the call line from 0.805 to 0.730).
   F109 read one-block violations at the site (10× over the whole channel).
2. **Floor against the strongest same-locality baseline, and make the floor causal when the probe is.** F46's 0.88 lost to a local
   logistic's 0.91; F78's +0.349 was ≥ 59 % reproducible by a backoff n-gram (F79/F95); every F109 cell lost to a 20-byte floor; the
   realism frame was the converter's (F99). Coverage of the floor must be shown (F92), and a byte *correlate* can cue a determinant even
   when every byte *invariant* holds (F109's argument tail).
3. **Isolate the axis with a matched control, and verify the anchor takes on this construction.** F61's loose-vs-rigid retrain; F61's
   own first anchor that did not take; F93's split-seed glass castle; F102/F108's copied positive control that was dispensable on the new
   construction; F108's control whose cardinality grew with the named set.
4. **Pre-register, freeze, then read; report the spread, never one good run.** Every pack since TP-64 froze its rule and constants in a
   committed file before its first number; the F93 / TP-64 / TP-66 copy-a-number failures became the re-derivation discipline; TP-75's
   bit-identity bar became a tolerance plus rank guard; the ladder's ceiling check trimmed 11 GPU-hours and its trimmed rungs, once
   measured, missed on the far side (F105 → F107).

Reusable artifacts: the event parsers and pinned archive snapshots (`tools/cc_events.py`, `tools/archive_snapshot.py`), the
grouped-fold floor harness with cluster bootstraps (`tools/tp77_floors.py`, `src/grouped_folds.py`, `src/tfidf.py`), the converged
dense logistic (`src/tp77_logistic.py`), the unattended-run primitives (`src/run_ledger.py`, `tools/ladder.py`), the mechanism kit
(`tools/binding_relay_trace.py`, `tools/patch_*_head.py`, `tools/perturb_slots.py`, `tools/g30_verdict.py`), the realism trio, the
trajectory-dependency battery (`tools/tp84_traj_battery.py`), and the CodeTraceBench adapter (`tools/ctb_adapter.py`).

---

## 8. Never tested, and why

Inherited from `goldprints/TRIAGE_2026-11-12.md` §4 and `docs/ACTIVE_PLAN_2026-11-12.md` item 2:

- **A trajectory-LEVEL anomaly label on the owner's data** — none reached Gate 0a (interrupts 98 markers; Codex aborts 297 < 864). The
  user-interrupt label needs 3–4× the markers (months of logging). CodeTraceBench's step labels (§5, F111) were the external substitute,
  on foreign scaffolds, and read lexical; 147 trajectories stayed excluded by alignment or missing artifacts, with the complete OpenHands
  SWE-bench streams (`swe_raw/`, ≈ 1.7 GiB) outside the approved download — unlikely to move a 0.27 margin.
- **A semantic label the labeled step's own text does not carry** — the one place a learned model could still earn its keep (G-29 Branch D's
  prior). `is_error` (F104) and CodeTraceBench `incorrect` (F111) both turned out lexical; `unuseful` is the nearest candidate and is under
  any N_min.
- **Cross-population realism (G-2 / TP-70)** — no second population of Claude Code users' traces.
- **The rungs above d192 @ 256 (P6, ≈ 8 GPU-h), 78-F fine-tuning, the tiny backbone's complementarity** — gated on §5 producing a
  non-lexical label; both measured rungs came in below prediction, so the prior for the rungs above is lower than at F105.
- **A genuinely non-local NAME-coreference test on the trajectory frame** — needs tool-neutral argument tails or a padded scaffold
  (F109 §4); the instrument is ready, the construction is not.
- **G-30 (d), the training-time key rename; a scaffolded coreference corpus for the long-separation relay** — mechanism completeness
  (F108 open items 1 and 3).
- **The forward chapter** (same-type stacking past K = 3, placement, the orchestrator — G-14 / G-20 / G-21 / G-23 / G-26) — parked after
  F106/F107 set its bar: any learned sensor must first clear max(rules, call-line TF-IDF) on grouped folds, within session; none did.
- **The D-20 red-team (G-27)** — conditional on the mechanism note being written.
- **The two un-re-read E2 nulls** — F31 in-reach path coreference (API-gated; its evidence base weakened by F101) and F45 beyond-window
  balance (expected to survive).
- **Fine depth resolution (G-13), counting reach on a scaffold (G-24), the realism-arm range instrument (G-16 / G-22)** — parked;
  each refines a leg the law already scopes.

---

## 9. Scope and honest limits

- Toy scale throughout: ≈ 1.9 M parameters, ≤ 256-byte windows (4,096 tokens at the ladder's untrained top), synthetic corpora of tens to
  thousands of short documents; the real-label arc is one owner's fourteen weeks of logs; CodeTraceBench is four foreign scaffolds.
- Below the F6 floor (n < 10) deltas and signs are reported, not AUROC; the realism and battery results are delta-based by contract.
- Most LM backbones are single-init per corner; probe heads and the real-label floors are multi-seed / multi-fold.
- Reproduction: 3 keystones (F53/F61/F75) retrain-and-attest from committed corpora (`results/keystones.json`, TP-57); real transcript
  corpora, archives and checkpoints stay owner-local and gitignored; every committed frozen file (`config/tp7x_frozen.json`,
  `config/tp83_frozen.json`, `config/tp84_frozen.json`) records its inputs' hashes and the freeze commit.
- The owner confirmed TP-79's re-derivations 1–10 on 2026-11-11, before its work began `[edited 2026-12-07]`; one small erratum
  candidate surfaced here: F103's T2 line prints "M = 0.0614", which does not follow from its own rule (N_min 864 reproduces at
  M = 0.05; the HALT verdict is unchanged). The erratum is appended to F103 as a dated note (2026-12-07).

---

### Dated note — 2026-11-13 (TP-85 → F112): the scoring-time context correction

*Appended, not edited in: the body above states F109 as it was measured.* `per_token_surprisal` scores any text longer than 256 bytes as
independent, byte-0-aligned chunks, so at the SCORING readout a byte's usable context is uniform on [0, 255] — mean ≈ 128 bytes — while the
k = 20 n-gram floor always has its full context; training windows are sampled at every offset, so this is a scorer property, not a model one.
F109's redundant-loop copy had its complete original in-chunk for 5.4 % of its bytes. Re-read under an additive full-left-context scorer
(`src/score.py::sliding_surprisal`, pre-registered in `config/tp85_frozen.json`, the shuffle anchor re-derived under it: 1.357 → 1.307):

- **§5, "the repeated call is blind in both directions"** → under the chunked scorer. Under full context the loop cell is DETECT-AT-FLOOR on the
  whole-copy readout (sign+ 1.00 / 0.96 / 1.00, f 1.12), and its TAIL — the ~150 bytes where a ≤ 20-byte model's delta is exactly 0 by construction —
  reads a sign-consistent REPEAT PENALTY of +0.07 nats/byte in all three seeds against a negative drift control. There is still **no induction
  discount**; the verbatim repeat is read as *less* likely once the model can see it. Non-local by construction, ≈ 10 nats per copy, never a
  detection win over a repeat rule.
- **§6(3) stands.** Every frame violation remains at the floor on its primary readout; the four one-block header cells moved 1–8 % and kept their
  verdicts; no cell reached ABOVE-FLOOR.
- **§1 / §4 / §6 wording "≤ 256-byte windows", "the 256-B window", "within a 256-byte window"** describe the model's training window; at the
  scoring readout the realism-arm and battery numbers (F77–F79, F92, F95, F99, F109) were read with a mean of 128 bytes. On 20-byte header sites the
  tilt is a few percent against the LM (so F79/F95's ≥ 59 % floor bound would loosen slightly, not flip); the realism reads were not re-run.
- **§8 gains one line:** the repeat-penalty mechanism control (a non-repeat insertion at the same position) and the realism arm under the sliding
  scorer — both CPU, both unrun.

*Both run later the same day (GPU scoring, pre-registered):* **TP-86 → F113** — the repeat penalty is REPEAT-SPECIFIC: an unseen native pair copied
to an out-of-place site reads ≈ 0 on its tail (0.07 × the anchor), a foreign pair +0.07–0.15 (24/24), so the penalty needs a visible earlier copy,
not a misplaced position (post-hoc: a pair sitting after content it overlaps reads MORE surprising — hypothesis). **TP-87 → F112-addendum** — the
realism arm under full context: the REAL marker delta FALLS 5–7 % (3 seeds, both masks, 20/20) while the floor is unchanged, so the "≥ 59 % local"
bound TIGHTENS to **≥ 63 %**; the loosening predicted two bullets above is refuted in direction — chunked scoring had inflated the real number. §4's
real-label result and §6(3) are untouched; §9's "toy scale" caveats apply to both.

### Dated note — 2026-11-14 (TP-88 → F114; TP-89 → F115): the closers round

Two of §8's "never tested" items are now measured. **Mechanism (F114):** retrained from scratch with every key letter renamed, the scaffolded
backbones rebuild the two-hop relay through the same delimiter positions (RELAY-ONLY 3/3 at 235 B and 55 B; slot Jaccard median 0.50; the direct head
not even named) — the relay is a property of the curriculum, not of the key bytes; and the 119 B carrier that no head-level instrument could find is
layer 0 as a whole (+2.20 vs B 1.33; 135 B layers 0 + 1 in series) — an early-layer multi-head carry, a third mechanism class. **Readouts (F115):**
the trained d192 byte backbone adds +0.009 to +0.010 over the call-line char bag (NOTHING by the rule; the event backbone +0.013 to +0.015, MARGINAL
— the frozen 1.5 B LM's size), so §4's class is final; F112's "repeat penalty" is a LATER-DISPLACEMENT penalty (a pair moved later with no copy reads
like the copy; the next pair moved earlier reads ≈ 0; the original's visibility is irrelevant) — the model reads a dependent successor preceding its
cause, one pair back; and the real-trained LM is FLAT under full context (content −0.6 / −0.0 / −0.5 %) while its marker delta falls a quarter —
§6's scorer caveat applies to F80's marker control too. Forks filed into probelab (NF-3 input), compression-research (BP-001 predictor: the LM codes
synthetic traces at 0.33 bits/byte but real traces at 2.24 vs xz 1.82, and 7.4 off-distribution) and tokenizer-lab (the byte-context confound).
The write-up drafts live under `docs/writeup/`.

### Dated note — 2026-11-15 (F116; TP-90 → F117; TP-91 → F118): the pre-archive round

A sweep before archiving found nothing open that would change §1's answer, and three sentences above that say more than the record supports.
Two are now corrected by measurement; one stays a named gap.

**§2, "Curriculum, not architecture, set F82's wall" — replace with: exposure set the wall; curriculum makes that exposure cheap.** F82's
single-separation 235 B cells were read at ≤ 10,800 complete bindings and F100's mix differed from them in exposure as well as in curriculum (F116
Part B). Two pre-registered controls followed. Training F82's own corpus 12.5× longer never binds: 150,000 steps on 598 KB is a thousand passes, and
the model stores the documents — training payloads 99 % right with the tag cut off, held-out 5.4–6.4 nats against chance 1.39 (F117; an epochs
manipulation, not an exposure one). The same recipe on a ten-times corpus of NEW documents **binds 235 B with no scaffold at 2 of 3 seeds** — 0.005 /
0.003 nats, top-1 1.000, destroyed by hiding the tag — but only between 100,000 and 150,000 steps (135k–202k complete bindings), after nine
checkpoints at chance and with no memorisation (F118). So F100's scaffold is an accelerator (≥ 18× fewer steps, ≥ 43× fewer 235 B bindings, 3/3
seeds), not a requirement, and leg (a) of the boundary law reads: within the window, a predictive binding is learned at 235 B given enough
non-repeating exposure; a short-separation mix cuts the cost by more than an order of magnitude. F100's numbers stand. §3's "the route follows the
curriculum" is untouched and gains an unmeasured cell: which route an unscaffolded 235 B model builds.

**§2, "Four levers do not move the wall: capacity (F41) …" — capacity is UNTESTED, not excluded.** `train_specialist.py` keeps the best validation
AUROC over 60–80 checks on one anomaly draw and the published per-seed number is that maximum in 84 of 84 runs (F116 Part A). At the median check
path_injection reads 0.501 against the published 0.605, and all nine F41 capacity cells read 0.43–0.51: F41 is a null at every size on a task with
no signal at this instrument, which says nothing about capacity on a constraint the model can learn. Shuffle (0.914 median vs 0.964) and
tool_result_mismatch (0.641 vs 0.751) keep their direction. The plain-LM arm, which selects on validation loss, is not affected.

**Still a gap:** the counting leg has no valid test (F97), and every mechanism claim is a necessity result — no sufficiency or causal-scrubbing
read exists.

**The method lesson (§7's list gains one):** a null about WHEN something forms is only as good as its bound. F82 stopped at 12,000 steps and called
a wall; TP-91's own ladder, had it ended at 100,000 steps, would have returned a clean 3/3 null past every exposure reference it named. The control
that settled it grew the corpus rather than the step count, put the memorisation read inside the frozen rule, and counted a take only if hiding the
determinant destroyed it. Formation here was delayed and abrupt at a fixed data distribution; runs are seeded and replay, so the window (seed 1338,
steps 100,000–120,000) can be re-entered with dense checkpoints. `[edited 2026-12-07]`

### Dated note — 2026-11-15, later (TP-92 → F119): the route of the unscaffolded models

§3's heading, "the route follows the curriculum", is narrower than it reads. The two single-separation models that bind 235 B without a scaffold
(F118) were read with the same frozen instrument as the scaffolded ones — naming rule, one-head control, knock-outs at the query — after the relay
anchor was re-derived 3 of 3 on the documents read. They disagree: seed 1338 is RELAY-ONLY (no head above 0.002 on the tag; one layer-2 reader costs
+1.88 nats alone against a baseline of 1.38; its slots share nothing with the scaffolded backbone's), seed 1339 is DIRECT-ONLY (one layer-0 head
holds 0.88 of its attention on the tag 235 bytes back; knocking it out costs +3.69 nats, its six candidate readers +0.001). Frozen class SEED-SPLIT.

What the record supports now: a mixed-separation corpus yields the relay in every model read; a single-separation corpus yields a direct head at
55 B in every valid cell; a single-separation corpus at 235 B yields either, decided by the run. Two things the arc had taken for limits are not:
a direct head can span 235 bytes, and a relay does not need a scaffold. There is no rate — two bound models, one of each — and the readings are
necessity results. A trace of each carrier through every saved checkpoint found no precursor at that spacing: weak tag attention comes and goes in
all three runs, including the one that never binds. `[edited 2026-12-07]`

### Dated note — 2026-11-16 (TP-93 → F120): inside the two formations

The trainer replays bit for bit, so both runs of F118 were re-entered with a checkpoint every 1,000 steps across the window in which each
binding forms; all seven compared checkpoints equal the originals tensor for tensor, through 150,000 steps. The two circuits form alike. The
carrier's attention rises first — the relay's layer-2 reader onto its slots from step 112,000, the direct layer-0 head onto the tag from 129,000 —
and the readout follows 1,000–3,000 steps later (first take at 115,000 and 132,000). From the last read at chance to the first bound read is
3,000 steps in both, at the end of plateaus of 114,000 and 131,000 steps. The relay's reader made one failed attempt first: its attention climbed
to 0.36 by step 109,000 and was back at 0.01 at 110,000, with the payload at chance throughout. Knocking the carrier out costs at most 0.06 nats
until the first take and +0.42 / +0.64 at it: the head attends to the right place before anything downstream uses what it reads. So the long
plateau is not a slow accumulation the loss hides, and F119's "no precursor" was a statement about 25,000-step spacing: the precursor lives inside
a few thousand steps. One run per circuit; the pre-registered classes are INTERMEDIATE (relay; one read slips to 0.18 at step 119,000) and ABRUPT
(direct head), both ATTENTION-LEADS.

### Dated note — 2026-11-16, later: four outside reads of the findings site

Before release the findings site was read by four reviewers, each a separate Claude session set up by the author on the owner's instruction (none
was a person; `[clause added 2026-12-07]`): a critical scientist, a
hiring reader, a skeptic, and an AI reader with web search. None had this session's context; their reports are kept verbatim in
`docs/SITE_REVIEW_2026-11-16.md`. They agree on the size: a small, real contribution — the call-line floor (§4, §5) first; the toy mechanism study
(§3 and the notes above) as a clean instance of known phenomena; the scoring-context correction as a known evaluation pitfall measured here. Three
statements in this document say more than the findings support, and one thing was missing.

**§4, last table row, "native surprisal of every trained or frozen model" — the frozen models' surprisal was never scored.** What was read as a
detector: the n-gram surprisal floors (0.576 event, 0.597 byte; F104) and the trained d192 backbones' own surprisal readouts (0.54–0.57; F107), all
within 0.54–0.60. The frozen 0.6–1.5 B language models were read through their hidden states only (F105, F106); `tools/lm_features.py` computes no
surprisal. The row should read "surprisal of an n-gram or of the trained tiny model". §1's "surprisal (≤ 0.60)" stands as worded.

**§4, "no transformer read beats a bag of character n-grams" — a statement about reads.** The transformers were frozen pretrained models read through
linear heads, and tiny models trained from scratch as language models. Nothing was fine-tuned on the label (78-F, §8), and the frozen models' heads
were still improving with more rows when the archive ran out (F106-addendum). On CodeTraceBench (§5, F111) only zero-parameter floors were run; no
model was read there.

**The 2026-11-14 note, "a third mechanism class" — one backbone at each separation.** F114's whole-layer result is one seed, and a direct read spread
redundantly across the heads of layer 0 is an equally simple reading of "no single head necessary, the layer is". On the mix (§3 and the 2026-11-15
notes): the mixed corpus differs from the single-separation one in how often a training window holds a complete binding (≈ 1.0 per window against
0.084, F100) as well as in the variety of separations, and no run separates the two.

**Missing: where this sits.** The record never placed its results against outside work; both write-up drafts say "to write". A first placement, each
source opened and read on 2026-11-16, is in `findings_site/content/context.json`. The scoring-context effect is documented practice (the Hugging Face
guide to the perplexity of fixed-length models). Plateaus that end abruptly with attention structure forming first, circuits that differ between runs
of one task, memorisation from repeated data, and selection bias from choosing on the reported metric all have well-known prior work, so F116–F120
are instances measured under pre-registered rules, not discoveries. A lexical floor on agent-step failure labels sits in the log-anomaly-detection
line, where learned detectors are known not to hold up. The search found nothing close to two specifics — the comparison tilt (a chunked model
against an n-gram that keeps its context) and a zero-parameter lexical floor on CodeTraceBench's step labels — which is the absence of a search hit,
not a novelty claim.

One sentence of the site's own wording was backwards and is corrected there: the later-displacement surprise (F115) falls on the pair that arrives
after its dependent successor, not on a call placed before the thing it depends on. Those cells are post-hoc (n = 17) and the confirmatory cell is
unrun.

### Dated note — 2026-11-21: a last check of the site's own wording, and of claims restated from the record `[edited 2026-12-07]`

The site's own wording, meaning everything on its pages that is not a quoted passage, was checked sentence by sentence before the release cut, against
the cell of the finding each sentence summarises: one reviewer on Claude Opus, started by the author with the content files and the record, then the
author against the finding files. The list, with the evidence for each sentence, is `docs/SITE_FACTCHECK_2026-11-21.md`. Every quoted number stood.
About ten sentences were wrong and about fifteen said more than their finding; all are corrected in words only. Of twenty-three of them traced through
the site's history, fifteen were already in the build the four outside readers read on 2026-11-16 and passed, and eight were added by the rewrite that
answered those readers. A read for impression does not check a sentence against its cell, and a rewrite made in answer to a review has itself not
been reviewed. One of the reviewer's own proposed rewrites was wrong and was not used, and a second reviewer, given only the sentences changed that
day, found further errors in the corrections and in this note; those are corrected too. The corrections that change what a reader takes away:

- **"Learned … only on documents that are not repeated" (F118).** The two runs that bound did so at 69–103 passes over their corpus. What they needed
  was a corpus large enough not to be memorised first; the 2,400-document corpus is stored from somewhere between 82 and 171 passes (F117).
- **"That held for every model read at the time" (F108 → F119).** F108's own single-separation cells at 119–151 B showed no single route
  (the stratum reads INCONCLUSIVE under F110's valid control). The direct head was the rule at 55 B only.
- **"Two model sizes" (F107).** Both measured rungs are d192 @ 256, one on events and one on bytes.
- **B.** The glossary called it the surprise with the link gone. It is ln 4 minus the bound value: the strength of the link.
- **"Scoring in windows tilts a model against its baseline."** On the 20 real traces the chunked scorer had inflated the model's marker delta
  (F112-addendum). The comparison is lopsided; its direction is not fixed.
- **"The formation result repeats that pattern"**, said of grokking's steady hidden progress. F120 found attention first and did not find steady
  hidden progress: in the one head followed per run, attention came and went (flickers of 0.12–0.14, one failed attempt at 0.36) and rose to stay
  3,000 steps before the first take.
- **Who read the site.** The trust list did not say that the four outside readers were AI reviewers started by the author. It does now.

The release snapshot of 2026-11-15 predates both site reworks and held the uncorrected pages. It is cut again from the commit that carries this note.

**A summary written for a separate, unpublished workspace restates 70 of this record's claims; it was checked against their sources the
same way** `[edited 2026-12-07]` (56 matched, 3 were cited to the wrong finding, 11 were off). Four points it turned up correct
or bound statements in this record:

1. **F117's open question 2 and F118's open question 5, a padded "sparse-55 B" arm to hold the visible fraction low, do not do what they say.** By
   F117 §4's own count the tag is among the inputs for 256 − s of the 256 windows in which the payload is a target (21 at 235 B, 137 at 119 B, 233 at
   23 B). That depends on the separation alone: 201 of 256 at 55 B, whatever the document length. Padding lowers complete bindings per window, not
   visibility. Low visibility at a short separation needs the sampler, the window length or the loss changed.
2. **F118's open question 4, a document-aligned sampler to separate bindings from updates, also moves visibility**, from 8 % to 100 %. Under that
   design bindings per step and visibility move together.
3. **Replay across a changed validation schedule holds only inside the first loader epoch.** `src/train.py` builds the training loader with
   `shuffle=True` and no generator of its own, so each epoch's order is drawn from the global generator, which every validation pass advances.
   Probe (2026-11-21, torch 2.6.0, CPU, no model): epoch 1 identical under two validation cadences, epochs 2 and 3 different, the same cadence
   identical throughout. One loader epoch (every window start once) is ≈ 37,000 steps on F82's corpus and ≈ 373,000 on TP-91's, so F117's step-6,000
   match, made across a changed validation schedule but inside the first epoch, and F120's replays, which kept the validation flags, stand as
   measured. A replay under a different validation schedule is exact only before the first epoch boundary.
4. **A best-validation checkpoint need not show binding.** F118's best-validation file for seed 1339 is step 110,000 and reads chance; the link
   forms at 132,000. (Seed 1338's, at step 120,000, happens to be bound.) Time-to-bind is read from exact-step checkpoints only. The scaffolded
   runs' best-validation steps (5,600 / 5,000 / 5,000; F118's comparison table) bound from above when the mix binds 235 B, the 2,000-step tier
   having failed (F100).

### Dated note — 2026-11-21, later: every head at 119 B (F121), and two record sentences narrowed

A fifth check of the site's own wording (five reviewers on Claude Opus, each started with one job; the lists are
`docs/RECHECK_2026-11-21.md`) found errors in the fourth check's corrections, and two sentences of this record that say more than their cells.
One of them could be measured, and was.

- **119 B: one head is necessary (F121).** The note of 2026-11-14 above, F110's dated note and F114 say that at 119 B layer 0 is necessary
  "where no single head was", "an early-layer multi-head carry, a third mechanism class". The stored cells had knocked out only two of layer 0's
  six heads alone: L0H1, the head the naming rule picked for its attention to the tag, and L0H2, the control. Every head was then knocked out
  alone under a rule frozen first: layer-0 head L0H0 costs +1.08 nats by itself (B 1.33; every other head at most 0.03; TP-88's layer and
  all-head sets reproduced exactly; the loose model unmoved). Frozen class ONE-HEAD. L0H0 holds 0.15 of its attention on the tag at the query,
  the second most after L0H1's 0.28; that the link depends on a direct layer-0 head here, as at 55 B, is probable. The frozen decode probe still
  ranks the tag after L0H0's removal (0.99993; accuracy 0.748) and falls to 0.692 with the whole layer out, so other layer-0 heads carry tag
  information too; the LM readout cannot split the layer's cost, which runs past chance. The "third mechanism class" is withdrawn. The same
  coverage gap exists at 55, 135 and 151 B, which were not re-read head by head.
- **F114's slots.** The note of 2026-11-14 says the renamed backbones rebuild the relay "through the same delimiter positions (RELAY-ONLY 3/3 at
  235 B and 55 B; slot Jaccard median 0.50 …)". F114's table gives slot overlap 0.00 / 0.67 / 0.50 by seed at 235 B, the median exactly on its
  pre-registered bar (its stricter prediction of 0.7 per seed was refuted), and a median of 0.42 at 55 B (reported only), classed
  RELAY-RELOCATES. What holds: the relay re-forms in every renamed model, through positions that overlap the original ones partly, and in one
  run not at all.
- **The note of 2026-11-21 above** says of F118's two runs: "What they needed was a corpus large enough not to be memorised first". F118's own
  sentence is about enough complete bindings, delivered through documents not repeated more than about a hundred times. The same note says F108's
  single-separation cells at 119–151 B "showed no single route": under F110's valid control 135 B read RELAY-ONLY and 119 B and 151 B INCONCLUSIVE,
  and at 119 B one head is now known to be necessary (above). And the note of 2026-11-15 says "a mixed-separation corpus yields the relay in every
  model read": that holds on the binding task; F108's coreference backbone, trained on a separation mix of its own, used direct heads.

The site's own wording was then rewritten with fewer sentences, and the changed sentences were checked against their cells in a separate pass,
whose items are corrected (`docs/RECHECK_2026-11-21.md`, section 6). This note was revised the same day after that pass; its first version is
in git history (`7b09c17`).

### Dated note — 2026-11-30: what the T1 label can see

From the release work on agent-log-parser: a read on the record's archive under a rule written before the first run and amended before any
count was read (`docs/PARSER_PLAN_2026-11-29.md`, section 6), run again as the reader changed (sections 10, 12 and 14) and last on 2026-11-30
with the reader as built at `2169df0`; its printout is `docs/parser_checks_2026-11-29/archive_read_2026-11-30.txt`. Between the first run and
the last, the shares below moved by at most 0.4 points (26.4 to 26.8 %) and the text's edge where the status is seen from +0.104 to +0.094. It
is not a finding.

The T1 label of F103 to F107 is Claude Code's `is_error` flag. On a Bash call the flag follows the exit status of the whole command line, with
the exceptions below, and with default options a shell reports the status of the last stage of the last command it ran. Read with the
exit-status reader of agent-log-parser 0.4.0 on the record's own archive (all 571,298 label rows reproduced with their labels): of the 393,478
shell calls in those rows, the status of every command the reader counts reaches the call's in 26.8 %, of some in 27.3 % and of none in
41.6 %. For the 35 programs (each with its subcommand) that ran at least 20 times each way in calls of one command, 185 failures by exit status
were recorded in the 62,891 calls whose status was not seen, against 658 at the same programs' rates when seen. That last number is an
estimate: it assumes that whether a run is piped, followed by another command or guarded by `|| exit` has nothing to do with whether it fails.
So on shell calls a failed command can go unrecorded: T1's positives are calls recorded as failed.

On the Bash calls in which the status of every command the reader counts reaches the call's, the call's own text still adds to the program
alone. On 44,310 such calls among the rows the floor drew (390 sessions, 1,200 failed), the call's own text reads 0.796 (0.767 to 0.817)
against 0.702 (0.671 to 0.736) for the program alone: +0.094 (+0.065 to +0.120). On all 253,131 drawn rows it reads 0.802 against 0.624 for
the tool's name. This is lexical-floor 0.3.1 at its fixed penalty `1e-4` (character 3- and 4-grams of the call's first 512 bytes, five folds
by session, 481 of the 913 sessions drawn whole with seed 0), not F104's protocol on the row set L, so it does not re-read F104's 0.805. The
language-model reads of F105 to F107 were not repeated on these calls.

Claude Code's documentation (tools reference, read 2026-11-30) says that the shell applies the options its rc file sets, and that for a Bash
tool call exit code 1 counts as a failure except from `grep`, `rg`, `egrep`, `fgrep`, `find`, `diff`, `test`, `[`, `git diff` and `git grep`.
It describes the current release; the archive was recorded with earlier ones. Among the 393,478 shell calls, 0 of 4,486 that end in `echo` or
`true` after other commands, and 4 of 39,646 that end in one pipeline into a filter, carry an exit code of 1 or 3 to 127, which a bash
started with default options cannot give them; that is under the reader's bar, so its classes, which assume default options, are kept. And
351 of T1's 12,206 positives (2.9 %) are a Bash or PowerShell call whose command starts, after at most one leading `cd`, with a search or a
listing (`grep`, `egrep`, `fgrep`, `rg`, `find`, `ls`, `findstr`, `dir`, `Select-String`, `Get-ChildItem`) and whose result's first line
starts `Exit code 1`; a call that carried a permission decision is not among them.

No class or verdict of F103 to F107 changes. F104's "which calls fail" reads more exactly as "which calls are recorded as failed".

This note was narrowed the same day after an outside check of its sentences (no number was wrong); its first version is in git history
(`389c7f2`).

### Dated note — 2026-12-01: the benchmark's two character bags under a chosen penalty

From the release work (`docs/LAUNCH_PLAN_2026-11-30.md`, section 2.4). The rule and the owner's yes were written before any fit. One
amendment, which changed the engine of the fit and restated the anchor as "within 0.0001 of the record's stored value", was written after
the anchors had been read and before any other value. The script and its printout are in `docs/sweep_checks_2026-12-01/` (`result.txt`). It
is not a finding.

F111 read the focal step's character bag at 0.774 and the six-step bag at 0.735 on CodeTraceBench (section 5 above: "every floor that adds
context reads lower"), both at one fixed penalty, `1e-4`. A fixed penalty may be a different strength for a longer bag, so the two bags were
read again with the penalty varied. The bags, the task-grouped folds and the idf rule are the record's, read from its stored features; the
logistic is lexical-floor 0.3.1's numpy port of the record's optimizer, at the record's 100 iterations. At `1e-4` it reads 0.774352 and
0.734808 where the record stored 0.774340 and 0.734782.

The order holds at every penalty read. With one penalty for all five folds, at each of nine values from 1e-7 to 1e-3, the focal bag read
higher by 0.0260 to 0.0401 (pooled), and the paired interval of the difference (tasks redrawn, the fits held fixed) lay above zero each time.
Each bag at its own best of the nine reads 0.7847 (at 3e-5) and 0.7458 (at 1e-5): +0.0389 (+0.0206 to +0.0561). That best is chosen on the
reported folds, which flatters both bags. With the penalty set inside each training fold instead, by each of the three candidate rules of the
lexical floor's experiment design (`docs/floor_checks_2026-11-29/harness/design.json`: one from the fold's row count, two chosen on inner
folds), the difference of the fold means is +0.0409, +0.0418 and +0.0431, above zero in each of the five folds under each rule (the smallest
+0.0126), and the pooled difference is +0.0391 (+0.0224 to +0.0545), +0.0532 (+0.0332 to +0.0714) and +0.0493 (+0.0282 to +0.0704).
The rule had named as its primary reading the one of whichever candidate that design's penalty stage would choose. It chose the third later
the same night (`docs/floor_checks_2026-11-29/harness/results/penalty.decision.json`), so the primary reading is the last of each three:
+0.0431 between the fold means and +0.0493 (+0.0282 to +0.0704) pooled.

Choosing the penalty moved the two bags about equally: from `1e-4` to its own best of the nine, the focal bag gains 0.0104 and the six-step
bag 0.0110 (pooled). So on this benchmark the six-step bag's lower reading is not explained by the strength of the penalty, at the nine
values and under the three rules read.

Limits. Every fit at the three weakest penalties, three of the ten at 3e-6, and five of the 240 inner fits (all at the weakest multiplier)
stopped at the 100 iterations, so that end of the curve is not a converged reading. With one penalty for all folds, the order turns in one of
the forty-five fold readings (at 1e-6, by 0.0010). Under the two rules that choose a multiplier per fold, the six-step bag's pooled value
falls 0.0161 and 0.0152 below its fold mean, against 0.0059 under the rule with one multiplier; the fold means are given beside the pooled
values for that reason. And the author's logs, where F104 read 0.811 against 0.720, were not read again.

No number, class or verdict of F111 changes.

This note was narrowed the same day after an outside check of its sentences. Two of its numbers were wrong in the last digit (0.0103 for
0.0104 and 0.0058 for 0.0059, each a difference of rounded values), and it had said that the amendment came before the values it governs;
its first version is in git history (`e379f6e`).

### Dated note — 2026-12-03: F106's stored scores read per fold, and on the calls whose status is seen

From the release assessment of 2026-12-03 (`docs/LAUNCH_PLAN_2026-11-30.md`, section 7). Two reads of out-of-fold scores the record had
stored (F104's floors and F106's cells on the row set L); no model was run and nothing was fitted. The scripts and their printouts are in
`docs/reread_checks_2026-12-03/`. Each script's docstring holds its rule. That the rules were written before the first run is the account
of the session that ran them. The first versions of the scripts and their printouts are kept beside the stored ones (`first_run/`); every
AUROC, difference and corrected t interval is the same in both. They show what was run, not when a rule was written. It is not a finding.

Why these two. F106 read each cell as one AUROC pooled over the five folds, with an interval from sessions redrawn and the fits held
fixed. The lexical floor's battery of made-up sets (`docs/FLOOR_PLAN_2026-11-29.md`, section 13) later found that, on sets with nothing
planted, a pooled value reads below one half and an interval of that kind leaves one half out more often than its bar allows, and that the
mean of the per-fold values with a corrected t interval over the folds clears both bars. And the note of 2026-11-30 above left the
language-model reads unrepeated on the calls whose exit status the label can see.

Read per fold, the four frozen-model cells are below the character bag of the call's own line by 0.0235 to 0.0314, in every fold. On the
5,962 calls where the status of every counted command is seen they are below it by 0.0115 to 0.0465, in four or five of the five folds,
and there no cell's five-fold interval excludes zero.

Per fold, on all rows. On the 44,092 denial-free rows of L (3,529 failed), the pooled values equal those stored in TP-80's A1 result file.
(F106's table is headed "Denial-free AUROC on L (44,969 rows, 4,406 positives)"; those two counts are of all rows of L.)
The folds' failure rates are 7.6 to 8.4 %, and the pooled value is 0.0012 to 0.0016 above the mean of the five per-fold values for the
character bag (char₁) and for each of the four cells. The cells' fold means are 0.7724 to 0.7803 against char₁'s 0.8038. The mean of the
per-fold differences is −0.0235 for Qwen3-0.6B `last@14` (corrected t interval −0.0360 to −0.0110), −0.0264 for Qwen3-0.6B `last@28`
(−0.0458 to −0.0069), −0.0266 for Qwen2.5-1.5B (−0.0476 to −0.0056) and −0.0314 for Llama-3.2-1B (−0.0500 to −0.0129), and each cell is
below char₁ in each of the five folds. By the rule the direction survives in all four. F106's pooled gaps were −0.023 to −0.031, and its
intervals were narrower (for Llama −0.041 to −0.023).

The joint head, per fold. The head of char₁ with the Qwen3 state (C1) gains +0.0140 over char₁ as a mean of per-fold differences, above
zero in each of the five folds; pooled it is F106's +0.0135. Its corrected t interval is −0.0012 to +0.0291, where F106's interval was
+0.0079 to +0.0191. The two secondary joint heads read +0.0066 (−0.0063 to +0.0195; above zero in four folds) with Llama and +0.0102
(−0.0054 to +0.0257; five folds) with Qwen2.5, and the permuted control −0.0039 (−0.0073 to −0.0005; below char₁ in five folds). C2 was
printed against char₁, which is not F106's pairing for it, and is not read here.

Where the status is seen. Each Bash row of L was classed from its labelled call's command by the exit-status reader of agent-log-parser
0.5.0 (a command was found for each of the 24,887 Bash rows). Of the denial-free rows, 5,962 are Bash calls in which the status of every command the reader
counts reaches the call's (771 failed, 12.9 %), 7,685 in which the status of some does (1,209 failed), 10,419 in which none does (375
failed, 3.6 %), 96 that the reader did not read, and 19,930 are calls of other tools. On the 5,962, char₁'s fold mean is 0.7656 and the
cells' are 0.7541 (Qwen3 `last@14`), 0.7523 (Qwen2.5), 0.7373 (Qwen3 `last@28`) and 0.7192 (Llama): differences of −0.0115 (−0.0460 to
+0.0230; below in four of the five folds), −0.0133 (−0.0288 to +0.0021), −0.0283 (−0.0624 to +0.0058) and −0.0465 (−0.1060 to +0.0131),
the last three below in every fold. By the rule the direction survives. None of the four intervals lies wholly below zero there. Against
the read on all rows, the gap is about half as large for Qwen3 `last@14` and Qwen2.5 and larger for the other two. C1 reads +0.0182 above
char₁ there (+0.0005 to +0.0359). Where the status of some commands is seen the four cells are 0.0418 to 0.0496 below char₁, in every
fold, each interval wholly below zero; where none is seen they are 0.0435 to 0.0950 below, in four or five folds. The tool's name alone
gives every Bash row of a fold one score, so it reads 0.5 in each fold; pooled over the folds it reads 0.4757 on the 5,962 and 0.5375
where no status is seen, which is the folds' levels and nothing else.

Limits. The scores are of heads fitted on all rows of L in their training folds. Only the rows a score is read on change, so no model was
fitted or chosen on the calls of one class. The classes assume a shell with default options (the note of 2026-11-30). The rows are L's and
the reader is 0.5.0, where that note read the rows the floor drew with the reader of 0.4.0, so the two are not one read. Only F106's
cells and F104's floors were read: F105's nested cells and F107's trained backbones were not, and char₁'s fixed penalty was not varied. The corrected t
interval was checked on made-up sets with the floor's own models; it was not checked for a dense head against a character bag on real
logs, or on a part of each fold's rows.

This note re-classes nothing: no class or verdict of F103 to F107 changes. F106's "CI entirely positive" for the joint head's gain reads
more exactly as: positive by F106's own interval, and above zero in each of the five folds, with the interval over the folds reaching
just below zero.

This note was narrowed the same day after an outside check of its sentences, which ran both scripts again and got the stored printouts
byte for byte. No number was found wrong. It had said that only F106's cells were read and that every Bash row was read by the reader, and it
had pointed to git for the first versions; the report is `docs/reread_checks_2026-12-03/sentence_check_report.md`.

### Dated note — 2026-12-06 (F122 to F126): the mix gives the relay in four of five seeds, and the route goes with the gaps at matched documents and step budget

This note takes in five findings of 2026-12-03 and 2026-12-04 that this synthesis did not yet hold. It measures nothing: every number
below is copied from the finding files, which are the record. It was written by the session that prepared the release, in the last pass
before the cut (`docs/LAUNCH_PLAN_2026-11-30.md`, section 2.6), so that the findings site's sentences about the mechanism can quote a
passage that states the counts. `[edited 2026-12-07]`

Section 3's heading, "the route follows the curriculum", and the note of 2026-11-15 ("a mixed-separation corpus yields the relay in
every model read") describe the models read by then, among them three seeds of each of the two recipes and, under the mix, three
more models trained with a renamed key (F114). The sentence was then written down as a prediction and tested on seeds that did not
exist.

- **Fresh seeds (F123).** Two new seeds of each recipe were trained, each once, after the class rule, the anchor rule and a guess at
  the outcome were frozen and committed (`a495298`). The one-gap half held: both new models are DIRECT-ONLY at 55 B, so the one-gap 55 B
  recipe has given a direct first-layer head in 5 of 5 seeds. The mix half did not hold as a rule: the mix of five gaps has given the
  relay in 4 of 5 seeds, at 235 B and at 55 B alike. The fifth, seed 1340, is DIRECT-ONLY at 55 B (its first-layer head L0H4 costs
  +1.650 nats alone, its named readers +0.048) and reads BOTH at 235 B: L0H4, with 0.23 of its attention on the tag 235 bytes back,
  costs +0.240, the nine named readers +0.541, each PARTIAL, and the ten together +2.045 against a B of 1.355. What carries its long
  gaps was not traced. All five mix seeds learn the 235 B link within 6,000 steps, whichever route they build, so what F100 measured
  stands. Two new seeds give no rate. The guess written at the freeze had put the mix half holding at about 0.75.
- **What the recipes differ in besides their gaps (F126).** The one-gap recipe trains on 2,400 documents for 2,000 steps, the mix on
  4,800 documents for 6,000 steps. Nine more runs, three seeds an arm, were read under a rule written before the first of them: one gap
  for 6,000 steps on the recipe's own 2,400 documents, one gap for 6,000 steps on 4,800 documents, and the mix for 6,000 steps on 2,400
  documents. Both one-gap arms read DIRECT-ONLY 3 of 3 at 55 B and the mix arm RELAY-ONLY 3 of 3, at 55 B and (reported only) at
  235 B. Frozen class ROUTE-FOLLOWS-GAPS: with the number of training documents and the step budget matched, the route still went with
  the gaps. Three things bound it. The step whose state is read is not matched: each run keeps its best-validation state, and that came
  later on the mix side of both pairs (steps 1,600 to 2,600 against 3,200 to 3,800, and 3,000 to 4,600 against 5,000 to 5,600). The arm
  trained longer on the recipe's own documents varies the steps very little: its state is the shipped one-gap model's in one seed and
  that model trained 600 or 1,000 steps further in the other two. And what comes with the mix (complete bindings per window at each
  gap, passes over the stream, stream length) is not separated from it. The frozen file was written before the first run and was not
  committed before it, so that order rests on file times. Three seeds an arm cannot see a minority like seed 1340.
- **Every head alone, and the document moved (F122).** Every head was knocked out alone in the 21 models named for the backbone
  release. No route class of the record changed (19 of 19 classed cells consistent). The one-gap 55 B model of seed 1338 has two
  first-layer heads that are each necessary alone (L0H1 +2.04 and L0H2 +2.09 nats, B 1.34), where the record's cell had knocked out
  one. And a count of necessary heads is a statement about place. With each document moved later in the 256-byte window, the mix
  models of seeds 1338 and 1339 have 329 shifts, over six units from 55 B on, at which the documents are answered right and no head is
  necessary alone, while the reader keeps its largest attention on the same byte of the document. The seed 1337 model keeps its reader
  necessary at every shift from 55 B on. So section 3's "One reader per seed carries both 55 B and 235 B" holds for seed 1337 at every
  place read, and for the other two with the document at byte 0 of the window. What carries the answer there when the reader is out
  was not read.
- **Another ablation (F124).** Every class above rests on mean ablation. With a head's write replaced by what the same head writes in
  another held-out document, the heads necessary alone are the mean-ablation heads in 13 of 15 model-gap units of the ten rigid models
  (the six the package ships and the four fresh seeds), and in the two others resampling finds more: in seed 1340's mix model at 235 B
  L0H4 and the last-layer head L3H4 are each necessary alone, and in seed 1341's mix model at 55 B its reader L3H3 is. No class
  changes: the one-head rule uses mean ablation. Mean ablation understates the relay readers' cost 1.9 to 4.5 times and the first-layer
  heads' 1.1 to 1.7 times.
- **Gaps no model was trained on (F125).** On new documents at every gap the window holds, four of the five mix models put the right
  letter first among the four letters in at least nine of ten documents at every gap inside the trained range. The fifth is seed 1337, which
  does so at every such gap but 201 B (0.535, between the trained 167 and 235 B). No one-gap model does so at any gap beyond 71 B.

What the record supports now, in place of the sentence of 2026-11-15: trained on one gap of 55 B, every model read uses a direct
first-layer head; trained on the mix of five gaps, four of five seeds of the recipe are RELAY-ONLY, and the fifth is DIRECT-ONLY at
55 B and BOTH at 235 B; the route goes with the gaps when the number of documents and the step budget are matched, and has not been separated from the step whose state is kept or
from how often a window holds a complete binding; and "one necessary head" describes a document at byte 0 of the window under mean
ablation. Section 3 and the notes above are not edited, and no finding's class changes by this note.

### Dated note — 2026-12-07 (before publication): edits to this file

At the owner's word this synthesis no longer names the successor workspace, which is not published, and a read before publication
found statements in it to correct. Each place changed inside a dated note is marked `[edited 2026-12-07]` or `[clause added 2026-12-07]`; what changed:

- §4 and §9: "one month" of transcript archives now reads about fourteen weeks (labels from 2026-08-01 to 2026-11-07), and the F103
  erratum line in §9 says the erratum is appended to F103 as a dated note.
- §9: the line that said TP-79's re-derivations 1–10 await the owner's confirmation now says the owner confirmed them on
  2026-11-11, before TP-79's work began. The confirmation was recorded that day in the private record's working log, so the line,
  written the next day, was stale; it also said "two" of a list of ten. It is marked `[edited 2026-12-07]`.
- Note of 2026-11-15: the formation window "can be re-entered with dense checkpoints" lost "— the first experiment for a successor".
- Note of 2026-11-15, later: its closing paragraph, which named the successor workspace, its pages and the thirteen checkpoints
  carried there, was removed.
- Note of 2026-11-16, later: the four reviewers are said to be separate Claude sessions, none a person, and the word
  "independent" was dropped from "four independent reviewers", since the author set them up.
- Note of 2026-11-21: its heading named "the hand-off", and the paragraph on the 70 claims named the workspace and the file its list
  is kept in; both now describe the summary without the name, and the paragraph keeps its tally.
- Note of 2026-12-06: "The owner may strike it." was removed; the owner read the synthesis before publication. That note's last
  line, that the notes above are not edited, was true when it was written.

No result, class or verdict in this file was changed by these edits.
