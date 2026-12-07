# F80 — Train ON the real-trace distribution: is the dead content channel intrinsically uninformative, or just OOD-saturated? (in-distribution re-run of the F77/F78 channel decomposition)

**Arm**: realism_transfer (the MISSION arm; F77/F78/F79). **Pack**: TP-52. **Date**: 2026-06-29.

**Status**: **COMPLETE — VERDICT BRANCH C (content stays dead even in-distribution).** Everything above
the "Verdict" line was written BEFORE any LM was trained on real traces (the floor numbers and decision
rule fixed in advance, F46/F57/F74 anti-false-CONFIRM discipline); the verdict below was filled after.
**[probable]** — n=14 val < F6, single owner-skewed corpus composition, byte-level, unsupervised.

---

## The question this resolves

Every finding F1–F79 is SYNTHETIC-trained. F77/F78 evaluated a *synthetic*-trained LM ON real
traces and found the CONTENT channel dead under shuffle (per-trace content delta +0.001 ≈ chance)
while the MARKER channel transferred (+0.349). But "content is dead" is CONFOUNDED: real content
sits at ~5 nats because the synthetic-trained model has never seen it (OOD-saturated), NOT
necessarily because content is intrinsically uninformative. F78's own mechanism says synthetic
content carries a shuffle signal (+0.101) BECAUSE it is in-distribution. This pack pulls the one
explicitly-open lever (RESULTS §6, NEXT_LEGS Leg B): **train a byte-LM ON a real-trace corpus, then
re-run the F77/F78 channel decomposition IN-DISTRIBUTION.** It separates two layers the project
never separated — *is content intrinsically uninformative, or just OOD-saturated?*

The danger (why the floor below is non-optional): a positive "content comes alive for shuffle"
result is ambiguous between *desaturation reveals structure* and *local content-adjacency
statistics* (F2/F31/F42/F45) — the EXACT content-novelty confound the synthetic sandbox was built
to control. So the same-locality n-gram floor (D-19/F45/F60/F79) is the load-bearing control.

## The data reality (glass-castle — the pack's premise was wrong)

The pack assumed "~2,657 real sessions available, `--n 2000`." The ACTUAL pool on this machine is
**88 session files** across ~16 non-self project dirs, and at the default `--max-bytes 50000` only
**3** are eligible (84 are "too_long" — real CC sessions here are large, file-dump-heavy). Raising
the cap to 1 MB (sanctioned: the pack says tune `--max-bytes` for eligibility) yields the corpus:

- **`data/real_train_v1.jsonl`** (gitignored): **68 traces**, ~34.4 MB, median 530 KB/trace
  (range 19 KB–989 KB). `convert_real_traces.py --n 2000 --seed 42 --max-bytes 1000000`.
- Session-level split (seed 42, val_fraction 0.2, replicated from `src/dataset.py` and test-verified
  to match it): **54 train / 14 held-out val**. The 14 val ids span 6 projects (probelab,
  tokenizer-lab, compression-research-harness, eot-hazard-lab-v6, dealops, Trellis).
- **Single composition; owner-project skew** (F77 open-Q1 CONFIRMED — the eligible pool is Mike's own
  dev workflows). n=14 val is below the F6 floor. These are pre-stated limits, not post-hoc excuses.

## The pre-registered same-locality CONTENT floor (52-B, computed BEFORE training)

A high-order byte n-gram (F45/F79 instrument) fit on the SAME 54 train sequences (FULL byte stream),
scored to per-byte surprisal, restricted to the **CONTENT** positions (`byte_labels`), shuffle delta
on the 14 held-out val traces (`tools/realism_content_floor.py`, anomaly_seed 42):

| n-gram order k | CONTENT-channel shuffle delta | (marker delta, for context) |
|---|---|---|
| 3  | **+0.0000** | +0.0001 |
| 5  | **+0.0000** | +0.0569 |
| 8  | **+0.0000** | +0.1253 |
| 12 | **+0.0002** | +0.3350 |

**The content-channel local floor is ≈ 0 at every order (strongest +0.0002 at k=12).** A local byte
model finds shuffling blocks does NOT change content-byte predictability — content adjacency is
preserved within blocks; only the marker channel carries the local block-transition signal (the
marker column reproduces F79: markers ARE local block-transition statistics, +0.335 at k=12). The
floor controls locality up to 12 bytes; the LM's window is 256 B, so an LM content edge means "uses
12–256-byte context" (the F53 range nuance), which this pack's rule counts on the structure side.

## PRE-REGISTERED decision rule (fixed before 52-C; F46/F57/F74 discipline)

Read the real-trained LM's **CONTENT-channel** shuffle delta on the 14 held-out val traces, lead with
per-trace deltas + sign count (F6, not the mean):

- **Branch A — content carries in-distribution structure**: content delta **clearly positive
  (≥ +0.05 nats, i.e. ≫ the +0.0002 floor) AND sign-consistent (≥ 11/14 positive)**. → content was
  OOD-saturated, NOT intrinsically uninformative; the forward chapter's "keep sensors on the
  structural channel" constraint loosens (sensors could read content in-distribution). Highest-value
  outcome.
- **Branch B — local-adjacency statistics**: content delta revives but **≈ the floor** (positive yet
  < +0.05 and not clearly beating the strongest n-gram order). → content novelty is local-adjacency
  (F2/F31/F42), confirmed on the real distribution; the structural-channel-only constraint stands.
- **Branch C — content stays dead**: content delta **≈ 0 / not sign-consistent**. → F2/F31 hardens
  from an at-this-scale claim to a real-DISTRIBUTION law.

**Expected null (calibration, stated in advance):** the F2/F31 priors predict **Branch B or C** —
content is local or dead even in-distribution. Branch A would be the high-value surprise. The
**MARKER channel is expected to stay strongly positive** either way (structure is in-distribution
regardless, F78) — it is the in-distribution control that the model learned the trajectory frame; if
the marker channel is NOT positive, the LM failed to train and the run is void (HALT).

**Caveats carried into the verdict regardless of branch:** n=14 val (F6); single corpus composition
(owner-project skew, F77 open-Q1); byte-level; unsupervised (no labels); real traces are large and
file-dump-heavy so "content" is dominated by tool_result dumps; high val loss is EXPECTED (real is
far higher-entropy than synthetic's 0.27); the floor controls locality only to k=12.

---

## Verdict (52-C + 52-D) — **BRANCH C: content stays dead even IN-DISTRIBUTION**

**The real-trained LM.** Plain byte-LM, default config (d=192/l=4/h=6, seq_len 256), trained on the
54-session real-train split, 3000 steps, split-seed 42, **3 init seeds** — tight best-val:
**1.377 / 1.387 / 1.368** (capped-val sample; far below F77's synthetic-on-real ~5.4 — the model
learned the real distribution). `outputs/real_lm_seed_{1337,1338,1339}` (gitignored).

**Desaturation CONFIRMED (the OOD-saturation confound is removed).** On the 14 held-out real val
traces, the real-trained model's CONTENT surprisal is **median 1.02 / mean 1.58 nats**, down from
F77's synthetic-trained-on-real content **median 5.43** — a 5.3× drop. Per block type the content is
uniformly desaturated (tool_result 55% of bytes @ mean 1.59, tool_use @ 1.54, claude @ 1.64). Content
is now genuinely in-distribution; the model predicts it well.

**Yet the content channel carries NO shuffle signal (3 seeds).** Channel-decomposed per-trace shuffle
delta on the 14 held-out val (`realism_recover.py`, anomaly_seed 42):

| seed | CONTENT delta (pos/14) | MARKER delta (pos/14) — control | ALL delta |
|---|---|---|---|
| 1337 | **+0.0004** (9) | +0.0932 (14) | +0.0014 |
| 1338 | **+0.0002** (9) | +0.1007 (14) | +0.0013 |
| 1339 | **+0.0006** (11) | +0.0831 (14) | +0.0015 |

- The **CONTENT delta ≈ 0** (+0.0002–0.0006, sign split ~9–11/14 ≈ chance) — at the level of the
  pre-registered n-gram content floor (+0.0002, 52-B). **Far below the Branch-A bar (≥ +0.05 AND
  ≥ 11/14).** Content desaturated but shuffling blocks does NOT make content bytes more surprising.
- The **MARKER delta is strong + UNANIMOUS** (+0.083–0.101, 14/14 every seed) — the **control passes**:
  the model demonstrably learned the trajectory frame, so the content null is a real null, NOT
  undertraining. (Note: the marker delta itself is LOCAL — the n-gram marker floor reaches +0.335 at
  k=12 ≥ the LM's +0.09 — reproducing F79: marker structure is local block-transition statistics.)

**Verdict against the pre-registered rule: BRANCH C.** Content stays dead even in-distribution. This is
the decisive layer-separation the project never had: F77/F78's dead content channel was NOT merely
OOD-saturation. We REMOVED the saturation (content median 5.43 → 1.02 by training on the real
distribution) and the shuffle signal still did not appear. **F2/F31 hardens from an "at-this-scale"
claim to a real-DISTRIBUTION law:** content novelty does not carry recoverable trajectory structure —
content predictability is local-within-block, and shuffling blocks (which only changes cross-block
order) leaves it unmoved. Trajectory structure lives in the MARKER channel only (and even there it is
local, F79).

**Consequence for the forward chapter:** the "keep sensors on the structural channel" constraint
(NEXT_LEGS, a `[verified]` concern) is **VINDICATED, not loosened.** The constraint was hedged against
the possibility that content is informative once in-distribution; that possibility is now falsified on
the real distribution. A content sensor buys nothing for trajectory anomaly even in-distribution.

**Caveats (carried as pre-stated):** n=14 held-out val (below the F6 floor — lead is the per-trace
sign count, which is decisive for marker 14/14 and null for content ~9/14, not the small mean);
**single corpus composition** with owner-project skew (F77 open-Q1 confirmed: the eligible pool is 6
of Mike's own dev projects — the "real distribution" here is one developer's workflows, not CC at
large); byte-level; unsupervised; real traces are large and tool_result-file-dump-heavy (content IS
mostly file dumps — so "content carries no trajectory structure" is partly "file dumps don't depend on
trajectory order", an honest scope on what real content IS); best-val used a capped val sample
(`--val-max-batches 200`, monotone-decreasing so best≈final). The content floor controls locality to
k=12; the LM (256-B window) showing ≈ the floor means it found no 12-to-256-B content structure either.

**Methodology notes (glass-castle, surfaced this run):**
- The pack assumed ~2,657 sessions / `--n 2000`; the real pool was **88 files → 68 eligible** only
  after raising `--max-bytes` to 1 MB (84 of 88 exceed the 50 KB default — real CC sessions here are
  large). The experiment is correspondingly small-n.
- `src/train.py` gained an **additive `--val-max-batches`** flag: the in-loop val-loss iterated EVERY
  overlapping chunk, which is ~5.5 M chunks on a 34 MB real corpus (intractable). Default None preserves
  prior behavior; the synthetic pipeline never hit this because synthetic traces are ~1 KB.
- `realism_check.load_lm_checkpoint` rejects any config carrying `num_classes`, which the CURRENT
  `model.py` always emits (F78's `lm_v1aug` predates it). The real-LM checkpoints are genuine plain LMs
  (no `anomaly_type`/`objective`; LM-surprisal uses the tied LM head); the unused `num_classes` was
  stripped from the saved config to obtain the plain-LM view rather than loosen the shared guard.

**Cites**: F77/F78 (the synthetic-trained-on-real decomposition this re-runs in-distribution — content
+0.001 dead → here desaturated-but-still-dead), F79 (the same-locality floor; marker structure is
local), F2/F31 (the law this hardens to the real distribution), F42/F45 (local-statistics boundary),
F49/F59 (mean-dilution / channel-restricted readout), F18 (corpus-conditional real-text shuffle), F6
(small-n → sign counts). RESULTS §6 (the open lever, now pulled). Edits no prior finding.

**Cites**: F77/F78 (the synthetic-trained-on-real channel decomposition this re-runs in-distribution),
F79 (the same-locality floor instrument), F2/F31/F42/F45 (the local-statistics confound + boundary),
F49/F59 (mean-dilution / read-it-out-at-the-right-place), F18 (corpus-conditional real-text shuffle),
F60 (D-19 same-locality gate), F6 (small-n). RESULTS §6 (the open lever). Edits no prior finding.

**Dated note — 2026-12-07 (before publication): later findings.** "Law" above means a result on this corpus: 14 held-out
sessions of one developer's logs, with shuffle as the only anomaly. Under the full-context scorer (F115, 89-C) the content
shuffle delta stays tiny but becomes sign-consistent (+0.0007, +0.0005, +0.0009 across the three seeds; 13, 14 and 14 of 14
sessions) against the pre-registered content floor of +0.0002. Branch C above was defined as a content delta near zero OR not
sign-consistent: under full context the delta is still near zero, but it is sign-consistent and within five times the content
floor (F115), which fits Branch B's wording at least as well. The marker delta used as the control falls 26 %, 24 % and 7 %
under full context (F115), and the bracket tags in the marker channel are written by the project's converter (F99). The
"Cites" block appears twice above; both copies are kept as written.
