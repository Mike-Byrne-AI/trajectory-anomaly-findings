### F117 — TP-90 (F116 Part B's control, pre-registered): F82's single-separation 235 B corpus trained 12.5× longer — to 202,497 complete bindings, twice the scaffolded mix's total — **never binds in any of three seeds; it is MEMORISED.** Held-out payload surprisal goes from chance (1.39) to **5.4 – 6.4 nats**, training payloads become 99 % predictable **with the tag cut off**, and the whole-stream held-out loss climbs 1.49 → 7.0 nats/byte. Frozen class: **SCAFFOLD-NEEDED (bounded)** — but the class name over-reads the run: "more steps on a fixed 598 KB corpus" is an EPOCHS manipulation (41 → 1,028 passes), not an exposure one. What is established is that F82's wall is not a step-budget artefact: repeating that corpus feeds memorisation, not the rule. Whether a scaffold is NEEDED stays open → TP-91.

**Status tags**: `[verified]` = measured here under `config/tp90_frozen.json` (RULES_FROZEN at commit `ccc9f0f`, before any test-arm checkpoint existed); `[post-hoc]` = the memorisation read, added after the first test checkpoint read above chance, reported only, not in the frozen rule; `[probable]` = the mechanism sentence.

**Context**: TP-90 (`task-packs/done/TP-90_exposure_control_single_sep_235B.md`), owner-approved 2026-11-15. Corpus `data/binding_rigid_sep235_k4.jsonl` (F82's; 2,400 training documents, 598 KB train stream), `src.train` defaults (d192 / l4 / h6, seq_len 256, batch 16, lr 3e-4 constant, grad clip 1.0, `DataLoader(shuffle=True)`, split seed 42), seeds 1337 / 1338 / 1339, 150,000 steps, validation capped (`--val-every 5000 --val-max-batches 64 --val-sample strided`). The model state after exactly 6,000 / 12,000 / 25,000 / 50,000 / 75,000 / 100,000 / 150,000 updates was saved with the new additive `--checkpoint-steps` flag (tested: a run with it has bit-identical final weights and train losses). Read = mean payload-byte surprisal on the 600 held-out documents through `tools/run_g28_scaffold._surprisal_by_stratum`. GPU: ≈ 41 min per seed alone (three in parallel were GPU-bound at 55 s per 1,000 steps and were stopped at 4 %; the run was relaunched DETACHED and sequential — Task Scheduler task `tp90-train`).

---

#### 1. Gate 0 — existing checkpoints, before any training `[verified]`

| leg | read | bar | result |
|---|---|---|---|
| 0a positive control: the three scaffolded tier-6000 backbones on THIS corpus's held-out split | 0.0098 / 0.0184 / 0.0151 nats | < 0.10 | PASS |
| 0b negative anchor: F82's six surviving 235 B checkpoints | 1.3951 – 1.4420 (best-val steps 6,000 / 8,000 / 1,800 / 4,800 / 2,000 / 6,000) | ≥ 1.3170 | PASS |
| 0c reader reproduces `outputs/g28/collect.json` at ref_pos 243 | 0.009816 / 0.017826 / 0.014901 = stored, to the last digit | 1e-3 | PASS |

0b also dates F82's reads: its "12,000-step" cell was read at its best-validation checkpoint, step 8,000 — **10,800 complete bindings is the most exposure at which the record had ever read a single-separation 235 B model.**

#### 2. The frozen read `[verified]`

Held-out payload surprisal, nats (chance ln 4 = 1.386; take < 1.3170):

| step | complete 235 B bindings | passes over the corpus | seed 1337 | seed 1338 | seed 1339 | class |
|---|---|---|---|---|---|---|
| 6,000 (anchor) | 8,100 | 41 | 1.3959 | 1.4026 | 1.3951 | FAIL ×3 |
| 12,000 (anchor) | 16,200 | 82 | 1.3892 | 1.3946 | 1.3947 | FAIL ×3 |
| 25,000 | 33,750 | 171 | 1.8341 | 1.4832 | 1.6052 | FAIL ×3 |
| 50,000 | 67,499 | 343 | 4.4544 | 3.9760 | 4.4503 | FAIL ×3 |
| 75,000 | 101,249 | 514 | 5.0244 | 5.2454 | 5.0202 | FAIL ×3 |
| 100,000 | 134,998 | 685 | 5.5668 | 5.3568 | 6.0396 | FAIL ×3 |
| 150,000 | 202,497 | 1,028 | 5.3552 | 5.9543 | 6.4350 | FAIL ×3 |

- **Anchors hold 3/3** — and seed 1337's step-6,000 value is F82's stored checkpoint to four decimals (1.3959): validation draws no randomness, so the run replays F82's trajectory, as the pre-registration assumed.
- **No seed takes at any test step.** The exposure references are all cleared: 33,750 ≥ the 119 B cell that bound (32,989); 101,249 ≥ the scaffolded mix's total at its passing tier (97,209); 202,497 ≥ twice that.
- **Frozen verdict: SCAFFOLD-NEEDED (bounded).** Reported beside: best-val checkpoints (steps 10,000 / 5,000 / 10,000) read 1.3908 / 1.3948 / 1.3912; no take-then-fail.
- Predictions: **P1 hit** (anchors). **P2 missed** — the author gave EXPOSURE-SUFFICES 0.55. P3 not applicable (no take).

#### 3. Why it failed: the model memorised the corpus `[post-hoc]`

Added after seed 1337's first test checkpoint read ABOVE chance with a large spread (1.83 ± 1.20). `python tools/tp90_exposure_control.py --stage explore`: payload surprisal and top-1 among the four payload letters on 600 training and the 600 held-out documents, with the whole document in view and with its first 20 bytes — the tag at byte 8 — cut off.

| step | passes | TRAINING top-1, tag cut off (three seeds) | training nats, tag cut off | HELD-OUT top-1, whole document | held-out nats, tag cut off |
|---|---|---|---|---|---|
| 6,000 | 41 | 0.240 / 0.250 / 0.250 | 1.397 / 1.400 / 1.449 | 0.257 / 0.253 / 0.253 | 1.396 / 1.403 / 1.443 |
| 12,000 | 82 | 0.245 / 0.278 / 0.278 | 1.391 / 1.387 / 1.387 | 0.257 / 0.247 / 0.247 | 1.389 / 1.394 / 1.392 |
| 25,000 | 171 | **0.518 / 0.390 / 0.472** | 1.121 / 1.317 / 1.182 | 0.248 / 0.272 / 0.222 | 1.780 / 1.492 / 1.596 |
| 50,000 | 343 | **0.955 / 0.952 / 0.953** | 0.132 / 0.175 / 0.139 | 0.250 / 0.293 / 0.217 | 4.406 / 3.986 / 4.329 |
| 75,000 | 514 | 0.975 / 0.962 / 0.957 | 0.074 / 0.125 / 0.106 | 0.295 / 0.252 / 0.275 | 5.122 / 5.054 / 5.053 |
| 100,000 | 685 | 0.977 / 0.987 / 0.988 | 0.081 / 0.061 / 0.043 | 0.280 / 0.257 / 0.247 | 5.528 / 5.275 / 5.769 |
| 150,000 | 1,028 | **0.992 / 0.988 / 0.985** | 0.038 / 0.040 / 0.047 | 0.262 / 0.255 / 0.233 | 5.396 / 6.069 / 6.496 |

- Training payloads are predicted as well with the tag hidden as with it in view (150,000 steps, whole document: top-1 0.980 / 0.983 / 0.992). The model is not reading the tag; it is recognising the document from the bytes next to the payload.
- Held-out top-1 never leaves chance (0.22 – 0.30 over 21 cells; standard error 0.018 at n = 600). Held-out surprisal above chance is confident error: the memorised lookup fires on unseen filler strings.
- **The instrument's control takes**: on the three scaffolded backbones, which do bind, the same tag-cut view takes the held-out read from 0.0098 / 0.0184 / 0.0151 nats (top-1 1.000) to 1.4209 / 1.3932 / 1.3917 (top-1 0.253 / 0.257 / 0.253). Cutting the tag removes exactly what a binding model uses.
- **Whole stream**: training loss 1.49 → 0.179 / 0.188 / 0.184 nats/byte (the 8-letter filler strings are random, so this is the corpus itself being stored), held-out loss 1.493 at its best (steps 10,000 / 5,000 / 10,000) → 7.09 / 7.03 / 7.03 at the last check.
- **Onset**: no memorisation at 82 passes, visible at 171, complete by 343. F82's own cells (≤ 82 passes) sat in the last flat stretch before it — its "best-val loss plateaus" was that stretch.

#### 4. The mechanism `[probable]`

A document's payload byte is a prediction target at every one of the 256 window offsets that contain it, but the tag is among the inputs for only 21 of them — 8.2 %. For the other 91.8 % the rule cannot lower the loss; recognising the document can, because each of the 2,400 documents carries unique random filler right beside its payload. So on a finite corpus the cheaper solution to the payload byte is the lookup, and more steps buy more of it. The tag-visible fraction is 54 % at 119 B and 91 % at 23 B (137 and 233 of 256), which is the ordering F82's frontier and F100's scaffold follow. This is an account, not a measurement: nothing here varied the visible fraction with the corpus held fixed.

#### 5. What this does and does not license

- **Does:** F82's "235 B wall" is not a step-budget artefact. On that corpus, training longer cannot bind 235 B at this recipe: by the time the model has seen as many complete bindings as the cells that bound, it has seen every document 170 times and is storing them.
- **Does not:** that a short-separation scaffold is NEEDED. The frozen class says "SCAFFOLD-NEEDED (bounded)"; the bound that matters is not the 202k exposures in the rule's wording but the 598 KB corpus. Exposure delivered through NEW documents was never tested here.
- F100's measurement is untouched (the mix binds 235 B at 3/3 seeds at 38 passes over its corpus; F114 reproduced it). F100's sentence "the wall was corpus-induced (no scaffold)" and the closing synthesis's "Curriculum, not architecture, set F82's wall" remain `[probable]`: TP-90 removes "too few steps" as the alternative and leaves "finite-corpus memorisation under sparse tag visibility" standing beside "curriculum".

**Glass-castle (named to the owner while the run was in flight).** TP-90 was pre-registered as an exposure control. It was an epochs control: the arithmetic that exposed F82's collinearity (F116 Part B) also said that 150,000 steps on a 598 KB corpus is a thousand passes, and the pre-registration did not do that division. The author's P2 (0.55) missed for that reason. The frozen rule still classed the outcome correctly as FAIL — a rule on mean held-out surprisal does not mistake memorisation for binding — but the class NAME carried the hypothesis rather than the read. The corrected control is TP-91: the same recipe on a corpus ten times larger, with the memorisation read inside the frozen rule and a take counted only if hiding the tag destroys it.

**Why it matters**: three things a successor inherits. (i) A method rule: an exposure manipulation by "more steps" on a fixed corpus is an epochs manipulation — count passes beside any exposure number, and put a determinant-hidden read on TRAINING documents in the rule. (ii) A fact about this recipe: a 1.87 M-parameter model stores a 598 KB corpus of random strings to 0.18 nats/byte inside 150,000 steps, and memorisation of a target byte starts between 82 and 171 passes when its determinant is visible 8 % of the time. (iii) A sharper question than "curriculum or exposure": is it the finite corpus, the sparse visibility, or both.

**Status**: acted on — TP-91 (`config/tp91_frozen.json`, commit `3cac4f3`; Gate 0a–0d PASS; running detached at filing time). Verifier `python tools/verify_finding.py F117` SUPPORTS (10 checks; owner-local `outputs/tp90/`).

**Open question**: (1) TP-91's verdict. (2) A sparse-55 B arm (a 55 B binding inside a 247-byte document) would hold the distance short and the visible fraction low — the cell that separates DISTANCE from VISIBILITY; it needs a pad-after-payload generator flag and was not built. (3) Whether the 135 / 151 B single-separation cells F82 left partially bound (0.66 / 0.88 nats at 2,000 steps) finish binding or tip into memorisation with more steps — F110 / F114 read mechanisms off those checkpoints. (4) Seed 1338's training top-1 at 25,000 steps (0.390) sits just under the 0.40 bar TP-91 froze from seed 1337 alone; TP-91 reports the raw values beside the flag.

**Dated note — 2026-12-07 (before publication): two corrections from the closing synthesis (note of 2026-11-21, items 1 and
3).** (1) The reason given above for the step-6,000 replay, that validation draws no randomness, is wrong: each validation
pass advances the global random generator, from which the training loader draws each epoch's order, so a replay under a
changed validation schedule is exact only within the first loader epoch (about 37,000 steps on this corpus). The step-6,000
match stands as measured, since it falls inside that epoch. (2) Open question 2's padded sparse-55 B arm would not lower the
visible fraction: the tag is among the inputs for 256 − s of the 256 windows in which the payload is a target, which depends
on the separation alone (201 of 256 at 55 B). Padding lowers complete bindings per window, not visibility.
