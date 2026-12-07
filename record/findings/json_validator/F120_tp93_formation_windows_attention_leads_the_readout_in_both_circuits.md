### F120 — TP-93 (pre-registered; two exact replays, a checkpoint every 1,000 steps): both circuits form the same way. The carrier's ATTENTION rises first, the readout follows within 1,000 – 3,000 steps, and the link goes from chance to a bound read inside 3,000 steps — after 114,000 (relay) and 131,000 (direct head) steps at chance. Frozen classes: seed 1338 **INTERMEDIATE / ATTENTION-LEADS**, seed 1339 **ABRUPT / ATTENTION-LEADS**. The relay's reader made one failed attempt first (attention to 0.36 at step 109,000, back to 0.01 at 110,000). Both replays equal TP-91's checkpoints tensor for tensor, through 150,000 steps.

**Status tags**: `[verified]` = measured here under `config/tp93_frozen.json` (RULES_FROZEN, committed `c7b2616` before either replay started); `[reported-only]` = pre-declared as outside the classes; `[probable]` = interpretation.

**Context**: TP-93 (`task-packs/done/TP-93_formation_windows_dense_checkpoints.md`), owner-approved 2026-11-15 ("do the replays"); F118 open question 3, F119 open question 2. TP-91's command for seeds 1338 and 1339 — same corpus (sha256 frozen), seed and validation flags — with `--checkpoint-steps` = 6,000, 100,000 and every 1,000 steps across each window (seed 1338: 100,000 – 120,000, stopped at 120,000; seed 1339: 110,000 – 150,000). DETACHED, in turn (Task Scheduler task `tp93-train`): 53 and 63 minutes of GPU with CPU work running beside them. Reads at each of the 21 + 41 dense checkpoints: payload surprisal on F82's 600 held-out documents with the document whole (h) and with its first 20 bytes cut; the carrier's attention from the query, mean over 400 documents (m); the carrier's own knock-out (mode mean, at the query). Carriers are F119's: seed 1338 reader L2H1, m = its mass on slots 9, 14, 25, 29, 30, 46; seed 1339 direct head L0H4, m = its mass on the tag.

---

#### 1. The replay gate `[verified]`

| run | steps compared with TP-91's files | result |
|---|---|---|
| seed 1338 | 6,000; 100,000; 120,000 (TP-91's best-validation file) | EQUAL ×3 |
| seed 1339 | 6,000; 100,000; 110,000 (best-validation file); 150,000 | EQUAL ×4 |

`torch.equal` on every tensor of `model_state`. The step-6,000 comparison was made by the runner while each run was young. Separate GPU runs of this trainer on this machine are bit-identical for at least 150,000 steps, with a different step budget (120,000 against 150,000) and a different checkpoint list.

#### 2. Seed 1338 — the relay `[verified]`

| step | h, nats (chance 1.386) | h with the tag cut | m: L2H1 on its slots | knock-out of L2H1 `[reported-only]` |
|---|---|---|---|---|
| 100,000 – 104,000 | 1.387 – 1.395 | 1.388 – 1.396 | 0.008 – 0.021 | 0.000 |
| 105,000 | 1.3875 | 1.3880 | 0.046 | 0.000 |
| 106,000 | 1.3907 | 1.3907 | 0.084 | 0.000 |
| 107,000 | 1.3897 | 1.3895 | 0.126 | 0.000 |
| 108,000 | 1.3844 | 1.3875 | 0.305 | 0.000 |
| 109,000 | 1.4074 | 1.3886 | 0.356 | +0.002 |
| 110,000 | 1.3883 | 1.3886 | **0.015** | 0.000 |
| 111,000 | 1.3873 | 1.3873 | 0.115 | 0.000 |
| 112,000 | 1.3872 | 1.3876 | 0.238 | 0.000 |
| 113,000 | 1.3883 | 1.3887 | 0.324 | 0.000 |
| 114,000 | 1.3824 | 1.3920 | 0.765 | +0.010 |
| 115,000 | **1.0416** | 1.3884 | 0.995 | +0.423 |
| 116,000 | 0.4078 | 1.3879 | 1.000 | +1.425 |
| 117,000 | **0.0499** | 1.3865 | 0.998 | +1.628 |
| 118,000 | 0.0157 | 1.3896 | 1.000 | +2.451 |
| 119,000 | 0.1762 | 1.3949 | 0.998 | +1.380 |
| 120,000 | 0.0113 | 1.3878 | 0.989 | +2.427 |

- T_fail 114,000; T_take 115,000; the first bound read is at 117,000, but 119,000 reads 0.176, so the first step from which every later one is bound is 120,000 — the window's last. **Width 6,000 → INTERMEDIATE** by the frozen rule. (From the last chance read to the first bound read is 3,000 steps.)
- m stays ≥ 0.15 from 112,000: **lead 3,000 steps → ATTENTION-LEADS.**
- **A failed attempt.** The reader's attention climbed from 0.02 to 0.36 over steps 104,000 – 109,000 and was back at 0.015 at 110,000. During it the payload never left chance; at 109,000 it read 0.019 nats WORSE with the tag in view than with it cut. The second climb (111,000 – 114,000) is the one the readout followed.

#### 3. Seed 1339 — the direct head `[verified]`

| step | h, nats | h with the tag cut | m: L0H4 on the tag | knock-out of L0H4 `[reported-only]` |
|---|---|---|---|---|
| 110,000 – 117,000 | 1.387 – 1.389 | 1.387 – 1.389 | 0.001 – 0.008 | 0.000 |
| 118,000 | 1.3869 | 1.3869 | 0.117 | 0.000 |
| 119,000 – 122,000 | 1.388 – 1.389 | 1.388 – 1.389 | 0.022 – 0.063 | 0.000 |
| 123,000 | 1.3868 | 1.3869 | 0.140 | 0.000 |
| 124,000 – 126,000 | 1.388 – 1.391 | 1.388 – 1.392 | 0.060 – 0.072 | 0.000 |
| 127,000 | 1.3872 | 1.3886 | 0.127 | +0.001 |
| 128,000 | 1.3867 | 1.3876 | 0.112 | +0.001 |
| 129,000 | 1.3846 | 1.3869 | 0.214 | +0.002 |
| 130,000 | 1.3368 | 1.3911 | 0.481 | +0.059 |
| 131,000 | 1.3413 | 1.3880 | 0.405 | +0.037 |
| 132,000 | **0.8777** | 1.4332 | 0.514 | +0.639 |
| 133,000 | 0.1649 | 1.3886 | 0.691 | +2.274 |
| 134,000 | **0.0318** | 1.3928 | 0.794 | +1.912 |
| 135,000 – 150,000 | 0.003 – 0.016 | 1.386 – 1.391 | 0.817 – 0.953 | +2.10 – +3.69 |

- T_fail 131,000; T_take 132,000; T_bound 134,000 and every later checkpoint is bound: **width 3,000 → ABRUPT.**
- m stays ≥ 0.15 from 129,000: **lead 3,000 steps → ATTENTION-LEADS.** By first visible movement the lead is shorter: at 130,000 the readout is already 0.054 nats under its tag-cut value, one checkpoint after the attention crossed the bar.
- Before the lasting rise the head's attention to the tag flickers — 0.117 at 118,000, 0.140 at 123,000 — and falls back each time, as F119's coarse trace had shown at 18,000 – 25,000 and 100,000.

#### 4. Classes, predictions, and the reported-only reads

| run | circuit | replay | transition | order |
|---|---|---|---|---|
| seed 1338 | relay | exact | INTERMEDIATE (width 6,000; first bound read after 3,000) | ATTENTION-LEADS (3,000) |
| seed 1339 | direct head | exact | ABRUPT (width 3,000) | ATTENTION-LEADS (3,000) |

- **P1 hit** (both replays exact; 0.8). **P2 missed** (both ABRUPT; 0.55): the relay run is INTERMEDIATE by the lasting-bound clause. **P3**: seed 1339 ATTENTION-LEADS hit (0.45); seed 1338 TOGETHER missed (0.5). **P4 hit in the plain sense**: the carrier's knock-out is ≤ 0.06 nats at every step before the first take and +0.42 / +0.64 at it; the frozen NECESSARY reading is not defined there, because the link's own strength B is still below the eligibility bar.
- **Attention before function** `[reported-only]`: while the carrier's attention is already at 0.2 – 0.8 (steps 112,000 – 114,000; 129,000 – 131,000) knocking the carrier out costs 0.00 – 0.06 nats. The head is looking at the right place before anything downstream uses what it reads.
- **No memorisation** `[reported-only]`: training top-1 with the tag cut off is 0.22 – 0.29 at all 62 checkpoints (flag at 0.40). No relapse to a non-take after the first take in either run.

#### 5. What this does and does not license

- **Does:** formation is a short event at the end of a long plateau in both circuits — from the last chance read to the first bound read is 3,000 steps, 2 – 3 % of the 114,000 / 131,000 steps before it.
- **Does:** there is a short-horizon precursor. In the few thousand steps before the readout moves, the carrier's attention is above anything it showed in the previous 100,000 steps (F119's largest pre-formation value was 0.07). F119's "no precursor at coarse spacing" and this are consistent: the precursor lives inside a few thousand steps.
- **Does:** an attention rise is not a commitment. The relay's reader rose to 0.36 and fell back; the direct head flickered to 0.12 – 0.14 twice. Only a rise that continues past about 0.5 was followed by the readout, in these two runs.
- **Does not:** say why one attempt takes and another does not. Nothing here read the first hop of the relay, the value the head writes, or the layers after it.
- **Does not:** generalise beyond one run per circuit, or below 1,000-step resolution. The "3,000-step lead" is a property of the frozen thresholds (a take is 5 % under chance; the bar is 0.15); by first visible movement the lead is 1,000 – 2,000 steps.
- **Does not:** settle INTERMEDIATE against ABRUPT for the relay. The class turns on one read (0.176 at 119,000) and on the window ending at 120,000; TP-91's step-150,000 read of the same run is 0.005.

**Why it matters**: (i) It is the project's one direct look at formation, and it says the plateau is not a slow accumulation that the loss hides: attention to the right place appears within thousands of steps of the readout, after a hundred thousand steps without it, and can fail and retry. (ii) A method fact a successor can lean on: this trainer replays bit for bit over 150,000 GPU steps, so any window of any saved run can be re-entered at whatever spacing is wanted, for the cost of training up to it. (iii) It names the next read precisely: steps 104,000 – 115,000 of seed 1338 contain a failed attempt and a successful one of the same head, 5,000 steps apart, on disk at 1,000-step spacing.

**Status**: noted — closes F118 open question 3 and F119 open question 2. Verifier `python tools/verify_finding.py F120` (owner-local `outputs/tp93/`). The 62 dense checkpoints were copied to the successor workspace (`Model-Training/artifacts/`, sha256 manifest).

**Open question**: (1) What differs between the failed attempt (104,000 – 109,000) and the one that took (111,000 – 115,000) in seed 1338: the first hop's stamping of the slots, the value the reader writes, or what later layers do with it — CPU reads on checkpoints already saved. (2) The same windows at 100-step spacing (a further replay; about 35 and 40 minutes of GPU to reach them). (3) Whether the readout's dip at 119,000 in seed 1338 recurs between 120,000 and 150,000. (4) Other seeds: is "attention first, readout within a few thousand steps" the rule, and does the never-bound seed 1337 show aborted attempts of its own.

**Dated note — 2026-12-07 (before publication): how to read the headline.** "The same way" refers to the order, attention
first, and to the step from chance to bound inside 3,000 steps, in both runs; the frozen transition classes differ (seed 1338
INTERMEDIATE, seed 1339 ABRUPT), and each circuit is one run. The replay of seed 1338 ran to 120,000 steps and that of seed
1339 to 150,000, so the tensor-for-tensor match reaches 150,000 steps for seed 1339 only. The comparison with "the previous
100,000 steps" is against the saved checkpoints F119 traced, not a dense series.
