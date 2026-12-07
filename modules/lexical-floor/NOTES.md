# Lexical floor: notes

More than `README.md` holds, under these headings: What was measured; From Python; A scikit-learn model against the floor; What it does; Install and test; What the quick start prints; Good to know; What is in the folder; Where this comes from; Tests, as run on 2026-12-06. `README.md` has what the tool is, how to install and use it, and how to read what it prints.

## What was measured

The rules this version runs by were chosen on 2026-12-01 by a battery of checks that was frozen before it ran: made-up sets with known answers, `200` of each kind, and the public benchmark. The part of it that decided each rule was then run again through the installed command and gave the same counts. Those are in `lexical_floor/calibration.json`, which names the build they were measured on, an earlier build of this version and not this folder's zip, and `lexical-floor --self-check` prints them, then makes the first twenty sets of three of the kinds again and reads them with the install at hand. When every set reads the same, that shows the install computes on those sets what the measured build computed; twenty sets do not measure a rate again. Where it was timed, on one machine that other work was using, it took about `3` minutes on Linux and up to `19` on Windows. The counts below are the battery's, read on the code the battery ran, except the last item's, which are from runs of this version on the benchmark. The battery's code and the rest of its sets are not in this folder; one test here holds the package equal to that code on four small sets.

- The penalty is chosen for each fold on three inner folds of its training rows. Beside a scikit-learn logistic over the same n-grams, its penalty tuned on three inner grouped folds over a wider grid, the floor's mean over the sets was within `0.0007` on seven kinds of made-up set of `600` to `3,000` rows, and `0.0015` higher on the public benchmark. The fixed penalty of earlier versions read `0.015` to `0.052` lower than that reference on the made-up sets and `0.0055` lower on the benchmark; on draws of `1,500` and of `3,000` benchmark rows it read `0.005` and `0.008` higher than the reference, where the chosen penalty read `0.002` and `0.001` higher. A scikit-learn bag that reads text its own way (no cut at `512` bytes, runs of whitespace collapsed) read `0.012` and `0.019` higher than the floor on draws of `3,000` and of `1,500` benchmark rows: the floor is tuned in its penalty, not in how it reads text.
- The headline is the mean of the AUROCs inside each fold. On made-up text that holds nothing its average was within `0.0031` of one half in six kinds of set. The pooled value, all folds ranked together, was the headline of earlier versions; read at this version's chosen penalty it averaged `0.023` to `0.253` below one half on the same sets. It is printed only with `--l2 1e-4`, as the research record's metric.
- The interval is a t interval over the folds, widened for the training rows the fits share. With nothing to learn it left one half out in `6` to `13` of `200` sets, where ten would be `5 %`; where the text held signal it covered the average headline of its kind of set in `190` to `196` of `200`.
- `--compare` names a winner when a t test on the per-fold differences gives p under `0.05`. With no true difference it named one in at most `17` of `200` sets across eighteen cells (fourteen kinds of set, four of them read with two models), and in at most `8` in seventeen of those cells. It is slow to name a small real edge: an edge of `0.03` was named in `12` to `22` of `200` sets of `600` and of `1,500` rows, and a model that sees what no text shows, leading by `0.11` to `0.13`, in `121` to `186` of `200`. A tuned scikit-learn bag of the floor's own n-grams was named over the floor in at most `2` of `200`. The reading version `0.3.1` took its verdict from, paired redraws of whole groups on the pooled AUROC, named a winner in `26` to `102` of `200` sets with no true difference when it was taken at the penalty this version chooses.
- The note on leaks prints when the model is named and its lead inside groups is under half its lead on the fold mean. When no group holds both labels that lead cannot be read, and a note says so in its place. For a model made to leak the label rate of the row's own group it printed on at least `117` of `120` wins, and for honest models on at most `1` win in each of eight pairings of a model with a kind of set (`1` of `121`, `1` of `127`, and none in the other six). Those honest models led through a cause of the row: one read the row's two causes of failure themselves, with noise added, and the other added the cause that no text shows to a floor fitted on a second text of the row. It cannot tell a leak from a model that reads a real property of the group: for such a model it printed on `22` of `29` wins and on `62` of `67`. Nor can it tell a leak from an error of the floor's own that is the same for every row of a group, and no model of the battery was built to lead through one. Text that names the group can give the floor such an error, and then a model with no leak in it can draw the note: the scikit-learn example below is a measured case. The leak was a strong one. A leak that leaves the row itself out of its group's rate won at most `3` of `50` sets at any strength tried, so the note was not read on it.
- The gap is the control, the mean of three shuffles of the group ids, minus the grouped fold mean. With nothing to memorise its average over `200` sets was within `0.0022` of zero in six kinds of set. With memory of groups made in, it averaged `0.031` and `0.032`, where the tuned scikit-learn reference gave `0.033` and `0.032` as its score on a random five-fold split of the rows minus its grouped score.
- `--top-ngrams` marks, when `--l2` gives both splits one penalty, the n-grams that move held-out scores under the control and less than half as much under the grouped folds. Earlier versions called them group memory, and the battery did not bear the name out: on text with nothing to learn, `640` rows, the list still held entries in `167` and in `198` of `200` sets at the loosest setting tried, and with memory of groups made in it listed an n-gram that only an affected group's rows hold in `61` and in `120` of `200`. The battery read the list with a penalty chosen for each split. The tool no longer marks there, since the two splits can choose different penalties and a weaker one gives larger effects overall; at one fixed penalty the list was not measured. The list is kept without the name.
- Choosing the penalty costs time: nineteen fits a fold where a fixed penalty needs one, and the control is three shuffles. On the benchmark's `39,145` rows a default run took about `27` minutes on the build box, where `--l2 1e-4 --control-shuffles 1`, the setting of earlier versions, took about `56` seconds. In that default run the control chose the weakest penalty of the grid in all `15` of its folds, and `10` of those `15` fits used every iteration or evaluation allowed, which the command reports in a warning (`--max-iter` raises the limit). Neither moved the control in a check on the same rows with one shuffle: at that penalty it read `0.8955` with `100` iterations allowed and with `400`, and at three weaker penalties it read lower, `0.8924`, `0.8861` and `0.8799`. The battery ran no control on real text; this benchmark is the one real set it was read on.

## From Python

    from lexical_floor import lexical_floor, compare

    result = lexical_floor(texts, labels, groups)    # three lists
    result["fold_mean_auroc"]                        # the grouped score
    result["fold_mean_interval_95"]                  # its interval
    result["permuted_control_auroc"]                 # groups ignored
    result["control_gap"]                            # the difference
    result["folds"]                                  # each row's fold
    report = compare(my_scores, labels, groups, result)
    report["verdict"], report["difference"]          # model minus floor

`my_scores` are your model's held-out scores, one per row, each made by a model trained without that row's fold.

## A scikit-learn model against the floor

Any model can be set beside the floor, as long as each of its scores comes from a fit that did not see that row's fold. With scikit-learn, which the tool does not need and does not install, on the floor's own folds:

    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from lexical_floor import lexical_floor, compare, compare_lines

    result = lexical_floor(texts, labels, groups)        # three lists
    fold, y = np.array(result["folds"]), np.array(labels)
    scores = np.zeros(len(y))
    for k in np.unique(fold):
        held = fold == k
        model = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000))
        model.fit([t for t, h in zip(texts, held) if not h], y[~held])
        scores[held] = model.decision_function([t for t, h in zip(texts, held) if h])
    print("\n".join(compare_lines(compare(scores, labels, groups, result, name="word bag"))))

The vocabulary and the weights are fitted inside the loop, on the training folds only. Anything fitted on all rows before it (a vocabulary, a scaler, a setting chosen by the score) puts the held-out folds into the scores, and the comparison cannot see that. A model fitted this way can still draw the note on the lead inside groups. On the quick start's rows, where every text names its project, this example reads `0.64` for the word bag against the floor's `0.59`, the verdict names the word bag, and the note prints with no leak in the model: inside groups the word bag leads by `0.02`, under half of its lead on the fold mean. With the project's name cut out of every text the floor reads `0.63` and the word bag `0.63`, and no winner is named. Inside groups the floor reads `0.65` either way, so what the name costs it lies between projects. The reading that fits: the floor weighs the n-grams of the training projects' names, which say nothing true about a project it has not seen and still move all of that project's rows together, while the word bag drops a name it was not fitted on. So when the note prints for a model you know was held out, look at whether the texts name their group. (Measured on 2026-12-02 with scikit-learn `1.8.0` and `1.9.1`, the same to four decimals.)

## What it does

In the research record this baseline was hard to beat: telling which of its author's Claude Code tool calls would return an error, a character bag of each call's own line reached an AUROC of `0.805`, above frozen language models read through a trained head (`0.774` to `0.782`) and above small language models trained on the same logs. No model was fine tuned on the label. Those are the record's numbers, read its way: the bag at one fixed penalty, and all folds ranked together. The tool fits a logistic on hashed character n-grams of each row's own text, holds whole groups out, chooses each fold's penalty on inner folds of its training rows, and prints the mean of the per-fold AUROCs with an interval over the folds. Given your own model's held-out scores it prints the difference of the fold means with its interval, a line that compares only rows of one group, and a verdict. With `--l2 1e-4`, the record's penalty, the report also carries the record's metric: on the public CodeTraceBench step labels, after three steps that download and render the data, that line reads `0.7744`; the research record's `0.7743` came from torch's fit of the same model, which `--backend torch` runs.

## Install and test

From this folder:

    python -m pip install ".[test]"
    python -m pytest
    python quickstart.py

The first line installs the package `lexical_floor` with what it needs and pytest, and puts the command `lexical-floor` on the path. To install without unpacking, give pip the zip itself: `python -m pip install lexical-floor.zip`. The package itself need not be installed to try it: from inside this folder `python quickstart.py` and `python -m pytest` run on the files as they are, once pytest and the packages below are present. Needs `python>=3.11` and `numpy>=1.23.2`, the oldest numpy with a wheel for Python 3.11 (the folder's tests pass on it, with warnings as errors). The benchmark steps also need pandas with pyarrow, zstandard and huggingface_hub, which `python -m pip install ".[benchmark]"` adds. torch is optional: `--backend torch` runs the fit the record's numbers came from, and `python -m pip install ".[torch]"` adds it.

## What the quick start prints

    Made-up rows: 40 agent sessions of 16 tool calls, each session in a project folder of its own.
      the floor, every session held out whole:   AUROC 0.592
      the same fit with the sessions ignored:     AUROC 0.782
      gap +0.191: memory of each project's own failure rate, which a new project cannot use

    rows 640, positives 274, groups 40
    char 3-4 grams of the first 512 bytes, 5 folds with every group whole
    penalty                     chosen for each fold on 3 inner folds: m = 30, 30, 30, 1, 3 (l2 = m / training rows)
    grouped AUROC (fold mean)   0.5920   95% interval 0.459 to 0.725 (t over the folds, widened for shared training rows)
    per fold                    0.516, 0.561, 0.670, 0.547, 0.667
    permuted control AUROC      0.782   lowest 0.777, highest 0.790 of 3 shuffles (the same fit on folds with the group ids shuffled across rows, so a group's rows sit on both sides of a split)
    gap                         +0.191   a split that ignores groups would report 0.191 higher
    A control far above the grouped score means the bag can memorise groups. The grouped score is the floor.

    Two made-up model columns, both fixed rules with no training. The first sees a cause of failure
    that no text shows (a flaky disk):
    compare: model against the floor, same rows, same folds
      fair only if every model score is a held-out prediction from a model trained without that row's fold, on these folds (--folds-out writes them)
                                 model    floor   model - floor   95% interval (t over the folds)
    fold mean AUROC             0.7256   0.5920   +0.1337         +0.0169 to +0.2505
    per fold (model/floor)      0.748/0.516, 0.699/0.561, 0.745/0.670, 0.685/0.547, 0.751/0.667
    within-group AUROC          0.8095   0.6542   +0.1553         (pairs from one group only: blind to anything constant within a group)
    both combined               0.6886   0.5920   +0.0966         +0.0526 to +0.1406
                                (each score ranked within its fold, the two ranks averaged, nothing fitted)
    verdict: the model beats the floor on these rows (a t test on the differences of the 5 folds, p = 0.034)
    note: the model beat this bag of n-grams on these rows. That does not show it reads anything beyond the text.
      measured on made-up sets, 200 of each kind, at the default settings (5 folds, a penalty chosen for each fold, p under 0.05; lexical-floor --self-check prints the counts): with no true difference this verdict named a winner in at most 17 of 200 sets; it named a true edge of 0.03 in 12 to 22 of 200 sets of 600 and 1,500 rows

    The second is made up to leak: its score is the share of failed calls in the row's own session,
    that row's own outcome included:
    compare: leaky_model against the floor, same rows, same folds
      fair only if every model score is a held-out prediction from a model trained without that row's fold, on these folds (--folds-out writes them)
                                leaky_model         floor   leaky_model - floor   95% interval (t over the folds)
    fold mean AUROC                  0.7751        0.5920   +0.1831               +0.0225 to +0.3437
    per fold (leaky_model/floor) 0.733/0.516, 0.687/0.561, 0.760/0.670, 0.859/0.547, 0.837/0.667
    within-group AUROC               0.5440        0.6542   -0.1102               (pairs from one group only: blind to anything constant within a group)
    both combined                    0.7607        0.5920   +0.1687               +0.0798 to +0.2576
                                (each score ranked within its fold, the two ranks averaged, nothing fitted)
    verdict: leaky_model beats the floor on these rows (a t test on the differences of the 5 folds, p = 0.034)
    note: leaky_model beat this bag of n-grams on these rows. That does not show it reads anything beyond the text.
    note: inside groups leaky_model leads by -0.1102 (0.5440 against the floor's 0.6542), under half its lead on the fold mean (+0.1831). Most of the lead rests on something constant within a group: the test groups' labels reaching leaky_model, a real property of the group, or an error in the floor's scores that is the same for every row of a group (text that names the group can cause one). The scores cannot tell which.
      measured on made-up sets, 200 of each kind, at the default settings (5 folds, a penalty chosen for each fold, p under 0.05; lexical-floor --self-check prints the counts): with no true difference this verdict named a winner in at most 17 of 200 sets; it named a true edge of 0.03 in 12 to 22 of 200 sets of 600 and 1,500 rows

    top n-grams: how far each moves held-out scores apart (mean of its term on held-out positives minus on negatives, in logits), read from the fold fits; · is a space
                                                  grouped   control
      grouped folds, toward label 1
        "·mi" (+14 more)                           0.0042    0.0112
        "cd·m" (+1 more)                           0.0035    0.0086
        "ing"                                      0.0034    0.0084
      grouped folds, toward label 0
        "·sr" (+7 more)                            0.0014    0.0056
        "s·&" (+1 more)                            0.0010    0.0027
        "cd·k" (+1 more)                           0.0009    0.0020
      +N more: other n-grams in the same hashed column, or that always occur with this one

    The same command on CodeTraceBench's public step labels (a 0.15 GB download,
    about 0.4 GB on disk once rendered):
      python -m lexical_floor.ctb_download
      python -m lexical_floor.ctb_adapter --render-all
      python -m lexical_floor.ctb_rows
      python -m lexical_floor data/codetracebench/lexical_rows.jsonl --l2 1e-4
    prints, in its line on the pooled AUROC, 0.7744 (95% interval 0.740 to 0.806) with the default
    numpy fit: the research record's metric at the record's fixed penalty. Its unrounded value,
    0.774352, sits so close to the rounding point that another machine may print 0.7743. The
    record's 0.7743 came from torch's fit of the same model: add --backend torch to print it (that
    needs torch). Without --l2 the penalty of each fold is chosen on inner folds, which takes
    many times longer on rows this many, and the report has no pooled line. The data goes to
    data/codetracebench under the folder you run the commands in (the three data steps take
    --data-dir). Stop if a step ends with an error: python -m lexical_floor.ctb_rows writes
    nothing when the data differs from the record's.

As printed on the build box on 2026-12-06. The last digits may differ on another machine.

## Good to know

- The penalty. The loss is a mean over rows, so an `l2` is as strong as scikit-learn's `C = 1 / (l2 x training rows)`. Without `--l2` each fold's penalty is `m / training rows`, with `m` chosen from `0.1`, `0.3`, `1`, `3`, `10` and `30` by the mean AUROC over three inner folds of the fold's training rows; the inner folds keep groups whole, and the control's ignore them as the control does. An exact tie goes to the stronger penalty. A fold with an inner fold that lacks a label makes no choice and uses `m = 1`, and a note says so. The report prints the `m` of every fold. In the battery the choice fell on the strongest value in `43 %` to `72 %` of folds on the seven made-up kinds of set that hold signal, and on the weakest in `37 %` and `21 %` of folds on draws of `1,500` and `3,000` benchmark rows, where a reference with a wider grid read no higher. `--l2 VALUE` fixes the penalty for every fold; the research record fixed it at `1e-4`. On the benchmark's `39,145` rows the default run prints a fold mean of `0.7906` (interval `0.745` to `0.836`), a control of `0.898` and a gap of `+0.108`, with `m` chosen as `1`, `1`, `0.3`, `1`, `1` in the five folds; at `--l2 1e-4` the fold mean reads `0.7836`.
- Folds depend on the groups and their sizes, not on row order: adding or dropping rows changes group sizes and can move groups between folds; reordering rows moves only the permuted control and the last digits of the scores. The control is the mean of three shuffles of the group ids (`--control-shuffles`), printed with the lowest and the highest of them. A subset of the rows that is run alone is folded again: its rows need not keep the folds they had in the full set, and the tool has no option that takes folds.
- The permuted control is not a second score. When it reads well above the grouped score, the bag is memorising something shared within groups. On the benchmark nearly all of that is text shared by the steps of one trajectory: with whole trajectories held out instead of whole tasks the floor reads `0.7779`, against `0.7743` by task and `0.8520` for the control (all three are the record's pooled metric at its fixed penalty, with torch's fit). Report the grouped score.
- Why the fold mean. Earlier versions printed the pooled AUROC as their headline, all folds ranked together, as the record did. That assumes the folds score on one scale; when their score levels differ it can read low, even below every per fold value. Forman and Scholz describe this in "Apples-to-apples in cross-validation studies" (their AUC merge against AUC avg), and Parker, Günter and Bedo in "Stratification bias in low signal microarray studies". The mean of the per fold values does not depend on that scale. The pooled value is still printed with `--l2 1e-4`, as the record's metric: on the benchmark `0.7744`, beside a fold mean of `0.7836`.
- The interval is a t interval over the per fold values with Nadeau and Bengio's correction for folds that share training rows: the variance of the values is multiplied by `1/k + 1/(k - 1)` for `k` folds and read on `k - 1` degrees of freedom. On five folds it is wide, and it can run past zero or one; the printed line cuts it there. It needs two folds that hold both labels. Earlier versions redrew whole groups of held-out scores with the fits as they stood, which leaves out how much the fits themselves would move: in the battery such an interval, on the fold mean, left one half out in `13` to `33` of `200` sets with nothing to learn and covered in `176` to `184` of `200` where there was signal. The interval `--compare` prints is the same t reading of the per fold differences; it can run past minus one or plus one, and the printed line cuts it there, while the result keeps it as computed.
- Every fold needs both labels among its training rows. When the positives sit in a few groups a fold can train on one label only, and the command then stops with an error that names the fold. Use fewer folds, or rows from more groups. A held-out fold that lacks a label has no AUROC of its own: it prints `n/a` and is left out of the fold mean and of its interval. When the folds that are left all read the same value they show no spread to make an interval from, and none is given; `--compare` likewise makes no test when the per fold differences are all one value, and the pooled value of `--l2 1e-4` gets no interval when every redraw of whole groups reads the same value. The command warns when a fold holds fewer than two rows of a label, when a label has fewer than ten rows in all, and when the largest fold holds more than twice the rows of the smallest. The permuted control's folds need both labels too; when one lacks a label the control is reported as not computed, with the reason, and the grouped results stand.
- With fewer than ten rows of a label, where the command warns, do not trust the fold mean's interval. It was counted on one made-up set of `684` rows whose text tells nothing of the label, with the positive rows drawn again `400` times at `--l2 1e-4`: an interval that held its `95 %` would leave one half out in about `20` of the draws. It left it out in `124` with two positive rows (`33` more draws gave no interval), `63` with three, `38` with four, `42` with five, `40` with seven and `29` with nine. With ten positive rows it left it out in `27`, with twenty in `34` and with fifty in `18`; at ten and at twenty, spread evenly over the folds, no warning printed. The pooled value's interval, which `--l2 1e-4` prints beside it, left one half out more often on the same draws: in `205` with three positive rows, `87` with nine, `73` with ten, `85` with twenty and `70` with fifty.
- On your own Claude Code logs: the agent log parser module's `agent-logs --claude-root ~/.claude --out my_labels` writes rows that carry each call's own line as `call_text`, and `lexical-floor my_labels/tool_call_errors.jsonl --text call_text --group group_id` gives the floor over it: the same text and cut as the record's floor on its author's logs (add `--l2 1e-4` for its penalty). `--sources main --only-sessions-with-error` on the first command gives the record's full row set, main-session rows of sessions with a failed call, where the record's floor read `0.804` (its pooled metric at its fixed penalty, the line `--l2 1e-4` adds). The `0.805` the record cites was read on a subsample of it, nearly every failed call with up to ten successful calls from its session, with permission denials left out. With both modules installed, `agent-logs --floor` runs the floor itself and prints it beside what the tool's name alone predicts. Point the floor at `call_text`, not `prefix_tail`: the floor reads a text's first bytes, and `prefix_tail` ends with the call.
- The floor reads only each row's own text, cut to its first bytes (`--cap-bytes`, `512` unless set). Texts that are the same up to the cut are one text to the floor, whatever follows. Where every row opens with the same bytes up to the cut, and those bytes hold an n-gram, the fold mean reads `0.5000` with no interval, no warning speaks of the cut, and nothing counts how many texts the cut shortened; a cut past the shared bytes reads what follows. If the label could depend on what came before, measure a context floor too; on the benchmark the record's context floors read lower than this one.
- Cost: the benchmark downloads 0.15 GB in about a thousand files and takes about 0.4 GB on disk once rendered. Time grows with the rows and the folds. Its floor step, about forty thousand rows, took about `27` minutes on the build box with the penalty chosen and three shuffles of the control, and about `56` seconds with `--l2 1e-4 --control-shuffles 1`. `--no-control` leaves the control out, which is three quarters of the fits, and `--l2` skips the choice of the penalty. The numpy fit works only on the columns that occur in its rows, which is what makes a small set quick. While it runs the floor keeps the hashed counts of the texts (numbers, no text) in files in the system's temporary folder, and removes them when it ends, also when it is refused, or stopped by an error or an interrupt; a process that is killed leaves them there, and so can an interrupt that arrives while the floor is already stopping or is removing them.
- The three CodeTraceBench steps share one data folder, data/codetracebench under the folder you run them in, unless each is given the same `--data-dir`. `lexical_floor/ctb_rows.py` compares the rows and texts with the record's before writing; when they differ (a changed dataset, a partial download) it writes nothing and removes earlier copies, so a pasted sequence stops at the floor step. `lexical_floor/ctb_download.py` reads the data set at the commit the record read, tries a file again only after a network error, and stops if the manifest is not the record's.
- The numpy fit is torch's L-BFGS ported step for step. Given the same loss and gradient it takes the same steps (tested), but its arithmetic rounds differently, so on the benchmark, at the record's penalty, on the build box (Windows) it stopped one or two iterations from torch's in `4` of the `10` fits, and the held-out logits differed by at most `0.0027`; on Linux, where torch's own fit ends differently, in `7` of the `10`, by up to five iterations and `0.0076`. It gives the same scores whatever the number of threads. On the benchmark the two fits' pooled values read `0.774352` and `0.774340`, which print as `0.7744` and `0.7743`: the difference is in the fifth decimal and happens to straddle a rounding point. With `--backend torch` the number of CPU threads changes the last digits of a fit, and so does the platform: on Linux (torch `2.15` CPU) the benchmark gave the record's pooled score, interval and per fold values, and a permuted control of `0.8521` where the record has `0.8520`. The numpy fit gave the same six decimals on that Linux machine as on Windows. That backend runs on at most eight threads, as the record did, and then restores the caller's setting.
- `lexical_floor.logistic.fit_logistic_dense` is a fixed step fit. On correlated features with a thousand columns or more it stops short of the optimum, which reads as features that hold less than they do; use `fit_logistic_lbfgs`, of the same module, there, and choose its penalty inside the training folds.
- `lexical_floor.metrics.auroc` builds a matrix of every positive against every negative. On a large set use `auroc_rank`, which returns the same value.
- Fit the document frequencies on the training rows of each fold, as `lexical_floor` does. Fitting them on all rows leaks the held out fold into the features.
- To test a model against the floor, its scores must be held-out predictions, each made by a model trained without that row's fold, on the floor's own folds: `lexical-floor rows.jsonl --folds-out folds.jsonl --folds-only` writes the folds without fitting, and the same `--folds` and `--fold-seed` give the same folds again. The verdict cannot tell a model that leaks from one that reads more. The within-group line compares only rows of one group, so what is constant within a group cannot help there; a model that saw the test rows themselves still gains there, so neither line proves the scores were held out. The battery's counts for the note are in the list under "What was measured", above.
- `--top-ngrams` lists held-out effects, not weights: how far an n-gram's term moves the held-out positives from the held-out negatives, in logits. With `--l2`, which gives both splits one penalty, the list marked control only holds what moves scores under the control and less than half as much under the grouped folds; without it each split chooses its own penalty, the two columns are not on one scale, and no entry is marked. Without it the folds of one split can choose different penalties too (the quick start's five folds chose three), and each held-out row's term comes from its own fold's fit, so one entry's effect then averages terms from fits of different strength. The list has no floor on size, and in the battery, which read it with a penalty chosen for each split, it was not a reliable sign of group memory (the list under "What was measured", above, has the counts). Read it only beside a large gap, and weigh an entry's effect against the largest ones printed above it. The features are hashed, so one line can stand for several n-grams, and the line says how many.
- Some tests need more than numpy: those of torch's fit, of the torch-only dense fits and of the numpy port checked against torch need torch, those of the benchmark steps need the benchmark extra, and one that sets the t distribution beside scipy's needs scipy; without them they are skipped.
- The command stops and says so when no training row of some fold gives an n-gram: every text empty, for one, or shorter than the n-gram, or cut too short by `--cap-bytes`. Until 2026-11-30 it printed a number: on one made-up set with every text empty, a headline of `0.3858` with an interval of `0.277` to `0.509`, while every per fold value read `0.500`. Otherwise rows that give no n-gram are counted in a note, and each of them scores its fold's level alone: on the benchmark `1,155` of the `39,145` rows are such rows.
- Checks added on 2026-11-30. `compare` refuses labels, or a grouping of the rows, that differ in any row from the ones the floor was fitted on: the result carries a digest of each (until then labels with as many positives were taken). A group that is None or NaN is refused, from Python and in a rows file; from Python, NaNs that were separate objects used to make each such row a group of its own. A fold's fit that uses every iteration or evaluation it is allowed, and so may not have converged, is counted in the result and in a warning (the inner fits that choose a penalty are not counted); none of the ten fits of the benchmark run at the record's penalty with one shuffle does. With fewer than `100` redraws the pooled value gets no interval (`--bootstrap-draws 1` used to print one of zero width). On the command line a group that is not a string is read as its JSON text, an object with its keys sorted, and a text and a value that read alike, such as `"1"` and `1`, are refused, where they used to become one group. One number written two ways, such as `7` and `7.0`, is refused as well (added on 2026-12-02), where it became two groups. A score in the `--compare` field that is too large for a float is refused in one line.
- `--compare` reads five numbers for each score, the AUROCs inside the folds, so it names a model only when its lead is steady from fold to fold. One of this folder's tests holds a case that shows how slow that is: on `160` made-up rows a model that ranks every fold perfectly leads a floor near `0.95` and is not named. Read the difference and its interval, not only the verdict.
- The out of fold scores (`result["scores"]`, `--json-out`) come from one fit for each fold, and when the penalty is chosen the fits can differ in it and so in the scale of their scores. Compare rows inside a fold, or by their rank inside it (`within_fold_ranks`); do not rank the scores of all folds together.

## What is in the folder

- `lexical_floor/`: the package, 13 Python files.
- `tests/`: 12 test files.
- `tests/probe_baselines.py`: kept beside it: the slow pure Python reference logistic; one test checks the fast one against it.
- `quickstart.py`: quick start.
- `lexical_floor/calibration.json`: data: how often the interval, the verdict and its note erred on made-up sets with known answers, read through the installed command, and the readings of the sets `lexical-floor --self-check` makes again.
- `tests/phase_b_reference.json`: data: what the code the rules were measured with gives on four small made-up sets, rows included; `tests/test_reference.py` holds the package equal to it.
- `lexical_floor/NOTICE`: another project's notice and licence: PyTorch's, for the L-BFGS that `lexical_floor/logistic.py` ports.
- `LICENSE`: licence.

`MANIFEST.json` lists every file copied into the folder with its size, its sha256 and the path it was copied from; `pyproject.toml`, `pytest.ini`, `CHANGES.md`, the README and `NOTES.md` are written by the builder.

Importable from `lexical_floor`: `lexical_floor`, `compare`, `report_lines`, `compare_lines`, `top_ngram_lines`, `gap_line`, `read_rows`, `read_scores`, `write_folds`, `floor_folds`, `resolve_settings`, `grouped_kfold`, `permuted_grouping`, `auroc_rank`, `corrected_t`, `within_group_auroc`, `within_fold_ranks`, `cluster_bootstrap_auroc_ci`.

## Where this comes from

The code was forked on 2026-11-22 from the research record `trajectory-anomaly`, a private repository, at commit `d7b0eb0be0d0`, and is maintained as a tool: bugs are fixed here and the record's files it was forked from are left as they were, so a number in the record reproduces from the record's code. `CHANGES.md` lists what was changed since the fork. `quickstart.py` was written for this folder.

## Tests, as run on 2026-12-06

This folder was unpacked from its zip into an empty temporary folder and run there with `python -I -B`, so nothing of the record outside the folder could be imported; the packages named below came from the build box: **244 passed** (pytest exit 0); the quick start exited 0. Import proof, taken inside the same run: 13 of 13 module files resolved inside the unpacked folder (a `__main__.py` is run by `python -m`, not imported, and is not counted). Files left behind by the run: 0. The same zip was then installed with pip into an empty folder, with no package index and none of its dependencies, built by setuptools 84.2.1, kept on the build box for this (pip's build isolation off), and `lexical_floor` 0.4.0 was imported from there with its dependencies taken from the build box, where the install had put the command `lexical-floor`; it was run from there with `--help` and exited cleanly. The install records its licence as `MIT-0` and holds `LICENSE` and `lexical_floor/NOTICE` as its licence files. Environment: CPython 3.11.9, huggingface_hub 0.36.0, numpy 2.3.5, pandas 2.3.3, pyarrow 22.0.0, torch 2.6.0+cu124, zstandard 0.25.0, pytest 8.4.2 (the packages this folder names; the box's Python holds others), Windows 10.0.26300; one run on one box.
