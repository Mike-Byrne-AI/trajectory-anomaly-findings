# Lexical floor: a grouped text baseline, and how much a careless split inflates it

Give it rows of text with a label of zero or one and a group, such as a session, and it prints how well a bag of character n-grams of each row's own text predicts the label with whole groups held out, and what the same fit reports when the split ignores the groups. Measure it before you train a model on the same label: a model that does not beat it has not shown that it reads anything the text does not already say.

## Install

    python -m pip install .

Or give pip the zip itself: `python -m pip install lexical-floor.zip`. It needs `python>=3.11` and numpy, and puts the command `lexical-floor` on the path. `NOTES.md` has the lines that run the tests, and the extras.

## Use it

Rows are one JSON object per line: `{"text": "cat src/missing.py", "label": 1, "group": "session-17"}`. The group is whatever must not be split between training and test: a session, a task, a user.

    lexical-floor rows.jsonl
    lexical-floor rows.jsonl --compare my_score
    lexical-floor --self-check

The first is the floor. It chooses each fold's penalty on inner folds of that fold's training rows; `--l2 1e-4` fixes the penalty and is much faster. The second sets your model beside the floor: `my_score` is a field of each row, the score of a model trained without that row's fold, on the folds that `lexical-floor rows.jsonl --folds-out folds.jsonl --folds-only` writes. The third takes no rows and `3` to `20` minutes: it prints how often the interval, the verdict and its note erred on made-up sets with known answers, then checks that this install reads some of those sets as the measured build did. `lexical-floor -h` describes every flag.

## What it prints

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
    A control far above the grouped score shows higher scores when rows from the same groups can enter both training and evaluation. The gap alone does not establish memorisation. The grouped score is the floor.

Part of what `python quickstart.py` printed on the build box on 2026-12-14; `NOTES.md` has all of it. The last digits may differ on another machine.

The rows are made up. A call fails more often when it reads a missing path, which its own text shows, and ten of the forty projects fail far more often, which only memory of the session can use: hence `0.592` with sessions held out whole and `0.782` with them ignored.

## Reading a result

- The grouped AUROC is the floor: the mean of the AUROCs inside each fold, each scored by a fit that saw none of its groups. Its interval, over five folds, is wide; on text with nothing to learn it left one half out in `6` to `13` of `200` sets, where `10` would be five in a hundred.
- The gap is what a split that ignores groups would add; when it is large, report the grouped score. With nothing to memorise, the gap averaged within `0.0022` of zero.
- Beating the floor is beating this bag of n-grams on these rows, and no more; no score can show that it was held out. `--compare` names a winner at p under `0.05`, and when it names the model it prints a note if the model's lead inside groups is under half its lead on the fold mean. A leak of the test groups' labels looks like that; so do a real property of a group and an error of the floor's shared by every row of a group, which text naming the group can cause (`NOTES.md` has a case). When it names the model and no group holds both labels, a note says the lead could not be read.
- The error rates `lexical-floor --self-check` prints were measured on `200` made-up sets of each kind, at the default settings. With no true difference the verdict named a winner in at most `17` sets. It is slow on a small edge: a model truly ahead by `0.03` was named in `12` to `22` sets of `600` and `1,500` rows, and one ahead by `0.11` to `0.13` in `121` to `186`. The note printed on at least `117` of `120` wins of a model made to leak, on at most `1` win of a model whose lead came from a cause of the row, and on `22` of `29` and `62` of `67` wins of one that reads a real property of its group.

## More

`NOTES.md` has the rest, under these headings: What was measured; From Python; A scikit-learn model against the floor; What it does; Install and test; What the quick start prints; Good to know; What is in the folder; Where this comes from; Tests, as run on 2026-12-14. `CHANGES.md` lists what changed since the code was forked from the research record.

## Licence

See `LICENSE` in this folder. `lexical_floor/NOTICE` holds PyTorch's copyright notice and licence, which cover the L-BFGS that `lexical_floor/logistic.py` ports from PyTorch's `torch/optim/lbfgs.py`. It sits inside the package, so an installed copy carries it.
