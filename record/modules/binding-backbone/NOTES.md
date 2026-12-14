# Binding backbone: notes

More than `README.md` holds, under these headings: What else the two recipes differ in; The models; More calls; Train one yourself; What it does; Install and test; What the quick start prints; Good to know; What is in the folder; Where this comes from; Tests, as run on 2026-12-14. `README.md` has what the tool is, how to install and use it, and how to read what it prints.

## What else the two recipes differ in

The two recipes differ in more than the distances: in the number of documents and of training steps too. The research record later trained three seeds each of three more recipes, all for as many steps as the five-distance one, which are not in this folder: one distance on the same documents, one distance on as many documents as the five-distance recipe, and five distances on as few documents as the one-distance recipe. Each kept the route of its distances in all three seeds. What they do not settle is which step's state was kept: each run keeps the state with its lowest validation loss, and that state came later in each five-distance run than in the one-distance runs it was compared with; on the same documents, the one-distance runs kept a state from step 2,600 or earlier.

## The models

`models()` returns one row for each model: its files, their sha256, how it was trained, the record's result files for it, and the heads its answer needs. `6` models are inside the package:

- `mix/1337` (the default), `mix/1338`, `mix/1339`: three seeds of one recipe. Trained on `4,800` documents with `23`, `55`, `119`, `167` or `235` bytes between the tag and the answer, for `6,000` steps. The heads necessary alone at `55` bytes, with the document at the start of the window, are L3H5, L3H1 and L2H0.
- `one-gap-55/1337`, `one-gap-55/1338`, `one-gap-55/1339`: three seeds of the other recipe. Trained on `2,400` documents with `55` bytes between the tag and the answer, always, for `2,000` steps. The heads necessary alone are L0H1; L0H1 and L0H2, each of them alone; and L0H5.

The list names fifteen more models of the record: twins of both recipes trained on a corpus where the tag says nothing about the answer, three models trained with the key letter renamed from f to g, and six checkpoints of models trained on the `235` byte distance alone. Their files are not in this folder and are not published anywhere yet. `load` of one of them says which file it needs and where to put it, and checks the file's sha256 when it is there.

## More calls

    from binding_backbone import load, KnockOuts

    model, tokenizer, documents = load()      # the default model, mix/1337
    d = documents[235]
    probe = KnockOuts(model, d.ids, d.query)
    probe.surprisal((3, 5))                   # 1.9659: mean ablation
    probe.surprisal((3, 5), replace="zero")   # 1.4639: zero ablation

    donors = d.donors("next")                 # a document with the next tag
    swapped = probe.log_probs((0, 1), at=12, donors=donors)
    (swapped.argmax(-1) == d.answers[donors]).float().mean()    # 1.0

    only = probe.path_patch((3, 5), at=12, donors=donors, heads=[(0, 1)])
    (only.argmax(-1) == d.answers[donors]).float().mean()       # 0.0

    moved = d.shifted(12)                     # every document 12 bytes later
    KnockOuts(model, moved.ids, moved.query).surprisal((3, 5))  # 3.2942

The swap gives every document, at byte `12`, what layer `0` head `1` writes there in a document with the next tag, and every answer moves to that tag's letter. The path patch hands the reading head, layer `3` head `5`, only that first head's own write from the donor, and no answer moves: it reads the MLPs' writes at byte `12` (`mlps=[0, 1, 2]` in place of `heads` gives `1.0`). `mlps=` on `surprisal` and `log_probs` knocks out an MLP's write at a byte as a head's is.

## Train one yourself

    python -m binding_backbone.generate --check
    python -m binding_backbone.train one-gap-55 --seed 1340 --out runs/one-gap-55_1340
    python -m binding_backbone.train mix --seed 1340 --out runs/mix_1340
    python -c "from binding_backbone import load_run; print(load_run('runs/mix_1340').documents.keys())"

The first line makes every corpus of the record's release again from its seed and holds each to the sha256 the list of models records. The other two train a model from scratch with the recipe of the shipped ones: the corpus split once, a fifth of it held out; 16 windows of 256 bytes a step from the training documents joined into one stream; AdamW at a learning rate of 3e-4; the loss on the held-out stream every 200 steps, and the saved model the one at its lowest. `--seed` sets the first weights and the order of the windows, and nothing else. A run's folder is read back as a shipped model is: `model, tokenizer, documents = load_run("runs/mix_1340")` gives the model and the documents the run held out. A test in the research record holds this loop equal to the record's own trainer, weight for weight, on short CPU runs of a small model. A full run of `mix` with seed `1337`, made with the trainer used during development of `0.4.0` on the machine the shipped models were trained on, gave the default model again: all `43` tensors equal, and every loss of the two runs equal. The released `0.4.0` trainer differed from that file in its refusal of a negative `--steps` and a count in its opening text. Version `0.4.1` also changes the checkpoint and manifest written after training. The full training replay measured the earlier trainer. Whether another machine or another build of PyTorch gives the same weights was not tried. On that machine's GPU, which was doing other work at the time, five runs of the five-distance recipes took `28` to `32` minutes each and four runs of the one-distance recipes `3.5` to `6.2` minutes each, most of it the validation. No run on a CPU has been timed.

## What it does

The folder holds `6` trained models of one made-up task, the two synthetic corpora they learned from, the research record's own result files for them, and `binding_backbone`, a package to read them with. Each model has `4` layers of `6` attention heads and `1,871,424` weights. A document opens with a tag, a letter A to D at byte `8`, and ends with the same letter in lower case; the model reads up to the byte before that answer and predicts it. Three models (`mix/1337`, `mix/1338`, `mix/1339`) were trained on documents with `23`, `55`, `119`, `167` or `235` bytes between the tag and the answer, and three (`one-gap-55/1337`, `one-gap-55/1338`, `one-gap-55/1339`) on documents with `55` between them, always.

The package does three interventions at one byte: ablation (what a head or an MLP writes is replaced by its average over the documents, which is mean ablation, or by zero), interchange patching (replaced by what it writes in a donor document) and path patching (only the value one reading head computes there is changed). `Documents.shifted` moves the documents later in the model's window. `models()` lists the models with the heads each one's answer needs, `binding_backbone.generate` makes each corpus again from its seed, and `binding_backbone.train` trains a model with the recipe of the shipped ones.

`python quickstart.py` traces the default model, `mix/1337`, in parts `0` to `6`: the one head its answer needs at five distances, the route, the swap with controls, what the reading head reads at byte `12` (the MLPs' writes there, not the first head's own), a rename of that byte, and the documents moved later. Part `7` knocks out every head of `one-gap-55/1337`, and part `8` checks every knock-out the record's result files hold for the two models. Three runs took `55` to `59` seconds on a desktop CPU that other work was sharing. `python -m binding_backbone.contrast` reads all `6` models at `55` bytes, the three five-distance models at `235` bytes too, and checks all nine of the record's result files. One run took `31` seconds on the same machine.

## Install and test

From this folder:

    python -m pip install ".[test]"
    python -m pytest
    python quickstart.py

The first line installs the package `binding_backbone` with what it needs and pytest. To install without unpacking, give pip the zip itself: `python -m pip install binding-backbone.zip`. The package itself need not be installed to try it: from inside this folder `python quickstart.py` and `python -m pytest` run on the files as they are, once pytest and the packages below are present. Needs `python>=3.11`, `torch>=2.0` and NumPy: the model's optional fused attention, which the shipped model does not use and the tests exercise, calls `torch.nn.functional.scaled_dot_product_attention`, and torch warns at import when NumPy is missing, which the CPU build of torch does not bring. The CPU build is enough: `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu` first.

## What the quick start prints

    0. The task: every document opens with a tag, a letter A to D at byte 8, and ends with the answer, the same
       letter in lower case. The byte before the answer is 23, 55, 119, 167 or 235 bytes after the tag.
       Checked on all 6000 documents of the corpus: True
           {"tag":"D","f0":"pytujbzd","f1":"krmmwewj", ... "v":"d"}
       The model: 4 layers of 6 attention heads, 1,871,424 weights (the input and output embedding is one shared
       matrix, counted once; a 193-weight classification layer the language model never uses is left out). It reads
       up to the byte before the answer and predicts the next byte.
       Held-out documents, never trained on: 256 at 23 bytes, 259 at 55, 246 at 119, 198 at 167, 241 at 235.
       The corpus is the one the model's training run names: True
       Surprisal at the answer with nothing knocked out (the baseline), nats: 0.0092, 0.0086, 0.0102, 0.0092, 0.0098,
       so the model knows the answer. Guessing among the four letters would read 1.3863 (ln 4).

    1. Each head knocked out alone at the byte before the answer: surprisal at the answer, nats
       Knocked out means: what the head writes at that byte is replaced by its average over the documents of that
       separation, and the rest of the model runs as usual. This is mean ablation; `replace="zero"` in heads.py
       writes zeros instead, a zero ablation.
       23 bytes (baseline 0.0092)         H0      H1      H2      H3      H4      H5
          L0                          0.0092  0.0098  0.0091  0.0092  0.0093  0.0092
          L1                          0.0092  0.0093  0.0095  0.0093  0.0092  0.0094
          L2                          0.0092  0.0092  0.0092  0.0092  0.0092  0.0092
          L3                          0.0096  0.0092  0.0092  0.0093  0.0092  2.1209
       55 bytes (baseline 0.0086)         H0      H1      H2      H3      H4      H5
          L0                          0.0087  0.0092  0.0085  0.0087  0.0087  0.0087
          L1                          0.0087  0.0086  0.0089  0.0089  0.0086  0.0088
          L2                          0.0086  0.0086  0.0086  0.0085  0.0086  0.0086
          L3                          0.0084  0.0086  0.0087  0.0087  0.0084  2.5971
       119 bytes (baseline 0.0102)        H0      H1      H2      H3      H4      H5
          L0                          0.0102  0.0103  0.0102  0.0103  0.0105  0.0103
          L1                          0.0102  0.0102  0.0102  0.0102  0.0101  0.0102
          L2                          0.0103  0.0101  0.0102  0.0101  0.0101  0.0101
          L3                          0.0101  0.0103  0.0102  0.0102  0.0101  2.3516
       167 bytes (baseline 0.0092)        H0      H1      H2      H3      H4      H5
          L0                          0.0092  0.0092  0.0092  0.0092  0.0095  0.0092
          L1                          0.0092  0.0092  0.0092  0.0092  0.0092  0.0092
          L2                          0.0092  0.0092  0.0091  0.0091  0.0092  0.0091
          L3                          0.0091  0.0095  0.0092  0.0092  0.0092  1.6845
       235 bytes (baseline 0.0098)        H0      H1      H2      H3      H4      H5
          L0                          0.0098  0.0098  0.0098  0.0098  0.0099  0.0099
          L1                          0.0098  0.0098  0.0099  0.0098  0.0098  0.0098
          L2                          0.0098  0.0098  0.0098  0.0098  0.0098  0.0098
          L3                          0.0098  0.0102  0.0099  0.0099  0.0099  1.9659
       One head matters at every separation: L3H5, 1.6845 to 2.5971 nats; every other head stays
       within 0.0006 of the baseline.
       With L3H5 knocked out, the answer the model gives most often for documents tagged A, B, C and D is
         c b c b at 23 bytes, c c c c at 55, c c c c at 119, b b b b at 167, c c c c at 235,
       right on 0.559, 0.243, 0.285, 0.278, 0.266 of them. So the answer stops following the tag (at 23 bytes,
       not entirely), and a confident wrong letter is what puts the surprisal above ln 4.
       The record named L3H1 and L3H5 as readers at 235 bytes, from attention alone; knocked out, only L3H5 matters.

    2. The route, from attention averaged over the documents (bytes 0 to 43 of the document above)
          0         10        20        30        40
          {"tag":"D","f0":"pytujbzd","f1":"krmmwewj","
                  ^   ^               ^
                  tag 12              28
       L3H5 at the byte before the answer, 235 bytes: byte 12 'f' 0.909, byte 28 'f' 0.086
       L3H5 at the byte before the answer, 55 bytes: byte 12 'f' 0.785, byte 28 'f' 0.196
       L3H5's attention on the tag itself (byte 8), from the byte before the answer, at 235 bytes: 0.000002 on average.
       The same at 55 bytes: 0.000102.
       At byte 12, the head in a layer below L3H5 that looks most at the tag: L0H1, 0.581 of its attention
       Each head knocked out alone at byte 12 instead of at the byte before the answer: surprisal at the answer, nats
                                          H0      H1      H2      H3      H4      H5
       235 bytes, knocked out at byte 12 (baseline 0.0098)
          L0                          0.0108  2.0287  0.0105  0.0099  0.0099  0.0099
          L1                          0.0098  0.0096  0.0097  0.0093  0.0095  0.0094
          L2                          0.0102  0.0095  0.0100  0.0096  0.0097  0.0097
          L3                          0.0098  0.0098  0.0098  0.0098  0.0098  0.0098
       Knocked out at byte 12, only L0H1 matters, the head that looks most at the tag from there; every other head
       stays within 0.0010 of the baseline.
       L0H1 knocked out at byte 12: 2.0287 at 235 bytes, 1.4662 at 55 (worse than guessing at 235 bytes and 55 bytes).
       L0H1 knocked out at byte 9, where it also looks at the tag (0.507): 0.0092 and 0.0082.
       So at 235 bytes the tag takes two attention hops: L0H1 copies it into byte 12, the f of "f0", and L3H5
       attends to byte 12 from the byte before the answer. Part 3 tests how much of the tag byte 12 carries at each
       distance, and part 4 what L3H5 reads there.
       The record's files hold no knock-outs at byte 12 or 9, so these rows are not checked against anything.

    3. The swap. A knock-out shows the answer needs a head; it cannot show what the head carries. Here each document
       gets, at one byte, what the same head writes there in a held-out document with another tag. This is
       interchange patching (resample ablation with a chosen donor).
       Bytes 0 to 12 are the same in every document with the same tag (all 6000 checked: True), so at byte 12
       the swap writes exactly the other tag's value. There are twelve ordered pairs of tags (A given B's, A given
       C's, ..., D given C's); three donor rules give them all: the next letter, the previous one, two letters on.
       Columns: the share of documents whose most likely answer is the donor's letter, in the pair of tags where
       it is lowest, in the median pair, in the highest, and over the documents of all pairs pooled.
                                                    lowest  median highest  pooled
       first hop L0H1 at byte 12          23 bytes   1.000   1.000   1.000   1.000
       first hop L0H1 at byte 12          55 bytes   0.378   1.000   1.000   0.919
       first hop L0H1 at byte 12         119 bytes   0.818   1.000   1.000   0.985
       first hop L0H1 at byte 12         167 bytes   1.000   1.000   1.000   1.000
       first hop L0H1 at byte 12         235 bytes   1.000   1.000   1.000   1.000
       reader    L3H5 before the answer   23 bytes   1.000   1.000   1.000   1.000
       reader    L3H5 before the answer   55 bytes   1.000   1.000   1.000   1.000
       reader    L3H5 before the answer  119 bytes   1.000   1.000   1.000   1.000
       reader    L3H5 before the answer  167 bytes   1.000   1.000   1.000   1.000
       reader    L3H5 before the answer  235 bytes   1.000   1.000   1.000   1.000
       control   L2H2 at byte 12          23 bytes   0.000   0.000   0.000   0.000
       control   L2H2 at byte 12          55 bytes   0.000   0.000   0.000   0.000
       control   L2H2 at byte 12         119 bytes   0.000   0.000   0.000   0.000
       control   L2H2 at byte 12         167 bytes   0.000   0.000   0.000   0.000
       control   L2H2 at byte 12         235 bytes   0.000   0.000   0.000   0.000
       control   L3H1 before the answer   23 bytes   0.000   0.000   0.000   0.000
       control   L3H1 before the answer   55 bytes   0.000   0.000   0.000   0.000
       control   L3H1 before the answer  119 bytes   0.000   0.000   0.000   0.000
       control   L3H1 before the answer  167 bytes   0.000   0.000   0.000   0.000
       control   L3H1 before the answer  235 bytes   0.000   0.000   0.000   0.000
       A control is the head whose output at the same byte differs most from tag to tag, after the head under test. At
       235 bytes the four tags' average outputs lie up to 2.518 apart for L2H2 at byte 12 (2.693 for L0H1) and up to
       0.699 for L3H1 before the answer (9.958 for L3H5). At byte 12 the control comes from the layers below L3H5's:
       layer 3 is the last, so what its heads write at byte 12 cannot reach the answer.
       So L0H1 and L3H5 carry the tag's value, which a knock-out cannot show: given another tag's value, the model
       answers with that tag's letter on at least 1.000 of the documents in the median pair at every distance and on at
       least 0.919 of all pairs pooled, while the same swap on a control does so on at most 0.000 in any pair.
       Not every pair follows fully:
         first hop L0H1 at 55 bytes, A given D's: 31 of 82 answer d, the rest a 51
         first hop L0H1 at 55 bytes, C given D's: 51 of 63 answer d, the rest b 12
         first hop L0H1 at 119 bytes, A given D's: 36 of 44 answer d, the rest a 8
         first hop L0H1 at 119 bytes, C given D's: 68 of 71 answer d, the rest b 3
       The result files under binding_backbone/record/ hold no swaps, so nothing here checks these rows against a
       stored number.

    4. What the reading head reads at byte 12. Part 3's swap of L0H1 changes everything computed from what it writes
       at byte 12. Here one thing changes: the value L3H5 computes at byte 12 from the residual stream there (the
       embedding of byte 12 plus everything the layers below L3H5's wrote at byte 12). L3H5's attention and every
       other head stay as they are. Each row computes that value from the document's own residual stream plus, for the
       parts listed, their write in the donor document minus their write in this one; the last row computes it from
       the donor's whole residual stream. This is path patching. Donors and columns as in part 3: the share of
       documents whose most likely answer is the donor's letter, over the twelve ordered pairs of tags.
                                                                235 bytes                        55 bytes
                                                       lowest  median highest  pooled  lowest  median highest  pooled
       L0H1's own write                                 0.000   0.000   0.000   0.000   0.000   0.000   0.000   0.000
       the MLP of layer 0 alone                         0.000   0.000   1.000   0.214   0.000   0.000   1.000   0.115
       the MLP of layer 1 alone                         0.000   0.000   0.000   0.000   0.000   0.000   0.000   0.000
       the MLP of layer 2 alone                         0.000   0.000   1.000   0.091   0.000   0.000   0.794   0.064
       the MLPs of layers 0 to 2 together               1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000
       every attention head of layers 0 to 2 together   0.000   0.000   0.000   0.000   0.000   0.000   0.000   0.000
       the whole residual stream at byte 12             1.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000
       So at 235 bytes the tag takes two attention hops with the MLPs at byte 12 between them: L0H1 copies it
       into byte 12, the MLPs there re-code what L0H1 wrote, and L3H5 picks up their writes from the byte before
       the answer. Swapping what L0H1 writes moves the answer (part 3), but handing L3H5 only L0H1's write
       from the donor gives the donor's letter on at most 0.000 of the documents in any pair of tags, and the MLPs'
       writes together on at least 1.000 in every pair. The same holds at 55 bytes.
       Which single MLP's write is enough depends on the pair of tags. The pairs in which one MLP's write alone gives
       the donor's letter in at least one document (documents that do / documents in the pair):
         the MLP of layer 0 alone     235 bytes: B given C's 50/50, C given B's 39/64, D given A's 66/66
                                       55 bytes: B given C's 51/51, D given A's 38/63
         the MLP of layer 1 alone     235 bytes: none
                                       55 bytes: none
         the MLP of layer 2 alone     235 bytes: D given B's 66/66
                                       55 bytes: D given B's 50/63
       The result files under binding_backbone/record/ hold no path patches, so nothing here checks these rows
       against a stored number.

    5. The rename. Byte 12, the f of "f0", becomes 'g' in every held-out document at 235 and 55 bytes;
       nothing else changes and nothing is knocked out.
       235 bytes: right on 1.000 of the documents; L3H5, from the byte before the answer, puts 0.951 of its
          attention on byte 28 'f' and 0.000 on byte 12 'g'
       55 bytes: right on 1.000 of the documents; L3H5, from the byte before the answer, puts 0.911 of its
          attention on byte 28 'f' and 0.001 on byte 12 'g'
       After the rename, with nothing knocked out, the surprisal at the answer is 0.0162 at 235 bytes and 0.0114 at 55.
       L0H1 knocked out at byte 28: 0.0120 and 0.0151 before the rename, 2.1121 and 2.3205 after it;
          knocked out at byte 12 after the rename: 0.0159 and 0.0112.
       So the answer does not need byte 12 to be 'f': renamed to 'g', L3H5 attends to byte 28, the f of "f1", and the
       answer stays right. The copy at byte 28 has taken over: L0H1 is now needed there and no longer at byte 12.
       Not every byte will do. Byte 12 renamed to each letter a tag can be, and to a digit. Columns: the share of
       documents still right; for a capital, the share of the documents with another tag that answer with that
       capital's own letter in lower case (echo); and the answers given most often, with the number of documents.
                    235 bytes                                   55 bytes
       byte 12      right    echo   answers given               right    echo   answers given
       'A'          0.253   1.000   a 241                       0.317   1.000   a 259
       'B'          0.473   0.346   c 125, b 116                0.375   0.173   c 189, b 70
       'C'          0.266   1.000   c 241                       0.263   0.974   c 254, a 5
       'D'          1.000   0.000   the document's own          1.000   0.000   the document's own
       '9'          0.212           b 234, d 7                  0.197           b 252, d 7
       So what byte 12 holds can win over the tag copied into it: with A or C there, at least 0.974 of the documents
       with another tag answer with that letter. It is not a plain echo of the byte: D there changes nothing, B is
       echoed by 0.173 to 0.346 of them, and the digit 9 makes b the answer of nearly every document.
       The result files under binding_backbone/record/ hold no renamed documents, so nothing here checks these rows
       against a stored number.

    6. The shift. Every document above starts at byte 0 of what the model reads. In training it could start
       anywhere: the corpus was read as one stream, its documents joined by a blank line, in windows of 256 bytes.
       Here every held-out document is moved k bytes later, by putting in front of it the end of the five held-out
       documents that follow it, joined the same way; it is cut after its answer. The tag is then at byte 8 + k and
       byte 12 at 12 + k. Columns: the share of documents right; the baseline; L3H5 knocked out alone; the heads
       whose knock-out alone costs at least half of ln 4 minus the baseline; L3H5's attention, from the byte before
       the answer, on byte 12 + k; and the share right with k spaces in front instead, which training never showed.
                            right  baseline  L3H5 out   necessary alone  on 12 + k  right, spaces
       55 bytes, k = 0      1.000    0.0086    2.5971   L3H5                 0.785
       235 bytes, k = 0     1.000    0.0098    1.9659   L3H5                 0.909
       55 bytes, k = 1      1.000    0.0132    2.2012   L3H5                 0.902          1.000
       55 bytes, k = 192    1.000    0.0075    1.3221   L3H5                 0.976          0.000
       235 bytes, k = 12    1.000    0.0110    3.2942   L3H5                 0.978          0.207
       k = 192 at 55 bytes and k = 12 at 235 are the longest moves that fit the 256 bytes.
       So at these moves the route follows the document, not the place in the window: the model is right on at least
       1.000 of the documents, L3H5 is the one head necessary alone, and it looks at byte 12 + k (at least
       0.785 of its attention). Behind spaces the same documents are right on as few as 0.000, so what stands in front
       of a document matters to this model, and not only the document.
       The result files under binding_backbone/record/ hold no moved documents, so nothing here checks these rows
       against a stored number.

    7. Another recipe. The model above was trained on documents of five separations. `one-gap-55/1337`, also inside
       the package, learned the same task with the same seed from documents with always 55 bytes between the
       tag and the answer. Each of its heads knocked out alone at the byte before the answer, on the 600 documents its
       training run held out: surprisal at the answer, nats.
       one-gap-55/1337 at 55 bytes (baseline 0.0141)
                                          H0      H1      H2      H3      H4      H5
          L0                          0.0146  4.3170  0.0140  0.0142  0.0140  0.0142
          L1                          0.0141  0.0139  0.0156  0.0145  0.0139  0.0140
          L2                          0.0143  0.0142  0.0145  0.0140  0.0144  0.0141
          L3                          0.0141  0.0144  0.0148  0.0261  0.0141  0.0146
       Its answer needs L0H1, a head of layer 0: 4.3170 nats with it knocked out, every other head within
       0.0120 of the baseline. From the byte before the answer L0H1 looks at the tag itself more than at any
       other byte: 0.425 of its attention. The model above, read at the same 55 bytes (part 1), needs
       L3H5, a head of layer 3, which puts 0.000102 of its attention on the tag and 0.785 on byte 12.
       So the same task at the same distance is done two ways: this model looks straight back at the tag, and the
       one above relays it through byte 12. The two were trained differently in more than one way: 55 bytes only
       (2,400 documents, 2,000 steps) against 23, 55, 119, 167 and 235 bytes
       (4,800 documents, 6,000 steps). Nothing here says which of those differences decides the route.
       The package's list of models, `models()`, names the heads necessary alone at 55 bytes in each of the 6 models
       inside it:
         mix/1337 L3H5, mix/1338 L3H1, mix/1339 L2H0
         one-gap-55/1337 L0H1, one-gap-55/1338 L0H1 and L0H2, one-gap-55/1339 L0H5
       `python -m binding_backbone.contrast` measures all of them and checks that list.

    8. Against the record (binding_backbone/record/c235_s1337.json and c55_s1337.json; for part 7, a55_s1337.json)
                                                            here   record       gap
       235 bytes
         nothing knocked out                              0.0098   0.0098  +9.7e-09
         L3H5 alone, the head the sweep found             1.9659   1.9659  +1.8e-08
         L3H1 alone, the other named reader               0.0102   0.0102  +1.2e-08
         the named readers: L3H1 + L3H5                   1.9678   1.9678  +1.6e-07
         the record's control: L3H0                       0.0098   0.0098  +4.4e-09
       55 bytes
         nothing knocked out                              0.0086   0.0086  +8.3e-09
         L3H5 alone, the head the sweep found             2.5971   2.5971  +4.0e-07
         named as looking straight at the tag: L0H1       0.0092   0.0092  -1.3e-08
         the named readers: 16 heads                      2.0829   2.0829  +3.9e-07
         every named head: 17 heads                       2.7313   2.7313  +4.1e-07
         the record's control: L0H3 + L1H2 + L3H0         0.0087   0.0087  -1.4e-08
         each of the other 16 named heads alone: 16 of 16 agree, largest gap 2.2e-08
       one-gap-55/1337, 55 bytes
         every knock-out the file holds (25: nothing, each named head alone, each set): 25 of 25 agree,
         largest gap 7.7e-07
       The hooks recompute attention as the model does: largest difference 0.0e+00 (the record's
       faithfulness field: 0.0). The sweep computes the byte before the answer alone; rerunning the whole
       model for L3H5 moves its number by -8.9e-10.
       A control is, for each layer of the named heads that has a head not named, the head there that the record
       found paying the least attention to the tag and to the bytes holding its copies: knocking it out shows what
       removing heads chosen to play no part does.
       Parts 0 to 6 are one model, trained once with one seed, on one synthetic task, and part 7 is one more.
       `python -m binding_backbone.contrast` reads all six models inside the package and checks all nine of the
       record's result files.
    every comparison with the record's files above holds (within 1e-5 nats, or 1e-5 relative above one nat): True

As printed on the build box on 2026-12-14. The last digits may differ on another machine.

## Good to know

- A knock-out here replaces what a head writes at one byte by its average over the documents of that separation. Replacing it by zero is milder for the default model's carrying head: `1.46` nats at `235` bytes where the average gives `1.97`. With the average in place the answer stops following the tag at `55` bytes and beyond (at `23` bytes the model is still right on `0.56` of the documents), and a confident wrong letter is what lifts the surprisal above guessing.
- The research record also replaced each head's write by what the same head writes in another held-out document (resample ablation), every head alone, in these six models and in the four later seeds, at the distances that class each model. The heads necessary alone came out the same as with the average in 13 of those 15 reads, and in the other two resampling found more, never fewer: the five-distance model of seed 1340 has two at 235 bytes, where the average found none. A donor with the same tag changed nothing for any necessary head. Where one head carries the tag in these six models, the answer follows the donor's letter in 0.906 to 1.000 of the documents; the two heads of `one-gap-55/1338` move it in 0.658 and 0.427. Of the heads the average calls necessary, another document's write costs a reading head of layer 2 or 3 1.94 to 4.52 times what the average costs, and a first-layer head 1.06 to 1.72 times.
- Necessary alone is a threshold, and a head just under it is not nothing. In `one-gap-55/1338` two first-layer heads each cost more than all the model knows when knocked out alone (`1.52` and `1.56` of B). In `mix/1339` the one necessary head costs `0.53` of B at `55` bytes, just over the half. `python -m binding_backbone.contrast` prints every such number, and `models()` holds the heads between the two thresholds as `partial`.
- Which byte the copy sits in differs by seed: the necessary head of `mix/1337` looks most at byte `12`, that of `mix/1338` at byte `27` and that of `mix/1339` at byte `9`. The route, the swap, the path patch and the rename in the quick start are traced in `mix/1337` only.
- The quick start reads each document from byte `0` of the model's window, and so do the result files and the list of models. The research record also moved every held-out document later, by every number of bytes that keeps the answer inside the `256` the model reads, with other held-out documents in front, and knocked out every head alone at each move. The default model `mix/1337` kept its head necessary alone at every move at `55`, `119`, `167` and `235` bytes. `mix/1338` did at `119` and `235` bytes and not at `55` (no head necessary alone at `155` of `193` moves) or `167` (`23` of `81`); `mix/1339` did at no distance (`106` of `193` moves at `55` bytes). At every one of those moves at least `0.99` of the documents are answered right, and the reading head still looks most at the same byte of the document, so something else carries the answer when the head is knocked out; what does was not traced. At `23` bytes every five-distance model gets moved documents wrong at some moves (as few as `0.824`, `0.777` and `0.750` of them right). Of the one-distance models, `one-gap-55/1337` and `one-gap-55/1339` kept their head at every move, and `one-gap-55/1338` had fewer than `0.99` of the documents right at `10` of `193` moves (lowest `0.948`), and at one more move one of its two heads cost just under half of B. So a count of necessary heads here is a count at one place in the window. `Documents.shifted` makes the moved documents.
- The swap of the first head at byte `12` does not follow for every pair of tags. At `23`, `167` and `235` bytes all twelve ordered pairs follow in every document. At `55` and `119` bytes, A and C documents given a D document's value follow only in part: at `55` bytes, `31` of `82` A documents. The reading head's swap follows in every pair at every distance. The quick start prints those rows.
- The reading head does not take the first head's write directly. Handed only the first head's own write at byte `12` from the donor document, it gives the donor's letter in no document of any pair of tags, at `235` and at `55` bytes; handed the writes of the MLPs of layers `0` to `2` there, in every document of every pair. One MLP's write alone is enough only for some pairs: the MLP of layer `0` moves `0.214` of the documents at `235` bytes and `0.115` at `55`: every document of one or two pairs, some of one more, and none of the rest. `KnockOuts.path_patch` is the call. Knocked out, the MLPs agree with that only by the average. With the writes of the MLPs of layers `0` to `2` at byte `12` replaced by their average over the documents, the surprisal at the answer rises by more than all the model knows at every distance (`1.07` to `1.68` of B), and the MLP of layer `0` alone does the same. With the same writes set to zero, `0.894` to `1.000` of the documents stay right from `55` bytes on. So the MLPs' writes there are enough for the reading head, and with them set to zero the letter still arrives in most documents; that second way was not traced. `probe.surprisal(mlps=[0, 1, 2], at=12)` and `replace="zero"` give both.
- A control for a swap at byte `12` has to sit below the reading head's layer: what a head of the last layer writes at byte `12` cannot reach the answer. The quick start picks its controls by how much a head's output differs from tag to tag, and prints the rule.
- The CPU build of torch is enough. On Linux it is much smaller than the default build, which also installs the CUDA libraries: `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu` before the install line. The tests need `torch>=2.0`. The tests of `0.4.0` ran with torch `2.6` on Windows. The third build of `0.4.0` was also installed from its zip on Windows with Python `3.11.9` to `3.15.2` and on Ubuntu with `3.11.18` to `3.15.2`, each with torch `2.15.0` (the CPU build): its `254` tests, the quick start and the contrast passed on every one.
- `load` reads a checkpoint with `weights_only=True`: it holds tensors, numbers and strings, and nothing that runs. `TinyTransformer.load_pretrained` in `binding_backbone/model.py` defaults to `weights_only=False`, as the record's loader did, which can run code stored in a file: pass `weights_only=True` for a checkpoint you did not make yourself.
- `binding_backbone/heads.py` holds the knock-out and the attention readout, written for this folder: a short version of the record's own tool, which could not be copied without the record's training and evaluation code. Whether it agrees with the record's result files is what the quick start and the contrast check, within `1e-5` nats, or `1e-5` relative above one nat.
- A replacement at one byte cannot change any earlier byte, so `KnockOuts` recomputes only the bytes from there to the one before the answer, from inputs it stored once. It checks the shortcut once, when it is made, at the byte before the answer with nothing replaced, against the model's own forward pass, and reruns the whole model for any model laid out differently; `shortcut=False` forces a full rerun. Everything in `binding_backbone/heads.py` also runs on a GPU: move the model and the token ids there.
- Parts `2` to `6` of the quick start (the route, the swap, the path patch, the rename and the shift) go beyond what the record's result files hold: knock-outs at a byte other than the one before the answer, every swap, every path patch, the renamed byte and the moved documents. Nothing in the folder checks them against a stored number, and they say so where they print.
- Three seeds of a recipe are three models, not a law. In the record, two models trained on the `235` byte distance alone, for far longer and on more documents, took one route each. Those models are named in `models()` and are not in this folder.
- The record's result files hold more than the package reads: every head's attention to the tag, a small trained readout's scores, and the same knock-outs on a twin model trained on documents where the tag does not decide the answer. `record/README.md` explains every key. The readout and the twin models are not in this folder.
- Two of the one-gap models, seeds `1338` and `1339`, have no run manifest: they were trained before the record's trainer wrote one, and `models()` gives their settings from the loss log the record kept beside each checkpoint. `one-gap-55/1337` is a retrain of the first model of that seed, whose file it replaced; the record's result file was measured on the retrain.
- The training runs took each corpus's digest on a Windows checkout, with CRLF line endings. The copies here have LF endings, so the quick start converts before it compares.

## What is in the folder

- `binding_backbone/`: the package, 10 Python files.
- `tests/`: 9 test files.
- `binding_backbone/figure.svg`: in the package: the README's figure, drawn by `binding_backbone/figure.py` from the two models it shows.
- `binding_backbone/models.json`: in the package: the list of models: each one's files, sha256, training settings, result files and the heads its answer needs.
- `binding_backbone/record/README.md`: in the package: the legend: what every key in the record's result files means.
- `quickstart.py`: quick start.
- `binding_backbone/backbone/checkpoint.pt`: trained weights: the model `mix/1337`, the default: trained on the five-distance corpus with seed 1337.
- `binding_backbone/models/mix_1338/checkpoint.pt`: trained weights: the model `mix/1338`: trained on the five-distance corpus with seed 1338.
- `binding_backbone/models/mix_1339/checkpoint.pt`: trained weights: the model `mix/1339`: trained on the five-distance corpus with seed 1339.
- `binding_backbone/models/one-gap-55_1337/checkpoint.pt`: trained weights: the model `one-gap-55/1337`: trained on the one-distance corpus with seed 1337.
- `binding_backbone/models/one-gap-55_1338/checkpoint.pt`: trained weights: the model `one-gap-55/1338`: trained on the one-distance corpus with seed 1338.
- `binding_backbone/models/one-gap-55_1339/checkpoint.pt`: trained weights: the model `one-gap-55/1339`: trained on the one-distance corpus with seed 1339.
- `binding_backbone/data/binding_rigid_sepmix_k4.jsonl`: data: the synthetic corpus of the three mix models; the quick start reads the documents their training runs held out.
- `binding_backbone/data/binding_rigid_v1.jsonl`: data: the synthetic corpus of the three one-gap models, 55 bytes between every tag and its answer.
- `binding_backbone/backbone/run_manifest.json`: run record: written by the training run of `mix/1337`: its settings, its seeds and the digest of its corpus.
- `binding_backbone/models/mix_1338/run_manifest.json`: run record: written by the training run of `mix/1338`: its settings, its seeds and the digest of its corpus.
- `binding_backbone/models/mix_1339/run_manifest.json`: run record: written by the training run of `mix/1339`: its settings, its seeds and the digest of its corpus.
- `binding_backbone/models/one-gap-55_1337/run_manifest.json`: run record: written by the training run of `one-gap-55/1337`: its settings, its seeds and the digest of its corpus.
- `binding_backbone/record/a55_s1337.json`: the record's result file: what the record measured on `one-gap-55/1337` with 55 bytes between the tag and the answer.
- `binding_backbone/record/a55_s1338.json`: the record's result file: what the record measured on `one-gap-55/1338` with 55 bytes between the tag and the answer.
- `binding_backbone/record/a55_s1339.json`: the record's result file: what the record measured on `one-gap-55/1339` with 55 bytes between the tag and the answer.
- `binding_backbone/record/c235_s1337.json`: the record's result file: what the record measured on `mix/1337` with 235 bytes between the tag and the answer.
- `binding_backbone/record/c235_s1338.json`: the record's result file: what the record measured on `mix/1338` with 235 bytes between the tag and the answer.
- `binding_backbone/record/c235_s1339.json`: the record's result file: what the record measured on `mix/1339` with 235 bytes between the tag and the answer.
- `binding_backbone/record/c55_s1337.json`: the record's result file: what the record measured on `mix/1337` with 55 bytes between the tag and the answer.
- `binding_backbone/record/c55_s1338.json`: the record's result file: what the record measured on `mix/1338` with 55 bytes between the tag and the answer.
- `binding_backbone/record/c55_s1339.json`: the record's result file: what the record measured on `mix/1339` with 55 bytes between the tag and the answer.
- `LICENSE`: licence.

`MANIFEST.json` lists every file copied into the folder with its size, its sha256 and the path it was copied from; `pyproject.toml`, `pytest.ini`, `CHANGES.md`, the README and `NOTES.md` are written by the builder.

Importable from `binding_backbone`: `attention_weights`, `Backbone`, `CharTokenizer`, `checkpoint_path`, `corpus_matches_training_run`, `corpus_path`, `default_model`, `Documents`, `head_outputs`, `head_outputs_at`, `KnockOut`, `KnockOuts`, `load`, `load_run`, `mean_attention`, `model_file`, `model_row`, `models`, `read_corpus`, `read_record`, `read_run_manifest`, `record_path`, `REPLACE_MODES`, `run_manifest_path`, `TinyTransformer`, `top_keys`. From its modules: `read_models` (`binding_backbone.contrast`), `read_gap` (`binding_backbone.contrast`), `record_rows` (`binding_backbone.contrast`), `svg` (`binding_backbone.figure`), `make` (`binding_backbone.generate`), `documents` (`binding_backbone.generate`), `train` (`binding_backbone.train`), `split` (`binding_backbone.train`).

## Where this comes from

The code was forked on 2026-11-22 from the research record `trajectory-anomaly`, a private repository, at commit `d7b0eb0be0d0`, and is maintained as a tool: bugs are fixed here and the record's files it was forked from are left as they were, so a number in the record reproduces from the record's code. `CHANGES.md` lists what was changed since the fork. `quickstart.py` was written for this folder.

19 of the files are run outputs, which the record keeps in its working folder and git does not track: `binding_backbone/backbone/checkpoint.pt`, `binding_backbone/models/mix_1338/checkpoint.pt`, `binding_backbone/models/mix_1339/checkpoint.pt`, `binding_backbone/models/one-gap-55_1337/checkpoint.pt`, `binding_backbone/models/one-gap-55_1338/checkpoint.pt`, `binding_backbone/models/one-gap-55_1339/checkpoint.pt`, `binding_backbone/backbone/run_manifest.json`, `binding_backbone/models/mix_1338/run_manifest.json`, `binding_backbone/models/mix_1339/run_manifest.json`, `binding_backbone/models/one-gap-55_1337/run_manifest.json`, `binding_backbone/record/a55_s1337.json`, `binding_backbone/record/a55_s1338.json`, `binding_backbone/record/a55_s1339.json`, `binding_backbone/record/c235_s1337.json`, `binding_backbone/record/c235_s1338.json`, `binding_backbone/record/c235_s1339.json`, `binding_backbone/record/c55_s1337.json`, `binding_backbone/record/c55_s1338.json` and `binding_backbone/record/c55_s1339.json`. They are copied as they stand there, binary files byte for byte and text files with LF line endings, and `MANIFEST.json` marks them.

## Tests, as run on 2026-12-14

This folder was unpacked from its zip into an empty temporary folder and run there with `python -I -B`, so nothing of the record outside the folder could be imported; the packages named below came from the build box: **255 passed** (pytest exit 0); the quick start exited 0. Import proof, taken inside the same run: 10 of 10 module files resolved inside the unpacked folder. Files left behind by the run: 0. The same zip was then installed with pip into an empty folder, with no package index and none of its dependencies, built by setuptools 84.2.1, kept on the build box for this (pip's build isolation off), and `binding_backbone` 0.4.1 was imported from there with its dependencies taken from the build box. The install records its licence as `MIT-0` and holds `LICENSE` as its licence file. Environment: CPython 3.11.9, numpy 2.3.5, torch 2.6.0+cu124, pytest 8.4.2 (the packages this folder names; the box's Python holds others), Windows 10.0.26300; one run on one box.
