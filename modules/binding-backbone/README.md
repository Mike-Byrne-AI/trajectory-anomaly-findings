# Binding backbone: one copying task, two routes, in six small transformers to knock out and patch

Two small transformers learn the same task, copying a letter across a gap of `55` bytes, and do it by different routes. The one trained on that distance alone needs a head of its first layer that looks straight back at the letter (`0.425` of its attention). The one trained on five distances needs a head of its last layer that puts `0.000102` of its attention on the letter and `0.785` on byte `12`, where a first-layer head has put a copy. In that second model, swap what the first head writes at byte `12` for what it writes in another document, and the model answers with the other document's letter, in every held-out document with `235` bytes between the tag and the answer.

The folder holds three seeds of each recipe, `6` models, with every head of each knocked out alone. Read at `55` bytes with the document at the start of what the model reads, each of the three trained on one distance needs a first-layer head that looks at the letter itself, and one of them needs `2` such heads; each of the three trained on five distances needs one head of layer `2` or `3` that looks at a copy. That count is of that place: with the document moved later, two of the five-distance models have many places where all or nearly all of the documents are answered right and no single head is necessary (see Reading it).

Nor does the recipe fix the route. The research record later trained two more seeds of each recipe, which are not in this folder, after writing down the rule that would class them and its guess that both new five-distance models would have the relay (it put that at 0.75). Both one-distance models need a first-layer head. Of the two five-distance models, one has the relay; the other needs a first-layer head at `55` bytes, and at `235` it has no single necessary head by mean ablation but two, one of the first layer and one of the last, when each head's write is replaced by what it writes in another document.

It comes from a private research record kept by one person working with an AI coding agent. No one outside it has reviewed the work.

## The two routes

![Two models read 55 bytes after the tag: each head knocked out alone, and under each table the route the letter takes](binding_backbone/figure.svg)

Left, `one-gap-55/1337`, trained on one distance; right, `mix/1337`, trained on five. Each cell is one head knocked out alone at the byte before the answer: the rise in surprisal at the answer, in nats. `python -m binding_backbone.figure` draws the picture again from the two models, and a test holds the file to what they give.

## Install

    python -m pip install .

Or give pip the zip itself: `python -m pip install binding-backbone.zip`. It needs `python>=3.11`, `torch>=2.0` and NumPy, which pip brings: no file here imports NumPy, but torch warns at import without it. The CPU build of torch is enough, and installing it first keeps a Linux install small: `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`. The models, their corpora and the record's result files are inside the package, so an installed copy finds them.

## Use it

    from binding_backbone import load, KnockOuts

    for name, head in (("one-gap-55/1337", (0, 1)), ("mix/1337", (3, 5))):
        model, tokenizer, documents = load(name)   # its held-out documents
        d = documents[55]                          # 55 bytes between tag and answer
        probe = KnockOuts(model, d.ids, d.query)   # query: byte before the answer
        print(name, probe.surprisal(), probe.surprisal(head))

    probe.sweep()                # every head alone: {(layer, head): surprisal}

Each line it prints is a model's name, the surprisal at the answer with nothing knocked out and the same with one head knocked out, in nats: `0.0141` and `4.3170` for the first model (layer `0`, head `1`), `0.0086` and `2.5971` for the second (layer `3`, head `5`), to more digits. Guessing among the four letters would read `1.3863`. `load()` with no name gives `mix/1337`, the default model.

## What it prints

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

Part of what `python quickstart.py` printed on the build box on 2026-12-06; `NOTES.md` has all of it. The last digits may differ on another machine.

That is from part `7` of the quick start. Parts `0` to `6` trace the relay of `mix/1337`, and part `8` holds every knock-out the record's result files have for the two models against what was just measured. `python -m binding_backbone.contrast` reads all `6` models and checks all nine result files.

## Reading it

- Knocked out means mean ablation: what a head writes at one byte is replaced by its average over the documents read, and the rest of the model runs as usual. The number is the surprisal at the answer, in nats: a model that knows the answer reads near `0`, and guessing reads `1.3863`.
- A head is called necessary alone when its knock-out costs at least half of B, which is `1.3863` minus the baseline: what the model knows. The threshold is the research record's.
- Attention on the tag is read from the byte before the answer and averaged over the documents. A head can be necessary and hardly look at the tag; then something earlier has moved the tag to where the head does look, and the quick start traces that for one model.
- The limits: a made-up task, three seeds of each recipe, and models of `4` layers. The two recipes differ in their distances, their number of documents and their number of training steps; runs in the research record that cross those kept the route of their distances (three seeds each) but kept the five-distance models' states from later steps, so the distances are not separated from which step's state was kept. Read at distances they were not trained on, the default model puts the right letter first among a to d in at least nine of ten documents at every one from `23` to `235` bytes but 201, where it does so in about half, and the one-distance models do so at none beyond 71 bytes.
- Every number above reads documents that start at byte `0` of what the model reads. Part `6` of the quick start moves them later for the default model, and the research record did so for all `6`. The default model keeps its one head at every move from `55` bytes on. `mix/1338` and `mix/1339` have many moves, from `55` bytes on, where all or nearly all of the documents are answered right and no single head is necessary alone. At `23` bytes all three five-distance models get some moved documents wrong. `NOTES.md` has the counts.

## More

`NOTES.md` has the rest, under these headings: What else the two recipes differ in; The models; More calls; Train one yourself; What it does; Install and test; What the quick start prints; Good to know; What is in the folder; Where this comes from; Tests, as run on 2026-12-06. `CHANGES.md` lists what changed since the code was forked from the research record.

## Licence

See `LICENSE` in this folder.
