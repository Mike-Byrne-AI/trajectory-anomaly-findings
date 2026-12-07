"""Look inside a small transformer one attention head at a time.

Three instruments, all built on forward hooks and the model's own modules, so the model is never changed:

- attention: where each head looks. `mean_attention` averages every head's attention over documents of one
  length; `top_keys` lists the positions one head looks at most from one position.
- replacing a head's output: what the model does when one head writes something else at one position, the rest
  of the model running as usual. What it writes instead is one of
    - its average over the documents (`replace="mean"`, the default): a mean-ablation, the usual knock-out;
    - zero (`replace="zero"`): a zero-ablation;
    - what the same head writes at the same position in another document (`donors=`): a swap, also called an
      interchange or resample patch. If the model's answer then follows the donor, what the head writes there
      carries information the answer depends on; a knock-out shows only that the answer needs the head;
    - values you supply, one vector for every document or one per document (`values=`).
  `KnockOuts` measures the model at one answer byte with any set of heads replaced, and `KnockOuts.sweep`
  replaces every head alone. `head_outputs_at` gives every head's output at one position, document by document.
- what one head reads: `KnockOuts.path_patch` changes only the value one head computes at one position. The head
  reads the residual stream there with chosen writes (heads' or MLPs') taken from a donor document, or the
  donor's whole residual stream; everything else, that head's attention included, runs as usual. This is a path
  patch: if the answer follows the donor, the information it follows reaches that head through those writes.

Works with `TinyTransformer` from `binding_backbone/model.py` and with any model laid out like it: `blocks[i].attn` with
`qkv`, `proj`, `n_heads` and `head_dim`, and a forward that returns `(logits, loss)`; `path_patch` also needs
`blocks[i].ln1` and `blocks[i].mlp` and blocks that compute `x + attn(ln1(x))` then `+ mlp(ln2(x))`, and checks
that they do. CPU or GPU. Call `model.eval()` first: the hooks recompute attention without dropout. Needs torch 2.0
or later.

    from binding_backbone.heads import KnockOuts, mean_attention, top_keys
    probe = KnockOuts(model, ids, query=243)    # ids: (documents, length), every document the same length
    probe.surprisal()                           # mean surprisal of ids[:, 244], nothing knocked out
    probe.surprisal((3, 5))                     # layer 3 head 5 knocked out (mean-ablated) at position 243
    probe.surprisal((3, 1), (3, 5))             # two heads together
    probe.surprisal((0, 1), at=12)              # layer 0 head 1 knocked out at position 12 instead
    probe.surprisal((3, 5), replace="zero")     # its output set to zero instead of its average
    probe.log_probs((0, 1), at=12, donors=d)    # document i gets what L0H1 writes at 12 in document d[i];
                                                # (documents, vocabulary) log-probabilities of the next byte
    probe.sweep()                               # {(layer, head): surprisal} for every head alone
    probe.surprisal(mlps=[1], at=12)            # the MLP of layer 1 writes its average at position 12
    probe.path_patch((3, 5), 12, d, heads=[(0, 1)])  # only L3H5's value at 12 changes: it reads the residual stream
                                                # there plus what L0H1 writes at 12 in document d[i] minus its own
    probe.path_patch((3, 5), 12, d, mlps=[0, 1, 2])  # the same with the MLP writes of layers 0 to 2
    probe.path_patch((3, 5), 12, d, residual=True)   # the donor's whole residual stream at 12
    A = mean_attention(model, ids[:, :-1])      # (layers, heads, positions, positions)
    top_keys(A, 3, 5, 243)                      # [(position, attention), ...] from position 243

Layers and heads count from 0. Positions are token offsets, which for a byte-level model are byte offsets.
"""
import math
from collections.abc import Mapping

import torch

SHORTCUT_TOLERANCE = 1e-4      # largest logit gap at which the shortcut is trusted (it measures about 1e-6)
LAYOUT_TOLERANCE = 1e-4        # largest gap at which a block is taken to add its attention and MLP to the residual
REPLACE_MODES = ("mean", "zero")


def _split_heads(attn, x):
    """The attention module's queries, keys and values for input x, each (documents, heads, positions, head size)."""
    n, length, _ = x.shape
    return [t.view(n, length, attn.n_heads, attn.head_dim).transpose(1, 2) for t in attn.qkv(x).chunk(3, dim=-1)]


def _weights(q, k, first=0):
    """Causal attention weights of query rows at positions first, first + 1, ... over keys at 0, 1, ...: scaled dot
    product, causal mask, softmax, the model's own arithmetic. (documents, heads, rows, keys)."""
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    keys = torch.arange(k.shape[-2], device=q.device)
    rows = torch.arange(first, first + q.shape[-2], device=q.device)
    return scores.masked_fill(keys[None, :] > rows[:, None], float("-inf")).softmax(dim=-1)


def attention_weights(attn, x):
    """Every head's attention for one layer: (documents, heads, query position, key position), each row summing to 1.

    `attn` is a block's attention module (`model.blocks[i].attn`) and `x` its input, as a forward hook receives it.
    The arithmetic is the model's own: scaled dot product, causal mask, softmax."""
    q, k, _ = _split_heads(attn, x)
    return _weights(q, k)


def head_outputs(attn, x):
    """What every head writes at every position before the layer's output projection: (documents, heads, positions,
    head size). `attn.proj` of these, heads laid side by side, is the layer's attention output."""
    _, _, v = _split_heads(attn, x)
    return attention_weights(attn, x) @ v


def _combine(attn, y):
    """The layer's attention output from per-head outputs y (documents, heads, positions, head size)."""
    n, _, length, _ = y.shape
    return attn.proj(y.transpose(1, 2).reshape(n, length, -1))


def _checked(model, heads):
    """`heads` as a sorted list of distinct (layer, head) pairs, refusing one the model does not have."""
    try:
        heads = sorted({(int(layer), int(head)) for layer, head in heads})
    except (TypeError, ValueError):
        raise ValueError(f"heads are (layer, head) pairs of whole numbers, such as (3, 5); "
                         f"got {list(heads)!r}") from None
    for layer, head in heads:
        if not (0 <= layer < len(model.blocks) and 0 <= head < model.blocks[layer].attn.n_heads):
            raise ValueError(f"no head L{layer}H{head} in this model")
    return heads


@torch.no_grad()
def _capture(model, x):
    """One forward pass that also records, per layer, the block's input and the attention module's input and output.
    Returns (logits, [(block input, attention input, attention output) for each layer])."""
    seen = {}

    def tap(layer, what):
        def hook(_module, args, output=None):
            seen[layer, what] = args[0]
            if output is not None:
                seen[layer, "attn_out"] = output
        return hook

    handles = []
    for i, block in enumerate(model.blocks):
        handles.append(block.register_forward_pre_hook(tap(i, "block_in")))
        handles.append(block.attn.register_forward_hook(tap(i, "attn_in")))
    try:
        logits, _ = model(x)
    finally:
        for handle in handles:
            handle.remove()
    return logits, [(seen[i, "block_in"], seen[i, "attn_in"], seen[i, "attn_out"]) for i in range(len(model.blocks))]


@torch.no_grad()
def head_outputs_at(model, x, at, batch_size=256):
    """Every head's output at position `at`, document by document: {layer: (documents, heads, head size)}.

    `x` is a (documents, length) tensor of token ids, what the model reads. The model runs on `x[:, :at + 1]`
    only, since later positions cannot change position `at`. The average over documents (dimension 0) is what a
    mean-ablation writes (`KnockOuts.means`); rows taken from other documents are what a swap writes."""
    if model.training:
        raise ValueError("call model.eval() first: the outputs are recomputed without dropout")
    if x.dim() != 2:
        raise ValueError(f"x must be (documents, length) token ids; got shape {tuple(x.shape)}")
    if x.shape[0] == 0:
        raise ValueError("x holds no documents: give at least one")
    at = int(at)
    if not 0 <= at < x.shape[1]:
        raise ValueError(f"position {at} is outside the documents (length {x.shape[1]})")
    slices = [[] for _ in model.blocks]
    for start in range(0, x.shape[0], int(batch_size)):
        _, layers = _capture(model, x[start:start + int(batch_size), : at + 1])
        for layer, (_, attn_in, _) in enumerate(layers):
            slices[layer].append(head_outputs(model.blocks[layer].attn, attn_in)[:, :, at, :].clone())
    return {layer: torch.cat(parts) for layer, parts in enumerate(slices)}


def _replacement(values, layer, head, head_dim):
    """values[layer][head] as a tensor of shape (head size,) or (documents, head size), or a clear error."""
    try:
        v = values[layer][head]
    except (KeyError, IndexError, TypeError):
        raise ValueError(f"no replacement given for L{layer}H{head}") from None
    v = torch.as_tensor(v)
    if v.dim() not in (1, 2) or v.shape[-1] != head_dim:
        raise ValueError(f"the replacement for L{layer}H{head} must have shape ({head_dim},), one vector for every "
                         f"document, or (documents, {head_dim}), one row per document; got {tuple(v.shape)}")
    if not v.is_floating_point():
        raise ValueError(f"the replacement for L{layer}H{head} must be floating point; got {v.dtype}")
    return v


class KnockOut:
    """While open, each (layer, head) in `heads` has what it writes at position `column` replaced by
    `means[layer][head]`; the rest of the model runs as usual. Only the layers holding a listed head are hooked,
    so with no heads listed the model runs untouched.

    `means[layer][head]` is either a vector of the head's size, written for every document (the head's average,
    as `KnockOuts.means` gives it, or zeros), or a (documents, head size) tensor with one row per document of
    each batch the model runs while the block is open (a swap: rows from `head_outputs_at` on other documents).

        with KnockOut(model, [(3, 5)], column=243, means=probe.means()):
            logits, _ = model(x)
    """

    def __init__(self, model, heads, column, means):
        self.model, self.column, self.means, self.handles = model, int(column), means, []
        self.heads = _checked(model, heads)
        self._values = {(layer, head): _replacement(means, layer, head, model.blocks[layer].attn.head_dim)
                        for layer, head in self.heads}

    def __enter__(self):
        for layer in sorted({layer for layer, _ in self.heads}):
            chosen = [(head, self._values[layer, head]) for l, head in self.heads if l == layer]

            def hook(attn, args, _output, layer=layer, chosen=chosen):
                y = head_outputs(attn, args[0])
                if not 0 <= self.column < y.shape[2]:
                    raise ValueError(f"position {self.column} is outside the documents (length {y.shape[2]})")
                for head, v in chosen:
                    if v.dim() == 2 and v.shape[0] != y.shape[0]:
                        raise ValueError(f"the replacement for L{layer}H{head} has {v.shape[0]} rows, one per "
                                         f"document, but the model is running {y.shape[0]} documents")
                    y[:, head, self.column, :] = v
                return _combine(attn, y)

            self.handles.append(self.model.blocks[layer].attn.register_forward_hook(hook))
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()
        self.handles = []


def _checked_mlps(model, mlps):
    """`mlps` as a sorted list of distinct layer numbers, refusing a layer the model does not have."""
    if isinstance(mlps, int) and not isinstance(mlps, bool):
        mlps = [mlps]
    try:
        mlps = sorted({int(m) for m in mlps})
    except (TypeError, ValueError):
        raise ValueError(f"mlps are layer numbers, such as [0, 1]; got {mlps!r}") from None
    for m in mlps:
        if not 0 <= m < len(model.blocks):
            raise ValueError(f"no MLP in layer {m} in this model")
    return mlps


class _MlpWrites:
    """While open, the MLP of each layer in `writes` writes `writes[layer]` at position `at`, a (d_model,) vector for
    every document or one row per document of the batch the model runs; every other position is as usual."""

    def __init__(self, model, writes, at):
        self.model, self.writes, self.at, self.handles = model, writes, at, []

    def __enter__(self):
        for layer, v in self.writes.items():
            def hook(_mlp, _args, output, v=v):
                output = output.clone()
                output[:, self.at, :] = v
                return output

            self.handles.append(self.model.blocks[layer].mlp.register_forward_hook(hook))
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()
        self.handles = []


class _ValueSwap:
    """While open, head `head` of block `layer` uses `rows` (one per document of the batch the model runs) as its
    value at position `at`; its queries, keys and attention, and every other head, are as usual."""

    def __init__(self, model, layer, head, at, rows):
        self.model, self.layer, self.head, self.at, self.rows, self.handle = model, layer, head, at, rows, None

    def __enter__(self):
        def hook(attn, args, _output):
            q, k, v = _split_heads(attn, args[0])
            v[:, self.head, self.at] = self.rows
            return _combine(attn, _weights(q, k) @ v)

        self.handle = self.model.blocks[self.layer].attn.register_forward_hook(hook)
        return self

    def __exit__(self, *exc):
        self.handle.remove()


class KnockOuts:
    """Knock-outs on documents that share one layout: the model reads `ids[:, :-1]` and is scored on the byte after
    `query`, `ids[:, query + 1]`. A knocked-out head loses what it writes at `query`, or at the position `at`.

    What the head writes instead (every method that replaces heads takes these keywords):

    - `replace="mean"` (the default): its average over these documents at that position (`means(at)`).
    - `replace="zero"`: zeros.
    - `donors=d`: a swap. `d` holds one document index per document: document i gets what the head writes at that
      position in document d[i] (`outputs(at)`). `d[i] == i` leaves document i as it is.
    - `values={(layer, head): v}`: your own values, `v` of shape (head size,) for every document or
      (documents, head size), one row per document. The heads may then be left out; they are the dict's keys.

    A head can be replaced at any position from 0 to `query`: a write after the query cannot reach the answer.
    `path_patch` changes what one head reads instead of what it writes.

    An MLP is replaced the same way: `mlps=[layer, ...]` on `log_probs` and `surprisal` replaces what the MLP of
    each listed layer writes at the position, by its average over these documents, by zeros (`replace="zero"`) or
    by a donor document's (`donors=`), alone or together with heads. `values=` is for heads only.

    `ids` is a (documents, length) tensor of token ids, every document the same length, on the model's device; the
    object keeps `x` (what the model reads, `ids[:, :-1]`), `answer` (`ids[:, query + 1]`) and `n_docs`. Documents run
    `batch_size` at a time. One forward pass on creation records the model's own answer, each head's output at
    `query` in every document (`outputs()`) and its average (`means()`), and two checks:

    - `recompute_gap`: the largest difference between the attention the hooks recompute and the model's own.
    - `shortcut_gap`: a replacement at position `at` cannot change any earlier position, so only positions `at` to
      `query` are recomputed, from the layer of the lowest replaced head up, every earlier position's block input
      taken from the stored forward pass; in that lowest layer a replaced head changes position `at` alone, and in
      the last layer only the query is needed, so only those are computed (the shortcut). This is the largest
      logit difference between that path and the model's own forward, with nothing knocked out. The shortcut
      assumes the model's blocks compute `x + attn(ln1(x))` then `+ mlp(ln2(x))`, as `TinyTransformer`'s do; it is
      used only when this gap is at most `SHORTCUT_TOLERANCE` (and `shortcut=True`), otherwise every replacement
      reruns the whole model. It serves every way of replacing a head listed above, and `path_patch`.

    Memory: the shortcut stores about 4 x layers x documents x (query + 1) x d_model bytes; each position whose
    per-document outputs are asked for (by `outputs`, `means`, a swap or `path_patch`) keeps
    4 x layers x documents x d_model, and `path_patch` twice that again for the residual stream and MLP writes."""

    @torch.no_grad()
    def __init__(self, model, ids, query, batch_size=256, shortcut=True):
        if model.training:
            raise ValueError("call model.eval() first: the knock-out recomputes attention without dropout")
        if ids.dim() != 2 or not 0 <= query < ids.shape[1] - 1:
            raise ValueError("ids must be (documents, length) with the answer, position query + 1, inside them")
        if ids.shape[0] == 0:
            raise ValueError("ids holds no documents: give at least one")
        self.model, self.query, self.batch_size = model, int(query), int(batch_size)
        self.x, self.answer = ids[:, :-1], ids[:, query + 1]
        self.n_docs = int(ids.shape[0])
        self._means, self._outputs, self._plain, self._stored, self._streams = {}, {}, [], [], {}
        self.recompute_gap, self.shortcut_gap = 0.0, float("inf")
        slices = [[] for _ in model.blocks]
        for b, x in enumerate(self._batches()):
            logits, layers = _capture(model, x)
            self._plain.append(torch.log_softmax(logits[:, self.query].double(), dim=-1))
            if shortcut:                                 # copies, so the full captured tensors can be freed
                self._stored.append([block_in[:, : self.query + 1].contiguous() for block_in, _, _ in layers])
            for layer, (_, attn_in, attn_out) in enumerate(layers):
                attn = model.blocks[layer].attn
                y = head_outputs(attn, attn_in)
                self.recompute_gap = max(self.recompute_gap, float((_combine(attn, y) - attn_out).abs().max()))
                slices[layer].append(y[:, :, self.query, :].clone())
            if b == 0 and shortcut:
                try:
                    self.shortcut_gap = float((self._tail_logits(0, 0, self.query) - logits[:, self.query]).abs().max())
                except Exception:                        # a model laid out differently: no shortcut, full reruns
                    self.shortcut_gap = float("inf")
        self._outputs[self.query] = {layer: torch.cat(parts) for layer, parts in enumerate(slices)}
        self._means[self.query] = {layer: out.mean(dim=0) for layer, out in self._outputs[self.query].items()}
        self.shortcut = bool(shortcut) and self.shortcut_gap <= SHORTCUT_TOLERANCE
        if not self.shortcut:
            self._stored = []

    def _batches(self):
        for start in range(0, self.x.shape[0], self.batch_size):
            yield self.x[start:start + self.batch_size]

    def _tail_logits(self, b, start, at, heads=(), means=None, value=None, mlps=None):
        """Logits at the query for batch b, blocks `start` and up recomputed at positions `at` to `query` only: no
        earlier position can change, so its block input comes from the stored forward pass. `heads` are replaced at
        `at` by `means[layer][head]` (a vector, or one row per document of the batch), and the MLP of each layer in
        `mlps` writes `mlps[layer]` at `at`. `value` = (layer, head, rows) instead gives that head `rows` as its
        value at `at`. In block `start` a replacement changes position `at` alone, so only it is computed there;
        the last block computes the query alone, so a replacement there before the query changes nothing."""
        blocks, stored, query = self.model.blocks, self._stored[b], self.query
        last = len(blocks) - 1
        mlps = mlps or {}
        h = stored[start][:, at:]                        # what enters the block at positions at..query
        for layer in range(start, last + 1):
            block, attn = blocks[layer], blocks[layer].attn
            seq = stored[layer] if layer == start else torch.cat([stored[layer][:, :at], h], dim=1)
            q, k, v = _split_heads(attn, block.ln1(seq))
            if value is not None and value[0] == layer:
                v[:, value[1], at] = value[2]
            if layer == last:
                first, stop = query, query + 1
            elif layer == start and value is None:
                first, stop = at, at + 1
            else:
                first, stop = at, query + 1
            y = _weights(q[:, :, first:stop], k, first) @ v
            if first == at:
                for l, head in heads:
                    if l == layer:
                        y[:, head, 0, :] = means[layer][head]
            out = h[:, first - at:stop - at]
            out = out + _combine(attn, y)
            write = block.mlp(block.ln2(out))
            if layer in mlps and first == at:
                write[:, 0, :] = mlps[layer]
            out = out + write
            if layer < last and stop - first < query + 1 - at:     # the later positions are as stored
                out = torch.cat([out, stored[layer + 1][:, at + 1:]], dim=1)
            h = out
        return self.model.head(self.model.ln_f(h[:, -1]))

    def _position(self, at):
        at = self.query if at is None else int(at)
        if not 0 <= at < self.x.shape[1]:
            raise ValueError(f"position {at} is outside the documents (the model reads {self.x.shape[1]} positions)")
        return at

    def _replace_at(self, at):
        """`at` (default `query`) as a position where a change can reach the answer, or a clear error."""
        at = self._position(at)
        if at > self.query:
            raise ValueError(f"position {at} comes after the query ({self.query}): a write there cannot reach the "
                             f"answer, which the model predicts from position {self.query}")
        return at

    @torch.no_grad()
    def outputs(self, at=None):
        """{layer: (documents, heads, head size)}: each head's output at position `at` (default `query`) in every
        document, in the order of `ids`. Row d[i] of it is what a swap with `donors=d` writes into document i."""
        at = self._position(at)
        if at not in self._outputs:
            self._outputs[at] = head_outputs_at(self.model, self.x, at, self.batch_size)
        return self._outputs[at]

    @torch.no_grad()
    def means(self, at=None):
        """{layer: (heads, head size)}: each head's output at position `at` (default `query`), averaged over the
        documents. This is what a knock-out at `at` writes in place of the head's own output."""
        at = self._position(at)
        if at not in self._means:
            self._means[at] = {layer: out.mean(dim=0) for layer, out in self.outputs(at).items()}
        return self._means[at]

    def _donor_index(self, donors):
        d = torch.as_tensor(donors)
        if d.is_floating_point() or d.is_complex() or d.dtype == torch.bool:
            raise ValueError(f"donors must be whole-number document indices; got {d.dtype}")
        if d.shape != (self.n_docs,):
            raise ValueError(f"donors must hold one document index per document, shape ({self.n_docs},); "
                             f"got {tuple(d.shape)}")
        if self.n_docs and (int(d.min()) < 0 or int(d.max()) >= self.n_docs):
            raise ValueError(f"donor indices must lie in 0..{self.n_docs - 1}; got {int(d.min())}..{int(d.max())}")
        return d.to(device=self.x.device, dtype=torch.long)

    def _replacements(self, heads, at, replace, donors, values):
        """(heads, {layer: {head: what it writes}}), each entry (head size,) or (documents, head size)."""
        given = (replace != "mean") + (donors is not None) + (values is not None)
        if given > 1:
            raise ValueError("give one way to replace a head: replace='zero', donors= or values=")
        if values is not None:
            if not isinstance(values, Mapping):
                raise ValueError(f"values must be a dict {{(layer, head): tensor}}, such as {{(3, 5): v}} with v of "
                                 f"shape (head size,) or (documents, head size); got a {type(values).__name__}")
            keys = _checked(self.model, values.keys())
            if heads and heads != keys:
                raise ValueError(f"values are given for {[f'L{l}H{h}' for l, h in keys]} but the heads listed are "
                                 f"{[f'L{l}H{h}' for l, h in heads]}; list the same heads, or none")
            flat = {}
            for key, v in values.items():
                flat.setdefault(int(key[0]), {})[int(key[1])] = v
            out = {}
            for layer, head in keys:
                v = _replacement(flat, layer, head, self.model.blocks[layer].attn.head_dim).to(self.x.device)
                if v.dim() == 2 and v.shape[0] != self.n_docs:
                    raise ValueError(f"the values for L{layer}H{head} have {v.shape[0]} rows; give one per "
                                     f"document ({self.n_docs}) or a single vector")
                out.setdefault(layer, {})[head] = v
            return keys, out
        if replace not in REPLACE_MODES:
            raise ValueError(f"replace must be one of {REPLACE_MODES}; got {replace!r}")
        if donors is not None:
            donors = self._donor_index(donors)
        if not heads:
            return heads, {}
        if donors is not None:
            outs = self.outputs(at)
            return heads, {layer: {head: outs[layer][donors, head, :] for l, head in heads if l == layer}
                           for layer in {layer for layer, _ in heads}}
        if replace == "zero":
            return heads, {layer: {head: torch.zeros(self.model.blocks[layer].attn.head_dim, device=self.x.device)
                                   for l, head in heads if l == layer} for layer in {layer for layer, _ in heads}}
        means = self.means(at)
        return heads, {layer: {head: means[layer][head] for l, head in heads if l == layer}
                       for layer in {layer for layer, _ in heads}}

    def _for_batch(self, replacements, b):
        """The rows of per-document replacements that belong to batch b; one-for-all vectors as they are."""
        start = b * self.batch_size
        return {layer: {head: v if v.dim() == 1 else v[start:start + self.batch_size] for head, v in row.items()}
                for layer, row in replacements.items()}

    def _mlp_writes(self, mlps, at, replace, donors, values):
        """{layer: what its MLP writes at `at` instead}, each (d_model,) or (documents, d_model)."""
        mlps = _checked_mlps(self.model, mlps)
        if not mlps:
            return {}
        if values is not None:
            raise ValueError("values= gives heads their outputs; an MLP is replaced by its average, by "
                             "replace='zero' or by donors=")
        writes = {layer: write for layer, (_, write) in self._stream_at(at).items() if layer in mlps}
        if donors is not None:
            donors = self._donor_index(donors)
            return {layer: write[donors] for layer, write in writes.items()}
        if replace == "zero":
            return {layer: torch.zeros_like(write[0]) for layer, write in writes.items()}
        return {layer: write.mean(dim=0) for layer, write in writes.items()}

    @torch.no_grad()
    def log_probs(self, *heads, at=None, replace="mean", donors=None, values=None, mlps=(), shortcut=None):
        """(documents, vocabulary) log-probabilities (natural log, float64) of the byte after `query`, with the given
        (layer, head) pairs, and the MLPs of the layers in `mlps`, replaced at position `at` (default `query`, at
        most `query`) as `replace`, `donors` or `values` say (see the class); with none given, the model as it is.
        `shortcut=False` reruns the whole model even where the shortcut applies."""
        heads = _checked(self.model, heads)
        at = self._replace_at(at)
        heads, replacements = self._replacements(heads, at, replace, donors, values)
        writes = self._mlp_writes(mlps, at, replace, donors, values)
        size = self.batch_size

        def rows(b):                                     # the MLP writes that belong to batch b
            return {m: v if v.dim() == 1 else v[b * size:(b + 1) * size] for m, v in writes.items()}

        if not heads and not writes:
            logp = self._plain
        elif self.shortcut and shortcut is not False:
            lowest = min([layer for layer, _ in heads] + list(writes))
            logp = [torch.log_softmax(self._tail_logits(b, lowest, at, heads, self._for_batch(replacements, b),
                                                        mlps=rows(b)).double(), dim=-1)
                    for b in range(len(self._stored))]
        else:
            logp = []
            for b, x in enumerate(self._batches()):
                with KnockOut(self.model, heads, at, self._for_batch(replacements, b)), \
                        _MlpWrites(self.model, rows(b), at):
                    logp.append(torch.log_softmax(self.model(x)[0][:, self.query].double(), dim=-1))
        return torch.cat(logp)

    @torch.no_grad()
    def surprisal(self, *heads, at=None, replace="mean", donors=None, values=None, mlps=(), shortcut=None):
        """Mean surprisal (nats) of the answer byte with the given (layer, head) pairs, and the MLPs of the layers in
        `mlps`, replaced at position `at` (default `query`), by default knocked out (their average written instead);
        with none given, the model as it is. `replace`, `donors` and `values` are as in the class; `shortcut=False`
        reruns the whole model."""
        logp = self.log_probs(*heads, at=at, replace=replace, donors=donors, values=values, mlps=mlps,
                              shortcut=shortcut)
        answer = self.answer.to(logp.device)
        return float(-logp.gather(1, answer[:, None]).mean())

    def sweep(self, at=None, replace="mean", donors=None):
        """Every head replaced alone at `at` (default `query`), by default knocked out: {(layer, head): surprisal},
        layer then head."""
        return {(layer, head): self.surprisal((layer, head), at=at, replace=replace, donors=donors)
                for layer, block in enumerate(self.model.blocks) for head in range(block.attn.n_heads)}

    @torch.no_grad()
    def _stream_at(self, at):
        """{layer: (the residual stream entering the block, the block's MLP write)} at position `at`, each
        (documents, d_model), from one forward pass. Refuses a model whose blocks do not compute x + attn(ln1(x))
        then + mlp(...): the writes would not add up to the residual stream."""
        if at in self._streams:
            return self._streams[at]
        blocks = self.model.blocks
        if not all(hasattr(block, "ln1") and hasattr(block, "mlp") for block in blocks):
            raise ValueError("path_patch and mlps= need blocks with an `ln1` and an `mlp`, laid out as "
                             "x + attn(ln1(x)) then + mlp(ln2(x))")
        seen = {}

        def keep(layer, name, t):
            seen.setdefault((layer, name), []).append(t[:, at].clone())

        def taps(layer):                                 # the hooks return None, so they change nothing
            def block_in(_module, args):
                keep(layer, "in", args[0])

            def attn(_module, args, output):
                keep(layer, "attn", args[0])
                keep(layer, "attn_out", output)

            def mlp(_module, _args, output):
                keep(layer, "mlp", output)
            return block_in, attn, mlp

        handles = []
        for i, block in enumerate(blocks):
            block_in, attn, mlp = taps(i)
            handles.append(block.register_forward_pre_hook(block_in))
            handles.append(block.attn.register_forward_hook(attn))
            handles.append(block.mlp.register_forward_hook(mlp))
        try:
            for x in self._batches():
                self.model(x[:, : at + 1])
        finally:
            for handle in handles:
                handle.remove()
        part = {key: torch.cat(rows) for key, rows in seen.items()}
        gap = 0.0
        for i, block in enumerate(blocks):
            gap = max(gap, float((block.ln1(part[i, "in"]) - part[i, "attn"]).abs().max()))
            if i + 1 < len(blocks):
                after = part[i, "in"] + part[i, "attn_out"] + part[i, "mlp"]
                gap = max(gap, float((after - part[i + 1, "in"]).abs().max()))
        if gap > LAYOUT_TOLERANCE:
            raise ValueError(f"the model's blocks do not compute x + attn(ln1(x)) then + mlp(ln2(x)) (gap {gap:.1e}), "
                             f"so the writes of heads and MLPs do not add up to the residual stream path_patch reads")
        self._streams[at] = {i: (part[i, "in"], part[i, "mlp"]) for i in range(len(blocks))}
        return self._streams[at]

    @torch.no_grad()
    def path_patch(self, reader, at, donors, heads=(), mlps=(), residual=False, shortcut=None):
        """(documents, vocabulary) log-probabilities (natural log, float64) of the byte after `query` when only one
        thing changes: the value head `reader` = (layer, head) computes at position `at`. Its queries, keys and
        attention, every other head, and its own value at every other position are as usual.

        A head's value at `at` is computed from the residual stream there (through the block's `ln1`): the sum of
        everything written at `at` below the head's layer. Here, for document i with donor d = donors[i], it is
        computed from
        - `heads=[(layer, head), ...]` and `mlps=[layer, ...]`: the document's own residual stream at `at`, plus, for
          each head and MLP listed, what it writes at `at` in document d minus what it writes there in document i.
          A head's write is its output through the layer's output projection; an MLP's write is its output. All of
          them must sit in layers below the reader's, since only those writes reach what it reads.
        - `residual=True` (then list no heads or MLPs): document d's whole residual stream at `at`.

        This is a path patch: a donor's write reaches the reader's value at `at` directly, through no other
        component. With every document its own donor (donors[i] == i) it gives the model's own log-probabilities.
        `donors` is as for a swap (`Documents.donors` makes one); `at` lies between 0 and `query`. A single head may
        be given as `heads=(layer, head)` and a single MLP as `mlps=layer`. `shortcut=False` reruns the whole model
        even where the shortcut applies."""
        reader = _checked(self.model, [reader])[0]
        layer, head = reader
        at = self._replace_at(at)
        donors = self._donor_index(donors)
        if isinstance(heads, tuple) and len(heads) == 2 and all(isinstance(v, int) for v in heads):
            heads = [heads]
        heads = _checked(self.model, heads)
        mlps = _checked_mlps(self.model, mlps)
        if residual and (heads or mlps):
            raise ValueError("residual=True gives the reader the donor's whole residual stream; list no heads or "
                             "mlps with it")
        if not residual and not (heads or mlps):
            raise ValueError("list the heads or mlps whose writes the reader gets from the donor, or pass "
                             "residual=True")
        above = [f"L{l}H{h}" for l, h in heads if l >= layer] + [f"the MLP of layer {m}" for m in mlps if m >= layer]
        if above:
            raise ValueError(f"{', '.join(above)} cannot reach what L{layer}H{head} reads: list only heads and MLPs "
                             f"in layers below {layer}")
        stream = self._stream_at(at)
        own = stream[layer][0]                           # the residual stream entering the reader's block at `at`
        if residual:
            read = own[donors]
        else:
            delta = torch.zeros_like(own)
            outs = self.outputs(at) if heads else {}
            for l, h in heads:
                attn = self.model.blocks[l].attn
                write = outs[l][:, h] @ attn.proj.weight[:, h * attn.head_dim:(h + 1) * attn.head_dim].T
                delta += write[donors] - write
            for m in mlps:
                write = stream[m][1]
                delta += write[donors] - write
            read = own + delta
        block = self.model.blocks[layer]
        rows = _split_heads(block.attn, block.ln1(read)[:, None])[2][:, head, 0]      # (documents, head size)
        logp = []
        for b, x in enumerate(self._batches()):
            part = rows[b * self.batch_size:(b + 1) * self.batch_size]
            if self.shortcut and shortcut is not False:
                logits = self._tail_logits(b, layer, at, value=(layer, head, part))
            else:
                with _ValueSwap(self.model, layer, head, at, part):
                    logits = self.model(x)[0][:, self.query]
            logp.append(torch.log_softmax(logits.double(), dim=-1))
        return torch.cat(logp)


@torch.no_grad()
def mean_attention(model, x, batch_size=64):
    """Every head's attention averaged over documents of one length: (layers, heads, query position, key position).
    A[l, h, q, k] is how much layer l head h at position q attends to position k; each row sums to 1."""
    total = None
    for start in range(0, x.shape[0], batch_size):
        _, layers = _capture(model, x[start:start + batch_size])
        part = torch.stack([attention_weights(block.attn, attn_in).sum(dim=0)
                            for block, (_, attn_in, _) in zip(model.blocks, layers)])
        total = part if total is None else total + part
    return total / x.shape[0]


def top_keys(A, layer, head, query, k=3):
    """The k positions that layer `layer` head `head` attends to most from position `query`, as [(position,
    attention)], largest first. `A` is from `mean_attention`."""
    row = A[layer, head, query, : query + 1]
    values, positions = torch.topk(row, min(k, row.numel()))
    return [(int(p), float(v)) for v, p in zip(values, positions)]
