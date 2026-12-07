"""A small decoder-only transformer for byte-level language modelling.

Default config (about 1.9M parameters):
  vocab_size=257, d_model=192, n_layers=4, n_heads=6, seq_len=256

Architecture: a standard pre-LayerNorm transformer with learned positional
embeddings, a GELU MLP, and tied input/output embeddings. Deliberately plain:
no rotary embeddings, RMSNorm or SwiGLU.

Calling the model on a LongTensor of ids of shape (B, T), T <= seq_len, returns
(logits of shape (B, T, vocab_size), loss or None); row t of the logits is the
prediction for token t + 1 from tokens 0..t. A classification head
(`classify=True`, `forward_classify_at`) and a hidden-state read-out
(`forward_hidden_at`) are there for probing experiments; the language-model
path does not use them.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


ATTN_IMPLS = ("manual", "fused")


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, seq_len: int, dropout: float = 0.0,
                 attn_impl: str = "manual"):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} not divisible by n_heads={n_heads}")
        if attn_impl not in ATTN_IMPLS:
            raise ValueError(f"attn_impl must be one of {ATTN_IMPLS}; got {attn_impl!r}")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout
        self.attn_impl = attn_impl
        if attn_impl == "manual":
            # Causal mask, registered as buffer so it moves with the model
            mask = torch.tril(torch.ones(seq_len, seq_len)).view(1, 1, seq_len, seq_len)
            self.register_buffer("mask", mask)
        else:
            # The fused kernel builds causality itself, so no (T, T) buffer (64 MB per layer at T = 4096).
            self.register_buffer("mask", None)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # The causal mask is a deterministic function of seq_len, so a checkpoint loads into either implementation:
        # a manual checkpoint's mask is ignored by a fused model; a fused checkpoint (no mask) gets the fresh one.
        key = prefix + "mask"
        if self.attn_impl == "fused":
            state_dict.pop(key, None)
        elif key not in state_dict:
            state_dict[key] = self.mask
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x)  # (B, T, 3C)
        q, k, v = qkv.chunk(3, dim=-1)  # each (B, T, C)
        # Reshape for multi-head: (B, T, n_heads, head_dim) then transpose
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        if self.attn_impl == "fused":
            # PyTorch's fused kernel. Same math as the manual path; the logits agree to floating-point rounding
            # (about 1e-6, tested to 1e-5), not bit for bit. Dropout draws a different random stream than the manual
            # path, so training with dropout is not bit-reproducible across the two implementations.
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
            )
            y = y.transpose(1, 2).contiguous().view(B, T, C)
            return self.proj(y)
        # Scaled dot-product attention
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = F.dropout(att, p=self.dropout, training=self.training)
        y = att @ v  # (B, n_heads, T, head_dim)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff, bias=False)
        self.fc2 = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(F.gelu(self.fc1(x))))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, seq_len: int, dropout: float = 0.0,
                 attn_impl: str = "manual"):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, seq_len, dropout, attn_impl)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, 4 * d_model, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyTransformer(nn.Module):
    """Decoder-only transformer. `attn_impl` is "manual" (an explicit masked softmax) or "fused"
    (torch.nn.functional.scaled_dot_product_attention, faster and lighter on long windows); a checkpoint saved
    with either loads into either. `num_classes` sizes the optional classification head only."""

    def __init__(
        self,
        vocab_size: int = 257,
        d_model: int = 192,
        n_layers: int = 4,
        n_heads: int = 6,
        seq_len: int = 256,
        dropout: float = 0.0,
        num_classes: int = 1,
        attn_impl: str = "manual",
    ):
        super().__init__()
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.num_classes = num_classes
        self.attn_impl = attn_impl

        # The constructor arguments, saved with a checkpoint so that TinyTransformer(**config) rebuilds the model.
        self.config = {
            "vocab_size": vocab_size,
            "d_model": d_model,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "seq_len": seq_len,
            "dropout": dropout,
            "num_classes": num_classes,
        }
        # attn_impl is stored only when it is not the default, so a config written under the defaults is unchanged
        # from before the option existed; a config without the key loads as "manual" through the constructor default.
        if attn_impl != "manual":
            self.config["attn_impl"] = attn_impl

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, seq_len, dropout, attn_impl) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        # Optional classification head, used only by classify=True and forward_classify_at. With num_classes=1 it
        # produces a single logit for binary cross-entropy; with num_classes>=2, logits over classes for
        # cross-entropy. Every checkpoint holds it, so it stays even when unused.
        self.classifier_head = nn.Linear(d_model, num_classes)

        # Tie weights between input embedding and output projection
        self.head.weight = self.tok_emb.weight

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        # parameters() deduplicates tied weights by tensor identity, so this
        # is correct (head.weight aliases tok_emb.weight).
        return sum(p.numel() for p in self.parameters())

    @classmethod
    def load_pretrained(
        cls, checkpoint_path: str, device: str = "cpu", weights_only: bool = False
    ) -> "TinyTransformer":
        """Build a model from a saved checkpoint's config and load its weights.

        The checkpoint is a dict with "config" (this class's constructor arguments) and "model_state" (a
        state_dict), as written by torch.save({"config": model.config, "model_state": model.state_dict(), ...}).

        weights_only=False (the default, kept for checkpoints that store other Python objects beside the
        weights) lets torch.load run code stored in the file: use it only on a checkpoint you made yourself.
        Pass weights_only=True for a file from anywhere else.
        """
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=weights_only)
        if "config" not in ckpt or "model_state" not in ckpt:
            raise ValueError(
                f"Checkpoint {checkpoint_path} missing 'config' or 'model_state'. "
                f"Keys present: {sorted(ckpt.keys())}"
            )
        model = cls(**ckpt["config"])
        model.load_state_dict(ckpt["model_state"])
        return model.to(device)

    def freeze_lm_backbone(self) -> None:
        """Freeze every parameter except the classifier head, to train a probe on frozen features. Idempotent."""
        for p in self.parameters():
            p.requires_grad = False
        for p in self.classifier_head.parameters():
            p.requires_grad = True

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        classify: bool = False,
        pad_token_id: int = 256,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run the transformer.

        LM mode (classify=False, default): returns (lm_logits (B, T, vocab),
        cross_entropy_loss or None). `targets` is shape (B, T) of next-token ids.

        Classify mode (classify=True): mean-pools hidden states over non-pad
        positions (pad_token_id, default 256 = CharTokenizer.PAD_ID), applies
        the classification head, and returns (pooled_logits (B, num_classes),
        loss or None).
          - num_classes=1: loss is binary cross-entropy on the single logit;
            targets is (B,) float labels in {0, 1}.
          - num_classes>=2: loss is cross-entropy over class logits; targets is
            (B,) long labels in [0, num_classes).
        """
        B, T = idx.shape
        if T > self.seq_len:
            raise ValueError(f"Sequence length {T} exceeds max {self.seq_len}")

        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)  # broadcasts pos across batch
        x = self.drop(x)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)

        if classify:
            mask = (idx != pad_token_id).unsqueeze(-1).to(x.dtype)  # (B, T, 1)
            denom = mask.sum(dim=1).clamp(min=1.0)  # (B, 1); guards all-pad rows
            pooled = (x * mask).sum(dim=1) / denom  # (B, d_model)
            cls_logits = self.classifier_head(pooled)  # (B, num_classes)
            cls_loss = None
            if targets is not None:
                if self.num_classes == 1:
                    cls_loss = F.binary_cross_entropy_with_logits(
                        cls_logits.squeeze(-1), targets.float()
                    )
                else:
                    cls_loss = F.cross_entropy(cls_logits, targets.long())
            return cls_logits, cls_loss

        logits = self.head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )

        return logits, loss

    def forward_classify_at(
        self,
        idx: torch.Tensor,
        positions: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        pad_token_id: int = 256,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Apply the classification head to the hidden state AT one given position per row, instead of
        mean-pooling over non-pad positions. `positions` is a (B,) long tensor: the read-out index for each row.

        For probes that ask whether something is linearly readable at one position of a frozen model. Returns
        (cls_logits (B, num_classes), loss or None), with the same losses as `classify=True`: binary
        cross-entropy for num_classes == 1, cross-entropy otherwise. `pad_token_id` is accepted for signature
        parity with `forward` but unused (a single position is gathered, not a pad-masked pool).
        """
        B, T = idx.shape
        if T > self.seq_len:
            raise ValueError(f"Sequence length {T} exceeds max {self.seq_len}")
        if positions.shape != (B,):
            raise ValueError(
                f"positions must be shape ({B},), got {tuple(positions.shape)}"
            )
        if torch.any(positions < 0) or torch.any(positions >= T):
            raise ValueError(
                f"positions must be in [0, T={T}); "
                f"got min={int(positions.min())} max={int(positions.max())}"
            )

        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        x = self.drop(x)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)  # (B, T, d_model)

        # Gather the hidden vector at positions[b] for each row b (not a mean-pool).
        # Under the causal mask x[b, p, :] depends only on row b's tokens up to p.
        batch_idx = torch.arange(B, device=idx.device)
        pooled_at = x[batch_idx, positions]  # (B, d_model)
        cls_logits = self.classifier_head(pooled_at)  # (B, num_classes)
        cls_loss = None
        if targets is not None:
            if self.num_classes == 1:
                cls_loss = F.binary_cross_entropy_with_logits(
                    cls_logits.squeeze(-1), targets.float()
                )
            else:
                cls_loss = F.cross_entropy(cls_logits, targets.long())
        return cls_logits, cls_loss

    def forward_hidden_at(
        self,
        idx: torch.Tensor,
        positions: torch.Tensor,
        *,
        pad_token_id: int,
    ) -> torch.Tensor:
        """The final hidden state (after ``ln_f``) AT given positions: (B, d_model), for frozen-feature probes.

        The same trunk as ``forward_classify_at`` (embeddings -> blocks -> ln_f, then a gather, never a mean-pool),
        so ``classifier_head(forward_hidden_at(...))`` equals ``forward_classify_at``'s logits exactly.
        ``pad_token_id`` is REQUIRED and the batch must not contain it: the pad id never occurs in training text, so
        its input embedding is untrained, and under the causal mask every later token would attend to it. Batch
        equal-length inputs instead of padding (256 is CharTokenizer's pad id).
        """
        B, T = idx.shape
        if T > self.seq_len:
            raise ValueError(f"Sequence length {T} exceeds max {self.seq_len}")
        if positions.shape != (B,):
            raise ValueError(f"positions must be shape ({B},), got {tuple(positions.shape)}")
        if torch.any(positions < 0) or torch.any(positions >= T):
            raise ValueError(
                f"positions must be in [0, T={T}); got min={int(positions.min())} max={int(positions.max())}"
            )
        if bool((idx == pad_token_id).any()):
            raise ValueError(
                f"pad id {pad_token_id} present in the batch: its embedding is untrained and later tokens would "
                f"attend to it - batch equal-length tails instead of padding"
            )

        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        x = self.drop(x)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)  # (B, T, d_model)
        batch_idx = torch.arange(B, device=idx.device)
        return x[batch_idx, positions]  # (B, d_model)
