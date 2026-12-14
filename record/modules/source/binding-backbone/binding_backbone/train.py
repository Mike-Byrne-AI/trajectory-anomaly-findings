"""Train one of this release's models from scratch, with the recipe the shipped models were trained with.

    python -m binding_backbone.train mix --seed 1340 --out runs/mix_1340
    python -m binding_backbone.train one-gap-55 --seed 1340 --out runs/one-gap-55_1340

The recipe. The corpus is made from its seed (`binding_backbone.generate`) and split once: a fifth of the documents
is held out, chosen by a seed of its own (42) that `--seed` does not touch. The training documents are joined into
one stream of bytes with an empty line between them. Every step takes 16 windows of 256 bytes from random places in
that stream and the model predicts each next byte (AdamW, learning rate 3e-4, gradient norm clipped at 1.0). Every
200 steps the loss is measured on every window of the held-out stream, and the model that is saved is the state at
the lowest of those. The mix recipes run 6,000 steps and the one-gap 55 recipes 2,000.

`--seed` sets the model's first weights and the order of the windows, and nothing else.

Most of a run's time is the validation, which reads every window of the held-out stream each time: 155,650 windows
for a mix recipe and 41,142 for a one-gap recipe. `--val-batches N` reads only the first N batches. That changes which step is saved as the best
and leaves every training step as it was, since a validation pass takes the same single draw from the random stream
however many batches it reads.

The run writes `checkpoint.pt` (the layout `binding_backbone.load` reads), `losses.json` (the loss of every step
and of every validation) and `run_manifest.json` into `--out`.
"""
import argparse
import json
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from binding_backbone import generate
from binding_backbone.model import TinyTransformer
from binding_backbone.registry import run_metadata_sha256, sha256_of
from binding_backbone.tokenizer import CharTokenizer

SPLIT_SEED = 42
VAL_FRACTION = 0.2
SEPARATOR = "\n\n"                                   # between two documents in the stream
STEPS = {"mix": 6000, "mix-loose": 6000, "mix-keyg": 6000, "one-gap-55": 2000, "one-gap-55-loose": 2000}
MODEL = {"d_model": 192, "n_layers": 4, "n_heads": 6, "seq_len": 256}


class Windows(Dataset):
    """Every window of `seq_len` + 1 bytes of the documents joined by an empty line: item i is (the window's first
    `seq_len` bytes, the same bytes one place later), both as token ids."""

    def __init__(self, docs, seq_len=256):
        data = SEPARATOR.join(d["tokens"] for d in docs).encode("utf-8")
        if len(data) <= seq_len:
            raise ValueError(f"the stream has {len(data)} bytes, which is not more than one window of {seq_len}")
        self.tokens = torch.frombuffer(bytearray(data), dtype=torch.uint8)
        self.seq_len = seq_len
        self.names = [d["id"] for d in docs]

    def __len__(self):
        return len(self.tokens) - self.seq_len

    def __getitem__(self, i):
        chunk = self.tokens[i:i + self.seq_len + 1].long()
        return chunk[:-1], chunk[1:]


def split(docs, val_fraction=VAL_FRACTION, seed=SPLIT_SEED):
    """(the documents trained on, the documents held out), each in corpus order."""
    order = list(range(len(docs)))
    random.Random(seed).shuffle(order)
    held = set(order[:max(1, int(round(len(docs) * val_fraction)))])
    return [d for i, d in enumerate(docs) if i not in held], [d for i, d in enumerate(docs) if i in held]


@torch.no_grad()
def validation_loss(model, loader, device, batches=None):
    model.eval()
    total, count = 0.0, 0
    for i, (x, y) in enumerate(loader):
        if batches is not None and i >= batches:
            break
        _, loss = model(x.to(device), y.to(device))
        total += loss.item()
        count += 1
    model.train()
    return total / max(count, 1)


def train(docs, seed, steps, out=None, device=None, batch_size=16, lr=3e-4, grad_clip=1.0, val_every=200,
          val_batches=None, model_settings=None, log=print, recipe=None):
    """Train a model on `docs` (dicts with the keys id and tokens) and return a summary dict; with `out`, write the
    checkpoint, the losses and the run manifest there.

    The order of everything that draws a random number is the order of the research record's training loop, so on
    one machine and one build of PyTorch this function and that loop give the same weights (a test in the record
    holds them equal on a CPU). Across machines or PyTorch builds, equal weights are not to be expected."""
    settings = dict(MODEL, **(model_settings or {}))
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    trained_on, held_out = split(docs)
    train_set, val_set = Windows(trained_on, settings["seq_len"]), Windows(held_out, settings["seq_len"])
    model = TinyTransformer(vocab_size=CharTokenizer.VOCAB_SIZE, **settings).to(device)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, drop_last=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    log(f"{len(trained_on)} documents trained on, {len(held_out)} held out; {len(train_set):,} training windows, "
        f"{len(val_set):,} validation windows; {steps} steps on {device}")

    losses, val_losses = [], []
    best_loss, best_step, best_state = float("inf"), 0, None
    step, started, val_seconds = 0, time.perf_counter(), 0.0
    model.train()
    while step < steps:
        for x, y in train_loader:
            if step >= steps:
                break
            optimizer.zero_grad()
            _, loss = model(x.to(device), y.to(device))
            loss.backward()
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            losses.append(loss.item())
            step += 1
            if step % val_every == 0 or step == steps:
                t = time.perf_counter()
                value = validation_loss(model, val_loader, device, val_batches)
                val_seconds += time.perf_counter() - t
                val_losses.append((step, value))
                if value < best_loss:
                    best_loss, best_step = value, step
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                recent = sum(losses[-val_every:]) / min(val_every, len(losses))
                log(f"  step {step:6d}  train {recent:.4f}  validation {value:.4f}"
                    f"{'  (lowest so far)' if best_step == step else ''}  {time.perf_counter() - started:7.1f} s")
    seconds = time.perf_counter() - started
    summary = {"best_val_step": best_step, "best_val_loss": best_loss, "final_step": step, "seconds": seconds,
               "validation_seconds": val_seconds, "device": str(device)}
    if out is None:
        return dict(summary, model_state=best_state, config=model.config, train_losses=losses, val_losses=val_losses,
                    train_session_ids=train_set.names, val_session_ids=val_set.names)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    training = {"steps": steps, "batch_size": batch_size, "lr": lr, "grad_clip": grad_clip, "val_every": val_every,
                "val_batches": val_batches, "val_fraction": VAL_FRACTION}
    with open(out / "losses.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(dict(training, train_losses=losses, val_losses=val_losses, config=model.config,
                       best_val_step=best_step, best_val_loss=best_loss), f, indent=1)
    manifest = {
        "recipe": recipe, "config": model.config, "training": training,
        "seeds": {"seed": seed, "seed_role": "the model's first weights and the order of the windows",
                  "split_seed": SPLIT_SEED, "split_seed_role": "which documents are held out"},
        "data": {"documents": len(docs), "sha256_lf": generate.sha256(docs)},
        "result": summary, "torch_version": torch.__version__, "python_version": platform.python_version(),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    checkpoint_path = out / "checkpoint.pt"
    torch.save({"model_state": best_state, "config": model.config, "train_session_ids": train_set.names,
                "val_session_ids": val_set.names, "best_val_step": best_step, "best_val_loss": best_loss,
                "final_step": step, "run_metadata_sha256": run_metadata_sha256(manifest)}, checkpoint_path)
    manifest["checkpoint_sha256"] = sha256_of(checkpoint_path)
    with open(out / "run_manifest.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=1)
    log(f"saved {out / 'checkpoint.pt'}: the state at step {best_step}, validation loss {best_loss:.4f}; "
        f"{seconds:.0f} s, of which {val_seconds:.0f} s validation")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train one of this release's models from scratch.")
    ap.add_argument("recipe", choices=sorted(STEPS))
    ap.add_argument("--seed", type=int, required=True, help="the model's first weights and the order of the windows")
    ap.add_argument("--out", required=True, help="a folder for checkpoint.pt, losses.json and run_manifest.json")
    ap.add_argument("--steps", type=int, default=None, help="default: the recipe's (6,000 for a mix, 2,000 for one gap)")
    ap.add_argument("--device", default=None, help="cpu or cuda; default: cuda when PyTorch finds one")
    ap.add_argument("--val-batches", type=int, default=None,
                    help="read only the first N batches of the held-out stream at each validation (default: all)")
    ap.add_argument("--force", action="store_true", help="write into a folder that is not empty")
    a = ap.parse_args(argv)
    if a.steps is not None and a.steps < 0:
        ap.error(f"--steps is {a.steps}; a run cannot take fewer than no steps")
    out = Path(a.out)
    if out.exists() and any(out.iterdir()) and not a.force:
        ap.error(f"{a.out} exists and is not empty; pass --force to write into it, or name another folder")
    train(generate.documents(a.recipe), a.seed, a.steps or STEPS[a.recipe], out=out, device=a.device,
          val_batches=a.val_batches, recipe=a.recipe)
    return 0


if __name__ == "__main__":
    sys.exit(main())
