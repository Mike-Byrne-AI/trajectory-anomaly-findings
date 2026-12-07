"""Hashed TF-IDF with word and character n-gram analyzers, numpy only.

Two analyzers, because they see different things: the WORD analyzer tokenises on ``\\w+`` and so drops
punctuation (braces, colons, slashes, quotes), which is often where structure lives in logs and JSON; the CHAR
analyzer keeps it. Both lowercase by default.

Hashing: token -> ``zlib.crc32(f"{seed}:{token}")`` -> column ``h % dim``. Stable across processes and
platforms; collisions are accepted (feature hashing).

TF-IDF follows scikit-learn's conventions: sublinear tf ``1 + log(count)``; smooth idf
``log((1 + N) / (1 + df)) + 1``; rows scaled to unit L2 length after weighting. Fit the document frequencies
on the TRAINING rows of each fold only (``document_frequency(store, train_rows)``): fitting them on all rows
lets the held-out fold leak into the features.

Storage: ``CsrStore`` writes hashed count rows into three binary files on disk (``<name>.indptr.bin`` int64,
``<name>.indices.bin`` int32, ``<name>.data.bin`` float32) plus ``<name>.meta.json``, so the rows never have to
fit in memory together; it reads them back as numpy memmaps and serves row batches. ``transform_rows`` applies
one fold's idf to a batch on the fly.
"""

import collections
import json
import math
import operator
import re
import zlib
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

_WORD_RE = re.compile(r"\w+", re.UNICODE)


# ---------------------------------------------------------------- analyzers


def word_tokens(text: str, lowercase: bool = True) -> List[str]:
    """The ``\\w+`` runs of a text (punctuation dropped)."""
    return _WORD_RE.findall(text.lower() if lowercase else text)


def word_ngrams(tokens: Sequence[str], n_range: Tuple[int, int] = (1, 2)) -> List[str]:
    """Every run of lo .. hi consecutive tokens, joined by a space."""
    lo, hi = n_range
    out = []
    for n in range(lo, hi + 1):
        out.extend(" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1))
    return out


def char_ngrams(text: str, n_range: Tuple[int, int] = (3, 5), lowercase: bool = True) -> List[str]:
    """Every run of lo .. hi consecutive characters (spaces and punctuation kept)."""
    t = text.lower() if lowercase else text
    lo, hi = n_range
    out = []
    for n in range(lo, hi + 1):
        out.extend(t[i:i + n] for i in range(len(t) - n + 1))
    return out


def analyze(text: str, analyzer: str, n_range: Tuple[int, int], lowercase: bool = True) -> List[str]:
    """The n-grams of one text under the "word" or "char" analyzer."""
    try:
        lo, hi = (operator.index(v) for v in n_range)
    except (TypeError, ValueError):
        lo = hi = 0
    if not 1 <= lo <= hi:
        raise ValueError(f"n_range must be two whole numbers with 1 <= low <= high, got {n_range!r}")
    if analyzer == "word":
        return word_ngrams(word_tokens(text, lowercase), n_range)
    if analyzer == "char":
        return char_ngrams(text, n_range, lowercase)
    raise ValueError(f"unknown analyzer {analyzer!r} (want 'word' or 'char')")


# ---------------------------------------------------------------- hashing


def hash_token(token: str, dim: int, seed: int = 0) -> int:
    """The column of one token: crc32 of "seed:token" in UTF-8, modulo dim."""
    return zlib.crc32(f"{seed}:{token}".encode("utf-8")) % dim


def hashed_counts(tokens: Iterable[str], dim: int, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Sorted unique hashed columns (int32) and their counts (float32) for one document. Each distinct token is
    hashed once, its CRC continued from that of the "seed:" prefix: the same columns as `hash_token` (tested)."""
    counts = collections.Counter(tokens)
    if not counts:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32)
    prefix = zlib.crc32(f"{seed}:".encode("utf-8"))
    cols = np.fromiter((zlib.crc32(t.encode("utf-8"), prefix) % dim for t in counts), dtype=np.int64,
                       count=len(counts))
    uniq, inverse = np.unique(cols, return_inverse=True)
    n = np.bincount(inverse, weights=np.fromiter(counts.values(), dtype=np.int64, count=len(counts)))
    return uniq.astype(np.int32), n.astype(np.float32)


# ---------------------------------------------------------------- on-disk CSR store


class CsrStore:
    """Append-only on-disk CSR of hashed TF counts; reopen in read mode for memmapped row batches."""

    def __init__(self, directory, name: str, dim: Optional[int] = None, mode: str = "w", meta: Optional[dict] = None):
        self.dir = Path(directory)
        self.name = name
        self.mode = mode
        self._p = {k: self.dir / f"{name}.{k}.bin" for k in ("indptr", "indices", "data")}
        self._meta_path = self.dir / f"{name}.meta.json"
        if mode == "w":
            if dim is None:
                raise ValueError("dim is required in write mode")
            self.dir.mkdir(parents=True, exist_ok=True)
            self.dim = int(dim)
            self.meta = dict(meta or {})
            self._fi = open(self._p["indices"], "wb")
            self._fd = open(self._p["data"], "wb")
            self._indptr = [0]
            self.nnz = 0
            self.indices = self.data = self.indptr = None
        elif mode == "r":
            m = json.loads(self._meta_path.read_text(encoding="utf-8"))
            self.dim, self.nnz, self.meta = int(m["dim"]), int(m["nnz"]), m.get("meta", {})
            self.indptr = np.memmap(self._p["indptr"], dtype=np.int64, mode="r")
            self.indices = np.memmap(self._p["indices"], dtype=np.int32, mode="r") if self.nnz else np.zeros(0, np.int32)
            self.data = np.memmap(self._p["data"], dtype=np.float32, mode="r") if self.nnz else np.zeros(0, np.float32)
        else:
            raise ValueError("mode must be 'w' or 'r'")

    # -- write side
    def append(self, cols: np.ndarray, vals: np.ndarray) -> int:
        if self.mode != "w":
            raise RuntimeError("store opened read-only")
        cols = np.asarray(cols, dtype=np.int32)
        vals = np.asarray(vals, dtype=np.float32)
        if cols.shape != vals.shape:
            raise ValueError("cols and vals must align")
        cols.tofile(self._fi)
        vals.tofile(self._fd)
        self.nnz += int(cols.size)
        self._indptr.append(self.nnz)
        return len(self._indptr) - 2

    def finalize(self) -> "CsrStore":
        if self.mode != "w":
            return self
        self._fi.close()
        self._fd.close()
        np.asarray(self._indptr, dtype=np.int64).tofile(self._p["indptr"])
        self._meta_path.write_text(json.dumps({"dim": self.dim, "nnz": self.nnz, "n_rows": len(self._indptr) - 1,
                                               "meta": self.meta}, indent=1, sort_keys=True), encoding="utf-8")
        return CsrStore(self.dir, self.name, mode="r")

    # -- read side
    @property
    def n_rows(self) -> int:
        return (len(self.indptr) - 1) if self.indptr is not None else len(self._indptr) - 1

    def row(self, i: int) -> Tuple[np.ndarray, np.ndarray]:
        s, e = int(self.indptr[i]), int(self.indptr[i + 1])
        return np.asarray(self.indices[s:e]), np.asarray(self.data[s:e])

    def rows(self, row_ids: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Local CSR (indptr, indices, data) for the given rows, in the given order."""
        ids = np.asarray(row_ids, dtype=np.int64)
        starts = self.indptr[ids]
        ends = self.indptr[ids + 1]
        lens = ends - starts
        indptr = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        if indptr[-1] == 0:
            return indptr, np.zeros(0, np.int32), np.zeros(0, np.float32)
        take = gather_index(starts, lens, indptr)
        return indptr, np.asarray(self.indices[take]), np.asarray(self.data[take])


def gather_index(starts: np.ndarray, lens: np.ndarray, indptr: np.ndarray) -> np.ndarray:
    """The positions starts[r] .. starts[r] + lens[r] - 1 of every row r, concatenated in row order (int64), where
    indptr is the running total of lens starting at 0. The same array as concatenating one arange per row,
    without a Python loop."""
    total = int(indptr[-1])
    return np.repeat(np.asarray(starts, dtype=np.int64) - indptr[:-1], lens) + np.arange(total, dtype=np.int64)


# ---------------------------------------------------------------- idf + transform


def document_frequency(store: CsrStore, row_ids: Sequence[int], batch: int = 4096) -> np.ndarray:
    """Per-column document frequency over the given rows (each row's columns are unique by construction)."""
    df = np.zeros(store.dim, dtype=np.int64)
    ids = np.asarray(row_ids, dtype=np.int64)
    for k in range(0, len(ids), batch):
        _ip, cols, _d = store.rows(ids[k:k + batch])
        if cols.size:
            df += np.bincount(cols, minlength=store.dim)
    return df


def idf_from_df(df: np.ndarray, n_docs: int) -> np.ndarray:
    """Smooth idf, log((1 + n_docs) / (1 + df)) + 1, as float32."""
    return (np.log((1.0 + n_docs) / (1.0 + df.astype(np.float64))) + 1.0).astype(np.float32)


def transform_rows(indptr: np.ndarray, indices: np.ndarray, data: np.ndarray, idf: np.ndarray,
                   sublinear: bool = True) -> np.ndarray:
    """Apply sublinear tf, idf weighting and per-row L2 normalisation to a local CSR batch; returns new data."""
    if data.size == 0:
        return data.astype(np.float32)
    tf = (1.0 + np.log(data.astype(np.float64))) if sublinear else data.astype(np.float64)
    vals = tf * idf[indices].astype(np.float64)
    row_of = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
    norms = np.sqrt(np.bincount(row_of, weights=vals * vals, minlength=len(indptr) - 1))
    norms[norms == 0] = 1.0
    return (vals / norms[row_of]).astype(np.float32)


def vectorize_text(text: str, analyzer: str, n_range: Tuple[int, int], dim: int, seed: int = 0,
                   lowercase: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """(sorted unique columns, their counts) of one text: the row to append to a `CsrStore`."""
    return hashed_counts(analyze(text, analyzer, n_range, lowercase), dim, seed)


def l2_norms_check(indptr: np.ndarray, data: np.ndarray) -> np.ndarray:
    """The L2 length of every row of a local CSR batch (1.0 after `transform_rows`, 0.0 for an empty row)."""
    row_of = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
    return np.sqrt(np.bincount(row_of, weights=data.astype(np.float64) ** 2, minlength=len(indptr) - 1))
