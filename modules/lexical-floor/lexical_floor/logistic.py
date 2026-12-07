"""Logistic regressions on the CPU, deterministic for a fixed thread count.

1. ``fit_logistic_dense(X, y, iters=800, lr=0.5, l2=0.0)`` / ``score_dense``: standardise the columns
   (population standard deviation, a constant column left as is), start from zero, run full-batch gradient
   descent with a fixed step, plus an optional L2 penalty on the weights (not the bias). The vectorised twin of
   ``_fit_logistic`` in the folder's ``tests/probe_baselines.py``, which is pure Python: with ``l2=0.0`` the two agree
   to about 1e-6
   (tested). A FIXED-STEP fit: on correlated features with a thousand columns or more it stops short of the
   optimum, which reads as "the features hold nothing" when the fit is what failed. Use (3) there. Needs torch.
2. ``fit_logistic_sparse(batches, dim, n_rows, l2, max_iter, backend=...)`` / ``score_sparse_batches``: L-BFGS
   (strong Wolfe line search) on a dense weight vector over sparse CSR row batches, mean binary cross-entropy +
   0.5 * l2 * |w|^2 (weights only), zero start, float32 weights. The usual TF-IDF + logistic set-up. Two backends:
   ``"numpy"`` (the default) needs numpy only: it is torch's ``torch.optim.LBFGS`` ported step for step (the
   two-loop update, the first step's length, the stopping rules, the strong Wolfe line search with cubic
   interpolation, the same constants). Its arithmetic rounds differently (torch fuses multiply-adds and sums in
   other orders), so the two agree closely, not bit for bit: given the same loss and gradient they took the same
   iterations and evaluations (tested), and on the public benchmark their out-of-fold logits differed by at most
   2.7e-3. Its sums run in an order fixed by the data, so the same batches give the same weights whatever
   ``threads`` is. It fits only the columns that occur in its rows: a weight no row touches starts at zero and
   never moves, so those are left out of the work and returned as zeros, which on a small set is most of the
   run time. ``"torch"`` runs ``torch.optim.LBFGS`` itself and needs torch. By default
   the batches are read once and kept (numpy: their columns and values, 12 bytes per stored value; torch: with
   their transposes, 24 bytes, because autograd would rebuild the transpose on every pass); ``cache=False``, or
   a cache that cannot get its memory, streams them on every pass instead, with bit-identical weights. Scores
   are probabilities, or logits with ``logits=True`` (rank on those: see ``score_sparse_batches``).
3. ``fit_logistic_lbfgs(X, y, l2)`` / ``score_dense_logit``: a converged dense L2 logistic, L-BFGS in float64
   on standardised features. Choose ``l2`` inside the training folds, never on the evaluation fold. Scores are
   raw logits (no ties from a saturated sigmoid). The fit needs torch; ``score_dense_logit`` needs numpy only.

The ported L-BFGS is a translation of PyTorch's code. Its section below is marked, and PyTorch's copyright
notice and licence for it are in the file NOTICE beside this module, which installs with the package.

Importing this module imports no torch and changes nothing global; the functions that need torch import it
when called and say how to install it when it is missing. The number of CPU threads torch uses changes the
order of floating point sums, so the last digits of a torch fit can differ between machines;
``limit_threads(n)`` caps it for a block and restores the caller's setting afterwards.
"""

import contextlib
import operator
import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable, List, Sequence, Tuple

import numpy as np

BACKENDS = ("numpy", "torch")
DEFAULT_BACKEND = "numpy"


class BackendError(ImportError):
    """The torch backend was asked for and torch cannot be imported."""


def require_torch(what=None):
    """torch, imported now; a BackendError (an ImportError) that says how to install it when it cannot be. `what`
    names a function that has no numpy path, so its message does not point to one."""
    try:
        import torch
    except (ImportError, OSError) as e:          # OSError: a torch whose libraries fail to load
        if what:
            raise BackendError(f"{what} needs torch, which cannot be imported here ({e}). Install it with "
                               f"python -m pip install torch") from None
        raise BackendError(f"the torch backend needs torch, which cannot be imported here ({e}). Install it with "
                           f"python -m pip install torch, or use the numpy backend (the default)") from None
    return torch


def check_backend(backend):
    """The backend name: "numpy" or "torch"; None means the default ("numpy"). Anything else is a ValueError."""
    backend = DEFAULT_BACKEND if backend is None else backend
    if not isinstance(backend, str) or backend not in BACKENDS:
        raise ValueError(f"backend must be 'numpy' or 'torch', got {backend!r}")
    return backend


@contextlib.contextmanager
def limit_threads(n: int):
    """Run the block with torch on at most `n` CPU threads (never more than it had), then restore the setting.
    Needs torch."""
    torch = require_torch("limit_threads")
    before = torch.get_num_threads()
    torch.set_num_threads(max(1, min(int(n), before)))
    try:
        yield
    finally:
        torch.set_num_threads(before)


def fit_logistic_dense(X: Sequence[Sequence[float]], y: Sequence[float], iters: int = 800, lr: float = 0.5,
                       l2: float = 0.0):
    """Fixed-step logistic on standardised columns -> (w, b, means, stds) as lists. See (1) in the module notes.
    Needs torch."""
    torch = require_torch("fit_logistic_dense")
    Xt = torch.as_tensor(np.asarray(X, dtype=np.float64))
    yt = torch.as_tensor(np.asarray(y, dtype=np.float64))
    if Xt.ndim != 2 or Xt.shape[0] != yt.shape[0] or Xt.shape[0] == 0:
        raise ValueError("X must be (n, d) with n == len(y) > 0")
    if not (torch.isfinite(Xt).all() and torch.isfinite(yt).all()):
        raise ValueError("fit_logistic_dense: non-finite input (NaN or inf); fix it upstream")
    n, d = Xt.shape
    means = Xt.mean(dim=0)
    stds = ((Xt - means) ** 2).mean(dim=0).sqrt()
    stds = torch.where(stds == 0, torch.ones_like(stds), stds)
    Xs = (Xt - means) / stds
    w = torch.zeros(d, dtype=torch.float64)
    b = torch.zeros((), dtype=torch.float64)
    for _ in range(iters):
        p = torch.sigmoid(b + Xs @ w)
        err = p - yt
        gw = Xs.T @ err / n + l2 * w
        gb = err.mean()
        w = w - lr * gw
        b = b - lr * gb
    return w.tolist(), float(b), means.tolist(), stds.tolist()


def score_dense(X: Sequence[Sequence[float]], model) -> List[float]:
    """Probabilities from a `fit_logistic_dense` model. Needs torch."""
    torch = require_torch("score_dense")
    w, b, means, stds = model
    Xt = torch.as_tensor(np.asarray(X, dtype=np.float64))
    if not torch.isfinite(Xt).all():
        raise ValueError("score_dense: non-finite features")
    Xs = (Xt - torch.as_tensor(means, dtype=torch.float64)) / torch.as_tensor(stds, dtype=torch.float64)
    return torch.sigmoid(b + Xs @ torch.as_tensor(w, dtype=torch.float64)).tolist()


def fit_logistic_lbfgs(X: np.ndarray, y: np.ndarray, l2: float, max_iter: int = 1000, history_size: int = 20):
    """Converged L2 logistic -> (w, b, means, stds) as float64 numpy; standardisation = population std, 0 -> 1.
    Needs torch."""
    torch = require_torch("fit_logistic_lbfgs")
    Xt = torch.as_tensor(np.asarray(X, dtype=np.float64))
    yt = torch.as_tensor(np.asarray(y, dtype=np.float64))
    if Xt.ndim != 2 or Xt.shape[0] != yt.shape[0] or Xt.shape[0] == 0:
        raise ValueError("X must be (n, d) with n == len(y) > 0")
    if not (torch.isfinite(Xt).all() and torch.isfinite(yt).all()):
        raise ValueError("fit_logistic_lbfgs: non-finite input")
    means = Xt.mean(dim=0)
    stds = ((Xt - means) ** 2).mean(dim=0).sqrt()
    stds = torch.where(stds == 0, torch.ones_like(stds), stds)
    A = (Xt - means) / stds
    w = torch.zeros(A.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, tolerance_grad=1e-9, tolerance_change=1e-12,
                            history_size=history_size, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(A @ w + b, yt) + 0.5 * l2 * (w @ w)
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy().copy(), float(b.detach()), means.numpy(), stds.numpy()


def score_dense_logit(X: np.ndarray, model) -> np.ndarray:
    """Logits from a `fit_logistic_lbfgs` model."""
    w, b, means, stds = model
    Xs = (np.asarray(X, dtype=np.float64) - means) / stds
    if not np.isfinite(Xs).all():
        raise ValueError("score_dense_logit: non-finite features")
    return Xs @ w + b


Batch = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]   # (indptr, indices, data, y) for one row batch


def fit_logistic_sparse(batches: Callable[[], Iterable[Batch]], dim: int, n_rows: int, l2: float = 1e-4,
                        max_iter: int = 100, history_size: int = 20, tol_grad: float = 1e-7, cache: bool = True,
                        backend: str = None, threads: int = None, info: dict = None):
    """L-BFGS logistic over sparse row batches -> (w, b): w the float32 weights of length `dim` (a numpy array
    with backend "numpy", a torch tensor with backend "torch"), b a float.

    `batches()` must return a FRESH iterable of (indptr, indices, data, y) batches on every call (L-BFGS reads
    the data many times); `n_rows` is the total row count over all batches, the loss is averaged over it.

    `backend`: "numpy" (the default, None) or "torch"; see (2) in the module notes. `threads` (numpy only, default
    up to 8): how many threads share the work; the weights do not depend on it. `info`, a dict, receives the
    iterations and function evaluations L-BFGS used (n_iter, func_evals).

    With `cache=True` (the default) the batches are read once and kept, which makes each pass faster: numpy keeps
    12 bytes per stored value (an 8-byte index and a float32 value), torch 24 (an int64 index and a float32
    value, for the batch and again for its transpose). If that memory cannot be had, the fit streams the batches on every
    pass instead. Both ways give bit-identical weights (tested); `cache=False` always streams."""
    if n_rows <= 0:
        raise ValueError("n_rows must be > 0")
    if check_backend(backend) == "torch":
        return _fit_sparse_torch(batches, dim, n_rows, l2, max_iter, history_size, tol_grad, cache, info)
    return _fit_sparse_numpy(batches, dim, n_rows, l2, max_iter, history_size, tol_grad, cache,
                             _thread_count(threads), info)


def score_sparse_batches(batches: Iterable[Tuple[np.ndarray, np.ndarray, np.ndarray]], model, dim: int,
                         logits: bool = False) -> np.ndarray:
    """Probabilities (float32) for (indptr, indices, data) batches, from a `fit_logistic_sparse` model of
    either backend (a numpy model is scored with numpy, a torch model with torch); with `logits=True` the raw
    logits instead. Rank on the logits: torch's float32 sigmoid can round equal logits to different last bits
    by their position in a batch, and a sigmoid saturates to 1.0, so probabilities can break true ties and make
    false ones."""
    w, b = model
    out = []
    if isinstance(w, np.ndarray):
        for indptr, indices, data in batches:
            z = _np_logits(indptr, indices, data, w, b)
            out.append(z if logits else (0.5 * (1.0 + np.tanh(0.5 * z.astype(np.float64)))).astype(np.float32))
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)
    torch = require_torch()
    with torch.no_grad():
        for indptr, indices, data in batches:
            X = _csr(indptr, indices, data, dim)
            z = (X @ w.unsqueeze(1)).squeeze(1) + b
            out.append((z if logits else torch.sigmoid(z)).numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def _thread_count(threads):
    if threads is None:
        return max(1, min(8, os.cpu_count() or 1))
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError(f"threads must be a whole number of at least 1, got {threads!r}")
    return threads


# ---------------------------------------------------------------- the torch backend


def _csr(indptr, indices, data, dim):
    torch = require_torch()
    with warnings.catch_warnings():               # torch flags sparse CSR as beta on first use; nothing to act on
        warnings.filterwarnings("ignore", message=".*[Ss]parse CSR tensor support is in beta")
        warnings.filterwarnings("ignore", message=".*[Ss]parse invariant checks")
        return torch.sparse_csr_tensor(torch.as_tensor(np.asarray(indptr, dtype=np.int64)),
                                       torch.as_tensor(np.asarray(indices, dtype=np.int64)),
                                       torch.as_tensor(np.asarray(data, dtype=np.float32)),
                                       size=(len(indptr) - 1, dim))


def _transpose(X):
    """The transpose of a sparse CSR tensor, itself as CSR (the same values, only rearranged)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*[Ss]parse CSR tensor support is in beta")
        warnings.filterwarnings("ignore", message=".*[Ss]parse invariant checks")
        return X.t().to_sparse_csr()


_MATVEC = []


def _sparse_matvec():
    """The torch autograd function X @ w for a fixed sparse CSR X, whose backward multiplies by a transpose built
    once instead of on every pass. The values are bit for bit those of autograd's own backward through X @ w
    (tested, and checked on the whole benchmark); autograd rebuilds the transpose on every call, which was most
    of the fitting time. Built on first use, so that importing this module does not import torch."""
    if not _MATVEC:
        torch = require_torch()

        class SparseMatVec(torch.autograd.Function):
            @staticmethod
            def forward(ctx, w, X, XT):
                ctx.XT = XT
                return (X @ w.unsqueeze(1)).squeeze(1)

            @staticmethod
            def backward(ctx, grad):
                return (ctx.XT @ grad.unsqueeze(1)).squeeze(1), None, None

        _MATVEC.append(SparseMatVec)
    return _MATVEC[0]


def _cache_batches(batches, dim):
    """Every batch as torch tensors, with its transpose: (X, X transposed, y). None when memory runs short."""
    torch = require_torch()
    try:
        return [(X, _transpose(X), torch.as_tensor(np.asarray(yb, dtype=np.float32)))
                for X, yb in ((_csr(indptr, indices, data, dim), yb) for indptr, indices, data, yb in batches())]
    except MemoryError:
        return None
    except RuntimeError as e:                       # torch reports a failed allocation as a RuntimeError
        if "memory" in str(e).lower() or "alloc" in str(e).lower():
            return None
        raise


def _fit_sparse_torch(batches, dim, n_rows, l2, max_iter, history_size, tol_grad, cache, info):
    """`fit_logistic_sparse` with torch.optim.LBFGS: the reference the numpy backend is ported from."""
    torch = require_torch()
    w = torch.zeros(dim, dtype=torch.float32, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, history_size=history_size, tolerance_grad=tol_grad,
                            tolerance_change=1e-12, line_search_fn="strong_wolfe")
    bce = torch.nn.BCEWithLogitsLoss(reduction="sum")
    cached = _cache_batches(batches, dim) if cache else None
    matvec = _sparse_matvec()

    def closure():
        opt.zero_grad()
        total = torch.zeros((), dtype=torch.float32)
        if cached is not None:
            for X, XT, yt in cached:
                logits = matvec.apply(w, X, XT) + b
                loss = bce(logits, yt) / n_rows
                loss.backward()
                total = total + loss.detach()
        else:
            for indptr, indices, data, yb in batches():
                X = _csr(indptr, indices, data, dim)
                logits = (X @ w.unsqueeze(1)).squeeze(1) + b
                loss = bce(logits, torch.as_tensor(np.asarray(yb, dtype=np.float32))) / n_rows
                loss.backward()
                total = total + loss.detach()
        reg = 0.5 * l2 * (w.detach() ** 2).sum()
        if l2:
            w.grad.add_(l2 * w.detach())
        return total + reg

    opt.step(closure)
    if info is not None:
        state = opt.state[w]
        info.update(n_iter=int(state.get("n_iter", 0)), func_evals=int(state.get("func_evals", 0)))
    return w.detach().clone(), float(b.detach().item())


# ---------------------------------------------------------------- the numpy backend: torch's L-BFGS, ported
#
# From this line down to and including `lbfgs`, the code is a port to numpy of torch/optim/lbfgs.py from PyTorch
# 2.6 (https://github.com/pytorch/pytorch): Copyright (c) 2016- Facebook, Inc (Adam Paszke) and the other holders
# PyTorch's notice names, under PyTorch's BSD-style licence. That notice and licence are in the file NOTICE
# beside this module. They apply to this part of the file and must stay with any copy of it; the rest of the
# file is under the folder's LICENSE. (The small scalar helpers were written for the port.)
#
# torch.optim.LBFGS (torch/optim/lbfgs.py, torch 2.6) mixes 0-d float32 tensors with Python numbers. Here a numpy
# float32 scalar stands for such a tensor, and the helpers below combine scalars the way torch does: if either
# operand is a tensor, both are rounded to float32 and the operation is done in float32; two Python numbers use
# Python arithmetic; number / tensor is tensor.reciprocal() * number, as torch's __rtruediv__ computes it.
# Python's min and max are kept as written (the first argument unless the second compares strictly beyond it).

_F32 = np.float32


def _is_t(a, b):
    return isinstance(a, np.float32) or isinstance(b, np.float32)


def _sc(op, a, b):
    return op(_F32(a), _F32(b)) if _is_t(a, b) else op(a, b)


def _add(a, b):
    return _sc(operator.add, a, b)


def _sub(a, b):
    return _sc(operator.sub, a, b)


def _mul(a, b):
    return _sc(operator.mul, a, b)


def _div(a, b):
    if isinstance(b, np.float32) and not isinstance(a, np.float32):
        return (_F32(1.0) / b) * _F32(a)
    return _sc(operator.truediv, a, b)


def _lt(a, b):
    return bool(_sc(operator.lt, a, b))


def _le(a, b):
    return bool(_sc(operator.le, a, b))


def _gt(a, b):
    return bool(_sc(operator.gt, a, b))


def _ge(a, b):
    return bool(_sc(operator.ge, a, b))


def _max(a, b):
    return b if _gt(b, a) else a


def _min(a, b):
    return b if _lt(b, a) else a


def _cubic_interpolate(x1, f1, g1, x2, f2, g2, bounds=None):
    """torch.optim.lbfgs._cubic_interpolate."""
    if bounds is not None:
        xmin_bound, xmax_bound = bounds
    else:
        xmin_bound, xmax_bound = (x1, x2) if _le(x1, x2) else (x2, x1)
    d1 = _sub(_add(g1, g2), _div(_mul(3, _sub(f1, f2)), _sub(x1, x2)))
    d2_square = _sub(_mul(d1, d1), _mul(g1, g2))
    if _ge(d2_square, 0):
        d2 = np.sqrt(d2_square) if isinstance(d2_square, np.float32) else d2_square ** 0.5
        if _le(x1, x2):
            min_pos = _sub(x2, _mul(_sub(x2, x1), _div(_sub(_add(g2, d2), d1), _add(_sub(g2, g1), _mul(2, d2)))))
        else:
            min_pos = _sub(x1, _mul(_sub(x1, x2), _div(_sub(_add(g1, d2), d1), _add(_sub(g1, g2), _mul(2, d2)))))
        return _min(_max(min_pos, xmin_bound), xmax_bound)
    return _div(_add(xmin_bound, xmax_bound), 2.0)


def _strong_wolfe(obj_func, x, t, d, f, g, gtd, c1=1e-4, c2=0.9, tolerance_change=1e-9, max_ls=25):
    """torch.optim.lbfgs._strong_wolfe, line for line (torch calls it with these defaults)."""
    d_norm = np.abs(d).max()
    f_new, g_new = obj_func(x, t, d)
    ls_func_evals = 1
    gtd_new = np.dot(g_new, d)
    t_prev, f_prev, g_prev, gtd_prev = 0, f, g, gtd
    done = False
    ls_iter = 0
    while ls_iter < max_ls:
        if _gt(f_new, _add(f, _mul(_mul(c1, t), gtd))) or (ls_iter > 1 and _ge(f_new, f_prev)):
            bracket, bracket_f = [t_prev, t], [f_prev, f_new]
            bracket_g, bracket_gtd = [g_prev, g_new], [gtd_prev, gtd_new]
            break
        if _le(abs(gtd_new), _mul(-c2, gtd)):
            bracket, bracket_f, bracket_g = [t], [f_new], [g_new]
            done = True
            break
        if _ge(gtd_new, 0):
            bracket, bracket_f = [t_prev, t], [f_prev, f_new]
            bracket_g, bracket_gtd = [g_prev, g_new], [gtd_prev, gtd_new]
            break
        min_step = _add(t, _mul(0.01, _sub(t, t_prev)))
        max_step = _mul(t, 10)
        tmp = t
        t = _cubic_interpolate(t_prev, f_prev, gtd_prev, t, f_new, gtd_new, bounds=(min_step, max_step))
        t_prev, f_prev, g_prev, gtd_prev = tmp, f_new, g_new, gtd_new
        f_new, g_new = obj_func(x, t, d)
        ls_func_evals += 1
        gtd_new = np.dot(g_new, d)
        ls_iter += 1
    if ls_iter == max_ls:
        bracket, bracket_f, bracket_g = [0, t], [f, f_new], [g, g_new]

    insuf_progress = False
    low_pos, high_pos = (0, 1) if _le(bracket_f[0], bracket_f[-1]) else (1, 0)
    while not done and ls_iter < max_ls:
        if _lt(_mul(abs(_sub(bracket[1], bracket[0])), d_norm), tolerance_change):
            break
        t = _cubic_interpolate(bracket[0], bracket_f[0], bracket_gtd[0], bracket[1], bracket_f[1], bracket_gtd[1])
        hi, lo = _max(bracket[0], bracket[1]), _min(bracket[0], bracket[1])
        eps = _mul(0.1, _sub(hi, lo))
        if _lt(_min(_sub(hi, t), _sub(t, lo)), eps):
            if insuf_progress or _ge(t, hi) or _le(t, lo):
                if _lt(abs(_sub(t, hi)), abs(_sub(t, lo))):
                    t = _sub(hi, eps)
                else:
                    t = _add(lo, eps)
                insuf_progress = False
            else:
                insuf_progress = True
        else:
            insuf_progress = False
        f_new, g_new = obj_func(x, t, d)
        ls_func_evals += 1
        gtd_new = np.dot(g_new, d)
        ls_iter += 1
        if _gt(f_new, _add(f, _mul(_mul(c1, t), gtd))) or _ge(f_new, bracket_f[low_pos]):
            bracket[high_pos], bracket_f[high_pos] = t, f_new
            bracket_g[high_pos], bracket_gtd[high_pos] = g_new, gtd_new
            low_pos, high_pos = (0, 1) if _le(bracket_f[0], bracket_f[1]) else (1, 0)
        else:
            if _le(abs(gtd_new), _mul(-c2, gtd)):
                done = True
            elif _ge(_mul(gtd_new, _sub(bracket[high_pos], bracket[low_pos])), 0):
                bracket[high_pos], bracket_f[high_pos] = bracket[low_pos], bracket_f[low_pos]
                bracket_g[high_pos], bracket_gtd[high_pos] = bracket_g[low_pos], bracket_gtd[low_pos]
            bracket[low_pos], bracket_f[low_pos], bracket_g[low_pos], bracket_gtd[low_pos] = t, f_new, g_new, gtd_new
    return bracket_f[low_pos], bracket_g[low_pos], bracket[low_pos], ls_func_evals


def lbfgs(closure, x, lr=1.0, max_iter=20, max_eval=None, tolerance_grad=1e-7, tolerance_change=1e-9,
          history_size=100):
    """One ``torch.optim.LBFGS(..., line_search_fn="strong_wolfe").step`` of a fresh optimizer, in numpy, over one
    flat float32 parameter vector `x` (left unchanged). `closure(x)` returns (loss, gradient): the loss as a Python
    float, the gradient as a float32 array like x. The defaults are torch's. Returns (the new x, {"n_iter",
    "func_evals"}). Parameter steps are x + float32(t) * d in float32 (torch fuses the multiply and the add)."""
    x = np.asarray(x, dtype=np.float32)
    if max_eval is None:
        max_eval = max_iter * 5 // 4

    def obj_func(x0, step, direction):
        return closure(x0 + _F32(step) * direction)

    loss, flat_grad = closure(x)
    current_evals = func_evals = 1
    if _le(np.abs(flat_grad).max(), tolerance_grad):
        return x, {"n_iter": 0, "func_evals": func_evals}
    d = t = prev_flat_grad = prev_loss = None
    old_dirs, old_stps, ro, al, H_diag = [], [], [], [None] * history_size, 1
    tmp = np.empty_like(x)
    n_iter = 0
    while n_iter < max_iter:
        n_iter += 1
        if n_iter == 1:
            d = np.negative(flat_grad)
            old_dirs, old_stps, ro, H_diag = [], [], [], 1
        else:
            y = flat_grad - prev_flat_grad
            s = d * _F32(t)
            ys = np.dot(y, s)
            if _gt(ys, 1e-10):
                if len(old_dirs) == history_size:
                    old_dirs.pop(0)
                    old_stps.pop(0)
                    ro.pop(0)
                old_dirs.append(y)
                old_stps.append(s)
                ro.append(_div(1.0, ys))
                H_diag = _div(ys, np.dot(y, y))
            num_old = len(old_dirs)
            q = np.negative(flat_grad)
            for i in range(num_old - 1, -1, -1):
                al[i] = _mul(np.dot(old_stps[i], q), ro[i])
                q += np.multiply(old_dirs[i], -al[i], out=tmp)
            d = r = np.multiply(q, _F32(H_diag), out=q)
            for i in range(num_old):
                be_i = _mul(np.dot(old_dirs[i], r), ro[i])
                r += np.multiply(old_stps[i], _sub(al[i], be_i), out=tmp)
        prev_flat_grad, prev_loss = flat_grad, loss
        t = _mul(_min(1.0, _div(1.0, np.abs(flat_grad).sum())), lr) if n_iter == 1 else lr
        gtd = np.dot(flat_grad, d)
        if _gt(gtd, -tolerance_change):
            break
        loss, flat_grad, t, ls_func_evals = _strong_wolfe(obj_func, x, t, d, loss, flat_grad, gtd)
        x = x + _F32(t) * d
        opt_cond = _le(np.abs(flat_grad).max(), tolerance_grad)
        current_evals += ls_func_evals
        func_evals += ls_func_evals
        if n_iter == max_iter or current_evals >= max_eval or opt_cond:
            break
        if _le(np.abs(d * _F32(t)).max(), tolerance_change):
            break
        if abs(loss - prev_loss) < tolerance_change:
            break
    return x, {"n_iter": n_iter, "func_evals": func_evals}


_PIECE = 1 << 19      # stored values per piece of work: whole rows, cut by the data alone, never by thread count


def _np_pieces(batch, dim):
    """One (indptr, indices, data, y) batch as pieces of whole rows of about _PIECE stored values, each
    (columns as intp, values as float32, labels as float64, the non-empty rows, their starts, every row's length)."""
    indptr, indices, data, yb = batch
    indptr = np.asarray(indptr, dtype=np.int64)
    yb = np.asarray(yb, dtype=np.float64)
    n = len(indptr) - 1
    nnz = int(indptr[-1]) if n >= 0 else -1
    if n < 0 or indptr[0] != 0 or len(indices) != nnz or len(data) != nnz or len(yb) != n:
        raise ValueError("a batch is (indptr, indices, data, y): indptr starts at 0 and ends at len(indices) == "
                         "len(data), and y has one label per row")
    cols = np.asarray(indices, dtype=np.intp)
    if nnz and (cols.min() < 0 or cols.max() >= dim):
        raise ValueError(f"a column index lies outside 0 .. {dim - 1}")
    vals = np.asarray(data, dtype=np.float32)
    cuts = np.searchsorted(indptr, np.arange(_PIECE, nnz, _PIECE, dtype=np.int64), side="left")
    bounds = np.unique(np.concatenate([[0], cuts, [n]]).astype(np.int64))
    pieces = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        s, e = int(indptr[a]), int(indptr[b])
        lens = np.diff(indptr[a:b + 1])
        nz = np.flatnonzero(lens)
        pieces.append((cols[s:e], vals[s:e], yb[a:b], nz, indptr[a:b][nz] - s, lens))
    return pieces


def _np_piece(piece, w, b, dim):
    """(loss sum, residual sum, gradient part or None) of one piece at weights w and intercept b. Rows with no
    entries score b alone; np.add.reduceat only sees the rows that have entries."""
    cols, vals, yv, nz, starts, lens = piece
    xw = np.zeros(len(yv), dtype=np.float32)
    if len(cols):
        prod = np.take(w, cols, mode="clip")       # the columns were checked against dim in _np_pieces
        prod *= vals
        xw[nz] = np.add.reduceat(prod, starts)
    z = (xw + b).astype(np.float64)                # the logits are float32, as torch's are
    loss = float(np.sum(np.logaddexp(0.0, z) - yv * z))         # binary cross-entropy with logits
    r = 0.5 * (1.0 + np.tanh(0.5 * z)) - yv                    # its derivative: sigmoid(z) - y
    g = np.bincount(cols, weights=np.repeat(r, lens) * vals, minlength=dim) if len(cols) else None
    return loss, float(np.sum(r)), g


def _np_logits(indptr, indices, data, w, b):
    """float32 logits of one (indptr, indices, data) batch: the same sums as the fit's."""
    indptr = np.asarray(indptr, dtype=np.int64)
    lens = np.diff(indptr)
    xw = np.zeros(len(lens), dtype=np.float32)
    if len(lens) and indptr[-1] > 0:
        nz = np.flatnonzero(lens)
        prod = np.take(w, np.asarray(indices, dtype=np.intp))
        prod *= np.asarray(data, dtype=np.float32)
        xw[nz] = np.add.reduceat(prod, indptr[:-1][nz])
    return xw + _F32(b)


def _np_cache(batches, dim):
    """Every batch's pieces, read once; None when memory runs short."""
    try:
        return [p for batch in batches() for p in _np_pieces(batch, dim)]
    except MemoryError:
        return None


def _fit_sparse_numpy(batches, dim, n_rows, l2, max_iter, history_size, tol_grad, cache, threads, info):
    """`fit_logistic_sparse` with `lbfgs`, torch's L-BFGS ported to numpy. The loss and gradient are summed in
    float64 piece by piece in a fixed order and rounded to float32 once, so threads change the speed only."""
    l2 = float(l2)
    cached = _np_cache(batches, dim) if cache else None
    # The fit runs over the columns that occur in the training rows. Every other weight starts at zero and its
    # gradient is zero at every step (no row touches it, and the penalty of zero is zero), so it stays zero:
    # leaving those columns out changes no step of the fit, only the order of a few float32 sums, and on a small
    # set it is most of the run time (the hashed space has 2**18 columns whatever the data).
    if cached is not None:
        seen = [np.unique(p[0]) for p in cached]
    else:                                                # streamed: one more pass over the batches, for the columns
        seen = [np.unique(p[0]) for batch in batches() for p in _np_pieces(batch, dim)]
    used = np.unique(np.concatenate(seen)) if seen else np.zeros(0, dtype=np.intp)
    k = len(used)
    place = np.zeros(dim, dtype=np.intp)
    place[used] = np.arange(k, dtype=np.intp)

    def narrow(pieces):
        return [(place[cols], vals, yv, nz, starts, lens) for cols, vals, yv, nz, starts, lens in pieces]
    if cached is not None:
        cached = narrow(cached)
        piece_lists = lambda: [cached]                                     # noqa: E731
    else:
        piece_lists = lambda: (narrow(_np_pieces(batch, dim)) for batch in batches())   # noqa: E731
    workers = min(threads, os.cpu_count() or 1)          # the weights do not depend on it; only the speed does
    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    mapper = pool.map if pool is not None else map

    def closure(x):
        w, b = x[:k], x[k]
        total, rsum, gw = 0.0, 0.0, np.zeros(k, dtype=np.float64)
        for pieces in piece_lists():
            for loss, rs, g in mapper(lambda p: _np_piece(p, w, b, k), pieces):
                total += loss
                rsum += rs
                if g is not None:
                    gw += g
        w64 = w.astype(np.float64)
        grad = np.empty(k + 1, dtype=np.float32)
        grad[:k] = gw / n_rows + l2 * w64
        grad[k] = rsum / n_rows
        return float(_F32(total / n_rows + 0.5 * l2 * float(np.sum(w64 * w64)))), grad

    try:
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            x, stats = lbfgs(closure, np.zeros(k + 1, dtype=np.float32), lr=1.0, max_iter=max_iter,
                             tolerance_grad=tol_grad, tolerance_change=1e-12, history_size=history_size)
    finally:
        if pool is not None:
            pool.shutdown()
    if info is not None:
        info.update(stats, columns_used=k)
    w = np.zeros(dim, dtype=np.float32)
    w[used] = x[:k]
    return w, float(x[k])
