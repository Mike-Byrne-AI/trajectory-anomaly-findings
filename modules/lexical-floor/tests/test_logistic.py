"""lexical_floor.logistic: the vectorised logistic fitters agree with the pure-Python reference; the sparse L-BFGS fit,
with numpy (the default) and with torch (the reference it is ported from)."""

import random
import sys
from pathlib import Path

import numpy as np
import pytest

from lexical_floor import logistic, tfidf
from lexical_floor.metrics import auroc
from tests.probe_baselines import _fit_logistic, _logistic_score
from lexical_floor.logistic import (fit_logistic_dense, fit_logistic_lbfgs, fit_logistic_sparse, score_dense,
                                score_dense_logit, score_sparse_batches)

BACKENDS = ["numpy", "torch"]


def _skip_without(backend):
    if backend == "torch":
        pytest.importorskip("torch")


def _np(w):
    """Weights of either backend as a numpy array."""
    return np.asarray(w.detach().numpy() if hasattr(w, "detach") else w)


def _problem(n=60, d=4, seed=0):
    rng = random.Random(seed)
    X = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(n)]
    X = [row + [1.0] for row in X]                       # a constant column exercises the zero-variance guard
    y = [1.0 if (row[0] + 0.5 * row[1] + rng.gauss(0, 0.3)) > 0 else 0.0 for row in X]
    return X, y


def test_dense_fitter_reproduces_the_repo_kernel_exactly_enough():
    pytest.importorskip("torch")
    X, y = _problem()
    w0, b0, m0, s0 = _fit_logistic(X, y)
    w1, b1, m1, s1 = fit_logistic_dense(X, y, l2=0.0)
    assert np.allclose(w0, w1, atol=1e-6) and abs(b0 - b1) < 1e-6
    assert np.allclose(m0, m1) and np.allclose(s0, s1) and s1[-1] == 1.0
    kernel_scores = [_logistic_score(x, (w0, b0, m0, s0)) for x in X]
    ours = score_dense(X, (w1, b1, m1, s1))
    assert np.allclose(kernel_scores, ours, atol=1e-6)


def test_dense_l2_shrinks_weights_and_rejects_nan():
    pytest.importorskip("torch")
    X, y = _problem()
    w0, *_ = fit_logistic_dense(X, y, l2=0.0)
    w1, *_ = fit_logistic_dense(X, y, l2=0.5)
    assert sum(v * v for v in w1) < sum(v * v for v in w0)
    bad = [row[:] for row in X]
    bad[0][0] = float("nan")
    with pytest.raises(ValueError):
        fit_logistic_dense(bad, y)
    with pytest.raises(ValueError):
        fit_logistic_dense([], [])


def _sparse_problem(tmp_path, n=120, dim=256):
    rng = random.Random(1)
    st = tfidf.CsrStore(tmp_path, "sp", dim=dim)
    ys = []
    for i in range(n):
        pos = rng.random() < 0.3
        words = (["exit", "code", "error", str(rng.randint(1, 3))] if pos else ["ok", "done", "lines", str(rng.randint(1, 9))])
        words += [rng.choice(["alpha", "beta", "gamma", "delta"]) for _ in range(3)]
        cols, vals = tfidf.hashed_counts(words, dim)
        st.append(cols, vals)
        ys.append(1 if pos else 0)
    rd = st.finalize()
    idf = tfidf.idf_from_df(tfidf.document_frequency(rd, range(n)), n)
    return rd, np.asarray(ys), idf


def _batches(rd, idf, ys, ids, size):
    def gen():
        for k in range(0, len(ids), size):
            sel = ids[k:k + size]
            indptr, indices, data = rd.rows(sel)
            yield indptr, indices, tfidf.transform_rows(indptr, indices, data, idf), ys[sel]
    return gen


@pytest.mark.parametrize("backend", BACKENDS)
def test_sparse_lbfgs_separates_and_batching_is_exact(tmp_path, backend):
    _skip_without(backend)
    rd, ys, idf = _sparse_problem(tmp_path)
    ids = np.arange(rd.n_rows)
    w_a, b_a = fit_logistic_sparse(_batches(rd, idf, ys, ids, 1000), rd.dim, len(ids), l2=1e-3, max_iter=50,
                                   backend=backend)
    w_b, b_b = fit_logistic_sparse(_batches(rd, idf, ys, ids, 17), rd.dim, len(ids), l2=1e-3, max_iter=50,
                                   backend=backend)
    # Streaming equals full batch up to float32 summation order, which fifty L-BFGS steps amplify: measured
    # max|dw| 4.8e-7 on Windows (torch 2.6) and 1.8e-4 on Linux (torch 2.15 CPU, at 1 and 8 threads), on weights
    # up to 4.7; numpy sums in float64 and measured 0 (bit-equal) on Windows. Leaving out one batch of 17 rows
    # moves the weights by 0.17, so 1e-3 still catches a lost batch.
    tol = 1e-3
    assert np.allclose(_np(w_a), _np(w_b), atol=tol) and abs(b_a - b_b) < tol
    w_c, _ = fit_logistic_sparse(_batches(rd, idf, ys, ids[:-17], 1000), rd.dim, len(ids) - 17, l2=1e-3, max_iter=50,
                                 backend=backend)
    assert float(np.abs(_np(w_a) - _np(w_c)).max()) > 20 * tol          # the tolerance is not vacuous
    scores = score_sparse_batches((b[:3] for b in _batches(rd, idf, ys, ids, 32)()), (w_a, b_a), rd.dim)
    assert scores.shape == (rd.n_rows,) and scores.dtype == np.float32
    assert auroc(scores[ys == 1], scores[ys == 0]) == 1.0
    with pytest.raises(ValueError):
        fit_logistic_sparse(_batches(rd, idf, ys, ids, 10), rd.dim, 0, backend=backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_sparse_l2_regularises(tmp_path, backend):
    _skip_without(backend)
    rd, ys, idf = _sparse_problem(tmp_path)
    ids = np.arange(rd.n_rows)
    w_small, _ = fit_logistic_sparse(_batches(rd, idf, ys, ids, 64), rd.dim, len(ids), l2=1e-4, max_iter=50,
                                     backend=backend)
    w_big, _ = fit_logistic_sparse(_batches(rd, idf, ys, ids, 64), rd.dim, len(ids), l2=1.0, max_iter=50,
                                   backend=backend)
    assert float((_np(w_big) ** 2).sum()) < float((_np(w_small) ** 2).sum())


def test_lbfgs_reaches_the_same_optimum_as_long_gd_and_its_gradient_vanishes():
    """The same objective as fit_logistic_dense (mean BCE + 0.5*l2*|w|^2, weights only); on a well-conditioned
    problem a very long GD run converges to the L-BFGS optimum, and the L-BFGS gradient is ~0 there."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(3)
    X = rng.normal(0, 1, (400, 6))
    y = (X @ np.array([1.0, -0.5, 0.0, 0.3, 0.0, 0.8]) + rng.normal(0, 1, 400) > 0).astype(float)
    m = fit_logistic_lbfgs(X, y, l2=0.05)
    w_gd, b_gd, _, _ = fit_logistic_dense(X, y, iters=20000, lr=0.5, l2=0.05)
    assert np.allclose(m[0], w_gd, atol=1e-5) and abs(m[1] - b_gd) < 1e-5
    w = torch.tensor(m[0], requires_grad=True)
    b = torch.tensor(m[1], dtype=torch.float64, requires_grad=True)
    A = torch.as_tensor((X - m[2]) / m[3])
    loss = torch.nn.functional.binary_cross_entropy_with_logits(A @ w + b, torch.as_tensor(y)) + 0.025 * (w @ w)
    loss.backward()
    assert float(w.grad.abs().max()) < 1e-6 and abs(float(b.grad)) < 1e-6
    s = score_dense_logit(X, m)
    assert np.allclose(1 / (1 + np.exp(-s)), score_dense(X, (list(m[0]), m[1], list(m[2]), list(m[3]))), atol=1e-12)


def test_lbfgs_converges_where_the_fixed_step_kernel_does_not():
    """Correlated high-dimensional features (a few latent factors + noise): the 800-iteration
    fixed-step kernel stops short of the optimum the converged solver reaches (its training loss is HIGHER)."""
    pytest.importorskip("torch")
    rng = np.random.default_rng(4)
    Z = rng.normal(0, 1, (600, 4))
    X = Z @ rng.normal(0, 1, (4, 300)) + 0.05 * rng.normal(0, 1, (600, 300))
    y = (Z[:, 0] + 0.5 * rng.normal(0, 1, 600) > 0).astype(float)

    def loss(model):
        s = score_dense_logit(X, (np.asarray(model[0]), model[1], np.asarray(model[2]), np.asarray(model[3])))
        return float(np.mean(np.logaddexp(0, s) - y * s) + 0.5 * 1e-3 * np.dot(model[0], model[0]))

    gd = fit_logistic_dense(X, y, l2=1e-3)
    lb = fit_logistic_lbfgs(X, y, l2=1e-3)
    assert loss(lb) < loss(gd) - 1e-3


def test_lbfgs_rejects_bad_input():
    pytest.importorskip("torch")
    with pytest.raises(ValueError):
        fit_logistic_lbfgs(np.array([[np.nan, 1.0]]), np.array([1.0]), 0.1)
    with pytest.raises(ValueError):
        fit_logistic_lbfgs(np.zeros((3, 2)), np.zeros(2), 0.1)


def test_limit_threads_caps_and_restores_and_import_changes_nothing():
    torch = pytest.importorskip("torch")

    from lexical_floor.logistic import limit_threads
    before = torch.get_num_threads()
    with limit_threads(1):
        assert torch.get_num_threads() == 1
    assert torch.get_num_threads() == before
    with limit_threads(before + 5):                       # never raises the count
        assert torch.get_num_threads() == before
    with pytest.raises(RuntimeError):
        with limit_threads(1):
            raise RuntimeError("inside")
    assert torch.get_num_threads() == before


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_sparse_fit_raises_no_warning(tmp_path, backend):
    import warnings
    _skip_without(backend)
    rd, ys, idf = _sparse_problem(tmp_path)
    ids = np.arange(rd.n_rows)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = fit_logistic_sparse(_batches(rd, idf, ys, ids, 16), rd.dim, rd.n_rows, l2=1e-3, max_iter=5,
                                    backend=backend)
        score_sparse_batches(((a, b, c) for a, b, c, _ in _batches(rd, idf, ys, ids, 16)()), model, rd.dim)
    assert not caught if backend == "numpy" else not [w for w in caught if "parse" in str(w.message)]


@pytest.mark.parametrize("backend", BACKENDS)
def test_sparse_logits_tie_for_equal_rows_and_the_probabilities_are_their_sigmoid(tmp_path, backend):
    """torch's float32 sigmoid rounds the tail entries of a tensor differently, so equal rows could get
    probabilities that differ in the last bit by their position: AUROCs are ranked on logits=True instead."""
    _skip_without(backend)
    rd, ys, idf = _sparse_problem(tmp_path)
    ids = np.arange(rd.n_rows)
    model = fit_logistic_sparse(_batches(rd, idf, ys, ids, 1000), rd.dim, rd.n_rows, l2=1e-3, max_iter=20,
                                backend=backend)
    same = np.asarray([5] * 67 + [9] * 61)                # two rows repeated, in batches of 50 with a tail
    batches = lambda: ((a, b, c) for a, b, c, _ in _batches(rd, idf, ys, same, 50)())
    z = score_sparse_batches(batches(), model, rd.dim, logits=True)
    p = score_sparse_batches(batches(), model, rd.dim)
    assert z.shape == p.shape == (128,) and len(np.unique(z[:67])) == 1 and len(np.unique(z[67:])) == 1
    if backend == "torch":
        import torch
        sigmoid = torch.sigmoid(torch.as_tensor(z)).numpy()
    else:
        sigmoid = (0.5 * (1.0 + np.tanh(0.5 * z.astype(np.float64)))).astype(np.float32)
    assert np.array_equal(sigmoid[[0, 67]], p[[0, 67]])   # the same z


# ---------------------------------------------------------------- the cached fit: faster, and bit for bit the same


def _random_csr(rng, n, dim, empty_rows=True):
    lens = rng.integers(0, 40, size=n) if empty_rows else rng.integers(1, 40, size=n)
    indptr = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    parts = [np.sort(rng.choice(dim, size=int(k), replace=False)) for k in lens]
    cols = np.concatenate(parts) if lens.sum() else np.zeros(0, np.int64)
    return indptr, cols.astype(np.int32), rng.random(int(lens.sum())).astype(np.float32)


def _random_batches(seed=5, dim=3000):
    """Row batches with empty rows inside and an all-empty batch at the end."""
    rng = np.random.default_rng(seed)
    batches = []
    for n in (300, 7, 120):
        indptr, cols, vals = _random_csr(rng, n, dim)
        batches.append((indptr, cols, vals, (rng.random(n) < 0.3).astype(np.float32)))
    batches.append((np.zeros(4, np.int64), np.zeros(0, np.int32), np.zeros(0, np.float32), np.ones(3, np.float32)))
    return batches, sum(len(b[3]) for b in batches)


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_cached_fit_gives_the_streamed_fits_weights_bit_for_bit(backend):
    _skip_without(backend)
    dim = 3000
    batches, n_rows = _random_batches(dim=dim)
    for l2 in (1e-4, 0.0):
        w_s, b_s = fit_logistic_sparse(lambda: iter(batches), dim, n_rows, l2=l2, max_iter=40, cache=False,
                                       backend=backend)
        w_c, b_c = fit_logistic_sparse(lambda: iter(batches), dim, n_rows, l2=l2, max_iter=40, backend=backend)
        assert np.array_equal(_np(w_s), _np(w_c)) and b_s == b_c


def test_the_transposed_backward_equals_autograds_own():
    torch = pytest.importorskip("torch")
    from lexical_floor.logistic import _csr, _sparse_matvec, _transpose
    _SparseMatVec = _sparse_matvec()
    rng = np.random.default_rng(6)
    for n, dim in ((50, 400), (900, 1 << 14), (1, 10)):
        indptr, cols, vals = _random_csr(rng, n, dim, empty_rows=n > 1)
        X = _csr(indptr, cols, vals, dim)
        g = torch.as_tensor(rng.normal(size=n).astype(np.float32))
        w = torch.randn(dim, requires_grad=True)
        ((X @ w.unsqueeze(1)).squeeze(1) * g).sum().backward()
        auto = w.grad.clone()
        w.grad = None
        out = _SparseMatVec.apply(w, X, _transpose(X))
        assert torch.equal(out, (X @ w.detach().unsqueeze(1)).squeeze(1))
        (out * g).sum().backward()
        assert torch.equal(w.grad, auto)


def test_a_cache_that_cannot_get_memory_falls_back_to_streaming(monkeypatch):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(7)
    indptr, cols, vals = _random_csr(rng, 200, 500, empty_rows=False)
    batch = [(indptr, cols, vals, (rng.random(200) < 0.4).astype(np.float32))]
    want = fit_logistic_sparse(lambda: iter(batch), 500, 200, max_iter=20, cache=False, backend="torch")

    def no_memory(X):
        raise RuntimeError("[enforce fail at alloc_cpu.cpp:114] DefaultCPUAllocator: not enough memory")

    monkeypatch.setattr(logistic, "_transpose", no_memory)
    got = fit_logistic_sparse(lambda: iter(batch), 500, 200, max_iter=20, backend="torch")
    assert torch.equal(want[0], got[0]) and want[1] == got[1]

    def other(X):
        raise RuntimeError("some other failure")

    monkeypatch.setattr(logistic, "_transpose", other)
    with pytest.raises(RuntimeError, match="some other failure"):
        fit_logistic_sparse(lambda: iter(batch), 500, 200, max_iter=20, backend="torch")


def test_the_numpy_fit_runs_over_the_columns_in_use_and_leaves_the_rest_at_zero():
    """A weight whose column no training row touches starts at zero and never moves, so the fit leaves those
    columns out. The same rows with their columns spread over a space a thousand times larger therefore give the
    very same weights, bit for bit: only the order of the columns in use reaches the fit."""
    dim, step = 300, 977
    batches, n_rows = _random_batches(seed=11, dim=dim)
    info = {}
    w, b = fit_logistic_sparse(lambda: iter(batches), dim, n_rows, max_iter=40, info=info)
    used = np.unique(np.concatenate([bt[1] for bt in batches])).astype(np.int64)
    assert info["columns_used"] == len(used) > 0
    spread = [(indptr, (cols.astype(np.int64) * step + 5).astype(np.int32), vals, y) for indptr, cols, vals, y in batches]
    for cache in (True, False):
        w2, b2 = fit_logistic_sparse(lambda: iter(spread), dim * step + 5, n_rows, max_iter=40, cache=cache)
        assert b2 == b and np.array_equal(w2[used * step + 5], w[used])
        rest = np.ones(dim * step + 5, dtype=bool)
        rest[used * step + 5] = False
        assert not w2[rest].any() and len(w2) == dim * step + 5


def test_a_numpy_cache_that_cannot_get_memory_falls_back_to_streaming(monkeypatch):
    batches, n_rows = _random_batches(seed=8, dim=700)
    want = fit_logistic_sparse(lambda: iter(batches), 700, n_rows, max_iter=20, cache=False)
    real, calls = logistic._np_pieces, []

    def first_call_fails(batch, dim):                     # the cache reads every batch first, so the first call is it
        calls.append(1)
        if len(calls) == 1:
            raise MemoryError("Unable to allocate 1.00 GiB for an array")
        return real(batch, dim)

    monkeypatch.setattr(logistic, "_np_pieces", first_call_fails)
    got = fit_logistic_sparse(lambda: iter(batches), 700, n_rows, max_iter=20)
    assert np.array_equal(want[0], got[0]) and want[1] == got[1] and len(calls) > len(batches)


# ---------------------------------------------------------------- the numpy backend: a port of torch's L-BFGS


def test_backend_names_and_thread_counts_are_checked():
    assert logistic.check_backend(None) == "numpy" == logistic.DEFAULT_BACKEND
    assert logistic.check_backend("torch") == "torch"
    for bad in ("jax", "", 1, "NUMPY"):
        with pytest.raises(ValueError, match="backend must be 'numpy' or 'torch'"):
            logistic.check_backend(bad)
    assert 1 <= logistic._thread_count(None) <= 8 and logistic._thread_count(3) == 3
    for bad in (0, -1, True, 2.0, "4"):
        with pytest.raises(ValueError, match="threads must be"):
            logistic._thread_count(bad)
    batches, n_rows = _random_batches()
    with pytest.raises(ValueError, match="backend must be"):
        fit_logistic_sparse(lambda: iter(batches), 3000, n_rows, backend="tensorflow")


def test_without_torch_the_torch_backend_says_how_to_install_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)       # import torch now fails as if it were not installed
    batches, n_rows = _random_batches()
    for call in (lambda: logistic.require_torch(),
                 lambda: fit_logistic_sparse(lambda: iter(batches), 3000, n_rows, max_iter=2, backend="torch"),
                 lambda: fit_logistic_dense([[0.0], [1.0]], [0.0, 1.0])):
        with pytest.raises(logistic.BackendError, match=r"python -m pip install torch"):
            call()
    assert isinstance(logistic.BackendError("x"), ImportError)
    # a function with no numpy path names itself and does not point to a backend it does not have
    for call, who in ((lambda: fit_logistic_dense([[0.0], [1.0]], [0.0, 1.0]), "fit_logistic_dense"),
                      (lambda: fit_logistic_lbfgs(np.zeros((2, 1)), np.array([0.0, 1.0]), 1e-3), "fit_logistic_lbfgs"),
                      (lambda: score_dense([[0.0]], ([0.0], 0.0, [0.0], [1.0])), "score_dense")):
        with pytest.raises(logistic.BackendError) as e:
            call()
        assert str(e.value).startswith(who + " needs torch") and "numpy backend" not in str(e.value)
    with pytest.raises(logistic.BackendError, match="the torch backend needs torch.*numpy backend"):
        fit_logistic_sparse(lambda: iter(batches), 3000, n_rows, max_iter=2, backend="torch")
    w, b = fit_logistic_sparse(lambda: iter(batches), 3000, n_rows, max_iter=5)     # numpy needs no torch
    assert isinstance(w, np.ndarray) and w.dtype == np.float32 and isinstance(b, float)


def test_scalars_combine_as_torch_combines_tensors_and_numbers():
    """A numpy float32 scalar stands for a torch 0-d float32 tensor: mixed with a Python number, both are rounded
    to float32 first; two Python numbers stay in Python arithmetic; number / tensor is a reciprocal times the number."""
    t = np.float32(3.0)
    assert type(logistic._add(0.1, 0.2)) is float and logistic._add(0.1, 0.2) == 0.1 + 0.2
    assert type(logistic._add(0.1, t)) is np.float32 and logistic._add(0.1, t) == np.float32(0.1) + t
    assert type(logistic._mul(0.1, t)) is np.float32 and logistic._mul(0.1, t) == np.float32(0.1) * t
    assert logistic._div(2.0, np.float32(3.0)) == (np.float32(1.0) / np.float32(3.0)) * np.float32(2.0)
    assert logistic._div(np.float32(2.0), 3.0) == np.float32(2.0) / np.float32(3.0)
    assert float(np.float32(0.1)) > 0.1 and not logistic._gt(np.float32(0.1), 0.1)      # compared in float32
    assert logistic._max(0, t) is t and logistic._min(1.0, t) == 1.0 and type(logistic._min(1.0, t)) is float
    a, b = np.float32(1.0), 1.0
    assert logistic._max(a, b) is a and logistic._min(a, b) is a     # Python keeps the first of two equals


def test_the_cubic_interpolation_is_torchs():
    torch = pytest.importorskip("torch")
    from torch.optim.lbfgs import _cubic_interpolate as reference
    rng = np.random.default_rng(10)
    for _ in range(300):
        x1, x2 = (float(v) for v in (sorted(rng.uniform(-1, 3, 2)) if rng.random() < 0.7 else rng.uniform(-1, 3, 2)))
        f1, f2 = (float(np.float32(v)) for v in rng.normal(size=2))
        g1, g2 = (float(np.float32(v)) for v in rng.normal(size=2))
        bounds = (min(x1, x2), max(x1, x2) * 2) if rng.random() < 0.5 else None
        as_tensor = rng.random() < 0.5                    # a step is a 0-d tensor or a Python number in torch
        x1n = np.float32(x1) if as_tensor else x1
        x1t = torch.tensor(x1, dtype=torch.float32) if as_tensor else x1
        ours = logistic._cubic_interpolate(x1n, f1, np.float32(g1), x2, f2, np.float32(g2), bounds=bounds)
        theirs = reference(x1t, f1, torch.tensor(g1, dtype=torch.float32), x2, f2,
                           torch.tensor(g2, dtype=torch.float32), bounds=bounds)
        assert float(ours) == float(theirs)


def _dense_logistic(n, k, seed, l2):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, k))
    y = (X[:, 0] - 0.5 * X[:, 1] + rng.normal(size=n) > 0).astype(float)

    def closure(p):                                       # float64 inside, float32 out, like the floor's closure
        z = X @ p.astype(np.float64)
        loss = np.mean(np.logaddexp(0, z) - y * z) + 0.5 * l2 * float(p.astype(np.float64) @ p)
        g = X.T @ (1 / (1 + np.exp(-z)) - y) / n + l2 * p.astype(np.float64)
        return float(np.float32(loss)), g.astype(np.float32)
    return closure


def test_the_lbfgs_port_follows_torch_step_for_step():
    """The same closure fed to torch.optim.LBFGS and to the port: the same iterations and evaluations, and the
    same parameters up to torch's fused multiply-add and its own dot product order. Measured: bit-equal at 6
    parameters, max|dx| 8.9e-8 at 40 and 3.0e-8 at 3000 (Windows, torch 2.6); frozen at 1e-6."""
    torch = pytest.importorskip("torch")
    for n, k, seed in ((200, 6, 0), (300, 40, 1), (500, 3000, 2)):
        closure = _dense_logistic(n, k, seed, 1e-4 if k > 6 else 1e-3)
        x, stats = logistic.lbfgs(closure, np.zeros(k, np.float32), max_iter=100, tolerance_grad=1e-7,
                                  tolerance_change=1e-12, history_size=20)
        p = torch.zeros(k, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.LBFGS([p], lr=1.0, max_iter=100, history_size=20, tolerance_grad=1e-7,
                                tolerance_change=1e-12, line_search_fn="strong_wolfe")

        def torch_closure():
            loss, g = closure(p.detach().numpy())
            p.grad = torch.from_numpy(g.copy())
            return torch.tensor(loss, dtype=torch.float32)

        opt.step(torch_closure)
        assert (stats["n_iter"], stats["func_evals"]) == (opt.state[p]["n_iter"], opt.state[p]["func_evals"])
        assert np.abs(x - p.detach().numpy()).max() < 1e-6


def test_the_numpy_fit_lands_on_the_float64_newton_optimum(tmp_path):
    """An answer found without L-BFGS: Newton's method in float64 on the dense matrix. With room to converge the
    numpy fit lands on it (measured max|dw| 6.0e-5, the float64 gradient there 2.0e-6: it stops when the float32
    loss stops changing), and its float64 gradient is near zero."""
    rd, ys, idf = _sparse_problem(tmp_path)
    X = np.zeros((rd.n_rows, rd.dim))
    for i in range(rd.n_rows):
        ip, ind, dat = rd.rows([i])
        X[i, ind] = tfidf.transform_rows(ip, ind, dat, idf)
    A, l2 = np.hstack([X, np.ones((rd.n_rows, 1))]), 1e-2
    reg = np.r_[np.full(rd.dim, l2), 0.0]
    w = np.zeros(rd.dim + 1)
    for _ in range(50):
        p = 1 / (1 + np.exp(-(A @ w)))
        w -= np.linalg.solve((A * (p * (1 - p))[:, None]).T @ A / rd.n_rows + np.diag(reg),
                             A.T @ (p - ys) / rd.n_rows + reg * w)
    info = {}
    wq, bq = fit_logistic_sparse(_batches(rd, idf, ys, np.arange(rd.n_rows), 50), rd.dim, rd.n_rows, l2=l2,
                                 max_iter=1000, info=info)
    assert np.abs(wq - w[:-1]).max() < 5e-4 and abs(bq - w[-1]) < 5e-4 and 0 < info["n_iter"] < 1000
    v = np.r_[wq, bq]
    grad = A.T @ (1 / (1 + np.exp(-(A @ v))) - ys) / rd.n_rows + reg * v
    assert np.abs(grad).max() < 2e-5


@pytest.mark.parametrize("piece", [7, 1 << 19])
def test_rows_with_no_entries_and_piece_cuts_give_the_dense_sums(monkeypatch, piece):
    """Empty rows at the start, inside, at a piece boundary and at the end, and a batch with no entries at all:
    every loss, residual and gradient sum equals the dense float64 computation, whatever the piece size."""
    monkeypatch.setattr(logistic, "_PIECE", piece)
    rng = np.random.default_rng(11)
    dim = 400
    lens = np.array([0, 3, 0, 0, 5, 1, 0, 7, 2, 0])
    indptr = np.r_[0, np.cumsum(lens)].astype(np.int64)
    cols = np.concatenate([np.sort(rng.choice(dim, k, replace=False)) for k in lens]).astype(np.int32)
    vals = rng.random(len(cols)).astype(np.float32)
    y = (rng.random(len(lens)) < 0.5).astype(np.float32)
    w, b = rng.normal(size=dim).astype(np.float32), np.float32(0.3)
    X = np.zeros((len(lens), dim))
    for i in range(len(lens)):
        X[i, cols[indptr[i]:indptr[i + 1]]] = vals[indptr[i]:indptr[i + 1]]
    for batch, Xb in (((indptr, cols, vals, y), X), ((np.zeros(4, np.int64), cols[:0], vals[:0], y[:3]), X[:3] * 0)):
        pieces = logistic._np_pieces(batch, dim)
        if piece == 7 and len(batch[1]):
            assert len(pieces) > 1
        loss, rsum, g = 0.0, 0.0, np.zeros(dim)
        for p in pieces:
            lp, rp, gp = logistic._np_piece(p, w, b, dim)
            loss, rsum = loss + lp, rsum + rp
            g += 0 if gp is None else gp
        z = Xb @ w.astype(np.float64) + float(b)        # float64 here; the pieces sum float32 products per row
        r = 1 / (1 + np.exp(-z)) - batch[3]
        assert loss == pytest.approx(np.sum(np.logaddexp(0, z) - batch[3] * z), rel=1e-6)
        assert rsum == pytest.approx(r.sum(), abs=1e-6) and np.allclose(g, Xb.T @ r, atol=1e-6)
        assert np.allclose(logistic._np_logits(*batch[:3], w, b), z, atol=1e-6)
    with pytest.raises(ValueError, match="column index"):
        logistic._np_pieces((indptr, np.where(cols == cols[0], dim, cols), vals, y), dim)
    with pytest.raises(ValueError, match="one label per row"):
        logistic._np_pieces((indptr, cols, vals, y[:-1]), dim)


def test_the_numpy_fit_is_deterministic_and_does_not_depend_on_threads_or_batches():
    batches, n_rows = _random_batches(seed=12)
    fits = [fit_logistic_sparse(lambda: iter(batches), 3000, n_rows, max_iter=60, threads=t) for t in (1, 1, 4, 8)]
    for w, b in fits[1:]:
        assert np.array_equal(w, fits[0][0]) and b == fits[0][1]
    starts, offset = [], 0
    for indptr, *_ in batches:                            # the four batches as one
        starts.append(indptr[:-1] + offset)
        offset += int(indptr[-1])
    one = [(np.r_[np.concatenate(starts), offset], *(np.concatenate([bt[k] for bt in batches]) for k in (1, 2, 3)))]
    w1, b1 = fit_logistic_sparse(lambda: iter(one), 3000, n_rows, max_iter=60)
    # one batch against four: the float64 sums of the gradient run in another association; measured bit-equal
    assert np.abs(w1 - fits[0][0]).max() < 1e-6 and abs(b1 - fits[0][1]) < 1e-6


def test_the_ported_section_carries_pytorchs_notice():
    """The numpy L-BFGS is a port of PyTorch's. Its section says so, and the file NOTICE beside the module holds
    PyTorch's copyright notice and licence. It sits inside the package so that an installed copy carries it."""
    source = Path(logistic.__file__).read_text(encoding="utf-8")
    assert "a port to numpy of torch/optim/lbfgs.py" in source and "NOTICE" in source
    text = (Path(logistic.__file__).resolve().parent / "NOTICE").read_text(encoding="utf-8")
    assert "Copyright (c) 2016-     Facebook, Inc            (Adam Paszke)" in text
    assert "Redistributions of source code must retain the above copyright" in text
    assert "logistic.py" in text and "torch/optim/lbfgs.py" in text
