"""Offline local-conditional and global shared-edge hosts for the four-parameter pilot.

Full-batch AdamW on centered frozen features. A new NumPy seed stream is used;
these are new hosts, not an attempt to reproduce prior PyTorch checkpoints.
"""
import hashlib
import json
import numpy as np
from scipy.special import logsumexp
from scipy.sparse import csr_matrix


def _host_path4(name):
    parts = str(name).split("/")
    if len(parts) < 2 or parts[0] != "root" or not all(parts):
        raise ValueError(f"Expected a canonical root/... path, got {name!r}")
    return tuple("/".join(parts[:k]) for k in range(2, len(parts)+1))


def _host_X4(X, dim=None, dtype=np.float64):
    x = np.asarray(X, dtype=dtype, order="C")
    if (x.ndim != 2 or not x.shape[1] or (dim is not None and x.shape[1] != dim)
            or not np.isfinite(x).all()):
        raise ValueError("Host features must be a finite 2-D matrix with the expected dimension")
    return x


def _host_y4(y, n, k):
    y = np.asarray(y)
    if (y.shape != (n,) or not n or y.dtype.kind not in "iu" or y.min() < 0 or y.max() >= k):
        raise ValueError("Host labels must be integer indices into the ordered base leaves")
    return y.astype(np.int64, copy=False)


def _host_f14(y, pred, k):
    hit = np.bincount(y[y == pred], minlength=k)
    den = np.bincount(y, minlength=k) + np.bincount(pred, minlength=k)
    return float(np.mean(2.0 * hit / np.maximum(1, den)))


class BaseHost4:
    """One parameter row per edge. Each head occupies a contiguous block of rows."""
    def __init__(self, kind, old):
        if kind not in ("local", "global"):
            raise ValueError("kind must be 'local' or 'global'")
        self.kind = kind
        self.old = tuple(map(str, old))
        terminals = set(self.old)
        if not terminals or len(terminals) != len(self.old):
            raise ValueError("Base leaves must be nonempty and unique")
        self.paths = [_host_path4(s) for s in self.old]
        children = {}
        for path in self.paths:
            for node in path:
                parent = node.rsplit("/", 1)[0]
                if parent in terminals:
                    raise ValueError("A base leaf cannot be an internal node")
                children.setdefault(parent, {})[node] = None
        self.heads, self.edge, self.edges = {}, {}, []
        for u, nodes in children.items():
            first = len(self.edges)
            for node in nodes:
                self.edge[node] = len(self.edges)
                self.edges.append(node)
            self.heads[u] = slice(first, len(self.edges))
        self.terminal = np.array([self.edge[t] for t in self.old], dtype=np.int64)
        # Sparse leaf-by-edge path incidence. Also used for the gradient under global CE.
        rows = [i for i, p in enumerate(self.paths) for _ in p]
        cols = [self.edge[node] for p in self.paths for node in p]
        self.incidence = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                                    shape=(len(self.old), len(self.edges)))
        self.incidenceT = self.incidence.T.tocsr()
        self.info = {}

    @property
    def tau0(self):
        return float(np.median(np.linalg.norm(self.W[self.terminal].astype(np.float64), axis=1)))

    def _digest(self):
        sha = hashlib.sha256()
        sha.update(json.dumps([self.kind, self.old, self.edges, list(self.W.shape)],
                              ensure_ascii=False).encode("utf-8"))
        for arr in (self.W, self.b):
            sha.update(np.asarray(arr, dtype="<f4", order="C").tobytes())
        return sha.hexdigest()

    def state_arrays(self):
        """Portable state; use np.savez and np.load(..., allow_pickle=False)."""
        return dict(kind=np.array(self.kind), old=np.array(self.old, dtype=str),
                    W=self.W.copy(), b=self.b.copy(),
                    info_json=np.array(json.dumps(self.info, sort_keys=True, allow_nan=False)))

    def _raw4(self, X):
        return X @ self.W.astype(X.dtype, copy=False).T + self.b.astype(X.dtype, copy=False)

    def old_scores(self, X, new):
        """Return (old, prefix) matrices for rows in the input leaf orders.

        Global: old path logits and raw new-leaf ancestor scores.
        Local: old log probabilities and log reach(parent) minus logsumexp of the
        old terminal logits there. Add the new terminal scores to prefix and
        renormalize *within each affected parent*, preserving reach(parent).
        """
        x = _host_X4(X, self.W.shape[1])
        new = [str(n) for n in new]
        if len(set(new)) != len(new):
            raise ValueError("New leaf names must be distinct")
        z = self._raw4(x)
        prefix = np.empty((len(x), len(new)), np.float64)
        local = self.kind == "local"
        oldset = set(self.old)
        offsets = {}
        for i, name in enumerate(new):
            p = _host_path4(name)
            u = name.rsplit("/", 1)[0]
            if name in self.edge or u not in self.heads:
                raise ValueError(f"New leaf already exists or has no base parent: {name!r}")
            if u not in offsets:
                block = self.heads[u]
                if any(c not in oldset for c in self.edges[block]):
                    raise ValueError(f"New parent {u!r} must have only leaf children")
                offsets[u] = (i, [self.edge[t] for t in p[:-1]])
        # Save old denominators before replacing raw logits by local log-probabilities.
        denom = {}
        if local:
            for u, block in self.heads.items():
                lse = logsumexp(z[:, block], axis=1)
                if u in offsets:
                    denom[u] = lse
                z[:, block] -= lse[:, None]
        for u, (i, anc) in offsets.items():
            prefix[:, i] = z[:, anc].sum(axis=1) if anc else 0.0
            if local:
                prefix[:, i] -= denom[u]
        for i, name in enumerate(new):
            first = offsets[name.rsplit("/", 1)[0]][0]
            if i != first:
                prefix[:, i] = prefix[:, first]
        return np.ascontiguousarray((self.incidence @ z.T).T), prefix

    def _ck_prediction4(self, x):
        z = self._raw4(x)
        if self.kind == "local":
            for block in self.heads.values():
                z[:, block] -= logsumexp(z[:, block], axis=1, keepdims=True)
        return (self.incidence @ z.T).T.argmax(axis=1)

    def _local_batches4(self, x, y):
        # Only rows with the true path through this parent contribute to this head.
        batches = []
        n = len(y)
        for u, block in self.heads.items():
            if block.stop - block.start < 2:
                continue
            targets = np.full(len(self.old), -1, np.int64)
            for i, path in enumerate(self.paths):
                for node in path:
                    j = self.edge[node]
                    if block.start <= j < block.stop:
                        targets[i] = j - block.start
                        break
            labels = targets[y]
            idx = np.flatnonzero(labels >= 0)
            batches.append((block, x if len(idx) == n else x[idx], labels[idx], np.arange(len(idx))))
        return batches

    def _repair4(self, x, y):
        # A local singleton never receives a discriminative gradient. Replacing the
        # row leaves pre-insertion predictions invariant. No novel supports are used.
        singleton = {s.start for s in self.heads.values() if s.stop - s.start == 1}
        regular = [k for k in self.terminal if k not in singleton]
        median = float(np.median(np.linalg.norm(self.W[regular], axis=1))) if regular else 1.0
        count = 0
        for i, k in enumerate(self.terminal):
            if k in singleton:
                mu = x[y == i].mean(axis=0, dtype=np.float64)
                norm = np.linalg.norm(mu)
                self.W[k] = (median / norm) * mu if norm > 0 else 0.0
                self.b[k] = 0.0
                count += 1
        return count


def _host_residual4(z, y, row):
    z -= z.max(axis=1, keepdims=True)
    np.exp(z, out=z)
    z /= z.sum(axis=1, keepdims=True)
    z[row, y] -= 1.0
    return z


def fit_host4(kind, old, X, y, Xck, yck, seed, steps=400):
    """Fit on base training documents only; checkpoint on separate old documents."""
    m = BaseHost4(kind, old)
    x = _host_X4(X, dtype=np.float32)
    n, d = x.shape
    k = len(m.old)
    xc = _host_X4(Xck, d, np.float32)
    y = _host_y4(y, n, k)
    yc = _host_y4(yck, len(xc), k)
    if len(np.unique(y)) != k:
        raise ValueError("Every base leaf needs training examples")
    if int(steps) != steps or steps < 0:
        raise ValueError("steps must be a non-negative integer")
    steps = int(steps)
    rng = np.random.default_rng(int(seed))
    shape = (len(m.edges), d+1)
    w = rng.uniform(-1/np.sqrt(d), 1/np.sqrt(d), size=shape).astype(np.float32)
    m.W, m.b = w[:, :-1], w[:, -1]
    # Appending a unit feature fits the bias by the same AdamW updates.
    x1 = np.column_stack((x, np.ones(n, dtype=np.float32)))
    row = np.arange(n)
    batches = m._local_batches4(x1, y) if kind == "local" else []
    grad, first, second = [np.zeros_like(w) for _ in range(3)]
    best, checkpoint, history = -1.0, 0, []
    lr, wd, b1, b2, eps = .01, 1.e-4, .9, .999, 1.e-8
    for step in range(steps+1):
        if step:
            if kind == "global":
                z = x1 @ (m.incidence @ w).T
                grad[:] = m.incidenceT @ (_host_residual4(z, y, row).T @ x1)
            else:
                for block, xs, labels, index in batches:
                    z = xs @ w[block].T
                    grad[block] = _host_residual4(z, labels, index).T @ xs
            grad /= n
            first *= b1
            first += (1-b1)*grad
            second *= b2
            second += (1-b2)*np.square(grad)
            w *= 1-lr*wd
            w -= (lr / (1-b1**step)) * first / (np.sqrt(second / (1-b2**step)) + eps)
        if step % 25 == 0 or step == steps:
            if not np.isfinite(w).all():
                raise FloatingPointError("Non-finite host parameters")
            score = _host_f14(yc, m._ck_prediction4(xc), k)
            history.append([step, score])
            if score > best:
                best, checkpoint, winner = score, step, w.copy()
    m.W = winner[:, :-1].copy()
    m.b = winner[:, -1].copy()
    fixed = m._repair4(x, y) if kind == "local" else 0
    m.info = dict(kind=kind, seed=int(seed), steps=steps, best_step=int(checkpoint),
                  ck_old_f1=float(best), history=history, single_child_fixed=fixed,
                  tau0=m.tau0, digest=m._digest(), n_edges=len(m.edges),
                  optimizer="numpy-fp32-fullbatch-AdamW", lr=lr, wd=wd)
    return m


def load_host4(arrays):
    """Reload a trusted run's NPZ mapping; check consistency, without object arrays."""
    m = BaseHost4(str(np.asarray(arrays["kind"]).item()), np.asarray(arrays["old"]).tolist())
    m.W = np.array(arrays["W"], dtype=np.float32, copy=True)
    m.b = np.array(arrays["b"], dtype=np.float32, copy=True)
    m.info = json.loads(str(np.asarray(arrays["info_json"]).item()))
    if (m.W.ndim != 2 or m.W.shape[0] != len(m.edges) or not m.W.shape[1] or
            m.b.shape != (len(m.edges),) or not np.isfinite(m.W).all() or
            not np.isfinite(m.b).all() or m._digest() != m.info["digest"]):
        raise ValueError("Invalid host state or mismatched digest")
    return m
