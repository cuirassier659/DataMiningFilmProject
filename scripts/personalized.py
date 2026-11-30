"""Personalized rating predictors. Only fitting observations enter these models."""
import numpy as np
from scipy import sparse
from numba import njit


class Ratings:
    def __init__(self, rows):
        self.users = np.array(sorted({r[0] for r in rows}), dtype=np.int64)
        self.movies = np.array(sorted({r[1] for r in rows}), dtype=np.int64)
        self.uid = {int(v): i for i, v in enumerate(self.users)}
        self.mid = {int(v): i for i, v in enumerate(self.movies)}
        a = np.asarray(rows, dtype=np.int64)
        self.u = np.searchsorted(self.users, a[:, 0]).astype(np.int32)
        self.i = np.searchsorted(self.movies, a[:, 1]).astype(np.int32)
        self.r = a[:, 2].astype(np.float32)
        self.mean = float(self.r.mean(dtype=np.float64))
        shape = (len(self.users), len(self.movies))
        self.raw = sparse.csr_matrix((self.r, (self.u, self.i)), shape=shape)
        self.raw.sort_indices()
        if self.raw.nnz != len(rows):
            raise ValueError('Duplicate user/movie fitting records')
        self.uc = np.bincount(self.u, minlength=shape[0])
        self.ic = np.bincount(self.i, minlength=shape[1])
        self.um = (np.bincount(self.u, weights=self.r) / self.uc).astype(np.float32)
        self.im = (np.bincount(self.i, weights=self.r) / self.ic).astype(np.float32)


class Baseline:
    def __init__(self, data, kind):
        self.data, self.kind = data, kind

    def scores(self, u):
        if self.kind == 'popularity':
            return self.data.ic.astype(np.float32)
        return self.predict(u)

    def predict(self, u):
        if self.kind in ('popularity', 'movie_mean'):
            return self.data.im
        return np.full(len(self.data.movies), self.data.mean, dtype=np.float32)


class AdjustedCosine:
    """Pairwise adjusted cosine; denominator uses only common raters."""
    def __init__(self, data):
        self.data = data
        shape = data.raw.shape
        v = data.r - data.um[data.u]
        c = sparse.csr_matrix((v, (data.u, data.i)), shape=shape)
        mask = sparse.csr_matrix((np.ones(len(v), dtype=np.float32), (data.u, data.i)), shape=shape)
        sq = sparse.csr_matrix((v*v, (data.u, data.i)), shape=shape)
        numer = (c.T @ c).toarray()
        left = (sq.T @ mask).toarray()
        denom = np.sqrt(np.maximum(left * left.T, 0))
        self.sim = np.divide(numer, denom, out=np.zeros_like(numer), where=denom > 1e-12)
        np.clip(self.sim, -1, 1, out=self.sim)
        self.support = (mask.T @ mask).toarray()
        np.fill_diagonal(self.sim, 0)

    def model(self, k, min_support, shrinkage):
        s = self.sim.copy()
        if shrinkage:
            s *= self.support / (self.support + shrinkage)
        s[(self.support < min_support) | (s <= 0)] = 0
        return ItemKNN(self.data, s, k)


@njit(cache=True)
def _neighbor_predictions(sim, rated, ratings, mean, fallback, k):
    # Top k positive neighbors among items actually rated by this user.
    out = fallback.copy()
    weights = np.empty(k, np.float32)
    values = np.empty(k, np.float32)
    for i in range(sim.shape[0]):
        n = 0
        for j in range(len(rated)):
            w = sim[i, rated[j]]
            if w <= 0:
                continue
            if n == k and w <= weights[n-1]:
                continue
            pos = min(n, k-1)
            while pos > 0 and w > weights[pos-1]:
                weights[pos] = weights[pos-1]
                values[pos] = values[pos-1]
                pos -= 1
            weights[pos] = w
            values[pos] = ratings[j] - mean
            n = min(n+1, k)
        if n:
            num, den = 0.0, 0.0
            for j in range(n):
                num += weights[j] * values[j]
                den += weights[j]
            out[i] = mean + num / den
    return np.minimum(np.maximum(out, 1), 5)


class ItemKNN:
    def __init__(self, data, sim, k):
        self.data, self.sim, self.k = data, sim, k

    def predict(self, u):
        d = self.data
        start, end = d.raw.indptr[u:u+2]
        return _neighbor_predictions(self.sim, d.raw.indices[start:end], d.raw.data[start:end], d.um[u], d.im, self.k)

    scores = predict


@njit(cache=True)
def _sgd(u, i, r, order, mu, bu, bi, p, q, lr, reg):
    for j in order:
        a, b = u[j], i[j]
        pred = mu + bu[a] + bi[b]
        for f in range(p.shape[1]):
            pred += p[a, f] * q[b, f]
        e = r[j] - pred
        bu[a] += lr * (e - reg * bu[a])
        bi[b] += lr * (e - reg * bi[b])
        for f in range(p.shape[1]):
            pu, qi = p[a, f], q[b, f]
            p[a, f] += lr * (e * qi - reg * pu)
            q[b, f] += lr * (e * pu - reg * qi)


class MatrixFactorization:
    def __init__(self, data, factors, reg, epochs, lr, seed):
        self.data = data
        rng = np.random.default_rng(seed)
        self.p = rng.normal(0, 0.1, (len(data.users), factors)).astype(np.float32)
        self.q = rng.normal(0, 0.1, (len(data.movies), factors)).astype(np.float32)
        self.bu = np.zeros(len(data.users), np.float32)
        self.bi = np.zeros(len(data.movies), np.float32)
        for _ in range(epochs):
            _sgd(data.u, data.i, data.r, rng.permutation(len(data.r)), data.mean,
                 self.bu, self.bi, self.p, self.q, lr, reg)

    def scores(self, u):
        # Rank by raw model scores to avoid artificial ties after clipping.
        return self.data.mean + self.bu[u] + self.bi + self.q @ self.p[u]

    def predict(self, u):
        return np.clip(self.scores(u), 1, 5)
