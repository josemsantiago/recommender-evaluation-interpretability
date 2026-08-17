"""Six recommenders spanning the families the brief names.

Each exposes the same pair of methods so the evaluation code never branches on
model type: fit(train) and score(users, items) returning a score per pair. Rating
predictions and ranking scores are kept apart, because a model can be good at one
and useless at the other, and most of this study's results live in that gap.
"""
import numpy as np
from scipy import sparse

import config as C


def _index(train):
    users = {u: i for i, u in enumerate(sorted(train["user"].unique()))}
    items = {p: i for i, p in enumerate(sorted(train["item"].unique()))}
    return users, items


def _matrix(train, users, items):
    r = train["user"].map(users).to_numpy()
    c = train["item"].map(items).to_numpy()
    v = train["rating"].to_numpy(dtype=float)
    return sparse.csr_matrix((v, (r, c)), shape=(len(users), len(items)))


class Recommender:
    name = "base"

    def __init__(self, seed=C.SEED):
        self.rng = np.random.default_rng(seed)
        self.users = self.items = None
        self.mu = 0.0

    def fit(self, train):
        raise NotImplementedError

    def score(self, users, items):
        raise NotImplementedError

    def known(self, users, items):
        """Which pairs this model can score at all. Cold-start pairs cannot be."""
        u = np.array([self.users.get(x, -1) for x in users])
        i = np.array([self.items.get(x, -1) for x in items])
        return (u >= 0) & (i >= 0)


class MostPopular(Recommender):
    """Non-personalised control: score is the item's training interaction count.

    Included because a recommender that cannot beat it has not earned its
    complexity, and because it makes popularity bias visible by construction.
    """
    name = "Most popular"

    def fit(self, train):
        self.users, self.items = _index(train)
        self.mu = float(train["rating"].mean())
        cnt = train["item"].value_counts()
        self.count = np.zeros(len(self.items))
        for it, n in cnt.items():
            self.count[self.items[it]] = n
        self.pop = self.count / self.count.max()
        means = train.groupby("item")["rating"].mean()
        self.item_mean = np.full(len(self.items), self.mu)
        for it, m in means.items():
            self.item_mean[self.items[it]] = m
        return self

    def score(self, users, items):
        i = np.array([self.items.get(x, -1) for x in items])
        return np.where(i >= 0, self.pop[np.clip(i, 0, None)], 0.0)

    def predict_rating(self, users, items):
        i = np.array([self.items.get(x, -1) for x in items])
        return np.where(i >= 0, self.item_mean[np.clip(i, 0, None)], self.mu)


class ItemKNN(Recommender):
    """Neighbourhood collaborative filtering on cosine item-item similarity.

    The similarity matrix is built once and truncated to the k nearest
    neighbours per item, which turns scoring into a sparse lookup. Computing
    similarities per query instead is O(nnz) every time and does not finish on
    this catalogue.
    """
    name = "Item-kNN"

    def __init__(self, k=C.KNN_NEIGHBOURS, seed=C.SEED):
        super().__init__(seed)
        self.k = k

    def fit(self, train):
        self.users, self.items = _index(train)
        self.mu = float(train["rating"].mean())
        R = _matrix(train, self.users, self.items).tocsr()
        norms = np.sqrt(np.asarray(R.multiply(R).sum(axis=0)).ravel())
        norms[norms == 0] = 1.0
        Rn = R.multiply(sparse.csr_matrix(1.0 / norms)).tocsc()

        # top-k similarity, built in item blocks so the dense intermediate stays small
        ni = R.shape[1]
        rows, cols, vals = [], [], []
        block = 512
        for s0 in range(0, ni, block):
            s1 = min(s0 + block, ni)
            Sb = np.asarray((Rn.T @ Rn[:, s0:s1]).todense())   # (ni, block)
            for j in range(s1 - s0):
                col = Sb[:, j]
                col[s0 + j] = 0.0
                if col.max() <= 0:
                    continue
                top = np.argpartition(-col, min(self.k, ni - 1))[: self.k]
                top = top[col[top] > 0]
                rows.extend(top.tolist())
                cols.extend([s0 + j] * len(top))
                vals.extend(col[top].tolist())
        self.S = sparse.csc_matrix((vals, (rows, cols)), shape=(ni, ni))

        # each user's rated items, looked up once
        self.rated = {self.users[u]: g["item"].map(self.items).to_numpy()
                      for u, g in train.groupby("user")}
        self.item_mean = np.asarray(R.sum(axis=0)).ravel() / np.maximum(
            np.asarray((R > 0).sum(axis=0)).ravel(), 1)
        self.item_mean[self.item_mean == 0] = self.mu
        return self

    def score(self, users, items):
        out = np.zeros(len(users))
        by_user = {}
        for n, (u, it) in enumerate(zip(users, items)):
            by_user.setdefault(u, []).append((n, it))
        for u, entries in by_user.items():
            ui = self.users.get(u, -1)
            if ui < 0:
                continue
            rated = self.rated.get(ui)
            if rated is None or len(rated) == 0:
                continue
            idx = np.array([self.items.get(it, -1) for _, it in entries])
            ok = idx >= 0
            if not ok.any():
                continue
            sub = self.S[:, idx[ok]][rated, :]          # (n_rated, n_candidates)
            tot = np.asarray(sub.sum(axis=0)).ravel()
            pos = np.array([n for n, _ in entries])[ok]
            out[pos] = tot / len(rated)
        return out

    def predict_rating(self, users, items):
        i = np.array([self.items.get(x, -1) for x in items])
        return np.where(i >= 0, self.item_mean[np.clip(i, 0, None)], self.mu)


class ALS(Recommender):
    """Implicit-feedback alternating least squares (Hu, Koren & Volinsky, 2008).

    An explicit-rating factorisation minimises error on observed cells only, so
    the score it gives an unobserved item is unconstrained and it ranks badly
    even when its RMSE is good. The implicit formulation treats every cell as an
    observation with a confidence, which is the objective that matches top-N
    retrieval, and it is what the cited literature prescribes for this task.

    Written out rather than taken from a library so the run is deterministic
    under one seed; the implicit package is not a dependency.
    """
    name = "ALS matrix factorisation"

    def __init__(self, f=C.ALS_FACTORS, iters=C.ALS_ITERATIONS,
                 reg=C.ALS_REGULARISATION, alpha=C.ALS_ALPHA, seed=C.SEED):
        super().__init__(seed)
        self.f, self.iters, self.reg, self.alpha = f, iters, reg, alpha

    def fit(self, train):
        self.users, self.items = _index(train)
        self.mu = float(train["rating"].mean())
        R = _matrix(train, self.users, self.items).tocsr()
        # confidence c = 1 + alpha * rating; preference p = 1 wherever observed
        Cui = R.copy()
        Cui.data = 1.0 + self.alpha * Cui.data
        Ciu = Cui.T.tocsr()
        nu, ni = R.shape
        X = self.rng.normal(0, 0.01, (nu, self.f))
        Y = self.rng.normal(0, 0.01, (ni, self.f))
        I = np.eye(self.f) * self.reg

        def solve(Cmat, Z, n):
            ZtZ = Z.T @ Z
            out = np.zeros((n, self.f))
            for r in range(n):
                lo, hi = Cmat.indptr[r], Cmat.indptr[r + 1]
                idx = Cmat.indices[lo:hi]
                if len(idx) == 0:
                    continue
                cvals = Cmat.data[lo:hi]
                Zi = Z[idx]
                # (ZtZ + Zi^T (C-1) Zi + reg I) x = Zi^T C p , with p = 1
                A = ZtZ + (Zi * (cvals - 1.0)[:, None]).T @ Zi + I
                b = Zi.T @ cvals
                out[r] = np.linalg.solve(A, b)
            return out

        for _ in range(self.iters):
            X = solve(Cui, Y, nu)
            Y = solve(Ciu, X, ni)
        self.P, self.Q = X, Y
        means = train.groupby("item")["rating"].mean()
        self.item_mean = np.full(ni, self.mu)
        for it, m in means.items():
            self.item_mean[self.items[it]] = m
        return self

    def score(self, users, items):
        u = np.array([self.users.get(x, -1) for x in users])
        i = np.array([self.items.get(x, -1) for x in items])
        ok = (u >= 0) & (i >= 0)
        out = np.zeros(len(users))
        if ok.any():
            out[ok] = np.einsum("ij,ij->i", self.P[u[ok]], self.Q[i[ok]])
        return out

    def predict_rating(self, users, items):
        """Implicit ALS scores preference, not stars, so the rating readout is
        the item mean shifted by the preference score, clipped to the scale."""
        i = np.array([self.items.get(x, -1) for x in items])
        base = np.where(i >= 0, self.item_mean[np.clip(i, 0, None)], self.mu)
        return np.clip(base + 0.5 * self.score(users, items), 1.0, 5.0)


class ContentBased(Recommender):
    """Cosine similarity in a metadata feature space, then a user profile.

    The user profile is the rating-weighted mean of the item vectors they rated
    in training, so this model needs item metadata but no co-rating structure,
    which is why it can score items collaborative filtering cannot.
    """
    name = "Content-based"

    def __init__(self, item_features=None, seed=C.SEED):
        super().__init__(seed)
        self.F = item_features        # (n_items_all, d) sparse, row-indexed by feature_index
        self.feature_index = None

    def fit(self, train, F=None, feature_index=None):
        self.users, self.items = _index(train)
        self.mu = float(train["rating"].mean())
        if F is not None:
            self.F, self.feature_index = F, feature_index
        rows, cols, vals = [], [], []
        for u, grp in train.groupby("user"):
            ui = self.users[u]
            for it, r in zip(grp["item"], grp["rating"]):
                fi = self.feature_index.get(it, -1)
                if fi >= 0:
                    rows.append(ui); cols.append(fi); vals.append(r - self.mu)
        W = sparse.csr_matrix((vals, (rows, cols)),
                              shape=(len(self.users), self.F.shape[0]))
        self.profile = W @ self.F                     # (n_users, d)
        n = sparse.linalg.norm(self.profile, axis=1)
        n[n == 0] = 1.0
        self.pnorm = n
        fn = sparse.linalg.norm(self.F, axis=1)
        fn[fn == 0] = 1.0
        self.fnorm = fn
        return self

    def score(self, users, items):
        """Grouped by user so each profile is multiplied once, not per item."""
        out = np.zeros(len(users))
        by_user = {}
        for n, (u, it) in enumerate(zip(users, items)):
            by_user.setdefault(u, []).append((n, it))
        for u, entries in by_user.items():
            ui = self.users.get(u, -1)
            if ui < 0:
                continue
            idx = np.array([self.feature_index.get(it, -1) for _, it in entries])
            ok = idx >= 0
            if not ok.any():
                continue
            sims = np.asarray((self.F[idx[ok]] @ self.profile[ui].T).todense()).ravel()
            denom = self.pnorm[ui] * self.fnorm[idx[ok]]
            denom[denom == 0] = 1.0
            pos = np.array([n for n, _ in entries])[ok]
            out[pos] = sims / denom
        return out

    def predict_rating(self, users, items):
        return np.clip(self.mu + 2.0 * self.score(users, items), 1.0, 5.0)


class Hybrid(Recommender):
    """Weighted blend of the collaborative and content scores, each standardised.

    Standardising first matters: the two scores live on different scales, so an
    unstandardised blend is really whichever component has the larger variance.
    """
    name = "Hybrid"

    def __init__(self, cf, cb, w=C.HYBRID_WEIGHT, seed=C.SEED):
        super().__init__(seed)
        self.cf, self.cb, self.w = cf, cb, w

    def fit(self, train):
        self.users, self.items = self.cf.users, self.cf.items
        self.mu = self.cf.mu
        return self

    @staticmethod
    def _z(x):
        s = x.std()
        return (x - x.mean()) / s if s > 0 else x * 0.0

    def score(self, users, items):
        a = self._z(self.cf.score(users, items))
        b = self._z(self.cb.score(users, items))
        return self.w * a + (1 - self.w) * b

    def predict_rating(self, users, items):
        return np.clip(0.5 * (self.cf.predict_rating(users, items)
                              + self.cb.predict_rating(users, items)), 1.0, 5.0)


class NeuralMF(Recommender):
    """Embedding MLP, the deep-learning arm.

    Deliberately small. The point is not to win but to test the claim that a
    neural recommender beats a tuned matrix factorisation, which the literature
    has repeatedly failed to reproduce.
    """
    name = "Neural MF"

    def __init__(self, d=C.NEURAL_EMBED, epochs=C.NEURAL_EPOCHS, seed=C.SEED):
        super().__init__(seed)
        self.d, self.epochs = d, epochs

    def fit(self, train):
        import torch
        import torch.nn as nn
        torch.manual_seed(C.SEED)
        torch.use_deterministic_algorithms(True, warn_only=True)
        self.users, self.items = _index(train)
        self.mu = float(train["rating"].mean())
        u = torch.tensor(train["user"].map(self.users).to_numpy(), dtype=torch.long)
        i = torch.tensor(train["item"].map(self.items).to_numpy(), dtype=torch.long)
        y = torch.tensor(train["rating"].to_numpy() - self.mu, dtype=torch.float32)

        class Net(nn.Module):
            def __init__(s, nu, ni, d):
                super().__init__()
                s.eu, s.ei = nn.Embedding(nu, d), nn.Embedding(ni, d)
                nn.init.normal_(s.eu.weight, 0, 0.05)
                nn.init.normal_(s.ei.weight, 0, 0.05)
                s.mlp = nn.Sequential(nn.Linear(2 * d, 64), nn.ReLU(), nn.Linear(64, 1))

            def forward(s, u, i):
                return s.mlp(torch.cat([s.eu(u), s.ei(i)], 1)).squeeze(1)

        net = Net(len(self.users), len(self.items), self.d)
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        lossf = nn.MSELoss()
        n = len(y)
        g = torch.Generator().manual_seed(C.SEED)
        for _ in range(self.epochs):
            perm = torch.randperm(n, generator=g)
            for s in range(0, n, 4096):
                b = perm[s:s + 4096]
                opt.zero_grad()
                loss = lossf(net(u[b], i[b]), y[b])
                loss.backward()
                opt.step()
        net.eval()
        self.net, self.torch = net, torch
        with torch.no_grad():
            self.EU = net.eu.weight.detach().numpy().copy()
            self.EI = net.ei.weight.detach().numpy().copy()
        return self

    def score(self, users, items):
        torch = self.torch
        u = np.array([self.users.get(x, -1) for x in users])
        i = np.array([self.items.get(x, -1) for x in items])
        ok = (u >= 0) & (i >= 0)
        out = np.zeros(len(users))
        if ok.any():
            with torch.no_grad():
                out[ok] = self.net(torch.tensor(u[ok], dtype=torch.long),
                                   torch.tensor(i[ok], dtype=torch.long)).numpy()
        return out

    def predict_rating(self, users, items):
        return np.clip(self.mu + self.score(users, items), 1.0, 5.0)


class ExplicitMF(ALS):
    """The same factorisation fitted to squared error on observed ratings only.

    Kept as a control rather than as a candidate. It exists so the report's
    claim about the objective is reproducible: this arm and the implicit one
    differ in nothing but what they minimise.
    """
    name = "Explicit MF (control)"

    def fit(self, train):
        self.users, self.items = _index(train)
        self.mu = float(train["rating"].mean())
        R = _matrix(train, self.users, self.items).tocsr()
        Rc = R.tocsc()
        nu, ni = R.shape
        P = self.rng.normal(0, 0.1, (nu, self.f))
        Q = self.rng.normal(0, 0.1, (ni, self.f))
        I = np.eye(self.f) * self.reg
        for _ in range(self.iters):
            for u in range(nu):
                idx = R.indices[R.indptr[u]:R.indptr[u + 1]]
                if len(idx) == 0:
                    continue
                Qi = Q[idx]
                P[u] = np.linalg.solve(Qi.T @ Qi + I,
                                       Qi.T @ (R.data[R.indptr[u]:R.indptr[u + 1]] - self.mu))
            for i in range(ni):
                idx = Rc.indices[Rc.indptr[i]:Rc.indptr[i + 1]]
                if len(idx) == 0:
                    continue
                Pu = P[idx]
                Q[i] = np.linalg.solve(Pu.T @ Pu + I,
                                       Pu.T @ (Rc.data[Rc.indptr[i]:Rc.indptr[i + 1]] - self.mu))
        self.P, self.Q = P, Q
        means = train.groupby("item")["rating"].mean()
        self.item_mean = np.full(ni, self.mu)
        for it, m in means.items():
            self.item_mean[self.items[it]] = m
        return self

    def predict_rating(self, users, items):
        return np.clip(self.mu + self.score(users, items), 1.0, 5.0)
