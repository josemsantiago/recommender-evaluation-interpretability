"""SHAP, LIME, permutation importance, embeddings, and bias measurement.

A recommender's score is not a feature-based prediction, so nothing here claims
to explain the recommender's internals directly. A surrogate is fitted to
reproduce the recommender's score from named user and item covariates, and the
surrogate is what SHAP and LIME explain. The surrogate's fidelity to the model
it stands in for is reported first, because an explanation of a poor surrogate
explains nothing, and that number is what tells the reader how far to trust the
rest of this section.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.manifold import TSNE
from sklearn.metrics import r2_score

import config as C


def fit_surrogate(X, y, seed=C.SEED, n_estimators=200):
    """A forest that predicts the recommender's own score from named features."""
    m = RandomForestRegressor(n_estimators=n_estimators, max_depth=12,
                              min_samples_leaf=20, random_state=seed, n_jobs=-1)
    m.fit(X, y)
    return m


def surrogate_fidelity(model, X, y):
    p = model.predict(X)
    return {"r2": float(r2_score(y, p)),
            "pearson_r": float(np.corrcoef(p, y)[0, 1]),
            "rmse": float(np.sqrt(np.mean((p - y) ** 2))), "n": int(len(y))}


def shap_values(model, X, cols, sample=C.SHAP_SAMPLE, seed=C.SEED):
    """TreeSHAP on the surrogate. Exact for trees, so no sampling error here."""
    import shap
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(sample, len(X)), replace=False)
    Xs = X.iloc[idx] if hasattr(X, "iloc") else X[idx]
    ex = shap.TreeExplainer(model)
    sv = ex.shap_values(Xs, check_additivity=False)
    mean_abs = np.abs(sv).mean(axis=0)
    order = np.argsort(-mean_abs)
    table = pd.DataFrame({"feature": [cols[i] for i in order],
                          "mean_abs_shap": mean_abs[order],
                          "mean_shap": sv.mean(axis=0)[order]})
    table["share"] = table["mean_abs_shap"] / table["mean_abs_shap"].sum()
    return table, sv, Xs, float(ex.expected_value)


def lime_cases(model, X, cols, n=C.LIME_CASES, seed=C.SEED):
    """Local explanations by perturbation, on individual recommendations."""
    from lime.lime_tabular import LimeTabularExplainer
    rng = np.random.default_rng(seed)
    Xv = X.values if hasattr(X, "values") else X
    ex = LimeTabularExplainer(Xv, feature_names=list(cols), mode="regression",
                              random_state=seed, discretize_continuous=True)
    idx = rng.choice(len(Xv), size=min(n, len(Xv)), replace=False)
    rows = []
    for i in idx:
        e = ex.explain_instance(Xv[i], model.predict, num_features=6)
        for feat, w in e.as_list():
            rows.append({"case": int(i), "condition": feat, "weight": float(w)})
    return pd.DataFrame(rows)


def permutation_scores(model, X, y, cols, n_repeats=C.N_PERMUTATIONS, seed=C.SEED):
    """Global importance by breaking one feature at a time.

    Correlated features share credit here, and the report says so rather than
    reading the ranking as if each column were independent.
    """
    r = permutation_importance(model, X, y, n_repeats=min(n_repeats, 10),
                               random_state=seed, n_jobs=-1,
                               scoring="neg_root_mean_squared_error")
    t = pd.DataFrame({"feature": cols, "importance": r.importances_mean,
                      "sd": r.importances_std}).sort_values("importance", ascending=False)
    t["share"] = t["importance"].clip(lower=0) / max(t["importance"].clip(lower=0).sum(), 1e-12)
    return t.reset_index(drop=True)


def ablation(fit_fn, feature_groups, X, y, cols):
    """Refit with each group of columns removed, to price the group."""
    base = fit_fn(X, y)
    b = surrogate_fidelity(base, X, y)["r2"]
    rows = [{"removed": "nothing", "r2": b, "delta": 0.0}]
    for name, group in feature_groups.items():
        keep = [c for c in cols if c not in group]
        if not keep:
            continue
        m = fit_fn(X[keep], y)
        r2 = surrogate_fidelity(m, X[keep], y)["r2"]
        rows.append({"removed": name, "r2": r2, "delta": r2 - b})
    return pd.DataFrame(rows)


def embedding_map(E, labels=None, sample=C.TSNE_SAMPLE, seed=C.SEED):
    """t-SNE of the learned item embedding, coloured by category."""
    rng = np.random.default_rng(seed)
    n = min(sample, len(E))
    idx = rng.choice(len(E), size=n, replace=False)
    ts = TSNE(n_components=2, perplexity=min(C.TSNE_PERPLEXITY, max(5, n // 4)),
              random_state=seed, init="pca", learning_rate="auto")
    Z = ts.fit_transform(np.asarray(E)[idx])
    out = pd.DataFrame(Z, columns=["x", "y"])
    out["idx"] = idx
    if labels is not None:
        out["label"] = [labels[i] for i in idx]
    return out


def partial_dependence(model, X, col, cols, grid=20):
    """One feature swept across its range, everything else held as observed."""
    j = list(cols).index(col)
    Xv = X.values.copy() if hasattr(X, "values") else X.copy()
    qs = np.linspace(0.02, 0.98, grid)
    pts = np.quantile(Xv[:, j], qs)
    out = []
    for v in pts:
        Z = Xv.copy()
        Z[:, j] = v
        out.append({"value": float(v), "prediction": float(model.predict(Z).mean())})
    return pd.DataFrame(out)


# ------------------------------------------------------------ bias measurement
def popularity_bias_curve(rec_items, train_counts, n_bins=10):
    """How exposure is distributed across catalogue popularity deciles."""
    if not rec_items:
        return pd.DataFrame()
    s = pd.Series(train_counts)
    decile = pd.qcut(s.rank(method="first"), n_bins, labels=False)
    dmap = decile.to_dict()
    rec = pd.Series([dmap.get(i) for i in rec_items]).dropna()
    exposure = rec.value_counts(normalize=True).sort_index()
    catalogue = pd.Series(list(dmap.values())).value_counts(normalize=True).sort_index()
    return pd.DataFrame({"popularity_decile": exposure.index.astype(int),
                         "share_of_recommendations": exposure.values,
                         "share_of_catalogue": catalogue.reindex(exposure.index).values})


def segment_parity(per_user_metric, segs, metric_name, col="activity_tercile"):
    """The same metric read within each behavioural segment.

    These are behavioural segments. This data carries no demographics, so no
    claim about demographic fairness can be made from it, and none is.
    """
    d = segs[["user", col]].copy()
    d["value"] = d["user"].map(per_user_metric)
    d = d.dropna(subset=["value"])
    g = d.groupby(col)["value"].agg(["mean", "median", "size"]).reset_index()
    g.columns = [col, "mean", "median", "n"]
    if len(g) > 1:
        g["gap_vs_best"] = g["mean"].max() - g["mean"]
    return g


def filter_bubble(rec_by_user, item_category, user_train_categories):
    """Share of each user's recommendations inside categories they already saw."""
    rows = []
    for u, items in rec_by_user.items():
        seen = user_train_categories.get(u, set())
        if not seen or not items:
            continue
        cats = [item_category.get(i) for i in items]
        inside = sum(1 for c in cats if c in seen)
        rows.append({"user": u, "share_inside": inside / len(cats),
                     "n_distinct_categories": len(set(c for c in cats if c))})
    return pd.DataFrame(rows)
