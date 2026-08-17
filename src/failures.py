"""Failure-mode taxonomy, case studies, and the frequency of each mode.

Every failed recommendation is assigned to exactly one mode, tested in the order
config.FAILURE_MODES lists, so the categories partition the failures instead of
overlapping and double-counting them.
"""
import hashlib

import numpy as np
import pandas as pd

import config as C


def _pseudonym(uid):
    """Stable short hash of a reviewer id.

    The source ids are pseudonymous and already public, but the published case
    studies attach an inference to each one ("this recommendation failed
    catastrophically"), and pairing a characterisation with an identifier is
    avoidable. The hash keeps rows traceable inside a run without republishing
    the identifier alongside the claim.
    """
    return "u" + hashlib.sha256(str(uid).encode()).hexdigest()[:10]


def classify(row, train_user_counts, train_item_counts, item_last_seen,
             user_categories, item_category, train_end_ts):
    """One failure, one label. Order matters and is documented in config."""
    if train_user_counts.get(row["user"], 0) <= C.COLD_START_USER_MAX:
        return "cold_start_user"
    if train_item_counts.get(row["item"], 0) <= C.COLD_START_ITEM_MAX:
        return "cold_start_item"
    if row.get("pred_rating") is not None and not np.isnan(row.get("pred_rating", np.nan)):
        if row["pred_rating"] - row["rating"] >= C.CATASTROPHIC_GAP:
            return "catastrophic"
    pop_rank = row.get("pop_percentile", 0.0)
    if pop_rank >= 0.95 and row["rating"] <= 3:
        return "popularity_bias"
    cats = user_categories.get(row["user"], set())
    if item_category.get(row["item"]) in cats and row["rating"] <= 3:
        return "filter_bubble"
    last = item_last_seen.get(row["item"])
    if last is not None and (train_end_ts - last) / 86400 > 365:
        return "temporal_drift"
    return "other"


def build_context(train, item_tbl):
    """Everything classify() needs, computed once."""
    tuc = train["user"].value_counts().to_dict()
    tic = train["item"].value_counts().to_dict()
    last = train.groupby("item")["ts"].max().to_dict()
    cat = item_tbl.set_index("item")["category_leaf"].to_dict()
    ucat = train.assign(_c=train["item"].map(cat)).groupby("user")["_c"].apply(
        lambda s: set(x for x in s if x is not None)).to_dict()
    ranks = train["item"].value_counts().rank(pct=True).to_dict()
    return {"train_user_counts": tuc, "train_item_counts": tic,
            "item_last_seen": last, "user_categories": ucat,
            "item_category": cat, "train_end_ts": int(train["ts"].max()),
            "pop_percentile": ranks}


def taxonomy(test, model, ctx, threshold=C.RELEVANCE_THRESHOLD):
    """Label every test interaction the model got wrong, then count the modes.

    A failure is a held-out interaction the user rated below the relevance
    threshold that the model nonetheless scored highly, or one it could not
    score at all.
    """
    d = test.copy()
    d["pred_rating"] = model.predict_rating(d["user"].tolist(), d["item"].tolist())
    d["scoreable"] = model.known(d["user"].tolist(), d["item"].tolist())
    d["pop_percentile"] = d["item"].map(ctx["pop_percentile"]).fillna(0.0)
    d["error"] = d["pred_rating"] - d["rating"]
    failed = d[(d["rating"] < threshold) & (d["pred_rating"] >= threshold)].copy()
    if failed.empty:
        return pd.DataFrame(), d
    failed["mode"] = [
        classify(r, ctx["train_user_counts"], ctx["train_item_counts"],
                 ctx["item_last_seen"], ctx["user_categories"],
                 ctx["item_category"], ctx["train_end_ts"])
        for _, r in failed.iterrows()]
    counts = failed["mode"].value_counts()
    rows = []
    for m in C.FAILURE_MODES:
        sub = failed[failed["mode"] == m]
        rows.append({"mode": m, "n": int(counts.get(m, 0)),
                     "share_of_failures": float(counts.get(m, 0) / len(failed)),
                     "share_of_test": float(counts.get(m, 0) / len(d)),
                     "mean_overprediction": float(sub["error"].mean()) if len(sub) else 0.0,
                     "mean_actual_rating": float(sub["rating"].mean()) if len(sub) else 0.0})
    return pd.DataFrame(rows), d


def case_studies(scored, ctx, item_tbl, n_each=3, seed=C.SEED):
    """Full context for a handful of successes, failures and edge cases.

    Every field is drawn from the data; nothing is narrated beyond what the row
    and the product record actually say.
    """
    rng = np.random.default_rng(seed)
    title = item_tbl.set_index("item")["title"].to_dict()
    cat = item_tbl.set_index("item")["category_leaf"].to_dict()
    out = []

    def take(d, label, n):
        if d.empty:
            return
        idx = rng.choice(len(d), size=min(n, len(d)), replace=False)
        for i in idx:
            r = d.iloc[int(i)]
            out.append({
                "kind": label, "user": _pseudonym(r["user"]), "item": r["item"],
                "product": (title.get(r["item"]) or "")[:70],
                "category": cat.get(r["item"]),
                "actual_rating": float(r["rating"]),
                "predicted_rating": float(r["pred_rating"]),
                "error": float(r["error"]),
                "user_history_in_train": int(ctx["train_user_counts"].get(r["user"], 0)),
                "item_ratings_in_train": int(ctx["train_item_counts"].get(r["item"], 0)),
                "item_popularity_pct": float(r.get("pop_percentile", 0.0)),
            })

    good = scored[(scored["rating"] >= 5) & (scored["error"].abs() <= 0.3)]
    bad = scored[(scored["rating"] <= 2) & (scored["error"] >= C.CATASTROPHIC_GAP)]
    cold = scored[~scored["scoreable"]]
    head = scored[scored["pop_percentile"] >= 0.99]
    take(good, "successful", n_each)
    take(bad, "catastrophic", n_each)
    take(cold, "unscoreable_cold_start", n_each)
    take(head, "head_of_catalogue", n_each)
    return pd.DataFrame(out)


def error_by_segment(scored, segs, col="activity_tercile"):
    """Where the errors land across behavioural segments."""
    d = scored.merge(segs[["user", col]], on="user", how="left")
    g = d.groupby(col).agg(n=("error", "size"), mean_error=("error", "mean"),
                           rmse=("error", lambda e: float(np.sqrt(np.mean(e ** 2)))),
                           mean_actual=("rating", "mean"))
    return g.reset_index()
