"""The evaluation harness: candidate sets, per-user ranking, and the protocol
comparison that is this study's central experiment.

Two protocols are run over the same models and the same cohort:

  global-temporal  one time cut for everyone. Honest about deployment, and it
                   leaves a third of the test set unscoreable by design.
  leave-one-out    each user's last interaction held out. The convention in most
                   published work, and it guarantees every test user has history,
                   which is exactly why it flatters a model.

The gap between them is reported rather than assumed.
"""
import numpy as np
import pandas as pd

import config as C
import metrics as M


def popularity_map(train):
    c = train["item"].value_counts()
    return (c / c.sum()).to_dict(), c.to_dict()


def build_candidates(test, train, rng, n_neg=C.NEGATIVE_SAMPLES):
    """Per user: held-out positives plus sampled unseen items.

    Sampling negatives rather than ranking the whole catalogue is the standard
    protocol, and it is also known to distort metrics, so the report says which
    protocol produced which number.
    """
    seen = train.groupby("user")["item"].apply(set).to_dict()
    all_items = train["item"].unique()
    out = {}
    for u, grp in test.groupby("user"):
        pos = [i for i, r in zip(grp["item"], grp["rating"]) if r >= C.RELEVANCE_THRESHOLD]
        if not pos:
            continue
        known = seen.get(u, set()) | set(grp["item"])
        neg, guard = [], 0
        while len(neg) < n_neg and guard < n_neg * 20:
            cand = all_items[rng.integers(0, len(all_items), n_neg)]
            neg += [c for c in cand if c not in known]
            guard += n_neg
        out[u] = (pos, list(dict.fromkeys(neg))[:n_neg])
    return out


def rank_for_user(model, user, pos, neg):
    items = list(pos) + list(neg)
    s = model.score([user] * len(items), items)
    order = np.argsort(-s, kind="mergesort")
    ranked = [items[i] for i in order]
    rel = [1 if it in set(pos) else 0 for it in ranked]
    return ranked, rel, s[order]


def evaluate_model(model, candidates, train_counts, pop, cat_of, ks=C.TOP_K):
    """Per-user metrics, returned per user so the tests can be paired."""
    per = {f"ndcg@{k}": [] for k in ks}
    per.update({f"precision@{k}": [] for k in ks})
    per.update({f"recall@{k}": [] for k in ks})
    per.update({f"map@{k}": [] for k in ks})
    per.update({f"hit@{k}": [] for k in ks})
    per["mrr"] = []
    rec_all, users = [], []
    scoreable = 0
    for u, (pos, neg) in candidates.items():
        if not model.known([u], [pos[0]])[0]:
            # cold start for this model: it cannot rank at all.
            for key in per:
                per[key].append(0.0)
            users.append(u)
            continue
        scoreable += 1
        ranked, rel, _ = rank_for_user(model, u, pos, neg)
        for k in ks:
            per[f"ndcg@{k}"].append(M.ndcg_at_k(rel, k))
            per[f"precision@{k}"].append(M.precision_at_k(rel, k))
            per[f"recall@{k}"].append(M.recall_at_k(rel, k, len(pos)))
            per[f"map@{k}"].append(M.average_precision(rel, k))
            per[f"hit@{k}"].append(M.hit_rate(rel, k))
        per["mrr"].append(M.reciprocal_rank(rel))
        rec_all += ranked[:C.PRIMARY_K]
        users.append(u)
    summary = {k: float(np.mean(v)) if v else 0.0 for k, v in per.items()}
    summary["n_users"] = len(candidates)
    summary["n_scoreable"] = scoreable
    summary["share_scoreable"] = scoreable / len(candidates) if candidates else 0.0
    summary["coverage"] = M.coverage(rec_all, train_counts.keys())
    summary["novelty"] = M.novelty(rec_all, pop)
    summary["popularity_lift"] = M.popularity_lift(rec_all, train_counts)
    summary["gini_exposure"] = M.gini(pd.Series(rec_all).value_counts().values) if rec_all else 0.0
    summary["intra_list_diversity"] = float(np.mean([
        M.intra_list_diversity(rec_all[i:i + C.PRIMARY_K], cat_of)
        for i in range(0, max(1, len(rec_all) - C.PRIMARY_K), C.PRIMARY_K)
    ])) if rec_all else 0.0
    return summary, per, users, rec_all


def rating_accuracy(model, test):
    """RMSE and MAE on the pairs the model can actually score.

    Reported alongside how many pairs that was, because an RMSE computed on the
    easy 62% is not comparable to one computed on everything.
    """
    ok = model.known(test["user"].tolist(), test["item"].tolist())
    if ok.sum() == 0:
        return {"rmse": float("nan"), "mae": float("nan"), "n": 0, "share": 0.0}
    sub = test[ok]
    p = model.predict_rating(sub["user"].tolist(), sub["item"].tolist())
    return {"rmse": M.rmse(sub["rating"], p), "mae": M.mae(sub["rating"], p),
            "n": int(ok.sum()), "share": float(ok.mean())}


def leave_one_out_split(cohort):
    """Each user's chronologically last interaction becomes the test item.

    This is the protocol most published comparisons use. It cannot produce a
    cold-start user, which is precisely the criticism the temporal split makes
    of it.
    """
    c = cohort.sort_values("ts", kind="mergesort")
    last = c.groupby("user").tail(1)
    train = c.drop(last.index)
    return train, last
