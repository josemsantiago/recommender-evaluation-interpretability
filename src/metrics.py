"""Accuracy, ranking, beyond-accuracy and business-proxy metrics.

Kept in three groups on purpose. A model can predict ratings well and rank
badly, rank well and recommend nothing but bestsellers, and do all of that while
the business metric the brief asks for is not observable in this data at all.
"""
import numpy as np

import config as C


# ------------------------------------------------------------------ accuracy
def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


# ------------------------------------------------------------------- ranking
def dcg(rels):
    rels = np.asarray(rels, dtype=float)
    return float(np.sum(rels / np.log2(np.arange(2, len(rels) + 2))))


def ndcg_at_k(ranked_rel, k):
    ideal = sorted(ranked_rel, reverse=True)[:k]
    d, i = dcg(ranked_rel[:k]), dcg(ideal)
    return d / i if i > 0 else 0.0


def precision_at_k(ranked_rel, k):
    return float(np.sum(np.asarray(ranked_rel[:k]) > 0) / k)


def recall_at_k(ranked_rel, k, n_relevant):
    if n_relevant == 0:
        return 0.0
    return float(np.sum(np.asarray(ranked_rel[:k]) > 0) / n_relevant)


def average_precision(ranked_rel, k):
    rel = np.asarray(ranked_rel[:k]) > 0
    if not rel.any():
        return 0.0
    hits = np.cumsum(rel)
    prec = hits / np.arange(1, len(rel) + 1)
    return float(np.sum(prec * rel) / rel.sum())


def hit_rate(ranked_rel, k):
    return float(np.any(np.asarray(ranked_rel[:k]) > 0))


def reciprocal_rank(ranked_rel):
    nz = np.nonzero(np.asarray(ranked_rel) > 0)[0]
    return float(1.0 / (nz[0] + 1)) if len(nz) else 0.0


# --------------------------------------------------- beyond accuracy
def coverage(recommended_items, catalogue):
    """Share of the catalogue that ever appears in anyone's top-K.

    The candidate set includes held-out positives, some of which are items the
    training data never saw, so they are excluded from the numerator: an item
    outside the catalogue cannot be a share of it. Counting them produced a
    coverage above 1.
    """
    cat = set(catalogue)
    if not cat:
        return 0.0
    return float(len(set(recommended_items) & cat) / len(cat))


def novelty(recommended_items, popularity):
    """Mean self-information of what was recommended. Popular items score low."""
    vals = []
    for it in recommended_items:
        p = popularity.get(it, 0.0)
        if p > 0:
            vals.append(-np.log2(p))
    return float(np.mean(vals)) if vals else 0.0


def intra_list_diversity(items, category_of):
    """One minus the share of recommended pairs sharing a leaf category."""
    cats = [category_of.get(i) for i in items]
    cats = [c for c in cats if c is not None]
    n = len(cats)
    if n < 2:
        return 0.0
    same = sum(1 for a in range(n) for b in range(a + 1, n) if cats[a] == cats[b])
    total = n * (n - 1) / 2
    return float(1.0 - same / total)


def gini(counts):
    """Concentration of exposure across items. 0 is uniform, 1 is one winner."""
    x = np.sort(np.asarray(list(counts), dtype=float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    return float((2 * np.sum((np.arange(1, n + 1)) * x) / (n * x.sum())) - (n + 1) / n)


def popularity_lift(recommended_items, train_counts):
    """Mean training popularity of recommendations over the catalogue mean.

    Above 1 means the model leans on bestsellers more than the catalogue does.
    """
    if not recommended_items:
        return 0.0
    rec = np.mean([train_counts.get(i, 0) for i in recommended_items])
    base = np.mean(list(train_counts.values())) if train_counts else 1.0
    return float(rec / base) if base else 0.0


# ------------------------------------------------------- business proxies
def top_k_hit_proxy(hits, n_users):
    """The brief asks for CTR and conversion; neither is observable here.

    This is the stated proxy: the share of users for whom a held-out positive
    reached the top K. It is reported under its own name, never as conversion.
    """
    return float(hits / n_users) if n_users else 0.0
