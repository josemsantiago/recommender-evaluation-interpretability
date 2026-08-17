"""Verified load, the k-core funnel, the temporal split, and the metadata join.

Every quantity config.py asserts is recomputed here and checked, so a changed
download fails loudly rather than shifting the results.
"""
import ast
import gzip
import hashlib
import json
from collections import Counter

import numpy as np
import pandas as pd

import config as C


def _md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def verify_files():
    """Checksum all three inputs before anything reads them."""
    for path, want, label in ((C.RATINGS, C.RATINGS_MD5, "ratings"),
                              (C.META, C.META_MD5, "metadata"),
                              (C.REVIEWS, C.REVIEWS_MD5, "reviews")):
        if not path.exists():
            raise SystemExit(f"missing {label} file: {path}\nSee data/SOURCE.txt.")
        got = _md5(path)
        if got != want:
            raise SystemExit(f"{label} MD5 {got} != expected {want}; refetch per SOURCE.txt.")
    return True


def load_ratings():
    """The interaction log. No header row in the SNAP original."""
    df = pd.read_csv(C.RATINGS, header=None,
                     names=["user", "item", "rating", "ts"],
                     dtype={"user": str, "item": str, "rating": float, "ts": np.int64})
    assert df.shape == (C.RAW_ROWS, C.RAW_COLS), f"raw shape {df.shape}"
    assert df["user"].nunique() == C.RAW_USERS
    assert df["item"].nunique() == C.RAW_ITEMS
    assert set(df["rating"].unique()) <= set(C.VALID_RATINGS), "unexpected rating value"
    yr = pd.to_datetime(df["ts"], unit="s").dt.year
    assert yr.min() >= C.MIN_YEAR and yr.max() <= C.MAX_YEAR, "timestamp outside expected span"
    df["date"] = pd.to_datetime(df["ts"], unit="s")
    return df


def kcore(df, k):
    """Iterated k-core. Drop users and items under k, repeat to a fixed point."""
    cur = df
    while True:
        uc = cur["user"].value_counts()
        ic = cur["item"].value_counts()
        keep = cur["user"].map(uc).ge(k) & cur["item"].map(ic).ge(k)
        if keep.all():
            return cur
        cur = cur[keep]


def cohort_funnel(df):
    """What each k costs, so the choice of 5 is priced rather than assumed."""
    rows = [{"stage": "All interactions", "k": 0, "interactions": len(df),
             "users": df["user"].nunique(), "items": df["item"].nunique(),
             "share_kept": 1.0}]
    for k in C.KCORE_LADDER:
        c = kcore(df, k)
        rows.append({"stage": f"{k}-core", "k": k, "interactions": len(c),
                     "users": c["user"].nunique(), "items": c["item"].nunique(),
                     "share_kept": len(c) / len(df)})
    out = pd.DataFrame(rows)
    out["density"] = out["interactions"] / (out["users"] * out["items"])
    return out


def get_cohort(df):
    """The 5-core, asserted to reproduce the published subset exactly."""
    c = kcore(df, C.K_CORE).sort_values("ts", kind="mergesort").reset_index(drop=True)
    assert len(c) == C.COHORT_ROWS, f"5-core is {len(c):,}, expected {C.COHORT_ROWS:,}"
    assert c["user"].nunique() == C.COHORT_USERS
    assert c["item"].nunique() == C.COHORT_ITEMS
    return c


def temporal_split(cohort):
    """One global time cut. Every training row precedes every test row.

    A per-user split would let a model train on March and be tested on January
    for a different user, which is the leak this avoids.
    """
    n = len(cohort)
    test_at = int(round((1 - C.TEST_FRACTION) * n))
    val_at = int(round((1 - C.TEST_FRACTION - C.VAL_FRACTION) * n))
    train = cohort.iloc[:val_at].copy()
    val = cohort.iloc[val_at:test_at].copy()
    test = cohort.iloc[test_at:].copy()
    assert train["ts"].max() <= val["ts"].min()
    assert val["ts"].max() <= test["ts"].min()
    return train, val, test


def load_metadata(items=None):
    """Product records. These are Python dict literals, not strict JSON."""
    keep = set(items) if items is not None else None
    rows = []
    with gzip.open(C.META, "rt") as f:
        for line in f:
            d = ast.literal_eval(line)
            if keep is not None and d.get("asin") not in keep:
                continue
            cats = d.get("categories") or []
            flat = [c for path in cats for c in path]
            rows.append({
                "item": d.get("asin"),
                "title": d.get("title"),
                "brand": d.get("brand"),
                "price": d.get("price"),
                "sales_rank": (d.get("salesRank") or {}).get("Beauty"),
                "description": d.get("description"),
                "category_leaf": cats[0][-1] if cats and cats[0] else None,
                "category_depth2": cats[0][1] if cats and len(cats[0]) > 1 else None,
                "n_categories": len(set(flat)),
                "n_related": sum(len(v) for v in (d.get("related") or {}).values()),
            })
    return pd.DataFrame(rows)


def load_reviews(users=None):
    """Review text: the only user language in the project."""
    keep = set(users) if users is not None else None
    rows = []
    with gzip.open(C.REVIEWS, "rt") as f:
        for line in f:
            d = json.loads(line)
            if keep is not None and d.get("reviewerID") not in keep:
                continue
            h = d.get("helpful") or [0, 0]
            rows.append({
                "user": d.get("reviewerID"), "item": d.get("asin"),
                "rating": float(d.get("overall")), "ts": int(d.get("unixReviewTime")),
                "text": d.get("reviewText") or "", "summary": d.get("summary") or "",
                "helpful_yes": h[0], "helpful_total": h[1],
            })
    df = pd.DataFrame(rows)
    assert len(df) == C.REVIEW_ROWS or keep is not None
    return df


def describe_cohort(cohort):
    """Headline shape of the evaluable set."""
    uc = cohort["user"].value_counts()
    ic = cohort["item"].value_counts()
    pv = ic.sort_values(ascending=False)
    return {
        "interactions": len(cohort),
        "users": int(cohort["user"].nunique()),
        "items": int(cohort["item"].nunique()),
        "density": len(cohort) / (cohort["user"].nunique() * cohort["item"].nunique()),
        "mean_rating": float(cohort["rating"].mean()),
        "share_five_star": float((cohort["rating"] == 5).mean()),
        "median_per_user": float(uc.median()),
        "median_per_item": float(ic.median()),
        "top1pct_item_share": float(pv.iloc[:max(1, len(pv) // 100)].sum() / len(cohort)),
        "first_date": str(cohort["date"].min().date()),
        "last_date": str(cohort["date"].max().date()),
    }
