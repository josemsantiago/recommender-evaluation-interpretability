"""Item features from product metadata, and the user/item covariates the
interpretability and fairness sections read.

Two feature spaces are built and kept apart. The content model needs a sparse
similarity space over the whole catalogue. SHAP and LIME need a small dense
table whose columns a person can name, because an explanation over 5,000 TF-IDF
dimensions explains nothing.
"""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

import config as C


def _price_band(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "unknown"
    for hi, lab in ((10, "under_10"), (25, "10_25"), (50, "25_50"), (100, "50_100")):
        if p < hi:
            return lab
    return "over_100"


def content_space(meta, max_text_features=3000):
    """Sparse item vectors: category, brand, price band, and description text.

    Returns the matrix plus an item -> row index so a model can look items up
    without carrying the frame around.
    """
    m = meta.copy()
    m["price_band"] = m["price"].apply(_price_band)
    m["brand_f"] = m["brand"].fillna("unknown_brand")
    m["cat_f"] = m["category_leaf"].fillna("unknown_cat")
    m["cat2_f"] = m["category_depth2"].fillna("unknown_cat2")
    cats = pd.get_dummies(m[["price_band", "cat_f", "cat2_f"]], sparse=False)
    brand_top = m["brand_f"].value_counts().head(300).index
    m["brand_r"] = np.where(m["brand_f"].isin(brand_top), m["brand_f"], "other_brand")
    brands = pd.get_dummies(m["brand_r"], prefix="brand", sparse=False)
    text = (m["title"].fillna("") + " " +
            m["description"].fillna("").str.slice(0, 600))
    tfidf = TfidfVectorizer(max_features=max_text_features, stop_words="english",
                            min_df=5, sublinear_tf=True)
    T = tfidf.fit_transform(text)
    F = sparse.hstack([sparse.csr_matrix(cats.values.astype(np.float32)),
                       sparse.csr_matrix(brands.values.astype(np.float32)),
                       T], format="csr")
    index = {it: i for i, it in enumerate(m["item"])}
    names = (list(cats.columns) + list(brands.columns)
             + [f"tfidf::{w}" for w in tfidf.get_feature_names_out()])
    return F, index, names


def item_table(train, meta):
    """Dense, named item covariates. This is what SHAP explains."""
    cnt = train["item"].value_counts()
    mean_r = train.groupby("item")["rating"].mean()
    first = train.groupby("item")["ts"].min()
    last = train.groupby("item")["ts"].max()
    t = meta.copy()
    t["n_ratings_train"] = t["item"].map(cnt).fillna(0)
    t["mean_rating_train"] = t["item"].map(mean_r).fillna(train["rating"].mean())
    t["days_since_first"] = ((train["ts"].max() - t["item"].map(first)) / 86400).fillna(-1)
    t["days_since_last"] = ((train["ts"].max() - t["item"].map(last)) / 86400).fillna(-1)
    t["price_known"] = t["price"].notna().astype(int)
    t["price_filled"] = pd.to_numeric(t["price"], errors="coerce").fillna(
        pd.to_numeric(t["price"], errors="coerce").median())
    t["log_sales_rank"] = np.log1p(pd.to_numeric(t["sales_rank"], errors="coerce")).fillna(-1)
    t["desc_len"] = t["description"].fillna("").str.len()
    t["title_len"] = t["title"].fillna("").str.len()
    t["brand_known"] = t["brand"].notna().astype(int)
    t["log_popularity"] = np.log1p(t["n_ratings_train"])
    return t


ITEM_FEATURES = ["log_popularity", "mean_rating_train", "price_filled", "price_known",
                 "log_sales_rank", "n_categories", "n_related", "desc_len",
                 "title_len", "brand_known", "days_since_first", "days_since_last"]

USER_FEATURES = ["user_n_train", "user_mean_rating", "user_rating_sd",
                 "user_tenure_days", "user_category_entropy", "user_mainstreamness"]


def user_table(train, item_tbl):
    """Behavioural user covariates. There are no demographics in this data."""
    g = train.groupby("user")
    pop = train["item"].map(train["item"].value_counts())
    train2 = train.assign(_pop=pop)
    cat = item_tbl.set_index("item")["category_leaf"]
    tc = train.assign(_cat=train["item"].map(cat))

    def entropy(s):
        v = s.value_counts(normalize=True).values
        return float(-(v * np.log2(np.clip(v, 1e-12, None))).sum())

    out = pd.DataFrame({
        "user_n_train": g.size(),
        "user_mean_rating": g["rating"].mean(),
        "user_rating_sd": g["rating"].std().fillna(0.0),
        "user_tenure_days": (g["ts"].max() - g["ts"].min()) / 86400,
        "user_mainstreamness": train2.groupby("user")["_pop"].mean(),
    })
    out["user_category_entropy"] = tc.groupby("user")["_cat"].apply(entropy)
    return out.reset_index().rename(columns={"index": "user"})


def segments(user_tbl):
    """Behavioural terciles used wherever the brief says demographic groups.

    Named so no reader can mistake them for protected attributes.
    """
    s = user_tbl.copy()
    for col, name in (("user_n_train", "activity_tercile"),
                      ("user_tenure_days", "tenure_tercile"),
                      ("user_mainstreamness", "mainstreamness_tercile")):
        s[name] = pd.qcut(s[col].rank(method="first"), 3,
                          labels=["low", "mid", "high"]).astype(str)
    return s


def pair_table(pairs, user_tbl, item_tbl):
    """One row per (user, item) with both sides' covariates, for SHAP and LIME."""
    d = pairs.merge(user_tbl, on="user", how="left").merge(
        item_tbl[["item"] + [c for c in ITEM_FEATURES if c in item_tbl.columns]],
        on="item", how="left")
    cols = USER_FEATURES + ITEM_FEATURES
    X = d[cols].astype(float)
    X = X.fillna(X.median(numeric_only=True)).fillna(0.0)
    return X, cols, d


def standardise(X):
    sc = StandardScaler().fit(X)
    return sc.transform(X), sc
