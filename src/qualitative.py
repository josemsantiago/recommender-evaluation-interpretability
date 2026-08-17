"""Thematic and sentiment analysis of real review text.

The brief asks for 20-30 user interviews and in-app Likert surveys. Neither can
be conducted on a log collected a decade ago, and inventing participants would
be fabricated evidence, so this module reads the 198,502 reviews the cohort's
own users wrote. That is real user language captured at the time of use, and it
covers the same users the quantitative half evaluates.
"""
import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

import config as C

# A small lexicon, deliberately visible. A trained sentiment model would be more
# accurate and far less inspectable, and every score here is checked against the
# star rating the same user left, which is the ground truth this data does have.
POSITIVE = {"love", "great", "excellent", "perfect", "wonderful", "amazing", "best",
            "recommend", "works", "happy", "soft", "smooth", "gentle", "worth",
            "favorite", "beautiful", "nice", "good", "pleased", "impressed"}
NEGATIVE = {"waste", "terrible", "awful", "horrible", "worst", "disappointed",
            "disappointing", "broke", "broken", "return", "returned", "refund",
            "cheap", "useless", "irritated", "burn", "rash", "allergic", "fake",
            "smell", "greasy", "expensive", "never"}
NEGATORS = {"not", "no", "never", "nothing", "didn't", "doesn't", "don't", "wasn't"}

TOKEN = re.compile(r"[a-z']+")


def tokens(text):
    return TOKEN.findall(str(text).lower())


def lexicon_sentiment(text):
    """Signed score with a one-token negation window.

    Returns the score and the counts behind it so a reader can audit any row
    rather than trust a single number.
    """
    ws = tokens(text)
    pos = neg = 0
    for i, w in enumerate(ws):
        flip = i > 0 and ws[i - 1] in NEGATORS
        if w in POSITIVE:
            neg, pos = (neg + 1, pos) if flip else (neg, pos + 1)
        elif w in NEGATIVE:
            pos, neg = (pos + 1, neg) if flip else (pos, neg + 1)
    total = pos + neg
    return {"sentiment": (pos - neg) / total if total else 0.0,
            "n_pos": pos, "n_neg": neg, "n_tokens": len(ws)}


def score_reviews(reviews, sample=None, seed=C.SEED):
    d = reviews if sample is None else reviews.sample(
        min(sample, len(reviews)), random_state=seed)
    sc = pd.DataFrame([lexicon_sentiment(t) for t in d["text"]], index=d.index)
    out = pd.concat([d[["user", "item", "rating", "ts"]], sc], axis=1)
    out["helpful_yes"] = d["helpful_yes"].values
    out["helpful_total"] = d["helpful_total"].values
    return out


def validate_sentiment(scored):
    """Does the lexicon agree with the star rating the same user left?

    This is the check that decides whether any theme built on it can be trusted.
    """
    x = scored["sentiment"].to_numpy(float)
    y = scored["rating"].to_numpy(float)
    r = float(np.corrcoef(x, y)[0, 1])
    by_star = scored.groupby("rating")["sentiment"].agg(["mean", "count"])
    hi, lo = scored[scored["rating"] >= 4], scored[scored["rating"] <= 2]
    return {"pearson_r": r,
            "mean_sentiment_by_star": by_star["mean"].round(4).to_dict(),
            "n_by_star": by_star["count"].to_dict(),
            "mean_high_star": float(hi["sentiment"].mean()),
            "mean_low_star": float(lo["sentiment"].mean()),
            "separation": float(hi["sentiment"].mean() - lo["sentiment"].mean())}


def themes(reviews, n_topics=8, sample=40_000, seed=C.SEED):
    """LDA themes over review text, reported with the words that define them."""
    d = reviews.sample(min(sample, len(reviews)), random_state=seed)
    cv = CountVectorizer(max_features=4000, stop_words="english", min_df=20,
                         max_df=0.4, token_pattern=r"[a-z][a-z']+")
    X = cv.fit_transform(d["text"].fillna(""))
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=seed,
                                    learning_method="batch", max_iter=12)
    W = lda.fit_transform(X)
    vocab = np.array(cv.get_feature_names_out())
    rows = []
    assign = W.argmax(axis=1)
    for t in range(n_topics):
        top = vocab[np.argsort(-lda.components_[t])[:12]]
        mask = assign == t
        rows.append({"theme": t, "share": float(mask.mean()),
                     "mean_rating": float(d["rating"].to_numpy()[mask].mean()) if mask.any() else np.nan,
                     "terms": ", ".join(top)})
    return pd.DataFrame(rows).sort_values("share", ascending=False), W, d


def theme_by_outcome(theme_tbl, scored):
    """Which themes attach to the ratings a recommender would call a success."""
    return theme_tbl.assign(
        polarity=np.where(theme_tbl["mean_rating"] >= 4.0, "positive", "negative"))


def personas(user_tbl, segs, n=4):
    """Personas built from behaviour, not invented biography.

    Each is a real segment with real counts; nothing here describes a person who
    does not exist in the data.
    """
    d = segs.merge(user_tbl, on="user", how="left", suffixes=("", "_y"))
    rows = []
    for (act, main), g in d.groupby(["activity_tercile", "mainstreamness_tercile"]):
        if len(g) < 100:
            continue
        rows.append({
            "persona": f"{act} activity / {main} mainstreamness",
            "n_users": len(g),
            "median_ratings": float(g["user_n_train"].median()),
            "mean_rating_given": float(g["user_mean_rating"].mean()),
            "median_tenure_days": float(g["user_tenure_days"].median()),
            "mean_category_entropy": float(g["user_category_entropy"].mean()),
        })
    return pd.DataFrame(rows).sort_values("n_users", ascending=False).head(n * 2)


def helpfulness(scored, min_votes=5):
    """Do readers agree with the reviews the lexicon calls negative?

    The helpfulness vote is the closest thing this data has to a second opinion.
    """
    d = scored[scored["helpful_total"] >= min_votes].copy()
    if d.empty:
        return {}
    d["ratio"] = d["helpful_yes"] / d["helpful_total"]
    return {"n": len(d),
            "mean_ratio_positive": float(d[d["sentiment"] > 0]["ratio"].mean()),
            "mean_ratio_negative": float(d[d["sentiment"] < 0]["ratio"].mean()),
            "corr_sentiment_ratio": float(np.corrcoef(d["sentiment"], d["ratio"])[0, 1])}
