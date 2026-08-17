"""Publication-quality figures for the report. Pure matplotlib, styled to match
the earlier projects (150 dpi, no top/right spines, subtle grid).

Panel titles name the quantity plotted. They do not state the finding: that is
the prose's job, and a chart that argues its own conclusion cannot be read
against the text.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
})

INK = "#1b2a41"
COLD = "#c0392b"
WARM = "#2c6fbb"
ACCENT = "#4d9078"
WARN = "#e0a458"
SERIES = ["#2c6fbb", "#c0392b", "#4d9078", "#e0a458", "#7d5ba6", "#5f6b7a",
          "#b5651d", "#3f7d8c", "#a63d6b", "#6b8f3a"]

SHORT = {"Most popular": "Popularity", "Item-kNN": "Item-kNN",
         "ALS matrix factorisation": "ALS-MF", "Content-based": "Content",
         "Hybrid": "Hybrid", "Neural MF": "Neural MF"}


def _panel(ax, letter, title):
    ax.set_title(f"{letter}. {title}", loc="left", fontweight="bold", fontsize=10)


def _short(n):
    return SHORT.get(n, n)


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------- fig 01
def fig_cohort(funnel, cohort_desc, user_counts, year_counts, path):
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 3.7))
    f = funnel.copy()
    ax[0].barh(f["stage"], f["interactions"] / 1e6, color=WARM, edgecolor="white")
    for i, (v, s) in enumerate(zip(f["interactions"], f["share_kept"])):
        ax[0].text(v / 1e6 + 0.02, i, f"{v:,}  ({s:.1%})", va="center", fontsize=8)
    ax[0].set_xlabel("Interactions (millions)")
    ax[0].invert_yaxis()
    ax[0].set_xlim(0, f["interactions"].max() / 1e6 * 1.45)
    _panel(ax[0], "A", "Interactions surviving each k-core threshold")

    v = np.array(sorted(user_counts))
    ax[1].hist(np.clip(v, 0, 20), bins=np.arange(0.5, 21.5, 1), color=WARM,
               edgecolor="white")
    ax[1].axvline(C.K_CORE, color=COLD, ls="--", lw=1.2)
    ax[1].text(C.K_CORE + 0.3, ax[1].get_ylim()[1] * 0.85, f"k = {C.K_CORE}",
               color=COLD, fontsize=8)
    ax[1].set_xlabel("Ratings per user (raw file, clipped at 20)")
    ax[1].set_ylabel("Users")
    ax[1].set_yscale("log")
    _panel(ax[1], "B", "Ratings per user before filtering")

    y = year_counts.sort_index()
    ax[2].bar(y.index.astype(int), y.values / 1e3, color=ACCENT, edgecolor="white")
    ax[2].set_xlabel("Year")
    ax[2].set_ylabel("Interactions (thousands)")
    _panel(ax[2], "C", "Interactions by year")
    _save(fig, path)


# ------------------------------------------------------------------- fig 02
def fig_protocol(protocol_tbl, scoreable_tbl, path):
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 3.7))
    p = protocol_tbl.copy()
    models = p["model"].tolist()
    x = np.arange(len(models))
    w = 0.38
    ax[0].bar(x - w / 2, p["ndcg_loo"], w, label="Leave-one-out", color=WARM)
    ax[0].bar(x + w / 2, p["ndcg_temporal"], w, label="Global temporal", color=COLD)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([_short(m) for m in models], rotation=30, ha="right")
    ax[0].set_ylabel(f"NDCG@{C.PRIMARY_K}")
    ax[0].legend(fontsize=8, frameon=False)
    _panel(ax[0], "A", f"NDCG@{C.PRIMARY_K} under each evaluation protocol")

    ax[1].barh([_short(m) for m in models], p["gap"], color=WARN, edgecolor="white")
    ax[1].set_xlabel("Leave-one-out minus temporal")
    ax[1].invert_yaxis()
    _panel(ax[1], "B", "Protocol gap by model")

    s = scoreable_tbl
    ax[2].bar(["Users", "Items", "Test rows"],
              [s["share_users"], s["share_items"], s["share_rows"]],
              color=[WARM, ACCENT, COLD], edgecolor="white")
    for i, v in enumerate([s["share_users"], s["share_items"], s["share_rows"]]):
        ax[2].text(i, v + 0.015, f"{v:.1%}", ha="center", fontsize=9)
    ax[2].set_ylim(0, 1.05)
    ax[2].set_ylabel("Share seen in training")
    _panel(ax[2], "C", "Test-period coverage by training data")
    _save(fig, path)


# ------------------------------------------------------------------- fig 03
def fig_accuracy(rank_tbl, rating_tbl, path):
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 3.7))
    r = rank_tbl.sort_values(f"ndcg@{C.PRIMARY_K}")
    ax[0].barh([_short(m) for m in r["model"]], r[f"ndcg@{C.PRIMARY_K}"],
               color=WARM, edgecolor="white")
    ax[0].set_xlabel(f"NDCG@{C.PRIMARY_K}")
    _panel(ax[0], "A", f"NDCG@{C.PRIMARY_K} by model")

    for i, k in enumerate(C.TOP_K):
        ax[1].plot(range(len(rank_tbl)), rank_tbl[f"precision@{k}"], marker="o",
                   ms=4, color=SERIES[i], label=f"K = {k}")
    ax[1].set_xticks(range(len(rank_tbl)))
    ax[1].set_xticklabels([_short(m) for m in rank_tbl["model"]], rotation=30, ha="right")
    ax[1].set_ylabel("Precision@K")
    ax[1].legend(fontsize=8, frameon=False)
    _panel(ax[1], "B", "Precision at three cut-offs")

    rt = rating_tbl.dropna(subset=["rmse"])
    ax[2].bar([_short(m) for m in rt["model"]], rt["rmse"], color=ACCENT, edgecolor="white")
    for i, (v, s) in enumerate(zip(rt["rmse"], rt["share"])):
        ax[2].text(i, v + 0.01, f"{s:.0%} scored", ha="center", fontsize=7.5)
    ax[2].set_ylabel("RMSE")
    ax[2].tick_params(axis="x", rotation=30)
    _panel(ax[2], "C", "Rating RMSE and share of pairs scored")
    _save(fig, path)


# ------------------------------------------------------------------- fig 04
def fig_significance(pair_tbl, ci_tbl, path):
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 3.9))
    p = pair_tbl.copy()
    lab = [f"{_short(a)} vs {_short(b)}" for a, b in zip(p["model_a"], p["model_b"])]
    y = np.arange(len(p))
    ax[0].scatter(p["p_raw"], y, color=WARM, s=22, label="raw")
    ax[0].scatter(p["p_adj"], y, color=COLD, s=22, marker="D", label="BH adjusted")
    ax[0].axvline(0.05, color=INK, ls="--", lw=1)
    ax[0].set_yticks(y)
    ax[0].set_yticklabels(lab, fontsize=7)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("p-value (log scale)")
    ax[0].legend(fontsize=8, frameon=False)
    _panel(ax[0], "A", "Pairwise p-values before and after correction")

    c = ci_tbl
    ax[1].errorbar(c["diff"], np.arange(len(c)),
                   xerr=[c["diff"] - c["lo"], c["hi"] - c["diff"]],
                   fmt="o", color=WARM, ecolor=INK, capsize=3, ms=5)
    ax[1].axvline(0, color=COLD, ls="--", lw=1)
    ax[1].set_yticks(np.arange(len(c)))
    ax[1].set_yticklabels([_short(m) for m in c["model"]], fontsize=8)
    ax[1].set_xlabel(f"NDCG@{C.PRIMARY_K} difference vs baseline")
    _panel(ax[1], "B", "Bootstrap intervals for the difference")

    ax[2].bar([_short(m) for m in ci_tbl["model"]], ci_tbl["width"],
              color=WARN, edgecolor="white")
    ax[2].set_ylabel("95% interval width")
    ax[2].tick_params(axis="x", rotation=30)
    _panel(ax[2], "C", "Interval width by model")
    _save(fig, path)


# ------------------------------------------------------------------- fig 05
def fig_abtest(balance, duration, stratum_tbl, path):
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 3.7))
    b = balance
    ax[0].barh(b["covariate"], b["std_diff"], color=WARM, edgecolor="white")
    for t in (-0.1, 0.1):
        ax[0].axvline(t, color=COLD, ls="--", lw=1)
    ax[0].set_xlabel("Standardised difference")
    ax[0].invert_yaxis()
    _panel(ax[0], "A", "Covariate balance between arms")

    d = duration
    if not d.empty:
        ax[1].plot(d["share_of_period"], d["p"], marker="o", ms=4, color=WARM)
        ax[1].axhline(C.AB_ALPHA, color=COLD, ls="--", lw=1)
        ax[1].set_yscale("log")
    ax[1].set_xlabel("Share of the test period elapsed")
    ax[1].set_ylabel("p-value (log scale)")
    _panel(ax[1], "B", "p-value against elapsed test duration")

    s = stratum_tbl
    if not s.empty:
        col = s.columns[0]
        x = np.arange(len(s))
        ax[2].bar(x - 0.2, s["p_control"], 0.4, label="Control", color=WARM)
        ax[2].bar(x + 0.2, s["p_treatment"], 0.4, label="Treatment", color=COLD)
        ax[2].set_xticks(x)
        ax[2].set_xticklabels(s[col], fontsize=8)
        ax[2].legend(fontsize=8, frameon=False)
    ax[2].set_ylabel("Top-K hit rate")
    _panel(ax[2], "C", "Hit rate by arm within each stratum")
    _save(fig, path)


# ------------------------------------------------------------------- fig 06
def fig_beyond_accuracy(tbl, pop_curve, path):
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 3.7))
    t = tbl
    ax[0].scatter(t[f"ndcg@{C.PRIMARY_K}"], t["coverage"], s=60, color=WARM)
    for _, r in t.iterrows():
        ax[0].annotate(_short(r["model"]), (r[f"ndcg@{C.PRIMARY_K}"], r["coverage"]),
                       fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax[0].set_xlabel(f"NDCG@{C.PRIMARY_K}")
    ax[0].set_ylabel("Catalogue coverage")
    _panel(ax[0], "A", "Accuracy against catalogue coverage")

    ax[1].bar([_short(m) for m in t["model"]], t["popularity_lift"],
              color=WARN, edgecolor="white")
    ax[1].axhline(1.0, color=INK, ls="--", lw=1)
    ax[1].set_ylabel("Popularity lift over catalogue mean")
    ax[1].tick_params(axis="x", rotation=30)
    _panel(ax[1], "B", "Popularity lift by model")

    c = pop_curve
    if not c.empty:
        ax[2].plot(c["popularity_decile"], c["share_of_recommendations"],
                   marker="o", ms=4, color=COLD, label="Recommended")
        ax[2].plot(c["popularity_decile"], c["share_of_catalogue"],
                   marker="s", ms=4, color=WARM, label="Catalogue")
        ax[2].legend(fontsize=8, frameon=False)
    ax[2].set_xlabel("Item popularity decile")
    ax[2].set_ylabel("Share")
    _panel(ax[2], "C", "Exposure against catalogue share by decile")
    _save(fig, path)


# ------------------------------------------------------------------- fig 07
def fig_failures(tax, seg_err, cases, path):
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 3.7))
    t = tax[tax["n"] > 0].sort_values("n")
    ax[0].barh(t["mode"].str.replace("_", " "), t["share_of_failures"],
               color=COLD, edgecolor="white")
    for i, (n, s) in enumerate(zip(t["n"], t["share_of_failures"])):
        ax[0].text(s + 0.005, i, f"{n:,}", va="center", fontsize=8)
    ax[0].set_xlabel("Share of failures")
    _panel(ax[0], "A", "Failures by mode")

    ax[1].bar(seg_err.iloc[:, 0].astype(str), seg_err["rmse"], color=WARM,
              edgecolor="white")
    ax[1].set_ylabel("RMSE")
    ax[1].set_xlabel("Activity tercile")
    _panel(ax[1], "B", "Rating error by activity segment")

    if not cases.empty:
        k = cases.groupby("kind")["error"].mean().sort_values()
        ax[2].barh(k.index.str.replace("_", " "), k.values, color=ACCENT,
                   edgecolor="white")
    ax[2].set_xlabel("Mean predicted minus actual")
    _panel(ax[2], "C", "Prediction error by case-study group")
    _save(fig, path)


# ------------------------------------------------------------------- fig 08
def fig_interpretability(shap_tbl, perm_tbl, pdp, fidelity, path):
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 3.9))
    s = shap_tbl.head(12).iloc[::-1]
    ax[0].barh(s["feature"], s["mean_abs_shap"], color=WARM, edgecolor="white")
    ax[0].set_xlabel("Mean |SHAP value|")
    ax[0].tick_params(axis="y", labelsize=7)
    _panel(ax[0], "A", "Mean absolute SHAP by feature")

    p = perm_tbl.head(12).iloc[::-1]
    ax[1].barh(p["feature"], p["importance"], xerr=p["sd"], color=ACCENT,
               edgecolor="white", error_kw={"lw": 0.7})
    ax[1].set_xlabel("Increase in RMSE when permuted")
    ax[1].tick_params(axis="y", labelsize=7)
    _panel(ax[1], "B", "Permutation importance by feature")

    if pdp is not None and not pdp.empty:
        ax[2].plot(pdp["value"], pdp["prediction"], marker="o", ms=3, color=COLD)
    ax[2].set_xlabel("log(1 + training popularity)")
    ax[2].set_ylabel("Mean surrogate prediction")
    _panel(ax[2], "C", "Partial dependence on item popularity")
    fig.text(0.005, 0.005, f"Surrogate fidelity: R2 = {fidelity['r2']:.3f} on "
             f"{fidelity['n']:,} pairs", fontsize=7.5, color=INK)
    _save(fig, path)


# ------------------------------------------------------------------- fig 09
def fig_qualitative(sent_by_star, theme_tbl, bubble, path):
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 3.7))
    s = pd.Series(sent_by_star).sort_index()
    ax[0].bar(s.index.astype(int), s.values, color=WARM, edgecolor="white")
    ax[0].axhline(0, color=INK, lw=0.8)
    ax[0].set_xlabel("Star rating")
    ax[0].set_ylabel("Mean lexicon sentiment")
    _panel(ax[0], "A", "Review sentiment by star rating")

    t = theme_tbl.head(8).iloc[::-1]
    ax[1].barh([f"{i}" for i in t["theme"]], t["share"], color=ACCENT,
               edgecolor="white")
    for i, (sh, mr) in enumerate(zip(t["share"], t["mean_rating"])):
        ax[1].text(sh + 0.003, i, f"{mr:.1f}*", va="center", fontsize=8)
    ax[1].set_xlabel("Share of reviews")
    ax[1].set_ylabel("Theme")
    _panel(ax[1], "B", "Theme prevalence and mean rating")

    if bubble is not None and not bubble.empty:
        ax[2].hist(bubble["share_inside"], bins=20, color=WARN, edgecolor="white")
        ax[2].axvline(bubble["share_inside"].mean(), color=COLD, ls="--", lw=1.2)
    ax[2].set_xlabel("Share of recommendations in a category already seen")
    ax[2].set_ylabel("Users")
    _panel(ax[2], "C", "Category repetition across users")
    _save(fig, path)
