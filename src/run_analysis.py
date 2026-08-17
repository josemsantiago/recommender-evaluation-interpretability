"""Orchestrator. One command reproduces every figure, table and number.

    cd src && python3 run_analysis.py          # full run
    QUICK=1 python3 run_analysis.py            # reduced budgets, every path still runs

Thread pinning happens before NumPy is imported, because a threaded reduction
leaves its summation order to the scheduler and moves the last bits of every
score. It is also faster here: the fits are small and many.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import pickle
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import config as C
import data as D
import features as F
import models as MO
import metrics as M
import evaluate as E
import stats_tests as S
import abtest as AB
import failures as FA
import interpret as IN
import qualitative as Q
import plots as PL

QUICK = bool(os.environ.get("QUICK"))
if QUICK:
    C.ALS_ITERATIONS = 3
    C.NEURAL_EPOCHS = 1
    C.BOOTSTRAP_N = 100
    C.SHAP_SAMPLE = 300
    C.LIME_CASES = 3
    C.TSNE_SAMPLE = 400
    C.NEGATIVE_SAMPLES = 29

T0 = time.time()


def stage(msg):
    print(f"  [{time.time() - T0:7.1f}s] {msg}", flush=True)


def _round(o, nd=6):
    if isinstance(o, dict):
        return {k: _round(v, nd) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_round(v, nd) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if (isinstance(o, float) and np.isnan(o)) else round(float(o), nd)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def save(df, name):
    df.to_csv(C.OUT_DIR / f"table_{name}.csv", index=False)
    return df


def main():
    R = {"seed": C.SEED, "quick": QUICK}

    # ---------------------------------------------------------------- data
    stage("verifying checksums")
    D.verify_files()
    raw = D.load_ratings()
    stage(f"raw loaded: {len(raw):,} interactions")

    funnel = D.cohort_funnel(raw)
    save(funnel, "cohort_funnel")
    R["funnel"] = funnel.to_dict("records")

    cohort = D.get_cohort(raw)
    R["cohort"] = D.describe_cohort(cohort)
    stage(f"cohort: {len(cohort):,} interactions, {cohort['user'].nunique():,} users")

    raw_user_counts = raw["user"].value_counts()
    year_counts = raw["date"].dt.year.value_counts()
    R["raw"] = {"interactions": len(raw), "users": int(raw["user"].nunique()),
                "items": int(raw["item"].nunique()),
                "share_users_single_rating": float((raw_user_counts == 1).mean()),
                "mean_rating": float(raw["rating"].mean()),
                "share_five_star": float((raw["rating"] == 5).mean())}

    train, val, test = D.temporal_split(cohort)
    R["split"] = {"train": len(train), "val": len(val), "test": len(test),
                  "train_end": str(train["date"].max().date()),
                  "test_start": str(test["date"].min().date())}
    stage(f"split: {len(train):,} / {len(val):,} / {len(test):,}")

    seen_u, seen_i = set(train["user"]), set(train["item"])
    scoreable = {"share_users": float(test["user"].isin(seen_u).mean()),
                 "share_items": float(test["item"].isin(seen_i).mean()),
                 "share_rows": float((test["user"].isin(seen_u)
                                      & test["item"].isin(seen_i)).mean())}
    R["cold_start_exposure"] = scoreable
    stage(f"test rows scoreable at all: {scoreable['share_rows']:.1%}")

    # ------------------------------------------------------------ metadata
    stage("loading product metadata")
    meta = D.load_metadata(items=set(cohort["item"]))
    R["metadata"] = {"products_matched": len(meta),
                     "share_with_price": float(meta["price"].notna().mean()),
                     "share_with_brand": float(meta["brand"].notna().mean()),
                     "share_with_description": float(meta["description"].notna().mean()),
                     "distinct_leaf_categories": int(meta["category_leaf"].nunique())}
    item_tbl = F.item_table(train, meta)
    user_tbl = F.user_table(train, item_tbl)
    segs = F.segments(user_tbl)
    save(segs.groupby("activity_tercile").size().reset_index(name="n"), "segments")
    cat_of = item_tbl.set_index("item")["category_leaf"].to_dict()

    Fmat, findex, fnames = F.content_space(meta)
    R["content_space"] = {"items": int(Fmat.shape[0]), "features": int(Fmat.shape[1])}
    stage(f"content space: {Fmat.shape[0]:,} items x {Fmat.shape[1]:,} features")

    # -------------------------------------------------------------- models
    pop, cnt = E.popularity_map(train)
    rng = np.random.default_rng(C.SEED)
    cands = E.build_candidates(test, train, rng)
    stage(f"candidate sets for {len(cands):,} test users")

    fitted = {}
    stage("fitting Most popular")
    fitted["Most popular"] = MO.MostPopular().fit(train)
    stage("fitting Item-kNN")
    fitted["Item-kNN"] = MO.ItemKNN().fit(train)
    stage("fitting ALS")
    fitted["ALS matrix factorisation"] = MO.ALS().fit(train)
    stage("fitting Content-based")
    cb = MO.ContentBased()
    cb.fit(train, F=Fmat, feature_index=findex)
    fitted["Content-based"] = cb
    stage("fitting Hybrid")
    fitted["Hybrid"] = MO.Hybrid(fitted["ALS matrix factorisation"], cb).fit(train)
    stage("fitting Neural MF")
    fitted["Neural MF"] = MO.NeuralMF().fit(train)

    # ---------------------------------------------------- ranking evaluation
    rank_rows, per_user, rec_by_model = [], {}, {}
    for name in C.MODELS:
        m = fitted[name]
        s, per, users, rec = E.evaluate_model(m, cands, cnt, pop, cat_of)
        s["model"] = name
        rank_rows.append(s)
        per_user[name] = dict(zip(users, per[f"ndcg@{C.PRIMARY_K}"]))
        rec_by_model[name] = rec
        stage(f"evaluated {name}: NDCG@{C.PRIMARY_K}={s[f'ndcg@{C.PRIMARY_K}']:.4f}")
    rank = pd.DataFrame(rank_rows)
    cols = ["model"] + [c for c in rank.columns if c != "model"]
    save(rank[cols], "ranking_metrics")
    R["ranking"] = rank[cols].to_dict("records")

    rat = pd.DataFrame([{**E.rating_accuracy(fitted[n], test), "model": n}
                        for n in C.MODELS])
    save(rat[["model", "rmse", "mae", "n", "share"]], "rating_accuracy")
    R["rating_accuracy"] = rat.to_dict("records")

    # ------------------------------------- objective control: explicit vs implicit
    # The report claims the objective mattered more than the architecture, so the
    # explicit-error arm is refitted here rather than quoted from a tuning run.
    stage("objective control: explicit-error factorisation")
    exp_mf = MO.ExplicitMF().fit(train)
    s_exp, _, _, _ = E.evaluate_model(exp_mf, cands, cnt, pop, cat_of)
    imp = rank[rank["model"] == "ALS matrix factorisation"].iloc[0]
    R["objective_control"] = {
        "explicit_ndcg": s_exp[f"ndcg@{C.PRIMARY_K}"],
        "implicit_ndcg": float(imp[f"ndcg@{C.PRIMARY_K}"]),
        "popularity_ndcg": float(rank[rank["model"] == "Most popular"].iloc[0][f"ndcg@{C.PRIMARY_K}"]),
        "gain_from_objective": float(imp[f"ndcg@{C.PRIMARY_K}"]) - s_exp[f"ndcg@{C.PRIMARY_K}"],
        "factors": C.ALS_FACTORS, "iterations": C.ALS_ITERATIONS}
    save(pd.DataFrame([R["objective_control"]]), "objective_control")
    stage(f"  explicit {s_exp[f'ndcg@{C.PRIMARY_K}']:.4f} vs implicit "
          f"{float(imp[f'ndcg@{C.PRIMARY_K}']):.4f}")

    # ------------------------------------------------- protocol comparison
    stage("leave-one-out protocol")
    loo_train, loo_test = E.leave_one_out_split(cohort)
    loo_cands = E.build_candidates(loo_test, loo_train, np.random.default_rng(C.SEED))
    loo_pop, loo_cnt = E.popularity_map(loo_train)
    proto = []
    for name in C.MODELS:
        cls = {"Most popular": MO.MostPopular, "Item-kNN": MO.ItemKNN,
               "ALS matrix factorisation": MO.ALS, "Neural MF": MO.NeuralMF}.get(name)
        if cls is None:
            continue
        m = cls().fit(loo_train)
        s, _, _, _ = E.evaluate_model(m, loo_cands, loo_cnt, loo_pop, cat_of)
        t = rank[rank["model"] == name].iloc[0]
        proto.append({"model": name,
                      "ndcg_loo": s[f"ndcg@{C.PRIMARY_K}"],
                      "ndcg_temporal": float(t[f"ndcg@{C.PRIMARY_K}"]),
                      "gap": s[f"ndcg@{C.PRIMARY_K}"] - float(t[f"ndcg@{C.PRIMARY_K}"]),
                      "scoreable_loo": s["share_scoreable"],
                      "scoreable_temporal": float(t["share_scoreable"])})
        stage(f"  LOO {name}: {s[f'ndcg@{C.PRIMARY_K}']:.4f}")
    protocol = pd.DataFrame(proto)
    save(protocol, "protocol_comparison")
    R["protocol"] = protocol.to_dict("records")

    # ------------------------------------------------------------ statistics
    stage("hypothesis tests")
    common = sorted(set.intersection(*[set(per_user[n]) for n in C.MODELS]))
    arrs = {n: np.array([per_user[n][u] for u in common]) for n in C.MODELS}
    R["omnibus"] = {"friedman": S.friedman(*[arrs[n] for n in C.MODELS]),
                    "rm_anova": S.repeated_anova([arrs[n] for n in C.MODELS]),
                    "n_users": len(common)}
    pairs = []
    for i, a in enumerate(C.MODELS):
        for b in C.MODELS[i + 1:]:
            t = S.paired_t(arrs[a], arrs[b])
            w = S.wilcoxon(arrs[a], arrs[b])
            pairs.append({"model_a": a, "model_b": b, "mean_a": float(arrs[a].mean()),
                          "mean_b": float(arrs[b].mean()), "mean_diff": t["mean_diff"],
                          "cohen_dz": t["cohen_dz"], "p_t": t["p"],
                          "p_wilcoxon": w["p"], "p_raw": w["p"]})
    bh = S.benjamini_hochberg([p["p_raw"] for p in pairs])
    for p, adj, rej in zip(pairs, bh["p_adjusted"], bh["reject"]):
        p["p_adj"], p["significant"] = adj, rej
    pair_tbl = pd.DataFrame(pairs)
    save(pair_tbl, "pairwise_tests")
    R["pairwise"] = pair_tbl.to_dict("records")
    R["fdr"] = {k: v for k, v in bh.items() if k not in ("p_adjusted", "reject")}
    stage(f"  {bh['n_reject']} of {bh['n_tests']} pairs significant after BH")

    base = C.BASELINE_MODEL
    ci_rows = []
    for n in C.MODELS:
        if n == base:
            continue
        d = S.diff_ci(arrs[n], arrs[base])
        ci_rows.append({"model": n, **d, "width": d["hi"] - d["lo"]})
    ci_tbl = pd.DataFrame(ci_rows)
    save(ci_tbl, "bootstrap_intervals")
    R["intervals"] = ci_tbl.to_dict("records")

    # -------------------------------------------------------------- A/B test
    stage("A/B replay")
    assigned = AB.assign_arms(segs)
    bal = AB.balance_check(assigned, ["user_n_train", "user_mean_rating",
                                      "user_tenure_days", "user_mainstreamness"])
    save(bal, "ab_balance")
    hit = {n: {u: (1.0 if per_user[n].get(u, 0) > 0 else 0.0) for u in per_user[n]}
           for n in C.MODELS}
    replay = AB.run_replay(assigned, hit, base, C.TREATMENT_MODEL)
    res = AB.analyse(replay)
    R["abtest"] = res
    save(replay.groupby("arm")["value"].agg(["size", "mean"]).reset_index(), "ab_arms")
    dates = test.groupby("user")["ts"].min().reset_index()
    dur = AB.duration_curve(replay, dates)
    save(dur, "ab_duration")
    strat = AB.by_stratum(replay, "activity_tercile")
    save(strat, "ab_by_stratum")
    R["ab_by_stratum"] = strat.to_dict("records")
    if res:
        stage(f"  lift {res['primary_proportion']['abs_lift']:+.4f} "
              f"p={res['primary_proportion']['p']:.4g} power={res['achieved_power']:.2f}")

    # ------------------------------------------------------- beyond accuracy
    best = C.TREATMENT_MODEL
    pop_curve = IN.popularity_bias_curve(rec_by_model[best], cnt)
    save(pop_curve, "popularity_bias")
    R["popularity_bias"] = pop_curve.to_dict("records")

    # -------------------------------------------------------------- failures
    stage("failure taxonomy")
    ctx = FA.build_context(train, item_tbl)
    tax, scored = FA.taxonomy(test, fitted[best], ctx)
    save(tax, "failure_modes")
    R["failures"] = tax.to_dict("records")
    cases = FA.case_studies(scored, ctx, item_tbl)
    save(cases, "case_studies")
    R["case_studies"] = cases.to_dict("records")
    seg_err = FA.error_by_segment(scored, segs)
    save(seg_err, "error_by_segment")
    R["error_by_segment"] = seg_err.to_dict("records")

    # -------------------------------------------------------- interpretability
    stage("surrogate + SHAP")
    samp = test.sample(min(20000, len(test)), random_state=C.SEED)[["user", "item"]]
    X, xcols, joined = F.pair_table(samp, user_tbl, item_tbl)
    y = fitted[best].score(joined["user"].tolist(), joined["item"].tolist())
    keep = ~np.isnan(y)
    X, y = X[keep], y[keep]
    sur = IN.fit_surrogate(X, y)
    fid = IN.surrogate_fidelity(sur, X, y)
    R["surrogate_fidelity"] = fid
    stage(f"  surrogate R2 = {fid['r2']:.3f}")
    shap_tbl, sv, Xs, base_val = IN.shap_values(sur, X, xcols)
    save(shap_tbl, "shap_importance")
    R["shap"] = shap_tbl.to_dict("records")
    perm = IN.permutation_scores(sur, X, y, xcols)
    save(perm, "permutation_importance")
    R["permutation"] = perm.to_dict("records")
    lime_tbl = IN.lime_cases(sur, X, xcols)
    save(lime_tbl, "lime_cases")
    abl = IN.ablation(IN.fit_surrogate, {"user features": F.USER_FEATURES,
                                         "item features": F.ITEM_FEATURES},
                      X, y, xcols)
    save(abl, "ablation")
    R["ablation"] = abl.to_dict("records")
    pdp = IN.partial_dependence(sur, X, "log_popularity", xcols)
    save(pdp, "partial_dependence")

    parity = IN.segment_parity(per_user[best], segs, f"ndcg@{C.PRIMARY_K}")
    save(parity, "segment_parity")
    R["segment_parity"] = parity.to_dict("records")

    rec_by_user = {}
    for u, (pos, neg) in list(cands.items())[:4000]:
        if fitted[best].known([u], [pos[0]])[0]:
            ranked, _, _ = E.rank_for_user(fitted[best], u, pos, neg)
            rec_by_user[u] = ranked[:C.PRIMARY_K]
    utrain_cats = ctx["user_categories"]
    bubble = IN.filter_bubble(rec_by_user, cat_of, utrain_cats)
    save(bubble.describe().reset_index(), "filter_bubble_summary")
    R["filter_bubble"] = {"mean_share_inside": float(bubble["share_inside"].mean()),
                          "median_distinct_categories": float(bubble["n_distinct_categories"].median()),
                          "n_users": len(bubble)}

    emb = IN.embedding_map(fitted["ALS matrix factorisation"].Q,
                           labels=[cat_of.get(i) for i in
                                   sorted(fitted["ALS matrix factorisation"].items)])
    save(emb, "embedding_map")

    # ------------------------------------------------------------ qualitative
    stage("qualitative: review text")
    reviews = D.load_reviews()
    sc = Q.score_reviews(reviews, sample=None if not QUICK else 20000)
    val_sent = Q.validate_sentiment(sc)
    R["sentiment_validation"] = val_sent
    stage(f"  sentiment vs stars r = {val_sent['pearson_r']:.3f}")
    theme_tbl, W, tdocs = Q.themes(reviews, sample=40000 if not QUICK else 6000)
    save(theme_tbl, "themes")
    R["themes"] = theme_tbl.to_dict("records")
    R["helpfulness"] = Q.helpfulness(sc)
    pers = Q.personas(user_tbl, segs)
    save(pers, "personas")
    R["personas"] = pers.to_dict("records")

    # --------------------------------------------------------------- figures
    stage("caching figure inputs")
    with open(C.OUT_DIR / "plot_inputs.pkl", "wb") as fh:
        pickle.dump({"funnel": funnel, "cohort_desc": R["cohort"],
                     "user_counts": raw_user_counts.values, "year_counts": year_counts,
                     "protocol": protocol, "scoreable": scoreable, "rank": rank[cols],
                     "rating": rat, "pair_tbl": pair_tbl, "ci_tbl": ci_tbl,
                     "balance": bal, "duration": dur, "stratum": strat,
                     "pop_curve": pop_curve, "tax": tax, "seg_err": seg_err,
                     "cases": cases, "shap_tbl": shap_tbl, "perm": perm, "pdp": pdp,
                     "fidelity": fid,
                     "sent_by_star": val_sent["mean_sentiment_by_star"],
                     "theme_tbl": theme_tbl, "bubble": bubble}, fh, protocol=4)

    stage("drawing figures")
    PL.fig_cohort(funnel, R["cohort"], raw_user_counts.values, year_counts,
                  C.FIG_DIR / "fig01_cohort.png")
    PL.fig_protocol(protocol, scoreable, C.FIG_DIR / "fig02_protocol.png")
    PL.fig_accuracy(rank[cols], rat, C.FIG_DIR / "fig03_accuracy.png")
    PL.fig_significance(pair_tbl, ci_tbl, C.FIG_DIR / "fig04_significance.png")
    PL.fig_abtest(bal, dur, strat, C.FIG_DIR / "fig05_abtest.png")
    PL.fig_beyond_accuracy(rank[cols], pop_curve, C.FIG_DIR / "fig06_beyond_accuracy.png")
    PL.fig_failures(tax, seg_err, cases, C.FIG_DIR / "fig07_failures.png")
    PL.fig_interpretability(shap_tbl, perm, pdp, fid, C.FIG_DIR / "fig08_interpretability.png")
    PL.fig_qualitative(val_sent["mean_sentiment_by_star"], theme_tbl, bubble,
                       C.FIG_DIR / "fig09_qualitative.png")

    R["runtime_sec"] = round(time.time() - T0, 2)
    with open(C.OUT_DIR / "results.json", "w") as f:
        json.dump(_round(R), f, indent=2)
    stage(f"wrote figures/ and outputs/  ({R['runtime_sec']/60:.1f} min)")


if __name__ == "__main__":
    main()
