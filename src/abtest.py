"""An offline A/B replay, and the honest accounting of what it is not.

No live users can be assigned to arms on a historical log, so this is a replay:
users are randomised once, stratified on behaviour, and the held-out period is
scored under whichever model their arm assigns. That answers "which model would
have ranked these users' held-out items better", not "which model would have
changed what these users did". The second question needs a live experiment and
this data cannot answer it. Every function here is named for the replay.
"""
import numpy as np
import pandas as pd

import config as C
import stats_tests as S


def assign_arms(user_tbl, seed=C.SEED, strata=C.AB_STRATA):
    """Stratified randomisation, so the arms match on activity and tenure.

    Randomising without strata would let one arm draw more heavy users, and
    heavy users are easier to recommend to, which would move the primary metric
    for a reason that has nothing to do with the model.
    """
    rng = np.random.default_rng(seed)
    d = user_tbl.copy()
    have = [s for s in strata if s in d.columns]
    d["_stratum"] = d[have].astype(str).agg("|".join, axis=1) if have else "all"
    arm = np.empty(len(d), dtype=object)
    for _, idx in d.groupby("_stratum").groups.items():
        pos = d.index.get_indexer(idx)
        order = rng.permutation(len(pos))
        half = len(pos) // 2
        arm[pos[order[:half]]] = "control"
        arm[pos[order[half:]]] = "treatment"
    d["arm"] = arm
    return d


def balance_check(assigned, cols):
    """Did randomisation actually balance the arms? Reported, not assumed."""
    rows = []
    for c in cols:
        if c not in assigned.columns:
            continue
        a = assigned.loc[assigned["arm"] == "control", c].astype(float)
        b = assigned.loc[assigned["arm"] == "treatment", c].astype(float)
        t = S.paired_t(a.values[:min(len(a), len(b))], b.values[:min(len(a), len(b))])
        pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        rows.append({"covariate": c, "control_mean": float(a.mean()),
                     "treatment_mean": float(b.mean()),
                     "std_diff": float((b.mean() - a.mean()) / pooled) if pooled else 0.0,
                     "p": t["p"]})
    return pd.DataFrame(rows)


def run_replay(assigned, per_user_metric, control_name, treatment_name):
    """Score each user under their assigned arm's model.

    per_user_metric maps model name -> {user: value}. A user contributes exactly
    one observation, from one arm, which is what makes the two samples
    independent and the two-sample test the right one.
    """
    rows = []
    for _, r in assigned.iterrows():
        model = control_name if r["arm"] == "control" else treatment_name
        v = per_user_metric.get(model, {}).get(r["user"])
        if v is None:
            continue
        rows.append({"user": r["user"], "arm": r["arm"], "model": model, "value": v,
                     **{s: r[s] for s in C.AB_STRATA if s in assigned.columns}})
    return pd.DataFrame(rows)


def analyse(replay, threshold=0.0):
    """Primary and secondary readouts with the tests the brief names.

    Primary is a proportion, so it takes a chi-square. The continuous secondary
    takes a two-sample t. Both are reported with an interval, because a p-value
    without an effect size says only that the sample was large.
    """
    c = replay[replay["arm"] == "control"]["value"].to_numpy(float)
    t = replay[replay["arm"] == "treatment"]["value"].to_numpy(float)
    if len(c) == 0 or len(t) == 0:
        return {}
    xc, xt = int((c > threshold).sum()), int((t > threshold).sum())
    prop = S.two_proportion_test(xc, len(c), xt, len(t))
    from scipy import stats as _st
    tt, pp = _st.ttest_ind(t, c, equal_var=False)
    pooled = np.sqrt((c.var(ddof=1) + t.var(ddof=1)) / 2)
    return {
        "n_control": len(c), "n_treatment": len(t),
        "primary_proportion": prop,
        "secondary_mean_control": float(c.mean()),
        "secondary_mean_treatment": float(t.mean()),
        "secondary_t": float(tt), "secondary_p": float(pp),
        "secondary_cohen_d": float((t.mean() - c.mean()) / pooled) if pooled else 0.0,
        "required_n_per_arm": S.two_proportion_sample_size(xc / len(c)),
        "achieved_power": S.achieved_power_two_proportions(
            min(len(c), len(t)), xc / len(c), xt / len(t)),
    }


def by_stratum(replay, stratum, threshold=0.0):
    """The same readout within each stratum.

    Reported because an average lift can hide an arm that helps heavy users and
    harms light ones, which is the case worth catching.
    """
    rows = []
    for name, g in replay.groupby(stratum):
        c = g[g["arm"] == "control"]["value"].to_numpy(float)
        t = g[g["arm"] == "treatment"]["value"].to_numpy(float)
        if len(c) < 30 or len(t) < 30:
            continue
        r = S.two_proportion_test(int((c > threshold).sum()), len(c),
                                  int((t > threshold).sum()), len(t))
        rows.append({stratum: name, "n_control": len(c), "n_treatment": len(t),
                     "p_control": r["p_control"], "p_treatment": r["p_treatment"],
                     "abs_lift": r["abs_lift"], "p": r["p"]})
    return pd.DataFrame(rows)


def duration_curve(replay, dates, n_points=12):
    """How the readout would have looked if the test had been stopped early.

    Stopping when the p-value first dips is the commonest way an A/B test lies,
    so the curve is reported rather than a single end-of-period number.
    """
    if dates is None or replay.empty:
        return pd.DataFrame()
    d = replay.merge(dates, on="user", how="left").dropna(subset=["ts"])
    d = d.sort_values("ts")
    out = []
    for q in np.linspace(1 / n_points, 1.0, n_points):
        cut = d.iloc[: max(60, int(q * len(d)))]
        c = cut[cut["arm"] == "control"]["value"].to_numpy(float)
        t = cut[cut["arm"] == "treatment"]["value"].to_numpy(float)
        if len(c) < 30 or len(t) < 30:
            continue
        r = S.two_proportion_test(int((c > 0).sum()), len(c), int((t > 0).sum()), len(t))
        out.append({"share_of_period": float(q), "n": len(cut),
                    "abs_lift": r["abs_lift"], "p": r["p"],
                    "significant": bool(r["p"] < C.AB_ALPHA)})
    return pd.DataFrame(out)
