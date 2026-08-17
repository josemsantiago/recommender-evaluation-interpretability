"""Re-render every figure from the cached plot inputs, without repeating the run.

    cd src && python3 render_figures.py
    cd src && python3 render_figures.py --verify

The pipeline's cost is the model fits, the bootstrap and SHAP, none of which
affect what a figure looks like once the numbers are fixed. run_analysis.py
pickles the arguments the figure code reads into outputs/plot_inputs.pkl and
this replays them in seconds, so a title or a colour is a two-second edit.

--verify MD5s every figure before and after and reports any that moved, which is
what keeps the shortcut honest: if a future edit makes plots.py read something
the cache does not carry, the render stops matching and this says so.

Unpickling is safe here and the trust boundary is worth stating, because loading
a pickle from an untrusted source executes arbitrary code. This file is written
by run_analysis.py on this machine into a gitignored path; it is never fetched,
shared or committed. If it is missing, run the pipeline once.
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import hashlib
import pickle

import config as C
import plots as PL

CACHE = C.OUT_DIR / "plot_inputs.pkl"


def _digests():
    return {p.name: hashlib.md5(p.read_bytes()).hexdigest()
            for p in sorted(C.FIG_DIR.glob("*.png"))}


def main(verify=False):
    if not CACHE.exists():
        sys.exit(f"no cache at {CACHE}\nRun `python3 run_analysis.py` once to create it.")
    d = pickle.loads(CACHE.read_bytes())
    before = _digests() if verify else {}

    PL.fig_cohort(d["funnel"], d["cohort_desc"], d["user_counts"], d["year_counts"],
                  C.FIG_DIR / "fig01_cohort.png")
    PL.fig_protocol(d["protocol"], d["scoreable"], C.FIG_DIR / "fig02_protocol.png")
    PL.fig_accuracy(d["rank"], d["rating"], C.FIG_DIR / "fig03_accuracy.png")
    PL.fig_significance(d["pair_tbl"], d["ci_tbl"], C.FIG_DIR / "fig04_significance.png")
    PL.fig_abtest(d["balance"], d["duration"], d["stratum"], C.FIG_DIR / "fig05_abtest.png")
    PL.fig_beyond_accuracy(d["rank"], d["pop_curve"], C.FIG_DIR / "fig06_beyond_accuracy.png")
    PL.fig_failures(d["tax"], d["seg_err"], d["cases"], C.FIG_DIR / "fig07_failures.png")
    PL.fig_interpretability(d["shap_tbl"], d["perm"], d["pdp"], d["fidelity"],
                            C.FIG_DIR / "fig08_interpretability.png")
    PL.fig_qualitative(d["sent_by_star"], d["theme_tbl"], d["bubble"],
                       C.FIG_DIR / "fig09_qualitative.png")

    print(f"re-rendered {len(list(C.FIG_DIR.glob('*.png')))} figures from {CACHE.name}")
    if verify:
        after = _digests()
        moved = [k for k in sorted(set(before) | set(after)) if before.get(k) != after.get(k)]
        if moved:
            print("  DIFFERS from the pipeline render: " + ", ".join(moved))
            return 1
        print(f"  byte-identical to the pipeline render for all {len(after)} figures")
    return 0


if __name__ == "__main__":
    sys.exit(main(verify="--verify" in sys.argv))
