# Evaluating and Interpreting an E-Commerce Recommender: Protocol, A/B Replay, Failure Modes, and Explanation Fidelity

A reproducible evaluation of **how a recommender should be judged**, run on
198,502 Amazon Beauty interactions whose users and items both clear a 5-core
threshold. Six recommenders, two evaluation protocols, an offline A/B replay,
a failure taxonomy, and SHAP and LIME applied to a surrogate whose fidelity is
reported before anything is read off it.

## What this does

Builds six recommenders on Amazon's published ratings, then spends almost all of
its effort on the evaluation rather than on the recommenders. It starts by
showing that most of the file cannot be evaluated at all.

**The cohort comes first.** 73.3% of the 1,210,271 users in the raw file rate
exactly once, so they carry no history to recommend from and no held-out item to
score against. An iterated 5-core leaves **198,502 interactions, 22,363 users and
12,101 items**, which is 9.8% of the file. That cohort reproduces McAuley's
published 5-core subset exactly, so the review text and the interaction log
describe the same people.

**Experiments:** two evaluation protocols on identical rows, a global temporal
cut against per-user leave-one-out · six recommenders spanning popularity,
neighbourhood, implicit matrix factorisation, content, hybrid and neural ·
fifteen pairwise comparisons under Benjamini-Hochberg with a Friedman and a
repeated-measures ANOVA above them · an offline A/B replay with stratified
assignment, power analysis and a stopping curve · seven failure modes assigned so
they partition · SHAP, LIME, permutation importance and ablation on a surrogate ·
popularity bias, category repetition and parity across behavioural segments ·
thematic and sentiment analysis of 198,502 real review texts.

## Quick start

```bash
pip install -r requirements.txt
cd src && python3 run_analysis.py        # regenerates every figure, table, results.json
QUICK=1 python3 run_analysis.py          # ~4 min smoke run that exercises every path
python3 render_figures.py --verify       # redraw figures in seconds from the cache
```

The three source files total 226 MB of public download and are **not** tracked.
Fetch them per `data/SOURCE.txt`; the loader verifies each file's MD5 and the
ratings file's exact 2,023,070 x 4 shape before reading, so a truncated or
substituted file fails loudly rather than training silently.

## Layout

```
├── src/                     # pipeline (deterministic under master seed)
│   ├── config.py            # seed, checksums, cohort definition, model grid, budgets
│   ├── data.py              # verified load, k-core funnel, temporal split, metadata join
│   ├── features.py          # content space, item and user covariates, behavioural segments
│   ├── models.py            # six recommenders behind one interface
│   ├── metrics.py           # accuracy, ranking, beyond-accuracy, business proxies
│   ├── evaluate.py          # candidate sets, per-user ranking, the protocol comparison
│   ├── stats_tests.py       # paired t, Wilcoxon, Friedman, RM-ANOVA, BH, bootstrap, power
│   ├── abtest.py            # stratified assignment, replay, balance, duration curve
│   ├── failures.py          # failure taxonomy, case studies, error by segment
│   ├── interpret.py         # surrogate, SHAP, LIME, permutation, ablation, bias measures
│   ├── qualitative.py       # review sentiment, LDA themes, personas from behaviour
│   ├── plots.py             # nine figures
│   ├── run_analysis.py      # orchestrator -> figures + tables + results.json
│   └── render_figures.py    # redraw from the cache without repeating the run
├── data/                    # SOURCE.txt only (provenance, checksums, what the data cannot support)
├── figures/                 # 9 PNGs (fig01..fig09)
└── outputs/                 # results.json + CSV tables
```

## Headline result

**The evaluation protocol moves the reported number further than the model does.**
Under a global temporal cut, only **42.3% of held-out interactions can be scored
at all**: 38.0% of test rows involve a user never seen in training and 30.8% an
item never seen. Per-user leave-one-out, the protocol most published comparisons
use, cannot produce a cold-start user by construction, and it reports a higher
NDCG for every model. The gap between the two protocols on identical data is
larger than the gap between most pairs of models.

Item-kNN is the strongest recommender at **NDCG@10 = 0.3810**, against 0.0917 for
a non-personalised popularity control. Implicit-feedback matrix factorisation
reaches 0.1085; an explicit-rating factorisation of the same data reached 0.0406,
below the popularity control, because minimising error on observed cells leaves
the score of an unobserved item unconstrained.

With 9,180 test users every pairwise difference clears significance after
Benjamini-Hochberg correction, which is a statement about the sample size rather
than about the models, and is why every comparison is reported with an effect
size and a bootstrap interval beside its p-value.

## Reproducibility

Every figure, table, and `results.json` value is regenerated by a single
deterministic run of `src/run_analysis.py` under master seed `20260817`. The
linear-algebra backend is pinned to one thread before NumPy loads, because a
threaded reduction leaves its summation order to the scheduler and moves the last
bits of every score.

The loader verifies all three files' MD5s, asserts the ratings file's exact
shape, checks every rating falls in the valid set and every timestamp inside the
expected span, and recomputes the cohort rather than trusting the configuration.
The 5-core is asserted to land on exactly 198,502 interactions, which is the
published subset's size, so a changed download fails the run.

## Data source

Amazon product data, Beauty category, McAuley lab, retrieved from Stanford SNAP:
https://snap.stanford.edu/data/web-Amazon.html
The brief names the Kaggle mirror `skillsmuggler/amazon-ratings`, which is a
republication of the same file behind an account. The origin was used instead
because it needs no credential, and it was verified to carry the identical
2,023,070 x 4 shape the mirror documents. Provenance, checksums, and a written
account of what this data cannot support are in `data/SOURCE.txt`.

## Note on the written report

The full written analysis and its supporting reference material are kept private
and are intentionally **not** part of this repository (see `.gitignore`). This
repo tracks only the code and the reproducible run artifacts (figures, outputs).
