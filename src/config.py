"""Seeds, checksums, cohort definition, model grid, and every budget the run uses.

Nothing here is computed. Everything that this file asserts about the data is
re-derived from the files themselves in data.py and checked against these values,
so a changed download fails the run instead of quietly changing the results.
"""
from pathlib import Path

# --------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
OUT_DIR = ROOT / "outputs"
for _d in (FIG_DIR, OUT_DIR):
    _d.mkdir(exist_ok=True)

RATINGS = DATA_DIR / "ratings_Beauty.csv"
META = DATA_DIR / "meta_Beauty.json.gz"
REVIEWS = DATA_DIR / "reviews_Beauty_5.json.gz"

# ---------------------------------------------------------------------- seed
# One master seed fixes the split, every model init, every bootstrap draw, the
# A/B assignment, and the t-SNE embedding.
SEED = 20260817

# ----------------------------------------------------------------- integrity
# Verified on 2026-08-17 against the SNAP originals; see data/SOURCE.txt.
RATINGS_MD5 = "8d933dae79f7d5156d3368dcfe6cee84"
META_MD5 = "f018e35b6c0d58f9737f0556af0cfb1e"
REVIEWS_MD5 = "5d2ccdcd86641efcfbae344317c10829"

RAW_ROWS = 2_023_070          # ratings_Beauty.csv, no header row
RAW_COLS = 4                  # user, asin, rating, unix timestamp
RAW_USERS = 1_210_271
RAW_ITEMS = 249_274
META_PRODUCTS = 259_204
REVIEW_ROWS = 198_502

VALID_RATINGS = (1.0, 2.0, 3.0, 4.0, 5.0)
MIN_YEAR, MAX_YEAR = 1998, 2014

# ---------------------------------------------------------------- the cohort
# Iterated k-core: drop users and items below K_CORE interactions, repeat until
# the set stops shrinking. At K_CORE=5 this reproduces McAuley's published
# 5-core subset exactly, which is the assertion COHORT_ROWS encodes -- the same
# 198,502 interactions carried by reviews_Beauty_5.json.gz. That identity is
# what lets the qualitative and quantitative halves describe the same users.
K_CORE = 5
COHORT_ROWS = 198_502
COHORT_USERS = 22_363
COHORT_ITEMS = 12_101

# Why not evaluate on the raw file: 73.3% of its users rate exactly once, so
# they have no history to recommend from and no held-out item to score against.
# The funnel in data.py prices what each threshold costs.
KCORE_LADDER = (2, 3, 5, 10)

# ----------------------------------------------------------------- the split
# Global temporal cut, not a per-user one: every training interaction precedes
# every test interaction, which is the only split that cannot leak the future.
TEST_FRACTION = 0.20
VAL_FRACTION = 0.10           # carved from the training side, also temporally

# --------------------------------------------------------------------- models
# Six recommenders spanning the families the brief names. Each is fitted on the
# same training interactions and scored on the same held-out ones.
MODELS = (
    "Most popular",           # non-personalised control
    "Item-kNN",               # neighbourhood collaborative filtering
    "ALS matrix factorisation",
    "Content-based",          # metadata: category, brand, price band, text
    "Hybrid",                 # ALS score blended with content score
    "Neural MF",              # embedding MLP, the deep-learning arm
)
BASELINE_MODEL = "Most popular"
TREATMENT_MODEL = "Item-kNN"      # the arm worth testing is the best model, not an arbitrary one

ALS_FACTORS = 32           # solve is O(f^3) per row in a Python loop; 32 keeps the run tractable
ALS_ITERATIONS = 10
ALS_REGULARISATION = 0.05
ALS_ALPHA = 40.0            # confidence scaling on observed ratings (Hu et al.)
KNN_NEIGHBOURS = 50
NMF_COMPONENTS = 64
NEURAL_EPOCHS = 8
NEURAL_EMBED = 32
HYBRID_WEIGHT = 0.7           # weight on the collaborative half

# -------------------------------------------------------------------- metrics
TOP_K = (5, 10, 20)
PRIMARY_K = 10
# Ranking metrics are computed against a candidate set of the user's held-out
# positives plus NEGATIVE_SAMPLES sampled unseen items, the standard protocol.
NEGATIVE_SAMPLES = 99
RELEVANCE_THRESHOLD = 4.0     # a rating of 4 or 5 counts as a positive

# ------------------------------------------------------------------ A/B test
# An offline replay, not a live experiment. Users are randomised once, then the
# held-out period is replayed under whichever model their arm assigns.
AB_ARMS = ("control", "treatment")
AB_ALPHA = 0.05
AB_POWER = 0.80
AB_MDE = 0.02                 # minimum detectable effect on the primary metric
AB_STRATA = ("activity_tercile", "tenure_tercile")

# ------------------------------------------------------------------ inference
BOOTSTRAP_N = 1_000
N_PERMUTATIONS = 50           # permutation importance repeats
FDR_ALPHA = 0.05              # Benjamini-Hochberg level for the model grid

# ----------------------------------------------------- interpretability
SHAP_SAMPLE = 2_000           # rows explained; SHAP is the run's slowest stage
LIME_CASES = 12               # local explanations written out in full
TSNE_SAMPLE = 3_000
TSNE_PERPLEXITY = 30

# --------------------------------------------------------- failure taxonomy
# Every predicted-but-wrong recommendation is assigned to exactly one of these,
# tested in order, so the categories partition rather than overlap.
FAILURE_MODES = (
    "cold_start_user",        # user below the history threshold
    "cold_start_item",        # item barely present in training
    "popularity_bias",        # recommended only because it is popular
    "filter_bubble",          # confined to categories the user already saw
    "temporal_drift",         # item's popularity had already decayed
    "catastrophic",           # predicted 5, actual 1
    "other",
)
COLD_START_USER_MAX = 5       # training interactions at or below this
COLD_START_ITEM_MAX = 5
CATASTROPHIC_GAP = 3.0        # predicted minus actual, in stars

# -------------------------------------------------------- fairness segments
# There are no demographics in this data. These are BEHAVIOURAL segments and the
# report never calls them demographic groups.
SEGMENTS = ("activity_tercile", "tenure_tercile", "mainstreamness_tercile")

# ------------------------------------------------------------------- costing
# The brief asks for revenue and conversion. Neither is observable in a ratings
# log, so the report states the proxy it uses and never presents it as revenue:
# a "conversion" is a held-out interaction that the model ranked in the top K.
PROXY_NOTE = ("CTR and conversion are not observable in this data; the report "
              "uses top-K hit rate as the stated proxy and labels it as such.")
