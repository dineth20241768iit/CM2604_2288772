# this config file is for project wide constants.
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
CLEAN_CSV = ROOT / "data" / "processed" / "telco_clean.csv"
FIG_DIR = ROOT / "reports" / "figures"
RES_DIR = ROOT / "reports" / "results"

SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

#colors for the tables and graphs. colors chosen per claude's recommendation.
C_STAY = "#257de0"   # blue   -> customer stayed
C_CHURN = "#f47230"  # orange -> customer churned
INK = "#191919"
MUTED = "#666666"

for _d in (FIG_DIR, RES_DIR, CLEAN_CSV.parent):
    _d.mkdir(parents=True, exist_ok=True)
