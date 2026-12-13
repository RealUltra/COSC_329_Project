import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
RESULTS_DIR = ROOT / os.environ.get("RESULTS_DIR", "results")

N_FOLDS = 10
N_TRIALS = int(os.environ.get("N_TRIALS", "25"))
BASE_SEED = 42
CLASSIFIER_NAMES = ["random_forest", "xgboost", "logistic_regression", "svm", "naive_bayes"]

AT_RISK_RESULTS = {"Fail", "Withdrawn"}

