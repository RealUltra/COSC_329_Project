from .config import RESULTS_DIR
from .data import load_raw, build_enrollments
from .features import build_features, FEATURES
from .pipeline import run_and_save

def main():
    raw = load_raw()
    enroll = build_enrollments(raw)
    feat = build_features(raw, enroll)

    X = feat[FEATURES].astype(float)
    y = feat["at_risk"]
    assert not X.isna().any().any(), "NaNs present in feature matrix"
    assert not y.isna().any(), "NaNs present in label"

    run_and_save(X, y, feature_names=FEATURES, results_dir=RESULTS_DIR)

if __name__ == "__main__":
    main()
