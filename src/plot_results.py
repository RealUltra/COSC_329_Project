from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .config import RESULTS_DIR, CLASSIFIER_NAMES, BASE_SEED

METRICS = ["precision", "recall", "f1", "roc_auc"]

def _summary():
    return pd.read_csv(RESULTS_DIR / "summary_metrics.csv")

def _per_trial():
    return pd.read_csv(RESULTS_DIR / "per_trial_metrics.csv")

def plot_metrics_summary(out=None):
    summary = _summary()
    out = Path(out) if out else RESULTS_DIR / "plots" / "metrics_summary.png"
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, len(METRICS), figsize=(14, 4.5), sharey=False)
    for ax, metric in zip(axes, METRICS):
        for model in CLASSIFIER_NAMES:
            row = summary[summary["model"] == model].iloc[0]
            ax.bar(model, row[f"{metric}_mean"], yerr=row[f"{metric}_std"],
                   capsize=3, color="tab:blue", alpha=0.85)
        ax.set_title(f"{metric}")
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis="x", rotation=30, labelsize=8)
    fig.suptitle("Mean +/- std over 25 independent trials (10-fold CV each)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)

def plot_per_trial_box(out=None):
    per_trial = _per_trial()
    out = Path(out) if out else RESULTS_DIR / "plots" / "per_trial_box.png"
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, len(METRICS), figsize=(14, 4.5))
    for ax, metric in zip(axes, METRICS):
        data = [per_trial[per_trial["model"] == m][metric].tolist() for m in CLASSIFIER_NAMES]
        bp = ax.boxplot(data, tick_labels=CLASSIFIER_NAMES, widths=0.6, patch_artist=True)
        for patch in bp["boxes"]:
            patch.set_facecolor("tab:blue")
            patch.set_alpha(0.7)
        ax.set_title(metric)
        ax.tick_params(axis="x", rotation=30, labelsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)

def plot_feature_importance(out=None, n_estimators=200):
    from .data import load_raw, build_enrollments
    from .features import build_features, FEATURES
    from sklearn.ensemble import RandomForestClassifier

    out = Path(out) if out else RESULTS_DIR / "plots" / "feature_importance.png"
    out.parent.mkdir(parents=True, exist_ok=True)

    raw = load_raw()
    enroll = build_enrollments(raw)
    feat = build_features(raw, enroll)
    X = feat[FEATURES].astype(float)
    y = feat["at_risk"]

    clf = RandomForestClassifier(n_estimators=n_estimators, random_state=BASE_SEED, n_jobs=-1)
    clf.fit(X, y)
    imp = pd.Series(clf.feature_importances_, index=FEATURES).sort_values()

    fig, ax = plt.subplots(figsize=(8, 10))
    ax.barh(imp.index, imp.values, color="tab:blue", alpha=0.85)
    ax.set_title("Random forest feature importance (full dataset)")
    ax.set_xlabel("importance")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)

if __name__ == "__main__":
    plot_metrics_summary()
    plot_per_trial_box()
    plot_feature_importance()
    print("All plots saved to", RESULTS_DIR / "plots")
