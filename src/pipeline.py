import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from .config import N_FOLDS, N_TRIALS, BASE_SEED, CLASSIFIER_NAMES
from .models import make_model
from .metrics import compute_metrics, y_score_from_model

def _smote(X, y, seed):
    if len(np.unique(y)) < 2:
        return X, y
    sm = SMOTE(random_state=seed)
    X_res, y_res = sm.fit_resample(X, y)

    return X_res, y_res

def run_experiment(X, y, feature_names=None, verbose=True):
    per_trial_rows = []

    for model_name in CLASSIFIER_NAMES:
        if verbose:
            print(f"---======= {model_name.upper()} =======---", flush=True)
        model_rows = []
        for trial in range(N_TRIALS):
            seed = BASE_SEED + trial
            kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
            fold_metrics = []
            for fold, (train_idx, test_idx) in enumerate(kf.split(X)):
                X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
                y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

                scaler = StandardScaler()
                X_train = scaler.fit_transform(X_train)
                X_test = scaler.transform(X_test)
                X_train, y_train = _smote(X_train, y_train, seed)

                model = make_model(model_name, seed)
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                y_score = y_score_from_model(model, X_test)
                fold_metrics.append(compute_metrics(y_test.values, y_pred, y_score))

            row = {"model": model_name, "trial": trial}
            for metric in ("precision", "recall", "f1", "roc_auc"):
                row[metric] = np.mean([m[metric] for m in fold_metrics])
            per_trial_rows.append(row)
            model_rows.append(row)

        if verbose:
            model_results = pd.DataFrame(model_rows)
            for metric, label in (("precision", "Precision"), ("recall", "Recall"),
                                  ("f1", "F1"), ("roc_auc", "ROC-AUC")):
                mean = model_results[metric].mean()
                std = model_results[metric].std()
                if pd.isna(std):
                    print(f"{label}: {mean:.4f}")
                else:
                    print(f"{label}: {mean:.4f} +/- {std:.4f}")
            print()

    per_trial = pd.DataFrame(per_trial_rows)
    summary = (
        per_trial.groupby("model")[["precision", "recall", "f1", "roc_auc"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = ["model"] + ["_".join(c) for c in summary.columns[1:]]

    return per_trial, summary

def run_and_save(X, y, feature_names, results_dir):
    from pathlib import Path
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    per_trial, summary = run_experiment(X, y, feature_names, verbose=True)

    per_trial.to_csv(results_dir / "per_trial_metrics.csv", index=False)
    summary.to_csv(results_dir / "summary_metrics.csv", index=False)

    return per_trial, summary
