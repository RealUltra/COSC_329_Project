import numpy as np
import pandas as pd
import pytest

from src.data import build_enrollments
from src.features import build_features
from src.metrics import compute_metrics
from src import pipeline


def test_labels_and_cutoff_exclude_exams():
    keys = {"code_module": "AAA", "code_presentation": "2020J"}
    raw = {
        "studentInfo": pd.DataFrame([{**keys, "id_student": i, "final_result": result} for i, result in enumerate(["Fail", "Withdrawn", "Pass", "Distinction"])]),
        "studentRegistration": pd.DataFrame([{**keys, "id_student": i} for i in range(4)]),
        "courses": pd.DataFrame([keys]),
        "assessments": pd.DataFrame([{**keys, "assessment_type": "Exam", "due_day": 1}, {**keys, "assessment_type": "TMA", "due_day": 10}]),
    }

    result = build_enrollments(raw).sort_values("id_student")
    assert result["at_risk"].tolist() == [1, 1, 0, 0]
    assert result["cutoff_day"].tolist() == [10] * 4


def test_features_ignore_activity_and_submissions_after_cutoff():
    keys = {"code_module": "AAA", "code_presentation": "2020J", "id_student": 1}
    enroll = pd.DataFrame([{**keys, "cutoff_day": 10, "age_band": "0-35", "imd_band": "0-10%", "gender": "M", "disability": "N", "region": "London", "highest_education": "A Level"}])
    raw = {
        "studentVle": pd.DataFrame([{**keys, "id_site": 1, "date": 10, "sum_click": 3}, {**keys, "id_site": 1, "date": 11, "sum_click": 100}]),
        "vle": pd.DataFrame([{"id_site": 1, "activity_type": "forumng"}]),
        "assessments": pd.DataFrame([{key: keys[key] for key in ("code_module", "code_presentation")} | {"id_assessment": 1, "due_day": 10, "assessment_type": "TMA", "weight": 1}, {key: keys[key] for key in ("code_module", "code_presentation")} | {"id_assessment": 2, "due_day": 20, "assessment_type": "TMA", "weight": 1}]),
        "studentAssessment": pd.DataFrame([{"id_student": 1, "id_assessment": 1, "submitted_day": 10, "score": 60}, {"id_student": 1, "id_assessment": 2, "submitted_day": 11, "score": 100}]),
    }

    result = build_features(raw, enroll).iloc[0]
    assert result["eng_total_clicks"] == 3
    assert result["int_forum_clicks"] == 3
    assert result["asg_n_submitted"] == 1
    assert result["asg_mean_score"] == 60


def test_metrics_on_known_predictions():
    result = compute_metrics([0, 0, 1, 1], [0, 1, 0, 1], [0.1, 0.7, 0.4, 0.9])
    assert result == pytest.approx({"precision": 0.5, "recall": 0.5, "f1": 0.5, "roc_auc": 0.75})


def test_experiment_resamples_training_data_only(monkeypatch):
    seen = []
    original_smote = pipeline._smote

    def record_smote(X, y, seed):
        seen.append(set(y.index))
        assert np.mean(X, axis=0) == pytest.approx([0], abs=1e-10)
        assert np.std(X, axis=0) == pytest.approx([1])
        return original_smote(X, y, seed)

    monkeypatch.setattr(pipeline, "_smote", record_smote)
    monkeypatch.setattr(pipeline, "N_FOLDS", 2)
    monkeypatch.setattr(pipeline, "N_TRIALS", 1)
    monkeypatch.setattr(pipeline, "CLASSIFIER_NAMES", ["logistic_regression"])
    X = pd.DataFrame({"feature": np.arange(80, dtype=float)})
    y = pd.Series([0, 1] * 40)

    per_trial, summary = pipeline.run_experiment(X, y, verbose=False)
    assert len(seen) == 2
    assert seen[0].isdisjoint(seen[1])
    assert seen[0] | seen[1] == set(X.index)
    assert len(per_trial) == len(summary) == 1
    assert all(0 <= per_trial.iloc[0][metric] <= 1 for metric in ("precision", "recall", "f1", "roc_auc"))
