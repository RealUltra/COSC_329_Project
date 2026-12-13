# At-Risk Student Prediction (COSC 329 — Learning Analytics)

Predicts whether an Open University student is **at risk** (final result
`Fail` or `Withdrawn`) using engagement (VLE activity), interaction
(activity types), and assessment data, with no look-ahead: all features are
computed only from data available up to the due date of the first non-Exam
assessment in each course presentation.

## Contents

```
dataset/              locally downloaded OULAD CSVs (not tracked)
src/                  pipeline code
  config.py           paths, seeds, cutoff rule
  data.py             loading + joins of the OULAD tables
  features.py         feature engineering (engagement / interaction / assessment / static)
  models.py           RF, XGBoost, logistic regression, SVM, naive Bayes
  pipeline.py         SMOTE + 10-fold CV x 25 independent trials
  metrics.py          precision, recall, F1, ROC-AUC
  plot_results.py     figures from experiment results
  run.py              entry point: .venv/bin/python -m src.run
results/              metrics CSVs + plots (generated)
results_demo/         demo metrics (generated)
demo.sh               shortened experiment run
```

## Running

Download the [Open University Learning Analytics Dataset (OULAD)](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset) and extract its CSV files directly into `dataset/` in the project root. The dataset is excluded from Git because `studentVle.csv` is approximately 433 MiB, exceeding GitHub's 100 MiB limit for regular Git files.

```bash
python3 -m venv .venv
.venv/bin/pip install pandas scikit-learn xgboost imbalanced-learn matplotlib scipy
.venv/bin/python -m src.run        # full run ~3 h (SVM dominates); ./demo.sh for a ~2 min demo
.venv/bin/python -m src.plot_results
```

Results land in `results/` (`summary_metrics.csv`, `per_trial_metrics.csv`)
and `results/plots/`.

## Tests

After installing the project dependencies, install pytest and run the tests from the project root:

```bash
.venv/bin/pip install pytest
.venv/bin/python -m pytest -q
```

The tests use small synthetic data; the OULAD download is not required. They check risk labels, cutoff handling, metric calculations, and training-fold resampling with a small experiment. All tests must pass.

## Method summary

- **Target**: at-risk = `Fail` + `Withdrawn` (raw data: 17,208 / 32,593 enrollments,
  52.8%; final dataset after join: 10,220 / 25,471, 40.1%).
- **Cutoff**: due day of the first non-Exam assessment per presentation (days 12–61).
  Exams are excluded entirely (no due date; would leak the outcome).
- **Features** (45): VLE engagement (total clicks, active days, max daily clicks,
  recent-7-day clicks, recency, fraction of days active), interaction (number of
  activity types, forum/quiz/resource/oucontent clicks and forum fraction),
  assessment (n submitted by cutoff, mean/weighted score, first-assessment score,
  submission flag, lateness), and static attributes (age/IMD bands, gender,
  disability, region, education, prior attempts, studied credits).
- **Evaluation**: 10-fold CV × 25 independent random-shuffle trials (seeds 42–66).
  SMOTE is applied to the **training fold only**; the StandardScaler is fit on the
  training fold. Reported numbers are the mean ± std of the per-trial means.

