# At-Risk Student Prediction (COSC 329 — Learning Analytics)

This project predicts whether an Open University student is at risk of failing or withdrawing. It uses their course activity and assessment data available up to the due date of the first non-exam assessment. Information from after that date is not used in the prediction.

## Contents

```
dataset/              locally downloaded OULAD CSVs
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
report/               project report in Word and PDF formats
demo.sh               shortened experiment run
```

## Project status

The project is complete. It builds features from the data, tests five models over 25 trials, and saves the results and plots. All four automated tests pass. The [project report](report/project_report.pdf) explains the results and tests in more detail.

### Known limitations

- The original project description mentions a midterm cutoff. This project instead uses the first non-exam assessment due date. This gives educators more time to help, but it also gives the models less information to work with.
- The data is split by enrollment, so the same student may appear in both the training and test data. The models have not been tested on a separate future course presentation.
- Missing IMD values are filled using the median from the whole dataset before the data is split. This could make the results look slightly better than they are on new data.
- The results only include students who have the records needed to combine the data. They may not represent all students.

## Running

Download the [Open University Learning Analytics Dataset (OULAD)](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset) and put its CSV files directly in a `dataset/` folder in the project root. The dataset is not included in the repository because `studentVle.csv` is about 433 MiB, which is over GitHub's 100 MiB limit for regular Git files.

```bash
python3 -m venv .venv
.venv/bin/pip install pandas scikit-learn xgboost imbalanced-learn matplotlib scipy
.venv/bin/python -m src.run        # full run ~3 h (SVM dominates); ./demo.sh for a ~2 min demo
.venv/bin/python -m src.plot_results
```

The results are saved in `results/` as `summary_metrics.csv` and `per_trial_metrics.csv`. The plots are saved in `results/plots/`.

## Tests

After installing the project dependencies, install pytest and run the tests from the project root:

```bash
.venv/bin/pip install pytest
.venv/bin/python -m pytest -q
```

The tests use small datasets created for testing, so you don't need to download OULAD to run them. They check the risk labels, cutoff, metrics, and training process. All four tests should pass.
