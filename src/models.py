from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import LinearSVC
import xgboost as xgb

def make_model(name, seed):
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
    if name == "xgboost":
        return xgb.XGBClassifier(
            n_estimators=200, learning_rate=0.1, max_depth=6,
            random_state=seed, eval_metric="logloss", n_jobs=-1,
        )
    if name == "logistic_regression":
        return LogisticRegression(max_iter=2000, random_state=seed)
    if name == "svm":
        return LinearSVC(random_state=seed)
    if name == "naive_bayes":
        return GaussianNB()
    raise ValueError(f"unknown model: {name}")
