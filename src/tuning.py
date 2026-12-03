"""Model pipeline (standardisation -> k-best on the Parameters variables -> model)
with hyper-parameters chosen by hyperopt (TPE) on an inner stratified CV
maximising the average precision, then refitted on the whole training fold.
"""
from typing import Any

import numpy as np
import pandas as pd
from hyperopt import STATUS_OK, Trials, fmin, hp, space_eval, tpe
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

INNER_FOLDS = 3
MAX_EVALS = 20
RF_N_ESTIMATORS = 200
GB_FIXED = dict(subsample=0.8, subsample_freq=1, reg_lambda=1.0)  # LightGBM settings not tuned

SPACES = {
    "lr": {"model__C": hp.loguniform("C", np.log(1e-3), np.log(1e2))},
    "rf": {
        "model__min_samples_leaf": hp.quniform("min_samples_leaf", 1, 30, 1),
        "model__max_features": hp.uniform("max_features", 0.1, 1.0),
    },
    "gb": {
        "model__learning_rate": hp.loguniform("learning_rate", np.log(0.01), np.log(0.3)),
        "model__n_estimators": hp.quniform("n_estimators", 50, 500, 25),
        "model__num_leaves": hp.quniform("num_leaves", 4, 48, 1),
        "model__min_child_samples": hp.quniform("min_child_samples", 5, 60, 1),
        "model__colsample_bytree": hp.uniform("colsample_bytree", 0.3, 1.0),
    },
}
GB_RANGES = {  # for the documentation (Table of search ranges)
    "learning_rate": "0.01 – 0.3 (log-uniform)", "n_estimators": "50 – 500 (step 25)", "num_leaves": "4 – 48 (integer)",
    "min_child_samples": "5 – 60 (integer)", "colsample_bytree": "0.3 – 1.0 (uniform)",
}


def _cast(params: dict) -> dict:
    out = dict(params)
    for key in ("model__min_samples_leaf", "model__n_estimators", "model__num_leaves", "model__min_child_samples"):
        if key in out:
            out[key] = int(out[key])
    return out


class GBClassifier(ClassifierMixin, BaseEstimator):
    """LightGBM classifier fed with numpy arrays (LightGBM rejects some characters in column names)."""

    def __init__(self, learning_rate=0.1, n_estimators=100, num_leaves=31, min_child_samples=20, colsample_bytree=1.0, random_state=None):
        self.learning_rate, self.n_estimators, self.num_leaves = learning_rate, n_estimators, num_leaves
        self.min_child_samples, self.colsample_bytree, self.random_state = min_child_samples, colsample_bytree, random_state

    def fit(self, X, y):
        from lightgbm import LGBMClassifier

        self.model_ = LGBMClassifier(learning_rate=self.learning_rate, n_estimators=self.n_estimators, num_leaves=self.num_leaves,
                                     min_child_samples=self.min_child_samples, colsample_bytree=self.colsample_bytree,
                                     random_state=self.random_state, n_jobs=1, verbose=-1, **GB_FIXED)
        self.model_.fit(np.asarray(X, dtype=float), np.asarray(y))
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X, dtype=float))

    def predict(self, X):
        return self.model_.predict(np.asarray(X, dtype=float))


class PartialKBest(BaseEstimator, TransformerMixin):
    """SelectKBest (f_classif) applied only to `other_cols`; the remaining columns (HEAVEN, POGO) are always kept."""

    def __init__(self, other_cols: list[str] | None = None, k: int = 0):
        self.other_cols = other_cols
        self.k = k

    def fit(self, X: pd.DataFrame, y=None):
        cols = list(X.columns)
        oth = [c for c in (self.other_cols or []) if c in cols]
        keep = [c for c in cols if c not in oth]
        if self.k > 0 and oth:
            kb = SelectKBest(f_classif, k=min(self.k, len(oth)))
            kb.fit(X[oth], y)
            keep += [c for c, s in zip(oth, kb.get_support()) if s]
        else:
            keep += oth
        self.keep_ = [c for c in cols if c in set(keep)]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.keep_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.keep_, dtype=object)


def get_model(model: str, random_state: Any):
    if model == "rf":
        return RandomForestClassifier(n_estimators=RF_N_ESTIMATORS, random_state=random_state, n_jobs=1)
    if model == "lr":
        return LogisticRegression(random_state=random_state, max_iter=5000)
    if model == "gb":
        return GBClassifier(random_state=random_state)
    raise ValueError("Invalid model")


def build_pipeline(model: str, other_cols: list[str], k: int, random_state: Any) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler().set_output(transform="pandas")),
            ("kbest", PartialKBest(other_cols=other_cols, k=k)),
            ("model", get_model(model, random_state)),
        ]
    )


class TunedModel:
    def __init__(self, model: str, other_cols: list[str], k: int, random_state: Any, max_evals: int = MAX_EVALS):
        self.model, self.other_cols, self.k, self.random_state, self.max_evals = model, other_cols, k, random_state, max_evals

    def fit(self, x_tr: pd.DataFrame, y_tr: pd.Series):
        pipe = build_pipeline(self.model, self.other_cols, self.k, self.random_state)
        inner = StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=self.random_state)

        def objective(params):
            pipe.set_params(**_cast(params))
            ap = cross_val_score(pipe, x_tr, y_tr, cv=inner, scoring="average_precision", n_jobs=1).mean()
            return {"loss": -ap, "status": STATUS_OK}

        trials = Trials()
        best = fmin(objective, SPACES[self.model], algo=tpe.suggest, max_evals=self.max_evals, trials=trials,
                    rstate=np.random.default_rng(self.random_state), show_progressbar=False, verbose=False)
        self.best_params_ = _cast(space_eval(SPACES[self.model], best))
        self.best_score_ = -min(t["result"]["loss"] for t in trials.trials)
        self.pipeline_ = build_pipeline(self.model, self.other_cols, self.k, self.random_state).set_params(**self.best_params_)
        self.pipeline_.fit(x_tr, y_tr)
        return self

    def predict_proba(self, x):
        return self.pipeline_.predict_proba(x)

    def selected_features(self) -> list[str]:
        return list(self.pipeline_.named_steps["kbest"].keep_)

    def transform(self, x):
        return self.pipeline_[:-1].transform(x)

    @property
    def estimator(self):
        """The fitted model (for gradient boosting: the underlying LightGBM classifier, usable by shap.TreeExplainer)."""
        m = self.pipeline_.named_steps["model"]
        return getattr(m, "model_", m)
