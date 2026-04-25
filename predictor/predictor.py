"""
Predictor interface and XGBoost implementation.

Given a feature vector for a matchup, predicts the win probability for Team A.
The BasePredictor interface allows swapping in alternative models.
"""

import pickle
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score, brier_score_loss
from sklearn.inspection import permutation_importance as sklearn_permutation_importance


class BasePredictor:
    """Interface for all predictors."""

    def train(self, X: pd.DataFrame, y: pd.Series):
        raise NotImplementedError

    def predict_proba(self, X: pd.DataFrame) -> float:
        """Return win probability for Team A (single matchup row)."""
        raise NotImplementedError

    def save(self, path: str):
        raise NotImplementedError

    def load(self, path: str):
        raise NotImplementedError


class XGBoostPredictor(BasePredictor):
    """
    XGBoost binary classifier for tournament matchup prediction.

    Trained on symmetric matchup rows (see build_training_data or build_kenpom_training_data).
    predict_proba returns the probability that team_a beats team_b.
    """

    # Conservative params for the basic pipeline (3 features: round, seed_diff, kenpom_diff).
    # Heavy regularization and low depth because the feature set is sparse.
    DEFAULT_PARAMS = {
        "objective":        "binary:logistic",
        "eval_metric":      "logloss",
        "max_depth":        3,
        "learning_rate":    0.05,
        "n_estimators":     200,
        "subsample":        0.8,
        "colsample_bytree": 1.0,
        "random_state":     42,
        "reg_lambda":       2,
        "min_child_weight": 5,
    }

    # Params for the KenPom pipeline (7 features). Key differences from DEFAULT_PARAMS:
    #   max_depth 3→4:         7 features support an extra split level to capture interactions
    #                          (e.g. adj_em_diff × round × experience_diff)
    #   colsample_bytree 1→0.8: adj_o, adj_d, adj_em are correlated; sampling ~6 features per
    #                          tree forces the model to discover what tempo/experience/coach_years
    #                          contribute independently rather than always leaning on adj_em_diff
    #   min_child_weight 5→3:  less aggressive — 7 features carry more signal so we can allow
    #                          slightly more specific leaf nodes without overfitting
    #   n_estimators 200→300:  more features benefit from more trees at the same learning rate
    #   reg_lambda 2→1.5:      slight reduction; 7 well-motivated features earn a little less
    #                          regularization than a 3-feature model, but still above 1
    KENPOM_PARAMS = {
        "objective":        "binary:logistic",
        "eval_metric":      "logloss",
        "max_depth":        4,
        "learning_rate":    0.05,
        "n_estimators":     300,
        "subsample":        0.8,
        "colsample_bytree": 0.8,
        "random_state":     42,
        "reg_lambda":       1.5,
        "min_child_weight": 3,
    }

    def __init__(self, params: dict = None):
        self.params = {**self.DEFAULT_PARAMS, **(params or {})}
        self.model = xgb.XGBClassifier(**self.params)

    def train(self, X: pd.DataFrame, y: pd.Series):
        self.model.fit(X, y)

    def predict_proba(self, X: pd.DataFrame) -> float:
        """Return probability that team_a wins (value between 0 and 1)."""
        return float(self.model.predict_proba(X)[0][1])

    def evaluate(self, X: pd.DataFrame, y: pd.Series, n_bins: int = 10) -> dict:
        """
        Evaluate the model on the given data.

        Returns a dict with:
            accuracy     — fraction of matchups predicted correctly
            log_loss     — cross-entropy loss (lower is better)
            auc          — ROC AUC (1.0 = perfect, 0.5 = random)
            brier_score  — mean squared error of probabilities (lower is better)
            calibration  — list of per-bin dicts: {bin, n, predicted, actual}
                           grouping predictions by predicted probability so you can
                           see whether "70%" predictions actually win 70% of the time.
                           Empty bins are dropped.
        """
        probs = self.model.predict_proba(X)[:, 1]
        preds = (probs >= 0.5).astype(int)
        y_arr = np.asarray(y)

        edges = np.linspace(0.0, 1.0, n_bins + 1)
        calibration = []
        for i in range(n_bins):
            lo, hi = edges[i], edges[i + 1]
            if i == n_bins - 1:
                mask = (probs >= lo) & (probs <= hi)
            else:
                mask = (probs >= lo) & (probs < hi)
            n = int(mask.sum())
            if n == 0:
                continue
            calibration.append({
                "bin":       f"{lo:.2f}-{hi:.2f}",
                "n":         n,
                "predicted": float(probs[mask].mean()),
                "actual":    float(y_arr[mask].mean()),
            })

        return {
            "accuracy":    accuracy_score(y, preds),
            "log_loss":    log_loss(y, probs),
            "auc":         roc_auc_score(y, probs),
            "brier_score": brier_score_loss(y, probs),
            "calibration": calibration,
        }

    def feature_importance(self) -> pd.DataFrame:
        """
        Returns a DataFrame of XGBoost internal feature importances sorted by gain.

        Three importance types are included:
            gain   — average loss reduction when this feature is used to split (most meaningful)
            weight — number of times the feature is used to split across all trees
            cover  — average number of training samples affected by splits on this feature

        Gain is the primary signal. Weight can be misleading — a feature used for
        many weak splits ranks high on weight even if it barely improves predictions.
        """
        booster = self.model.get_booster()
        gain   = booster.get_score(importance_type="gain")
        weight = booster.get_score(importance_type="weight")
        cover  = booster.get_score(importance_type="cover")

        features = list(gain.keys())
        df = pd.DataFrame({
            "feature": features,
            "gain":    [gain.get(f, 0)   for f in features],
            "weight":  [weight.get(f, 0) for f in features],
            "cover":   [cover.get(f, 0)  for f in features],
        })
        return df.sort_values("gain", ascending=False).reset_index(drop=True)

    def permutation_importance(self, X: pd.DataFrame, y: pd.Series, n_repeats: int = 30) -> pd.DataFrame:
        """
        Returns a DataFrame of permutation importances sorted by mean log-loss degradation.

        For each feature, shuffles its values n_repeats times and measures how much
        model log-loss degrades. A large positive mean means the model relies heavily
        on that feature. A mean near zero means the feature contributes little on this
        dataset regardless of what internal XGBoost importance says.

        More reliable than internal importance for understanding real holdout signal —
        it measures actual performance degradation, not tree structure.
        """
        result = sklearn_permutation_importance(
            self.model, X, y,
            n_repeats=n_repeats,
            scoring="neg_log_loss",
            random_state=42,
        )
        df = pd.DataFrame({
            "feature": X.columns,
            "mean":    result.importances_mean,
            "std":     result.importances_std,
        })
        return df.sort_values("mean", ascending=False).reset_index(drop=True)

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self.model, f)

    def load(self, path: str):
        with open(path, "rb") as f:
            self.model = pickle.load(f)
