"""
Step 3: Task 1 — Classification Models (Normal vs Attack)
(Project Proposal Section 5.1)

Models:
1. Logistic Regression (baseline)
2. Decision Tree
3. Random Forest
4. K-Nearest Neighbors (KNN)
5. Isolation Forest (optional unsupervised anomaly detector trained only on normal requests)
"""

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from joblib import parallel_backend
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from web_attack_detection import RANDOM_STATE
from web_attack_detection.feature_engineering import TaskSplitData


def _tune_classifier(
    candidates: List[Tuple[str, Any]],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    skf: StratifiedKFold,
    label: str,
) -> Tuple[str, Any, Dict[str, float]]:
    """Select the best classifier hyperparameters via Stratified K-Fold CV (F1 & Recall)."""
    best_cfg, best_model, best_cv = None, None, {"cv_f1": -1.0, "cv_recall": 0.0}
    with parallel_backend("threading"):
        for cfg, model in candidates:
            res = cross_validate(
                model, X_tr, y_tr, cv=skf,
                scoring={"f1": "f1", "recall": "recall"},
                n_jobs=1,
            )
            mean_f1 = float(res["test_f1"].mean())
            if mean_f1 > best_cv["cv_f1"]:
                best_cfg = cfg
                best_model = model
                best_cv = {"cv_f1": mean_f1, "cv_recall": float(res["test_recall"].mean())}

        best_model.fit(X_tr, y_tr)
    print(f"  [{label}] best={best_cfg} | CV F1={best_cv['cv_f1']:.4f}, CV Recall={best_cv['cv_recall']:.4f}")
    return best_cfg, best_model, best_cv


def train_and_evaluate_classifiers(
    data: TaskSplitData,
    fast_mode: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, Any]]:
    """Tune (unless fast_mode=True), train, and evaluate all 5 Task 1 classification models."""
    if fast_mode:
        lr_cfg, lr_cv = "C=10.0", {"cv_f1": np.nan, "cv_recall": np.nan}
        lr_m = LogisticRegression(C=10.0, max_iter=300, class_weight="balanced", random_state=RANDOM_STATE).fit(data.X_train_scaled, data.y_train)

        dt_cfg, dt_cv = "max_depth=25", {"cv_f1": np.nan, "cv_recall": np.nan}
        dt_m = DecisionTreeClassifier(max_depth=25, class_weight="balanced", random_state=RANDOM_STATE).fit(data.X_train, data.y_train)

        rf_cfg, rf_cv = "n=60,d=28", {"cv_f1": np.nan, "cv_recall": np.nan}
        rf_m = RandomForestClassifier(n_estimators=60, max_depth=28, class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE).fit(data.X_train, data.y_train)

        knn_cfg, knn_cv = "k=3", {"cv_f1": np.nan, "cv_recall": np.nan}
        knn_m = KNeighborsClassifier(n_neighbors=3, algorithm="brute", n_jobs=1).fit(data.X_train_scaled, data.y_train)
    else:
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

        lr_cfg, lr_m, lr_cv = _tune_classifier(
            [(f"C={c}", LogisticRegression(C=c, max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE))
             for c in (0.1, 1.0, 10.0)],
            data.X_train_scaled, data.y_train, skf, "Logistic Regression",
        )
        dt_cfg, dt_m, dt_cv = _tune_classifier(
            [(f"max_depth={d}", DecisionTreeClassifier(max_depth=d, class_weight="balanced", random_state=RANDOM_STATE))
             for d in (10, 18, 25)],
            data.X_train, data.y_train, skf, "Decision Tree",
        )
        rf_cfg, rf_m, rf_cv = _tune_classifier(
            [(f"n={n},d={d}", RandomForestClassifier(n_estimators=n, max_depth=d, class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE))
             for n, d in ((80, 20), (120, 28))],
            data.X_train, data.y_train, skf, "Random Forest",
        )
        knn_cfg, knn_m, knn_cv = _tune_classifier(
            [(f"k={k}", KNeighborsClassifier(n_neighbors=k, algorithm="brute", n_jobs=1)) for k in (3, 5, 11)],
            data.X_train_scaled, data.y_train, skf, "K-Nearest Neighbors",
        )

    # Optional unsupervised Isolation Forest fitted strictly on normal (Valid) training requests
    X_tr_normal = data.X_train_scaled[data.y_train == 0]
    iso_m = IsolationForest(n_estimators=120, contamination=0.05, random_state=RANDOM_STATE, n_jobs=1)
    iso_m.fit(X_tr_normal)

    specs = [
        ("Logistic Regression", lr_m, data.X_test_scaled, lr_cfg, lr_cv["cv_f1"], lr_cv["cv_recall"], False),
        ("Decision Tree", dt_m, data.X_test, dt_cfg, dt_cv["cv_f1"], dt_cv["cv_recall"], False),
        ("Random Forest", rf_m, data.X_test, rf_cfg, rf_cv["cv_f1"], rf_cv["cv_recall"], False),
        ("K-Nearest Neighbors", knn_m, data.X_test_scaled, knn_cfg, knn_cv["cv_f1"], knn_cv["cv_recall"], False),
        ("Isolation Forest (Unsup.)", iso_m, data.X_test_scaled, "contam=0.05", np.nan, np.nan, True),
    ]

    rows, preds, probs = [], {}, {}
    for name, model, X_eval, cfg, cv_f1, cv_rec, is_iso in specs:
        if is_iso:
            y_pred = (model.predict(X_eval) == -1).astype(int)
            y_score = -model.decision_function(X_eval)
        else:
            y_pred = model.predict(X_eval)
            y_score = model.predict_proba(X_eval)[:, 1]
        preds[name] = y_pred
        probs[name] = y_score
        rows.append({
            "Model": name,
            "Best Hyperparams": cfg,
            "CV F1": cv_f1,
            "CV Recall": cv_rec,
            "Test Accuracy": accuracy_score(data.y_test, y_pred),
            "Test Precision": precision_score(data.y_test, y_pred),
            "Test Recall": recall_score(data.y_test, y_pred),
            "Test F1": f1_score(data.y_test, y_pred),
            "ROC-AUC": roc_auc_score(data.y_test, y_score),
        })

    df_out = pd.DataFrame(rows)
    if fast_mode:
        df_out = df_out.drop(columns=["CV F1", "CV Recall"])
    fitted_models = {name: model for name, model, _, _, _, _, _ in specs}
    return df_out, preds, probs, fitted_models
