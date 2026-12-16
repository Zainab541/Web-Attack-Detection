"""
Step 4: Tasks 2 & 3 — Regression Models (Attack Severity & Suspicious Token Count)
(Project Proposal Section 5.2)

Task 2 (Severity 0-100): Linear Regression, Random Forest Regressor
Task 3 (Token Count >=0): Linear Regression, Random Forest Regressor, Poisson Regressor
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from joblib import parallel_backend
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, PoissonRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate

from web_attack_detection import RANDOM_STATE
from web_attack_detection.feature_engineering import TaskSplitData


def _tune_regressor(
    candidates: List[Tuple[str, Any]],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    kf: KFold,
    label: str,
) -> Tuple[str, Any, Dict[str, float]]:
    """Select the best regressor hyperparameters via K-Fold CV minimizing RMSE."""
    best_cfg, best_model, best_cv = None, None, {"cv_rmse": np.inf, "cv_r2": -np.inf}
    with parallel_backend("threading"):
        for cfg, model in candidates:
            res = cross_validate(
                model, X_tr, y_tr, cv=kf,
                scoring={"rmse": "neg_root_mean_squared_error", "r2": "r2"},
                n_jobs=1,
            )
            mean_rmse = float(-res["test_rmse"].mean())
            if mean_rmse < best_cv["cv_rmse"]:
                best_cfg = cfg
                best_model = model
                best_cv = {"cv_rmse": mean_rmse, "cv_r2": float(res["test_r2"].mean())}

        best_model.fit(X_tr, y_tr)
    print(f"  [{label}] best={best_cfg} | CV RMSE={best_cv['cv_rmse']:.4f}, CV R2={best_cv['cv_r2']:.4f}")
    return best_cfg, best_model, best_cv


def train_and_evaluate_regressors(
    data: TaskSplitData,
    task_label: str,
    clip_max: Optional[float],
    include_poisson: bool,
    fast_mode: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], Dict[str, Any]]:
    """Tune (unless fast_mode=True), train, clip predictions, and evaluate regressors."""
    if fast_mode:
        lin_cfg, lin_cv = "default", {"cv_rmse": np.nan, "cv_r2": np.nan}
        lin_m = LinearRegression().fit(data.X_train_scaled, data.y_train)

        rf_cfg, rf_cv = "n=50,d=18 (tuned)", {"cv_rmse": np.nan, "cv_r2": np.nan}
        rf_m = RandomForestRegressor(
            n_estimators=50, max_depth=18, max_features=0.35, n_jobs=-1, random_state=RANDOM_STATE
        ).fit(data.X_train, data.y_train)

        specs = [
            ("Linear Regression", lin_m, data.X_test_scaled, lin_cfg, lin_cv),
            ("Random Forest Regressor", rf_m, data.X_test, rf_cfg, rf_cv),
        ]
        if include_poisson:
            pois_cfg, pois_cv = "alpha=0.1 (tuned)", {"cv_rmse": np.nan, "cv_r2": np.nan}
            pois_m = PoissonRegressor(alpha=0.1, max_iter=1000).fit(data.X_train_scaled, data.y_train)
            specs.append(("Poisson Regressor", pois_m, data.X_test_scaled, pois_cfg, pois_cv))
    else:
        kf = KFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

        lin_cfg, lin_m, lin_cv = _tune_regressor(
            [("default", LinearRegression())],
            data.X_train_scaled, data.y_train, kf, f"{task_label} - Linear Regression",
        )
        rf_cfg, rf_m, rf_cv = _tune_regressor(
            [(f"n={n},d={d}", RandomForestRegressor(
                n_estimators=n, max_depth=d, max_features=0.35, n_jobs=-1, random_state=RANDOM_STATE
            )) for n, d in ((60, 14), (100, 20))],
            data.X_train, data.y_train, kf, f"{task_label} - Random Forest",
        )

        specs = [
            ("Linear Regression", lin_m, data.X_test_scaled, lin_cfg, lin_cv),
            ("Random Forest Regressor", rf_m, data.X_test, rf_cfg, rf_cv),
        ]

        if include_poisson:
            pois_cfg, pois_m, pois_cv = _tune_regressor(
                [(f"alpha={a}", PoissonRegressor(alpha=a, max_iter=1000)) for a in (0.01, 0.1, 0.5, 1.0, 5.0)],
                data.X_train_scaled, data.y_train, kf, f"{task_label} - Poisson",
            )
            specs.append(("Poisson Regressor", pois_m, data.X_test_scaled, pois_cfg, pois_cv))

    rows, preds = [], {}
    for name, model, X_eval, cfg, cv_m in specs:
        raw_p = model.predict(X_eval)
        neg_cnt = int((raw_p < 0).sum())
        p_clip = np.clip(raw_p, 0.0, clip_max) if clip_max is not None else np.clip(raw_p, 0.0, None)
        preds[name] = p_clip
        rows.append({
            "Model": name,
            "Best Hyperparams": cfg,
            "CV RMSE": cv_m["cv_rmse"],
            "CV R2": cv_m["cv_r2"],
            "Test MAE": mean_absolute_error(data.y_test, p_clip),
            "Test RMSE": root_mean_squared_error(data.y_test, p_clip),
            "Test R2": r2_score(data.y_test, p_clip),
            "Negative Pre-Clip": neg_cnt,
        })

    df_out = pd.DataFrame(rows)
    if fast_mode:
        df_out = df_out.drop(columns=["CV RMSE", "CV R2"])
    fitted_models = {name: model for name, model, _, _, _ in specs}
    return df_out, preds, fitted_models
