"""Temporal, source-specific regression with persisted evaluation and explanations."""
from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import brier_score_loss, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from threadpoolctl import threadpool_limits

try:
    from lightgbm import LGBMRegressor
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

from core.data import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET, read_table

LOG = logging.getLogger(__name__)
SOURCE_NAMES = {"olist": "Olist · E-commerce delivery", "dataco": "DataCo · Shipping operations", "lade": "LaDe · Last-mile delivery"}
TARGET_LABELS = {"olist": "Order placed → customer delivery", "dataco": "Reported shipping duration", "lade": "Courier acceptance → delivery"}
MODEL_NAMES = {
    "hist_gradient_boosting": "Hist Gradient Boosting",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "random_forest": "Random Forest",
    "ridge": "Ridge Regression",
    "baseline": "Median Baseline",
}


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def data_signature(data_dir: Path) -> str:
    digest = hashlib.sha256()
    for name in ("shipments.parquet", "schema.json"):
        with (data_dir / name).open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def prepare_features(frame: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    result = frame.reindex(columns=columns or FEATURES).copy()
    for col in result:
        if col in NUMERIC_FEATURES:
            result[col] = pd.to_numeric(result[col], errors="coerce").replace([np.inf, -np.inf], np.nan).astype(float)
        else:
            result[col] = result[col].astype("string").astype(object).where(result[col].notna(), np.nan)
    return result


def load_xy(data_dir: str | Path, target: str | None = None):
    data_dir = Path(data_dir)
    target = target or TARGET
    pairs = []
    for split in ("train", "test"):
        xp, yp = data_dir / f"X{split}.parquet", data_dir / f"y{split}.csv"
        if not xp.exists() or not yp.exists():
            if split == "train":
                raise FileNotFoundError("Prepared data is missing. Run: python main.py prepare")
            pairs.extend([None, None])
            continue
        x, y = read_table(xp), read_table(yp)
        if len(x) != len(y):
            raise ValueError(f"{split} feature/target row counts differ")
        y = pd.to_numeric(y[target], errors="coerce")
        valid = y.notna() & np.isfinite(y) & y.ge(0)
        pairs.extend([prepare_features(x.loc[valid]).reset_index(drop=True), y.loc[valid].reset_index(drop=True)])
    return *pairs, target


def make_preprocessor(frame: pd.DataFrame, scale_numeric: bool = False):
    numeric = [c for c in frame if c in NUMERIC_FEATURES]
    categorical = [c for c in frame if c not in numeric]
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                          ("scale", StandardScaler() if scale_numeric else "passthrough")]), numeric),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="Unknown", keep_empty_features=True)),
                          ("encode", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=True))]), categorical),
    ], sparse_threshold=1.0)


def calculate_metrics(actual, predicted) -> dict:
    actual, predicted = np.asarray(actual), np.maximum(0, np.asarray(predicted))
    r2 = float(r2_score(actual, predicted)) if len(actual) > 1 else None
    return {"MAE": float(mean_absolute_error(actual, predicted)),
            "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
            "R2": r2 if r2 is not None and np.isfinite(r2) else None}


def event_times(frame: pd.DataFrame, column: str) -> pd.Series:
    values = frame[column].astype("string").copy()
    missing_year = ~frame["timestamp_year_known"].fillna(False).astype(bool)
    values.loc[missing_year] = "2000-" + values.loc[missing_year]
    return pd.to_datetime(values, format="mixed", errors="coerce")


def temporal_validation(frame: pd.DataFrame, fraction: float = 0.2):
    start, end = event_times(frame, "started_at"), event_times(frame, "completed_at")
    times = start.dropna().drop_duplicates().sort_values()
    if len(times) < 3:
        raise ValueError("Need at least three distinct training timestamps")
    boundary = times.iloc[min(len(times) - 1, max(1, int(len(times) * (1 - fraction))))]
    fit = frame.loc[start.lt(boundary) & end.lt(boundary)]
    valid = frame.loc[start.ge(boundary) & end.ge(start)]
    if len(fit) < 30 or len(valid) < 20:
        raise ValueError("Not enough completed orders for temporal validation")
    return fit, valid, len(frame) - len(fit) - len(valid)


def make_estimator(name: str, frame: pd.DataFrame):
    if name == "baseline":
        return DummyRegressor(strategy="median")
    if name == "ridge":
        regressor = Pipeline([("preprocessor", make_preprocessor(frame, True)), ("model", Ridge(alpha=40, solver="lsqr"))])
    elif name == "hist_gradient_boosting":
        cats = [c for c in frame if c in CATEGORICAL_FEATURES]
        nums = [c for c in frame if c not in cats]
        preprocessor = ColumnTransformer([
            ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Unknown", keep_empty_features=True)),
                              ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                                        encoded_missing_value=-1, max_categories=200))]), cats),
            ("num", "passthrough", nums),
        ], sparse_threshold=0)
        regressor = Pipeline([("preprocessor", preprocessor), ("model", HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=140, learning_rate=0.075, max_leaf_nodes=25,
            min_samples_leaf=35, l2_regularization=8, early_stopping=False,
            categorical_features=list(range(len(cats))), random_state=42))])
    elif name == "lightgbm":
        if not HAS_LIGHTGBM:
            raise ImportError("lightgbm is not installed. Install it with: pip install lightgbm")
        cats = [c for c in frame if c in CATEGORICAL_FEATURES]
        nums = [c for c in frame if c not in cats]
        preprocessor = ColumnTransformer([
            ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Unknown", keep_empty_features=True)),
                              ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                                        encoded_missing_value=-1, max_categories=200))]), cats),
            ("num", "passthrough", nums),
        ], sparse_threshold=0)
        regressor = Pipeline([("preprocessor", preprocessor), ("model", LGBMRegressor(
            objective="regression_l1", n_estimators=150, learning_rate=0.07, num_leaves=31,
            min_child_samples=30, subsample=0.85, colsample_bytree=0.85, random_state=42,
            verbosity=-1, n_jobs=4))])
    elif name == "xgboost":
        if not HAS_XGBOOST:
            raise ImportError("xgboost is not installed. Install it with: pip install xgboost")
        cats = [c for c in frame if c in CATEGORICAL_FEATURES]
        nums = [c for c in frame if c not in cats]
        preprocessor = ColumnTransformer([
            ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Unknown", keep_empty_features=True)),
                              ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                                        encoded_missing_value=-1, max_categories=200))]), cats),
            ("num", Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True))]), nums),
        ], sparse_threshold=0)
        regressor = Pipeline([("preprocessor", preprocessor), ("model", XGBRegressor(
            objective="reg:absoluteerror", n_estimators=140, learning_rate=0.07, max_depth=5,
            subsample=0.85, colsample_bytree=0.85, reg_alpha=2.0, reg_lambda=5.0,
            random_state=42, n_jobs=4))])
    elif name == "random_forest":
        cats = [c for c in frame if c in CATEGORICAL_FEATURES]
        nums = [c for c in frame if c not in cats]
        preprocessor = ColumnTransformer([
            ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Unknown", keep_empty_features=True)),
                              ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                                        encoded_missing_value=-1, max_categories=200))]), cats),
            ("num", Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True))]), nums),
        ], sparse_threshold=0)
        regressor = Pipeline([("preprocessor", preprocessor), ("model", RandomForestRegressor(
            n_estimators=100, max_depth=12, min_samples_leaf=20, max_features="sqrt",
            random_state=42, n_jobs=4))])
    else:
        raise ValueError(f"Unknown model: {name}")
    return TransformedTargetRegressor(regressor=regressor, func=np.log1p, inverse_func=np.expm1, check_inverse=False)


def predict_hours(estimator, frame: pd.DataFrame) -> np.ndarray:
    inputs = np.zeros((len(frame), 1)) if isinstance(estimator, DummyRegressor) else frame
    with threadpool_limits(limits=6):
        return np.maximum(0, estimator.predict(inputs))


def fit_estimator(estimator, frame: pd.DataFrame, target: pd.Series):
    inputs = np.zeros((len(frame), 1)) if isinstance(estimator, DummyRegressor) else frame
    with threadpool_limits(limits=6):
        return estimator.fit(inputs, target)


def sample_rows(frame: pd.DataFrame, limit: int) -> pd.DataFrame:
    return frame.sample(limit, random_state=42).sort_index() if limit and len(frame) > limit else frame


def feature_importance(estimator, frame: pd.DataFrame, target: pd.Series) -> list[dict]:
    # The held-out test set never selects features, models or error bands.
    if isinstance(estimator, DummyRegressor):
        return []
    baseline = mean_absolute_error(target, predict_hours(estimator, frame))
    rng = np.random.default_rng(42)
    rows = []
    for col in frame:
        if frame[col].nunique(dropna=False) < 2:
            continue
        shuffled = frame.copy()
        shuffled[col] = rng.permutation(shuffled[col].to_numpy())
        increase = max(0.0, float(mean_absolute_error(target, predict_hours(estimator, shuffled)) - baseline))
        rows.append({"feature": col, "mae_increase_hours": increase})
    return sorted(rows, key=lambda r: r["mae_increase_hours"], reverse=True)[:10]


def train_models(data_dir: Path, output_dir: Path, *, max_rows: int = 100000,
                 selected: tuple[str, ...] = ("ridge", "hist_gradient_boosting", "lightgbm", "xgboost"),
                 progress: Callable[[str], None] = LOG.info) -> dict:
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    signature = data_signature(data_dir)
    frame = pd.read_parquet(data_dir / "shipments.parquet")
    frame = frame.loc[frame["task_type"].isin(["delivery", "shipping"])].copy()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = output_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    report = {"run_id": run_id, "trained_at": datetime.now(timezone.utc).isoformat(), "data_signature": signature,
              "target_unit": "hours", "selection": "lowest temporal-validation MAE", "sources": {}}
    models = list(dict.fromkeys(["baseline", *selected]))
    unknown = set(models) - set(MODEL_NAMES)
    if unknown:
        raise ValueError(f"Unsupported models: {sorted(unknown)}")
    for source, group in frame.groupby("source_dataset", sort=True):
        train, test = group.loc[group["split"].eq("train")], group.loc[group["split"].eq("test")]
        definitions = group["target_definition"].dropna().unique()
        if len(definitions) != 1:
            raise ValueError(f"{source} contains different duration definitions; use separate source identifiers")
        if train.empty or test.empty:
            continue
        fit, valid, purged = temporal_validation(train)
        fit, refit = sample_rows(fit, max_rows), sample_rows(train, max_rows)
        columns = [c for c in FEATURES if fit[c].notna().any() and fit[c].nunique(dropna=False) > 1]
        if not columns:
            raise ValueError(f"No usable features for {source}")
        xfit, xvalid = prepare_features(fit, columns), prepare_features(valid, columns)
        candidates, scores = {}, []
        for name in models:
            progress(f"{source}: training {MODEL_NAMES[name]} on {len(fit):,} orders")
            estimator = make_estimator(name, xfit)
            fit_estimator(estimator, xfit, fit[TARGET])
            score = calculate_metrics(valid[TARGET], predict_hours(estimator, xvalid))
            scores.append({"model": name, "name": MODEL_NAMES[name], **score})
            candidates[name] = estimator
        scores.sort(key=lambda r: r["MAE"])
        best = scores[0]["model"]
        champion = candidates[best]
        errors = np.abs(valid[TARGET].to_numpy() - predict_hours(champion, xvalid))
        error_band = float(np.quantile(errors, 0.9, method="higher"))
        explanation_rows = sample_rows(valid, 1000)
        progress(f"{source}: measuring feature importance on temporal validation")
        importance = feature_importance(champion, prepare_features(explanation_rows, columns), explanation_rows[TARGET])
        progress(f"{source}: fitting selected model and evaluating the held-out test period")
        fit_estimator(champion, prepare_features(refit, columns), refit[TARGET])
        predicted = predict_hours(champion, prepare_features(test, columns))
        baseline = DummyRegressor(strategy="median").fit(np.zeros((len(refit), 1)), refit[TARGET])
        baseline_metrics = calculate_metrics(test[TARGET], baseline.predict(np.zeros((len(test), 1))))
        predictions = test[["shipment_id", "order_id", "started_at", "duration_hours"]].copy()
        predictions["predicted_hours"] = predicted
        predictions["absolute_error_hours"] = np.abs(test[TARGET].to_numpy() - predicted)
        predictions.to_parquet(run_dir / f"{source}_predictions.parquet", index=False)
        defaults = {}
        for col in columns:
            values = refit[col].dropna()
            defaults[col] = (float(pd.to_numeric(values).median()) if len(values) else None) if col in NUMERIC_FEATURES else (str(values.mode().iloc[0]) if len(values) else None)
        risk_model, risk_metrics = None, None
        labeled_fit = fit.loc[fit["is_late"].notna()]
        labeled_valid = valid.loc[valid["is_late"].notna()]
        labeled_test = test.loc[test["is_late"].notna()]
        if (len(labeled_fit) and len(labeled_valid) and len(labeled_test)
                and labeled_fit["is_late"].value_counts().min() >= 10
                and labeled_valid["is_late"].nunique() == 2 and labeled_fit["is_late"].nunique() == 2):
            progress(f"{source}: fitting and calibrating a separate delay-risk classifier")
            template = make_estimator("hist_gradient_boosting", xfit).regressor
            cat_count = len([c for c in columns if c in CATEGORICAL_FEATURES])
            risk_base = Pipeline([("preprocessor", clone(template.named_steps["preprocessor"])),
                                  ("model", HistGradientBoostingClassifier(max_iter=110, max_leaf_nodes=15,
                                      min_samples_leaf=40, l2_regularization=10, early_stopping=False,
                                      categorical_features=list(range(cat_count)), random_state=42))])
            with threadpool_limits(limits=6):
                risk_base.fit(prepare_features(labeled_fit, columns), labeled_fit["is_late"].astype(int))
                # Keep the base frozen: the calibration period is never also
                # used to fit the underlying classifier.
                risk_model = CalibratedClassifierCV(FrozenEstimator(risk_base), method="sigmoid")
                risk_model.fit(prepare_features(labeled_valid, columns), labeled_valid["is_late"].astype(int))
                probabilities = risk_model.predict_proba(prepare_features(labeled_test, columns))[:, 1]
            labels = labeled_test["is_late"].astype(int)
            risk_metrics = {"brier_score": float(brier_score_loss(labels, probabilities)),
                            "roc_auc": float(roc_auc_score(labels, probabilities)) if labels.nunique() == 2 else None,
                            "calibration_rows": len(labeled_valid), "test_rows": len(labels),
                            "observed_late_rate": float(labels.mean()), "mean_predicted_risk": float(probabilities.mean())}
        bundle = {"estimator": champion, "risk_estimator": risk_model, "columns": columns, "source": source, "target_definition": str(definitions[0]),
                  "defaults": defaults, "error_band_hours": error_band, "data_signature": signature,
                  "importance": importance, "run_id": run_id}
        joblib.dump(bundle, run_dir / f"{source}.joblib")
        metrics = calculate_metrics(test[TARGET], predicted)
        report["sources"][source] = {
            "name": SOURCE_NAMES.get(source, source), "target_definition": str(definitions[0]),
            "target_label": TARGET_LABELS.get(source, str(definitions[0])), "model": best, "model_name": MODEL_NAMES[best],
            "train_rows_available": len(train), "fit_rows": len(refit), "validation_rows": len(valid),
            "validation_fit_rows": len(fit), "validation_purged": purged, "test_rows": len(test),
            "validation": scores, "metrics": metrics, "baseline_metrics": baseline_metrics,
            "error_band_hours": error_band, "test_band_coverage": float((predictions["absolute_error_hours"] <= error_band).mean()),
            "features": columns, "importance": importance, "risk_metrics": risk_metrics,
        }
    if not report["sources"]:
        raise ValueError("No sources have valid training and test data. Prepare the data first.")
    if signature != data_signature(data_dir):
        raise RuntimeError("Dataset changed during training. Re-run training on the prepared dataset.")
    atomic_json(run_dir / "report.json", report)
    atomic_json(output_dir / "current.json", {"run_id": run_id, "data_signature": signature})
    progress("Training complete. All metrics are from held-out orders.")
    return report


def load_report(output_dir: Path) -> tuple[dict | None, Path | None]:
    pointer = Path(output_dir) / "current.json"
    if not pointer.exists():
        return None, None
    run_id = json.loads(pointer.read_text(encoding="utf-8"))["run_id"]
    if not run_id.replace("T", "").replace("Z", "").isdigit():
        raise ValueError("Invalid saved model run identifier")
    run_dir = Path(output_dir) / "runs" / run_id
    return json.loads((run_dir / "report.json").read_text(encoding="utf-8")), run_dir
