from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.base import clone


def read_table(path: str | Path) -> pd.DataFrame:
    """Read CSV, Parquet or Excel files."""
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)

    raise ValueError(f"Unsupported file format: {path.suffix}")


def load_xy(
    data_dir: str | Path,
    target: str | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame | None, pd.Series | None, str]:
    """Load the prepared Xtrain/ytrain and optional Xtest/ytest files."""
    data_dir = Path(data_dir)

    required = ["Xtrain.parquet", "ytrain.csv"]
    missing = [name for name in required if not (data_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing files in {data_dir}: {', '.join(missing)}"
        )

    X_train = read_table(data_dir / "Xtrain.parquet")
    y_frame = read_table(data_dir / "ytrain.csv")

    if target:
        if target not in y_frame.columns:
            raise ValueError(
                f"Target '{target}' not found in ytrain. "
                f"Available columns: {list(y_frame.columns)}"
            )
        target_col = target
    elif y_frame.shape[1] == 1:
        target_col = y_frame.columns[0]
    else:
        candidates = [
            c for c in y_frame.columns
            if any(word in str(c).lower() for word in
                   ("target", "delivery_time", "delivery_days", "duration", "time"))
        ]
        if len(candidates) == 1:
            target_col = candidates[0]
        else:
            raise ValueError(
                "ytrain.csv has multiple columns. Pass --target with the "
                f"correct target column. Available: {list(y_frame.columns)}"
            )

    y_train = pd.to_numeric(y_frame[target_col], errors="coerce")
    valid = y_train.notna()
    X_train = X_train.loc[valid].reset_index(drop=True)
    y_train = y_train.loc[valid].reset_index(drop=True)

    X_test = y_test = None
    x_test_path = data_dir / "Xtest.parquet"
    y_test_path = data_dir / "ytest.csv"

    if x_test_path.exists() and y_test_path.exists():
        X_test = read_table(x_test_path)
        y_test_frame = read_table(y_test_path)

        if target_col in y_test_frame.columns:
            y_test = pd.to_numeric(y_test_frame[target_col], errors="coerce")
        elif y_test_frame.shape[1] == 1:
            y_test = pd.to_numeric(y_test_frame.iloc[:, 0], errors="coerce")
        else:
            raise ValueError(
                "Cannot identify target column in ytest.csv. "
                f"Available: {list(y_test_frame.columns)}"
            )

        valid_test = y_test.notna()
        X_test = X_test.loc[valid_test].reset_index(drop=True)
        y_test = y_test.loc[valid_test].reset_index(drop=True)

    if not pd.api.types.is_numeric_dtype(y_train):
        raise TypeError("Regression target must be numeric.")

    return X_train, y_train, X_test, y_test, str(target_col)


def make_preprocessor(X: pd.DataFrame, scale_numeric: bool = False):
    """Build preprocessing for mixed numeric/categorical tabular data."""
    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(numeric_steps)
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])

    transformers = []
    if numeric_cols:
        transformers.append(("num", numeric_pipeline, numeric_cols))
    if categorical_cols:
        transformers.append(("cat", categorical_pipeline, categorical_cols))

    if not transformers:
        raise ValueError("No usable feature columns were found.")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=1.0,
    )


def calculate_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def _optional_estimators():
    """Return optional libraries only when they are installed."""
    estimators: dict[str, Any] = {}

    try:
        from catboost import CatBoostRegressor
        estimators["catboost"] = CatBoostRegressor(
            iterations=700,
            depth=8,
            learning_rate=0.04,
            loss_function="RMSE",
            verbose=False,
            random_seed=42,
            allow_writing_files=False,
        )
    except ImportError:
        pass

    try:
        from xgboost import XGBRegressor
        estimators["xgboost"] = XGBRegressor(
            n_estimators=700,
            max_depth=7,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            eval_metric="rmse",
            random_state=42,
            n_jobs=-1,
        )
    except ImportError:
        pass

    try:
        from lightgbm import LGBMRegressor
        estimators["lightgbm"] = LGBMRegressor(
            n_estimators=700,
            learning_rate=0.04,
            num_leaves=31,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        )
    except ImportError:
        pass

    return estimators


class DeliveryTimeModelManager:
    """Train, compare, persist and predict with regression models."""

    AVAILABLE_MODELS = {
        "ridge",
        "random_forest",
        "catboost",
        "xgboost",
        "lightgbm",
        "stacking",
    }

    def __init__(self, output_dir: str | Path = "models"):
        self.output_dir = Path(output_dir)
        self.artifacts_dir = self.output_dir / "artifacts"
        self.reports_dir = self.output_dir / "reports"
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

        self.models: dict[str, Any] = {}
        self.validation_results: dict[str, dict[str, float]] = {}
        self.test_results: dict[str, dict[str, float]] = {}
        self.best_model_name: str | None = None

    def _build_estimators(self, selected: list[str], X: pd.DataFrame):
        available = {
            "ridge": Ridge(alpha=1.0),
            "random_forest": RandomForestRegressor(
                n_estimators=350,
                min_samples_leaf=2,
                max_features=1.0,
                random_state=42,
                n_jobs=-1,
            ),
        }
        available.update(_optional_estimators())

        missing = [name for name in selected if name not in available]
        if missing:
            raise ImportError(
                f"These models are unavailable: {missing}. "
                "Install their packages or remove them from --models."
            )

        estimators = {}
        for name in selected:
            estimator = available[name]
            preprocessor = make_preprocessor(
                X,
                scale_numeric=(name == "ridge"),
            )
            estimators[name] = Pipeline([
                ("preprocessor", preprocessor),
                ("model", estimator),
            ])

        if "stacking" in selected:
            base_names = [
                name for name in ("random_forest", "xgboost", "lightgbm")
                if name in estimators
            ]
            if len(base_names) < 2:
                raise ValueError(
                    "Stacking requires at least two of: random_forest, "
                    "xgboost, lightgbm. Select/install at least two."
                )

            base_estimators = [
                (name, clone(estimators[name])) for name in base_names
            ]
            stack_preprocessor = make_preprocessor(X)
            estimators["stacking"] = Pipeline([
                ("preprocessor", stack_preprocessor),
                ("model", StackingRegressor(
                    estimators=base_estimators,
                    final_estimator=Ridge(alpha=1.0),
                    cv=3,
                    n_jobs=-1,
                )),
            ])

        return estimators

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        selected_models: list[str] | None = None,
        validation_size: float = 0.2,
    ) -> pd.DataFrame:
        from sklearn.model_selection import train_test_split

        selected_models = selected_models or [
            "ridge", "random_forest", "catboost", "xgboost", "lightgbm"
        ]

        unknown = set(selected_models) - self.AVAILABLE_MODELS
        if unknown:
            raise ValueError(f"Unknown model names: {sorted(unknown)}")

        X_fit, X_valid, y_fit, y_valid = train_test_split(
            X_train,
            y_train,
            test_size=validation_size,
            random_state=42,
        )

        estimators = self._build_estimators(selected_models, X_train)
        rows = []

        for name, pipeline in estimators.items():
            print(f"\n[TRAIN] {name}")
            try:
                pipeline.fit(X_fit, y_fit)
                predictions = pipeline.predict(X_valid)
                metrics = calculate_metrics(y_valid, predictions)

                self.validation_results[name] = metrics
                rows.append({"model": name, **metrics})
                print(
                    f"[VALIDATION] MAE={metrics['MAE']:.4f} | "
                    f"RMSE={metrics['RMSE']:.4f} | R2={metrics['R2']:.4f}"
                )

                # Refit the selected model on all available training rows.
                pipeline.fit(X_train, y_train)
                self.models[name] = pipeline

                artifact_path = self.artifacts_dir / f"{name}.joblib"
                joblib.dump(pipeline, artifact_path)
                print(f"[SAVED] {artifact_path}")

            except Exception as exc:
                warnings.warn(f"Model '{name}' failed and was skipped: {exc}")

        if not rows:
            raise RuntimeError("All model training attempts failed.")

        results = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
        self.best_model_name = str(results.iloc[0]["model"])

        results.to_csv(
            self.reports_dir / "validation_results.csv",
            index=False,
        )
        self._save_metadata()

        print(f"\n[BEST MODEL] {self.best_model_name}")
        return results

    def evaluate_test(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> pd.DataFrame:
        """Evaluate already-trained models on the held-out test set."""
        rows = []

        for name, model in self.models.items():
            predictions = model.predict(X_test)
            metrics = calculate_metrics(y_test, predictions)
            self.test_results[name] = metrics
            rows.append({"model": name, **metrics})

        results = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
        results.to_csv(self.reports_dir / "test_results.csv", index=False)
        self._save_metadata()
        return results

    def predict(self, X: pd.DataFrame, model_name: str | None = None):
        name = model_name or self.best_model_name
        if not name:
            raise RuntimeError("No trained model is available.")
        if name not in self.models:
            path = self.artifacts_dir / f"{name}.joblib"
            if not path.exists():
                raise FileNotFoundError(f"Model artifact not found: {path}")
            self.models[name] = joblib.load(path)
        return self.models[name].predict(X)

    def load_model(self, model_name: str):
        path = self.artifacts_dir / f"{model_name}.joblib"
        if not path.exists():
            raise FileNotFoundError(f"Model artifact not found: {path}")
        self.models[model_name] = joblib.load(path)
        return self.models[model_name]

    def _save_metadata(self):
        metadata = {
            "best_model": self.best_model_name,
            "validation_results": self.validation_results,
            "test_results": self.test_results,
        }
        with open(self.reports_dir / "metadata.json", "w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=4, ensure_ascii=False)
