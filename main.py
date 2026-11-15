from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from core.model import DeliveryTimeModelManager, load_xy


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = PROJECT_ROOT / "DATA" / "Cleaned"
DEFAULT_OUTPUT = PROJECT_ROOT / "models"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Shipping delivery-time regression model manager"
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATASET,
        help="Directory containing Xtrain.parquet and ytrain.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Directory where trained models and reports are saved",
    )
    parser.add_argument(
        "--target",
        type=str,
        default=None,
        help="Target column name in ytrain.csv (auto-detected if omitted)",
    )
    parser.add_argument(
        "--models",
        type=str,
        default="ridge,random_forest,catboost,xgboost,lightgbm",
        help=(
            "Comma-separated model list: ridge,random_forest,catboost,"
            "xgboost,lightgbm,stacking"
        ),
    )
    parser.add_argument(
        "--validation-size",
        type=float,
        default=0.2,
        help="Validation fraction taken from the training data",
    )
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="Do not evaluate on Xtest/ytest",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    selected_models = [
        name.strip().lower()
        for name in args.models.split(",")
        if name.strip()
    ]

    print("=" * 65)
    print("SHIPPING INTELLIGENCE | DELIVERY TIME PREDICTION")
    print("=" * 65)
    print(f"[DATA] {args.data}")

    X_train, y_train, X_test, y_test, target_name = load_xy(
        args.data,
        target=args.target,
    )

    print(f"[INFO] Target: {target_name}")
    print(f"[INFO] Train shape: {X_train.shape}")
    print(f"[INFO] Target mean: {y_train.mean():.4f}")
    print(f"[INFO] Target median: {y_train.median():.4f}")

    manager = DeliveryTimeModelManager(args.output)

    validation_results = manager.train(
        X_train=X_train,
        y_train=y_train,
        selected_models=selected_models,
        validation_size=args.validation_size,
    )

    print("\n=== VALIDATION RESULTS ===")
    print(validation_results.to_string(index=False))

    if not args.skip_test and X_test is not None and y_test is not None:
        if len(X_test) != len(y_test):
            raise ValueError(
                f"Xtest/ytest row mismatch: {len(X_test)} != {len(y_test)}"
            )

        print("\n[INFO] Evaluating on the separate test set...")
        test_results = manager.evaluate_test(X_test, y_test)

        print("\n=== TEST RESULTS ===")
        print(test_results.to_string(index=False))
    else:
        print("\n[INFO] Test evaluation skipped or test files not found.")

    print("\n=== FINISHED ===")
    print(f"Best model: {manager.best_model_name}")
    print(f"Saved models: {manager.artifacts_dir}")
    print(f"Reports: {manager.reports_dir}")


if __name__ == "__main__":
    main()
