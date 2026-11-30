"""Run the dashboard, prepare data, or train delivery-time models."""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Shipping Intelligence: delivery-time prediction and analytics")
    parser.add_argument("command", nargs="?", default="serve", choices=["serve", "prepare", "train", "evaluate", "predict"])
    parser.add_argument("--data", type=Path, default=ROOT / "DATA" / "Cleaned")
    parser.add_argument("--output", type=Path, default=ROOT / "models")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "DATA" / "RAW")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--max-rows", type=int, default=100000, help="Per-source fit cap; 0 uses all training rows")
    parser.add_argument("--models", default="ridge,hist_gradient_boosting,lightgbm,xgboost",
                        help="Candidate regression models (ridge, hist_gradient_boosting, lightgbm, xgboost, random_forest)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--input", type=Path, help="CSV of unseen orders for the predict command")
    parser.add_argument("--source", default="olist")
    parser.add_argument("--predictions", type=Path, default=ROOT / "predictions.csv")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    if args.command == "serve":
        import uvicorn
        from app import create_app
        uvicorn.run(create_app(args.data, args.output), host=args.host, port=args.port)
    elif args.command == "prepare":
        import json
        from core.data import build_dataset
        config = json.loads(args.config.read_text(encoding="utf-8")) if args.config else None
        build_dataset(args.raw_dir, args.data, config=config)
    elif args.command == "train":
        from core.model import train_models
        if args.max_rows < 0:
            parser.error("--max-rows must be zero or positive")
        train_models(args.data, args.output, max_rows=args.max_rows,
                     selected=tuple(m.strip() for m in args.models.split(",") if m.strip()))
    elif args.command == "evaluate":
        from core.model import load_report
        report, _ = load_report(args.output)
        if not report:
            parser.error("No saved model. Run: python main.py train")
        for source, result in report["sources"].items():
            print(source, result["model_name"], result["metrics"])
    else:
        import pandas as pd
        from core.service import ShippingService
        if not args.input:
            parser.error("predict requires --input orders.csv")
        service = ShippingService(args.data, args.output)
        predicted = service.batch_predict(args.source, pd.read_csv(args.input))
        predicted.to_csv(args.predictions, index=False)
        print(f"Saved {len(predicted):,} predictions to {args.predictions}")


if __name__ == "__main__":
    main()
