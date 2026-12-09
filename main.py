"""Run the dashboard, prepare data, or train delivery-time models."""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
ROOT = Path(__file__).resolve().parent


def serve_dashboard(data_dir: Path, output_dir: Path, raw_dir: Path, host: str, port: int,
                    view: str | None) -> None:
    import threading
    import webbrowser

    import uvicorn

    from app import create_app

    server = uvicorn.Server(uvicorn.Config(create_app(data_dir, output_dir, raw_dir), host=host, port=port))
    finished = threading.Event()

    def open_dashboard() -> None:
        while not finished.wait(0.15):
            if server.started:
                address = "127.0.0.1" if host == "0.0.0.0" else host
                webbrowser.open(f"http://{address}:{port}/{view}")
                return

    if view:
        threading.Thread(target=open_dashboard, daemon=True).start()
    try:
        server.run()
    finally:
        finished.set()


def prepare_demo(raw_dir: Path, data_dir: Path, output_dir: Path, max_rows: int, models: tuple[str, ...]) -> None:
    import warnings

    from sklearn.exceptions import InconsistentVersionWarning

    from core.data import build_dataset
    from core.model import train_models
    from core.service import ShippingService

    service = ShippingService(data_dir, output_dir)
    try:
        service.data
    except FileNotFoundError:
        build_dataset(raw_dir, data_dir)

    try:
        report, _ = service.report()
        if report is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("error", InconsistentVersionWarning)
                service.bundle("olist")
            return
    except (FileNotFoundError, InconsistentVersionWarning):
        logging.info("Rebuilding the Olist model for this installation.")

    train_models(data_dir, output_dir, max_rows=max_rows, selected=models)


def main():
    if sys.argv[1:2] == ["recommend"]:
        from core.dispatch import main as dispatch

        dispatch(sys.argv[2:])
        return

    parser = argparse.ArgumentParser(description="Shipping Intelligence: delivery-time prediction and analytics",
                                     epilog="For dispatch CSV recommendations, run python main.py recommend --help.")
    parser.add_argument("command", nargs="?", default="serve",
                        choices=["serve", "demo", "gui", "prepare", "train", "evaluate", "predict"])
    parser.add_argument("--data", type=Path, default=ROOT / "DATA" / "Cleaned")
    parser.add_argument("--output", type=Path, default=ROOT / "models")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "DATA" / "RAW")
    parser.add_argument("--max-rows", type=int, default=100000, help="Olist fit cap; 0 uses all training rows")
    parser.add_argument("--models", default="ridge,hist_gradient_boosting,lightgbm,xgboost",
                        help="Candidate regression models (ridge, hist_gradient_boosting, lightgbm, xgboost, random_forest)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--open", action="store_true", help="Open the judging dashboard after startup")
    parser.add_argument("--view", choices=["judge", "dispatch"], default="judge", help="Dashboard to open")
    parser.add_argument("--input", type=Path, help="CSV of unseen orders for the predict command")
    parser.add_argument("--source", default="olist", choices=["olist"])
    parser.add_argument("--predictions", type=Path, default=ROOT / "predictions.csv")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    if args.max_rows < 0:
        parser.error("--max-rows must be zero or positive")
    models = tuple(name.strip() for name in args.models.split(",") if name.strip())
    if args.command in {"serve", "demo", "gui"}:
        if args.command == "demo":
            try:
                prepare_demo(args.raw_dir, args.data, args.output, args.max_rows, models)
            except (FileNotFoundError, ValueError) as error:
                parser.error(str(error))
        view = "dispatch" if args.command == "gui" else args.view if args.open else None
        serve_dashboard(args.data, args.output, args.raw_dir, args.host, args.port, view)
    elif args.command == "prepare":
        from core.data import build_dataset
        build_dataset(args.raw_dir, args.data)
    elif args.command == "train":
        from core.model import train_models
        train_models(args.data, args.output, max_rows=args.max_rows, selected=models)
    elif args.command == "evaluate":
        from core.service import ShippingService
        report, _ = ShippingService(args.data, args.output).report()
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
