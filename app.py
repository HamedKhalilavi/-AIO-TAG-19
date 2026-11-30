"""Local FastAPI server. Run with python main.py (http://127.0.0.1:8000)."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from core.service import ShippingService

ROOT = Path(__file__).resolve().parent


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: str = Field(default="olist", max_length=100)
    features: dict


class ScenarioRequest(PredictionRequest):
    scenarios: list[dict] = Field(min_length=1, max_length=8)


def create_app(data_dir: Path = ROOT / "DATA" / "Cleaned", output_dir: Path = ROOT / "models"):
    api = FastAPI(title="Shipping Intelligence", version="1.0.0")
    service = ShippingService(data_dir, output_dir)
    api.state.service = service

    @api.exception_handler(ValueError)
    async def invalid_input(request: Request, exc: ValueError):
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @api.exception_handler(FileNotFoundError)
    async def unavailable(request: Request, exc: FileNotFoundError):
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @api.get("/api/health")
    def health():
        return {"status": "ok", "dataset_available": (data_dir / "shipments.parquet").exists()}

    @api.get("/api/catalog")
    def catalog():
        return service.catalog()

    @api.get("/api/dashboard")
    def dashboard(source: str = "olist"):
        return service.dashboard(source)

    @api.post("/api/predict")
    def predict(payload: PredictionRequest):
        return service.predict(payload.source, payload.features)

    @api.get("/api/intelligence")
    def intelligence(source: str = "olist"):
        return service.intelligence(source)

    @api.post("/api/scenarios")
    def scenarios(payload: ScenarioRequest):
        return service.scenarios(payload.source, payload.features, payload.scenarios)

    @api.post("/api/recommend")
    def recommend(payload: PredictionRequest):
        return service.recommend(payload.source, payload.features)

    @api.post("/api/carriers")
    async def import_carriers(request: Request, file: UploadFile = File(...)):
        origin = request.headers.get("origin")
        if origin and origin.rstrip("/") != str(request.base_url).rstrip("/"):
            raise HTTPException(403, "Import carrier mappings from this dashboard")
        payload = await file.read(10 * 1024 * 1024 + 1)
        if len(payload) > 10 * 1024 * 1024:
            raise HTTPException(413, "Carrier CSV must be under 10 MB")
        try:
            frame = pd.read_csv(io.BytesIO(payload), encoding="utf-8-sig", dtype="string")
        except (ValueError, UnicodeError):
            raise HTTPException(400, "Could not read the carrier mapping CSV") from None
        return service.import_carriers(frame)

    @api.get("/api/carriers/template")
    def carrier_template():
        return csv_response(pd.DataFrame(columns=["source_dataset", "order_id", "carrier_name"]), "carrier_mapping_template.csv")

    @api.get("/api/training")
    def training_status():
        return service.job

    @api.post("/api/train", status_code=202)
    def train(request: Request):
        # Same-origin local UI only; avoid cross-site requests triggering jobs.
        origin = request.headers.get("origin")
        if origin and origin.rstrip("/") != str(request.base_url).rstrip("/"):
            raise HTTPException(403, "Training must be started from this dashboard")
        return service.start_training()

    @api.post("/api/predict/batch")
    async def batch(source: str = "olist", file: UploadFile = File(...)):
        payload = await file.read(5 * 1024 * 1024 + 1)
        if len(payload) > 5 * 1024 * 1024:
            raise HTTPException(413, "CSV must be under 5 MB")
        try:
            frame = pd.read_csv(io.BytesIO(payload), encoding="utf-8-sig")
        except (ValueError, UnicodeError) as exc:
            raise HTTPException(400, "Could not read the CSV. Use a UTF-8 CSV with column headers.") from exc
        result = service.batch_predict(source, frame)
        return csv_response(result, "shipping_predictions.csv")

    def csv_response(frame, name):
        # CSV strings beginning with spreadsheet formula characters are escaped
        # for safe opening in Excel; numeric values stay numeric.
        frame = frame.copy()
        for col in frame.select_dtypes(include=["object", "string"]):
            frame[col] = frame[col].map(lambda v: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v)
        return Response(content="\ufeff" + frame.to_csv(index=False), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{name}"'})

    @api.get("/api/template")
    def template(source: str = "olist"):
        bundle, _ = service.bundle(source)
        # Only pre-outcome attributes; users can supply their own order IDs.
        row = {"order_id": "NEW-001", "order_time": "2026-11-25T09:00:00"}
        row.update({c: v for c, v in bundle["defaults"].items() if c not in {"source_dataset", "task_type", "target_definition"}})
        return csv_response(pd.DataFrame([row]), f"{source}_order_template.csv")

    @api.get("/api/export/predictions")
    def export_predictions(source: str = "olist"):
        service.bundle(source)
        _, run = service.report()
        return csv_response(pd.read_parquet(run / f"{source}_predictions.parquet"), f"{source}_holdout_predictions.csv")

    @api.get("/api/export/report")
    def export_report():
        report, _ = service.report()
        if not report:
            raise HTTPException(404, "Train models to create an evaluation report")
        return Response(json.dumps(report, indent=2), media_type="application/json",
                        headers={"Content-Disposition": 'attachment; filename="model_report.json"'})

    @api.get("/api/sources")
    def sources():
        report_path = data_dir / "data_report.json"
        external = ROOT / "resources" / "external_sources.json"
        return {"prepared": json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {},
                "external": json.loads(external.read_text(encoding="utf-8")) if external.exists() else []}

    api.mount("/static", StaticFiles(directory=ROOT / "ui"), name="static")

    @api.get("/")
    def index():
        return FileResponse(ROOT / "ui" / "index.html")

    @api.get("/judge")
    def judge_dashboard():
        """Competition-facing LOGIWISE presentation dashboard, backed by the live API."""
        return FileResponse(ROOT / "ui" / "judge.html")

    return api
