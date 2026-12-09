"""Local FastAPI server. Run with python main.py (http://127.0.0.1:8000)."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from core.data import DEFAULT_RAW, OLIST
from core.dispatch import DispatchPlanner, MAX_CSV_BYTES, ORDER_COLUMNS, read_orders, recommendations_csv
from core.service import ShippingService

ROOT = Path(__file__).resolve().parent


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: str = Field(default="olist", max_length=100)
    features: dict


class ScenarioRequest(PredictionRequest):
    scenarios: list[dict] = Field(min_length=1, max_length=8)


class DispatchOrder(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(max_length=100)
    origin: str = Field(max_length=20)
    destination: str = Field(max_length=20)
    ready_at: str = Field(max_length=40)


class DispatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order: DispatchOrder
    as_of: str = Field(max_length=40)
    horizon_days: int = Field(default=7, ge=1, le=31)
    min_samples: int = Field(default=3, ge=3)
    language: str = Field(default="en", max_length=10)


def create_app(data_dir: Path = ROOT / "DATA" / "Cleaned", output_dir: Path = ROOT / "models",
               raw_dir: Path = DEFAULT_RAW):
    api = FastAPI(title="Shipping Intelligence", version="1.1.0")
    service = ShippingService(data_dir, output_dir)
    planner = DispatchPlanner(raw_dir)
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
        try:
            service.data
        except FileNotFoundError:
            return {"status": "ok", "dataset_available": False}
        return {"status": "ok", "dataset_available": True}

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
        return service.recommend(payload.source)

    @api.get("/api/dispatch")
    def dispatch_catalog():
        return {**planner.catalog, "example": planner.example()}

    @api.post("/api/dispatch/recommend")
    def dispatch_recommend(payload: DispatchRequest):
        return planner.recommend([payload.order.model_dump()], **payload.model_dump(exclude={"order"}))

    def dispatch_csv(content: str, filename: str, *, beyond_history: bool = False) -> Response:
        return Response("\ufeff" + content, media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{filename}"',
                                 "X-Planning-After-History": str(beyond_history).lower()})

    @api.get("/api/dispatch/template")
    def dispatch_template():
        return dispatch_csv(",".join(ORDER_COLUMNS) + "\r\n", "pending_orders_template.csv")

    @api.get("/api/dispatch/example.csv")
    def dispatch_example():
        example = planner.example()
        return csv_response(pd.DataFrame([example["order"]], columns=ORDER_COLUMNS), "olist_historical_order.csv")

    @api.post("/api/dispatch/batch")
    def dispatch_batch(file: UploadFile = File(...), as_of: str = Form(..., max_length=40),
                       horizon_days: int = Form(7, ge=1, le=31), min_samples: int = Form(3, ge=3),
                       language: str = Form("en", max_length=10)):
        payload = file.file.read(MAX_CSV_BYTES + 1)
        if len(payload) > MAX_CSV_BYTES:
            raise HTTPException(413, "Pending orders CSV must be at most 5 MB.")
        results = planner.recommend(read_orders(payload.decode("utf-8-sig")), as_of=as_of,
                                    horizon_days=horizon_days, min_samples=min_samples, language=language)
        return dispatch_csv(recommendations_csv(results["results"]), "dispatch_recommendations.csv",
                            beyond_history=results["beyond_history"])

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
        calendar = {"order_month", "order_hour", "order_day_of_week", "order_is_weekend"}
        features = [c for c in bundle["columns"] if c not in calendar]
        columns = ["order_id", "order_time", *features]
        return csv_response(pd.DataFrame(columns=columns), f"{source}_order_template.csv")

    @api.get("/api/export/predictions")
    def export_predictions(source: str = "olist"):
        predictions, _ = service.held_out_predictions(source)
        return csv_response(predictions, f"{source}_holdout_predictions.csv")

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
        prepared = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
        if prepared.get("dataset", {}).get("id") != OLIST["id"]:
            prepared = {}
        return {"dataset": OLIST, "prepared": prepared}

    api.mount("/static", StaticFiles(directory=ROOT / "ui"), name="static")

    @api.get("/")
    def index():
        return FileResponse(ROOT / "ui" / "index.html")

    @api.get("/judge")
    def judge_dashboard():
        """Competition-facing LOGIWISE presentation dashboard, backed by the live API."""
        return FileResponse(ROOT / "ui" / "judge.html")

    @api.get("/dispatch")
    def dispatch_dashboard():
        return FileResponse(ROOT / "ui" / "dispatch.html")

    return api
