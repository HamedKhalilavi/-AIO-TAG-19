"""Application services shared by the HTTP dashboard and command line."""
from __future__ import annotations

import json
import threading
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from core.data import FEATURES, NUMERIC_FEATURES, TARGET, haversine
from core.model import (SOURCE_NAMES, TARGET_LABELS, data_signature, event_times,
                        load_report, predict_hours, prepare_features, train_models)


class ShippingService:
    def __init__(self, data_dir: Path, output_dir: Path):
        self.data_dir, self.output_dir = Path(data_dir), Path(output_dir)
        self.lock = threading.Lock()
        self.job = {"status": "idle", "message": "Ready to train", "events": []}
        self._data = None
        self._signature = None
        self._bundles = {}
        self._dashboards = {}
        self._contexts = {}

    @property
    def data(self):
        if self._data is None:
            path = self.data_dir / "shipments.parquet"
            if not path.exists():
                raise FileNotFoundError("Prepared dataset missing. Run python main.py prepare first.")
            self._data = pd.read_parquet(path, filters=[("task_type", "in", ["delivery", "shipping"])])
            self._signature = data_signature(self.data_dir)
        return self._data

    def source_data(self, source: str):
        frame = self.data
        if source not in frame["source_dataset"].unique():
            raise ValueError("Unknown dataset source")
        return frame.loc[frame["source_dataset"].eq(source)]

    def report(self):
        report, run = load_report(self.output_dir)
        if report and report["data_signature"] != self.signature():
            return None, None
        return report, run

    def signature(self):
        # Cache per dataset file timestamp, but check for data preparation while
        # the server is running. Old models cannot silently serve new data.
        path = self.data_dir / "shipments.parquet"
        stamp = (path.stat().st_mtime_ns, path.stat().st_size) if path.exists() else None
        if getattr(self, "_stamp", None) != stamp:
            self._data = None
            self._signature = data_signature(self.data_dir) if stamp else None
            self._stamp = stamp
            self._dashboards.clear()
            self._contexts.clear()
        return self._signature

    def bundle(self, source: str):
        report, run = self.report()
        if not report or source not in report["sources"]:
            raise ValueError("No current model for this dataset. Train models from Model Performance.")
        key = (report["run_id"], source)
        if key not in self._bundles:
            self._bundles = {key: joblib.load(run / f"{source}.joblib")}
        return self._bundles[key], report["sources"][source]

    def catalog(self):
        self.signature()
        report, _ = self.report()
        results = []
        for source, group in self.data.groupby("source_dataset"):
            if not group["split"].eq("train").any():
                continue
            train = group[group["split"].eq("train")]
            fields = {}
            for col in ["origin_city", "destination_city", "shipping_mode", "product_category", "region_id"]:
                fields[col] = train[col].dropna().value_counts().head(500).index.astype(str).tolist()
            reference = train.sort_values("shipment_id").iloc[len(train) // 2]
            example = {c: (float(reference[c]) if c in NUMERIC_FEATURES else str(reference[c])) for c in FEATURES if pd.notna(reference[c])}
            results.append({"id": source, "name": SOURCE_NAMES.get(source, source),
                            "target_label": TARGET_LABELS.get(source, source), "rows": len(group),
                            "trained": bool(report and source in report["sources"]), "options": fields,
                            "available_features": [c for c in FEATURES if train[c].notna().any()], "example": example})
        results.sort(key=lambda r: (r["id"] != "olist", r["id"]))
        return {"sources": results, "ready": bool(report), "job": self.job,
                "total_delivery_rows": len(self.data), "trained_at": report["trained_at"] if report else None}

    def prediction_inputs(self, source: str, records: list[dict]) -> tuple[pd.DataFrame, list[list[str]]]:
        bundle, _ = self.bundle(source)
        context_key = (bundle["run_id"], source)
        if context_key not in self._contexts:
            train = self.source_data(source)
            train = train[train["split"].eq("train")]
            cities = {}
            for prefix in ("origin", "destination"):
                col = f"{prefix}_city"
                grouped = train.dropna(subset=[col]).groupby(train[col].str.casefold())
                city_features = grouped[col].first().to_frame("canonical_name")
                for suffix in ("state", "country", "latitude", "longitude"):
                    name = f"{prefix}_{suffix}"
                    city_features[name] = grouped[name].median() if name in NUMERIC_FEATURES else grouped[name].first()
                cities[prefix] = city_features.to_dict("index")
            schedules = train.dropna(subset=["shipping_mode"]).groupby("shipping_mode")["scheduled_duration_hours"].median().to_dict()
            self._contexts[context_key] = {"cities": cities, "schedules": schedules}
        context = self._contexts[context_key]
        rows, missing = [], []
        for record in records:
            if any(isinstance(v, (dict, list, tuple)) for v in record.values()):
                raise ValueError("Order fields must be individual text or numeric values")
            prohibited = {"duration_hours", "completed_at", "delay_hours", "is_late", "order_status", "review_score"} & set(record)
            if prohibited:
                raise ValueError("Outcome columns cannot be prediction inputs: " + ", ".join(sorted(prohibited)))
            values = {c: v for c, v in record.items() if c in FEATURES and v is not None and not (isinstance(v, float) and np.isnan(v)) and str(v).strip() != ""}
            for col in NUMERIC_FEATURES:
                if col in values:
                    try:
                        values[col] = float(values[col])
                    except (TypeError, ValueError):
                        raise ValueError(f"{col} must be numeric") from None
                    if not np.isfinite(values[col]):
                        raise ValueError(f"{col} must be finite")
                    if col not in {"origin_latitude", "origin_longitude", "destination_latitude", "destination_longitude", "destination_x", "destination_y"} and values[col] < 0:
                        raise ValueError(f"{col} cannot be negative")
                    if col.endswith("_latitude") and not -90 <= values[col] <= 90:
                        raise ValueError(f"{col} must be between -90 and 90")
                    if col.endswith("_longitude") and not -180 <= values[col] <= 180:
                        raise ValueError(f"{col} must be between -180 and 180")
                    ranges = {"order_hour": (0, 23), "order_month": (1, 12), "order_day_of_week": (0, 6), "order_is_weekend": (0, 1)}
                    if col in ranges and not ranges[col][0] <= values[col] <= ranges[col][1]:
                        raise ValueError(f"{col} is outside its valid range")
            order_time = record.get("order_time") or record.get("started_at")
            if order_time:
                parsed = pd.to_datetime(order_time, errors="coerce")
                if pd.isna(parsed):
                    raise ValueError("Order time is not a valid date")
                values.update(order_month=parsed.month, order_hour=parsed.hour)
                if source != "lade":
                    values.update(order_day_of_week=parsed.dayofweek, order_is_weekend=float(parsed.dayofweek >= 5))
            for prefix in ("origin", "destination"):
                city = values.get(f"{prefix}_city")
                if city:
                    city_values = context["cities"][prefix].get(str(city).casefold())
                    if city_values:
                        values[f"{prefix}_city"] = city_values["canonical_name"]
                        for suffix in ("state", "country", "latitude", "longitude"):
                            col = f"{prefix}_{suffix}"
                            if col in values:
                                continue
                            known = city_values.get(col)
                            if pd.notna(known):
                                values[col] = float(known) if col in NUMERIC_FEATURES else str(known)
            # Shipping plans in DataCo are determined by the selected service.
            if source == "dataco" and values.get("shipping_mode") and "scheduled_duration_hours" not in values:
                planned = context["schedules"].get(values["shipping_mode"])
                if planned is not None and pd.notna(planned):
                    values["scheduled_duration_hours"] = float(planned)
            coords = [f"{prefix}_{axis}" for prefix in ("origin", "destination") for axis in ("latitude", "longitude")]
            if "distance_km" not in values and all(c in values for c in coords):
                distance = haversine(*(pd.Series([values[c]], dtype=float) for c in coords)).iloc[0]
                if pd.notna(distance):
                    values["distance_km"] = float(distance)
            missing.append([c for c in bundle["columns"] if c not in values])
            # The training-only persisted statistics give partial orders a
            # defined fallback. Do not route new all-missing patterns through
            # arbitrary missing-value branches of a tree.
            for col in bundle["columns"]:
                if col not in values and bundle["defaults"].get(col) is not None:
                    values[col] = bundle["defaults"][col]
            rows.append(values)
        return prepare_features(pd.DataFrame(rows), bundle["columns"]), missing

    def predict(self, source: str, record: dict, *, explain: bool = True):
        bundle, result = self.bundle(source)
        frame, missing = self.prediction_inputs(source, [record])
        prediction = float(predict_hours(bundle["estimator"], frame)[0])
        effects = []
        for item in (bundle["importance"][:6] if explain else []):
            col = item["feature"]
            if pd.isna(frame.iloc[0][col]) or bundle["defaults"].get(col) is None:
                continue
            alternative = frame.copy()
            alternative[col] = bundle["defaults"][col]
            delta = prediction - float(predict_hours(bundle["estimator"], alternative)[0])
            effects.append({"feature": col, "difference_hours": delta})
        effects.sort(key=lambda r: abs(r["difference_hours"]), reverse=True)
        scheduled = record.get("scheduled_duration_hours")
        forecast_delay = prediction - float(scheduled) if scheduled not in (None, "") else None
        warnings = []
        for prefix in (("origin", "destination") if explain else ()):
            city = record.get(f"{prefix}_city")
            if city:
                known = self.source_data(source)
                known = known[known["split"].eq("train")][f"{prefix}_city"].dropna().str.casefold()
                if str(city).casefold() not in set(known):
                    warnings.append(f"Unseen {prefix} city; the model uses its unknown-category fallback.")
        order_time = record.get("order_time") or record.get("started_at")
        if order_time and source != "lade" and explain:
            last = event_times(self.source_data(source), "started_at").max()
            date = pd.to_datetime(order_time)
            if date.tzinfo:
                date = date.tz_localize(None)
            if date > last:
                warnings.append("This date is later than the historical data; future-period accuracy is not established.")
        return {"duration_hours": prediction, "lower_hours": max(0, prediction - bundle["error_band_hours"]),
                "upper_hours": prediction + bundle["error_band_hours"], "error_band_hours": bundle["error_band_hours"],
                "band_label": "90th percentile of temporal-validation absolute errors; not a delivery guarantee",
                "test_band_coverage": result["test_band_coverage"], "factors": effects[:3], "missing_features": missing[0],
                "model": result["model_name"], "target_label": result["target_label"],
                "predicted_delay_hours": forecast_delay, "warnings": warnings, "source": source,
                "eta": (pd.to_datetime(order_time) + pd.to_timedelta(prediction, unit="h")).isoformat() if order_time else None,
                "delay_risk": self.delay_risk(bundle, frame), "risk_metrics": result.get("risk_metrics"),
                "confidence": {"method": "Temporal validation absolute-error band", "nominal_coverage": 0.9,
                               "measured_test_coverage": result["test_band_coverage"],
                               "supplied_feature_fraction": 1 - len(missing[0]) / len(bundle["columns"])}}

    def delay_risk(self, bundle: dict, frame: pd.DataFrame):
        model = bundle.get("risk_estimator")
        if model is None:
            return None
        with threadpool_limits(limits=6):
            return float(model.predict_proba(frame)[0, 1])

    def batch_predict(self, source: str, frame: pd.DataFrame):
        if frame.empty or len(frame) > 5000:
            raise ValueError("Upload between 1 and 5,000 orders")
        if not (set(frame) & (set(FEATURES) - {"source_dataset", "task_type", "target_definition"})):
            raise ValueError("CSV must contain order features. Download the template first.")
        bundle, _ = self.bundle(source)
        inputs, missing = self.prediction_inputs(source, frame.astype(object).where(frame.notna(), None).to_dict("records"))
        result = frame.copy()
        result["predicted_duration_hours"] = predict_hours(bundle["estimator"], inputs)
        result["error_band_lower_hours"] = (result["predicted_duration_hours"] - bundle["error_band_hours"]).clip(lower=0)
        result["error_band_upper_hours"] = result["predicted_duration_hours"] + bundle["error_band_hours"]
        result["missing_feature_count"] = [len(m) for m in missing]
        if bundle.get("risk_estimator") is not None:
            with threadpool_limits(limits=6):
                result["delay_risk_probability"] = bundle["risk_estimator"].predict_proba(inputs)[:, 1]
        return result

    def scenarios(self, source: str, features: dict, scenarios: list[dict]):
        if not 1 <= len(scenarios) <= 8:
            raise ValueError("Compare between 1 and 8 scenarios")
        baseline = self.predict(source, features, explain=False)
        results = []
        for scenario in scenarios:
            changes = scenario.get("changes", {})
            if not changes or set(changes) - set(FEATURES + ["order_time"]):
                raise ValueError("Scenarios must change recognized order features")
            if set(changes) & {"source_dataset", "task_type", "target_definition"}:
                raise ValueError("A scenario cannot change the duration definition")
            result = self.predict(source, {**features, **changes}, explain=False)
            results.append({"label": str(scenario.get("label", "Alternative"))[:100],
                            "duration_hours": result["duration_hours"], "delay_risk": result["delay_risk"],
                            "difference_hours": result["duration_hours"] - baseline["duration_hours"],
                            "changes": changes})
        return {"baseline": baseline, "scenarios": results,
                "note": "Model sensitivity, not evidence of a causal effect. Other order details are held fixed."}

    def recommend(self, source: str, features: dict):
        train = self.source_data(source)
        train = train[train["split"].eq("train")]
        modes = train["shipping_mode"].dropna().unique()
        if len(modes) < 2:
            return {"available": False, "options": [], "note": "This dataset does not record alternative shipping methods. Select DataCo to compare observed shipping services."}
        results = []
        for mode in modes:
            plan = train.loc[train["shipping_mode"].eq(mode), "scheduled_duration_hours"].dropna()
            payload = {**features, "shipping_mode": str(mode)}
            if len(plan):
                payload["scheduled_duration_hours"] = float(plan.median())
            result = self.predict(source, payload, explain=False)
            results.append({"method": str(mode), "duration_hours": result["duration_hours"],
                            "delay_risk": result["delay_risk"], "scheduled_hours": payload.get("scheduled_duration_hours")})
        results.sort(key=lambda r: (r["duration_hours"], r["delay_risk"] or 0))
        return {"available": True, "recommended": results[0]["method"], "options": results,
                "note": "Ranked by predicted duration using each service's historical promise. Costs are unavailable. These comparisons are associations, not guaranteed effects of changing service."}

    def intelligence(self, source: str):
        group = self.source_data(source)
        bundle, score = self.bundle(source)
        _, run = self.report()
        predictions = pd.read_parquet(run / f"{source}_predictions.parquet")
        predictions["residual_hours"] = predictions["predicted_hours"] - predictions[TARGET]
        points = predictions.sample(min(180, len(predictions)), random_state=12)
        top = predictions.nlargest(8, "absolute_error_hours")
        residuals = {"bias_hours": float(predictions["residual_hours"].mean()),
                     "p90_absolute_error_hours": float(predictions["absolute_error_hours"].quantile(.9)),
                     "underestimate_fraction": float(predictions["residual_hours"].lt(0).mean()),
                     "points": [{"predicted": float(p), "residual": float(r)} for p, r in zip(points["predicted_hours"], points["residual_hours"])],
                     "largest_errors": [{"order_id": str(r.order_id), "actual_hours": float(r.duration_hours),
                                          "predicted_hours": float(r.predicted_hours), "residual_hours": float(r.residual_hours)} for r in top.itertuples()]}
        geo = group.dropna(subset=["destination_latitude", "destination_longitude", "is_late"]).copy()
        cells = []
        if len(geo):
            geo["lat_bin"] = np.floor(geo["destination_latitude"] / 2) * 2 + 1
            geo["lon_bin"] = np.floor(geo["destination_longitude"] / 2) * 2 + 1
            for (lat, lon), g in geo.groupby(["lat_bin", "lon_bin"]):
                if len(g) >= 20:
                    cells.append({"lat": float(lat), "lon": float(lon), "orders": len(g),
                                  "late_rate": float(g["is_late"].mean()), "mean_hours": float(g[TARGET].mean())})
        heatmap = {"available": bool(cells), "cells": cells, "binned_degrees": 2,
                   "note": "Observed late share within 2° geographic bins (at least 20 orders)." if cells else
                           "Delay mapping needs both a delivery promise and valid geographic coordinates. Only Olist currently has both; anonymized coordinates are not plotted as real locations."}
        methods = []
        for mode, g in group.dropna(subset=["shipping_mode"]).groupby("shipping_mode"):
            late = g["is_late"].dropna()
            methods.append({"name": str(mode), "orders": len(g), "mean_hours": float(g[TARGET].mean()),
                            "late_rate": float(late.mean()) if len(late) else None})
        return {"residuals": residuals, "heatmap": heatmap, "shipping_services": methods,
                "carriers": self.carriers(source, predictions), "risk_metrics": score.get("risk_metrics")}

    def carriers(self, source: str, predictions: pd.DataFrame | None = None):
        path = self.data_dir.parent / "Enrichment" / "carrier_mapping.csv"
        if not path.exists():
            return {"available": False, "rows": [], "note": "Carrier names are not present in the supplied datasets. Import a carrier mapping to compare real companies."}
        mapping = pd.read_csv(path, dtype="string")
        mapping = mapping[mapping["source_dataset"].eq(source)]
        orders = self.source_data(source).copy()
        orders["order_id"] = orders["order_id"].astype("string")
        joined = orders.merge(mapping, on=["source_dataset", "order_id"], how="inner", validate="one_to_one")
        if predictions is not None:
            joined = joined.merge(predictions[["shipment_id", "absolute_error_hours"]], on="shipment_id", how="left", validate="one_to_one")
        rows = []
        for name, g in joined.groupby("carrier_name"):
            late = g["is_late"].dropna()
            errors = g["absolute_error_hours"].dropna() if "absolute_error_hours" in g else pd.Series(dtype=float)
            rows.append({"name": str(name), "orders": len(g), "mean_hours": float(g[TARGET].mean()),
                         "late_rate": float(late.mean()) if len(late) else None,
                         "test_mae_hours": float(errors.mean()) if len(errors) else None, "test_rows": len(errors)})
        return {"available": bool(rows), "rows": rows, "note": "Companies matched to observed orders. Different route and shipment mixes can affect comparisons."}

    def import_carriers(self, frame: pd.DataFrame):
        required = ["source_dataset", "order_id", "carrier_name"]
        if not set(required) <= set(frame):
            raise ValueError("Carrier CSV requires source_dataset, order_id, carrier_name")
        frame = frame[required].astype("string").apply(lambda col: col.str.strip())
        if frame.empty or len(frame) > 100000 or frame.isna().any().any() or frame.eq("").any().any():
            raise ValueError("Supply 1–100,000 complete carrier mappings")
        if frame.duplicated(["source_dataset", "order_id"]).any():
            raise ValueError("Each source/order pair must have exactly one carrier")
        if frame["carrier_name"].str.len().gt(100).any():
            raise ValueError("Carrier names must be under 100 characters")
        known = self.data[["source_dataset", "order_id"]].astype("string")
        verified = frame.merge(known, on=["source_dataset", "order_id"], how="inner", validate="one_to_one")
        if len(verified) != len(frame):
            raise ValueError(f"{len(frame) - len(verified)} source/order IDs were not found in the delivery dataset")
        path = self.data_dir.parent / "Enrichment" / "carrier_mapping.csv"
        with self.lock:
            if path.exists():
                previous = pd.read_csv(path, dtype="string")
                frame = pd.concat([previous, frame]).drop_duplicates(["source_dataset", "order_id"], keep="last")
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".tmp")
            frame.to_csv(temp, index=False)
            temp.replace(path)
        return {"matched_rows": len(verified), "stored_rows": len(frame)}

    def dashboard(self, source: str):
        report, run = self.report()
        key = (source, report["run_id"] if report else None)
        if key in self._dashboards:
            return self._dashboards[key]
        group = self.source_data(source)
        score = report["sources"].get(source) if report else None
        observed = group[TARGET]
        delays = group["is_late"].dropna()
        delay_rate = float(delays.mean()) if len(delays) else None
        groups = []
        compare = "destination_state" if source == "olist" else "shipping_mode" if source == "dataco" else "destination_city"
        for name, subset in group.dropna(subset=[compare]).groupby(compare):
            late = subset["is_late"].dropna()
            if len(subset) >= 30:
                groups.append({"name": str(name), "orders": len(subset), "avg_hours": float(subset[TARGET].mean()),
                               "late_rate": float(late.mean()) if len(late) else None})
        groups.sort(key=lambda r: r["avg_hours"], reverse=True)
        result = {"source": source, "name": SOURCE_NAMES.get(source, source), "target_label": TARGET_LABELS.get(source, source),
                  "orders": len(group), "mean_hours": float(observed.mean()), "median_hours": float(observed.median()),
                  "late_rate": delay_rate, "late_orders_with_promise": len(delays), "segments": groups[:6], "segment_by": compare,
                  "performance": score, "trend": [], "scatter": [], "error_distribution": [],
                  "trained_at": report["trained_at"] if report else None,
                  "limitations": ["Associations describe observed data and model behavior, not causes.",
                                  "Weather and traffic are not recorded and are not used as predictors.",
                                  "Metrics refer to the held-out historical period, not a guarantee for future orders."]}
        if score:
            predictions = pd.read_parquet(run / f"{source}_predictions.parquet")
            context = group.set_index("shipment_id")
            predictions["month"] = predictions["shipment_id"].map(context["order_month"]).astype(int)
            for month, subset in predictions.groupby("month", sort=True):
                result["trend"].append({"month": int(month), "actual": float(subset[TARGET].mean()),
                                        "predicted": float(subset["predicted_hours"].mean()), "orders": len(subset)})
            points = predictions.sample(min(180, len(predictions)), random_state=42)
            result["scatter"] = [{"actual": float(a), "predicted": float(p)} for a, p in zip(points[TARGET], points["predicted_hours"])]
            counts, edges = np.histogram(predictions["absolute_error_hours"], bins=[0, 6, 12, 24, 48, 96, np.inf])
            result["error_distribution"] = [{"label": label, "count": int(n)} for label, n in zip(["<6 h", "6–12 h", "12–24 h", "1–2 d", "2–4 d", "4+ d"], counts)]
        self._dashboards[key] = result
        return result

    def start_training(self):
        with self.lock:
            if self.job["status"] == "running":
                raise ValueError("A training run is already in progress")
            self.job = {"status": "running", "message": "Preparing training data…", "events": []}
        def progress(message):
            self.job["message"] = message
            self.job["events"].append(message)
        def run():
            try:
                train_models(self.data_dir, self.output_dir, progress=progress)
                self._dashboards.clear()
                self._bundles.clear()
                self.job["status"] = "complete"
            except Exception as exc:
                import logging
                logging.exception("Training failed")
                self.job.update(status="failed", message=str(exc))
        threading.Thread(target=run, daemon=True, name="shipping-training").start()
        return self.job
