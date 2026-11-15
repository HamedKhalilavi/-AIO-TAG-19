"""Build a reproducible, order-level shipping dataset from DATA/RAW.

Run ``python core/data.py`` from any working directory. Known dataset families
are detected by their columns, not their folder names. New layouts can be mapped
explicitly with --config; unknown files are always listed in data_report.json.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW = ROOT / "DATA" / "RAW"
DEFAULT_CLEAN = ROOT / "DATA" / "Cleaned"
TARGET = "duration_hours"
SUPPORTED = {".csv", ".tsv", ".parquet", ".pq", ".xlsx", ".xls"}

# Only features known at the prediction instant may enter Xtrain/Xtest.
NUMERIC_FEATURES = [
    "order_month", "order_hour", "order_day_of_week", "order_is_weekend",
    "item_count", "product_count", "seller_count", "total_price", "total_freight",
    "total_weight_g", "max_volume_cm3", "distance_km", "scheduled_duration_hours",
    "origin_latitude", "origin_longitude", "destination_latitude",
    "destination_longitude", "destination_x", "destination_y", "aoi_type",
]
CATEGORICAL_FEATURES = [
    "source_dataset", "task_type", "target_definition", "origin_city",
    "origin_state", "origin_country", "destination_city", "destination_state",
    "destination_country", "product_category", "shipping_mode", "payment_type",
    "customer_segment", "market", "region_id", "coordinate_system",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
METADATA = [
    "shipment_id", "order_id", "source_file", "started_at", "completed_at",
    "timestamp_year_known", "split", "delay_hours", "is_late", TARGET,
]
LOG = logging.getLogger("shipping.data")


def read_table(path: str | Path, **kwargs: Any) -> pd.DataFrame:
    """Read a table without silently replacing invalid characters or bad rows."""
    path = Path(path)
    if path.suffix.lower() in {".csv", ".tsv"}:
        kwargs.setdefault("sep", "\t" if path.suffix.lower() == ".tsv" else ",")
        for encoding in ("utf-8-sig", "cp1252", "latin-1"):
            try:
                return pd.read_csv(path, encoding=encoding, **kwargs)
            except UnicodeDecodeError:
                continue
        raise ValueError(f"Cannot decode {path}")
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path, **kwargs)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path, **kwargs)
    raise ValueError(f"Unsupported format: {path}")


def column_names(path: Path) -> set[str]:
    if path.suffix.lower() in {".parquet", ".pq"}:
        import pyarrow.parquet as pq
        return set(pq.read_schema(path).names)
    return set(read_table(path, nrows=0).columns)


def number(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(frame.get(column, pd.Series(np.nan, index=frame.index)), errors="coerce")


def dates(values: pd.Series) -> pd.Series:
    # UTC gives consistent arithmetic for aware timestamps. Naive source times
    # retain their wall-clock differences; no source timezone is invented.
    return pd.to_datetime(values, errors="coerce", format="mixed", utc=True).dt.tz_localize(None)


def lade_dates(values: pd.Series) -> pd.Series:
    # LaDe omits the year. 2000 is an INTERNAL month/day arithmetic anchor only.
    # It is never exported as a real event year or used to derive a weekday.
    return pd.to_datetime("2000-" + values.astype("string"), format="%Y-%m-%d %H:%M:%S", errors="coerce")


def calendar_features(frame: pd.DataFrame, times: pd.Series, known_year: bool = True) -> None:
    frame["order_month"] = times.dt.month
    frame["order_hour"] = times.dt.hour
    if known_year:
        frame["order_day_of_week"] = times.dt.day_of_week
        frame["order_is_weekend"] = times.dt.day_of_week.ge(5).where(times.notna()).astype(float)


def haversine(lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series) -> pd.Series:
    valid = lat1.between(-90, 90) & lat2.between(-90, 90) & lon1.between(-180, 180) & lon2.between(-180, 180)
    a1, o1, a2, o2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin((o2 - o1) / 2) ** 2
    return (6371.0088 * 2 * np.arcsin(np.sqrt(a.clip(0, 1)))).where(valid)


class DatasetBuilder:
    def __init__(self, raw_dir: Path, clean_dir: Path, *, config: dict | None = None,
                 test_size: float = 0.2, tasks: tuple[str, ...] = ("delivery", "shipping"),
                 write_csv: bool = True):
        self.raw_dir = Path(raw_dir).resolve()
        self.clean_dir = Path(clean_dir).resolve()
        if not self.raw_dir.is_dir():
            raise FileNotFoundError(f"Raw directory does not exist: {self.raw_dir}")
        if self.clean_dir == self.raw_dir or self.raw_dir in self.clean_dir.parents:
            raise ValueError("Output directory must be outside the raw directory.")
        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1.")
        self.config = config or {}
        self.test_size, self.tasks, self.write_csv = test_size, tasks, write_csv
        self.frames: list[pd.DataFrame] = []
        self.rejected: list[pd.DataFrame] = []
        self.inventory: dict[str, dict] = {}
        self.split_report: list[dict] = []
        self.auxiliary: dict[str, list[pd.DataFrame]] = {}

    def relative(self, path: Path) -> str:
        return path.relative_to(self.raw_dir).as_posix()

    def note(self, path: Path, status: str, reason: str = "", **counts: Any) -> None:
        self.inventory[self.relative(path)] = {"status": status, "reason": reason, **counts}

    def auxiliary_table(self, name: str, frame: pd.DataFrame, path: Path) -> None:
        frame = frame.copy()
        frame["source_file"] = self.relative(path)
        self.auxiliary.setdefault(name, []).append(frame)
        self.note(path, "auxiliary", "No observed delivery-duration target", rows=len(frame))

    def add(self, frame: pd.DataFrame, path: Path, source: str, task: str,
            definition: str, *, known_year: bool = True) -> None:
        frame = frame.copy()
        frame["source_dataset"], frame["task_type"] = source, task
        frame["target_definition"], frame["source_file"] = definition, self.relative(path)
        frame["timestamp_year_known"] = known_year
        frame["order_id"] = frame["order_id"].astype("string").str.strip()
        city = frame.get("destination_city", pd.Series("", index=frame.index)).fillna("").astype("string")
        # Length-prefixed components prevent ambiguous keys when an ID contains ':'
        parts = [pd.Series(source, index=frame.index), pd.Series(definition, index=frame.index), city, frame["order_id"]]
        frame["shipment_id"] = ""
        for part in parts:
            part = part.astype("string")
            frame["shipment_id"] = frame["shipment_id"] + part.str.len().astype("string") + ":" + part
        frame[TARGET] = number(frame, TARGET)
        invalid_id = frame["order_id"].isna() | frame["order_id"].eq("")
        invalid_target = frame[TARGET].isna() | ~np.isfinite(frame[TARGET]) | frame[TARGET].lt(0)
        invalid = invalid_id | invalid_target
        if invalid.any():
            bad = frame.loc[invalid, ["order_id", "source_file"]].copy()
            bad["reason"] = np.where(invalid_id[invalid], "missing_order_id", "missing_negative_or_nonfinite_duration")
            self.rejected.append(bad)
        self.frames.append(frame.loc[~invalid])
        self.note(path, "processed", source=source, input_orders=len(frame), invalid_orders=int(invalid.sum()))

    def reject_orders(self, frame: pd.DataFrame, path: Path, mask: pd.Series, reason: str) -> None:
        bad = frame.loc[mask, ["order_id"]].copy()
        bad["source_file"], bad["reason"] = self.relative(path), reason
        self.rejected.append(bad)

    def olist(self, path: Path, *, analytical: bool = False) -> None:
        orders = read_table(path)
        base = orders[["order_id"]].copy()
        start = dates(orders["order_purchase_timestamp"])
        end = dates(orders["order_delivered_customer_date"])
        base["started_at"], base["completed_at"] = start.astype("string"), end.astype("string")
        base[TARGET] = (end - start).dt.total_seconds() / 3600
        base["_start"], base["_end"] = start, end
        calendar_features(base, start)
        if "order_status" in orders:
            delivered = orders["order_status"].eq("delivered")
            self.reject_orders(base, path, ~delivered, "not_delivered")
            base = base.loc[delivered].copy()

        if analytical:
            mapping = {
                "customer_city": "destination_city", "customer_state": "destination_state",
                "seller_city": "origin_city", "seller_state": "origin_state",
                "n_items": "item_count", "n_distinct_products": "product_count", "n_sellers": "seller_count",
                "total_price": "total_price", "total_freight": "total_freight", "total_weight_g": "total_weight_g",
                "max_volume_cm3": "max_volume_cm3", "primary_category": "product_category",
                "customer_lat": "destination_latitude", "customer_lng": "destination_longitude",
                "seller_lat": "origin_latitude", "seller_lng": "origin_longitude", "distance_km": "distance_km",
            }
            for original, canonical in mapping.items():
                if original in orders:
                    base[canonical] = orders[original]
        else:
            def related(filename: str) -> pd.DataFrame | None:
                sibling = path.parent / filename
                if not sibling.exists():
                    return None
                self.note(sibling, "joined", "Aggregated or joined to Olist orders")
                return read_table(sibling)

            customers = related("olist_customers_dataset.csv")
            if customers is not None:
                customer_features = customers.rename(columns={
                    "customer_city": "destination_city", "customer_state": "destination_state"})
                customer_features = orders[["order_id", "customer_id"]].merge(
                    customer_features, on="customer_id", how="left", validate="many_to_one").set_index("order_id")
                for col in ("destination_city", "destination_state", "customer_zip_code_prefix"):
                    base[col] = base["order_id"].map(customer_features[col])

            items = related("olist_order_items_dataset.csv")
            if items is not None:
                products = related("olist_products_dataset.csv")
                sellers = related("olist_sellers_dataset.csv")
                if products is not None:
                    items = items.merge(products, on="product_id", how="left", validate="many_to_one")
                    items["_volume"] = items["product_length_cm"] * items["product_height_cm"] * items["product_width_cm"]
                    translations = related("product_category_name_translation.csv")
                    if translations is not None:
                        lookup = translations.set_index("product_category_name")["product_category_name_english"]
                        items["product_category_name"] = items["product_category_name"].map(lookup).fillna(items["product_category_name"])
                if sellers is not None:
                    items = items.merge(sellers, on="seller_id", how="left", validate="many_to_one")
                group = items.groupby("order_id", sort=False)
                sums = group[["price", "freight_value"]].sum(min_count=1).rename(columns={"price": "total_price", "freight_value": "total_freight"})
                sums["item_count"] = group.size()
                sums["product_count"], sums["seller_count"] = group["product_id"].nunique(), group["seller_id"].nunique()
                if "product_weight_g" in items:
                    sums["total_weight_g"] = group["product_weight_g"].sum(min_count=1)
                    sums["max_volume_cm3"] = group["_volume"].max()
                    sums["product_category"] = group["product_category_name"].first()
                for original, canonical in [("seller_city", "origin_city"), ("seller_state", "origin_state"), ("seller_zip_code_prefix", "seller_zip_code_prefix")]:
                    if original in items:
                        sums[canonical] = group[original].first()
                for col in sums:
                    base[col] = base["order_id"].map(sums[col])

            geo = related("olist_geolocation_dataset.csv")
            if geo is not None:
                # Bad coordinates must not contaminate a postcode's average.
                valid = geo["geolocation_lat"].between(-34, 6) & geo["geolocation_lng"].between(-74, -34)
                geo = geo.loc[valid].groupby("geolocation_zip_code_prefix")[["geolocation_lat", "geolocation_lng"]].mean()
                for prefix, zip_col in [("origin", "seller_zip_code_prefix"), ("destination", "customer_zip_code_prefix")]:
                    if zip_col in base:
                        base[f"{prefix}_latitude"] = base[zip_col].map(geo["geolocation_lat"])
                        base[f"{prefix}_longitude"] = base[zip_col].map(geo["geolocation_lng"])
                coords = [f"{prefix}_{axis}" for prefix in ("origin", "destination") for axis in ("latitude", "longitude")]
                if all(c in base for c in coords):
                    base["distance_km"] = haversine(*(number(base, c) for c in coords))

            # Multiple payment events/reviews may occur after checkout. Do not
            # infer their availability merely because a join key exists.
            for filename in ("olist_order_payments_dataset.csv", "olist_order_reviews_dataset.csv"):
                sibling = path.parent / filename
                if sibling.exists():
                    self.note(sibling, "excluded", "Post-checkout payment events or post-delivery reviews; unavailable at prediction")

        promise = dates(orders["order_estimated_delivery_date"])
        base["scheduled_duration_hours"] = ((promise - start).dt.total_seconds() / 3600).where(promise.ge(start))
        base["delay_hours"] = (end - promise).dt.total_seconds() / 3600
        base["is_late"] = base["delay_hours"].gt(0).where(base["delay_hours"].notna()).astype(float)
        base["origin_country"] = base["destination_country"] = "Brazil"
        base["coordinate_system"] = "wgs84"
        self.add(base, path, "olist", "delivery", "order_purchase_to_customer_delivery")

    def dataco(self, path: Path) -> None:
        data = read_table(path).rename(columns={"Order Id": "order_id"})
        # Remove exact item duplicates before sums; preserve different order items.
        data = data.drop_duplicates()
        group = data.groupby("order_id", sort=False, dropna=False)
        first = group.first()
        base = pd.DataFrame(index=first.index)
        mapping = {
            "Order City": "destination_city", "Order State": "destination_state", "Order Country": "destination_country",
            "Shipping Mode": "shipping_mode", "Type": "payment_type", "Customer Segment": "customer_segment",
            "Market": "market", "Category Name": "product_category", "Order Region": "region_id",
        }
        for original, canonical in mapping.items():
            base[canonical] = first[original]
        base["item_count"] = group["Order Item Quantity"].sum(min_count=1)
        base["product_count"] = group["Order Item Cardprod Id"].nunique()
        base["total_price"] = group["Order Item Total"].sum(min_count=1)
        base[TARGET] = pd.to_numeric(first["Days for shipping (real)"], errors="coerce") * 24
        base["scheduled_duration_hours"] = pd.to_numeric(first["Days for shipment (scheduled)"], errors="coerce") * 24
        start, end = dates(first["order date (DateOrders)"]), dates(first["shipping date (DateOrders)"])
        base["started_at"], base["completed_at"] = start.astype("string"), end.astype("string")
        base["_start"], base["_end"] = start, end
        base["delay_hours"] = base[TARGET] - base["scheduled_duration_hours"]
        base["is_late"] = base["delay_hours"].gt(0).where(base["delay_hours"].notna()).astype(float)
        calendar_features(base, start)
        base = base.reset_index()
        canceled_items = data["Delivery Status"].eq("Shipping canceled") | data["Order Status"].isin(["CANCELED", "SUSPECTED_FRAUD"])
        canceled = canceled_items.groupby(data["order_id"], dropna=False).any().reindex(first.index)
        inconsistent = group["Days for shipping (real)"].nunique(dropna=False).gt(1).reindex(first.index)
        self.reject_orders(base, path, pd.Series(canceled.to_numpy(), index=base.index), "shipping_canceled_or_suspected_fraud")
        self.reject_orders(base, path, pd.Series(inconsistent.to_numpy(), index=base.index), "conflicting_item_shipping_durations")
        base = base.loc[~(canceled | inconsistent).to_numpy()].copy()
        # This is the reported shipping duration, not a verified customer receipt
        # timestamp. Keep that distinction visible to training and evaluation.
        self.add(base, path, "dataco", "shipping", "reported_shipping_duration")

    def lade(self, path: Path, pickup: bool) -> None:
        data = read_table(path)
        finish = "pickup_time" if pickup else "delivery_time"
        id_col = "order_id" if "order_id" in data else "package_id"
        base = data[[id_col]].rename(columns={id_col: "order_id"}).copy()
        start, end = lade_dates(data["accept_time"]), lade_dates(data[finish])
        # Explicit month/day values are authoritative. Negative intervals are
        # rejected, not silently repaired as a one-day rollover.
        base["started_at"], base["completed_at"] = data["accept_time"], data[finish]
        base["_start"], base["_end"] = start, end
        base[TARGET] = (end - start).dt.total_seconds() / 3600
        calendar_features(base, start, known_year=False)
        for original, canonical in [("city", "destination_city"), ("region_id", "region_id"), ("aoi_type", "aoi_type")]:
            if original in data:
                base[canonical] = data[original]
        base["destination_country"] = "China"
        if {"lat", "lng"} <= set(data):
            base["destination_latitude"], base["destination_longitude"] = number(data, "lat"), number(data, "lng")
            base["coordinate_system"] = "wgs84"
        else:
            base["destination_x"], base["destination_y"] = number(data, "x"), number(data, "y")
            base["coordinate_system"] = "anonymized"
        # GPS nearest to accept_time may actually be recorded in the future;
        # omit all event GPS fields rather than assume they were available.
        if pickup and "time_window_end" in data:
            promise = lade_dates(data["time_window_end"])
            base["scheduled_duration_hours"] = ((promise - start).dt.total_seconds() / 3600).where(promise.ge(start))
            base["delay_hours"] = (end - promise).dt.total_seconds() / 3600
            base["is_late"] = base["delay_hours"].gt(0).where(base["delay_hours"].notna()).astype(float)
        task = "pickup" if pickup else "delivery"
        self.add(base, path, "lade", task, f"task_accept_to_{task}", known_year=False)

    def configured(self, path: Path, spec: dict) -> None:
        """Map an explicitly declared new source; never guess duration units."""
        data = read_table(path)
        required = {"source_dataset", "task_type", "target_definition", "columns"}
        if not required <= set(spec):
            raise ValueError(f"Config for {path} requires {sorted(required)}")
        allowed = set(FEATURES + ["order_id", "started_at", "completed_at", TARGET])
        unknown = set(spec["columns"]) - allowed
        if unknown:
            raise ValueError(f"Unapproved canonical columns: {sorted(unknown)}")
        base = pd.DataFrame(index=data.index)
        for canonical, original in spec["columns"].items():
            base[canonical] = data[original]
        for col, value in spec.get("constants", {}).items():
            if col not in allowed:
                raise ValueError(f"Unapproved constant: {col}")
            base[col] = value
        if "order_id" not in base:
            raise ValueError(f"Config for {path} needs an order_id mapping")
        start = dates(base.get("started_at", pd.Series(pd.NaT, index=base.index)))
        end = dates(base.get("completed_at", pd.Series(pd.NaT, index=base.index)))
        base["_start"], base["_end"] = start, end
        if TARGET in base:
            unit = spec.get("duration_unit")
            factors = {"seconds": 1 / 3600, "minutes": 1 / 60, "hours": 1, "days": 24}
            if unit not in factors:
                raise ValueError("A mapped duration requires duration_unit: seconds/minutes/hours/days")
            base[TARGET] = number(base, TARGET) * factors[unit]
        else:
            base[TARGET] = (end - start).dt.total_seconds() / 3600
        calendar_features(base, start)
        self.add(base, path, spec["source_dataset"], spec["task_type"], spec["target_definition"])

    def routing_excel(self, path: Path) -> None:
        sheets = pd.read_excel(path, sheet_name=None)
        orders, edges = [], []
        for sheet, data in sheets.items():
            if "NODE_ID" in data:
                # LAT means latest arrival time here, not latitude.
                data = data.rename(columns={"NODE_ID": "node_id", "WEIGHT": "weight_raw", "VOLUME": "volume_raw",
                                            "SERVICE_TIME": "service_time_raw", "EAT": "earliest_arrival_raw",
                                            "LAT": "latest_arrival_raw", "TIME WINDOW": "time_window_raw"})
                data["sheet"] = sheet
                orders.append(data)
            elif re.fullmatch(r"(?:distance|time)_matrix_.+", path.stem):
                rows = data.iloc[:, 0]
                matrix = data.iloc[:, 1:].copy()
                matrix.index = rows
                matrix.index.name = "from_node"
                matrix.columns.name = "to_node"
                long = matrix.stack().rename("value_raw").reset_index()
                long["matrix_kind"] = re.sub(r"_\d+$", "", path.stem)
                match = re.search(r"day_(\d+)", str(path))
                long["day"] = int(match.group(1)) if match else pd.NA
                long["unit"] = "unspecified_in_source"
                edges.append(long)
        if orders:
            self.auxiliary_table("routing_orders", pd.concat(orders, ignore_index=True), path)
        elif edges:
            self.auxiliary_table("route_matrices", pd.concat(edges, ignore_index=True), path)
        else:
            self.note(path, "unrecognized", "Excel layout has no registered adapter; add a config mapping")

    def discover(self) -> None:
        paths = sorted(p for p in self.raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED)
        # Raw Olist and real-coordinate LaDe have priority over their derivatives.
        paths.sort(key=lambda p: (p.name == "olist_analytical.parquet", "anonymous" in str(p).lower(), self.relative(p)))
        for path in paths:
            if self.relative(path) in self.inventory:
                continue
            LOG.info("Reading %s", self.relative(path))
            mappings = [s for s in self.config.get("datasets", []) if fnmatch.fnmatch(self.relative(path), s["pattern"])]
            if len(mappings) > 1:
                raise ValueError(f"Multiple config patterns match {path}")
            if mappings:
                self.configured(path, mappings[0])
                continue
            if path.suffix.lower() in {".xlsx", ".xls"}:
                self.routing_excel(path)
                continue
            cols = column_names(path)
            if {"order_purchase_timestamp", "order_delivered_customer_date", "order_id"} <= cols:
                self.olist(path, analytical={"n_items", "total_price"} <= cols)
            elif {"Days for shipping (real)", "Order Id"} <= cols:
                self.dataco(path)
            elif "accept_time" in cols and ({"order_id", "package_id"} & cols) and ({"delivery_time", "pickup_time"} & cols):
                self.lade(path, pickup="pickup_time" in cols)
            elif {"ip", "url", "Product", "Date"} <= cols:
                self.auxiliary_table("access_logs", read_table(path, usecols=["Product", "Category", "Date", "Month", "Hour", "Department"]), path)
            elif {"FIELDS", "DESCRIPTION"} <= cols:
                self.auxiliary_table("source_descriptions", read_table(path), path)
            elif path.stem.lower() in {"xtrain", "xtest", "ytrain", "ytest"}:
                self.note(path, "excluded", "Published Olist classification partitions duplicate the full orders; is_late is not a duration")
            else:
                self.note(path, "unrecognized", "No registered adapter; add an explicit config mapping")

    def split(self, frame: pd.DataFrame) -> pd.DataFrame:
        frame = frame.copy()
        frame["split"] = "auxiliary_task"
        for key, group in frame.loc[frame["task_type"].isin(self.tasks)].groupby(["source_dataset", "target_definition"], sort=True):
            group = group.sort_values(["_start", "shipment_id"], kind="stable")
            valid = group["_start"].notna() & group["_end"].notna() & group["_end"].ge(group["_start"])
            frame.loc[group.index, "split"] = "missing_split_timestamp"
            usable = group.loc[valid]
            times = usable["_start"].drop_duplicates().sort_values()
            if len(times) < 2:
                self.split_report.append({"source": list(key), "excluded": len(group), "reason": "Need at least two distinct order times"})
                continue
            cut = min(len(times) - 1, max(1, int(len(times) * (1 - self.test_size))))
            boundary = times.iloc[cut]
            test = usable["_start"].ge(boundary)
            train = usable["_start"].lt(boundary) & usable["_end"].lt(boundary)
            frame.loc[usable.index, "split"] = "purged_overlap"
            frame.loc[usable.index[train], "split"] = "train"
            frame.loc[usable.index[test], "split"] = "test"
            self.split_report.append({"source": list(key), "test_starts_at": str(boundary) if bool(usable["timestamp_year_known"].all()) else boundary.strftime("%m-%d %H:%M:%S"),
                                      "timestamp_year_known": bool(usable["timestamp_year_known"].all()),
                                      "train": int(train.sum()), "test": int(test.sum()),
                                      "purged_overlap": int((~train & ~test).sum()), "missing_timestamp": int((~valid).sum())})
        return frame

    def build(self) -> pd.DataFrame:
        self.discover()
        if not self.frames or not any(len(f) for f in self.frames):
            raise ValueError("No valid shipping records found. Check raw files and config mappings.")
        frame = pd.concat(self.frames, ignore_index=True, sort=False)
        # Repeated exports of the same shipment must never reach both splits.
        conflict = frame.groupby("shipment_id")[TARGET].agg(["min", "max"])
        conflict_ids = conflict.index[~np.isclose(conflict["min"], conflict["max"], atol=1e-6, rtol=1e-6)]
        conflicts = frame["shipment_id"].isin(conflict_ids)
        self.reject_orders(frame, self.raw_dir / "multiple_sources", conflicts, "conflicting_duplicate_duration")
        frame = frame.loc[~conflicts].copy()
        duplicates = int(frame["shipment_id"].duplicated().sum())
        frame = frame.drop_duplicates("shipment_id", keep="first").reset_index(drop=True)
        for col in NUMERIC_FEATURES:
            frame[col] = number(frame, col).replace([np.inf, -np.inf], np.nan).astype(float)
        for col in CATEGORICAL_FEATURES:
            values = frame.get(col, pd.Series(pd.NA, index=frame.index)).astype("string").str.strip()
            frame[col] = values.replace("", pd.NA)
        for col in ["started_at", "completed_at", "delay_hours", "is_late"]:
            if col not in frame:
                frame[col] = np.nan
        frame = self.split(frame).sort_values(["source_dataset", "target_definition", "shipment_id"], kind="stable").reset_index(drop=True)
        train, test = frame.loc[frame["split"].eq("train")], frame.loc[frame["split"].eq("test")]
        if train.empty or test.empty:
            raise ValueError("No temporal train/test split available; include valid start/completion times and more than one order time.")
        self.clean_dir.mkdir(parents=True, exist_ok=True)
        output = frame[METADATA + FEATURES]
        output.to_parquet(self.clean_dir / "shipments.parquet", index=False)
        if self.write_csv:
            output.to_csv(self.clean_dir / "shipments.csv", index=False, encoding="utf-8-sig")
        # Missing values are deliberately retained. Fit imputers/encoders on the
        # training partition in the model pipeline, never on the merged data.
        for name, subset in [("train", train), ("test", test)]:
            features = subset[FEATURES].copy()
            for col in CATEGORICAL_FEATURES:
                features[col] = features[col].astype(object).where(features[col].notna(), np.nan)
            features.to_parquet(self.clean_dir / f"X{name}.parquet", index=False)
            subset[[TARGET]].to_csv(self.clean_dir / f"y{name}.csv", index=False)
            subset[["shipment_id", "source_dataset", "target_definition", "started_at"]].to_csv(self.clean_dir / f"{name}_metadata.csv", index=False)
        auxiliary_dir = self.clean_dir / "auxiliary"
        auxiliary_dir.mkdir(exist_ok=True)
        for name, tables in self.auxiliary.items():
            pd.concat(tables, ignore_index=True).to_parquet(auxiliary_dir / f"{name}.parquet", index=False)
        rejected = pd.concat(self.rejected, ignore_index=True) if self.rejected else pd.DataFrame(columns=["order_id", "source_file", "reason"])
        rejected.to_csv(self.clean_dir / "rejected_rows.csv", index=False, encoding="utf-8-sig")
        report = {
            "target": TARGET, "target_unit": "hours", "rows": len(frame), "duplicate_rows_removed": duplicates,
            "conflicting_duplicate_ids_rejected": len(conflict_ids), "rejected_rows": len(rejected),
            "rows_by_source_and_target": [{"source": key[0], "target_definition": key[1], "rows": len(g)} for key, g in frame.groupby(["source_dataset", "target_definition"])],
            "split_counts": frame["split"].value_counts().to_dict(), "temporal_splits": self.split_report,
            "training_tasks": list(self.tasks), "missing_feature_values": frame[FEATURES].isna().sum().to_dict(),
            "auxiliary_rows": {name: sum(len(t) for t in tables) for name, tables in self.auxiliary.items()},
            "files": self.inventory,
            "notes": [
                "Duration definitions differ across sources. Evaluate each source/target_definition separately; pooled metrics alone can mislead.",
                "LaDe has no year: split ordering uses month/day only and no weekday/year features are derived.",
                "Dataco is reported shipping duration; it is not verified time to customer receipt.",
                "Pickup is retained in shipments but excluded from default model inputs.",
                "Routing weights, volumes, service times and matrix units remain raw because source units are unspecified.",
                "Training excludes outcomes, reviews, statuses, event GPS, actual dates, delay labels and identifiers.",
                "Train labels must be observed strictly before each source's held-out test period. Missing dates and overlapping labels are excluded from X/y.",
            ],
        }
        schema = {"target": TARGET, "target_unit": "hours", "numeric_features": NUMERIC_FEATURES,
                  "categorical_features": CATEGORICAL_FEATURES, "metadata_and_outcomes_do_not_train": METADATA,
                  "definitions": {"order_purchase_to_customer_delivery": "Olist: customer receipt minus order purchase",
                                  "reported_shipping_duration": "DataCo: Days for shipping (real) multiplied by 24",
                                  "task_accept_to_delivery": "LaDe: delivery completion minus courier acceptance",
                                  "task_accept_to_pickup": "LaDe: pickup completion minus courier acceptance"}}
        for name, content in [("data_report.json", report), ("schema.json", schema)]:
            (self.clean_dir / name).write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        LOG.info("Saved %s shipments, %s train and %s test rows to %s", len(output), len(train), len(test), self.clean_dir)
        return output


def build_dataset(raw_dir: str | Path = DEFAULT_RAW, clean_dir: str | Path = DEFAULT_CLEAN, **kwargs: Any) -> pd.DataFrame:
    """Python entry point; returns the same table saved as shipments.parquet."""
    return DatasetBuilder(Path(raw_dir), Path(clean_dir), **kwargs).build()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--clean-dir", type=Path, default=DEFAULT_CLEAN)
    parser.add_argument("--config", type=Path, help="JSON mappings for additional dataset layouts")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--tasks", default="delivery,shipping", help="Tasks included in X/y; pickup is excluded by default")
    parser.add_argument("--no-csv", action="store_true", help="Skip the large merged CSV; still write Parquet and model files")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    config = json.loads(args.config.read_text(encoding="utf-8")) if args.config else None
    build_dataset(args.raw_dir, args.clean_dir, config=config, test_size=args.test_size,
                  tasks=tuple(t.strip() for t in args.tasks.split(",") if t.strip()), write_csv=not args.no_csv)


if __name__ == "__main__":
    main()
