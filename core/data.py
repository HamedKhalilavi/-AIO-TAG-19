"""Prepare the published Olist orders and split them by order date."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW = ROOT / "DATA" / "RAW"
DEFAULT_CLEAN = ROOT / "DATA" / "Cleaned"
TARGET = "duration_hours"
OLIST = {
    "id": "olist",
    "name": "Brazilian E-Commerce Public Dataset by Olist",
    "url": "https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce",
}
ORDERS_FILE = "olist_orders_dataset.csv"
OLIST_TARGET = "order_purchase_to_customer_delivery"
OLIST_FILE_HASHES = {
    ORDERS_FILE: "8df58ef3d2d7e9944010f7beecd9b75367f5588ec6e3c91cec19ae3345ef9ecf",
    "olist_customers_dataset.csv": "983a422239e1712ded753b3bf9ecf47dc73f144d306029dcfa99e70a226883d2",
    "olist_geolocation_dataset.csv": "b514f6fc991b9566aeba02aa5d67e2c3630f034b60a0e05aa0d082a3b66d88d6",
    "olist_order_items_dataset.csv": "0bc4d068c4fe38cbb01bd90e8746e3c613fe7b4baef75fab7b0e329701c3e279",
    "olist_products_dataset.csv": "3e6569628a17fbc75fd206ee357b59e20364b9afa90f5b6cd5b4d624c58aa9cc",
    "olist_sellers_dataset.csv": "1f643d2b950373b85735e7794b20986f528d7a000432e7c6f9bcbb44d0846a0e",
    "product_category_name_translation.csv": "a81f0d1f27b27e7293f761bc79e3ce8f348ee39c4b3ed3e49bde38f478586278",
}

# Only features known at the prediction instant may enter Xtrain/Xtest.
NUMERIC_FEATURES = [
    "order_month", "order_hour", "order_day_of_week", "order_is_weekend",
    "item_count", "product_count", "seller_count", "total_price", "total_freight",
    "total_weight_g", "max_volume_cm3", "distance_km", "scheduled_duration_hours",
    "origin_latitude", "origin_longitude", "destination_latitude",
    "destination_longitude",
]
CATEGORICAL_FEATURES = [
    "source_dataset", "task_type", "target_definition", "origin_city",
    "origin_state", "origin_country", "destination_city", "destination_state",
    "destination_country", "product_category", "coordinate_system",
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
    raise ValueError(f"Unsupported format: {path}")


def number(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(frame.get(column, pd.Series(np.nan, index=frame.index)), errors="coerce")


def dates(values: pd.Series) -> pd.Series:
    # UTC gives consistent arithmetic for aware timestamps. Naive source times
    # retain their wall-clock differences; no source timezone is invented.
    return pd.to_datetime(values, errors="coerce", format="mixed", utc=True).dt.tz_localize(None)


def calendar_features(frame: pd.DataFrame, times: pd.Series) -> None:
    frame["order_month"] = times.dt.month
    frame["order_hour"] = times.dt.hour
    frame["order_day_of_week"] = times.dt.day_of_week
    frame["order_is_weekend"] = times.dt.day_of_week.ge(5).where(times.notna()).astype(float)


def haversine(lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series) -> pd.Series:
    valid = lat1.between(-90, 90) & lat2.between(-90, 90) & lon1.between(-180, 180) & lon2.between(-180, 180)
    a1, o1, a2, o2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin((o2 - o1) / 2) ** 2
    return (6371.0088 * 2 * np.arcsin(np.sqrt(a.clip(0, 1)))).where(valid)


class DatasetBuilder:
    def __init__(self, raw_dir: Path, clean_dir: Path, *, test_size: float = 0.2,
                 write_csv: bool = True):
        self.raw_dir = Path(raw_dir).resolve()
        self.clean_dir = Path(clean_dir).resolve()
        if not self.raw_dir.is_dir():
            raise FileNotFoundError(f"Raw directory does not exist: {self.raw_dir}")
        if self.clean_dir == self.raw_dir or self.raw_dir in self.clean_dir.parents:
            raise ValueError("Output directory must be outside the raw directory.")
        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1.")
        self.test_size, self.write_csv = test_size, write_csv
        self.rejected: list[pd.DataFrame] = []
        self.inventory: dict[str, dict] = {}
        self.split_report: list[dict] = []

    def relative(self, path: Path) -> str:
        return path.relative_to(self.raw_dir).as_posix()

    def note(self, path: Path, status: str, reason: str = "", **counts: Any) -> None:
        self.inventory[self.relative(path)] = {"status": status, "reason": reason, **counts}

    def finalize_orders(self, frame: pd.DataFrame, path: Path, checksum: str) -> pd.DataFrame:
        frame["source_dataset"], frame["task_type"] = OLIST["id"], "delivery"
        frame["target_definition"], frame["source_file"] = OLIST_TARGET, self.relative(path)
        frame["timestamp_year_known"] = True
        frame["order_id"] = frame["order_id"].astype("string").str.strip()
        city = frame.get("destination_city", pd.Series("", index=frame.index)).fillna("").astype("string")
        # Length-prefixed components prevent ambiguous keys when an ID contains ':'
        parts = [frame["source_dataset"], frame["target_definition"], city, frame["order_id"]]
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
        self.note(path, "processed", source=OLIST["id"], input_orders=len(frame),
                  invalid_orders=int(invalid.sum()), sha256=checksum)
        return frame.loc[~invalid].copy()

    @staticmethod
    def verified_hash(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
        checksum = digest.hexdigest()
        if checksum != OLIST_FILE_HASHES[path.name]:
            raise ValueError(f"{path.name} differs from the verified Olist release. Extract a fresh copy from {OLIST['url']}.")
        return checksum

    def reject_orders(self, frame: pd.DataFrame, path: Path, mask: pd.Series, reason: str) -> None:
        bad = frame.loc[mask, ["order_id"]].copy()
        bad["source_file"], bad["reason"] = self.relative(path), reason
        self.rejected.append(bad)

    def olist(self, path: Path) -> pd.DataFrame:
        checksum = self.verified_hash(path)
        orders = read_table(path)
        base = orders[["order_id"]].copy()
        start = dates(orders["order_purchase_timestamp"])
        end = dates(orders["order_delivered_customer_date"])
        base["started_at"], base["completed_at"] = start.astype("string"), end.astype("string")
        base[TARGET] = (end - start).dt.total_seconds() / 3600
        base["_start"], base["_end"] = start, end
        calendar_features(base, start)
        delivered = orders["order_status"].eq("delivered")
        self.reject_orders(base, path, ~delivered, "not_delivered")
        base = base.loc[delivered].copy()

        def related(filename: str) -> pd.DataFrame | None:
            sibling = path.parent / filename
            if not sibling.exists():
                return None
            self.note(sibling, "joined", "Aggregated or joined to Olist orders", sha256=self.verified_hash(sibling))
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

        promise_day = dates(orders["order_estimated_delivery_date"]).dt.normalize()
        deadline = (promise_day + pd.Timedelta(days=1)).where(promise_day.ge(start.dt.normalize()))
        base["scheduled_duration_hours"] = (deadline - start).dt.total_seconds() / 3600
        base["delay_hours"] = (end - deadline).dt.total_seconds() / 3600
        base["is_late"] = end.ge(deadline).where(end.notna() & deadline.notna()).astype(float)
        base["origin_country"] = base["destination_country"] = "Brazil"
        base["coordinate_system"] = "wgs84"
        return self.finalize_orders(base, path, checksum)

    def discover_orders(self) -> Path:
        paths = sorted(path for path in self.raw_dir.rglob(ORDERS_FILE) if path.is_file())
        if not paths:
            raise FileNotFoundError(f"Extract the official Olist CSVs under {self.raw_dir}.")
        if len(paths) > 1:
            raise ValueError("Multiple Olist releases found. Use --raw-dir to select the official release folder.")
        return paths[0]

    def split(self, frame: pd.DataFrame) -> pd.DataFrame:
        frame = frame.sort_values(["_start", "shipment_id"], kind="stable").copy()
        times = frame["_start"].drop_duplicates()
        if len(times) < 2:
            raise ValueError("Need at least two distinct Olist order times for the temporal split.")
        cut = min(len(times) - 1, max(1, int(len(times) * (1 - self.test_size))))
        boundary = times.iloc[cut]
        test = frame["_start"].ge(boundary)
        train = frame["_start"].lt(boundary) & frame["_end"].lt(boundary)
        frame["split"] = "purged_overlap"
        frame.loc[train, "split"] = "train"
        frame.loc[test, "split"] = "test"
        self.split_report.append({"source": [OLIST["id"], OLIST_TARGET],
                                  "test_starts_at": str(boundary), "timestamp_year_known": True,
                                  "train": int(train.sum()), "test": int(test.sum()),
                                  "purged_overlap": int((~train & ~test).sum()), "missing_timestamp": 0})
        return frame

    def build(self) -> pd.DataFrame:
        orders_path = self.discover_orders()
        LOG.info("Reading published Olist orders from %s", self.relative(orders_path))
        frame = self.olist(orders_path)
        if frame.empty:
            raise ValueError("The Olist orders file contains no valid completed deliveries.")
        # Repeated exports of the same shipment must never reach both splits.
        conflict = frame.groupby("shipment_id")[TARGET].agg(["min", "max"])
        conflict_ids = conflict.index[~np.isclose(conflict["min"], conflict["max"], atol=1e-6, rtol=1e-6)]
        conflicts = frame["shipment_id"].isin(conflict_ids)
        self.reject_orders(frame, orders_path, conflicts, "conflicting_duplicate_duration")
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
        rejected = pd.concat(self.rejected, ignore_index=True) if self.rejected else pd.DataFrame(columns=["order_id", "source_file", "reason"])
        rejected.to_csv(self.clean_dir / "rejected_rows.csv", index=False, encoding="utf-8-sig")
        report = {
            "dataset": {**OLIST, "first_order_date": frame["_start"].min().date().isoformat(),
                        "last_order_date": frame["_start"].max().date().isoformat()},
            "target": TARGET, "target_unit": "hours", "rows": len(frame), "duplicate_rows_removed": duplicates,
            "conflicting_duplicate_ids_rejected": len(conflict_ids), "rejected_rows": len(rejected),
            "rows_by_source_and_target": [{"source": OLIST["id"], "target_definition": OLIST_TARGET, "rows": len(frame)}],
            "split_counts": frame["split"].value_counts().to_dict(), "temporal_splits": self.split_report,
            "training_tasks": ["delivery"], "missing_feature_values": frame[FEATURES].isna().sum().to_dict(),
            "files": self.inventory,
            "notes": [
                "Duration is the elapsed time between Olist purchase and recorded customer receipt.",
                "An order is late if it arrives after the promised calendar date.",
                "Distance is straight-line distance between ZIP-code locations.",
                "Training excludes outcomes, reviews, statuses, actual dates, delay labels and identifiers.",
                "Train labels must be observed before the held-out test period.",
            ],
        }
        schema = {"target": TARGET, "target_unit": "hours", "numeric_features": NUMERIC_FEATURES,
                  "categorical_features": CATEGORICAL_FEATURES, "metadata_and_outcomes_do_not_train": METADATA,
                  "definitions": {OLIST_TARGET: "Olist: customer receipt minus order purchase"}}
        for name, content in [("data_report.json", report), ("schema.json", schema)]:
            (self.clean_dir / name).write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        temporary = self.clean_dir / "shipments.tmp"
        output.to_parquet(temporary, index=False)
        temporary.replace(self.clean_dir / "shipments.parquet")
        LOG.info("Saved %s shipments, %s train and %s test rows to %s", len(output), len(train), len(test), self.clean_dir)
        return output


def read_prepared_orders(data_dir: Path, *, columns: list[str] | None = None) -> pd.DataFrame:
    identity = ["source_dataset", "task_type", "target_definition", "source_file"]
    path = data_dir / "shipments.parquet"
    if not path.is_file():
        raise FileNotFoundError("Prepared Olist orders are missing. Run python main.py prepare.")
    selected = list(dict.fromkeys([*columns, *identity])) if columns is not None else None
    frame = pd.read_parquet(path, columns=selected)
    if (frame.empty or not frame["source_dataset"].eq(OLIST["id"]).fillna(False).all()
            or not frame["task_type"].eq("delivery").fillna(False).all()
            or not frame["target_definition"].eq(OLIST_TARGET).fillna(False).all()
            or not frame["source_file"].str.split("/").str[-1].eq(ORDERS_FILE).fillna(False).all()):
        raise FileNotFoundError("Prepared data does not belong to the Olist competition dataset. Run python main.py prepare.")
    return frame if columns is None else frame[columns]


def build_dataset(raw_dir: str | Path = DEFAULT_RAW, clean_dir: str | Path = DEFAULT_CLEAN, **kwargs: Any) -> pd.DataFrame:
    """Python entry point; returns the same table saved as shipments.parquet."""
    return DatasetBuilder(Path(raw_dir), Path(clean_dir), **kwargs).build()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--clean-dir", type=Path, default=DEFAULT_CLEAN)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--no-csv", action="store_true", help="Skip the large merged CSV; still write Parquet and model files")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    build_dataset(args.raw_dir, args.clean_dir, test_size=args.test_size, write_csv=not args.no_csv)


if __name__ == "__main__":
    main()
