"""Recommend handoff times from verified Olist carrier and receipt records."""
from __future__ import annotations

import argparse
import csv
import io
import json
from datetime import datetime, timedelta
from functools import cached_property
from pathlib import Path

import pandas as pd

from core.data import DEFAULT_RAW, OLIST, dates, find_olist_orders, read_table, verified_olist_hash
from core.dispatch_messages import LANGUAGES, MESSAGES

ORDER_COLUMNS = ("order_id", "origin", "destination", "ready_at")
RESULT_COLUMNS = (*ORDER_COLUMNS, "recommended_dispatch_at", "estimated_delivery_at",
                  "estimated_transit_hours", "historical_samples", "status", "message")
ONE_HOUR = timedelta(hours=1)
MAX_ORDERS = 5000
MAX_CSV_BYTES = 5 * 1024 * 1024


def load_dispatch_history(raw_dir: Path) -> pd.DataFrame:
    orders_path = find_olist_orders(raw_dir)

    def read(path: Path, columns: list[str]) -> pd.DataFrame:
        verified_olist_hash(path)
        return read_table(path, usecols=columns)

    orders = read(orders_path, [
        "order_id", "customer_id", "order_status", "order_purchase_timestamp", "order_approved_at",
        "order_delivered_carrier_date", "order_delivered_customer_date",
    ])
    customers = read(orders_path.with_name("olist_customers_dataset.csv"), ["customer_id", "customer_state"])
    items = read(orders_path.with_name("olist_order_items_dataset.csv"), ["order_id", "seller_id"])
    sellers = read(orders_path.with_name("olist_sellers_dataset.csv"), ["seller_id", "seller_state"])

    # One seller gives the order an unambiguous origin state.
    single_seller = items.drop_duplicates().drop_duplicates("order_id", keep=False)
    origins = single_seller.merge(sellers, on="seller_id", validate="many_to_one").set_index("order_id")
    destinations = customers.set_index("customer_id")["customer_state"]
    purchase = dates(orders["order_purchase_timestamp"])
    handed_off = dates(orders["order_delivered_carrier_date"])
    received = dates(orders["order_delivered_customer_date"])
    approved = dates(orders["order_approved_at"])
    valid = orders["order_status"].eq("delivered") & handed_off.ge(purchase) & received.gt(handed_off)
    history = pd.DataFrame({
        "order_id": orders["order_id"],
        "origin": orders["order_id"].map(origins["seller_state"]),
        "destination": orders["customer_id"].map(destinations),
        "approved_at": approved.where(approved.ge(purchase) & approved.le(handed_off)),
        "dispatched_at": handed_off,
        "delivered_at": received,
        "transit": received - handed_off,
        "weekday": handed_off.dt.dayofweek,
        "hour": handed_off.dt.hour,
    })
    return history.loc[valid].dropna(subset=["origin", "destination"]).reset_index(drop=True)


def local_time(value: str) -> datetime:
    try:
        if "T" in value or " " in value:
            parsed = datetime.fromisoformat(value)
            if parsed.tzinfo is None:
                return parsed
    except ValueError:
        pass
    raise ValueError("Enter a local date and time in ISO 8601 format without a UTC offset.")


def dispatch_profiles(history: pd.DataFrame, as_of: datetime, min_samples: int) -> dict:
    observed = history.loc[history["delivered_at"].le(as_of)]
    slots = observed.groupby(["origin", "destination", "weekday", "hour"])["transit"].agg(["median", "size"])
    return {(origin, destination, weekday, hour): (duration.to_pytimedelta(), int(count))
            for (origin, destination, weekday, hour), (duration, count) in
            slots.loc[slots["size"].ge(min_samples)].iterrows()}


def best_dispatch(origin: str, destination: str, earliest: datetime, horizon_days: int, profiles: dict):
    end = earliest + timedelta(days=horizon_days)
    best = None
    candidate = earliest
    while candidate < end:
        profile = profiles.get((origin, destination, candidate.weekday(), candidate.hour))
        if profile is not None:
            duration, count = profile
            option = (candidate + duration, candidate, count)
            if best is None or option < best:
                best = option
        candidate = candidate.replace(minute=0, second=0, microsecond=0) + ONE_HOUR
    return best


class DispatchPlanner:
    def __init__(self, raw_dir: Path):
        self.raw_dir = raw_dir

    @cached_property
    def history(self) -> pd.DataFrame:
        return load_dispatch_history(self.raw_dir)

    @cached_property
    def catalog(self) -> dict:
        history = self.history
        origins = sorted(history["origin"].unique().tolist())
        destinations = sorted(history["destination"].unique().tolist())
        return {
            "dataset": OLIST,
            "history_rows": len(history),
            "first_recorded_handoff": history["dispatched_at"].min().isoformat(),
            "last_recorded_receipt": history["delivered_at"].max().isoformat(),
            "origins": origins,
            "destinations": destinations,
            "languages": LANGUAGES,
            "messages": MESSAGES,
        }

    def example(self) -> dict:
        # Use the chronological midpoint for a common state pair, independent of predicted or actual duration.
        history = self.history
        route = history.loc[history["origin"].eq("SP") & history["destination"].eq("RJ")]
        eligible = route.dropna(subset=["approved_at"]).sort_values(["approved_at", "order_id"])
        order = eligible.iloc[len(eligible) // 2]
        approved = order["approved_at"].isoformat()
        return {
            "as_of": approved,
            "order": {"order_id": order["order_id"], "origin": order["origin"],
                      "destination": order["destination"], "ready_at": approved},
            "recorded_handoff_at": order["dispatched_at"].isoformat(),
            "recorded_receipt_at": order["delivered_at"].isoformat(),
        }

    def recommend(self, orders: list[dict], *, as_of: str, horizon_days: int = 7, min_samples: int = 3,
                  language: str = "en", translations: dict | None = None) -> dict:
        messages = {**MESSAGES, **(translations or {})}.get(language)
        if messages is None:
            raise ValueError("Choose a supported result language.")
        if not 1 <= len(orders) <= MAX_ORDERS:
            raise ValueError(f"Supply between 1 and {MAX_ORDERS:,} pending orders.")
        if not 1 <= horizon_days <= 31 or min_samples < 3:
            raise ValueError("Use a 1 to 31 day search and at least three completed shipments per slot.")
        planning_time = local_time(as_of)
        profiles = dispatch_profiles(self.history, planning_time, min_samples)
        states = set(self.catalog["origins"]) | set(self.catalog["destinations"])
        results = []
        for order in orders:
            row = {field: order[field].strip() for field in ORDER_COLUMNS}
            row.update(origin=row["origin"].upper(), destination=row["destination"].upper())
            try:
                if (not 1 <= len(row["order_id"]) <= 100
                        or row["origin"] not in states or row["destination"] not in states):
                    raise ValueError("Enter an order ID and valid Brazilian state codes.")
                earliest = max(planning_time, local_time(row["ready_at"]))
                best = best_dispatch(row["origin"], row["destination"], earliest, horizon_days, profiles)
            except (ValueError, OverflowError):
                status = "invalid_order"
            else:
                status = "insufficient_history"
                if best is not None:
                    arrival, dispatch, samples = best
                    row.update(recommended_dispatch_at=dispatch.isoformat(),
                               estimated_delivery_at=arrival.isoformat(),
                               estimated_transit_hours=round((arrival - dispatch) / ONE_HOUR, 4),
                               historical_samples=samples)
                    status = "recommended"
            results.append({**row, "status": status, "message": messages[status]})
        return {"source": OLIST["id"], "as_of": planning_time.isoformat(),
                "beyond_history": planning_time > self.history["delivered_at"].max(),
                "horizon_days": horizon_days, "min_samples": min_samples, "results": results}


def read_orders(content: str) -> list[dict]:
    reader = csv.DictReader(io.StringIO(content, newline=""), strict=True)
    orders = []
    try:
        if len(reader.fieldnames or ()) != len(ORDER_COLUMNS) or set(reader.fieldnames or ()) != set(ORDER_COLUMNS):
            raise ValueError(f"CSV headers must be: {', '.join(ORDER_COLUMNS)}")
        for number, row in enumerate(reader, start=2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Invalid field count in CSV row {number}.")
            orders.append(row)
            if len(orders) > MAX_ORDERS:
                raise ValueError(f"Supply at most {MAX_ORDERS:,} pending orders.")
    except csv.Error as error:
        raise ValueError(f"Invalid CSV: {error}") from error
    return orders


def recommendations_csv(results: list[dict]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=RESULT_COLUMNS)
    writer.writeheader()
    for row in results:
        writer.writerow({key: "'" + value if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r"))
                         else value for key, value in row.items()})
    return buffer.getvalue()


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="main.py recommend", description=__doc__)
    parser.add_argument("--orders", type=Path, required=True, help="Pending orders CSV")
    parser.add_argument("--as-of", required=True, help="Planning time in local ISO 8601 format")
    parser.add_argument("--out", type=Path, required=True, help="Recommendation output CSV")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW, help="Official Olist data directory")
    parser.add_argument("--lang", default="en", help="Result language code")
    parser.add_argument("--translations", type=Path, help="Additional UTF-8 JSON result messages")
    parser.add_argument("--horizon-days", type=int, default=7)
    parser.add_argument("--min-samples", type=int, default=3)
    args = parser.parse_args(argv)
    try:
        if args.out.resolve() == args.orders.resolve() or args.raw_dir.resolve() in args.out.resolve().parents:
            raise ValueError("Choose an output path outside the raw data folder and distinct from the input CSV.")
        translations = None
        if args.translations:
            translations = json.loads(args.translations.read_text(encoding="utf-8-sig"))
            expected = MESSAGES["en"].keys()
            if (not isinstance(translations, dict) or
                    any(not isinstance(values, dict) or values.keys() != expected
                        or not all(isinstance(value, str) and value.strip() for value in values.values())
                        for values in translations.values())):
                raise ValueError("Each language needs recommended, insufficient_history, and invalid_order messages.")
            if args.out.resolve() == args.translations.resolve():
                raise ValueError("Choose an output path distinct from the translations file.")
        with args.orders.open("rb") as stream:
            payload = stream.read(MAX_CSV_BYTES + 1)
        if len(payload) > MAX_CSV_BYTES:
            raise ValueError("Pending orders CSV must be at most 5 MB.")
        result = DispatchPlanner(args.raw_dir).recommend(
            read_orders(payload.decode("utf-8-sig")), as_of=args.as_of, horizon_days=args.horizon_days,
            min_samples=args.min_samples, language=args.lang, translations=translations,
        )
        args.out.write_text(recommendations_csv(result["results"]), encoding="utf-8-sig", newline="")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    if result["beyond_history"]:
        print("Planning date follows the historical Olist coverage period.")
    print(f"Saved {len(result['results']):,} dispatch results to {args.out}")
