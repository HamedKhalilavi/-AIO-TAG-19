"""Verify a running LOGIWISE competition demo without additional packages."""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen


class DemoChecks(unittest.TestCase):
    base_url = "http://127.0.0.1:8000"

    @classmethod
    def request(cls, path, *, payload=None, data=None, headers=None, status=200):
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers = {"Content-Type": "application/json"}
        request = Request(cls.base_url + path, data=data, headers=headers or {})
        try:
            response = urlopen(request, timeout=30)
        except HTTPError as error:
            response = error
        with response:
            body = response.read().decode("utf-8-sig")
            if response.status != status:
                raise AssertionError(f"{path}: expected HTTP {status}, received {response.status}\n{body[:200]}")
            return body

    @classmethod
    def api(cls, path, *, payload=None, status=200):
        return json.loads(cls.request(path, payload=payload, status=status))

    @classmethod
    def setUpClass(cls):
        cls.catalog = cls.api("/api/catalog")
        cls.dashboard = cls.api("/api/dashboard")
        cls.example = cls.catalog["sources"][0]["example"]

    def test_application_pages_and_health(self):
        self.assertTrue(self.api("/api/health")["dataset_available"])
        self.assertIn("Shipping Intelligence", self.request("/"))
        self.assertIn("Held-out order", self.request("/judge"))

    def test_source_and_provenance(self):
        self.assertEqual([source["id"] for source in self.catalog["sources"]], ["olist"])
        self.assertEqual(self.catalog["total_delivery_rows"], 96_470)
        sources = self.api("/api/sources")
        self.assertEqual(sources["dataset"]["id"], "olist")
        self.assertEqual(sources["prepared"]["rows"], self.catalog["total_delivery_rows"])
        self.api("/api/dashboard?source=dataco", status=400)

    def test_model_evaluation_and_baseline(self):
        self.assertTrue(self.catalog["ready"])
        report = self.api("/api/export/report")["sources"]["olist"]
        self.assertEqual(report["test_rows"], 19_288)
        self.assertLess(report["metrics"]["MAE"], report["baseline_metrics"]["MAE"])
        self.assertEqual(report["metrics"], self.dashboard["performance"]["metrics"])

    def test_single_order_estimate(self):
        forecast = self.api("/api/predict", payload={"features": self.example})
        self.assertTrue(forecast["eta"])
        self.assertGreater(forecast["duration_hours"], 0)
        self.assertLessEqual(forecast["lower_hours"], forecast["duration_hours"])
        self.assertGreaterEqual(forecast["upper_hours"], forecast["duration_hours"])
        self.assertGreaterEqual(forecast["delay_risk"], 0)
        self.assertLessEqual(forecast["delay_risk"], 1)

    def test_missing_promise_keeps_eta_available(self):
        features = {key: value for key, value in self.example.items() if key != "scheduled_duration_hours"}
        forecast = self.api("/api/predict", payload={"features": features})
        self.assertGreater(forecast["duration_hours"], 0)
        self.assertIsNone(forecast["delay_risk"])
        self.assertIsNone(forecast["predicted_delay_hours"])

    def test_scenario_difference(self):
        changed_count = int(self.example["item_count"]) + 1
        comparison = self.api("/api/scenarios", payload={
            "features": self.example, "scenarios": [{"changes": {"item_count": changed_count}}],
        })
        alternative = comparison["scenarios"][0]
        self.assertEqual(alternative["changes"]["item_count"], changed_count)
        self.assertAlmostEqual(alternative["difference_hours"],
                               alternative["duration_hours"] - comparison["baseline"]["duration_hours"])

    def test_invalid_inputs_and_outcomes_are_rejected(self):
        for field in ("duration_hours", "order_delivered_customer_date", "order_approved_at"):
            with self.subTest(field=field):
                result = self.api("/api/predict", payload={"features": {**self.example, field: 1}}, status=400)
                self.assertIn("Outcome columns", result["detail"])
        self.api("/api/predict", payload={"features": {**self.example, "distance_km": -1}}, status=400)
        self.api("/api/scenarios", payload={"features": self.example, "scenarios": [{"changes": "wrong"}]}, status=400)

    def test_csv_template_and_batch_estimates(self):
        headings, *rows = list(csv.reader(io.StringIO(self.request("/api/template"))))
        self.assertFalse(rows)
        self.assertIn("order_time", headings)
        self.assertNotIn("duration_hours", headings)
        sample = io.StringIO()
        fields = ["order_time", "origin_city", "destination_city", "scheduled_duration_hours"]
        writer = csv.DictWriter(sample, fieldnames=fields)
        writer.writeheader()
        order = {field: self.example[field] for field in fields}
        writer.writerow(order)
        writer.writerow({**order, "scheduled_duration_hours": ""})
        boundary = "demo-check-boundary"
        body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="orders.csv"\r\n'
            f"Content-Type: text/csv\r\n\r\n{sample.getvalue()}\r\n--{boundary}--\r\n"
        )
        response = self.request("/api/predict/batch", data=body.encode("utf-8"),
                                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with_promise, without_promise = list(csv.DictReader(io.StringIO(response)))
        self.assertGreater(float(with_promise["predicted_duration_hours"]), 0)
        self.assertGreater(float(without_promise["predicted_duration_hours"]), 0)
        self.assertTrue(with_promise["delay_risk_probability"])
        self.assertEqual(without_promise["delay_risk_probability"], "")

    def test_held_out_predictions_export(self):
        example = self.dashboard["holdout_example"]
        predictions = list(csv.DictReader(io.StringIO(self.request("/api/export/predictions"))))
        self.assertEqual(len(predictions), self.dashboard["performance"]["test_rows"])
        case = next(row for row in predictions if row["order_id"] == example["order_id"])
        self.assertAlmostEqual(float(case["duration_hours"]), example["actual_hours"])
        self.assertAlmostEqual(float(case["predicted_hours"]), example["predicted_hours"])
        self.assertTrue(math.isfinite(example["absolute_error_hours"]))

    def test_delay_analytics_are_populated(self):
        self.assertGreater(self.dashboard["late_rate"], 0)
        self.assertGreater(len(self.dashboard["destination_states"]), 1)
        details = self.api("/api/intelligence")
        self.assertTrue(details["heatmap"]["available"])
        self.assertTrue(details["residuals"]["points"])
        self.assertIsNotNone(details["risk_metrics"]["roc_auc"])

    def test_dispatch_uses_verified_olist_history(self):
        catalog = self.api("/api/dispatch")
        self.assertIn("Dispatch planner", self.request("/dispatch"))
        self.assertEqual(catalog["dataset"]["id"], "olist")
        self.assertEqual(catalog["history_rows"], 95_021)
        self.assertEqual(len(catalog["languages"]), 15)
        example = catalog["example"]
        result = self.api("/api/dispatch/recommend", payload={
            "order": example["order"], "as_of": example["as_of"], "language": "fa",
        })["results"][0]
        self.assertEqual(result["status"], "recommended")
        self.assertEqual(result["message"], "زمان پیشنهادی ارسال")
        self.assertGreaterEqual(result["recommended_dispatch_at"], example["as_of"])
        self.assertLess(result["recommended_dispatch_at"], result["estimated_delivery_at"])
        self.assertGreaterEqual(result["historical_samples"], 3)
        self.assertGreater(example["recorded_receipt_at"], example["recorded_handoff_at"])

    def test_dispatch_excludes_outcomes_after_planning_time(self):
        catalog = self.api("/api/dispatch")
        body = {"order": catalog["example"]["order"], "as_of": catalog["first_recorded_handoff"]}
        result = self.api("/api/dispatch/recommend", payload=body)["results"][0]
        self.assertEqual(result["status"], "insufficient_history")
        self.assertNotIn("recommended_dispatch_at", result)
        self.api("/api/dispatch/recommend", payload={**body, "min_samples": 1}, status=422)
        self.api("/api/dispatch/recommend", payload={**body, "as_of": body["as_of"] + "Z"}, status=400)

    def test_dispatch_batch_uses_real_pending_order_and_exports_csv(self):
        template = self.request("/api/dispatch/template")
        self.assertEqual(template.splitlines(), ["order_id,origin,destination,ready_at"])
        order_csv = self.request("/api/dispatch/example.csv")
        row, = list(csv.DictReader(io.StringIO(order_csv)))
        example = self.api("/api/dispatch")["example"]
        self.assertEqual(row, example["order"])

        boundary = "dispatch-verification"
        body = (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"as_of\"\r\n\r\n{example['as_of']}\r\n"
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"orders.csv\"\r\n"
            f"Content-Type: text/csv\r\n\r\n{order_csv}\r\n--{boundary}--\r\n"
        )
        output = self.request("/api/dispatch/batch", data=body.encode("utf-8"),
                              headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        recommendation, = list(csv.DictReader(io.StringIO(output)))
        self.assertEqual(recommendation["order_id"], row["order_id"])
        self.assertEqual(recommendation["status"], "recommended")
        self.assertGreaterEqual(int(recommendation["historical_samples"]), 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DemoChecks.base_url)
    args = parser.parse_args()
    DemoChecks.base_url = args.url.rstrip("/")
    unittest.main(argv=[__file__], verbosity=2)
