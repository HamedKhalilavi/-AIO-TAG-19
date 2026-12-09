Shipping Intelligence — Intelligent Delivery Time Prediction

Category : Data Science | Machine Learning | Regression | Logistics Analytics | Predictive Modeling

Challenge Description

In this challenge, participants must develop an intelligent system for predicting delivery times for logistics orders.

Delivery time depends on multiple factors, including origin, destination, route, transportation method, order time, shipment characteristics, and operational conditions. Traffic, weather, and unexpected delays may also affect delivery time when relevant data is available.

The goal is to learn patterns from historical shipping data and predict the delivery time of previously unseen orders.

Problem & Project Description

Develop a predictive system that processes historical order data and estimates the delivery time for each new order.

The system should produce:

• Predicted Delivery Time: Estimated delivery duration in an appropriate unit, such as hours or days.
• Key Factors: Identification of important features associated with delivery duration.
• Delay Analysis: Insights into factors associated with longer delivery times, when supported by the available data.
 
Project Objective

Develop a system that addresses the core problem of Challenge 16: Shipping Intelligence — Intelligent Delivery Time Prediction. The system should learn from historical logistics data to predict delivery times for new orders and identify meaningful patterns that can support more efficient shipping operations.

Expected Output

A functional Shipping Delivery Time Prediction System with the following predictive pipeline:

Order Data → Data Analysis → Feature Engineering → Machine Learning → Delivery Time Prediction

The system should demonstrate the following capabilities:

• Analyze historical order and delivery data.
• Extract relevant features from order details, routes, transportation methods, and operational conditions.
• Train a regression model to estimate delivery duration.
• Predict delivery times for previously unseen orders.
• Identify important factors associated with delivery duration and potential delays.
• Evaluate prediction accuracy using appropriate regression metrics.
Expected Results / Competition Expectations

The solution should demonstrate accurate and reliable delivery time predictions on unseen orders. Evaluation should use appropriate regression metrics, such as Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), or the coefficient of determination (R²).

The solution should also provide meaningful insights into factors associated with delivery delays, while avoiding unsupported conclusions about causation. Training and evaluation should be designed to prevent information from actual future delivery outcomes from leaking into the model’s input features.

---

## Competition dataset

The project uses the Brazilian E-Commerce Public Dataset by Olist. The publisher describes the release as anonymized commercial orders placed in Brazil from 2016 to 2018 and distributes it under CC BY-NC-SA 4.0. [Official Olist release](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

The full release produces 96,470 completed orders with valid purchase and customer receipt timestamps. Delivery duration is the elapsed time between those two events. An order is late if it arrives after the promised calendar date. Geographic distance is calculated between ZIP-code locations.

Preparation checks the SHA-256 of every source table used. The prepared data report includes file hashes, the order date range, and temporal split counts. [Data provenance](http://127.0.0.1:8000/api/sources)

## Run the application

Use Python 3.10 or later. For a source checkout, extract the original Olist CSVs together into `DATA/RAW/Olist`. The competition archive already includes the CSVs used in the project, prepared data, and the selected model.

On Windows, run `RUN_ON_WINDOWS.bat`. On Linux or macOS, run `bash RUN_ON_MAC_LINUX.sh`. The launcher installs dependencies when needed, prepares data and trains the model when outputs are missing, then opens the judging dashboard. The initial dependency installation requires internet access. With dependencies installed, the demo runs locally without internet.

Open the [competition dashboard](http://127.0.0.1:8000/judge) for the scorecard and ETA demonstration, or the [operations dashboard](http://127.0.0.1:8000) for state-level analytics, a delay heatmap, and batch predictions.

If you already installed the dependencies in your own Python environment, use `python main.py demo --open`. If another service is using port 8000, add `--port 8001` and use the same port for the verification script.

## Dispatch planner

The [dispatch planner](http://127.0.0.1:8000/dispatch) compares carrier handoff times on a route between Brazilian states. On Windows, `Run Dashboard.cmd` opens the planner. When using an existing Python environment, run `python main.py gui`.

The planner uses 95,021 completed, single-seller Olist orders with recorded carrier handoff and customer receipt timestamps. It reads the original orders, customers, items and sellers files and verifies each file's SHA-256. The seller and customer states define the route. The estimate measures transit from carrier handoff to customer receipt, separately from the main model's purchase-to-receipt estimate.

For each candidate time, the planner estimates transit using the median from the same route, weekday and handoff hour. Only shipments already received by the planning time count. The search starts at the later of order readiness and the planning time, checks subsequent hourly boundaries, and returns the candidate with earliest estimated arrival. The initial settings are seven days and at least three prior shipments per slot. If no slot qualifies, the result is marked as insufficient history.

**Load historical order** replays a real Olist order. The replay uses payment approval as its earliest planning time because warehouse readiness is unavailable. It displays actual handoff and receipt alongside the planning estimate. The date and time fields keep the source's recorded wall-clock values. Planning dates beyond the last recorded receipt are flagged.

For batch planning, download the blank CSV template or the historical replay order. Supply `order_id,origin,destination,ready_at` with Brazilian state codes and times in ISO 8601 without a UTC offset. Upload only pending-order details. Result and export messages support the team's 15 languages.

```powershell
python main.py recommend --orders orders.csv --as-of 2018-01-02T16:30:27 --out recommendations.csv --lang fa
```

The CLI also supports `--horizon-days`, `--min-samples`, and `--translations`. Custom UTF-8 JSON catalogs map language codes to messages for `recommended`, `insufficient_history`, and `invalid_order`.

## Model and evaluation

- The final historical period contains 19,288 test orders. A separate temporal validation period selects the lowest-MAE candidate against a median baseline. Orders completed after a split begins are excluded from the preceding training partition.
- Regression estimates order-to-receipt duration. Candidate models include Ridge, Hist Gradient Boosting, LightGBM, XGBoost, and optional Random Forest.
- A separate delay-risk classifier is trained and calibrated before testing. The evaluation reports ROC AUC, Brier score, and the historical coverage of the empirical error band.
- Predictions use order-time information. Missing inputs use training statistics, and city-based estimates use geographic information from training orders. Historical analytics display recorded deliveries. The what-if panel evaluates user-entered changes through the trained model.
- Olist supplies order freight charges and destination geography. Carrier identity, service tiers, weather, and traffic are unavailable.
- The batch CSV template contains headers. Fill it with order details to estimate up to 5,000 orders. Uploads are processed in memory.
- Order-level late-delivery risk is available when the request includes a promised duration.

```powershell
python main.py evaluate
python main.py predict --input orders.csv --predictions predictions.csv
python main.py train --models lightgbm,xgboost,hist_gradient_boosting,ridge
python verify_demo.py
```

Successful training runs are stored under `models/runs`. The `models/current.json` pointer selects the active run. [Local API reference](http://127.0.0.1:8000/docs), [Brazil map source](https://github.com/nvkelso/natural-earth-vector/blob/master/geojson/ne_110m_admin_0_countries.geojson)

The [submission brief](competition/SUBMISSION.md) contains the project summary, sources, AI assistance, and details the team needs to confirm for the official form. The [presentation PDF](competition/LOGIWISE-iWISE-Presentation.pdf) can also serve as a backup to the live demonstration.

![Operations dashboard backed by the Olist dataset](Shipping%20Intelligence%20Dashboard.png)

