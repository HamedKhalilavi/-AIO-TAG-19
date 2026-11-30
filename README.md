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

## Run the application

Requires Python 3.10 or newer. You can run the application directly using the platform runner scripts:

- **Windows:** Double-click `RUN_ON_WINDOWS.bat`
- **Linux / macOS:** Run `./RUN_ON_MAC_LINUX.sh`

Or launch manually via command line:

```powershell
python -m pip install -r requirements.txt
python main.py prepare
python main.py train
python main.py
```

Two complementary interfaces are available:
- **Operations Dashboard:** [http://127.0.0.1:8000](http://127.0.0.1:8000) (full analytics, error distributions, geographic heatmap, carrier benchmarking, batch predictions)
- **Competition Presentation View:** [http://127.0.0.1:8000/judge](http://127.0.0.1:8000/judge) (executive overview, live ETA inference, delay probability, what-if decision lab, and model scorecard)

The data preparation step reads `DATA/RAW` and writes `DATA/Cleaned`. Skip preparation or training when their current outputs already exist. Models and datasets stay local and are ignored by Git. Training uses at most 100,000 records per source by default; `python main.py train --max-rows 0` fits all eligible training records.

## Implemented capabilities

- **ETA:** estimated duration and completion date for a new order, plus CSV batch prediction for up to 5,000 orders.
- **Delay risk:** a separate gradient-boosting classifier, calibrated on temporal validation with a frozen base estimator. Reports held-out ROC AUC and Brier score. Available for Olist and DataCo, where a promise and lateness label exist.
- **Prediction uncertainty:** a symmetric empirical band based on the 90th percentile of temporal-validation absolute errors, with measured test-period coverage. This is not a guaranteed confidence level for an individual new order.
- **Carrier performance:** import a UTF-8 CSV with `source_dataset,order_id,carrier_name`. Real matched companies receive observed order counts, mean duration, late share, and test MAE where matched test orders exist. Names are absent from the original datasets; the dashboard does not invent them. Imports are saved locally in `DATA/Enrichment` and are used for analytics, not as new model features.
- **Delay heatmap:** observed late share in 2° geographic bins with at least 20 orders. Olist contains both valid geographic coordinates and promised delivery times. Anonymous LaDe coordinates are never treated as latitude/longitude. The Brazil outline is from [Natural Earth](https://github.com/nvkelso/natural-earth-vector/blob/master/geojson/ne_110m_admin_0_countries.geojson).
- **What-if:** compare dispatch hour, route distance, shipment weight, order size, or promised duration when recorded by the selected source. These show model sensitivity, not causal intervention effects.
- **Shipping recommendations:** compare recorded DataCo shipping methods using the same order and each service's historical promised duration. Rank by estimated duration and display delay risk. Shipping cost is not available; the app does not claim cost optimization.
- **Error analysis:** actual-vs-predicted and residual scatter plots, mean signed error, 90th percentile absolute error, underestimation rate, largest errors, and full CSV export.

## Evaluation and data meaning

Each source has its own model: Olist measures order placement to customer receipt, LaDe measures courier acceptance to delivery, and DataCo supplies reported shipping duration rather than verified customer receipt. Pickup-only data is retained during preparation but excluded from delivery training.

Within each source, the latest historical period is held out for testing. A separate temporal validation period selects the regression model against a median baseline. Orders whose completion overlaps the next period are purged. Imputers and encoders are fitted on training data, never on the test period. Missing prediction inputs use saved training medians or typical values; approximate city coordinates may be derived from training records. More complete order inputs generally better match the evaluation conditions. LaDe has no year, so no invented year or weekday is used as a feature.

Weather, traffic, carrier identity, and shipping costs are absent from the supplied model inputs. The UI exposes unavailable analyses explicitly. The three supplied AWS repositories are recorded in `resources/external_sources.json` as software/example references; they are not labeled delivery datasets and were not inserted into model training.

## Additional commands

```powershell
python main.py evaluate
python main.py predict --source olist --input orders.csv --predictions predictions.csv
python main.py prepare --config DATA/RAW/dataset_config.example.json
```

Adjust the example mapping before using it for a new dataset. File mappings declare the source, target definition, column names, and duration unit. Unknown layouts are listed in `DATA/Cleaned/data_report.json` instead of silently being used with guessed targets.

The local API reference is at [/docs](http://127.0.0.1:8000/docs). Model runs are versioned under `models/runs`; an atomic `models/current.json` pointer selects the active run. The dashboard can retrain models in the background and continues serving the previous completed run until a new run succeeds. Batch order files are processed in memory and are not used to retrain models.

## Algorithms and Model Selection

The training pipeline uses temporal validation (held-out historical period) to compare candidate algorithms against a median baseline before selecting the champion regressor:

- **LightGBM (`lightgbm`):** Gradient-boosted decision trees optimizing L1 loss (MAE) directly, with high efficiency on tabular logistics features.
- **XGBoost (`xgboost`):** Regularized tree boosting with absolute error objective and L1/L2 leaf penalty terms.
- **Hist Gradient Boosting (`hist_gradient_boosting`):** Fast histogram-binned tree regressor with native handling for sparse/dense tabular inputs.
- **Random Forest (`random_forest`):** Averaging ensemble with variance reduction across deep tree estimators.
- **Ridge Regression (`ridge`):** L2-regularized linear baseline with scaled numeric features and frequency-filtered one-hot categorical encoding.

Candidate algorithms can be customized when training via CLI:
```bash
python main.py train --models lightgbm,xgboost,hist_gradient_boosting,ridge
```

## Competition-facing Presentation Dashboard

A presentation-focused dashboard backed by the same live API is accessible at `/judge` (`http://127.0.0.1:8000/judge`). The page reads prepared datasets, model evaluation, real-time ETA predictions, delay-risk probabilities, what-if sensitivity comparisons, and shipping-service benchmarks directly from the application API. If prepared data or a trained model is missing, the dashboard cleanly displays the status and explains the setup requirements without displaying mock or fabricated metrics.

