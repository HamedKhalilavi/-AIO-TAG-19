# LOGIWISE

## Project summary

LOGIWISE estimates the time from order placement to customer receipt. The project addresses iWISE Challenge 16, Shipping Intelligence, in the iTECH AI and Web Programming category.

An e-commerce operations team can enter order details, request an ETA, and review an empirical error band. With a promised duration, the same interface estimates late-delivery risk. The operations dashboard shows observed delay patterns and can run predictions for a CSV of orders. The judging dashboard shows one recorded test order alongside its model estimate. The dispatch planner compares carrier handoff times and supports single orders, batch exports, and 15 result languages.

## Data and evaluation

Olist published the anonymized commercial orders used in this project. The full source release yields 96,470 completed orders from September 2016 through August 2018. The project measures time from purchase to recorded customer receipt and defines a late delivery as receipt after the promised calendar date. Its processing joins order, item, product, seller, customer, and ZIP-code tables. The included raw files retain their original bytes. The prepared files contain transformed and filtered Olist data and are distributed for noncommercial use under the dataset's CC BY-NC-SA 4.0 terms. [Olist dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)

Temporal validation selected Hist Gradient Boosting from Ridge, Hist Gradient Boosting, LightGBM, and XGBoost against a historical median baseline. On 19,288 held-out orders, the selected model recorded an MAE of 79.52 hours, an RMSE of 120.01 hours, and an R² of 0.280. The median baseline MAE was 117.28 hours. The selected model's MAE was about 32% lower. A separate Hist Gradient Boosting classifier estimated delay risk and achieved 0.694 ROC AUC and a 0.0335 Brier score after sigmoid calibration on temporal validation.

The test period represents completed Olist orders in historical Brazilian e-commerce. Carrier identity, service tiers, traffic, and weather were unavailable. The what-if tool changes model inputs to show changes in the estimates. Historical coverage and error describe this evaluation and provide evidence for judging the model's limitations.

The dispatch planner uses 95,021 verified single-seller orders with recorded carrier handoff and customer receipt. It estimates transit from handoff to receipt, grouped by seller state, customer state, weekday and handoff hour. Only shipments with receipt at or before the planning timestamp contribute to a slot. The displayed count is the number of prior shipments in the chosen slot. Historical replay uses payment approval to set the earliest planning time. The planner estimates an arrival for each candidate and has no observed outcome for a dispatch time that was never used.

## Implementation and verification

Python prepares the data, trains the scikit-learn models, and serves the prediction and reporting API through FastAPI and Uvicorn. Pandas and PyArrow handle tabular data and Parquet files. HTML, CSS, and JavaScript render both dashboards. The project compares candidate regressors and keeps the selected regression model and the separate classifier in a versioned local run.

The archive includes the local demonstration and the source. When the server is running, execute `python verify_demo.py` to check the source, metrics, single and batch estimates, rejected outcome fields, what-if results, and exported predictions. No network service is required for the running demo. The operations heatmap uses a Natural Earth country outline. [Natural Earth map data](https://github.com/nvkelso/natural-earth-vector/blob/master/geojson/ne_110m_admin_0_countries.geojson)

## AI assistance and team declaration

OpenAI Codex assisted with auditing the data, adapting the preparation and evaluation workflow to the verified Olist release, implementing dashboard and setup changes, writing and running verification checks, and drafting the technical submission and presentation. A team-supplied update contributed the dispatch planning approach and localized status messages. Codex integrated them into the web dashboard and connected the planner to the verified Olist handoff records. The ETA and delay-risk tools call the local tabular models during inference.

The verification checks compare prepared outcomes with the raw order records, evaluate chronological holdout performance, and exercise both dashboard workflows. Generalization beyond the historical test period remains unverified.

The registered team should record its own contributions, any additional AI tools it used, the registration ID, and the team leader's contact details in the official form. The originality declaration and the accuracy of these team entries require the team's review. [iWISE submission requirements](https://iwise.org/categories/itech-category/ai-web-programming-challenge/)
