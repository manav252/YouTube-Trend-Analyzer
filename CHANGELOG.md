# Changelog

## 2026-12-17

- The Trending Videos KPI, the category chart and Top Channels count distinct videos instead of rows: a video has one row for each day it trends, so the KPI showed 9,680 for about 7,300 videos.

## 2026-12-12

- Days to trend is now counted from the upload date in Indian time, like publish hour and day; uploads between midnight and 5:30 am IST were getting an extra day. Random Forest ROC-AUC is now 0.860.
- Large numbers no longer show as "1000.0K" when rounding reaches the next unit, and the dashboard uses the shared `format_number` (which also handles billions).

## 2026-12-11

- Publish hour, day and weekday are now read in Indian time (Asia/Kolkata) instead of UTC, which put a 9 pm upload at 3 pm and early-morning uploads on the previous day. Random Forest ROC-AUC is now 0.862.

## 2026-12-09

- Fixed target leakage in the engagement model: likes, comments and their ratios (which define `high_engagement`) are no longer features, and the train/test split is done by `video_id`. Random Forest ROC-AUC went from a misleading 1.0 to 0.858 on unseen videos.
- Added `tag_count`, `publish_weekday` and `days_to_trend` features.
- Unknown category IDs are mapped without a pandas dtype warning.
- `format_number` supports billions and negative values.
- Replaced deprecated `use_container_width` in the dashboard.
- Added tests for cleaning, features, charts and number formatting; CI caches pip downloads.

## 2026-07-02

- Organized the repository into data, notebooks, src, reports, screenshots, docs, and tests.
- Added reusable data processing, feature engineering, modeling, visualization, and utility modules.
- Upgraded the Streamlit dashboard with engagement insights and ML model insights.
- Added Logistic Regression and Random Forest high-engagement classification.
- Added ROC-AUC, ROC curve, confusion matrix, and feature importance outputs.
- Added documentation, tests, screenshots, and CI workflow.
