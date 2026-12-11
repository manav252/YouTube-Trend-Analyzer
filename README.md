# YouTube Trending Video Analytics & Engagement Classification

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458)
![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243)
![Scikit--Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B)
![SQL](https://img.shields.io/badge/SQL-Analytics-4479A1)
![Power%20BI](https://img.shields.io/badge/Power%20BI-Ready-F2C811)
![License](https://img.shields.io/badge/License-MIT-green)

## Problem Statement

YouTube trending videos generate large amounts of engagement data, but raw metrics alone do not explain why some videos perform better than others. This project analyzes Indian YouTube trending videos to identify patterns across categories, publishing time, views, likes, comments, and engagement rates. It also includes a machine learning section that classifies whether an already-trending video has high engagement compared with the dataset median.

The goal is to turn a raw Kaggle-style dataset into a clean, interactive Data Science portfolio project suitable for Master's applications.

Important limitation: this dataset contains only videos that already became trending. The machine learning model does not predict whether a brand-new video will become trending. It is an engagement classification model for videos inside the trending dataset.

## Dataset Source

The project uses the India trending videos dataset from the public YouTube Trending Video Statistics dataset. The included files are:

- `data/INvideos_small.csv`: video-level trending data
- `data/IN_category_id.json`: category ID to category name mapping

## Tech Stack

- Python
- Pandas and NumPy
- Streamlit
- Plotly
- scikit-learn

## Project Workflow

1. Load YouTube trending video data and category metadata.
2. Clean missing values, duplicate rows, dates, and numeric columns.
3. Map `category_id` values to readable category names.
4. Engineer engagement and time-based features.
5. Build interactive Streamlit visualizations.
6. Train Logistic Regression and Random Forest models for high-engagement classification.
7. Compare model metrics and show feature importance.

## Data Cleaning

The project includes cleaning steps in `src/data_processing.py`:

- Handles missing text values such as descriptions.
- Converts `publish_time` into datetime format.
- Converts `trending_date` into a usable date.
- Maps `category_id` to category names using the JSON metadata.
- Removes duplicate rows.
- Converts numeric fields such as views, likes, dislikes, and comments.

## Feature Engineering

The app creates the following features:

- `title_length`: number of characters in the video title
- `publish_hour`: hour of day when the video was published, in Indian time (the raw `publish_time` is UTC)
- `publish_day` / `publish_weekday`: weekday when the video was published
- `tag_count`: number of tags on the video
- `days_to_trend`: days between upload and the trending date
- `engagement_rate`: `(likes + comment_count) / views`
- `like_ratio`: `likes / views`
- `comment_ratio`: `comment_count / views`
- `high_engagement`: target variable where engagement rate is above the median

## Key Insights

- Entertainment, news, and music categories tend to dominate trending counts.
- Views follow a long-tail pattern, where a small number of videos collect very large audiences.
- Likes and comments are strongly related to views, but engagement ratios help compare videos more fairly across different audience sizes.
- Publishing hour can be used as an additional behavioral feature, but engagement is usually driven more by category and audience response.
- Random Forest feature importance shows that view count, category, title length and tag count carry the most signal once likes and comments are excluded.

More details are available in [`reports/insights.md`](reports/insights.md).

## ML Approach

The machine learning section classifies `high_engagement`, where a video is labeled 1 when its engagement rate is above the median.

Because the target is computed from likes, comments and views, likes, comments and their ratios are not used as features: they would let the model recompute the label (an earlier version did, and scored a ROC-AUC of 1.0). The model uses view count plus video metadata: title length, tag count, publish hour and weekday, days to trend, category, and whether comments or ratings are disabled. The train/test split is done by `video_id`, so a video that trended on several days never appears in both sets.

This is still not a pre-upload trending predictor: views are only known after publication, and the dataset contains only videos that did trend.

Models used:

- Logistic Regression
- Random Forest Classifier

Metrics shown in the app:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Random Forest feature importance

## Repository Structure

```text
.
├── app.py
├── data/
│   ├── IN_category_id.json
│   └── INvideos_small.csv
├── docs/
│   ├── architecture.md
│   ├── findings.md
│   └── methodology.md
├── notebooks/
│   └── youtube_trend_analyser.py
├── reports/
│   ├── model_evaluation.md
│   ├── insights.md
│   ├── powerbi_dashboard_plan.md
│   ├── powerbi_dax_measures.md
│   └── youtube_powerbi_ready_cleaned.csv
├── screenshots/
├── src/
│   ├── __init__.py
│   ├── data_processing.py
│   ├── feature_engineering.py
│   ├── ml_model.py
│   ├── modeling.py
│   ├── utils.py
│   └── visualization.py
├── tests/
│   ├── test_app_import.py
│   ├── test_data_processing.py
│   └── test_modeling.py
├── CHANGELOG.md
├── CONTRIBUTING.md
├── LICENSE
├── requirements.txt
└── README.md
```

## How to Run Locally

Clone the repository:

```bash
git clone https://github.com/manav252/YouTube-Trend-Analyzer.git
cd YouTube-Trend-Analyzer
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit app:

```bash
streamlit run app.py
```

## Screenshots

Overview dashboard:

![Overview dashboard](screenshots/overview-dashboard.png)

Machine learning classification tab:

![ML prediction tab](screenshots/ml-prediction.png)

## Future Scope

- Add more countries and compare trending behavior across regions.
- Add NLP features from video titles and tags.
- Use time-series analysis for trending patterns over time.
- Deploy the app on Streamlit Community Cloud.
- Add SHAP or permutation importance for more detailed model explainability.
- Add non-trending videos to build a true trending vs non-trending prediction model.
- Add early-stage features such as first-hour views, first-hour likes, upload time, title text, tags, and channel-level statistics.

## Portfolio Value

This project demonstrates practical Data Science skills across data cleaning, feature engineering, exploratory analysis, visualization, machine learning, and dashboard development. It is designed to be easy to run, easy to inspect, and suitable for showcasing in a graduate Data Science portfolio.
