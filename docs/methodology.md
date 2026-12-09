# Methodology

## Data Cleaning

- Removed duplicate rows.
- Converted `publish_time` to datetime.
- Parsed `trending_date`.
- Filled missing text values such as descriptions.
- Converted numeric fields such as views, likes, dislikes, and comments.
- Mapped YouTube category IDs to category names.

## Feature Engineering

- `title_length`
- `publish_hour`
- `publish_day`
- `publish_weekday`
- `tag_count`
- `days_to_trend`
- `engagement_rate`
- `like_ratio`
- `comment_ratio`
- `high_engagement`

## Modeling

The model classifies high-engagement videos within the trending dataset. It does not predict whether a new upload will trend because the dataset contains only videos that already became trending.

`engagement_rate`, `like_ratio`, `comment_ratio`, likes and comment counts are excluded from the model features because the target is derived from them. Rows are split into train and test sets by `video_id` so repeated trending days of the same video stay on one side.

Models:

- Logistic Regression
- Random Forest Classifier

Metrics:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrix
