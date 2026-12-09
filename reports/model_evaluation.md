# Model Evaluation

## Objective

Classify whether an already-trending YouTube video has high engagement, where `high_engagement = 1` when engagement rate is above the dataset median.

## Models

- Logistic Regression
- Random Forest Classifier

## Metrics

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.646 | 0.652 | 0.608 | 0.629 | 0.696 |
| Random Forest | 0.774 | 0.797 | 0.730 | 0.762 | 0.858 |

## Interpretation

An earlier version used likes, comments and their ratios as features. Since `high_engagement` is computed from exactly those values, both models scored a ROC-AUC of 1.0 by recomputing the label. Those features are now excluded, and the split is done by `video_id` so repeated trending days of a video cannot appear in both sets.

With view count and metadata only (title length, tag count, publish hour and weekday, days to trend, category, comments/ratings disabled), Random Forest clearly beats the linear baseline, which suggests the relationships are non-linear. View count, category, title length and tag count are the most important features.

## Limitation

The dataset only includes trending videos. A true trending prediction task would need examples of both trending and non-trending videos.
