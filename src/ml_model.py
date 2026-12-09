import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# The target is defined from (likes + comment_count) / views, so likes, comments and
# their ratios would leak the answer. Only view count and video metadata are used.
FEATURE_COLUMNS = [
    "views",
    "title_length",
    "tag_count",
    "publish_hour",
    "publish_weekday",
    "days_to_trend",
    "category_id",
    "comments_disabled",
    "ratings_disabled",
]
TARGET_SOURCE_COLUMNS = {"likes", "comment_count", "engagement_rate", "like_ratio", "comment_ratio"}


def _score_model(model_name: str, y_true, y_pred, y_probability) -> dict:
    """Return a simple metric dictionary for Streamlit display."""
    return {
        "model": model_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_probability),
    }


def split_by_video(df: pd.DataFrame, test_size: float = 0.25, random_state: int = 42):
    """Return train/test row positions with every video_id on one side only.

    A video can trend on several days, so a plain row split would put the same
    video in both sets and overstate test performance.
    """
    groups = df["video_id"] if "video_id" in df.columns else df.index
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    return next(splitter.split(df, groups=groups))


def train_engagement_models(df: pd.DataFrame) -> dict:
    """Train Logistic Regression and Random Forest to predict high engagement."""
    model_df = df.dropna(subset=FEATURE_COLUMNS + ["high_engagement"]).copy()

    X = model_df[FEATURE_COLUMNS].astype(float)
    y = model_df["high_engagement"]

    train_idx, test_idx = split_by_video(model_df)
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    logistic_model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    random_forest_model = RandomForestClassifier(
        n_estimators=150, random_state=42, class_weight="balanced", n_jobs=-1
    )

    logistic_model.fit(X_train, y_train)
    random_forest_model.fit(X_train, y_train)

    logistic_predictions = logistic_model.predict(X_test)
    forest_predictions = random_forest_model.predict(X_test)
    logistic_probabilities = logistic_model.predict_proba(X_test)[:, 1]
    forest_probabilities = random_forest_model.predict_proba(X_test)[:, 1]

    metrics = pd.DataFrame(
        [
            _score_model(
                "Logistic Regression",
                y_test,
                logistic_predictions,
                logistic_probabilities,
            ),
            _score_model(
                "Random Forest",
                y_test,
                forest_predictions,
                forest_probabilities,
            ),
        ]
    )

    confusion = confusion_matrix(y_test, forest_predictions)
    logistic_fpr, logistic_tpr, _ = roc_curve(y_test, logistic_probabilities)
    forest_fpr, forest_tpr, _ = roc_curve(y_test, forest_probabilities)
    roc_curve_data = pd.concat(
        [
            pd.DataFrame(
                {
                    "false_positive_rate": logistic_fpr,
                    "true_positive_rate": logistic_tpr,
                    "model": "Logistic Regression",
                }
            ),
            pd.DataFrame(
                {
                    "false_positive_rate": forest_fpr,
                    "true_positive_rate": forest_tpr,
                    "model": "Random Forest",
                }
            ),
        ],
        ignore_index=True,
    )
    feature_importance = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "importance": random_forest_model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    return {
        "metrics": metrics,
        "confusion_matrix": confusion,
        "roc_curve": roc_curve_data,
        "feature_importance": feature_importance,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
    }
