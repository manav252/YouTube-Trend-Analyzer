from src.data_processing import load_clean_featured_data
from src.ml_model import train_engagement_models


def test_model_training_returns_required_outputs():
    df = load_clean_featured_data()
    results = train_engagement_models(df)

    assert {"metrics", "confusion_matrix", "roc_curve", "feature_importance"}.issubset(
        results.keys()
    )
    assert "roc_auc" in results["metrics"].columns
    assert results["confusion_matrix"].shape == (2, 2)
    assert len(results["feature_importance"]) > 0


def test_features_do_not_include_target_inputs():
    from src.ml_model import FEATURE_COLUMNS, TARGET_SOURCE_COLUMNS

    assert not set(FEATURE_COLUMNS) & TARGET_SOURCE_COLUMNS


def test_split_keeps_each_video_on_one_side():
    from src.ml_model import split_by_video

    df = load_clean_featured_data()
    train_idx, test_idx = split_by_video(df)

    train_videos = set(df["video_id"].iloc[train_idx])
    test_videos = set(df["video_id"].iloc[test_idx])
    assert not train_videos & test_videos
    assert len(train_idx) + len(test_idx) == len(df)
