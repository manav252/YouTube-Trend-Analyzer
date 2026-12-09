from src.data_processing import load_clean_featured_data


def test_clean_featured_data_has_expected_columns():
    df = load_clean_featured_data()

    expected_columns = {
        "category_name",
        "title_length",
        "publish_hour",
        "publish_day",
        "engagement_rate",
        "like_ratio",
        "comment_ratio",
        "high_engagement",
    }

    assert expected_columns.issubset(df.columns)
    assert len(df) > 0


def test_engagement_features_are_non_negative():
    df = load_clean_featured_data()

    assert (df["engagement_rate"] >= 0).all()
    assert (df["like_ratio"] >= 0).all()
    assert (df["comment_ratio"] >= 0).all()


def test_count_tags_handles_none_and_quotes():
    from src.data_processing import count_tags

    assert count_tags("[none]") == 0
    assert count_tags("") == 0
    assert count_tags('comedy|"funny video"|"gujju"') == 3


def test_metadata_features_are_sensible():
    df = load_clean_featured_data()

    assert (df["tag_count"] >= 0).all()
    assert (df["days_to_trend"] >= 0).all()
    assert df["publish_weekday"].between(0, 6).all()
