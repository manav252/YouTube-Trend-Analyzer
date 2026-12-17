import pandas as pd

from src.data_processing import add_features, clean_data
from src.visualization import category_trending_count_chart, views_distribution_chart


def _raw():
    return pd.DataFrame(
        {
            "video_id": ["a", "b", "b"],
            "trending_date": ["17.14.11", "18.01.02", "18.01.02"],
            "title": ["Hello", None, None],
            "channel_title": ["c1", "c2", "c2"],
            "category_id": [24, 999, 999],
            "publish_time": ["2017-11-13T10:00:00.000Z", "2018-01-30T23:00:00.000Z", "2018-01-30T23:00:00.000Z"],
            "tags": ['x|"y"', "[none]", "[none]"],
            "views": [100, 0, 0],
            "likes": [10, -5, -5],
            "dislikes": [1, 0, 0],
            "comment_count": [5, 0, 0],
            "description": ["d", None, None],
        }
    )


def test_clean_data_parses_dates_maps_categories_and_drops_duplicates():
    df = clean_data(_raw(), {24: "Entertainment"})

    assert len(df) == 2
    assert df["trending_date"].iloc[0] == pd.Timestamp("2017-11-14")
    assert list(df["category_name"]) == ["Entertainment", "Unknown"]
    assert df["title"].iloc[1] == ""
    assert (df["likes"] >= 0).all()


def test_zero_views_give_zero_ratios_not_errors():
    df = add_features(clean_data(_raw(), {}))
    zero_view = df[df["views"] == 0].iloc[0]

    assert zero_view["engagement_rate"] == 0
    assert zero_view["like_ratio"] == 0
    assert zero_view["tag_count"] == 0
    assert df["days_to_trend"].iloc[0] == 1


def test_charts_build_from_clean_data():
    df = clean_data(_raw(), {24: "Entertainment"})

    category_chart = category_trending_count_chart(df)
    assert set(category_chart.data[0].y) == {"Entertainment", "Unknown"}
    assert views_distribution_chart(df).data


def test_publish_hour_and_day_are_in_indian_time():
    df = add_features(clean_data(_raw(), {}))

    # 10:00 UTC is 15:30 IST, same day.
    assert df["publish_hour"].iloc[0] == 15
    assert df["publish_day"].iloc[0] == "Monday"
    # 23:00 UTC on Tuesday 30 Jan is 04:30 IST on Wednesday 31 Jan.
    assert df["publish_hour"].iloc[1] == 4
    assert df["publish_day"].iloc[1] == "Wednesday"
    assert df["publish_weekday"].iloc[1] == 2


def test_days_to_trend_counts_from_the_indian_upload_date():
    # 23:00 UTC on 30 Jan is 04:30 on 31 Jan in India; it trended on 1 Feb (India).
    df = add_features(clean_data(_raw(), {}))
    late_upload = df[df["video_id"] == "b"].iloc[0]

    assert late_upload["publish_day"] == "Wednesday"
    assert late_upload["days_to_trend"] == 1


def test_category_chart_counts_a_video_once_across_trending_days():
    df = pd.DataFrame(
        {
            "video_id": ["a", "a", "a", "b"],
            "category_name": ["Music", "Music", "Music", "Music"],
        }
    )
    chart = category_trending_count_chart(df)
    assert list(chart.data[0].x) == [2]
