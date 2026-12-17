import math

import pandas as pd

from src.utils import count_videos, format_number


def test_format_number_suffixes():
    assert format_number(999) == "999"
    assert format_number(1_500) == "1.5K"
    assert format_number(2_340_000) == "2.3M"
    assert format_number(4_200_000_000) == "4.2B"


def test_format_number_handles_missing_and_negative():
    assert format_number(math.nan) == "0"
    assert format_number(-12_000) == "-12.0K"


def test_format_number_moves_up_a_unit_when_rounding_reaches_1000():
    assert format_number(999.4) == "999"
    assert format_number(999.6) == "1.0K"
    assert format_number(999_949) == "999.9K"
    assert format_number(999_960) == "1.0M"
    assert format_number(-999_960) == "-1.0M"
    assert format_number(999_960_000) == "1.0B"


def test_count_videos_counts_each_video_once():
    rows = pd.DataFrame({"video_id": ["a", "a", "b", "c", "c", "c"]})
    assert count_videos(rows) == 3
    assert count_videos(pd.DataFrame({"views": [1, 2]})) == 2
