import math

from src.utils import format_number


def test_format_number_suffixes():
    assert format_number(999) == "999"
    assert format_number(1_500) == "1.5K"
    assert format_number(2_340_000) == "2.3M"
    assert format_number(4_200_000_000) == "4.2B"


def test_format_number_handles_missing_and_negative():
    assert format_number(math.nan) == "0"
    assert format_number(-12_000) == "-12.0K"
