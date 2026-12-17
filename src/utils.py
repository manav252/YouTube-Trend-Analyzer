import pandas as pd


def format_number(value: float) -> str:
    """Format large numbers for dashboard KPI cards, e.g. 1.2K, 3.4M, 1.1B."""
    if pd.isna(value):
        return "0"
    suffixes = ["", "K", "M", "B"]
    scaled, unit = float(value), 0
    while abs(scaled) >= 1000 and unit < len(suffixes) - 1:
        scaled /= 1000
        unit += 1
    text = f"{scaled:.{1 if unit else 0}f}"
    # Rounding can reach 1000 (999,960 -> "1000.0K"); move up a unit instead.
    if abs(float(text)) >= 1000 and unit < len(suffixes) - 1:
        scaled /= 1000
        unit += 1
        text = f"{scaled:.1f}"
    return f"{text}{suffixes[unit]}"


def count_videos(df: pd.DataFrame) -> int:
    """Number of distinct videos. A video trends on several days and has a row for each."""
    if "video_id" in df.columns:
        return int(df["video_id"].nunique())
    return len(df)
