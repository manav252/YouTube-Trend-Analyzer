import pandas as pd


def format_number(value: float) -> str:
    """Format large numbers for dashboard KPI cards, e.g. 1.2K, 3.4M, 1.1B."""
    if pd.isna(value):
        return "0"
    for threshold, suffix in ((1_000_000_000, "B"), (1_000_000, "M"), (1_000, "K")):
        if abs(value) >= threshold:
            return f"{value / threshold:.1f}{suffix}"
    return f"{value:.0f}"
