"""
Computes the indicators your rules reference. Written directly in
pandas (no pandas-ta dependency — that package's PyPI listing has
had an unresolved maintainer/ownership dispute, so it's avoided here).
VWAP is session-based, so it's hand-rolled to reset each trading day.
"""

import pandas as pd


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, float("nan"))
    return 100 - (100 / (1 + rs))


def _ema(close: pd.Series, period: int) -> pd.Series:
    return close.ewm(span=period, adjust=False, min_periods=period).mean()


def add_indicators(df: pd.DataFrame, rsi_period: int = 14, ema_period: int = 20,
                    vol_avg_period: int = 20) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    df["rsi"] = _rsi(df["close"], period=rsi_period)
    df[f"ema_{ema_period}"] = _ema(df["close"], period=ema_period)
    df["avg_volume_20"] = df["volume"].rolling(vol_avg_period).mean()

    df["vwap"] = _session_vwap(df)

    return df


def _session_vwap(df: pd.DataFrame) -> pd.Series:
    """VWAP that resets at the start of each trading day (date changes)."""
    typical_price = (df["high"] + df["low"] + df["close"]) / 3
    day = df["timestamp"].dt.date
    cum_tp_vol = (typical_price * df["volume"]).groupby(day).cumsum()
    cum_vol = df["volume"].groupby(day).cumsum()
    return cum_tp_vol / cum_vol


def crossed_above(series: pd.Series, level) -> pd.Series:
    level_series = level if isinstance(level, pd.Series) else pd.Series(level, index=series.index)
    return (series > level_series) & (series.shift(1) <= level_series.shift(1))


def crossed_below(series: pd.Series, level) -> pd.Series:
    level_series = level if isinstance(level, pd.Series) else pd.Series(level, index=series.index)
    return (series < level_series) & (series.shift(1) >= level_series.shift(1))


def is_rising(series: pd.Series, lookback: int) -> pd.Series:
    return series > series.shift(lookback)


def touched(low_or_high: pd.Series, level: pd.Series, tolerance_pct: float = 0.1) -> pd.Series:
    band = level * (tolerance_pct / 100)
    return (low_or_high <= level + band) & (low_or_high >= level - band)
