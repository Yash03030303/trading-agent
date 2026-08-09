"""
Data source adapters. Every adapter returns a pandas DataFrame with
columns: timestamp, open, high, low, close, volume — so the rest of
the pipeline never needs to know which source it came from.

Swap `get_intraday()`'s default source for a broker API (Kite Connect /
Fyers) later without touching any other file.
"""

import pandas as pd


REQUIRED_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).lower() for c in df.columns]
    if "datetime" in df.columns and "timestamp" not in df.columns:
        df = df.rename(columns={"datetime": "timestamp"})
    if "timestamp" not in df.columns:
        df = df.reset_index().rename(columns={df.columns[0]: "timestamp"})
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Data source missing required columns: {missing}")
    return df[REQUIRED_COLUMNS].sort_values("timestamp").reset_index(drop=True)


def fetch_historical_yfinance(symbol: str, period: str = "60d", interval: str = "15m") -> pd.DataFrame:
    """
    Historical/delayed OHLCV via yfinance. `symbol` should carry the
    NSE suffix, e.g. 'RELIANCE.NS'. Good for backtesting; intraday
    intervals are limited to the last ~60 days by Yahoo.
    """
    import yfinance as yf

    raw = yf.download(symbol, period=period, interval=interval, progress=False)
    if raw.empty:
        raise RuntimeError(f"No data returned for {symbol} ({period}, {interval})")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)  # drop the per-ticker level
    raw = raw.reset_index()
    return _normalize(raw)


def fetch_intraday_nsepython(symbol: str) -> pd.DataFrame:
    """
    Near-real-time (scraped) intraday candles via nsepython. `symbol`
    should be the bare NSE code, e.g. 'RELIANCE'. Subject to breaking
    if NSE changes its site — wrap calls in try/except in production.
    """
    from nsepython import nse_intraday

    raw = nse_intraday(symbol)  # nse_intraday returns a DataFrame-like structure
    return _normalize(pd.DataFrame(raw))


def get_intraday(symbol: str, source: str = "yfinance", **kwargs) -> pd.DataFrame:
    """Single entry point the rest of the app calls. `source` selects the adapter."""
    if source == "yfinance":
        return fetch_historical_yfinance(symbol, **kwargs)
    if source == "nsepython":
        bare_symbol = symbol.replace(".NS", "").replace(".BO", "")
        return fetch_intraday_nsepython(bare_symbol)
    raise ValueError(f"Unknown data source: {source}")


def generate_synthetic(symbol: str = "TEST.NS", candles: int = 300, seed: int = 42) -> pd.DataFrame:
    """
    Synthetic OHLCV for testing the pipeline without any network
    access — same schema as the real adapters. Not for real signals.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    ts = pd.date_range("2026-07-01 09:15", periods=candles, freq="15min")
    steps = rng.normal(0, 1.2, candles).cumsum()
    close = 1000 + steps
    high = close + rng.uniform(0.5, 3.0, candles)
    low = close - rng.uniform(0.5, 3.0, candles)
    open_ = close + rng.normal(0, 1.0, candles)
    volume = rng.integers(50_000, 500_000, candles)
    df = pd.DataFrame({
        "timestamp": ts, "open": open_, "high": high,
        "low": low, "close": close, "volume": volume,
    })
    return _normalize(df)