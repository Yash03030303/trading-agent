"""
Simple backtest: for each signal the rule engine fires, walk forward
through subsequent candles until the target or stop-loss is hit (or
the session ends), and report a strategy-by-strategy summary. This is
intentionally simple (no slippage/costs model yet) — a first pass to
sanity-check a strategy before paper trading it.
"""

import pandas as pd
from indicators.indicators import add_indicators
from engine.rule_engine import evaluate


def _walk_forward(df: pd.DataFrame, signal, entry_idx: int, max_bars: int = 26) -> str:
    for j in range(entry_idx + 1, min(entry_idx + 1 + max_bars, len(df))):
        bar = df.iloc[j]
        if signal.side == "long":
            if bar["low"] <= signal.stop_loss:
                return "sl_hit"
            if bar["high"] >= signal.target:
                return "target_hit"
        else:
            if bar["high"] >= signal.stop_loss:
                return "sl_hit"
            if bar["low"] <= signal.target:
                return "target_hit"
    return "time_exit"


def run_backtest(df: pd.DataFrame, rules_path: str = "config/rules.yaml") -> pd.DataFrame:
    df = add_indicators(df)
    signals = evaluate(df, rules_path=rules_path)

    rows = []
    for sig in signals:
        entry_idx = df.index[df["timestamp"] == sig.timestamp][0]
        outcome = _walk_forward(df, sig, entry_idx)
        rows.append({
            "timestamp": sig.timestamp, "strategy": sig.strategy, "side": sig.side,
            "entry": sig.entry, "stop_loss": sig.stop_loss, "target": sig.target,
            "outcome": outcome,
        })

    results = pd.DataFrame(rows)
    if results.empty:
        return results

    summary = results.groupby("strategy")["outcome"].value_counts().unstack(fill_value=0)
    for col in ["target_hit", "sl_hit", "time_exit"]:
        if col not in summary.columns:
            summary[col] = 0
    import numpy as np
    decided = (summary["target_hit"] + summary["sl_hit"]).astype("float64").replace(0, np.nan)
    summary["win_rate"] = (summary["target_hit"] / decided).round(2)

    print("\n=== Backtest summary ===")
    print(summary.to_string())
    print(f"\nTotal signals: {len(results)}")
    return results
