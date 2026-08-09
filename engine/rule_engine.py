"""
The safety-critical layer. Reads config/rules.yaml, evaluates each
strategy's conditions against the latest indicator row, and — if a
rule fires — computes entry/stop-loss/target with the configured
risk:reward ratio. The LLM in agent/agent.py can explain a signal or
rank multiple signals, but it never changes the numbers this module
produces.
"""

from dataclasses import dataclass, field
from typing import Optional
import yaml
import pandas as pd

from indicators.indicators import crossed_above, crossed_below, is_rising, touched


@dataclass
class Signal:
    strategy: str
    side: str
    timestamp: pd.Timestamp
    entry: float
    stop_loss: float
    target: float
    reasons: list = field(default_factory=list)

    @property
    def risk_per_share(self) -> float:
        return abs(self.entry - self.stop_loss)

    @property
    def reward_per_share(self) -> float:
        return abs(self.target - self.entry)


def load_rules(path: str = "config/rules.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _resolve_value(value, df: pd.DataFrame, i: int):
    """Resolves a condition's `value` — a number, an indicator column name,
    or a simple arithmetic expression referencing columns (e.g. 'avg_volume_20 * 1.5')."""
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str) and value in df.columns:
        return df[value]
    if isinstance(value, str):
        # restricted eval: only column lookups + arithmetic, no builtins
        local_vars = {col: df[col] for col in df.columns}
        return eval(value, {"__builtins__": {}}, local_vars)
    raise ValueError(f"Cannot resolve condition value: {value}")


def _evaluate_condition(cond: dict, df: pd.DataFrame) -> pd.Series:
    indicator = cond["indicator"]
    op = cond["op"]
    series = df[indicator] if indicator in df.columns else df["close"]

    if op == "crossed_above":
        return crossed_above(series, _resolve_value(cond["value"], df, -1))
    if op == "crossed_below":
        return crossed_below(series, _resolve_value(cond["value"], df, -1))
    if op == "greater_than":
        return series > _resolve_value(cond["value"], df, -1)
    if op == "less_than":
        return series < _resolve_value(cond["value"], df, -1)
    if op == "rising":
        return is_rising(series, cond.get("lookback_candles", 5))
    if op == "touched":
        return touched(series, _resolve_value(cond["value"], df, -1))
    raise ValueError(f"Unknown condition op: {op}")


def _compute_stop_loss(strategy: dict, df: pd.DataFrame, idx: int, side: str) -> float:
    sl_cfg = strategy["stop_loss"]
    sl_type = sl_cfg["type"]
    entry = df["close"].iloc[idx]

    if sl_type == "swing_low":
        window = df["low"].iloc[max(0, idx - sl_cfg["lookback_candles"]):idx + 1]
        return float(window.min())
    if sl_type == "swing_high":
        window = df["high"].iloc[max(0, idx - sl_cfg["lookback_candles"]):idx + 1]
        return float(window.max())
    if sl_type == "below_ema":
        ema_val = df[sl_cfg["indicator"]].iloc[idx]
        buffer = ema_val * (sl_cfg["buffer_pct"] / 100)
        return float(ema_val - buffer) if side == "long" else float(ema_val + buffer)
    raise ValueError(f"Unknown stop_loss type: {sl_type}")


def evaluate(df: pd.DataFrame, rules_path: str = "config/rules.yaml") -> list[Signal]:
    """Runs every strategy against the full DataFrame, returns fired signals
    (one per bar where a strategy's conditions all align on close)."""
    config = load_rules(rules_path)
    rr_ratio = config["risk_reward"]["ratio"]
    max_sl_pct = config["risk_reward"]["max_sl_pct"]
    signals = []

    for strategy in config["strategies"]:
        condition_masks = [_evaluate_condition(c, df) for c in strategy["conditions"]]
        combined = condition_masks[0]
        for m in condition_masks[1:]:
            combined = combined & m

        fired_idxs = df.index[combined.fillna(False)]
        for idx in fired_idxs:
            if idx < 20:  # need enough history for indicators to be meaningful
                continue
            side = strategy["side"]
            entry = float(df["close"].iloc[idx])
            stop_loss = _compute_stop_loss(strategy, df, idx, side)

            risk = abs(entry - stop_loss)
            if risk == 0 or (risk / entry) * 100 > max_sl_pct:
                continue  # respects your hard SL cap — skip signals with excessive risk

            target = entry + rr_ratio * risk if side == "long" else entry - rr_ratio * risk

            signals.append(Signal(
                strategy=strategy["name"],
                side=side,
                timestamp=df["timestamp"].iloc[idx],
                entry=entry,
                stop_loss=round(stop_loss, 2),
                target=round(target, 2),
                reasons=[strategy.get("description", "").strip()],
            ))

    return signals
