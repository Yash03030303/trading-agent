# Intraday Trade-Suggestion Agent (NSE, India)

A rule-driven, human-in-the-loop agent that watches NSE intraday charts,
evaluates your own trading rules, and suggests trade entries with a
built-in 1:2 risk-to-reward constraint. It never auto-executes — it
proposes, logs, and learns from outcomes you record.

## Why it's built this way

Free real-time NSE tick data doesn't really exist (exchanges license
that). So the design assumes **delayed/free data** (yfinance,
nsepython) for development and backtesting, and treats a broker API
(Zerodha Kite Connect / Fyers — free tiers) as a drop-in upgrade for
live use. The "agent" part is a thin reasoning layer on top of a
strict rule engine — the rule engine is the safety net; the LLM only
explains and ranks, it never overrides your risk rules.

## Structure

```
trading-agent/
├── config/
│   └── rules.yaml         # your strategies, encoded as data, not code
├── data/
│   └── fetch.py           # yfinance + nsepython data sources
├── indicators/
│   └── indicators.py      # RSI, EMA, VWAP, volume avg (pandas-ta)
├── engine/
│   └── rule_engine.py     # evaluates rules.yaml against latest indicators
├── agent/
│   └── agent.py           # orchestrates fetch -> indicators -> rules -> (LLM) -> suggestion
├── backtest/
│   └── backtest.py        # replays rule engine over historical data
├── logs/
│   └── trade_log.py       # SQLite logger: suggestions + outcomes
├── main.py                # CLI entry point
└── requirements.txt
```

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
# Backtest a strategy on historical data
python main.py backtest --symbol RELIANCE.NS --days 60

# Get a live suggestion (delayed data by default)
python main.py suggest --symbol RELIANCE.NS

# Record the outcome of a past suggestion (feeds the learning loop)
python main.py outcome --id 12 --result target_hit
```

## Adding your rules

Edit `config/rules.yaml`. Each rule is pure data — condition list,
side (long/short), and how far stop-loss sits from entry. Position
sizing and target are always derived by the engine from your
configured risk:reward (default 1:2), never hand-set per rule, so
every suggestion is automatically risk-disciplined.

## Roadmap / where to plug in more

- **Live data**: swap `data/fetch.py`'s source for Kite Connect/Fyers
  once you have a broker API key — same interface, just a new adapter.
- **Visual chart-pattern detection**: `foduucom/stockmarket-pattern-detection-yolov8`
  on Hugging Face can be added as a secondary confirmation signal
  (detects head & shoulders, triangles, double top/bottom from chart
  images) — wire its output into `rule_engine.py` as an extra
  condition type once the core loop is working end to end.
- **LLM reasoning**: `agent/agent.py` has a stubbed `explain_with_llm()`
  — point it at a local Ollama model (free) or an API key when ready.
- **Learning**: `logs/trade_log.py` tracks win rate per rule name.
  Once you have ~50+ logged outcomes, use that to weight/retire rules
  before considering anything more elaborate (RL, retraining).

## Honest limitations

- Free data sources here are delayed or scraped — not exchange-grade
  real-time. Fine for backtesting and rule development, not for
  latency-sensitive scalping.
- This is a **suggestion** tool. Nothing here places orders. Keep it
  that way until you've paper-traded it extensively.
