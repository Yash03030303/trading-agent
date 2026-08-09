import argparse
import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from the project root (same folder as this file), regardless
# of which directory the command is run from.
load_dotenv(Path(__file__).resolve().parent / ".env")

from data.fetch import get_intraday, generate_synthetic
from agent.agent import suggest
from backtest.backtest import run_backtest
from logs.trade_log import log_suggestion, log_outcome, strategy_stats


def cmd_suggest(args):
    results = suggest(args.symbol, source=args.source, use_synthetic=args.synthetic, debug=args.debug)
    if not results:
        print(f"No signals fired for {args.symbol} right now.")
        return
    for r in results:
        sig = r["signal"]
        sid = log_suggestion(args.symbol, sig, reasoning=r["explanation"])
        print(f"\n[#{sid}] {sig.strategy} ({sig.side}) @ {sig.timestamp}")
        print(f"  Entry: {sig.entry}  SL: {sig.stop_loss}  Target: {sig.target}")
        print(f"  {r['explanation']}")
        print(f"  (explanation source: {r['explanation_source']})")


def cmd_backtest(args):
    if args.synthetic:
        df = generate_synthetic(args.symbol, candles=args.days * 25)
    else:
        df = get_intraday(args.symbol, source=args.source, period=f"{args.days}d", interval="15m")
    run_backtest(df)


def cmd_outcome(args):
    log_outcome(args.id, args.result)
    print(f"Logged outcome '{args.result}' for suggestion #{args.id}")


def cmd_stats(args):
    df = strategy_stats()
    if df.empty:
        print("No logged suggestions yet.")
    else:
        print(df.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Intraday trade-suggestion agent (NSE)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_suggest = sub.add_parser("suggest", help="Get a live trade suggestion")
    p_suggest.add_argument("--symbol", required=True)
    p_suggest.add_argument("--source", default="yfinance", choices=["yfinance", "nsepython"])
    p_suggest.add_argument("--synthetic", action="store_true", help="Use synthetic data (no network)")
    p_suggest.add_argument("--debug", action="store_true", help="Print why NVIDIA/Ollama calls fail instead of silently falling back")
    p_suggest.set_defaults(func=cmd_suggest)

    p_backtest = sub.add_parser("backtest", help="Backtest strategies on historical data")
    p_backtest.add_argument("--symbol", required=True)
    p_backtest.add_argument("--days", type=int, default=60)
    p_backtest.add_argument("--source", default="yfinance", choices=["yfinance"])
    p_backtest.add_argument("--synthetic", action="store_true", help="Use synthetic data (no network)")
    p_backtest.set_defaults(func=cmd_backtest)

    p_outcome = sub.add_parser("outcome", help="Record the outcome of a past suggestion")
    p_outcome.add_argument("--id", type=int, required=True)
    p_outcome.add_argument("--result", required=True, choices=["target_hit", "sl_hit", "time_exit", "skipped"])
    p_outcome.set_defaults(func=cmd_outcome)

    p_stats = sub.add_parser("stats", help="Show win-rate per strategy from logged outcomes")
    p_stats.set_defaults(func=cmd_stats)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()