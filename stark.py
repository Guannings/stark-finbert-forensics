#!/usr/bin/env python3
"""
STARK — unified flow: headline → historical evidence → verdict → equity curve.

One command answers the whole question: what does this headline mean for the
stock, and would trading this stock on its news sentiment have made money?

    python stark.py AAPL "Apple tops quarterly estimates"

Stage 1 is the analyzer: FinBERT score, semantically similar historical
headlines, forward returns, and a verdict. Stage 2 backtests the standing
sentiment rule on the ticker: long while its 3-day smoothed news sentiment is
positive and price is above the 50-day trend, decided after the close and
filled at the next open, with transaction costs — and shows the equity curve
vs buy-and-hold. The headline's own score is drawn on the chart for reference.

Until December 2026 stage 2 used the headline's FinBERT score as the rule's
threshold. A clearly positive headline (about +0.66) then gave a rule that was
in the market on about 2% of days, and a clearly negative one a rule that was
little more than the trend filter. The README's validation section reports
what the standing rule is worth: averaged over 25 large caps it does not
beat buy-and-hold.
"""

import argparse

from rich.panel import Panel

import headline_analyzer as ha
import backtester as bt

console = ha.console


def run(ticker: str, headline: str, top_n: int = 20,
        date_from=None, date_to=None, method: str = "auto",
        show_chart: bool = True):
    ticker = ticker.strip().upper()

    # ── Stage 1: evidence + verdict ──────────────────────────────────────
    result = ha.analyze(ticker, headline, top_n=top_n,
                        date_from=date_from, date_to=date_to, method=method)
    if result is None:
        return None
    live_score = result["live_score"]
    if live_score is None:
        console.print(f"[{ha.NEON_YELLOW}]FinBERT unavailable — skipping signal backtest.[/]")
        return result

    # ── Stage 2: the standing sentiment rule on this ticker ──────────────
    console.print(Panel(
        f"[bold {ha.NEON_CYAN}]SIGNAL BACKTEST[/]\n"
        f"[{ha.TEXT_COLOR}]Long {ticker} while its 3-day news sentiment is above "
        f"{bt.SENTIMENT_THRESHOLD:+.1f} and price is above the 50-day trend.\n"
        f"Decided after the close, filled at the next open, 15 bps costs, "
        f"volatility-targeted sizing.[/]\n"
        f"[{ha.DIM_TEXT}]This headline scores {live_score:+.3f}. The chart marks that level and shades "
        f"the days the 3-day sentiment was at least as high; the rule above does not use it.\n"
        f"Averaged over 25 large caps this rule does not beat buy-and-hold (README, Validation).[/]",
        border_style=ha.NEON_CYAN, padding=(0, 2),
    ))

    frame = bt.build_frame(ticker)
    if frame is None or frame["daily_score"].notna().sum() == 0:
        console.print(f"[{ha.NEON_RED}]No daily sentiment history for {ticker} — cannot backtest.[/]")
        return result

    df = bt.run_backtest(frame)          # the frame carries the default-threshold signal
    metrics = bt.compute_metrics(df)
    bt.print_metrics(ticker, metrics)

    result["backtest"] = df
    result["backtest_metrics"] = metrics

    if show_chart:
        bt.plot_ticker_forensics(ticker, df, headline_overlay=headline)

    return result


def main():
    parser = argparse.ArgumentParser(
        description="STARK unified flow: headline → verdict → equity curve",
        usage="%(prog)s TICKER HEADLINE [options]",
    )
    parser.add_argument("ticker", nargs="?", help="Stock ticker (e.g. AAPL)")
    parser.add_argument("headline", nargs="?", help="News headline to analyze")
    parser.add_argument("-n", "--top-n", type=int, default=20, help="Number of matches (default: 20)")
    parser.add_argument("--window", type=str, default=None, help="Time window: 1w, 1m, 3m, 6m, 1y")
    parser.add_argument("--since", type=str, default=None, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--until", type=str, default=None, help="End date (YYYY-MM-DD)")
    parser.add_argument("--lexical", action="store_true", help="Force keyword matching")
    parser.add_argument("--no-chart", action="store_true", help="Skip the matplotlib chart")

    args = parser.parse_args()

    if args.ticker and args.headline:
        ticker, headline = args.ticker, args.headline
    else:
        console.print(Panel(
            f"[bold {ha.NEON_CYAN}]STARK — HEADLINE TO EQUITY CURVE[/]\n"
            f"[{ha.DIM_TEXT}]Enter a ticker and a headline; get the verdict and the backtest.[/]",
            border_style=ha.NEON_CYAN, padding=(1, 2),
        ))
        try:
            ticker = console.input(f"[bold {ha.NEON_CYAN}]Ticker:[/] ").strip()
            headline = console.input(f"[bold {ha.NEON_CYAN}]Headline:[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if not ticker or not headline:
            return

    date_from, date_to = ha.parse_time_window(args.window, args.since, args.until,
                                              ticker=ticker.strip().upper())
    run(ticker, headline, top_n=args.top_n,
        date_from=date_from, date_to=date_to,
        method="lexical" if args.lexical else "auto",
        show_chart=not args.no_chart)


if __name__ == "__main__":
    main()
