#!/usr/bin/env python3
"""
Aggressive Momentum Trading Bot
Strategy: News/Earnings Catalysts -> Breakout Confirmation -> Large Positions
Platform: Alpaca Paper Trading
"""

import os
import time
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional
import math

# -------------------------------------------------
#  INSTALL DEPS (run once):
#  pip install alpaca-py pandas numpy
# -------------------------------------------------
import pandas as pd
import numpy as np
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, TrailingStopOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce, OrderType
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestQuoteRequest
from alpaca.data.timeframe import TimeFrame

# -------------------------------------------------
#  CONFIGURATION -- set your keys here or via env
# -------------------------------------------------
API_KEY    = os.getenv("ALPACA_API_KEY",    "YOUR_PAPER_API_KEY")
SECRET_KEY = os.getenv("ALPACA_SECRET_KEY", "YOUR_PAPER_SECRET_KEY")
PAPER      = True   # always True for paper trading

# -- Strategy Parameters --------------------------
MAX_POSITIONS        = 4        # hold up to 4 stocks at once
POSITION_SIZE_PCT    = 0.25     # 25% of portfolio per trade (aggressive!)
MIN_STOCK_PRICE      = 5.0      # avoid penny stocks
MAX_STOCK_PRICE      = 300.0    # cap on price to avoid low-liquidity giants
MIN_AVG_VOLUME       = 300_000  # minimum avg daily volume
REL_VOLUME_THRESHOLD = 2.0      # stock must be doing 2x its avg volume today
BREAKOUT_LOOKBACK    = 20       # days: price breaking N-day high triggers entry
RSI_MAX              = 75       # don't chase overbought stocks
TRAILING_STOP_PCT    = 15.0     # 15% trailing stop (gives room to run)
MAX_HOLD_DAYS        = 7        # force-exit after 7 calendar days
SCAN_INTERVAL_SEC    = 300      # re-scan every 5 minutes

# -- News Keywords that signal a strong catalyst --
BULLISH_KEYWORDS = [
    "beats", "beat", "exceeds", "record revenue", "record earnings",
    "raises guidance", "raises outlook", "record quarter",
    "fda approval", "fda approved", "fda grants", "breakthrough",
    "acquisition", "merger agreement", "buyout",
    "major contract", "partnership", "strategic agreement",
    "short squeeze", "short covering",
    "upgraded", "price target raised", "outperform",
    "buyback", "special dividend",
]

# -- Watchlist -- add tickers you want to monitor for catalysts --
# Leave empty [] to let the bot scan via Alpaca news dynamically
WATCHLIST = [
    "NVDA", "AMD", "TSLA", "SMCI", "MARA", "RIOT",
    "PLTR", "SOFI", "HOOD", "GME", "AMC", "UPST",
]

# -------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("TradingBot")


# -------------------------------------------------
#  CLIENTS
# -------------------------------------------------
trading_client = TradingClient(API_KEY, SECRET_KEY, paper=PAPER)
data_client    = StockHistoricalDataClient(API_KEY, SECRET_KEY)


# -------------------------------------------------
#  HELPERS
# -------------------------------------------------

def get_account():
    return trading_client.get_account()

def get_positions() -> dict:
    """Returns {symbol: position_obj}"""
    positions = trading_client.get_all_positions()
    return {p.symbol: p for p in positions}

def get_open_orders() -> list:
    return list(trading_client.get_orders())

def portfolio_value() -> float:
    acct = get_account()
    return float(acct.portfolio_value)

def buying_power() -> float:
    acct = get_account()
    return float(acct.buying_power)

def is_market_open() -> bool:
    clock = trading_client.get_clock()
    return clock.is_open


def get_bars(symbol: str, days: int = 30) -> Optional[pd.DataFrame]:
    """Fetch daily OHLCV bars for a symbol."""
    try:
        end   = datetime.now(timezone.utc)
        start = end - timedelta(days=days + 10)  # buffer for weekends
        req   = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=TimeFrame.Day,
            start=start,
            end=end,
        )
        bars = data_client.get_stock_bars(req)
        df   = bars.df
        if isinstance(df.index, pd.MultiIndex):
            df = df.xs(symbol, level="symbol") if symbol in df.index.get_level_values("symbol") else df
        df = df.sort_index()
        return df.tail(days)
    except Exception as e:
        log.warning(f"  bars error {symbol}: {e}")
        return None


def get_latest_price(symbol: str) -> Optional[float]:
    try:
        req   = StockLatestQuoteRequest(symbol_or_symbols=symbol)
        quote = data_client.get_stock_latest_quote(req)
        q     = quote[symbol]
        return float((q.ask_price + q.bid_price) / 2)
    except Exception as e:
        log.warning(f"  price error {symbol}: {e}")
        return None


def calc_rsi(series: pd.Series, period: int = 14) -> float:
    """RSI of last `period` bars."""
    delta  = series.diff()
    gain   = delta.clip(lower=0)
    loss   = -delta.clip(upper=0)
    avg_g  = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_l  = loss.ewm(com=period - 1, min_periods=period).mean()
    rs     = avg_g / avg_l
    rsi    = 100 - (100 / (1 + rs))
    return float(rsi.iloc[-1])


def relative_volume(df: pd.DataFrame) -> float:
    """Today's volume vs 20-day avg volume."""
    if len(df) < 2:
        return 0.0
    avg_vol   = float(df["volume"].iloc[:-1].tail(20).mean())
    today_vol = float(df["volume"].iloc[-1])
    return today_vol / avg_vol if avg_vol > 0 else 0.0


def is_breaking_out(df: pd.DataFrame, lookback: int = BREAKOUT_LOOKBACK) -> bool:
    """True if today's close is above the N-day high (excluding today)."""
    if len(df) < lookback + 1:
        return False
    prior_high  = df["close"].iloc[-(lookback + 1):-1].max()
    today_close = df["close"].iloc[-1]
    return today_close > prior_high


# -------------------------------------------------
#  NEWS CATALYST SCANNER
# -------------------------------------------------

def fetch_recent_news(symbols: list[str], hours_back: int = 6) -> list[dict]:
    """
    Fetches recent news from Alpaca News API for given symbols.
    Returns list of {symbol, headline, summary, created_at}.
    """
    from alpaca.data.requests import NewsRequest
    from alpaca.data.historical import NewsClient

    news_client = NewsClient(API_KEY, SECRET_KEY)
    since = datetime.now(timezone.utc) - timedelta(hours=hours_back)

    results = []
    try:
        req  = NewsRequest(symbols=symbols, start=since, limit=50)
        news = news_client.get_news(req)
        for article in news.news:
            results.append({
                "symbols":    article.symbols,
                "headline":   article.headline.lower(),
                "summary":    (article.summary or "").lower(),
                "created_at": article.created_at,
            })
    except Exception as e:
        log.warning(f"  news fetch error: {e}")
    return results


def score_news(articles: list[dict]) -> dict[str, int]:
    """
    Returns {symbol: catalyst_score} based on how many bullish keywords hit.
    """
    scores: dict[str, int] = {}
    for article in articles:
        text  = article["headline"] + " " + article["summary"]
        score = sum(1 for kw in BULLISH_KEYWORDS if kw in text)
        if score == 0:
            continue
        for sym in article["symbols"]:
            scores[sym] = scores.get(sym, 0) + score
    return scores


# -------------------------------------------------
#  SCREENING -- confirm momentum before entry
# -------------------------------------------------

def screen_ticker(symbol: str) -> Optional[dict]:
    """
    Returns signal dict if ticker passes all momentum checks, else None.
    Signal: {symbol, price, rsi, rel_vol, breakout}
    """
    price = get_latest_price(symbol)
    if price is None:
        return None
    if not (MIN_STOCK_PRICE <= price <= MAX_STOCK_PRICE):
        log.debug(f"  {symbol}: price {price:.2f} out of range")
        return None

    df = get_bars(symbol, days=30)
    if df is None or len(df) < 21:
        return None

    avg_vol = float(df["volume"].tail(20).mean())
    if avg_vol < MIN_AVG_VOLUME:
        log.debug(f"  {symbol}: avg vol {avg_vol:,.0f} too low")
        return None

    rsi      = calc_rsi(df["close"])
    rel_vol  = relative_volume(df)
    breakout = is_breaking_out(df)

    if rsi > RSI_MAX:
        log.debug(f"  {symbol}: RSI {rsi:.1f} overbought")
        return None

    if rel_vol < REL_VOLUME_THRESHOLD:
        log.debug(f"  {symbol}: rel_vol {rel_vol:.1f}x below threshold")
        return None

    if not breakout:
        log.debug(f"  {symbol}: no breakout")
        return None

    return {
        "symbol":   symbol,
        "price":    price,
        "rsi":      rsi,
        "rel_vol":  rel_vol,
        "breakout": breakout,
    }


# -------------------------------------------------
#  ORDER MANAGEMENT
# -------------------------------------------------

def calc_shares(price: float, portfolio_val: float) -> int:
    """25% of portfolio, floored to whole shares."""
    dollar_amount = portfolio_val * POSITION_SIZE_PCT
    return max(1, math.floor(dollar_amount / price))


def enter_position(symbol: str, price: float):
    """Place market buy + immediate trailing-stop bracket."""
    pval   = portfolio_value()
    shares = calc_shares(price, pval)
    cost   = shares * price

    bp = buying_power()
    if cost > bp:
        log.warning(f"  {symbol}: need ${cost:,.0f} but only ${bp:,.0f} buying power")
        return

    log.info(f"  BUYING  {shares} shares of {symbol} @ ~${price:.2f}  (${cost:,.0f})")

    buy_req = MarketOrderRequest(
        symbol=symbol,
        qty=shares,
        side=OrderSide.BUY,
        time_in_force=TimeInForce.DAY,
    )
    try:
        order = trading_client.submit_order(buy_req)
        log.info(f"     Order ID: {order.id}")
    except Exception as e:
        log.error(f"  Buy failed for {symbol}: {e}")
        return

    log.info(f"     Trailing stop: {TRAILING_STOP_PCT}% will be placed once filled")


def place_trailing_stop(symbol: str, qty: int):
    """Place a trailing stop order."""
    try:
        req = TrailingStopOrderRequest(
            symbol=symbol,
            qty=qty,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.GTC,
            trail_percent=TRAILING_STOP_PCT,
        )
        order = trading_client.submit_order(req)
        log.info(f"  Trailing stop placed for {symbol} ({TRAILING_STOP_PCT}%) -- ID: {order.id}")
    except Exception as e:
        log.error(f"  Trailing stop failed for {symbol}: {e}")


def exit_position(symbol: str, qty: int, reason: str = ""):
    """Market sell entire position."""
    log.info(f"  SELLING {qty} shares of {symbol}  [{reason}]")
    try:
        req = MarketOrderRequest(
            symbol=symbol,
            qty=qty,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
        )
        trading_client.submit_order(req)
    except Exception as e:
        log.error(f"  Sell failed for {symbol}: {e}")


# -------------------------------------------------
#  POSITION TRACKER (in-memory)
# -------------------------------------------------

# {symbol: {"entry_time": datetime, "cat_score": int}}
position_meta: dict[str, dict] = {}


def ensure_trailing_stops(positions: dict):
    """Make sure every open position has a trailing stop order."""
    open_orders = get_open_orders()
    symbols_with_stop = {
        o.symbol for o in open_orders
        if o.type in (OrderType.TRAILING_STOP,) and o.side == OrderSide.SELL
    }
    for sym, pos in positions.items():
        if sym not in symbols_with_stop:
            qty = int(float(pos.qty))
            place_trailing_stop(sym, qty)


def enforce_max_hold(positions: dict):
    """Force-sell any position held longer than MAX_HOLD_DAYS."""
    now = datetime.now(timezone.utc)
    for sym, meta in list(position_meta.items()):
        if sym not in positions:
            position_meta.pop(sym, None)
            continue
        held_days = (now - meta["entry_time"]).days
        if held_days >= MAX_HOLD_DAYS:
            qty = int(float(positions[sym].qty))
            exit_position(sym, qty, reason=f"max hold {held_days}d")


# -------------------------------------------------
#  MAIN SCAN LOOP
# -------------------------------------------------

def run_scan():
    log.info("-" * 60)
    log.info("Running scan...")

    positions = get_positions()
    n_open    = len(positions)
    pval      = portfolio_value()
    log.info(f"    Portfolio: ${pval:,.2f}  |  Positions: {n_open}/{MAX_POSITIONS}")

    # Trailing stops & max-hold
    if positions:
        ensure_trailing_stops(positions)
        enforce_max_hold(positions)

    # No room for new trades
    if n_open >= MAX_POSITIONS:
        log.info("    Max positions reached -- skipping entry scan")
        return

    # Get catalyst signals
    log.info("Fetching news catalysts...")
    watchlist = WATCHLIST if WATCHLIST else list(positions.keys())
    articles  = fetch_recent_news(watchlist, hours_back=6)
    scores    = score_news(articles)

    if not scores:
        log.info("    No catalyst signals found")
        return

    # Sort by strongest catalyst score
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    log.info(f"    Catalyst hits: {[f'{s}({sc})' for s, sc in ranked[:8]]}")

    # Screen each catalyst hit
    for symbol, cat_score in ranked:
        if symbol in positions:
            continue  # already holding
        if n_open >= MAX_POSITIONS:
            break

        price = get_latest_price(symbol)
        if price is None or not (MIN_STOCK_PRICE <= price <= MAX_STOCK_PRICE):
            continue

        log.info(f"  Screening {symbol} (catalyst score: {cat_score})...")
        signal = screen_ticker(symbol)

        if signal is None:
            log.info(f"     {symbol}: failed momentum screen")
            continue

        log.info(
            f"     {symbol}: price=${signal['price']:.2f}  "
            f"RSI={signal['rsi']:.0f}  relVol={signal['rel_vol']:.1f}x  "
            f"breakout={signal['breakout']}"
        )

        enter_position(symbol, signal["price"])
        position_meta[symbol] = {
            "entry_time": datetime.now(timezone.utc),
            "cat_score":  cat_score,
        }
        n_open += 1
        time.sleep(1)  # small delay between orders


# -------------------------------------------------
#  STARTUP SUMMARY
# -------------------------------------------------

def print_banner():
    acct = get_account()
    print("\n" + "=" * 60)
    print("  AGGRESSIVE MOMENTUM BOT -- PAPER TRADING")
    print("=" * 60)
    print(f"  Account:       {acct.id}")
    print(f"  Portfolio:     ${float(acct.portfolio_value):,.2f}")
    print(f"  Buying Power:  ${float(acct.buying_power):,.2f}")
    print(f"  Strategy:      News/Earnings -> Breakout Confirmation")
    print(f"  Position Size: {POSITION_SIZE_PCT*100:.0f}% per trade")
    print(f"  Max Positions: {MAX_POSITIONS}")
    print(f"  Trailing Stop: {TRAILING_STOP_PCT}%")
    print(f"  Max Hold:      {MAX_HOLD_DAYS} days")
    print(f"  Scan Interval: {SCAN_INTERVAL_SEC//60} min")
    print("=" * 60 + "\n")


# -------------------------------------------------
#  ENTRY POINT
# -------------------------------------------------

if __name__ == "__main__":
    print_banner()

    if API_KEY == "YOUR_PAPER_API_KEY":
        print("Set ALPACA_API_KEY and ALPACA_SECRET_KEY env vars before running!\n")
        print("   export ALPACA_API_KEY=your_key_here")
        print("   export ALPACA_SECRET_KEY=your_secret_here\n")
        exit(1)

    log.info("Bot started. Waiting for market open...")

    while True:
        try:
            if is_market_open():
                run_scan()
            else:
                clock    = trading_client.get_clock()
                next_open = clock.next_open
                now       = datetime.now(timezone.utc)
                wait_sec  = max(0, (next_open - now).total_seconds())
                log.info(
                    f"Market closed. Next open: {next_open.strftime('%Y-%m-%d %H:%M UTC')} "
                    f"({wait_sec/3600:.1f}h)"
                )
                time.sleep(min(1800, wait_sec + 60))
                continue

        except KeyboardInterrupt:
            log.info("Shutting down. Goodbye!")
            break
        except Exception as e:
            log.error(f"Unhandled error: {e}", exc_info=True)

        time.sleep(SCAN_INTERVAL_SEC)
