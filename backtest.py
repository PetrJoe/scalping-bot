import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import logging
from datetime import datetime, timezone, timedelta

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler()],
)

CONFIG = {
    "SYMBOL": "Volatility 50 Index",
    "ENTRY_TIMEFRAME": mt5.TIMEFRAME_M1,
    "TREND_TIMEFRAMES": [mt5.TIMEFRAME_M5, mt5.TIMEFRAME_M15],
    "FAST_EMA": 9,
    "SLOW_EMA": 21,
    "TREND_EMA": 50,
    "RSI_PERIOD": 14,
    "RSI_FAST_PERIOD": 7,
    "ATR_PERIOD": 14,
    "BB_PERIOD": 20,
    "BB_STD": 2.0,
    "MACD_FAST": 12,
    "MACD_SLOW": 26,
    "MACD_SIGNAL": 9,
    "STOCH_K": 14,
    "STOCH_D": 3,
    "BUY_RSI_MIN": 45,
    "BUY_RSI_MAX": 80,
    "SELL_RSI_MIN": 20,
    "SELL_RSI_MAX": 55,
    "ATR_SL_MULTIPLIER": 1.5,
    "REWARD_RISK": 1.5,
    "MAGIC": 20261208,
    "LOT_SIZE": 1.0,
    "MIN_TREND_STRENGTH": 0.6,
    "ATR_MIN_PERCENTILE": 20,
    "ATR_MAX_PERCENTILE": 90,
    "COOLDOWN_SECONDS": 300,
    "MAX_DAILY_LOSS_PERCENT": 1.0,
    "MAX_TRADES_PER_DAY": 5,
}


def calculate_indicators(df):
    df = df.copy()
    df["ema_fast"] = df["close"].ewm(span=CONFIG["FAST_EMA"], adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=CONFIG["SLOW_EMA"], adjust=False).mean()
    df["ema_trend"] = df["close"].ewm(span=CONFIG["TREND_EMA"], adjust=False).mean()

    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / CONFIG["RSI_PERIOD"], adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / CONFIG["RSI_PERIOD"], adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))

    avg_gain_fast = gain.ewm(alpha=1 / CONFIG["RSI_FAST_PERIOD"], adjust=False).mean()
    avg_loss_fast = loss.ewm(alpha=1 / CONFIG["RSI_FAST_PERIOD"], adjust=False).mean()
    rs_fast = avg_gain_fast / avg_loss_fast.replace(0, np.nan)
    df["rsi_fast"] = 100 - (100 / (1 + rs_fast))

    previous_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - previous_close).abs(),
        (df["low"] - previous_close).abs(),
    ], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / CONFIG["ATR_PERIOD"], adjust=False).mean()

    df["bb_middle"] = df["close"].rolling(window=CONFIG["BB_PERIOD"]).mean()
    bb_std = df["close"].rolling(window=CONFIG["BB_PERIOD"]).std()
    df["bb_upper"] = df["bb_middle"] + bb_std * CONFIG["BB_STD"]
    df["bb_lower"] = df["bb_middle"] - bb_std * CONFIG["BB_STD"]

    ema_fast_macd = df["close"].ewm(span=CONFIG["MACD_FAST"], adjust=False).mean()
    ema_slow_macd = df["close"].ewm(span=CONFIG["MACD_SLOW"], adjust=False).mean()
    df["macd"] = ema_fast_macd - ema_slow_macd
    df["macd_signal"] = df["macd"].ewm(span=CONFIG["MACD_SIGNAL"], adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    low_min = df["low"].rolling(window=CONFIG["STOCH_K"]).min()
    high_max = df["high"].rolling(window=CONFIG["STOCH_K"]).max()
    df["stoch_k"] = (
        (df["close"] - low_min) / (high_max - low_min).replace(0, np.nan)
    ) * 100
    df["stoch_d"] = df["stoch_k"].rolling(window=CONFIG["STOCH_D"]).mean()
    return df


def atr_percentile_ok(df):
    atr_series = df["atr"].dropna().iloc[:-1].tail(500)
    if len(atr_series) < 50:
        return False
    current_atr = float(atr_series.iloc[-1])
    low = float(atr_series.quantile(CONFIG["ATR_MIN_PERCENTILE"] / 100.0))
    high = float(atr_series.quantile(CONFIG["ATR_MAX_PERCENTILE"] / 100.0))
    return low <= current_atr <= high


def trend_alignment(trend_dfs):
    if not trend_dfs or len(trend_dfs) != len(CONFIG["TREND_TIMEFRAMES"]):
        return 0, 0
    bullish_count = 0
    bearish_count = 0
    for df in trend_dfs:
        if df is None or len(df) < CONFIG["TREND_EMA"]:
            return 0, 0
        last = df.iloc[-2]
        if not np.isfinite(last["close"]) or not np.isfinite(last["ema_trend"]):
            return 0, 0
        if last["close"] > last["ema_trend"]:
            bullish_count += 1
        elif last["close"] < last["ema_trend"]:
            bearish_count += 1
    total = bullish_count + bearish_count
    if total == 0:
        return 0, 0
    direction = 0
    strength = 0.0
    if bullish_count > bearish_count:
        direction = 1
        strength = bullish_count / total
    elif bearish_count > bullish_count:
        direction = -1
        strength = bearish_count / total
    return direction, strength


def generate_signal(entry_df, trend_dfs):
    trend_direction, trend_strength = trend_alignment(trend_dfs)
    last = entry_df.iloc[-2]
    previous = entry_df.iloc[-3]

    required = [
        last["ema_fast"], last["ema_slow"], last["ema_trend"], last["rsi"],
        last["rsi_fast"], last["atr"], last["bb_upper"], last["bb_lower"],
        last["macd"], last["macd_signal"], last["macd_hist"],
        last["stoch_k"], last["stoch_d"],
    ]
    if not np.isfinite(required).all():
        return None

    atr = float(last["atr"])
    close = float(last["close"])
    ema_fast = float(last["ema_fast"])
    ema_slow = float(last["ema_slow"])
    rsi = float(last["rsi"])
    rsi_fast = float(last["rsi_fast"])
    bb_upper = float(last["bb_upper"])
    bb_lower = float(last["bb_lower"])
    macd = float(last["macd"])
    macd_signal = float(last["macd_signal"])
    macd_hist = float(last["macd_hist"])
    stoch_k = float(last["stoch_k"])
    stoch_d = float(last["stoch_d"])
    ema_trend = float(last["ema_trend"])

    prev_ema_fast = float(previous["ema_fast"])
    prev_ema_slow = float(previous["ema_slow"])

    bullish_cross = prev_ema_fast <= prev_ema_slow and ema_fast > ema_slow
    bearish_cross = prev_ema_fast >= prev_ema_slow and ema_fast < ema_slow

    macd_bullish = macd > macd_signal and macd_hist > 0
    macd_bearish = macd < macd_signal and macd_hist < 0

    stoch_bullish_cross = (
        previous["stoch_k"] <= previous["stoch_d"] and stoch_k > stoch_d
    )
    stoch_bearish_cross = (
        previous["stoch_k"] >= previous["stoch_d"] and stoch_k < stoch_d
    )

    reclaimed_bb_lower = previous["close"] <= previous["bb_lower"] and close > bb_lower
    reclaimed_bb_upper = previous["close"] >= previous["bb_upper"] and close < bb_upper

    momentum_buy = (
        (bullish_cross or (macd_bullish and macd_hist > previous["macd_hist"])
         or stoch_bullish_cross)
        and max(CONFIG["BUY_RSI_MIN"], 50) <= rsi <= min(CONFIG["BUY_RSI_MAX"], 70)
        and close > ema_trend
        and ema_fast > ema_slow
    )
    momentum_sell = (
        (bearish_cross or (macd_bearish and macd_hist < previous["macd_hist"])
         or stoch_bearish_cross)
        and max(CONFIG["SELL_RSI_MIN"], 30) <= rsi <= min(CONFIG["SELL_RSI_MAX"], 50)
        and close < ema_trend
        and ema_fast < ema_slow
    )

    mean_reversion_buy = (
        rsi_fast < 40 and reclaimed_bb_lower and trend_direction > 0
    )
    mean_reversion_sell = (
        rsi_fast > 60 and reclaimed_bb_upper and trend_direction < 0
    )

    strong_alignment = trend_strength >= CONFIG["MIN_TREND_STRENGTH"]
    buy = (
        (momentum_buy or mean_reversion_buy)
        and atr_percentile_ok(entry_df)
        and trend_direction == 1
        and strong_alignment
    )
    sell = (
        (momentum_sell or mean_reversion_sell)
        and atr_percentile_ok(entry_df)
        and trend_direction == -1
        and strong_alignment
    )

    if buy:
        return {"direction": "BUY", "atr": atr, "close": close, "strength": trend_strength}
    if sell:
        return {"direction": "SELL", "atr": atr, "close": close, "strength": trend_strength}
    return None


def calculate_stops(order_type, entry, atr):
    stop_distance = atr * CONFIG["ATR_SL_MULTIPLIER"]
    take_profit_distance = stop_distance * CONFIG["REWARD_RISK"]
    if order_type == "BUY":
        return entry - stop_distance, entry + take_profit_distance
    return entry + stop_distance, entry - take_profit_distance


def fetch_mt5_history(symbol, timeframe, from_date, to_date):
    if not mt5.initialize():
        logging.warning("MT5 initialize failed")
        return None
    try:
        utc_from = datetime(from_date.year, from_date.month, from_date.day, tzinfo=timezone.utc)
        utc_to = datetime(to_date.year, to_date.month, to_date.day, tzinfo=timezone.utc)
        rates = mt5.copy_rates_range(symbol, timeframe, utc_from, utc_to)
        if rates is None or len(rates) == 0:
            return None
        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        return df
    finally:
        mt5.shutdown()


def load_csv_history(path, timeframe_minutes=1):
    df = pd.read_csv(path, parse_dates=["time"])
    required = {"time", "open", "high", "low", "close", "tick_volume"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {required}")
    df = df.sort_values("time").reset_index(drop=True)
    df = df.rename(columns={"tick_volume": "volume"})
    return df


def fetch_history(symbol, timeframe, from_date, to_date, csv_path=None):
    if csv_path:
        logging.info(f"Loading history from CSV: {csv_path}")
        return load_csv_history(csv_path)
    logging.info(f"Fetching MT5 history {from_date} -> {to_date}")
    return fetch_mt5_history(symbol, timeframe, from_date, to_date)


def resample_trend(df, minutes):
    df = df.set_index("time")
    rule = f"{minutes}min"
    agg = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    trend = df.resample(rule).agg(agg).dropna().reset_index()
    return calculate_indicators(trend)


def run_backtest(entry_df, trend_dfs_by_tf, initial_balance=10000.0):
    entry_df = calculate_indicators(entry_df).reset_index(drop=True)
    trend_dfs = [calculate_indicators(df).reset_index(drop=True) for df in trend_dfs_by_tf]

    balance = initial_balance
    equity = initial_balance
    position = None
    trades = []
    equity_curve = []
    last_entry_time = None
    trades_today = 0
    current_date = None
    daily_start_balance = initial_balance

    for i in range(CONFIG["TREND_EMA"], len(entry_df) - 1):
        row = entry_df.iloc[i]
        t = row["time"]

        # daily trade counter reset
        if current_date is None or t.date() != current_date:
            current_date = t.date()
            trades_today = 0
            daily_start_balance = balance

        if position is not None:
            high = float(row["high"])
            low = float(row["low"])
            sl = position["sl"]
            tp = position["tp"]
            exit_price = None
            exit_reason = None
            if position["direction"] == "BUY":
                if low <= sl:
                    exit_price, exit_reason = sl, "SL"
                elif high >= tp:
                    exit_price, exit_reason = tp, "TP"
            else:
                if high >= sl:
                    exit_price, exit_reason = sl, "SL"
                elif low <= tp:
                    exit_price, exit_reason = tp, "TP"
            if exit_price is not None:
                pnl = (exit_price - position["entry"]) * position["volume"]
                if position["direction"] == "SELL":
                    pnl = -pnl
                balance += pnl
                trades.append({
                    **position,
                    "exit_price": exit_price,
                    "exit_reason": exit_reason,
                    "pnl": pnl,
                    "balance_after": balance,
                })
                position = None
                continue

        # no position: evaluate signal using history up to i
        if balance <= daily_start_balance * (
            1 - CONFIG["MAX_DAILY_LOSS_PERCENT"] / 100
        ):
            continue
        if trades_today >= CONFIG["MAX_TRADES_PER_DAY"]:
            continue
        entry_hist = entry_df.iloc[: i + 1]
        trend_hists = []
        for tf_df in trend_dfs:
            end = tf_df["time"].searchsorted(t, side="right")
            if end > 0:
                trend_hists.append(tf_df.iloc[max(0, end - 51):end])
            else:
                trend_hists.append(None)
        if any(tf is None or len(tf) == 0 for tf in trend_hists):
            continue

        # build mini dfs for signal
        signal_entry = entry_hist
        signal_trends = trend_hists
        signal = generate_signal(signal_entry, signal_trends)

        if signal is not None and position is None:
            # cooldown check
            if (
                last_entry_time is not None
                and (t - last_entry_time).total_seconds()
                < CONFIG["COOLDOWN_SECONDS"]
            ):
                continue
            # max trades per day
            if trades_today >= CONFIG["MAX_TRADES_PER_DAY"]:
                continue
            entry_price = float(row["open"])
            sl, tp = calculate_stops(signal["direction"], entry_price, signal["atr"])
            volume = CONFIG["LOT_SIZE"]
            position = {
                "direction": signal["direction"],
                "entry": entry_price,
                "sl": sl,
                "tp": tp,
                "volume": volume,
                "entry_time": row["time"],
            }
            last_entry_time = t
            trades_today += 1
            high = float(row["high"])
            low = float(row["low"])
            exit_price = None
            exit_reason = None
            if position["direction"] == "BUY":
                if low <= sl:
                    exit_price, exit_reason = sl, "SL"
                elif high >= tp:
                    exit_price, exit_reason = tp, "TP"
            else:
                if high >= sl:
                    exit_price, exit_reason = sl, "SL"
                elif low <= tp:
                    exit_price, exit_reason = tp, "TP"
            if exit_price is not None:
                pnl = (exit_price - entry_price) * volume
                if position["direction"] == "SELL":
                    pnl = -pnl
                balance += pnl
                trades.append({
                    **position,
                    "exit_price": exit_price,
                    "exit_reason": exit_reason,
                    "pnl": pnl,
                    "balance_after": balance,
                })
                position = None

        equity = balance
        equity_curve.append({"time": row["time"], "equity": equity})

    if position is not None:
        exit_price = float(entry_df.iloc[-1]["close"])
        pnl = (exit_price - position["entry"]) * position["volume"]
        if position["direction"] == "SELL":
            pnl = -pnl
        balance += pnl
        trades.append({
            **position,
            "exit_price": exit_price,
            "exit_reason": "END",
            "pnl": pnl,
            "balance_after": balance,
        })

    return {
        "initial_balance": initial_balance,
        "final_balance": balance,
        "total_return_pct": (balance / initial_balance - 1) * 100,
        "trade_count": len(trades),
        "winning_trades": sum(1 for t in trades if t["pnl"] > 0),
        "losing_trades": sum(1 for t in trades if t["pnl"] < 0),
        "trades": trades,
        "equity_curve": equity_curve,
    }


def main():
    symbol = CONFIG["SYMBOL"]
    to_date = datetime.now(timezone.utc)
    from_date = to_date - timedelta(days=180)

    csv_path = "volatility50_history.csv"
    try:
        import os
        use_csv = os.path.exists(csv_path)
    except Exception:
        use_csv = False

    df = fetch_history(symbol, CONFIG["ENTRY_TIMEFRAME"], from_date, to_date, csv_path if use_csv else None)
    if df is None or len(df) < 1000:
        logging.error("Insufficient history for backtest")
        return

    logging.info(f"Loaded {len(df)} candles from {df['time'].min()} to {df['time'].max()}")

    trend_dfs = []
    for tf in CONFIG["TREND_TIMEFRAMES"]:
        minutes = 5 if tf == mt5.TIMEFRAME_M5 else 15
        tf_df = resample_trend(df, minutes)
        trend_dfs.append(tf_df)
        logging.info(f"Trend {minutes}m: {len(tf_df)} bars")

    result = run_backtest(df, trend_dfs)
    logging.info("=== BACKTEST RESULTS ===")
    logging.info(f"Initial balance: {result['initial_balance']:.2f}")
    logging.info(f"Final balance: {result['final_balance']:.2f}")
    logging.info(f"Total return: {result['total_return_pct']:.2f}%")
    logging.info(f"Trades: {result['trade_count']} (wins: {result['winning_trades']}, losses: {result['losing_trades']})")

    trades_df = pd.DataFrame(result["trades"])
    if not trades_df.empty:
        trades_df.to_csv("backtest_trades.csv", index=False)
        equity_df = pd.DataFrame(result["equity_curve"])
        equity_df.to_csv("backtest_equity.csv", index=False)
        logging.info("Saved backtest_trades.csv and backtest_equity.csv")


if __name__ == "__main__":
    main()
