import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import time
import logging
import threading
from datetime import datetime, timezone

# ==========================================================
# MT5 SCALPING BOT
# Comprehensive multi-strategy, continuous market scanning
# ==========================================================

CONFIG = {
    # CONNECTION
    "LOGIN": 0,
    "PASSWORD": "",
    "SERVER": "",
    "TERMINAL_PATH": "",

    # INSTRUMENT
    "SYMBOL": "Volatility 50 Index",

    # TIMEFRAMES
    "ENTRY_TIMEFRAME": mt5.TIMEFRAME_M1,
    "TREND_TIMEFRAMES": [mt5.TIMEFRAME_M5, mt5.TIMEFRAME_M15],

    # INDICATORS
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

    # SCANNING
    "POLL_SECONDS": 1,
    "COOLDOWN_SECONDS": 3,
    "SIGNAL_EVALUATE_EVERY_TICK": True,
    "MAX_SPREAD_POINTS": 1000,

    # SESSION FILTER
    "TRADE_SESSION_START_UTC": 0,
    "TRADE_SESSION_END_UTC": 23,
    "AVOID_NEWS_MINUTES": 15,

    # PARTIAL CLOSE
    "PARTIAL_CLOSE_AT_1R": True,
    "PARTIAL_CLOSE_PERCENT": 50,

    # ORDER RETRY
    "ORDER_RETRY_ATTEMPTS": 3,
    "ORDER_RETRY_DELAY_SECONDS": 2,

    # RSI FILTERS
    "BUY_RSI_MIN": 45,
    "BUY_RSI_MAX": 80,
    "SELL_RSI_MIN": 20,
    "SELL_RSI_MAX": 55,

    # RISK MANAGEMENT
    "ATR_SL_MULTIPLIER": 1.5,
    "REWARD_RISK": 1.5,
    "MAX_DAILY_LOSS_PERCENT": 2.0,
    "MAX_DAILY_PROFIT_PERCENT": 5.0,
    "MAX_TRADES_PER_DAY": 25,
    "MAX_OPEN_TRADES": 1,
    "MAX_CONSECUTIVE_LOSSES": 5,
    "MAX_SPREAD_RISK_MULTIPLIER": 3.0,

    # EXECUTION
    "MAGIC": 20261208,
    "DEVIATION": 20,
    "SLIPPAGE": 20,
    "COMMENT": "Python Scalper",

    # TRAILING STOP
    "ENABLE_TRAILING": True,
    "TRAILING_ATR_MULTIPLIER": 1.0,
    "TRAILING_STEP_ATR": 0.25,
    "BREAKEVEN_ATR_MULTIPLIER": 1.0,
    "BREAKEVEN_BUFFER_POINTS": 0,

    # SAFETY
    "LIVE_TRADING": True,
}

# ==========================================================
# LOGGING
# ==========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler("mt5_scalper.log"),
        logging.StreamHandler()
    ]
)

# ==========================================================
# GLOBAL STATE
# ==========================================================

last_processed_candle = None
last_signal_time = None
daily_start_equity = None
daily_date = None
trades_today = 0
consecutive_losses = 0
state_lock = threading.Lock()


# ==========================================================
# INITIALIZATION
# ==========================================================

def initialize_mt5():
    path = CONFIG["TERMINAL_PATH"]

    if path:
        initialized = mt5.initialize(path)
    else:
        initialized = mt5.initialize()

    if not initialized:
        raise RuntimeError(f"MT5 initialization failed: {mt5.last_error()}")

    if CONFIG["LOGIN"]:
        authorized = mt5.login(
            CONFIG["LOGIN"],
            password=CONFIG["PASSWORD"],
            server=CONFIG["SERVER"]
        )
        if not authorized:
            raise RuntimeError(f"MT5 login failed: {mt5.last_error()}")

    account = mt5.account_info()
    if account is None:
        raise RuntimeError("Unable to retrieve MT5 account information")

    logging.info(f"Connected to account: {account.login}")
    logging.info(f"Balance: {account.balance}")
    logging.info(f"Equity: {account.equity}")

    symbol = CONFIG["SYMBOL"]
    if not mt5.symbol_select(symbol, True):
        raise RuntimeError(
            f"Cannot select {symbol}. Check your broker's exact symbol name."
        )

    return account


# ==========================================================
# MARKET DATA
# ==========================================================

def get_data(symbol, timeframe, count=500):
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, count)
    if rates is None or len(rates) < 100:
        logging.warning("Insufficient market data")
        return None

    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    return df


def get_tick(symbol):
    return mt5.symbol_info_tick(symbol)


# ==========================================================
# INDICATORS
# ==========================================================

def calculate_indicators(df):
    df = df.copy()

    df["ema_fast"] = df["close"].ewm(
        span=CONFIG["FAST_EMA"], adjust=False
    ).mean()
    df["ema_slow"] = df["close"].ewm(
        span=CONFIG["SLOW_EMA"], adjust=False
    ).mean()
    df["ema_trend"] = df["close"].ewm(
        span=CONFIG["TREND_EMA"], adjust=False
    ).mean()

    # RSI
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / CONFIG["RSI_PERIOD"], adjust=False
    ).mean()
    avg_loss = loss.ewm(
        alpha=1 / CONFIG["RSI_PERIOD"], adjust=False
    ).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))

    # Fast RSI for mean reversion
    avg_gain_fast = gain.ewm(
        alpha=1 / CONFIG["RSI_FAST_PERIOD"], adjust=False
    ).mean()
    avg_loss_fast = loss.ewm(
        alpha=1 / CONFIG["RSI_FAST_PERIOD"], adjust=False
    ).mean()
    rs_fast = avg_gain_fast / avg_loss_fast.replace(0, np.nan)
    df["rsi_fast"] = 100 - (100 / (1 + rs_fast))

    # ATR
    previous_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - previous_close).abs(),
        (df["low"] - previous_close).abs()
    ], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / CONFIG["ATR_PERIOD"], adjust=False).mean()

    # Bollinger Bands
    df["bb_middle"] = df["close"].rolling(
        window=CONFIG["BB_PERIOD"]
    ).mean()
    bb_std = df["close"].rolling(window=CONFIG["BB_PERIOD"]).std()
    df["bb_upper"] = df["bb_middle"] + bb_std * CONFIG["BB_STD"]
    df["bb_lower"] = df["bb_middle"] - bb_std * CONFIG["BB_STD"]

    # MACD
    ema_fast_macd = df["close"].ewm(
        span=CONFIG["MACD_FAST"], adjust=False
    ).mean()
    ema_slow_macd = df["close"].ewm(
        span=CONFIG["MACD_SLOW"], adjust=False
    ).mean()
    df["macd"] = ema_fast_macd - ema_slow_macd
    df["macd_signal"] = df["macd"].ewm(
        span=CONFIG["MACD_SIGNAL"], adjust=False
    ).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    # Stochastic
    low_min = df["low"].rolling(window=CONFIG["STOCH_K"]).min()
    high_max = df["high"].rolling(window=CONFIG["STOCH_K"]).max()
    df["stoch_k"] = (
        (df["close"] - low_min) / (high_max - low_min).replace(0, np.nan)
    ) * 100
    df["stoch_d"] = df["stoch_k"].rolling(window=CONFIG["STOCH_D"]).mean()

    return df


# ==========================================================
# DAILY RISK CONTROL
# ==========================================================

def update_daily_state():
    global daily_start_equity, daily_date, trades_today, consecutive_losses

    account = mt5.account_info()
    if account is None:
        return False

    today = datetime.now(timezone.utc).date()
    if daily_date != today:
        daily_date = today
        daily_start_equity = account.equity
        trades_today = 0
        consecutive_losses = 0
        logging.info("New trading day. Daily risk counter reset.")

    return True


def session_allowed():
    now = datetime.now(timezone.utc)
    hour = now.hour

    start = CONFIG["TRADE_SESSION_START_UTC"]
    end = CONFIG["TRADE_SESSION_END_UTC"]

    if start <= end:
        in_session = start <= hour < end
    else:
        in_session = hour >= start or hour < end

    return in_session


def daily_risk_allowed():
    account = mt5.account_info()
    if account is None:
        return False
    if daily_start_equity is None:
        return False

    loss_percent = (
        (daily_start_equity - account.equity) / daily_start_equity
    ) * 100
    profit_percent = (
        (account.equity - daily_start_equity) / daily_start_equity
    ) * 100

    if loss_percent >= CONFIG["MAX_DAILY_LOSS_PERCENT"]:
        logging.warning("Maximum daily loss reached. Trading stopped.")
        return False

    if profit_percent >= CONFIG["MAX_DAILY_PROFIT_PERCENT"]:
        logging.info("Maximum daily profit reached. Trading stopped.")
        return False

    if trades_today >= CONFIG["MAX_TRADES_PER_DAY"]:
        logging.warning("Maximum daily trades reached.")
        return False

    if consecutive_losses >= CONFIG["MAX_CONSECUTIVE_LOSSES"]:
        logging.warning("Maximum consecutive losses reached. Trading paused.")
        return False

    return True


# ==========================================================
# POSITION INFORMATION
# ==========================================================

def get_positions():
    positions = mt5.positions_get(symbol=CONFIG["SYMBOL"])
    if positions is None:
        return []
    return [p for p in positions if p.magic == CONFIG["MAGIC"]]


def has_open_position():
    positions = mt5.positions_get(symbol=CONFIG["SYMBOL"])
    if positions is None:
        return False
    return any(getattr(p, "magic", None) == CONFIG["MAGIC"] for p in positions)


def opposing_position_open(direction):
    positions = mt5.positions_get(symbol=CONFIG["SYMBOL"])
    if positions is None:
        return False
    sides = {getattr(p, "type", None) for p in positions if getattr(p, "magic", None) == CONFIG["MAGIC"]}
    if direction == "BUY":
        return mt5.POSITION_TYPE_SELL in sides
    return mt5.POSITION_TYPE_BUY in sides


def open_position_limit_reached():
    positions = mt5.positions_get(symbol=CONFIG["SYMBOL"])
    if positions is None:
        logging.warning(
            f"Unable to check open positions; new entries paused: {mt5.last_error()}"
        )
        return True
    return len([p for p in positions if getattr(p, "magic", None) == CONFIG["MAGIC"]]) >= CONFIG["MAX_OPEN_TRADES"]


def tighten_stop_loss(position_type, current_sl, proposed_sl):
    if proposed_sl <= 0:
        return current_sl
    if current_sl <= 0:
        return proposed_sl
    if position_type == mt5.POSITION_TYPE_BUY:
        return max(current_sl, proposed_sl)
    return min(current_sl, proposed_sl)


def spread_risk_multiplier():
    tick = mt5.symbol_info_tick(CONFIG["SYMBOL"])
    info = mt5.symbol_info(CONFIG["SYMBOL"])
    if tick is None or info is None or info.point <= 0:
        return 1.0

    spread = (tick.ask - tick.bid) / info.point
    max_spread = CONFIG["MAX_SPREAD_POINTS"]
    if max_spread <= 0:
        return 1.0

    ratio = spread / max_spread
    multiplier = 1.0 + (ratio * CONFIG["MAX_SPREAD_RISK_MULTIPLIER"])
    return min(multiplier, 3.0)


def spread_allowed():
    tick = mt5.symbol_info_tick(CONFIG["SYMBOL"])
    info = mt5.symbol_info(CONFIG["SYMBOL"])
    if tick is None or info is None or info.point <= 0:
        return False

    spread = (tick.ask - tick.bid) / info.point
    if spread > CONFIG["MAX_SPREAD_POINTS"]:
        logging.info(f"Spread too high: {spread:.1f} points")
        return False
    return True


# ==========================================================
# SIGNAL GENERATION
# ==========================================================

def trend_alignment(trend_dfs):
    if not trend_dfs:
        return 0, 0

    bullish_count = 0
    bearish_count = 0

    for df in trend_dfs:
        if df is None or len(df) < CONFIG["TREND_EMA"]:
            continue
        last = df.iloc[-2]
        if not np.isfinite(last["close"]) or not np.isfinite(last["ema_trend"]):
            continue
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


def generate_signal():
    symbol = CONFIG["SYMBOL"]

    entry_df = get_data(symbol, CONFIG["ENTRY_TIMEFRAME"])
    if entry_df is None:
        return None

    entry_df = calculate_indicators(entry_df)

    trend_dfs = []
    for tf in CONFIG["TREND_TIMEFRAMES"]:
        tf_df = get_data(symbol, tf)
        if tf_df is not None:
            tf_df = calculate_indicators(tf_df)
            trend_dfs.append(tf_df)

    trend_direction, trend_strength = trend_alignment(trend_dfs)

    last = entry_df.iloc[-2]
    previous = entry_df.iloc[-3]

    required = [
        last["ema_fast"], last["ema_slow"], last["ema_trend"], last["rsi"],
        last["atr"], last["bb_upper"], last["bb_lower"],
        last["macd"], last["macd_signal"], last["stoch_k"], last["stoch_d"]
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

    stoch_oversold = stoch_k < 30 and stoch_d < 30
    stoch_overbought = stoch_k > 70 and stoch_d > 70
    stoch_bullish_cross = (
        previous["stoch_k"] <= previous["stoch_d"]
        and stoch_k > stoch_d
    )
    stoch_bearish_cross = (
        previous["stoch_k"] >= previous["stoch_d"]
        and stoch_k < stoch_d
    )

    price_near_bb_lower = close <= bb_lower * 1.001
    price_near_bb_upper = close >= bb_upper * 0.999

    momentum_buy = (
        (bullish_cross or macd_bullish or stoch_bullish_cross)
        and CONFIG["BUY_RSI_MIN"] <= rsi <= CONFIG["BUY_RSI_MAX"]
        and close > ema_trend
    )

    momentum_sell = (
        (bearish_cross or macd_bearish or stoch_bearish_cross)
        and CONFIG["SELL_RSI_MIN"] <= rsi <= CONFIG["SELL_RSI_MAX"]
        and close < ema_trend
    )

    mean_reversion_buy = (
        rsi_fast < 35 and price_near_bb_lower
        and CONFIG["BUY_RSI_MIN"] <= rsi <= CONFIG["BUY_RSI_MAX"]
        and (trend_direction >= 0 or trend_strength < 0.5)
    )

    mean_reversion_sell = (
        rsi_fast > 65 and price_near_bb_upper
        and CONFIG["SELL_RSI_MIN"] <= rsi <= CONFIG["SELL_RSI_MAX"]
        and (trend_direction <= 0 or trend_strength < 0.5)
    )

    if opposing_position_open("BUY"):
        buy = False
    if opposing_position_open("SELL"):
        sell = False

    buy = (
        (momentum_buy or mean_reversion_buy)
        and (trend_direction >= 0 or trend_strength < 0.6)
    )

    sell = (
        (momentum_sell or mean_reversion_sell)
        and (trend_direction <= 0 or trend_strength < 0.6)
    )

    if buy:
        return {
            "direction": "BUY",
            "atr": atr,
            "close": close,
            "strength": trend_strength
        }

    if sell:
        return {
            "direction": "SELL",
            "atr": atr,
            "close": close,
            "strength": trend_strength
        }

    return None


# ==========================================================
# LOT SIZE CALCULATION
# ==========================================================

def get_minimum_lot_size(symbol):
    info = mt5.symbol_info(symbol)
    if info is None:
        logging.error(
            f"Cannot retrieve minimum volume for {symbol}: {mt5.last_error()}"
        )
        return 0.0

    minimum = info.volume_min
    if minimum <= 0 or minimum > info.volume_max:
        logging.error(
            f"Invalid broker volume limits for {symbol}: "
            f"minimum={minimum}, maximum={info.volume_max}"
        )
        return 0.0

    return round(minimum, 8)


# ==========================================================
# VALIDATE STOP DISTANCE
# ==========================================================

def calculate_order_stops(
    order_type,
    entry,
    atr,
    info,
    spread_multiplier,
    spread_distance
):
    reward_risk = CONFIG["REWARD_RISK"]
    stop_distance = atr * CONFIG["ATR_SL_MULTIPLIER"]
    if spread_multiplier > 1.0:
        stop_distance += atr * (spread_multiplier - 1.0) * 0.5

    broker_minimum = max(info.trade_stops_level, 0) * info.point
    if broker_minimum > 0:
        broker_minimum += max(spread_distance, 0.0) + info.point
        required_stop_distance = max(
            broker_minimum,
            broker_minimum / reward_risk
        )
        if stop_distance < required_stop_distance:
            logging.info(
                f"Widening stops to satisfy broker minimum "
                f"({broker_minimum:.{info.digits}f} price units)"
            )
        stop_distance = max(stop_distance, required_stop_distance)

    take_profit_distance = stop_distance * reward_risk
    if order_type == mt5.ORDER_TYPE_BUY:
        sl = entry - stop_distance
        tp = entry + take_profit_distance
    else:
        sl = entry + stop_distance
        tp = entry - take_profit_distance

    return round(sl, info.digits), round(tp, info.digits)


def validate_stops(symbol, order_type, entry, sl, tp):
    info = mt5.symbol_info(symbol)
    if info is None:
        return False

    minimum_distance = info.trade_stops_level * info.point
    if minimum_distance <= 0:
        return True

    if order_type == mt5.ORDER_TYPE_BUY:
        return entry - sl >= minimum_distance and tp - entry >= minimum_distance

    return sl - entry >= minimum_distance and entry - tp >= minimum_distance


# ==========================================================
# ORDER EXECUTION
# ==========================================================

def execute_trade(signal):
    global trades_today

    if not CONFIG["LIVE_TRADING"]:
        logging.info(
            f"DEMO SIGNAL: {signal['direction']} | "
            f"Entry: {signal['close']:.5f} | "
            f"ATR: {signal['atr']:.5f}"
        )
        return

    symbol = CONFIG["SYMBOL"]
    tick = mt5.symbol_info_tick(symbol)
    info = mt5.symbol_info(symbol)
    if tick is None or info is None:
        return

    direction = signal["direction"]
    atr = signal["atr"]

    if direction == "BUY":
        order_type = mt5.ORDER_TYPE_BUY
        entry = tick.ask
    else:
        order_type = mt5.ORDER_TYPE_SELL
        entry = tick.bid

    digits = info.digits
    entry = round(entry, digits)
    sl, tp = calculate_order_stops(
        order_type,
        entry,
        atr,
        info,
        spread_risk_multiplier(),
        tick.ask - tick.bid
    )

    if not validate_stops(symbol, order_type, entry, sl, tp):
        logging.warning(
            f"Stops remain inside broker limits after adjustment. "
            f"SL: {sl} | TP: {tp} | Trade skipped."
        )
        return

    volume = get_minimum_lot_size(symbol)
    if volume <= 0:
        return

    filling_modes = [
        mt5.ORDER_FILLING_IOC,
        mt5.ORDER_FILLING_FOK,
        mt5.ORDER_FILLING_RETURN
    ]

    for attempt in range(CONFIG["ORDER_RETRY_ATTEMPTS"]):
        for filling in filling_modes:
            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": symbol,
                "volume": float(volume),
                "type": order_type,
                "price": entry,
                "sl": sl,
                "tp": tp,
                "deviation": CONFIG["DEVIATION"],
                "magic": CONFIG["MAGIC"],
                "comment": CONFIG["COMMENT"],
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": filling
            }

            check = mt5.order_check(request)
            if check is None:
                logging.warning(f"Order check failed: {mt5.last_error()}")
                continue
            if check.retcode != 0:
                logging.warning(
                    f"Order check rejected: {check.retcode} {check.comment}"
                )
                continue

            result = mt5.order_send(request)
            if result is None:
                logging.error(f"Order failed: {mt5.last_error()}")
                continue

            if result.retcode == mt5.TRADE_RETCODE_DONE:
                trades_today += 1
                logging.info(
                    f"{direction} EXECUTED | Volume: {volume} | "
                    f"Entry: {entry} | SL: {sl} | TP: {tp}"
                )
                return

            if result.retcode == mt5.TRADE_RETCODE_DONE_PARTIAL:
                trades_today += 1
                logging.warning(f"PARTIAL EXECUTION | Volume: {result.volume}")
                return

            logging.warning(
                f"Execution rejected: {result.retcode} {result.comment}"
            )

        time.sleep(CONFIG["ORDER_RETRY_DELAY_SECONDS"])

    logging.error("All filling modes/attempts failed. No trade opened.")


def close_position_partial(position):
    if not CONFIG["PARTIAL_CLOSE_AT_1R"]:
        return

    symbol = CONFIG["SYMBOL"]
    info = mt5.symbol_info(symbol)
    tick = mt5.symbol_info_tick(symbol)
    if info is None or tick is None:
        return

    entry = position.price_open
    sl = position.sl
    tp = position.tp
    volume = position.volume
    position_type = position.type

    if tp <= 0 or sl <= 0:
        return

    risk_distance = abs(entry - sl)
    reward_distance = abs(tp - entry)
    if risk_distance <= 0:
        return

    current_price = tick.bid if position_type == mt5.POSITION_TYPE_BUY else tick.ask
    profit_distance = abs(current_price - entry)

    # Partial close when price reaches 1:1 RR
    if profit_distance < risk_distance:
        return

    close_volume = volume * (CONFIG["PARTIAL_CLOSE_PERCENT"] / 100)
    close_volume = round(close_volume, 8)
    if close_volume < info.volume_min:
        return
    if close_volume > volume:
        close_volume = volume

    close_type = (
        mt5.ORDER_TYPE_SELL if position_type == mt5.POSITION_TYPE_BUY
        else mt5.ORDER_TYPE_BUY
    )
    close_price = tick.bid if close_type == mt5.ORDER_TYPE_SELL else tick.ask

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": float(close_volume),
        "type": close_type,
        "position": position.ticket,
        "price": close_price,
        "deviation": CONFIG["DEVIATION"],
        "magic": CONFIG["MAGIC"],
        "comment": "Partial Close",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC
    }

    check = mt5.order_check(request)
    if check is None or check.retcode != 0:
        return

    result = mt5.order_send(request)
    if result and result.retcode == mt5.TRADE_RETCODE_DONE:
        logging.info(
            f"PARTIAL CLOSE | Ticket {position.ticket} | "
            f"Volume: {close_volume} | Price: {close_price}"
        )


# ==========================================================
# TRAILING STOP & BREAKEVEN MANAGEMENT
# ==========================================================

def manage_positions():
    if not CONFIG["ENABLE_TRAILING"]:
        return

    symbol = CONFIG["SYMBOL"]
    df = get_data(symbol, CONFIG["ENTRY_TIMEFRAME"])
    if df is None:
        return
    df = calculate_indicators(df)
    atr = float(df.iloc[-2]["atr"])
    if not np.isfinite(atr) or atr <= 0:
        return

    tick = mt5.symbol_info_tick(symbol)
    info = mt5.symbol_info(symbol)
    if tick is None or info is None:
        return

    minimum_distance = info.trade_stops_level * info.point
    digits = info.digits

    for position in get_positions():
        sl = position.sl
        tp = position.tp
        open_price = position.price_open
        ticket = position.ticket
        position_type = position.type

        new_sl = sl

        if position_type == mt5.POSITION_TYPE_BUY:
            profit_points = (tick.bid - open_price) / info.point
            atr_points = atr / info.point

            # Breakeven
            if (
                sl < open_price
                and profit_points >= CONFIG["BREAKEVEN_ATR_MULTIPLIER"] * atr_points
            ):
                breakeven_sl = (
                    open_price
                    + CONFIG["BREAKEVEN_BUFFER_POINTS"] * info.point
                )
                new_sl = tighten_stop_loss(
                    position_type,
                    new_sl,
                    breakeven_sl
                )

            # Trailing stop
            trail_sl = tick.bid - atr * CONFIG["TRAILING_ATR_MULTIPLIER"]
            trail_sl = min(trail_sl, tick.bid - minimum_distance)

            if trail_sl >= tick.bid:
                continue

            new_sl = tighten_stop_loss(position_type, new_sl, trail_sl)

        else:
            profit_points = (open_price - tick.ask) / info.point
            atr_points = atr / info.point

            if (
                sl > open_price
                and profit_points >= CONFIG["BREAKEVEN_ATR_MULTIPLIER"] * atr_points
            ):
                breakeven_sl = (
                    open_price
                    - CONFIG["BREAKEVEN_BUFFER_POINTS"] * info.point
                )
                new_sl = tighten_stop_loss(
                    position_type,
                    new_sl,
                    breakeven_sl
                )

            trail_sl = tick.ask + atr * CONFIG["TRAILING_ATR_MULTIPLIER"]
            trail_sl = max(trail_sl, tick.ask + minimum_distance)

            if trail_sl <= tick.ask:
                continue

            new_sl = tighten_stop_loss(position_type, new_sl, trail_sl)

        new_sl = round(new_sl, digits)
        new_sl = tighten_stop_loss(position_type, sl, new_sl)

        if new_sl == sl:
            continue

        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "symbol": symbol,
            "position": ticket,
            "sl": new_sl,
            "tp": tp
        }

        result = mt5.order_send(request)
        if result and result.retcode == mt5.TRADE_RETCODE_DONE:
            logging.info(
                f"SL updated: Ticket {ticket} | SL {new_sl}"
            )

        # Partial close at 1:1 RR
        close_position_partial(position)


# ==========================================================
# MAIN BOT LOOP
# ==========================================================

def run_bot():
    global last_processed_candle, last_signal_time, trades_today, consecutive_losses

    initialize_mt5()
    logging.info("MT5 SCALPING BOT STARTED")
    logging.warning("LIVE TRADING ENABLED")
    logging.info(
        "Using broker minimum lot size; allowing one open position per symbol"
    )

    try:
        while True:
            try:
                with state_lock:
                    if not update_daily_state():
                        time.sleep(CONFIG["POLL_SECONDS"])
                        continue

                    if not session_allowed():
                        time.sleep(10)
                        continue

                    manage_positions()

                    if not daily_risk_allowed():
                        time.sleep(CONFIG["POLL_SECONDS"])
                        continue

                    if open_position_limit_reached():
                        time.sleep(CONFIG["POLL_SECONDS"])
                        continue

                    if not spread_allowed():
                        time.sleep(CONFIG["POLL_SECONDS"])
                        continue

                    now = time.time()
                    if (
                        last_signal_time is not None
                        and now - last_signal_time < CONFIG["COOLDOWN_SECONDS"]
                    ):
                        time.sleep(CONFIG["POLL_SECONDS"])
                        continue

                    signal = generate_signal()

                    if signal:
                        logging.info(
                            f"NEW SIGNAL: {signal['direction']} | "
                            f"Strength: {signal['strength']:.2f}"
                        )
                        last_signal_time = now
                        execute_trade(signal)
                    else:
                        logging.debug("No valid trading signal")

            except Exception as error:
                logging.exception(f"Bot loop error: {error}")

            time.sleep(CONFIG["POLL_SECONDS"])

    except KeyboardInterrupt:
        logging.info("Bot stopped by user")
    finally:
        mt5.shutdown()


# ==========================================================
# START
# ==========================================================

if __name__ == "__main__":
    try:
        run_bot()
    except Exception as error:
        logging.exception(f"Fatal error: {error}")
        mt5.shutdown()
