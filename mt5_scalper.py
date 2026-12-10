import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import time
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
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
    "COOLDOWN_SECONDS": 300,
    "MAX_SPREAD_POINTS": 1000,

    # SESSION FILTER
    "TRADE_SESSION_START_UTC": 0,
    "TRADE_SESSION_END_UTC": 23,
    "AVOID_NEWS_MINUTES": 15,

    # PARTIAL CLOSE
    "PARTIAL_CLOSE_AT_1R": False,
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
    "MAX_DAILY_LOSS_PERCENT": 1.0,
    "MAX_DAILY_PROFIT_PERCENT": 5.0,
    "MAX_TRADES_PER_DAY": 5,
    "MAX_OPEN_TRADES": 1,
    "MAX_SPREAD_RISK_MULTIPLIER": 3.0,
    "RISK_PER_TRADE_PERCENT": 0.25,
    "MAX_LOT_SIZE": 1.0,

    # SIGNAL FILTERS
    "MIN_TREND_STRENGTH": 0.6,
    "ATR_MIN_PERCENTILE": 20,
    "ATR_MAX_PERCENTILE": 90,

    # AGENT PIPELINE
    "MIN_AGENT_CONFIDENCE": 0.5,
    "AGENT_MIN_AGREEMENT": 1,
    "AGENT_WORKERS": 4,
    "BREAKOUT_LOOKBACK": 20,
    "BREAKOUT_ATR_BUFFER": 0.1,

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

SYMBOL_FILLING_FOK_FLAG = 1
SYMBOL_FILLING_IOC_FLAG = 2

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
state_lock = threading.Lock()
agent_pool = ThreadPoolExecutor(
    max_workers=CONFIG["AGENT_WORKERS"],
    thread_name_prefix="agent"
)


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
    global daily_start_equity, daily_date, trades_today

    account = mt5.account_info()
    if account is None:
        return False

    today = datetime.now(timezone.utc).date()
    if daily_date != today:
        daily_date = today
        daily_start_equity = account.equity
        trades_today = 0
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


def atr_percentile_ok(df):
    atr_series = df["atr"].dropna().tail(500)
    if len(atr_series) < 50:
        return False
    current_atr = float(atr_series.iloc[-1])
    low = float(atr_series.quantile(CONFIG["ATR_MIN_PERCENTILE"] / 100.0))
    high = float(atr_series.quantile(CONFIG["ATR_MAX_PERCENTILE"] / 100.0))
    return low <= current_atr <= high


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


# ==========================================================
# AGENT FRAMEWORK
# ==========================================================
#
# Trading is handled by a committee of single-purpose agents instead of one
# monolithic signal block:
#
#   market-analyst    collects candles and builds the indicator snapshot
#   momentum          votes on trend/momentum triggers
#   mean-reversion    votes on Bollinger reclaims against the trend
#   breakout          votes on range breakouts with ATR expansion
#   trend-filter      vetoes when the higher timeframes disagree
#   volatility-filter vetoes when ATR is outside the allowed band
#   signal-committee  runs the voting agents concurrently and tallies votes
#   risk-manager      vetoes on session, daily, exposure and spread limits
#   execution         validates a signal and hands it to the order routine
#   position-manager  applies breakeven, trailing stops and partial closes
#
# Every judging agent returns an AgentVerdict, which is logged with the
# decision, so a trade can be explained from the log alone. The market analyst
# only produces the shared snapshot the others read.


class AgentVerdict:
    """Structured outcome returned by every agent in the pipeline."""

    __slots__ = (
        "agent",
        "direction",
        "confidence",
        "approved",
        "reasons",
        "votes"
    )

    def __init__(
        self,
        agent,
        direction=None,
        confidence=0.0,
        approved=True,
        reasons=None,
        votes=None
    ):
        if direction not in (None, "BUY", "SELL"):
            raise ValueError(f"Invalid agent direction: {direction}")
        self.agent = agent
        self.direction = direction
        self.confidence = float(min(max(confidence, 0.0), 1.0))
        self.approved = bool(approved)
        self.reasons = [reason for reason in (reasons or []) if reason]
        self.votes = list(votes or [])

    def to_dict(self):
        return {
            "agent": self.agent,
            "direction": self.direction,
            "confidence": round(self.confidence, 3),
            "approved": self.approved,
            "reasons": list(self.reasons),
        }

    def __str__(self):
        state = "approved" if self.approved else "vetoed"
        return (
            f"{self.agent}={state}/"
            f"{self.direction or 'flat'}/{self.confidence:.2f}"
        )


class BaseAgent:
    """Every agent exposes a single entry point: evaluate(context)."""

    name = "agent"

    def evaluate(self, context):
        raise NotImplementedError

    def evaluate_safe(self, context):
        """Turn an agent crash into a veto instead of stopping the bot."""
        try:
            verdict = self.evaluate(context)
        except Exception as error:
            logging.exception(f"Agent {self.name} failed: {error}")
            return AgentVerdict(
                self.name,
                approved=False,
                reasons=[f"agent error: {error}"]
            )
        if not isinstance(verdict, AgentVerdict):
            return AgentVerdict(
                self.name,
                approved=False,
                reasons=["agent returned no verdict"]
            )
        return verdict


def format_agent_report(verdicts):
    if not verdicts:
        return "no agent votes"
    return " | ".join(str(verdict) for verdict in verdicts)


class MarketAnalystAgent:
    """Turns raw MT5 candles into the snapshot the other agents reason about."""

    name = "market-analyst"

    def analyse(self):
        symbol = CONFIG["SYMBOL"]

        entry_df = get_data(symbol, CONFIG["ENTRY_TIMEFRAME"])
        if entry_df is None:
            return None

        entry_df = calculate_indicators(entry_df)
        if len(entry_df) < 3:
            logging.debug("Not enough completed candles to analyse")
            return None

        candle_time = entry_df.iloc[-2]["time"]

        trend_dfs = []
        for timeframe in CONFIG["TREND_TIMEFRAMES"]:
            tf_df = get_data(symbol, timeframe)
            if tf_df is None:
                logging.debug("Trend data unavailable; retrying this candle")
                return None
            trend_dfs.append(calculate_indicators(tf_df))

        trend_direction, trend_strength = trend_alignment(trend_dfs)

        last = entry_df.iloc[-2]
        previous = entry_df.iloc[-3]

        required = [
            last["ema_fast"], last["ema_slow"], last["ema_trend"],
            last["rsi"], last["rsi_fast"], last["atr"], last["bb_upper"],
            last["bb_lower"], last["macd"], last["macd_signal"],
            last["macd_hist"], last["stoch_k"], last["stoch_d"]
        ]
        if not np.isfinite(required).all():
            logging.debug("Entry candle indicators incomplete; skipping")
            return None

        previous_required = [
            previous["ema_fast"], previous["ema_slow"],
            previous["stoch_k"], previous["stoch_d"], previous["close"],
            previous["bb_lower"], previous["bb_upper"],
            previous["macd_hist"]
        ]
        if not np.isfinite(previous_required).all():
            logging.debug("Previous candle indicators incomplete; skipping")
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
            previous["stoch_k"] <= previous["stoch_d"]
            and stoch_k > stoch_d
        )
        stoch_bearish_cross = (
            previous["stoch_k"] >= previous["stoch_d"]
            and stoch_k < stoch_d
        )

        reclaimed_bb_lower = (
            previous["close"] <= previous["bb_lower"] and close > bb_lower
        )
        reclaimed_bb_upper = (
            previous["close"] >= previous["bb_upper"] and close < bb_upper
        )

        momentum_buy = (
            (
                bullish_cross
                or (macd_bullish and macd_hist > previous["macd_hist"])
                or stoch_bullish_cross
            )
            and max(CONFIG["BUY_RSI_MIN"], 50)
            <= rsi <= min(CONFIG["BUY_RSI_MAX"], 70)
            and close > ema_trend
            and ema_fast > ema_slow
        )
        momentum_sell = (
            (
                bearish_cross
                or (macd_bearish and macd_hist < previous["macd_hist"])
                or stoch_bearish_cross
            )
            and max(CONFIG["SELL_RSI_MIN"], 30)
            <= rsi <= min(CONFIG["SELL_RSI_MAX"], 50)
            and close < ema_trend
            and ema_fast < ema_slow
        )

        return {
            "entry_df": entry_df,
            "candle_time": candle_time,
            "close": close,
            "atr": atr,
            "rsi": rsi,
            "rsi_fast": rsi_fast,
            "bb_upper": bb_upper,
            "bb_lower": bb_lower,
            "trend_direction": trend_direction,
            "trend_strength": trend_strength,
            "momentum_buy": momentum_buy,
            "momentum_sell": momentum_sell,
            "mean_reversion_buy": (
                rsi_fast < 40 and reclaimed_bb_lower and trend_direction > 0
            ),
            "mean_reversion_sell": (
                rsi_fast > 60 and reclaimed_bb_upper and trend_direction < 0
            ),
            "components": {
                "bullish_cross": bullish_cross,
                "bearish_cross": bearish_cross,
                "macd_bullish": macd_bullish,
                "macd_bearish": macd_bearish,
                "macd_hist": macd_hist,
                "prev_macd_hist": float(previous["macd_hist"]),
                "stoch_bullish_cross": stoch_bullish_cross,
                "stoch_bearish_cross": stoch_bearish_cross,
            },
        }


class MomentumAgent(BaseAgent):
    """Votes when an EMA, MACD or stochastic trigger fires with the trend."""

    name = "momentum"

    def evaluate(self, context):
        if context["momentum_buy"]:
            return self._vote("BUY", context["components"])
        if context["momentum_sell"]:
            return self._vote("SELL", context["components"])
        return AgentVerdict(
            self.name,
            confidence=0.0,
            reasons=["no momentum trigger"]
        )

    def _vote(self, direction, components):
        bullish = direction == "BUY"
        confidence = 0.55
        reasons = []

        ema_cross = (
            components["bullish_cross"]
            if bullish
            else components["bearish_cross"]
        )
        if ema_cross:
            confidence += 0.15
            reasons.append("EMA cross")

        macd_rising = components["macd_hist"] > components["prev_macd_hist"]
        macd_falling = components["macd_hist"] < components["prev_macd_hist"]
        if macd_rising if bullish else macd_falling:
            confidence += 0.15
            reasons.append("MACD expanding")

        stoch_bull = components["stoch_bullish_cross"]
        stoch_bear = components["stoch_bearish_cross"]
        if stoch_bull if bullish else stoch_bear:
            confidence += 0.10
            reasons.append("stochastic cross")

        if components["macd_bullish"] if bullish else components["macd_bearish"]:
            confidence += 0.05
            reasons.append("MACD aligned")

        return AgentVerdict(self.name, direction, confidence, reasons=reasons)


class MeanReversionAgent(BaseAgent):
    """Votes when price reclaims a Bollinger band against a stretched RSI."""

    name = "mean-reversion"

    def evaluate(self, context):
        if context["mean_reversion_buy"]:
            return self._vote("BUY", context)
        if context["mean_reversion_sell"]:
            return self._vote("SELL", context)
        return AgentVerdict(
            self.name,
            confidence=0.0,
            reasons=["no band reclaim"]
        )

    def _vote(self, direction, context):
        atr = max(context["atr"], 1e-9)
        if direction == "BUY":
            extremity = (40.0 - context["rsi_fast"]) / 40.0
            reclaim_depth = (context["close"] - context["bb_lower"]) / atr
        else:
            extremity = (context["rsi_fast"] - 60.0) / 40.0
            reclaim_depth = (context["bb_upper"] - context["close"]) / atr

        confidence = (
            0.55
            + 0.30 * np.clip(extremity, 0.0, 1.0)
            + 0.10 * np.clip(reclaim_depth, 0.0, 1.0)
        )
        return AgentVerdict(
            self.name,
            direction,
            confidence,
            reasons=["fast RSI extreme", "Bollinger reclaim"]
        )


class BreakoutAgent(BaseAgent):
    """Votes when the completed candle closes outside its recent range."""

    name = "breakout"

    def evaluate(self, context):
        frame = context["entry_df"]
        lookback = int(CONFIG["BREAKOUT_LOOKBACK"])
        if len(frame) < lookback + 3:
            return AgentVerdict(
                self.name,
                confidence=0.0,
                reasons=["not enough bars for a range"]
            )

        window = frame.iloc[-(lookback + 2):-2]
        prior_high = window["high"].max()
        prior_low = window["low"].min()
        if not np.isfinite(prior_high) or not np.isfinite(prior_low):
            return AgentVerdict(
                self.name,
                confidence=0.0,
                reasons=["range unavailable"]
            )

        atr = max(context["atr"], 1e-9)
        close = context["close"]
        buffer = atr * CONFIG["BREAKOUT_ATR_BUFFER"]

        if (
            close > prior_high + buffer
            and context["trend_direction"] > 0
            and context["rsi"] <= CONFIG["BUY_RSI_MAX"]
        ):
            strength = (close - prior_high) / atr
            return AgentVerdict(
                self.name,
                "BUY",
                0.55 + 0.25 * np.clip(strength, 0.0, 1.0),
                reasons=[f"broke range high {prior_high:.5f}"]
            )

        if (
            close < prior_low - buffer
            and context["trend_direction"] < 0
            and context["rsi"] >= CONFIG["SELL_RSI_MIN"]
        ):
            strength = (prior_low - close) / atr
            return AgentVerdict(
                self.name,
                "SELL",
                0.55 + 0.25 * np.clip(strength, 0.0, 1.0),
                reasons=[f"broke range low {prior_low:.5f}"]
            )

        return AgentVerdict(
            self.name,
            confidence=0.0,
            reasons=["price inside recent range"]
        )


class TrendFilterAgent(BaseAgent):
    """Vetoes entries that the higher timeframes do not support."""

    name = "trend-filter"

    def evaluate(self, context):
        strength = context["trend_strength"]
        direction = context["trend_direction"]

        if direction == 0:
            return AgentVerdict(
                self.name,
                approved=False,
                reasons=["higher timeframes disagree"]
            )

        if strength < CONFIG["MIN_TREND_STRENGTH"]:
            return AgentVerdict(
                self.name,
                approved=False,
                confidence=strength,
                reasons=[
                    f"trend strength {strength:.2f} below "
                    f"{CONFIG['MIN_TREND_STRENGTH']:.2f}"
                ]
            )

        return AgentVerdict(
            self.name,
            "BUY" if direction > 0 else "SELL",
            strength,
            reasons=[f"trend strength {strength:.2f}"]
        )


class VolatilityFilterAgent(BaseAgent):
    """Vetoes entries outside the configured ATR percentile band."""

    name = "volatility-filter"

    def evaluate(self, context):
        if not atr_percentile_ok(context["entry_df"]):
            return AgentVerdict(
                self.name,
                approved=False,
                reasons=["ATR outside allowed percentile band"]
            )
        return AgentVerdict(
            self.name,
            confidence=1.0,
            reasons=["ATR inside allowed percentile band"]
        )


class SignalCommittee(BaseAgent):
    """Tallies the directional votes and applies the veto filters."""

    name = "signal-committee"

    def __init__(self):
        self.signal_agents = (
            MomentumAgent(),
            MeanReversionAgent(),
            BreakoutAgent()
        )
        self.filter_agents = (
            TrendFilterAgent(),
            VolatilityFilterAgent()
        )

    def evaluate(self, context):
        futures = [
            agent_pool.submit(agent.evaluate_safe, context)
            for agent in self.signal_agents
        ]
        votes = [future.result() for future in futures]
        filters = [
            agent.evaluate_safe(context) for agent in self.filter_agents
        ]
        all_verdicts = list(votes) + list(filters)

        buy_votes = [vote for vote in votes if vote.direction == "BUY"]
        sell_votes = [vote for vote in votes if vote.direction == "SELL"]
        buy_score = sum(vote.confidence for vote in buy_votes)
        sell_score = sum(vote.confidence for vote in sell_votes)

        if buy_score > sell_score:
            direction, score, agreeing = "BUY", buy_score, buy_votes
        elif sell_score > buy_score:
            direction, score, agreeing = "SELL", sell_score, sell_votes
        else:
            direction, score, agreeing = None, 0.0, []

        for verdict in filters:
            if not verdict.approved:
                return AgentVerdict(
                    self.name,
                    approved=False,
                    reasons=[
                        f"{verdict.agent}: {reason}"
                        for reason in verdict.reasons
                    ],
                    votes=all_verdicts
                )

        if direction is None:
            return AgentVerdict(
                self.name,
                approved=False,
                reasons=["no directional agent vote"],
                votes=all_verdicts
            )

        trend_verdict = filters[0]
        if trend_verdict.direction != direction:
            return AgentVerdict(
                self.name,
                approved=False,
                reasons=[
                    f"{direction} vote conflicts with "
                    f"{trend_verdict.direction} trend"
                ],
                votes=all_verdicts
            )

        if len(agreeing) < CONFIG["AGENT_MIN_AGREEMENT"]:
            return AgentVerdict(
                self.name,
                approved=False,
                reasons=[
                    f"{len(agreeing)} agreeing agent(s) below "
                    f"{CONFIG['AGENT_MIN_AGREEMENT']}"
                ],
                votes=all_verdicts
            )

        if score < CONFIG["MIN_AGENT_CONFIDENCE"]:
            return AgentVerdict(
                self.name,
                approved=False,
                reasons=[
                    f"combined confidence {score:.2f} below "
                    f"{CONFIG['MIN_AGENT_CONFIDENCE']:.2f}"
                ],
                votes=all_verdicts
            )

        return AgentVerdict(
            self.name,
            direction,
            score,
            approved=True,
            reasons=[
                f"{len(agreeing)} agent(s) agree",
                f"confidence {score:.2f}"
            ],
            votes=all_verdicts
        )


MARKET_ANALYST = MarketAnalystAgent()
SIGNAL_COMMITTEE = SignalCommittee()


def generate_signal():
    """Ask the analyst for a snapshot, then let the committee decide."""
    global last_processed_candle

    analysis = MARKET_ANALYST.analyse()
    if analysis is None:
        return None

    candle_time = analysis["candle_time"]
    if candle_time == last_processed_candle:
        return None
    last_processed_candle = candle_time

    decision = SIGNAL_COMMITTEE.evaluate_safe(analysis)
    report = format_agent_report(decision.votes)

    if not decision.approved or decision.direction is None:
        logging.debug(
            f"Committee vetoed entry: {'; '.join(decision.reasons)} | {report}"
        )
        return None

    logging.info(
        f"COMMITTEE {decision.direction} | "
        f"confidence {decision.confidence:.2f} | {report}"
    )

    return {
        "direction": decision.direction,
        "atr": analysis["atr"],
        "close": analysis["close"],
        "strength": analysis["trend_strength"],
        "confidence": decision.confidence,
        "agents": report,
        "reasons": decision.reasons,
    }


# ==========================================================
# LOT SIZE CALCULATION
# ==========================================================

def calculate_position_volume(symbol, order_type, entry, stop, equity):
    info = mt5.symbol_info(symbol)
    if info is None:
        logging.error(f"Cannot retrieve volume limits for {symbol}: {mt5.last_error()}")
        return 0.0

    minimum = info.volume_min
    step = info.volume_step
    if minimum <= 0 or step <= 0 or minimum > info.volume_max:
        logging.error(
            f"Invalid broker volume limits for {symbol}: min={minimum}, "
            f"max={info.volume_max}, step={step}"
        )
        return 0.0

    risk_percent = CONFIG["RISK_PER_TRADE_PERCENT"]
    max_lot_size = CONFIG["MAX_LOT_SIZE"]
    if equity <= 0 or risk_percent <= 0 or max_lot_size <= 0:
        logging.error("Equity, risk percentage, and max lot size must be positive")
        return 0.0

    one_lot_pnl = mt5.order_calc_profit(
        order_type, symbol, 1.0, entry, stop
    )
    if one_lot_pnl is None or not np.isfinite(one_lot_pnl) or one_lot_pnl >= 0:
        logging.error(
            f"Cannot calculate stop-loss risk for {symbol}: {mt5.last_error()}"
        )
        return 0.0

    risk_budget = equity * risk_percent / 100.0
    raw_volume = risk_budget / abs(one_lot_pnl)
    max_volume = np.floor(info.volume_max / step) * step
    max_allowed_volume = np.floor(min(max_volume, max_lot_size) / step) * step
    volume = min(
        max_allowed_volume,
        np.floor(raw_volume / step) * step,
    )
    volume = round(float(volume), 8)
    if volume < minimum:
        logging.warning(
            f"Minimum volume {minimum} exceeds risk budget "
            f"{risk_budget:.2f} for {symbol}; trade skipped"
        )
        return 0.0

    estimated_loss = mt5.order_calc_profit(
        order_type, symbol, volume, entry, stop
    )
    if estimated_loss is None or not np.isfinite(estimated_loss):
        logging.error(
            f"Cannot verify position risk for {symbol}: {mt5.last_error()}"
        )
        return 0.0
    if abs(estimated_loss) > risk_budget:
        logging.warning(
            f"Rounded volume {volume} exceeds risk budget; trade skipped"
        )
        return 0.0

    return volume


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


def supported_filling_modes(info):
    modes = []
    filling_flags = getattr(info, "filling_mode", 0)
    if filling_flags & SYMBOL_FILLING_FOK_FLAG:
        modes.append(mt5.ORDER_FILLING_FOK)
    if filling_flags & SYMBOL_FILLING_IOC_FLAG:
        modes.append(mt5.ORDER_FILLING_IOC)
    if info.trade_exemode != mt5.SYMBOL_TRADE_EXECUTION_MARKET:
        modes.append(mt5.ORDER_FILLING_RETURN)
    return modes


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
        return True

    symbol = CONFIG["SYMBOL"]
    tick = mt5.symbol_info_tick(symbol)
    info = mt5.symbol_info(symbol)
    if tick is None or info is None:
        logging.warning(f"Cannot read current quote or symbol settings for {symbol}")
        return False

    direction = signal["direction"]
    atr = signal["atr"]
    order_type = (
        mt5.ORDER_TYPE_BUY if direction == "BUY" else mt5.ORDER_TYPE_SELL
    )
    digits = info.digits
    filling_modes = supported_filling_modes(info)
    if not filling_modes:
        logging.error(
            f"No supported filling mode reported for {symbol}; order skipped"
        )
        return False

    for attempt in range(CONFIG["ORDER_RETRY_ATTEMPTS"]):
        for filling in filling_modes:
            tick = mt5.symbol_info_tick(symbol)
            if tick is None:
                logging.warning(
                    f"Cannot refresh quote for {symbol}: {mt5.last_error()}"
                )
                continue
            entry = round(
                tick.ask if direction == "BUY" else tick.bid,
                digits
            )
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
                return False

            account = mt5.account_info()
            if account is None:
                logging.error(f"Cannot read account equity: {mt5.last_error()}")
                return False
            volume = calculate_position_volume(
                symbol, order_type, entry, sl, account.equity
            )
            if volume <= 0:
                return False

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
                return False

            if result.retcode == mt5.TRADE_RETCODE_DONE:
                trades_today += 1
                logging.info(
                    f"{direction} EXECUTED | Volume: {volume} | "
                    f"Entry: {entry} | SL: {sl} | TP: {tp}"
                )
                return True

            if result.retcode == mt5.TRADE_RETCODE_PLACED:
                trades_today += 1
                logging.info(
                    f"{direction} ORDER ACCEPTED | Ticket: {result.order}"
                )
                return True

            if result.retcode == mt5.TRADE_RETCODE_DONE_PARTIAL:
                trades_today += 1
                logging.warning(f"PARTIAL EXECUTION | Volume: {result.volume}")
                return True

            logging.warning(
                f"Execution rejected: {result.retcode} {result.comment}"
            )

        time.sleep(CONFIG["ORDER_RETRY_DELAY_SECONDS"])

    logging.error("All filling modes/attempts failed. No trade opened.")
    return False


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
    if risk_distance <= 0:
        return

    current_price = tick.bid if position_type == mt5.POSITION_TYPE_BUY else tick.ask
    profit_distance = (
        current_price - entry
        if position_type == mt5.POSITION_TYPE_BUY
        else entry - current_price
    )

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
    filling_modes = supported_filling_modes(info)
    if not filling_modes:
        logging.warning(
            f"No supported filling mode reported for {symbol}; "
            "partial close skipped"
        )
        return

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
        "type_filling": filling_modes[0]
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
        close_position_partial(position)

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
        if sl > 0:
            minimum_step = max(
                atr * CONFIG["TRAILING_STEP_ATR"], info.point
            )
            step_tightening = (
                new_sl - sl
                if position_type == mt5.POSITION_TYPE_BUY
                else sl - new_sl
            )
            if step_tightening < minimum_step:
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


# ==========================================================
# TRADE PIPELINE AGENTS
# ==========================================================

class RiskAssessmentAgent(BaseAgent):
    """Pre-trade gate: daily limits, exposure and spread."""

    name = "risk-manager"

    def evaluate(self, context=None):
        reasons = []

        if not daily_risk_allowed():
            reasons.append("daily loss/profit or trade-count limit reached")
        if open_position_limit_reached():
            reasons.append("open position limit reached")
        if not spread_allowed():
            reasons.append("spread above configured limit")

        if reasons:
            return AgentVerdict(self.name, approved=False, reasons=reasons)
        return AgentVerdict(
            self.name,
            approved=True,
            confidence=1.0,
            reasons=["risk checks passed"]
        )


class ExecutionAgent(BaseAgent):
    """Validates the committee signal, then delegates to the order routine."""

    name = "execution"

    def evaluate(self, context):
        signal = context if isinstance(context, dict) else {}
        if not self._signal_is_valid(signal):
            return AgentVerdict(
                self.name,
                approved=False,
                reasons=["invalid signal payload"]
            )

        if not execute_trade(signal):
            return AgentVerdict(
                self.name,
                approved=False,
                reasons=["order not accepted"]
            )

        return AgentVerdict(
            self.name,
            signal["direction"],
            float(signal.get("confidence", 1.0)),
            approved=True,
            reasons=[f"executed {signal['direction']}"]
        )

    def run(self, signal):
        return self.evaluate_safe(signal)

    @staticmethod
    def _signal_is_valid(signal):
        if signal.get("direction") not in ("BUY", "SELL"):
            return False

        atr = signal.get("atr")
        price = signal.get("close")
        if atr is None or price is None:
            return False
        if not np.isfinite(atr) or not np.isfinite(price):
            return False
        return atr > 0 and price > 0


class PositionManagerAgent(BaseAgent):
    """Applies breakeven, ATR trailing stops and partial closes."""

    name = "position-manager"

    def evaluate(self, context=None):
        manage_positions()
        return AgentVerdict(
            self.name,
            reasons=["open positions evaluated"]
        )

    def run(self):
        return self.evaluate_safe(None)


class TradingOrchestrator:
    """Runs one full agent pipeline pass per trading cycle."""

    def __init__(self):
        self.risk_agent = RiskAssessmentAgent()
        self.execution_agent = ExecutionAgent()
        self.position_agent = PositionManagerAgent()

    def describe(self):
        names = [
            MARKET_ANALYST.name,
            *[agent.name for agent in SIGNAL_COMMITTEE.signal_agents],
            *[agent.name for agent in SIGNAL_COMMITTEE.filter_agents],
            SIGNAL_COMMITTEE.name,
            self.risk_agent.name,
            self.execution_agent.name,
            self.position_agent.name,
        ]
        return " -> ".join(names)

    def run_cycle(self):
        global last_signal_time

        if not update_daily_state():
            return "no-account"

        if not session_allowed():
            return "session-closed"

        # Always manage open trades, even when new entries are blocked.
        self.position_agent.run()

        risk = self.risk_agent.evaluate_safe(None)
        if not risk.approved:
            logging.debug(
                f"Entry blocked by {risk.agent}: {'; '.join(risk.reasons)}"
            )
            return "risk-blocked"

        now = time.time()
        if (
            last_signal_time is not None
            and now - last_signal_time < CONFIG["COOLDOWN_SECONDS"]
        ):
            return "cooldown"

        signal = generate_signal()
        if not signal:
            return "no-signal"

        logging.info(
            f"NEW SIGNAL: {signal['direction']} | "
            f"Strength: {signal['strength']:.2f} | "
            f"Confidence: {signal['confidence']:.2f}"
        )

        execution = self.execution_agent.run(signal)
        if not execution.approved:
            logging.warning(
                f"Execution agent: {'; '.join(execution.reasons)}"
            )
            return "execution-failed"

        last_signal_time = time.time()
        return "executed"


ORCHESTRATOR = TradingOrchestrator()


# ==========================================================
# MAIN BOT LOOP
# ==========================================================

def run_bot():
    initialize_mt5()
    logging.info("MT5 SCALPING BOT STARTED")
    if CONFIG["LIVE_TRADING"]:
        logging.warning("LIVE TRADING ENABLED")
    else:
        logging.info("Paper mode enabled; no entry orders will be submitted")
    logging.info(f"Agent pipeline: {ORCHESTRATOR.describe()}")
    logging.info(
        f"Targeting max estimated stop risk of "
        f"{CONFIG['RISK_PER_TRADE_PERCENT']:.2f}% of equity per trade; "
        f"allowing up to {CONFIG['MAX_OPEN_TRADES']} open position(s)"
    )

    try:
        while True:
            delay = CONFIG["POLL_SECONDS"]
            try:
                with state_lock:
                    status = ORCHESTRATOR.run_cycle()
                if status == "session-closed":
                    delay = 10
            except Exception as error:
                logging.exception(f"Bot loop error: {error}")

            time.sleep(delay)

    except KeyboardInterrupt:
        logging.info("Bot stopped by user")
    finally:
        agent_pool.shutdown(wait=False)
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
