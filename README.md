# MetaTrader 5 Scalping Bot

A Python trading bot that reads market data from MetaTrader 5 (MT5), runs a pipeline of single-purpose trading agents, and can submit market orders for the configured symbol.

> **Live trading is enabled in the current configuration.** Running the bot can submit real orders to the account connected to MT5. Set `LIVE_TRADING` to `False` to use paper mode, and verify the account, symbol, and risk settings before starting. This software does not guarantee profits.

## Requirements

- Windows
- Python installed and available as `python` on `PATH`
- MetaTrader 5 desktop terminal installed and signed in to the intended account
- Algo Trading enabled in MT5 when submitting orders

## Run

1. Start MT5 and sign in to the intended account.
2. Review the settings in `mt5_scalper.py`, especially `SYMBOL`, account connection settings, risk limits, and `LIVE_TRADING`.
3. From this folder, run:

   ```powershell
   .\run.bat
   ```

`run.bat` creates a `.venv` virtual environment if needed, installs packages from `requirements.txt` on its first run, and starts the bot. Stop it with **Ctrl+C**.

To install and start manually:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\mt5_scalper.py
```

## Configuration

Settings are defined in the `CONFIG` dictionary near the top of `mt5_scalper.py`.

### MT5 connection and symbol

- `LOGIN`, `PASSWORD`, and `SERVER` are optional if the bot should use the account already logged in to the running MT5 terminal. If setting these, provide the correct account credentials and server.
- `TERMINAL_PATH` can point to the MT5 terminal executable when automatic terminal discovery is not suitable.
- `SYMBOL` must exactly match the instrument name offered by the broker. The default is `Volatility 50 Index`.

Do not share or commit account passwords. Keep credentials on your machine.

### Trading mode

- `LIVE_TRADING: True` submits orders to MT5 (current configuration).
- `LIVE_TRADING: False` logs demo signals without submitting entry orders.

On startup, the bot logs whether it is in paper or live mode and prints the active agent pipeline. Code changes do not affect a bot process that is already running; stop and restart it for changed settings to take effect.

### Risk and execution

Review these settings before running:

- `ATR_SL_MULTIPLIER` and `REWARD_RISK`: determine the initial stop-loss and take-profit distances.
- `RISK_PER_TRADE_PERCENT`: targets estimated stop-loss exposure at a fraction of current equity (default `0.25%`), subject to `MAX_LOT_SIZE` (default `1.0`). Volume is calculated with MT5's profit calculator and rounded down to the broker's volume step. If even the broker minimum exceeds the budget, the bot skips the trade.
- `MAX_DAILY_LOSS_PERCENT` and `MAX_DAILY_PROFIT_PERCENT`: stop opening trades after the configured daily equity change.
- `MAX_TRADES_PER_DAY`: limits daily entries. `MAX_OPEN_TRADES` is set to `1`; any open position on the configured symbol prevents a new entry. Signals are evaluated once per completed M1 candle, with a five-minute cooldown.
- `MAX_SPREAD_POINTS`: prevents new entries when the spread exceeds the configured limit.
- `TRADE_SESSION_START_UTC` and `TRADE_SESSION_END_UTC`: set the allowed UTC trading hours.

### Agent settings

- `MIN_AGENT_CONFIDENCE`: combined confidence the winning direction must reach before an entry is allowed (default `0.5`).
- `AGENT_MIN_AGREEMENT`: minimum number of voting agents that must agree on the direction (default `1`).
- `AGENT_WORKERS`: size of the thread pool that runs the voting agents concurrently.
- `BREAKOUT_LOOKBACK` and `BREAKOUT_ATR_BUFFER`: range length and ATR buffer used by the breakout agent.

If the ATR-based stop is closer than the broker's minimum stop distance, the bot widens the stop (including a spread buffer) and recalculates volume against the same risk budget.

The bot supports breakeven/trailing stop management. Partial closes are disabled by default. Trailing stops only move toward profit and are updated in configured increments. Risk controls do not eliminate the possibility of losses, slippage, rejected orders, or other broker and market risks.

## Agent pipeline

Every cycle runs the same pipeline. Each agent returns a verdict with a direction, a confidence score, and the reasons behind it, so a decision can be explained from the log.

| Agent | Task |
| --- | --- |
| `market-analyst` | Reads M1 entry candles plus M5/M15 trend candles, computes indicators, and builds the snapshot. |
| `momentum` | Votes on EMA crosses, MACD expansion, and stochastic crosses aligned with the trend. |
| `mean-reversion` | Votes on Bollinger-band reclaims against a stretched fast RSI. |
| `breakout` | Votes when the completed candle closes outside its recent range with an ATR buffer. |
| `trend-filter` | Vetoes entries when the higher timeframes disagree or the trend is too weak. |
| `volatility-filter` | Vetoes entries outside the configured ATR percentile band. |
| `signal-committee` | Runs the voting agents concurrently and tallies their confidence. |
| `risk-manager` | Vetoes entries on daily limits, open positions, or wide spreads. |
| `execution` | Validates the signal payload and places the order. |
| `position-manager` | Applies breakeven, trailing stops, and partial closes to open trades. |

The committee requires the winning direction to match the higher-timeframe trend, satisfy `AGENT_MIN_AGREEMENT`, and reach `MIN_AGENT_CONFIDENCE` combined confidence. Filter agents can veto a signal outright, and an agent that raises an error is recorded as a veto instead of stopping the bot. Open positions are managed on every cycle, including cycles where new entries are blocked.

The bot selects only filling policies supported by the symbol and refreshes the quote before each order attempt. Backtests use OHLC data and do not model broker spread, slippage, or commissions; simulated returns are not a forecast of live performance. `backtest.py` keeps its own copy of the signal logic, so changes to the agents in `mt5_scalper.py` are not reflected there automatically.

It writes runtime messages to the console and `mt5_scalper.log` in the working directory. Look for `LIVE TRADING ENABLED` at startup, `COMMITTEE BUY`/`COMMITTEE SELL` with the agent report, and `BUY EXECUTED` or `SELL EXECUTED` messages to confirm an order was accepted. Signal messages alone do not mean an order was opened; check subsequent rejection or skip messages and verify positions in MT5.
