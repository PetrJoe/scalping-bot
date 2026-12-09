# MetaTrader 5 Scalping Bot

A Python trading bot that reads market data from MetaTrader 5 (MT5), generates BUY and SELL signals, and can submit market orders for the configured symbol.

> **Live trading is enabled in the current configuration.** Running the bot can place real orders on the account connected to MT5. Test on a demo account first, and only enable live trading if you understand and accept the risks. This software does not guarantee profits.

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

- `LIVE_TRADING: True` submits orders to MT5.
- `LIVE_TRADING: False` logs demo signals without submitting entry orders.

The current setting is `True`. On startup, the bot logs `LIVE TRADING ENABLED`. Set it to `False` before starting the bot if you want signals without live entry orders.

### Risk and execution

Review these settings before running:

- `ATR_SL_MULTIPLIER` and `REWARD_RISK`: determine the initial stop-loss and take-profit distances.
- `MAX_DAILY_LOSS_PERCENT` and `MAX_DAILY_PROFIT_PERCENT`: stop opening trades after the configured daily equity change.
- `MAX_TRADES_PER_DAY`: limits daily entries. `MAX_OPEN_TRADES` is set to `1`; any open position on the configured symbol prevents a new entry.
- `MAX_SPREAD_POINTS`: prevents new entries when the spread exceeds the configured limit.
- `TRADE_SESSION_START_UTC` and `TRADE_SESSION_END_UTC`: set the allowed UTC trading hours.

Every new order uses the symbol's broker-reported minimum volume. This can exceed your intended per-trade risk; the bot does not calculate or enforce a per-trade percentage risk limit. If the ATR-based stop is closer than the broker's minimum stop distance, the bot widens the stop (including a spread buffer) while keeping the order at minimum volume.

The bot also supports breakeven/trailing stop management and partial position closes. Trailing stops only move toward profit: after a stop reaches entry, it is not moved back to the losing side if the market reverses. Risk controls do not eliminate the possibility of losses, slippage, rejected orders, or other broker and market risks.

## Strategy and operation

The bot evaluates the M1 entry timeframe with M5 and M15 trend data. Its signal logic uses EMA, RSI, ATR, Bollinger Bands, MACD, and Stochastic indicators. Signals are subject to session, spread, daily risk, open-position, and cooldown checks before order execution.

It writes runtime messages to the console and `mt5_scalper.log` in the working directory. Look for `LIVE TRADING ENABLED` at startup and `BUY EXECUTED` or `SELL EXECUTED` messages to confirm an order was accepted. Signal messages alone do not mean an order was opened; check subsequent rejection or skip messages and verify positions in MT5.
