import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timezone, timedelta

SYMBOL = "Volatility 50 Index"
TIMEFRAME = mt5.TIMEFRAME_M1
DAYS = 180
OUTPUT = "volatility50_history.csv"


def main():
    if not mt5.initialize():
        print("MT5 initialize failed:", mt5.last_error())
        return

    try:
        if not mt5.symbol_select(SYMBOL, True):
            print(f"Cannot select {SYMBOL}")
            return

        print(f"Fetching {SYMBOL} M1 last {DAYS} days ...")
        rates = mt5.copy_rates_from_pos(SYMBOL, TIMEFRAME, 0, 50000)
        if rates is None or len(rates) == 0:
            print("No data returned:", mt5.last_error())
            return

        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        df = df.sort_values("time").reset_index(drop=True)

        # Filter to the last DAYS window
        cutoff = datetime.utcnow() - timedelta(days=DAYS)
        df = df[df["time"] >= cutoff].reset_index(drop=True)

        if df.empty:
            print("No data in the requested date window")
            return

        df = df[["time", "open", "high", "low", "close", "tick_volume"]]
        df.to_csv(OUTPUT, index=False)
        print(f"Saved {len(df)} candles to {OUTPUT} ({df['time'].min()} -> {df['time'].max()})")
    finally:
        mt5.shutdown()


if __name__ == "__main__":
    main()
