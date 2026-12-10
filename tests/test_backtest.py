import unittest
from unittest.mock import patch

import pandas as pd

import backtest


class BacktestTrendHistoryTests(unittest.TestCase):
    def test_signal_gets_completed_trend_history_not_only_latest_bar(self):
        times = pd.date_range("2026-01-01", periods=60, freq="min")
        candles = pd.DataFrame({
            "time": times,
            "open": 100.0,
            "high": 100.1,
            "low": 99.9,
            "close": 100.0,
            "volume": 1,
        })
        observed = []

        def capture_signal(entry_history, trend_histories):
            observed.append((
                len(trend_histories[0]),
                trend_histories[0].iloc[-2]["time"],
                entry_history.iloc[-2]["time"],
            ))
            return None

        with patch("backtest.generate_signal", side_effect=capture_signal):
            result = backtest.run_backtest(
                candles,
                [candles.copy(), candles.copy()],
            )

        self.assertEqual(result["trade_count"], 0)
        self.assertTrue(observed)
        self.assertGreaterEqual(observed[0][0], 50)
        self.assertLessEqual(observed[0][1], observed[0][2])


if __name__ == "__main__":
    unittest.main()
