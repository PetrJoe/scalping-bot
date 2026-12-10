import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

import mt5_scalper


class SignalRetryTests(unittest.TestCase):
    def test_incomplete_trend_data_does_not_consume_entry_candle(self):
        previous_candle = mt5_scalper.last_processed_candle
        mt5_scalper.last_processed_candle = None
        entry_data = pd.DataFrame({
            "time": pd.date_range("2026-12-10", periods=3, freq="min")
        })
        try:
            with patch.object(
                mt5_scalper,
                "get_data",
                side_effect=[entry_data, None]
            ), patch.object(
                mt5_scalper,
                "calculate_indicators",
                side_effect=lambda frame: frame
            ):
                self.assertIsNone(mt5_scalper.generate_signal())

            self.assertIsNone(mt5_scalper.last_processed_candle)
        finally:
            mt5_scalper.last_processed_candle = previous_candle


class OrderStopDistanceTests(unittest.TestCase):
    def setUp(self):
        self.info = SimpleNamespace(
            trade_stops_level=200,
            point=0.01,
            digits=2
        )

    def test_sell_stops_are_widened_to_broker_minimum(self):
        entry = 100.0
        sl, tp = mt5_scalper.calculate_order_stops(
            mt5_scalper.mt5.ORDER_TYPE_SELL,
            entry,
            atr=0.05,
            info=self.info,
            spread_multiplier=1.0,
            spread_distance=0.0
        )

        self.assertGreaterEqual(sl - entry, 2.0)
        self.assertGreaterEqual(entry - tp, 2.0)
        with patch.object(mt5_scalper.mt5, "symbol_info", return_value=self.info):
            self.assertTrue(mt5_scalper.validate_stops(
                "test-symbol",
                mt5_scalper.mt5.ORDER_TYPE_SELL,
                entry,
                sl,
                tp
            ))

    def test_buy_stops_are_widened_to_broker_minimum(self):
        entry = 100.0
        sl, tp = mt5_scalper.calculate_order_stops(
            mt5_scalper.mt5.ORDER_TYPE_BUY,
            entry,
            atr=0.05,
            info=self.info,
            spread_multiplier=1.0,
            spread_distance=0.0
        )

        self.assertGreaterEqual(entry - sl, 2.0)
        self.assertGreaterEqual(tp - entry, 2.0)
        with patch.object(mt5_scalper.mt5, "symbol_info", return_value=self.info):
            self.assertTrue(mt5_scalper.validate_stops(
                "test-symbol",
                mt5_scalper.mt5.ORDER_TYPE_BUY,
                entry,
                sl,
                tp
            ))

    def test_spread_adjustment_is_included_in_stop_distance(self):
        self.info.trade_stops_level = 0
        sl, tp = mt5_scalper.calculate_order_stops(
            mt5_scalper.mt5.ORDER_TYPE_SELL,
            100.0,
            atr=0.1,
            info=self.info,
            spread_multiplier=2.0,
            spread_distance=0.0
        )

        self.assertAlmostEqual(sl - 100.0, 0.2)
        self.assertAlmostEqual(100.0 - tp, 0.3)

    def test_broker_minimum_includes_quote_spread_buffer(self):
        sl, _ = mt5_scalper.calculate_order_stops(
            mt5_scalper.mt5.ORDER_TYPE_SELL,
            100.0,
            atr=0.05,
            info=self.info,
            spread_multiplier=1.0,
            spread_distance=0.25
        )

        self.assertGreaterEqual(sl - 100.0, 2.26)

    def test_position_volume_stays_within_risk_budget(self):
        self.info.volume_min = 0.01
        self.info.volume_max = 100.0
        self.info.volume_step = 0.01
        with patch.object(
            mt5_scalper.mt5,
            "symbol_info",
            return_value=self.info
        ), patch.object(
            mt5_scalper.mt5,
            "order_calc_profit",
            side_effect=lambda order_type, symbol, volume, entry, stop: -100 * volume
        ):
            self.assertEqual(
                mt5_scalper.calculate_position_volume(
                    "test-symbol",
                    mt5_scalper.mt5.ORDER_TYPE_BUY,
                    100.0,
                    99.0,
                    equity=1000.0
                ),
                0.02
            )

    def test_skips_when_broker_minimum_exceeds_risk_budget(self):
        self.info.volume_min = 0.01
        self.info.volume_max = 100.0
        self.info.volume_step = 0.01
        with patch.object(
            mt5_scalper.mt5,
            "symbol_info",
            return_value=self.info
        ), patch.object(
            mt5_scalper.mt5,
            "order_calc_profit",
            return_value=-1000.0
        ):
            self.assertEqual(
                mt5_scalper.calculate_position_volume(
                    "test-symbol",
                    mt5_scalper.mt5.ORDER_TYPE_BUY,
                    100.0,
                    99.0,
                    equity=1000.0
                ),
                0.0
            )

    def test_position_volume_never_exceeds_configured_cap(self):
        self.info.volume_min = 0.01
        self.info.volume_max = 100.0
        self.info.volume_step = 0.01
        with patch.object(
            mt5_scalper.mt5,
            "symbol_info",
            return_value=self.info
        ), patch.object(
            mt5_scalper.mt5,
            "order_calc_profit",
            side_effect=lambda order_type, symbol, volume, entry, stop: -volume
        ):
            self.assertEqual(
                mt5_scalper.calculate_position_volume(
                    "test-symbol",
                    mt5_scalper.mt5.ORDER_TYPE_BUY,
                    100.0,
                    99.0,
                    equity=1000.0
                ),
                mt5_scalper.CONFIG["MAX_LOT_SIZE"]
            )

    def test_any_open_symbol_position_blocks_new_entry(self):
        with patch.object(
            mt5_scalper.mt5,
            "positions_get",
            return_value=(SimpleNamespace(magic=mt5_scalper.CONFIG["MAGIC"]),),
        ):
            self.assertTrue(mt5_scalper.open_position_limit_reached())

    def test_no_open_symbol_positions_allows_entry(self):
        with patch.object(
            mt5_scalper.mt5,
            "positions_get",
            return_value=()
        ):
            self.assertFalse(mt5_scalper.open_position_limit_reached())

    def test_position_query_failure_blocks_entry(self):
        with patch.object(
            mt5_scalper.mt5,
            "positions_get",
            return_value=None
        ), patch.object(mt5_scalper.mt5, "last_error", return_value=(-1, "test")):
            self.assertTrue(mt5_scalper.open_position_limit_reached())

    def test_market_execution_uses_only_advertised_filling_modes(self):
        info = SimpleNamespace(
            filling_mode=1,
            trade_exemode=mt5_scalper.mt5.SYMBOL_TRADE_EXECUTION_MARKET
        )

        self.assertEqual(
            mt5_scalper.supported_filling_modes(info),
            [mt5_scalper.mt5.ORDER_FILLING_FOK]
        )

    def test_non_market_execution_can_use_return_filling(self):
        info = SimpleNamespace(
            filling_mode=2,
            trade_exemode=mt5_scalper.mt5.SYMBOL_TRADE_EXECUTION_REQUEST
        )

        self.assertEqual(
            mt5_scalper.supported_filling_modes(info),
            [
                mt5_scalper.mt5.ORDER_FILLING_IOC,
                mt5_scalper.mt5.ORDER_FILLING_RETURN
            ]
        )

    def test_execute_trade_sends_using_supported_filling_mode(self):
        info = SimpleNamespace(
            digits=2,
            filling_mode=1,
            trade_exemode=mt5_scalper.mt5.SYMBOL_TRADE_EXECUTION_MARKET
        )
        tick = SimpleNamespace(ask=100.0, bid=99.99)
        original_live_trading = mt5_scalper.CONFIG["LIVE_TRADING"]
        original_trades_today = mt5_scalper.trades_today
        mt5_scalper.CONFIG["LIVE_TRADING"] = True
        try:
            with patch.object(
                mt5_scalper.mt5, "symbol_info_tick", return_value=tick
            ), patch.object(
                mt5_scalper.mt5, "symbol_info", return_value=info
            ), patch.object(
                mt5_scalper.mt5,
                "account_info",
                return_value=SimpleNamespace(equity=1000.0)
            ), patch.object(
                mt5_scalper.mt5,
                "order_check",
                return_value=SimpleNamespace(retcode=0)
            ), patch.object(
                mt5_scalper.mt5,
                "order_send",
                return_value=SimpleNamespace(
                    retcode=mt5_scalper.mt5.TRADE_RETCODE_DONE
                )
            ) as order_send, patch.object(
                mt5_scalper,
                "spread_risk_multiplier",
                return_value=1.0
            ), patch.object(
                mt5_scalper,
                "calculate_order_stops",
                return_value=(99.0, 101.5)
            ), patch.object(
                mt5_scalper, "validate_stops", return_value=True
            ), patch.object(
                mt5_scalper,
                "calculate_position_volume",
                return_value=0.1
            ):
                self.assertTrue(mt5_scalper.execute_trade({
                    "direction": "BUY",
                    "atr": 1.0,
                    "close": 100.0
                }))

            request = order_send.call_args.args[0]
            self.assertEqual(
                request["type_filling"],
                mt5_scalper.mt5.ORDER_FILLING_FOK
            )
        finally:
            mt5_scalper.CONFIG["LIVE_TRADING"] = original_live_trading
            mt5_scalper.trades_today = original_trades_today


class TrailingStopTests(unittest.TestCase):
    def test_buy_stop_at_entry_is_not_loosened(self):
        entry = 100.0
        self.assertEqual(
            mt5_scalper.tighten_stop_loss(
                mt5_scalper.mt5.POSITION_TYPE_BUY,
                entry,
                entry - 1.0
            ),
            entry
        )

    def test_sell_stop_at_entry_is_not_loosened(self):
        entry = 100.0
        self.assertEqual(
            mt5_scalper.tighten_stop_loss(
                mt5_scalper.mt5.POSITION_TYPE_SELL,
                entry,
                entry + 1.0
            ),
            entry
        )

    def test_trailing_stop_can_only_tighten_in_profit_direction(self):
        self.assertEqual(
            mt5_scalper.tighten_stop_loss(
                mt5_scalper.mt5.POSITION_TYPE_BUY,
                100.0,
                101.0
            ),
            101.0
        )
        self.assertEqual(
            mt5_scalper.tighten_stop_loss(
                mt5_scalper.mt5.POSITION_TYPE_SELL,
                100.0,
                99.0
            ),
            99.0
        )

    def test_partial_close_does_not_trigger_on_adverse_1r_move(self):
        position = SimpleNamespace(
            price_open=100.0,
            sl=99.0,
            tp=102.0,
            volume=4.0,
            type=mt5_scalper.mt5.POSITION_TYPE_BUY,
            ticket=1,
        )
        tick = SimpleNamespace(bid=98.8, ask=98.9)
        info = SimpleNamespace(volume_min=0.01)
        original_setting = mt5_scalper.CONFIG["PARTIAL_CLOSE_AT_1R"]
        mt5_scalper.CONFIG["PARTIAL_CLOSE_AT_1R"] = True
        try:
            with patch.object(mt5_scalper.mt5, "symbol_info", return_value=info), \
                 patch.object(mt5_scalper.mt5, "symbol_info_tick", return_value=tick), \
                 patch.object(mt5_scalper.mt5, "order_send") as send:
                mt5_scalper.close_position_partial(position)
                send.assert_not_called()
        finally:
            mt5_scalper.CONFIG["PARTIAL_CLOSE_AT_1R"] = original_setting


if __name__ == "__main__":
    unittest.main()
