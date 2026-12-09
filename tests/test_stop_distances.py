import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mt5_scalper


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

    def test_order_volume_is_symbol_minimum(self):
        self.info.volume_min = 0.01
        self.info.volume_max = 100.0
        with patch.object(
            mt5_scalper.mt5,
            "symbol_info",
            return_value=self.info
        ):
            self.assertEqual(
                mt5_scalper.get_minimum_lot_size("test-symbol"),
                0.01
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


if __name__ == "__main__":
    unittest.main()
