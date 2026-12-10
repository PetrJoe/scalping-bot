import unittest
from unittest.mock import patch

import pandas as pd

import mt5_scalper


def build_context(**overrides):
    frame = pd.DataFrame({
        "time": pd.date_range("2026-12-10", periods=30, freq="min"),
        "open": 100.0,
        "high": 100.5,
        "low": 99.5,
        "close": 100.0,
        "volume": 1,
    })
    context = {
        "entry_df": frame,
        "candle_time": frame.iloc[-2]["time"],
        "close": 100.2,
        "atr": 0.5,
        "rsi": 60.0,
        "rsi_fast": 35.0,
        "bb_upper": 101.0,
        "bb_lower": 99.0,
        "trend_direction": 1,
        "trend_strength": 1.0,
        "momentum_buy": False,
        "momentum_sell": False,
        "mean_reversion_buy": False,
        "mean_reversion_sell": False,
        "components": {
            "bullish_cross": False,
            "bearish_cross": False,
            "macd_bullish": True,
            "macd_bearish": False,
            "macd_hist": 0.2,
            "prev_macd_hist": 0.1,
            "stoch_bullish_cross": False,
            "stoch_bearish_cross": False,
        },
    }
    context.update(overrides)
    return context


class AgentVerdictTests(unittest.TestCase):
    def test_confidence_is_clamped_to_unit_range(self):
        self.assertEqual(
            mt5_scalper.AgentVerdict("test", "BUY", 1.7).confidence,
            1.0
        )
        self.assertEqual(
            mt5_scalper.AgentVerdict("test", confidence=-2).confidence,
            0.0
        )

    def test_crashing_agent_becomes_a_veto(self):
        class ExplodingAgent(mt5_scalper.BaseAgent):
            name = "exploding"

            def evaluate(self, context):
                raise RuntimeError("bad data")

        verdict = ExplodingAgent().evaluate_safe({})

        self.assertFalse(verdict.approved)
        self.assertIn("bad data", verdict.reasons[0])


class MomentumAgentTests(unittest.TestCase):
    def test_confirmed_trigger_scores_higher_than_bare_trigger(self):
        agent = mt5_scalper.MomentumAgent()
        bare = build_context(momentum_buy=True)
        confirmed = build_context(
            momentum_buy=True,
            components={
                **bare["components"],
                "bullish_cross": True,
                "stoch_bullish_cross": True,
            },
        )

        bare_vote = agent.evaluate(bare)
        confirmed_vote = agent.evaluate(confirmed)

        self.assertEqual(bare_vote.direction, "BUY")
        self.assertEqual(confirmed_vote.direction, "BUY")
        self.assertGreater(confirmed_vote.confidence, bare_vote.confidence)


class BreakoutAgentTests(unittest.TestCase):
    def test_agent_votes_buy_on_range_break(self):
        vote = mt5_scalper.BreakoutAgent().evaluate(
            build_context(close=102.0, atr=0.5)
        )

        self.assertEqual(vote.direction, "BUY")
        self.assertGreater(vote.confidence, 0.55)

    def test_agent_stays_flat_inside_the_range(self):
        vote = mt5_scalper.BreakoutAgent().evaluate(
            build_context(close=100.2, atr=0.5)
        )

        self.assertIsNone(vote.direction)


class SignalCommitteeTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(
            mt5_scalper, "atr_percentile_ok", return_value=True
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.committee = mt5_scalper.SignalCommittee()

    def test_momentum_vote_with_trend_alignment_is_approved(self):
        decision = self.committee.evaluate(build_context(momentum_buy=True))

        self.assertTrue(decision.approved)
        self.assertEqual(decision.direction, "BUY")
        self.assertGreaterEqual(decision.confidence, 0.55)

    def test_weak_trend_vetoes_an_otherwise_valid_vote(self):
        decision = self.committee.evaluate(
            build_context(momentum_buy=True, trend_strength=0.4)
        )

        self.assertFalse(decision.approved)
        self.assertTrue(
            any("trend-filter" in reason for reason in decision.reasons)
        )

    def test_counter_trend_vote_is_rejected(self):
        decision = self.committee.evaluate(
            build_context(
                trend_direction=1,
                mean_reversion_sell=True,
                rsi_fast=80.0,
                close=100.4,
            )
        )

        self.assertFalse(decision.approved)
        self.assertTrue(
            any("conflicts" in reason for reason in decision.reasons)
        )

    def test_no_directional_vote_is_rejected(self):
        decision = self.committee.evaluate(build_context())

        self.assertFalse(decision.approved)
        self.assertIsNone(decision.direction)


class RiskAssessmentAgentTests(unittest.TestCase):
    def test_every_blocking_check_is_reported(self):
        with patch.object(
            mt5_scalper, "daily_risk_allowed", return_value=False
        ), patch.object(
            mt5_scalper, "open_position_limit_reached", return_value=True
        ), patch.object(
            mt5_scalper, "spread_allowed", return_value=False
        ):
            verdict = mt5_scalper.RiskAssessmentAgent().evaluate()

        self.assertFalse(verdict.approved)
        self.assertEqual(len(verdict.reasons), 3)


class ExecutionAgentTests(unittest.TestCase):
    def test_malformed_signal_is_never_sent(self):
        with patch.object(mt5_scalper, "execute_trade") as order:
            verdict = mt5_scalper.ExecutionAgent().run({
                "direction": "BUY",
                "atr": 0.0,
                "close": 100.0,
            })

        self.assertFalse(verdict.approved)
        order.assert_not_called()

    def test_valid_signal_is_delegated_to_order_routine(self):
        with patch.object(
            mt5_scalper, "execute_trade", return_value=True
        ) as order:
            verdict = mt5_scalper.ExecutionAgent().run({
                "direction": "SELL",
                "atr": 1.0,
                "close": 100.0,
                "confidence": 0.8,
            })

        order.assert_called_once()
        self.assertTrue(verdict.approved)
        self.assertEqual(verdict.direction, "SELL")


if __name__ == "__main__":
    unittest.main()
