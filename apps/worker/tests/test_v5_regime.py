"""Unit tests voor de v5-uitbreidingen (regime-engine + kill switch).

Run from apps/worker/tests:  python3 -m unittest test_v5_regime.py
Alles stdlib-only, geen netwerk.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src"),
)

from worker.workflows import hl_analysis, hl_regime  # noqa: E402

NOW = "2026-12-01T12:00:00+00:00"

META = {
    "BTC": {"coin": "BTC", "max_leverage": 40},
}

CFG = hl_regime.regime_cfg_from_params({})

V5_PARAMS = {
    "universe": ["BTC", "ETH", "SOL"],
    "max_leverage": 5,
    "max_margin_fraction": 0.10,
    "max_open_positions": 3,
    "daily_loss_limit_pct": 5.0,
    "risk_profile": "balanced",
    "exit_engine": "ladder",
    "ladder_cfg": {"be_lock_r": 1.0, "trail_start_r": 2.0,
                   "trail_dist_r": 1.0, "tp_r": 0.0},
    "hard_risk_rules": True,
    "min_rr": 1.2,
    "fee_gain_multiple": 3.0,
    "margin_throttle_streak": 3,
    "regime_engine": True,
    "regime_kill_dd_pct": 10.0,
    "regime_nervous_margin_cap": 0.025,
}


def candles_from_closes(closes, start_t=1_700_000_000_000, step=900_000):
    """Sluit-prijzen -> genormaliseerde candle-lijst ( zoals parse_candles)."""
    return [
        {
            "t": start_t + i * step,
            "o": close,
            "h": close * 1.001,
            "l": close * 0.999,
            "c": close,
            "v": 100.0,
        }
        for i, close in enumerate(closes)
    ]


def calm_closes(n=120):
    """Stille, duidelijke uptrend: CALM met trend up."""
    return [100.0 * (1.0 + 0.002 * i) for i in range(n)]


def ranging_closes(n=120):
    """Zijwaarts met lage volatiliteit: RANGING."""
    out = []
    for i in range(n):
        wiggle = 0.05 if i % 2 == 0 else -0.05
        out.append(100.0 + 0.5 * (i % 20) / 20.0 + wiggle)
    return out


def nervous_closes(n=120):
    """Stille baseline, dan grote bar-returns: NERVOUS."""
    base = calm_closes(n - 20)
    spike = [base[-1]]
    for i in range(20):
        spike.append(base[-1] * (1.0 + (0.03 if i % 2 == 0 else -0.025)))
    return base + spike


def freefall_closes(n=120):
    """Stille baseline, dan -1% per bar met opgejaagde vol: FREE FALL."""
    base = calm_closes(n - 10)
    out = list(base)
    for _ in range(10):
        out.append(out[-1] * 0.99)
    return out


def fresh_account():
    return hl_analysis.new_account(1000.0, NOW)


class TestClassifier(unittest.TestCase):
    def test_calm_uptrend(self):
        info = hl_regime.classify_regime(candles_from_closes(calm_closes()), CFG)
        self.assertEqual(info["regime"], "CALM")
        self.assertEqual(info["trend"], "up")

    def test_ranging(self):
        info = hl_regime.classify_regime(candles_from_closes(ranging_closes()), CFG)
        self.assertEqual(info["regime"], "RANGING")
        self.assertEqual(info["trend"], "sideways")

    def test_nervous(self):
        info = hl_regime.classify_regime(candles_from_closes(nervous_closes()), CFG)
        self.assertEqual(info["regime"], "NERVOUS")

    def test_free_fall(self):
        info = hl_regime.classify_regime(candles_from_closes(freefall_closes()), CFG)
        self.assertEqual(info["regime"], "FREE FALL")
        self.assertLessEqual(info["return_6b"], CFG["freefall_return_pct"])

    def test_te_weinig_data_is_none(self):
        self.assertIsNone(hl_regime.classify_regime(candles_from_closes([100.0] * 10), CFG))
        self.assertIsNone(hl_regime.classify_regime(None, CFG))

    def test_classify_all_zonder_candles(self):
        out = hl_regime.classify_all({}, CFG)
        self.assertEqual(out, {})


class TestKillSwitch(unittest.TestCase):
    def base_action(self, **over):
        action = {
            "action": "open", "coin": "BTC", "direction": "long",
            "leverage": 2, "margin_fraction": 0.05,
            "stop_loss": 95.0, "take_profit": 110.0,
        }
        action.update(over)
        return action

    def regimes(self, regime, trend="up"):
        return {"BTC": {"regime": regime, "trend": trend}}

    def test_long_in_free_fall_geweigerd(self):
        ok, reason = hl_regime.kill_switch_check(
            self.base_action(), 1000.0, 1000.0, V5_PARAMS,
            self.regimes("FREE FALL"),
        )
        self.assertFalse(ok)
        self.assertIn("FREE FALL", reason)

    def test_calm_long_ok(self):
        ok, _ = hl_regime.kill_switch_check(
            self.base_action(), 1000.0, 1000.0, V5_PARAMS, self.regimes("CALM")
        )
        self.assertTrue(ok)

    def test_nervous_margin_cap(self):
        ok, reason = hl_regime.kill_switch_check(
            self.base_action(), 1000.0, 1000.0, V5_PARAMS, self.regimes("NERVOUS")
        )
        self.assertFalse(ok)
        self.assertIn("NERVOUS", reason)
        ok2, _ = hl_regime.kill_switch_check(
            self.base_action(margin_fraction=0.02), 1000.0, 1000.0,
            V5_PARAMS, self.regimes("NERVOUS"),
        )
        self.assertTrue(ok2)

    def test_drawdown_kill(self):
        # equity 850 op een top van 1000 -> 15% drawdown >= limiet 10%.
        ok, reason = hl_regime.kill_switch_check(
            self.base_action(), 850.0, 1000.0, V5_PARAMS, self.regimes("CALM")
        )
        self.assertFalse(ok)
        self.assertIn("drawdown", reason.lower())

    def test_geen_regime_data_geweigerd(self):
        ok, reason = hl_regime.kill_switch_check(
            self.base_action(), 1000.0, 1000.0, V5_PARAMS, {"BTC": None}
        )
        self.assertFalse(ok)
        self.assertIn("geen regime-data", reason)

    def test_close_wordt_nooit_geblokkeerd(self):
        ok, _ = hl_regime.kill_switch_check(
            {"action": "close", "coin": "BTC"}, 100.0, 1000.0, V5_PARAMS,
            self.regimes("FREE FALL"),
        )
        self.assertTrue(ok)


class TestRegimeEngineIntegration(unittest.TestCase):
    def params_with_regime(self, regime, trend="up"):
        params = dict(V5_PARAMS)
        params["regimes"] = {"BTC": {"regime": regime, "trend": trend}}
        return params

    def test_open_in_free_fall_geweigerd_door_engine(self):
        account = fresh_account()
        events = hl_analysis.apply_actions(
            account,
            [{
                "action": "open", "coin": "BTC", "direction": "long",
                "leverage": 2, "margin_fraction": 0.05,
                "stop_loss": 95.0, "take_profit": 110.0, "rationale": "test",
            }],
            {"BTC": 100.0}, NOW, self.params_with_regime("FREE FALL"), META,
        )
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "rejected")
        self.assertNotIn("BTC", account["positions"])

    def test_open_in_calm_krijgt_regime_op_positie_en_trade(self):
        account = fresh_account()
        events = hl_analysis.apply_actions(
            account,
            [{
                "action": "open", "coin": "BTC", "direction": "long",
                "leverage": 2, "margin_fraction": 0.05,
                "stop_loss": 95.0, "take_profit": 110.0, "rationale": "test",
            }],
            {"BTC": 100.0}, NOW, self.params_with_regime("CALM"), META,
        )
        self.assertEqual(events[0]["type"], "open")
        self.assertEqual(account["positions"]["BTC"]["regime"], "CALM")
        self.assertEqual(account["trades"][-1]["regime"], "CALM")

    def test_regime_exit_sluit_long_in_free_fall(self):
        account = fresh_account()
        hl_analysis.apply_actions(
            account,
            [{
                "action": "open", "coin": "BTC", "direction": "long",
                "leverage": 2, "margin_fraction": 0.05,
                "stop_loss": 95.0, "take_profit": 110.0, "rationale": "test",
            }],
            {"BTC": 100.0}, NOW, self.params_with_regime("CALM"), META,
        )
        events = hl_analysis.regime_exit_positions(
            account, {"BTC": 90.0}, NOW,
            {"BTC": {"regime": "FREE FALL", "trend": "down"}},
        )
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "close")
        self.assertEqual(events[0]["reason"], "regime-exit")
        self.assertNotIn("BTC", account["positions"])
        self.assertEqual(account["trades"][-1]["action"], "regime-exit")

    def test_regime_exit_sluit_short_in_calm_uptrend(self):
        account = fresh_account()
        hl_analysis.apply_actions(
            account,
            [{
                "action": "open", "coin": "BTC", "direction": "short",
                "leverage": 2, "margin_fraction": 0.05,
                "stop_loss": 105.0, "take_profit": 90.0, "rationale": "test",
            }],
            {"BTC": 100.0}, NOW,
            self.params_with_regime("RANGING", trend="sideways"), META,
        )
        events = hl_analysis.regime_exit_positions(
            account, {"BTC": 101.0}, NOW,
            {"BTC": {"regime": "CALM", "trend": "up"}},
        )
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "close")

    def test_regime_exit_raakt_positie_zonder_regime_niet(self):
        account = fresh_account()
        account["positions"]["BTC"] = {
            "coin": "BTC", "side": "long", "size": 1.0, "entry_price": 100.0,
            "leverage": 2, "margin": 50.0, "liq_price": 55.0,
            "stop_loss": 95.0, "take_profit": 110.0, "opened_at": NOW,
        }
        events = hl_analysis.regime_exit_positions(
            account, {"BTC": 100.0}, NOW, {},
        )
        self.assertEqual(events, [])
        self.assertIn("BTC", account["positions"])

    def test_zonder_regime_engine_geldt_v1v2_gedrag(self):
        account = fresh_account()
        params = {k: v for k, v in V5_PARAMS.items()
                  if not k.startswith("regime")}
        events = hl_analysis.apply_actions(
            account,
            [{
                "action": "open", "coin": "BTC", "direction": "long",
                "leverage": 2, "margin_fraction": 0.05,
                "stop_loss": 95.0, "take_profit": 110.0, "rationale": "test",
            }],
            {"BTC": 100.0}, NOW, params, META,
        )
        self.assertEqual(events[0]["type"], "open")
        self.assertNotIn("regime", account["trades"][-1])


class TestSeedEnPrompt(unittest.TestCase):
    def test_seed_roundtrip_bewaart_regime_en_regime_exit(self):
        account = fresh_account()
        params = dict(V5_PARAMS)
        params["regimes"] = {"BTC": {"regime": "CALM", "trend": "up"}}
        hl_analysis.apply_actions(
            account,
            [{
                "action": "open", "coin": "BTC", "direction": "long",
                "leverage": 2, "margin_fraction": 0.05,
                "stop_loss": 95.0, "take_profit": 110.0, "rationale": "test",
            }],
            {"BTC": 100.0}, NOW, params, META,
        )
        hl_analysis.regime_exit_positions(
            account, {"BTC": 102.0}, NOW,
            {"BTC": {"regime": "FREE FALL", "trend": "down"}},
        )
        seed = hl_analysis.seed_from_account(account)
        restored = hl_analysis.account_from_seed(seed, NOW, 1000.0)
        self.assertEqual(restored["trades"][0]["regime"], "CALM")
        self.assertEqual(restored["trades"][-1]["action"], "regime-exit")

    def test_prompt_bevat_regime_blok_alleen_met_engine(self):
        account = fresh_account()
        prices = {"BTC": 100.0}
        rows = hl_analysis.build_market_rows(prices, META, {})
        params = dict(V5_PARAMS)
        params["regimes"] = {"BTC": {"regime": "CALM", "trend": "up"}}
        prompt = hl_analysis.build_cycle_prompt(
            rows, {}, account, prices, params, None, [], None, []
        )
        self.assertIn("REGIMES", prompt)
        self.assertIn("PLAYBOOK", prompt)
        self.assertIn("KILL SWITCH", prompt)

        v1_params = {k: v for k, v in V5_PARAMS.items()
                     if not k.startswith("regime")}
        prompt_v1 = hl_analysis.build_cycle_prompt(
            rows, {}, account, prices, v1_params, None, [], None, []
        )
        self.assertNotIn("REGIMES", prompt_v1)
        self.assertNotIn("PLAYBOOK", prompt_v1)

    def test_rapport_bevat_regime_tabel(self):
        account = fresh_account()
        prices = {"BTC": 100.0}
        rows = hl_analysis.build_market_rows(prices, META, {})
        params = dict(V5_PARAMS)
        params["regimes"] = {"BTC": {"regime": "NERVOUS", "trend": "up",
                                     "vol_now": 1.2, "vol_ratio": 2.1,
                                     "return_6b": -0.4}}
        report = hl_analysis.render_cycle_report(
            NOW, rows, account, prices, params, None, [], None,
            {"market_view": "-", "rationale": "", "actions": []}, [], "test",
        )
        self.assertIn("Regimes (v5)", report)
        self.assertIn("NERVOUS", report)


class TestDynamicUniverse(unittest.TestCase):
    def payload(self, rows):
        """rows: [(name, mark, dayNtlVlm)] -> metaAndAssetCtxs-vorm."""
        return [
            {"universe": [
                {"name": name, "maxLeverage": 20} for name, _, _ in rows
            ]},
            [
                {"markPx": str(mark), "prevDayPx": str(mark),
                 "midPx": str(mark), "funding": "0",
                 "openInterest": "1000", "dayNtlVlm": str(vlm)}
                for _, mark, vlm in rows
            ],
        ]

    def test_kiest_hoogste_volume(self):
        payload = self.payload([
            ("BTC", 60000, 500_000_000), ("ETH", 3000, 300_000_000),
            ("HYPE", 30, 250_000_000), ("XYZ", 1, 30_000_000),
        ])
        picked = hl_analysis.select_dynamic_coins(
            payload, ["BTC", "ETH"], 1, 20_000_000,
        )
        self.assertEqual(picked, ["HYPE"])

    def test_volume_drempel_en_max_extra(self):
        payload = self.payload([
            ("BTC", 60000, 500_000_000),
            ("HYPE", 30, 250_000_000), ("ARB", 1, 19_000_000),
        ])
        picked = hl_analysis.select_dynamic_coins(
            payload, ["BTC"], 1, 20_000_000,
        )
        self.assertEqual(picked, ["HYPE"])  # ARB onder de drempel

    def test_memecoins_nooit(self):
        payload = self.payload([
            ("BTC", 60000, 500_000_000), ("PEPE", 0.01, 900_000_000),
        ])
        picked = hl_analysis.select_dynamic_coins(
            payload, ["BTC"], 1, 20_000_000,
        )
        self.assertEqual(picked, [])

    def test_extra_deny_en_vast_universum(self):
        payload = self.payload([
            ("BTC", 60000, 500_000_000), ("HYPE", 30, 250_000_000),
            ("LINK", 20, 240_000_000),
        ])
        picked = hl_analysis.select_dynamic_coins(
            payload, ["BTC", "HYPE"], 2, 20_000_000, extra_denied=["LINK"],
        )
        self.assertEqual(picked, [])  # HYPE vast, LINK geweigerd

    def test_geen_kandidaten_leeg(self):
        payload = self.payload([("BTC", 60000, 500_000_000)])
        picked = hl_analysis.select_dynamic_coins(
            payload, ["BTC"], 1, 20_000_000,
        )
        self.assertEqual(picked, [])
        self.assertEqual(hl_analysis.select_dynamic_coins(None, ["BTC"], 1, 1), [])

    def test_rapport_toont_dynamische_keuze(self):
        account = fresh_account()
        prices = {"BTC": 100.0}
        rows = hl_analysis.build_market_rows(prices, META, {})
        params = dict(V5_PARAMS)
        params["dynamic_universe"] = True
        params["dynamic_picks"] = ["HYPE"]
        report = hl_analysis.render_cycle_report(
            NOW, rows, account, prices, params, None, [], None,
            {"market_view": "-", "rationale": "", "actions": []}, [], "test",
        )
        self.assertIn("Dynamisch universum", report)
        self.assertIn("HYPE", report)


if __name__ == "__main__":
    unittest.main()
