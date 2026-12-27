"""Unit tests voor de v5 EV-gate (verwachtingswaarde-poort).

Run from apps/worker/tests:  python3 -m unittest test_v5_ev_gate.py
Alles stdlib-only, geen netwerk.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src"),
)

from worker.workflows import hl_analysis, hl_ev_gate  # noqa: E402

NOW = "2026-12-27T12:00:00+00:00"

META = {
    "BTC": {"coin": "BTC", "max_leverage": 40},
}


def candles_from_closes(closes, start_t=1_700_000_000_000, step=900_000):
    """Sluit-prijzen -> genormaliseerde candle-lijst (zoals parse_candles)."""
    return [
        {
            "t": start_t + i * step,
            "o": close,
            "h": close * 1.004,
            "l": close * 0.996,
            "c": close,
            "v": 100.0,
        }
        for i, close in enumerate(closes)
    ]


def rising_closes(n=180, step=0.006):
    """Stille uptrend: elke bar +0,6%; high 0,4% boven de close."""
    return [100.0 * (1.0 + step) ** i for i in range(n)]


def falling_closes(n=180, step=0.006):
    """Stille downtrend: elke bar -0,6%; low 0,4% onder de close."""
    return [100.0 * (1.0 - step) ** i for i in range(n)]


def base_action(**over):
    action = {
        "action": "open", "coin": "BTC", "direction": "long",
        "leverage": 2, "margin_fraction": 0.05,
        "stop_loss": 98.0, "take_profit": 104.0, "rationale": "test",
    }
    action.update(over)
    return action


def ev_params(**over):
    params = {
        "universe": ["BTC"], "max_leverage": 5,
        "max_margin_fraction": 0.10, "max_open_positions": 3,
        "daily_loss_limit_pct": 5.0, "risk_profile": "balanced",
        "exit_engine": "model",
        "hard_risk_rules": False,
        "ev_gate": True, "ev_gate_mode": "shadow",
        "ev_min_ev_r": 0.2, "ev_min_samples": 30,
        "ev_horizon_bars": 96, "ev_same_regime_only": False,
    }
    params.update(over)
    return params


def fresh_account():
    return hl_analysis.new_account(1000.0, NOW)


class TestWinChanceEstimate(unittest.TestCase):
    def test_rising_market_long_wint_altijd(self):
        # Long, SL 2% onder, TP 2% boven: elke volgende bar raakt het TP.
        stats = hl_ev_gate.estimate_win_chance(
            candles_from_closes(rising_closes()), "long", 0.02, 0.02,
            {"horizon_bars": 96},
        )
        self.assertGreaterEqual(stats["samples"], 30)
        self.assertEqual(stats["win_chance"], 1.0)
        self.assertEqual(stats["losses"], 0)

    def test_falling_market_long_sl_raakt_eerst(self):
        # Long met SL dichtbij (0,5%) en TP ver weg (5%) in een dalende
        # markt: de low van de volgende bar (-1%) raakt het SL eerst.
        stats = hl_ev_gate.estimate_win_chance(
            candles_from_closes(falling_closes()), "long", 0.005, 0.05,
            {"horizon_bars": 96},
        )
        self.assertEqual(stats["win_chance"], 0.0)
        self.assertEqual(stats["wins"], 0)

    def test_falling_market_short_wint(self):
        stats = hl_ev_gate.estimate_win_chance(
            candles_from_closes(falling_closes()), "short", 0.02, 0.02,
            {"horizon_bars": 96},
        )
        self.assertEqual(stats["win_chance"], 1.0)

    def test_te_weinig_bars_geen_samples(self):
        stats = hl_ev_gate.estimate_win_chance(
            candles_from_closes([100.0] * 30), "long", 0.02, 0.02,
            {"horizon_bars": 96},
        )
        self.assertEqual(stats["samples"], 0)
        self.assertIsNone(stats["win_chance"])

    def test_lege_candles_is_neutraal(self):
        stats = hl_ev_gate.estimate_win_chance(
            None, "long", 0.02, 0.02, {"horizon_bars": 96}
        )
        self.assertIsNone(stats["win_chance"])


class TestGateEvaluate(unittest.TestCase):
    def test_goede_ev_is_pass(self):
        verdict = hl_ev_gate.gate_evaluate(
            base_action(), 100.0, candles_from_closes(rising_closes()),
            ev_params(), {},
        )
        self.assertEqual(verdict["verdict"], "pass")
        self.assertTrue(verdict["would_pass"])
        self.assertAlmostEqual(verdict["ev_r"], 2.0, places=2)  # 100% x R:R 2

    def test_slechte_ev_is_block(self):
        # Long in een dalende markt: winkans ~0 -> EV negatief.
        verdict = hl_ev_gate.gate_evaluate(
            base_action(), 100.0, candles_from_closes(falling_closes()),
            ev_params(), {},
        )
        self.assertEqual(verdict["verdict"], "block")
        self.assertFalse(verdict["would_pass"])
        self.assertIn("EV", verdict["reason"])
        self.assertIn("ev-gate", verdict["reason"])

    def test_te_weinig_samples_is_geen_data_en_doorgelaten(self):
        verdict = hl_ev_gate.gate_evaluate(
            base_action(), 100.0, candles_from_closes([100.0] * 30),
            ev_params(), {},
        )
        self.assertEqual(verdict["verdict"], "geen-data")
        self.assertTrue(verdict["would_pass"])
        self.assertIn("te weinig historische samples", verdict["reason"])

    def test_zonder_candles_is_geen_data(self):
        verdict = hl_ev_gate.gate_evaluate(
            base_action(), 100.0, None, ev_params(), {},
        )
        self.assertEqual(verdict["verdict"], "geen-data")
        self.assertTrue(verdict["would_pass"])

    def test_zonder_sl_tp_is_geen_data(self):
        verdict = hl_ev_gate.gate_evaluate(
            base_action(stop_loss=None), 100.0,
            candles_from_closes(rising_closes()), ev_params(), {},
        )
        self.assertEqual(verdict["verdict"], "geen-data")
        self.assertTrue(verdict["would_pass"])

    def test_regime_filter_houdt_ander_regime_buiten(self):
        # same_regime_only aan, maar het huidige regime (uit `regimes`)
        # komt niet voor in de historie -> geen samples -> geen-data.
        verdict = hl_ev_gate.gate_evaluate(
            base_action(), 100.0, candles_from_closes(rising_closes()),
            ev_params(ev_same_regime_only=True),
            {"BTC": {"regime": "FREE FALL", "trend": "down"}},
        )
        self.assertEqual(verdict["verdict"], "geen-data")
        self.assertTrue(verdict["would_pass"])
        self.assertEqual(verdict["samples"], 0)

    def test_regime_filter_met_rising_is_calm_en_telt_mee(self):
        verdict = hl_ev_gate.gate_evaluate(
            base_action(), 100.0, candles_from_closes(rising_closes()),
            ev_params(ev_same_regime_only=True,
                      regime_freefall_return_pct=-3.0),
            {"BTC": {"regime": "CALM", "trend": "up"}},
        )
        self.assertEqual(verdict["verdict"], "pass")
        self.assertGreaterEqual(verdict["samples"], 30)


class TestGateIntegration(unittest.TestCase):
    def apply(self, account, params, candles, price=100.0):
        return hl_analysis.apply_actions(
            account, [base_action()], {"BTC": price}, NOW, params, META,
        ) if not candles else hl_analysis.apply_actions(
            account, [base_action()], {"BTC": price}, NOW,
            {**params, "candles": {"BTC": candles}}, META,
        )

    def test_shadow_modus_laat_door_en_ject(self):
        account = fresh_account()
        events = self.apply(
            account, ev_params(), candles_from_closes(falling_closes())
        )
        self.assertEqual(events[0]["type"], "ev-shadow")
        self.assertEqual(events[1]["type"], "open")
        self.assertIn("BTC", account["positions"])
        tracker = account["ev_gate"]["positions"]["BTC"]
        self.assertEqual(tracker["verdict"], "block")
        self.assertFalse(tracker["would_pass"])

    def test_shadow_modus_goede_ev_geen_ev_shadow_event(self):
        account = fresh_account()
        events = self.apply(
            account, ev_params(), candles_from_closes(rising_closes())
        )
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "open")
        tracker = account["ev_gate"]["positions"]["BTC"]
        self.assertEqual(tracker["verdict"], "pass")

    def test_enforce_modus_blokkeert_slechte_ev(self):
        account = fresh_account()
        events = self.apply(
            account, ev_params(ev_gate_mode="enforce"),
            candles_from_closes(falling_closes()),
        )
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "rejected")
        self.assertIn("ev-gate", events[0]["reason"])
        self.assertNotIn("BTC", account["positions"])

    def test_enforce_modus_laat_goede_ev_door(self):
        account = fresh_account()
        events = self.apply(
            account, ev_params(ev_gate_mode="enforce"),
            candles_from_closes(rising_closes()),
        )
        self.assertEqual(events[0]["type"], "open")
        self.assertIn("BTC", account["positions"])

    def test_enforce_modus_laat_geen_data_door(self):
        account = fresh_account()
        events = self.apply(
            account, ev_params(ev_gate_mode="enforce"),
            candles_from_closes([100.0] * 30),
        )
        self.assertEqual(events[0]["type"], "open")

    def test_close_wordt_nooit_geblokkeerd(self):
        account = fresh_account()
        params = ev_params(ev_gate_mode="enforce")
        self.apply(account, params, candles_from_closes(rising_closes()))
        events = hl_analysis.apply_actions(
            account, [{"action": "close", "coin": "BTC"}],
            {"BTC": 101.0}, NOW, {**params, "candles": {}}, META,
        )
        self.assertEqual(events[0]["type"], "close")

    def test_gate_uit_biedat_v1v2_gedrag(self):
        account = fresh_account()
        params = ev_params()
        params["ev_gate"] = False
        events = self.apply(account, params, candles_from_closes(falling_closes()))
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "open")
        self.assertNotIn("ev_gate", account)

    def test_journaal_koppelt_verdict_aan_uitkomst(self):
        account = fresh_account()
        self.apply(account, ev_params(), candles_from_closes(falling_closes()))
        # Sluit op 98: long entry 100 met SL op 98 -> real_r = -1,0.
        hl_analysis.close_position(account, "BTC", 98.0, NOW, "stop")
        journal = account["ev_gate"]["journal"]
        self.assertEqual(len(journal), 1)
        entry = journal[0]
        self.assertEqual(entry["verdict"], "block")
        self.assertFalse(entry["would_pass"])
        self.assertAlmostEqual(entry["real_r"], -1.0, places=3)
        self.assertEqual(entry["reason"], "stop")
        summary = hl_ev_gate.ev_gate_summary(account)
        self.assertEqual(summary["tracked"], 1)
        self.assertEqual(summary["resolved"], 1)
        self.assertEqual(summary["would_block"], 1)
        self.assertAlmostEqual(summary["delta_r_if_enforced"], 1.0, places=2)

    def test_journaal_delta_positief_bij_verlies(self):
        account = fresh_account()
        self.apply(account, ev_params(), candles_from_closes(falling_closes()))
        hl_analysis.close_position(account, "BTC", 94.0, NOW, "stop")
        summary = hl_ev_gate.ev_gate_summary(account)
        # Geblokkeerde trade verloor 3R: forceren had dat gescheeld.
        self.assertAlmostEqual(summary["delta_r_if_enforced"], 3.0, places=1)


class TestSeedEnRapport(unittest.TestCase):
    def test_seed_roundtrip_bewaart_ev_journaal(self):
        account = fresh_account()
        params = ev_params()
        candles = candles_from_closes(rising_closes())
        hl_analysis.apply_actions(
            account, [base_action()], {"BTC": 100.0}, NOW,
            {**params, "candles": {"BTC": candles}}, META,
        )
        hl_analysis.close_position(account, "BTC", 104.0, NOW, "target")
        seed = hl_analysis.seed_from_account(account)
        self.assertEqual(len(seed["ev_journal"]), 1)
        restored = hl_analysis.account_from_seed(seed, NOW, 1000.0)
        entry = restored["ev_gate"]["journal"][0]
        self.assertEqual(entry["coin"], "BTC")
        self.assertEqual(entry["verdict"], "pass")
        self.assertTrue(entry["would_pass"])
        self.assertAlmostEqual(entry["real_r"], 2.0, places=1)
        summary = hl_ev_gate.ev_gate_summary(restored)
        self.assertEqual(summary["tracked"], 1)

    def test_oude_seed_zonder_ev_journaal_start_leeg(self):
        seed = {
            "version": 1, "balance": 1000.0, "realized_pnl": 0.0,
            "fees_paid": 0.0, "cycles": 0, "trades": [],
        }
        account = hl_analysis.account_from_seed(seed, NOW, 1000.0)
        self.assertEqual(account["ev_gate"]["journal"], [])

    def test_seed_met_kaput_ev_journaal_faalt_duidelijk(self):
        seed = {
            "version": 1, "balance": 1000.0, "realized_pnl": 0.0,
            "fees_paid": 0.0, "cycles": 0, "trades": [],
            "ev_journal": [{"coin": "BTC", "side": "zijkant"}],
        }
        with self.assertRaises(ValueError):
            hl_analysis.account_from_seed(seed, NOW, 1000.0)

    def test_rapport_bevat_ev_sectie_alleen_met_gate_aan(self):
        account = fresh_account()
        prices = {"BTC": 100.0}
        rows = hl_analysis.build_market_rows(prices, META, {})
        decision = {"market_view": "-", "rationale": "", "actions": []}
        report = hl_analysis.render_cycle_report(
            NOW, rows, account, prices, ev_params(), None, [], None,
            decision, [], "test",
        )
        self.assertIn("EV-gate (v5)", report)
        self.assertIn("shadow", report)

        off_params = ev_params()
        off_params["ev_gate"] = False
        report_off = hl_analysis.render_cycle_report(
            NOW, rows, account, prices, off_params, None, [], None,
            decision, [], "test",
        )
        self.assertNotIn("EV-gate (v5)", report_off)

    def test_events_block_renderd_ev_shadow(self):
        text = hl_analysis.events_block([
            {"type": "ev-shadow", "coin": "BTC", "side": "long",
             "win_chance": 0.38, "ev_r": -0.35, "samples": 45},
        ])
        self.assertIn("EV-SHADOW BTC long", text)
        self.assertIn("winkans 38%", text)
        self.assertIn("-0.35R", text)

    def test_prompt_bevat_geen_ev_data(self):
        # Shadow-puriteit: het model mag de EV-data niet zien.
        account = fresh_account()
        prices = {"BTC": 100.0}
        rows = hl_analysis.build_market_rows(prices, META, {})
        prompt = hl_analysis.build_cycle_prompt(
            rows, {}, account, prices, ev_params(), None, [], None, []
        )
        self.assertNotIn("EV-gate", prompt)
        self.assertNotIn("winkans", prompt.lower())


if __name__ == "__main__":
    unittest.main()
