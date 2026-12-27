# Changelog

Alle uitbreidingen op de Hyperliquid paper-trading-agent (v1-v5).

## 2026-12-27 - v5: EV-gate (PR #8, revisie `509e531`)

Verwachtingswaarde-poort vóór elke voorgestelde open, naar het voorbeeld van
de probability-analyse uit klassieke trading-platforms:

- Empirische winkans: walk-forward over de candle-historie, per historische
  bar dezelfde trade-geometrie (SL/TP als relatieve afstanden) simuleren;
  TP-eerst vs SL-eerst (beide in één bar = SL, conservatief).
- EV in R: `winkans x R:R - (1 - winkans)`; fees bewust buiten de EV
  (de fee-throttle bewaakt die al).
- `shadow`-modus (default): alleen meten, journaal koppelt verdict aan
  `real_r`, rapporteert `delta_r_if_enforced`; het model ziet niets.
- `enforce`-modus: opens met EV onder `ev_min_ev_r` worden geweigerd;
  te weinig samples = doorgelaten (nooit blokkeren op onbekendheid).
- Knoppen: `ev_gate`, `ev_gate_mode`, `ev_min_ev_r` (0,2),
  `ev_min_samples` (30), `ev_horizon_bars` (96), `ev_same_regime_only`.
- Seed-rontrip via optioneel `ev_journal`; 27 nieuwe unittests
  (`test_v5_ev_gate.py`); gate staat default uit.

## 2026-12-01 - v5: dynamisch universum (PR #7, revisie `c6b9838`)

Elke cyclus maximaal `dynamic_max_extra` liquiditeits-munten bovenop het
vaste universum, gekozen op hoogste 24u USD-volume boven de drempel;
memecoins (ingebouwde denylist) en `dynamic_deny` nooit.

## 2026-12-01 - v5: regime-engine (PR #6, revisie `2c70588`)

Regime-classifier (CALM / RANGING / NERVOUS / FREE FALL) per coin per
cyclus, Nederlands playbook per regime, regime-exits (longs in FREE FALL,
shorts in CALM-uptrend) en een kill switch vóór elke open (drawdown-limiet,
long-verbod in FREE FALL, margeplafonds in NERVOUS/FREE FALL, geen entry
zonder regime-data).
