"""Hyperliquid trading agent v5: EV-gate (verwachtingswaarde-poort).

Volledig deterministisch en stdlib-only: geen netwerk, geen imports uit
``hl_analysis`` (dat module importeert dit blad). Het idee komt uit de
probability-analyse van klassieke trading-platformen: vóór elke entry wordt
geschat hoe waarschijnlijk het is dat de prijs vóór het stop-loss eerst het
take-profit raakt, en wat de verwachtingswaarde (in R) van de trade dan is.

De schatting is puur empirisch en walk-forward over de candle-historie van
de coin zelf: voor elke historische bar wordt gesimuleerd dat de zelfde
trade (zelfde richting, SL/TP als *relatieve* afstanden) op de close van die
bar was geopend, waarna bar voor bar wordt gekeken of TP of SL eerder werd
geraakt (in dezelfde bar telt het SL eerst: conservatief). Optioneel worden
alleen historische bars in hetzelfde regime meegeteld (regime-filter), zodat
de kanspast bij de huidige markttoestand.

EV in R:  ev_r = winkans x R:R - (1 - winkans) x 1
met R:R = TP-afstand / SL-afstand van het daadwerkelijke voorstel. Fees zitten
bewust niet in de EV: de fee-throttle (v2) bewaakt die al apart.

Twee standen (``ev_gate_mode``):

- ``shadow``: de gate meekijken, nooit blokkeren. Elke open krijgt een
  verdict, het journaal koppelt het verdict later aan de uitkomst van de
  echte trade, zodat de evaluator kan meten wat forceren zou hebben
  opgeleverd (delta in R). Het model ziet de EV-data bewust niet.
- ``enforce``: opens met een negatieve EV onder de drempel worden geweigerd.
  Te weinig historische samples = geen verdict = doorgelaten (de gate
  blokkeert nooit op onbekendheid, alleen op gemeten negatieve EV).
"""

from __future__ import annotations

from typing import Any

from worker.workflows import hl_regime

EV_GATE_VERSION = 1
EV_GATE_MODES = ("shadow", "enforce")
EV_GATE_MAX_JOURNAL = 30  # vergeleken trades bewaard in de state
EV_GATE_MAX_LOG = 60      # ev-events bewaard in de state

_WARMUP_BARS = 20   # minimaal benodigde bars vóór de eerste simulatie
_REGIME_BARS = 60   # extra warmup als het regime-filter aan staat

_VERDICT_PASS = "pass"
_VERDICT_BLOCK = "block"
_VERDICT_NO_DATA = "geen-data"


def ev_cfg_from_params(params: dict[str, Any]) -> dict[str, Any]:
    """EV-knoppen uit de run-input -> gate-config."""
    return {
        "mode": str(params.get("ev_gate_mode", "shadow")),
        "min_ev_r": float(params.get("ev_min_ev_r", 0.2)),
        "min_samples": int(params.get("ev_min_samples", 30)),
        "horizon_bars": int(params.get("ev_horizon_bars", 96)),
        "same_regime_only": bool(params.get("ev_same_regime_only", True)),
    }


# --------------------------------------------------------------------------
# Empirische winkans-schatting (walk-forward, conservatief: SL eerst)
# --------------------------------------------------------------------------

def _simulate_walk(
    candles: list[dict[str, Any]],
    start: int,
    side: str,
    sl_pct: float,
    tp_pct: float,
    horizon: int,
) -> str:
    """Simuleer één historische entry op de close van bar ``start``.

    Retourneert "win" (TP eerst), "loss" (SL eerst) of "unresolved" (geen
    van beide binnen de horizon). Raakt één bar zowel SL als TP, dan telt
    dat als verlies: het slechtste geval is de maatstaf.
    """
    entry = float(candles[start]["c"])
    if entry <= 0:
        return "unresolved"
    if side == "long":
        sl_price = entry * (1.0 - sl_pct)
        tp_price = entry * (1.0 + tp_pct)
    else:
        sl_price = entry * (1.0 + sl_pct)
        tp_price = entry * (1.0 - tp_pct)
    end = min(start + 1 + horizon, len(candles))
    for j in range(start + 1, end):
        bar = candles[j]
        high = bar.get("h")
        low = bar.get("l")
        if not isinstance(high, (int, float)) or not isinstance(low, (int, float)):
            continue
        if side == "long":
            if low <= sl_price:
                return "loss"
            if high >= tp_price:
                return "win"
        else:
            if high >= sl_price:
                return "loss"
            if low <= tp_price:
                return "win"
    return "unresolved"


def estimate_win_chance(
    candles: list[dict[str, Any]] | None,
    side: str,
    sl_pct: float,
    tp_pct: float,
    cfg: dict[str, Any],
    regime_filter: str | None = None,
    regime_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Empirische TP-eerst-kans voor deze trade-geometrie.

    ``sl_pct``/``tp_pct`` zijn relatieve afstanden t.o.v. de entry (bijv.
    0,01 = 1%). Met ``regime_filter`` worden alleen historische bars
    meegeteld die op dat moment in hetzelfde regime zaten.
    """
    if not candles or sl_pct <= 0 or tp_pct <= 0:
        return {"samples": 0, "wins": 0, "losses": 0,
                "unresolved": 0, "win_chance": None}
    horizon = max(1, int(cfg.get("horizon_bars", 96)))
    warmup = _WARMUP_BARS
    if regime_filter is not None:
        warmup += _REGIME_BARS
    wins = losses = unresolved = 0
    for i in range(warmup, len(candles) - 1):
        if regime_filter is not None:
            info = hl_regime.classify_regime(candles[: i + 1], regime_cfg or {})
            if info is None or info.get("regime") != regime_filter:
                continue
        outcome = _simulate_walk(candles, i, side, sl_pct, tp_pct, horizon)
        if outcome == "win":
            wins += 1
        elif outcome == "loss":
            losses += 1
        else:
            unresolved += 1
    samples = wins + losses
    win_chance = (wins / samples) if samples > 0 else None
    return {
        "samples": samples,
        "wins": wins,
        "losses": losses,
        "unresolved": unresolved,
        "win_chance": win_chance,
    }


def gate_evaluate(
    action: dict[str, Any],
    price: float | None,
    candles: list[dict[str, Any]] | None,
    params: dict[str, Any],
    regimes: dict[str, dict[str, Any] | None] | None,
) -> dict[str, Any]:
    """EV-verdict voor één voorgestelde open (closes worden nooit geblokkeerd).

    Retourneert een verdict-dict: ``verdict`` is "pass", "block" of
    "geen-data"; ``would_pass`` geeft wat de gate in enforce-modus zou
    doen (te weinig samples = doorgelaten, nooit blokkeren op onbekendheid).
    """
    side = str(action.get("direction", "long")).lower()
    coin = str(action.get("coin", "")).upper()
    base = {
        "coin": coin,
        "side": side,
        "rr": None,
        "samples": 0,
        "wins": 0,
        "losses": 0,
        "unresolved": 0,
        "win_chance": None,
        "ev_r": None,
        "regime": None,
    }

    stop = action.get("stop_loss")
    target = action.get("take_profit")
    stop = float(stop) if isinstance(stop, (int, float)) else None
    target = float(target) if isinstance(target, (int, float)) else None
    if price is None or price <= 0 or stop is None or target is None or stop <= 0 or target <= 0:
        return {**base, "verdict": _VERDICT_NO_DATA, "would_pass": True,
                "reason": f"ev-gate: geen bruikbare SL/TP/prijs voor {coin}, entry doorgelaten"}

    sl_pct = abs(price - stop) / price
    tp_pct = abs(target - price) / price
    if sl_pct <= 0 or tp_pct <= 0:
        return {**base, "verdict": _VERDICT_NO_DATA, "would_pass": True,
                "reason": "ev-gate: SL of TP op de entry-prijs, entry doorgelaten"}

    rr = tp_pct / sl_pct
    base["rr"] = round(rr, 3)

    cfg = ev_cfg_from_params(params)
    regime = None
    regime_cfg = None
    if cfg["same_regime_only"]:
        info = (regimes or {}).get(coin)
        if info:
            regime = info.get("regime")
            regime_cfg = hl_regime.regime_cfg_from_params(params)

    stats = estimate_win_chance(
        candles, side, sl_pct, tp_pct, cfg,
        regime_filter=regime, regime_cfg=regime_cfg,
    )
    base.update({k: stats[k] for k in ("samples", "wins", "losses", "unresolved")})
    base["regime"] = regime

    min_samples = max(1, cfg["min_samples"])
    if stats["samples"] < min_samples:
        return {**base, "verdict": _VERDICT_NO_DATA, "would_pass": True,
                "reason": (
                    f"ev-gate: te weinig historische samples "
                    f"({stats['samples']} < {min_samples}), entry doorgelaten"
                )}

    win_chance = float(stats["win_chance"] or 0.0)
    ev_r = win_chance * rr - (1.0 - win_chance)
    base["win_chance"] = round(win_chance, 3)
    base["ev_r"] = round(ev_r, 3)

    if ev_r < cfg["min_ev_r"]:
        reason = (
            f"ev-gate: EV {ev_r:+.2f}R onder drempel {cfg['min_ev_r']:g}R "
            f"(winkans {win_chance * 100:.0f}%, {stats['samples']} samples, R:R {rr:.2f})"
        )
        return {**base, "verdict": _VERDICT_BLOCK, "would_pass": False, "reason": reason}
    reason = (
        f"ev-gate: EV {ev_r:+.2f}R >= drempel {cfg['min_ev_r']:g}R "
        f"(winkans {win_chance * 100:.0f}%, {stats['samples']} samples, R:R {rr:.2f})"
    )
    return {**base, "verdict": _VERDICT_PASS, "would_pass": True, "reason": reason}


# --------------------------------------------------------------------------
# Shadow-journaal: verdict bij open, uitkomst bij close (net als shadow-B)
# --------------------------------------------------------------------------

def _ev_gate_state() -> dict[str, Any]:
    return {
        "version": EV_GATE_VERSION,
        "journal": [],
        "positions": {},
        "log": [],
    }


def ev_gate_ensure(account: dict[str, Any]) -> None:
    """Maak of herstel de EV-gate-state op oudere accounts (idempotent)."""
    state = account.get("ev_gate")
    if not isinstance(state, dict) or state.get("version") != EV_GATE_VERSION:
        account["ev_gate"] = _ev_gate_state()


def _ev_trim(entries: list[dict[str, Any]], max_len: int) -> None:
    if len(entries) > max_len:
        del entries[:-max_len]


def _ev_log(account: dict[str, Any], event: dict[str, Any]) -> None:
    event = dict(event)
    event.setdefault("at", None)
    account["ev_gate"]["log"].append(event)
    _ev_trim(account["ev_gate"]["log"], EV_GATE_MAX_LOG)


def _verdict_fields(verdict: dict[str, Any] | None) -> dict[str, Any]:
    """Compacte, JSON-serialiseerbare samenvatting van een verdict."""
    verdict = verdict or {}
    return {
        "verdict": str(verdict.get("verdict", _VERDICT_NO_DATA)),
        "would_pass": bool(verdict.get("would_pass", True)),
        "win_chance": verdict.get("win_chance"),
        "ev_r": verdict.get("ev_r"),
        "rr": verdict.get("rr"),
        "samples": verdict.get("samples", 0),
        "regime": verdict.get("regime"),
    }


def ev_gate_on_open(
    account: dict[str, Any],
    position: dict[str, Any],
    verdict: dict[str, Any] | None,
    now_iso: str,
) -> None:
    """Start een EV-tracker voor een net geopende (echte) positie."""
    ev_gate_ensure(account)
    coin = str(position["coin"]).upper()
    tracker = {
        "coin": coin,
        "side": str(position["side"]),
        "entry_price": float(position["entry_price"]),
        "sl": position.get("stop_loss"),
        "opened_at": now_iso,
        **_verdict_fields(verdict),
    }
    account["ev_gate"]["positions"][coin] = tracker
    _ev_log(account, {
        "at": now_iso, "type": "track-open", "coin": coin,
        "side": tracker["side"], "verdict": tracker["verdict"],
        "ev_r": tracker["ev_r"],
    })


def ev_gate_on_close(
    account: dict[str, Any],
    position: dict[str, Any],
    exit_price: float,
    now_iso: str,
    reason: str,
) -> None:
    """Koppel het verdict van de entry aan de uitkomst van de echte trade."""
    state = account.get("ev_gate")
    if not isinstance(state, dict) or state.get("version") != EV_GATE_VERSION:
        return
    coin = str(position["coin"]).upper()
    tracker = state["positions"].pop(coin, None)
    if tracker is None:
        return
    entry_price = float(tracker["entry_price"])
    sl = tracker.get("sl")
    real_r = None
    if isinstance(sl, (int, float)) and sl > 0 and entry_price > 0:
        sl_dist = abs(entry_price - float(sl))
        if sl_dist > 0:
            direction = 1.0 if tracker["side"] == "long" else -1.0
            real_r = direction * (float(exit_price) - entry_price) / sl_dist
    journal_entry = {
        "coin": coin,
        "side": tracker["side"],
        "opened_at": tracker["opened_at"],
        "closed_at": now_iso,
        "reason": reason,
        **_verdict_fields(tracker),
        "real_r": round(real_r, 3) if real_r is not None else None,
    }
    state["journal"].append(journal_entry)
    _ev_trim(state["journal"], EV_GATE_MAX_JOURNAL)
    _ev_log(account, {
        "at": now_iso, "type": "track-close", "coin": coin,
        "reason": reason, "verdict": tracker["verdict"],
        "real_r": journal_entry["real_r"],
    })


def ev_gate_summary(account: dict[str, Any]) -> dict[str, Any]:
    """Cumulatieve EV-gate-statistieken over het journaal (deterministisch)."""
    state = account.get("ev_gate")
    journal = state.get("journal", []) if isinstance(state, dict) else []
    resolved = [j for j in journal if j.get("real_r") is not None]
    blocked = [j for j in resolved if j.get("would_pass") is False]
    passed = [j for j in resolved if j.get("would_pass") is True]
    verdicted = [j for j in journal if j.get("ev_r") is not None]
    sum_blocked_r = sum(float(j["real_r"]) for j in blocked)
    sum_passed_r = sum(float(j["real_r"]) for j in passed)
    return {
        "tracked": len(journal),
        "resolved": len(resolved),
        "with_verdict": len(verdicted),
        "avg_win_chance": (
            round(sum(float(j["win_chance"]) for j in verdicted
                      if j.get("win_chance") is not None) / len(verdicted), 3)
            if verdicted else None
        ),
        "avg_ev_r": (
            round(sum(float(j["ev_r"]) for j in verdicted) / len(verdicted), 3)
            if verdicted else None
        ),
        "would_block": len(blocked),
        "blocked_real_r": round(sum_blocked_r, 3),
        "passed_count": len(passed),
        "passed_real_r": round(sum_passed_r, 3),
        # Wat forceren zou hebben opgeleverd: de geblokkeerde trades waren
        # er dan niet geweest, dus delta = -som(real_r van geblokkeerde).
        "delta_r_if_enforced": round(-sum_blocked_r, 3),
    }


def ev_gate_report_lines(account: dict[str, Any], params: dict[str, Any]) -> list[str]:
    """Markdown-sectie voor het cyclusrapport (geen model-prompt-input).

    Wordt alleen aangeroepen met ``params['ev_gate']`` aan; een account
    zonder gate-state (bijv. net uit een oude seed) rendert gewoon nulwaarden.
    """
    state = account.get("ev_gate")
    if not isinstance(state, dict):
        state = {"version": EV_GATE_VERSION, "journal": [], "positions": {}, "log": []}
    cfg = ev_cfg_from_params(params)
    mode = cfg["mode"] if cfg["mode"] in EV_GATE_MODES else "shadow"
    summary = ev_gate_summary(account)
    lines = ["## EV-gate (v5)", ""]
    lines.append(
        f"**Modus: {mode}.** Verwachtingswaarde-poort vóór elke open: "
        "historische TP-eerst-vs-SL-eerst kans in dezelfde markttoestand, "
        "EV = winkans x R:R - (1 - winkans). "
        + (
            "De gate is nu aan het meeturen: verdicts worden bijgehouden, "
            "maar niets geblokkeerd."
            if mode == "shadow" else
            "Opens met EV onder de drempel worden geweigerd."
        )
    )
    lines.append("")
    lines.append(
        f"- Journaal: {summary['tracked']} trades gevolgd, "
        f"{summary['with_verdict']} met verdict"
        + (
            f", gem. winkans {summary['avg_win_chance'] * 100:.0f}%, "
            f"gem. EV {summary['avg_ev_r']:+.2f}R"
            if summary["avg_ev_r"] is not None else ""
        )
    )
    if summary["resolved"]:
        lines.append(
            f"- Zou geblokkeerd in enforce: {summary['would_block']} trades "
            f"(samen {summary['blocked_real_r']:+.2f}R); doorgelaten: "
            f"{summary['passed_count']} (samen {summary['passed_real_r']:+.2f}R). "
            f"Forceren zou tot nu toe {summary['delta_r_if_enforced']:+.2f}R "
            "verschil hebben gemaakt."
        )
    open_trackers = state.get("positions") or {}
    if open_trackers:
        lines.append("- Open trackers: " + ", ".join(
            f"{coin} {t['side']} ({t['verdict']}"
            + (f", EV {t['ev_r']:+.2f}R" if t.get("ev_r") is not None else "")
            + ")"
            for coin, t in sorted(open_trackers.items())
        ))
    journal = state.get("journal") or []
    if journal:
        lines.append("")
        lines.append("| Munt | Richting | Verdict | Winkans | EV | real R |")
        lines.append("|---|---|---|---|---|---|")
        for entry in journal[-5:]:
            wc = f"{entry['win_chance'] * 100:.0f}%" if entry.get("win_chance") is not None else "-"
            ev = f"{entry['ev_r']:+.2f}" if entry.get("ev_r") is not None else "-"
            rr = f"{entry['real_r']:+.2f}" if entry.get("real_r") is not None else "-"
            lines.append(
                f"| {entry['coin']} | {entry['side']} | {entry['verdict']} "
                f"| {wc} | {ev} | {rr} |"
            )
    return lines
