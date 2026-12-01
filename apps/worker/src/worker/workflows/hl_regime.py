"""Hyperliquid trading agent v5: regime-classifier, playbook en kill switch.

Volledig deterministisch en stdlib-only: geen netwerk, geen imports uit
``hl_analysis`` (dat module importeert juist dit blad). De classifier
sorteert per coin elke candle-reeks in precies een van vier regimes:

- CALM:      lage volatiliteit, duidelijke trend (op of neer).
- RANGING:   lage volatiliteit, geen trend, prijs vast in een band.
- NERVOUS:   volatiliteit stijgt snel (nu ver boven de eigen baseline).
- FREE FALL: scherpe daling met opgejaagde volatiliteit.

De kill switch is de laatste poort vóór elke order: drawdown-limiet,
regime-specifieke margeplafonds, een long-verbod in FREE FALL en een
entry-verbod zonder regime-data. Alles afgedwongen door de engine, nooit
overgelaten aan het model.
"""

from __future__ import annotations

from typing import Any

REGIMES = ("CALM", "RANGING", "NERVOUS", "FREE FALL")
UNKNOWN = "UNKNOWN"  # te weinig candles om te classificeren

_MIN_CANDLES = 60      # benodigd voor baseline + trend
_VOL_WINDOW = 15       # bars voor de actuele volatiliteit
_VOL_BASE = 60         # bars baseline vóór het vol-window
_TREND_BARS = 12       # lookback voor de trend-helling


def _closes(candles: list[dict[str, Any]] | None) -> list[float]:
    """Alleen geldige closes, oud->nieuw."""
    out = []
    for candle in candles or []:
        value = candle.get("c")
        if isinstance(value, (int, float)) and value > 0:
            out.append(float(value))
    return out


def _sma(values: list[float], period: int) -> float | None:
    if len(values) < period or period <= 0:
        return None
    return sum(values[-period:]) / period


def _returns_pct(values: list[float]) -> list[float]:
    """Procentsgewijze bar-returns."""
    return [
        (values[i] / values[i - 1] - 1.0) * 100.0
        for i in range(1, len(values))
        if values[i - 1] > 0
    ]


def _stdev(values: list[float]) -> float:
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    return (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5


def classify_regime(
    candles: list[dict[str, Any]] | None,
    cfg: dict[str, Any],
) -> dict[str, Any] | None:
    """Classificeer één coin; ``None`` bij te weinig data.

    Altijd in deze volgorde: FREE FALL > NERVOUS > CALM/RANGING, zodat
    noodsituaties nooit weggefilterd worden door een lagere categorie.
    """
    closes = _closes(candles)
    if len(closes) < _MIN_CANDLES:
        return None

    vol_window = int(cfg.get("vol_window", _VOL_WINDOW))
    vol_base = int(cfg.get("vol_base", _VOL_BASE))

    returns = _returns_pct(closes)
    recent = returns[-vol_window:]
    baseline = returns[-(vol_window + vol_base):-vol_window]
    vol_now = _stdev(recent)
    vol_then = _stdev(baseline) if baseline else 0.0
    vol_ratio = (vol_now / vol_then) if vol_then > 0 else 1.0

    price = closes[-1]
    sma20 = _sma(closes, 20)
    sma50 = _sma(closes, 50)
    trend = "sideways"
    if sma20 is not None and sma50 is not None:
        if sma20 > sma50 and price > sma50:
            trend = "up"
        elif sma20 < sma50 and price < sma50:
            trend = "down"

    # Helling van de SMA20 over de laatste _TREND_BARS bars: een "up"-trend
    # zonder helling is een range die toevallig hoog staat.
    slope_bars = closes[-(_TREND_BARS + 20):-_TREND_BARS] if len(closes) >= _TREND_BARS + 20 else None
    if sma20 is not None and slope_bars:
        sma20_past = _sma(slope_bars, 20)
        if sma20_past is not None and sma20_past > 0:
            slope_pct = (sma20 / sma20_past - 1.0) * 100.0
        else:
            slope_pct = 0.0
    else:
        slope_pct = 0.0
    if trend == "up" and slope_pct <= 0.1:
        trend = "sideways"
    if trend == "down" and slope_pct >= -0.1:
        trend = "sideways"

    # Rendement over de laatste 6 bars (ca. 1,5 uur op 15m).
    lookback = min(7, len(closes))
    return_6b = (closes[-1] / closes[-lookback] - 1.0) * 100.0

    freefall_ret = float(cfg.get("freefall_return_pct", -3.0))
    freefall_vol = float(cfg.get("freefall_vol_multiple", 1.5))
    nervous_vol = float(cfg.get("nervous_vol_multiple", 1.8))

    if return_6b <= freefall_ret and vol_ratio >= freefall_vol:
        regime = "FREE FALL"
    elif vol_ratio >= nervous_vol:
        regime = "NERVOUS"
    elif trend in ("up", "down"):
        regime = "CALM"
    else:
        regime = "RANGING"

    return {
        "regime": regime,
        "trend": trend,
        "vol_now": round(vol_now, 3),
        "vol_ratio": round(vol_ratio, 3),
        "return_6b": round(return_6b, 3),
        "slope_pct": round(slope_pct, 3),
        "price": price,
    }


def classify_all(
    candles: dict[str, list[dict[str, Any]]],
    cfg: dict[str, Any],
) -> dict[str, dict[str, Any] | None]:
    """Regime per coin; zonder candle-reeks ``None`` (geen entry, wel handelbaar)."""
    return {coin: classify_regime(rows, cfg) for coin, rows in candles.items()}


def regime_cfg_from_params(params: dict[str, Any]) -> dict[str, Any]:
    """v5-knoppen uit de run-input -> classifier-config."""
    return {
        "freefall_return_pct": float(params.get("regime_freefall_return_pct", -3.0)),
        "freefall_vol_multiple": float(params.get("regime_freefall_vol_multiple", 1.5)),
        "nervous_vol_multiple": float(params.get("regime_nervous_vol_multiple", 1.8)),
        "vol_window": _VOL_WINDOW,
        "vol_base": _VOL_BASE,
    }


# --------------------------------------------------------------------------
# Kill switch: laatste poort vóór elke order (deterministisch, engine-side)
# --------------------------------------------------------------------------

def kill_switch_check(
    action: dict[str, Any],
    equity: float,
    equity_high: float,
    params: dict[str, Any],
    regimes: dict[str, dict[str, Any] | None],
) -> tuple[bool, str]:
    """Regime- en drawdown-controle vóór een open; ``(ok, reden)``.

    Wordt ná :func:`hl_analysis.validate_action` gedraaid, dus alleen als
    de algemene risicoregels al passeren. Closes worden niet geblokkeerd:
    eruit kunnen is altijd toegestaan.
    """
    kind = str(action.get("action", "")).lower()
    if kind != "open":
        return True, "ok"

    coin = str(action.get("coin", "")).upper()
    info = regimes.get(coin)
    regime = (info or {}).get("regime")

    # 1. Drawdown-limiet: te ver van de equity-top -> geen nieuwe entries.
    kill_dd = float(params.get("regime_kill_dd_pct", 10.0))
    if equity_high > 0:
        drawdown_pct = (equity_high - equity) / equity_high * 100.0
        if drawdown_pct >= kill_dd:
            return False, (
                f"kill switch: drawdown {drawdown_pct:.1f}% >= limiet "
                f"{kill_dd:g}% vanaf de equity-top"
            )

    # 2. Geen regime-data (te weinig candles) -> geen nieuwe entry.
    if regime is None or regime == UNKNOWN:
        return False, f"kill switch: geen regime-data voor {coin}"

    side = str(action.get("direction", "")).lower()

    # 3. FREE FALL: longs zijn verboden; shorts alleen met gehalveerde marge.
    if regime == "FREE FALL":
        if side == "long":
            return False, "kill switch: geen longs in FREE FALL"
        margin_cap = float(params.get("regime_nervous_margin_cap", 0.025))
        margin = action.get("margin_fraction")
        if isinstance(margin, (int, float)) and float(margin) > margin_cap:
            return False, (
                f"kill switch: FREE FALL marge {margin:g} > cap {margin_cap:g}"
            )
        return True, "ok"

    # 4. NERVOUS: alleen kleine posities (marge-plafond).
    if regime == "NERVOUS":
        margin_cap = float(params.get("regime_nervous_margin_cap", 0.025))
        margin = action.get("margin_fraction")
        if isinstance(margin, (int, float)) and float(margin) > margin_cap:
            return False, (
                f"kill switch: NERVOUS marge {margin:g} > cap {margin_cap:g}"
            )

    return True, "ok"


# --------------------------------------------------------------------------
# Playbook: per regime strategie-instructies voor het model (Nederlands)
# --------------------------------------------------------------------------

_PLAYBOOK = {
    "CALM": (
        "Trend-following: volg de trend (up -> long-bias, down -> short-bias). "
        "Betreed op pullbacks richting de SMA20, zet de SL onder/boven de "
        "laatste structuur en de TP op de volgende weerstand/structuur. "
        "Alleen entry's in de richting van de trend."
    ),
    "RANGING": (
        "Mean-reversion: handel de bandranden (koop dicht bij de bodem, verkoop "
        "dicht bij de top van de band), kleinere marge en TP binnen de band. "
        "Niet op breakouts jagen; een break-out trade pas als de band écht breekt."
    ),
    "NERVOUS": (
        "Verdedigend: geen nieuwe entry's tenzij de setup zeer overtuigend is; "
        "houd de marge klein (de engine capteert dit hard), zet bredere stops "
        "vanwege de opgejaagde volatiliteit en bescherm open posities."
    ),
    "FREE FALL": (
        "Noodregime: geen nieuwe longs (de engine weigert ze toch). Shorts "
        "alleen klein met brede stop en snelle TP. Laten gaan van longs is "
        "duurder dan eruit stappen: de engine sluit longs in FREE FALL al af."
    ),
}


def regime_block_for_prompt(
    regimes: dict[str, dict[str, Any] | None],
) -> str:
    """Nederlands prompt-blok met de huidige regimes en het playbook."""
    lines = ["REGIMES (per coin geclassificeerd op de laatste bars):"]
    for coin in sorted(regimes):
        info = regimes[coin]
        if not info:
            lines.append(
                f"- {coin}: UNKNOWN (te weinig candle-data; nieuwe entry's "
                "worden geweigerd)"
            )
            continue
        lines.append(
            f"- {coin}: {info.get('regime', UNKNOWN)} (trend {info.get('trend', '-')}, "
            f"vol {info.get('vol_now', '-')}%, vol-ratio {info.get('vol_ratio', '-')}, "
            f"6-bar rendement {info.get('return_6b', '-')}%)"
        )
    lines.append("")
    lines.append("PLAYBOOK (kies per coin de strategie van zijn regime):")
    for name in REGIMES:
        lines.append(f"- {name}: {_PLAYBOOK[name]}")
    lines.append("")
    lines.append(
        "KILL SWITCH (door de engine afgedwongen): drawdown vanaf de equity-top "
        "boven de limiet, longs in FREE FALL, te grote marge in NERVOUS/FREE "
        "FALL en entry's zonder regime-data worden automatisch geweigerd. "
        "Posities waarvan het regime omslaat (longs in FREE FALL, shorts in "
        "een CALM-uptrend) sluit de engine voor je."
    )
    return "\n".join(lines)
