"""Hyperliquid trading agent: pure analysis core and paper-trading engine.

Everything in this module is deterministic and stdlib-only: parsing of
Hyperliquid public API responses, technical indicators, Fear & Greed and RSS
news parsing (same pattern as the crypto-market-scan agent), plus a complete
paper-trading account engine. Network calls live in the workflow activities
(``hyperliquid_agent.py``); this module only transforms data, so it is fully
unit-testable without any network access.

The paper engine approximates Hyperliquid perp mechanics:
- taker fee of 0.045% of notional on open and close;
- margin-based positions: opening locks ``margin`` in the position, closing
  returns ``margin + pnl - fee``;
- approximate liquidation price at ``entry * (1 -+ 0.9 / leverage)``;
- funding is not simulated (documented limitation);
- every order fills at the live mid price (paper, no slippage).
"""

from __future__ import annotations

import html
import math
import re
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from xml.etree import ElementTree as ET

from worker.workflows import hl_ev_gate, hl_regime

# -------------------------------------------------------------------------- 
# Constants
# --------------------------------------------------------------------------

TAKER_FEE_RATE = 0.00045  # Hyperliquid taker fee, ~4.5 bps of notional
LIQ_BUFFER = 0.9  # fraction of the 1/leverage distance used as liq distance
MAX_NEWS_TITLE_LEN = 200
MAX_TRADES_KEPT = 50
PROMPT_CANDLES = 24  # candles per coin offered to the model

INTERVALS = ("15m", "1h", "4h", "1d")

# Free public RSS feeds (no API key). Fetched in an activity; parsed here.
NEWS_FEEDS: dict[str, str] = {
    "cointelegraph": "https://cointelegraph.com/rss",
    "decrypt": "https://decrypt.co/feed",
    "coindesk": "https://www.coindesk.com/arc/outboundfeeds/rss/",
}

_SENTIMENT_POSITIVE = frozenset(
    {
        "surge", "surges", "surged", "surging",
        "soar", "soars", "soared", "soaring",
        "rally", "rallies", "rallied", "rallying",
        "bullish", "bull",
        "record", "highs", "ath",
        "gain", "gains", "gained", "gaining",
        "jump", "jumps", "jumped", "jumping",
        "boost", "boosts", "boosted", "boosting",
        "adoption", "adopts", "adopt",
        "approve", "approves", "approved", "approval",
        "inflow", "inflows",
        "upgrade", "upgrades", "upgraded",
        "partnership", "partnerships",
        "buy", "buys", "buying", "accumulation",
        "breakout", "breakouts",
        "recovery", "recovers", "recovered",
        "rise", "rises", "rising", "rose",
        "climb", "climbs", "climbing", "climbed",
        "uptrend", "green",
    }
)

_SENTIMENT_NEGATIVE = frozenset(
    {
        "crash", "crashes", "crashed", "crashing",
        "plunge", "plunges", "plunged", "plunging",
        "tumble", "tumbles", "tumbled", "tumbling",
        "slump", "slumps", "slumped", "slumping",
        "bearish", "bear",
        "loss", "losses",
        "hack", "hacks", "hacked", "hacking",
        "exploit", "exploits", "exploited",
        "breach", "breaches", "breached",
        "theft", "stolen",
        "sell-off", "selloff", "sell", "sells", "selling",
        "ban", "bans", "banned",
        "lawsuit", "sues", "sued",
        "fraud", "scam", "scams",
        "dump", "dumps", "dumped", "dumping",
        "fear", "fears",
        "liquidation", "liquidations",
        "outflow", "outflows",
        "warn", "warns", "warning", "warnings",
        "decline", "declines", "declined", "declining",
        "drop", "drops", "dropped", "dropping",
        "fall", "falls", "fell", "falling",
        "downtrend", "risk-off",
    }
)


# --------------------------------------------------------------------------
# Technical indicators
# --------------------------------------------------------------------------

def sma(values: list[float], period: int) -> float | None:
    """Simple moving average over the last ``period`` values."""
    if period <= 0 or len(values) < period:
        return None
    return sum(values[-period:]) / period


def rsi(closes: list[float], period: int = 14) -> float | None:
    """Wilder RSI over the last ``period`` closes."""
    if len(closes) < period + 1:
        return None
    gains = 0.0
    losses = 0.0
    for i in range(-period, 0):
        change = closes[i] - closes[i - 1]
        if change >= 0:
            gains += change
        else:
            losses -= change
    if losses == 0:
        return 100.0
    rs = (gains / period) / (losses / period)
    return 100.0 - 100.0 / (1.0 + rs)


def volatility_pct(closes: list[float], lookback: int = 30) -> float | None:
    """Stddev of the last ``lookback`` close-to-close returns, in percent."""
    if len(closes) < lookback + 1:
        return None
    returns = [
        (closes[i] - closes[i - 1]) / closes[i - 1]
        for i in range(len(closes) - lookback, len(closes))
    ]
    mean = sum(returns) / len(returns)
    var = sum((r - mean) ** 2 for r in returns) / len(returns)
    return math.sqrt(var) * 100.0


def classify_trend(price: float, sma_20: float | None, sma_50: float | None) -> str:
    """Dutch trend label based on price vs two SMAs."""
    if sma_20 is None or sma_50 is None:
        return "onbekend"
    if price > sma_20 > sma_50:
        return "stijgend"
    if price < sma_20 < sma_50:
        return "dalend"
    return "zijwaarts"


# --------------------------------------------------------------------------
# Hyperliquid public API parsing (POST /info, no key required)
# --------------------------------------------------------------------------

def _to_float(value: Any) -> float | None:
    """Best-effort float conversion; None for junk instead of a raise."""
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return result


def parse_all_mids(payload: dict[str, Any] | None) -> dict[str, float]:
    """``{"type":"allMids"}`` -> ``{coin: mid}``, only positive finite mids."""
    result: dict[str, float] = {}
    for key, value in (payload or {}).items():
        name = str(key)
        if name.startswith(("@", "#")) or not re.fullmatch(r"[A-Z0-9]{1,10}", name):
            continue  # spot pairs and other instruments; we only want perps
        mid = _to_float(value)
        if mid is not None and mid > 0:
            result[name] = mid
    return result


def parse_meta_and_ctxs(
    payload: list[Any] | None,
    coins: list[str],
) -> dict[str, dict[str, Any]]:
    """``{"type":"metaAndAssetCtxs"}`` -> per requested coin a market row.

    ``meta["universe"]`` and the ``assetCtxs`` list are index-aligned; both
    must exist for a coin to be included. Coins missing from the universe
    simply get no row (the caller treats them as untradeable).
    """
    if not isinstance(payload, list) or len(payload) < 2:
        return {}
    meta = payload[0] if isinstance(payload[0], dict) else {}
    ctxs = payload[1] if isinstance(payload[1], list) else []
    universe = meta.get("universe") or []
    rows: dict[str, dict[str, Any]] = {}
    wanted = {str(c).upper() for c in coins}
    for index, entry in enumerate(universe):
        name = str(entry.get("name", "")).upper()
        if name not in wanted or index >= len(ctxs):
            continue
        ctx = ctxs[index] if isinstance(ctxs[index], dict) else {}
        mark = _to_float(ctx.get("markPx"))
        prev = _to_float(ctx.get("prevDayPx"))
        day_change = None
        if mark is not None and prev is not None and prev > 0:
            day_change = (mark - prev) / prev * 100.0
        rows[name] = {
            "coin": name,
            "mark_px": mark,
            "mid_px": _to_float(ctx.get("midPx")),
            "funding": _to_float(ctx.get("funding")),
            "open_interest": _to_float(ctx.get("openInterest")),
            "day_ntl_vlm": _to_float(ctx.get("dayNtlVlm")),
            "prev_day_px": prev,
            "day_change_pct": day_change,
            "max_leverage": _to_int(entry.get("maxLeverage")),
        }
    return rows


# v5 dynamisch universum: memecoins en rage-tickers worden nooit gekozen,
# hoe hoog hun volume ook is. Aanvullend via de run-input `dynamic_deny`.
MEMECOIN_DENYLIST = frozenset({
    "DOGE", "SHIB", "PEPE", "WIF", "BONK", "FLOKI", "BABYDOGE",
    "FARTCOIN", "TST", "PNUT", "GOAT", "MOODENG", "CHILLGUY",
    "TRUMP", "MELANIA", "PEPECOIN", "POPCAT", "MEW", "TURBO",
})


def select_dynamic_coins(
    payload: list[Any] | None,
    fixed_universe: list[str],
    max_extra: int,
    min_day_volume_usd: float,
    extra_denied: list[str] | None = None,
) -> list[str]:
    """Kies per cyclus extra munten bovenop het vaste universum.

    Deterministisch: alleen coins met voldoende liquiditeit (24u
    USD-volume >= ``min_day_volume_usd``), nooit het vaste universum,
    nooit (mogelijke) memecoins en nooit expliciet geweigerde tickers.
    Rangschikking op hoogste 24u-volume, max ``max_extra`` stuks.
    Geeft een lege lijst terug als er geen kandidaat door de filters
    komt: het vaste universum draait dan gewoon alleen.
    """
    if not isinstance(payload, list) or len(payload) < 2 or max_extra <= 0:
        return []
    meta = payload[0] if isinstance(payload[0], dict) else {}
    ctxs = payload[1] if isinstance(payload[1], list) else []
    universe = meta.get("universe") or []
    fixed = {str(c).upper() for c in fixed_universe}
    denied = MEMECOIN_DENYLIST | {str(c).upper() for c in (extra_denied or [])}
    candidates: list[tuple[float, str]] = []
    for index, entry in enumerate(universe):
        if not isinstance(entry, dict) or index >= len(ctxs):
            continue
        name = str(entry.get("name", "")).upper()
        if not name or name in fixed or name in denied:
            continue
        ctx = ctxs[index] if isinstance(ctxs[index], dict) else {}
        volume = _to_float(ctx.get("dayNtlVlm"))
        mark = _to_float(ctx.get("markPx"))
        if volume is None or mark is None or mark <= 0:
            continue
        if volume < float(min_day_volume_usd):
            continue
        candidates.append((volume, name))
    candidates.sort(reverse=True)
    return [name for _, name in candidates[:max(max_extra, 0)]]


def _to_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_candles(rows: list[Any] | None) -> list[dict[str, Any]]:
    """``candleSnapshot`` rows -> normalized candles, oldest first."""
    result: list[dict[str, Any]] = []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        t = _to_int(row.get("t"))
        o = _to_float(row.get("o"))
        h = _to_float(row.get("h"))
        low = _to_float(row.get("l"))
        c = _to_float(row.get("c"))
        v = _to_float(row.get("v"))
        if None in (t, o, h, low, c) or v is None:
            continue
        result.append(
            {"t": t, "o": o, "h": h, "l": low, "c": c, "v": v}
        )
    result.sort(key=lambda candle: candle["t"])
    return result


def build_market_rows(
    mids: dict[str, float],
    meta_rows: dict[str, dict[str, Any]],
    candles: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Combine mids, meta and candles into one analysis row per coin.

    A coin needs at least a current mid price to be included; indicators are
    added whenever enough candles exist. All values are rounded for prompt
    and report use.
    """
    rows: list[dict[str, Any]] = []
    for coin in sorted(mids):
        price = mids[coin]
        meta = meta_rows.get(coin, {})
        candle_list = candles.get(coin, [])
        closes = [candle["c"] for candle in candle_list]
        sma_20 = sma(closes, 20)
        sma_50 = sma(closes, 50)
        rows.append(
            {
                "coin": coin,
                "price": price,
                "day_change_pct": meta.get("day_change_pct"),
                "funding": meta.get("funding"),
                "open_interest": meta.get("open_interest"),
                "day_ntl_vlm": meta.get("day_ntl_vlm"),
                "max_leverage": meta.get("max_leverage"),
                "rsi_14": round(rsi(closes), 1) if rsi(closes) is not None else None,
                "sma_20": round(sma_20, 4) if sma_20 is not None else None,
                "sma_50": round(sma_50, 4) if sma_50 is not None else None,
                "volatility_pct": (
                    round(volatility_pct(closes), 2)
                    if volatility_pct(closes) is not None
                    else None
                ),
                "trend": classify_trend(price, sma_20, sma_50),
                "candles": len(candle_list),
            }
        )
    return rows


# --------------------------------------------------------------------------
# Fear & Greed (alternative.me) and news (RSS), same pattern as the scan agent
# --------------------------------------------------------------------------

def parse_fear_greed(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    """Normalize the alternative.me Fear & Greed response; None if unusable."""
    data = (payload or {}).get("data") or []
    values: list[int] = []
    for entry in data:
        try:
            values.append(int(str(entry.get("value")).strip()))
        except (TypeError, ValueError):
            values.append(-1)
    if not data or values[0] < 0:
        return None

    def _value_at(index: int) -> int | None:
        if index >= len(values) or values[index] < 0:
            return None
        return values[index]

    value = values[0]
    yesterday = _value_at(1)
    last_week = _value_at(7)
    return {
        "value": value,
        "classification": str(data[0].get("value_classification", "onbekend")),
        "value_yesterday": yesterday,
        "value_last_week": last_week,
        "change_1d": value - yesterday if yesterday is not None else None,
        "change_7d": value - last_week if last_week is not None else None,
    }


def strip_html(text: str) -> str:
    """Remove HTML tags/entities and collapse whitespace in feed text."""
    cleaned = re.sub(r"<[^>]+>", " ", text or "")
    cleaned = html.unescape(cleaned)
    return " ".join(cleaned.split())


def score_headline_sentiment(title: str) -> int:
    """Deterministic keyword score for one headline, clamped to [-2, +2]."""
    tokens = re.findall(r"[a-z0-9'-]+", (title or "").lower())
    score = 0
    for token in tokens:
        if token in _SENTIMENT_POSITIVE:
            score += 1
        elif token in _SENTIMENT_NEGATIVE:
            score -= 1
    return max(-2, min(2, score))


def sentiment_label(score: int) -> str:
    """Dutch label for a headline score."""
    if score > 0:
        return "positief"
    if score < 0:
        return "negatief"
    return "neutraal"


def parse_rss_feed(xml_text: str, source: str) -> list[dict[str, Any]]:
    """Parse one RSS 2.0 feed body; malformed input never raises."""
    try:
        root = ET.fromstring(xml_text or "")
    except ET.ParseError:
        return []
    items: list[dict[str, Any]] = []
    for element in root.findall(".//item"):
        raw_title = strip_html(element.findtext("title") or "")
        if not raw_title:
            continue
        url = (element.findtext("link") or element.findtext("guid") or "").strip()
        published: str | None = None
        try:
            published = parsedate_to_datetime(
                (element.findtext("pubDate") or "").strip()
            ).isoformat()
        except (TypeError, ValueError):
            published = None
        items.append(
            {
                "title": raw_title[:MAX_NEWS_TITLE_LEN],
                "url": url,
                "published": published,
                "source": source,
            }
        )
    return items


def merge_news(
    feeds: dict[str, list[dict[str, Any]]],
    max_items: int = 10,
    lookback_hours: int = 48,
) -> list[dict[str, Any]]:
    """Deduplicate, age-filter (relative to newest item), sort and score."""
    merged: list[dict[str, Any]] = []
    for items in feeds.values():
        merged.extend(items)

    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for item in merged:
        key = re.sub(r"[^a-z0-9]+", "", item["title"].lower())
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(item)

    unique.sort(key=lambda it: it.get("published") or "", reverse=True)

    newest_iso = next((it.get("published") for it in unique if it.get("published")), None)
    if newest_iso is not None:
        try:
            cutoff = datetime.fromisoformat(newest_iso) - timedelta(hours=lookback_hours)
            age_ok: list[dict[str, Any]] = []
            for item in unique:
                iso = item.get("published")
                if not iso or datetime.fromisoformat(iso) >= cutoff:
                    age_ok.append(item)
            unique = age_ok
        except ValueError:  # pragma: no cover - parse_rss_feed guarantees ISO
            pass

    result: list[dict[str, Any]] = []
    for item in unique[: max(1, max_items)]:
        score = score_headline_sentiment(item["title"])
        result.append(
            {
                "title": item["title"],
                "source": item.get("source", "onbekend"),
                "published": item.get("published"),
                "url": item.get("url", ""),
                "sentiment_score": score,
                "sentiment": sentiment_label(score),
            }
        )
    return result


def summarize_news_sentiment(news: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Aggregate the per-headline scores into one summary block."""
    if not news:
        return None
    scores = [int(item.get("sentiment_score", 0)) for item in news]
    positive = sum(1 for s in scores if s > 0)
    negative = sum(1 for s in scores if s < 0)
    neutral = len(scores) - positive - negative
    avg = round(sum(scores) / len(scores), 2)
    if avg >= 0.5:
        label = "positief"
    elif avg <= -0.5:
        label = "negatief"
    else:
        label = "neutraal"
    return {
        "average_score": avg,
        "label": label,
        "positive": positive,
        "negative": negative,
        "neutral": neutral,
        "total": len(scores),
    }


def coin_mention_counts(
    news: list[dict[str, Any]],
    coins: list[str],
) -> list[dict[str, Any]]:
    """Count which universe coins appear in the headlines (word boundary)."""
    if not news:
        return []
    titles = [item.get("title", "").lower() for item in news]
    counts: list[dict[str, Any]] = []
    for coin in coins:
        key = str(coin).lower()
        if len(key) < 3:
            continue
        regex = re.compile(r"\b" + re.escape(key) + r"(?:s|es)?\b")
        count = sum(1 for title in titles if regex.search(title))
        if count > 0:
            counts.append({"coin": str(coin), "count": count})
    counts.sort(key=lambda c: (-c["count"], c["coin"]))
    return counts


# --------------------------------------------------------------------------
# Paper account engine (pure, deterministic)
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# Shadow exit-ladder: R-gebaseerd exit-systeem (Upgrade B, shadow-modus)
#
# Meekijk-modus: de ladder berekent per open positie wat het R-gebaseerde
# exit-systeem ZOU doen. 1R = initiële SL-afstand x size (USD).
#   - uPnL >= +1R: SL naar breakeven (entry + rondje taker-fees)   "BE-lock"
#   - uPnL >= +2R: SL trailt op 1R achter het gunstigste prijspunt "trailing"
# De ladder voert NIETS uit: ze wijzigt geen posities, SL/TP of balans en
# blokkeert geen enkele actie. Ze logt schaduwevents en een journaal dat per
# gesloten trade de echte exit (model/stop/target/liquidatie) vergelijkt met
# de ladder-exit. De model-prompt krijgt deze data bewust NIET te zien, zodat
# het beslisgedrag van de agent en daarmee de vergelijking zuiver blijven.
# --------------------------------------------------------------------------

SHADOW_B_VERSION = 1
SHADOW_B_MAX_LOG = 60  # schaduwevents bewaard in de state
SHADOW_B_MAX_JOURNAL = 30  # vergeleken trades bewaard in de state

_SHADOW_PHASE_LABELS = {0: "initieel", 1: "BE-lock", 2: "trailing"}


def _shadow_b_state() -> dict[str, Any]:
    """Versie-getagde shadow-state (JSON-serialiseerbaar, engine-owned)."""
    return {
        "version": SHADOW_B_VERSION,
        "mode": "shadow",
        "risk_pct": 1.0,  # beoogd risico per trade (informatief; sizing bepaalt het model)
        "positions": {},
        "log": [],
        "journal": [],
    }


def shadow_b_ensure(account: dict[str, Any]) -> None:
    """Maak of herstel de shadow-state op oudere accounts (idempotent)."""
    state = account.get("shadow_b")
    if not isinstance(state, dict) or state.get("version") != SHADOW_B_VERSION:
        account["shadow_b"] = _shadow_b_state()


def _shadow_trim(entries: list[dict[str, Any]], max_len: int) -> None:
    if len(entries) > max_len:
        del entries[:-max_len]


def _shadow_log(account: dict[str, Any], event: dict[str, Any]) -> None:
    event = dict(event)
    event.setdefault("at", None)
    account["shadow_b"]["log"].append(event)
    _shadow_trim(account["shadow_b"]["log"], SHADOW_B_MAX_LOG)


def _shadow_r_from_price(tracker: dict[str, Any], price: float) -> float | None:
    """R van een prijs t.o.v. entry; None zolang er geen SL-afstand is."""
    sl = tracker.get("actual_sl")
    if not sl:
        return None
    sl_dist = abs(tracker["entry_price"] - sl)
    if sl_dist <= 0:
        return None
    direction = 1.0 if tracker["side"] == "long" else -1.0
    return direction * (price - tracker["entry_price"]) / sl_dist


def shadow_b_on_open(
    account: dict[str, Any],
    position: dict[str, Any],
    now_iso: str,
) -> None:
    """Start een schaduwtracker voor een net geopende (echte) positie."""
    shadow_b_ensure(account)
    coin = str(position["coin"]).upper()
    entry_price = float(position["entry_price"])
    sl = position.get("stop_loss")
    side = str(position["side"])
    direction = 1.0 if side == "long" else -1.0
    unit_fee = entry_price * TAKER_FEE_RATE * 2  # rondje taker-fees per unit
    tracker = {
        "coin": coin,
        "side": side,
        "entry_price": entry_price,
        "actual_sl": sl,
        "actual_tp": position.get("take_profit"),
        "opened_at": now_iso,
        "r_unit_usd": round(abs(entry_price - sl) * position["size"], 4) if sl else None,
        "be_price": entry_price + direction * unit_fee,
        "phase": 0,
        "shadow_stop": sl,
        "fav_price": entry_price,  # gunstigste prijs sinds entry
        "mfe_r": 0.0,
        "mae_r": 0.0,
        "shadow_exit": None,
    }
    account["shadow_b"]["positions"][coin] = tracker
    _shadow_log(
        account,
        {
            "at": now_iso,
            "type": "track-open",
            "coin": coin,
            "side": side,
            "entry": entry_price,
            "actual_sl": sl,
            "r_unit_usd": tracker["r_unit_usd"],
        },
    )


def shadow_b_on_close(
    account: dict[str, Any],
    coin: str,
    exit_price: float,
    now_iso: str,
    real_reason: str,
) -> None:
    """Vergelijk een echte close met de ladder en journaliseer het resultaat."""
    state = account.get("shadow_b")
    if not isinstance(state, dict) or state.get("version") != SHADOW_B_VERSION:
        return
    tracker = state["positions"].pop(str(coin).upper(), None)
    if tracker is None:
        return
    real_r = _shadow_r_from_price(tracker, float(exit_price))
    shadow_exit = tracker.get("shadow_exit")
    entry = {
        "coin": tracker["coin"],
        "side": tracker["side"],
        "opened_at": tracker["opened_at"],
        "closed_at": now_iso,
        "reason": real_reason,
        "r_unit_usd": tracker["r_unit_usd"],
        "mfe_r": round(tracker["mfe_r"], 3),
        "mae_r": round(tracker["mae_r"], 3),
        "phase_at_close": tracker["phase"],
        "shadow_stop_at_close": tracker.get("shadow_stop"),
        "real_exit_price": exit_price,
        "real_r": round(real_r, 3) if real_r is not None else None,
        "shadow_exit": shadow_exit,
        "shadow_r": shadow_exit.get("r") if shadow_exit else None,
        "delta_r": None,
        "comparison": "onbekend",
    }
    if tracker.get("r_unit_usd") is None:
        entry["comparison"] = "geen-SL: ladder inactief"
    elif shadow_exit:
        entry["comparison"] = "ladder-eerst"
        if entry["shadow_r"] is not None and real_r is not None:
            entry["delta_r"] = round(entry["shadow_r"] - entry["real_r"], 3)
    else:
        # echte exit terwijl de ladder nog actief was: ladder zou langer
        # hebben vastgehouden; het eindresultaat daarvan is onbekend.
        entry["comparison"] = "echte-exit-eerst"
    state["journal"].append(entry)
    _shadow_trim(state["journal"], SHADOW_B_MAX_JOURNAL)
    _shadow_log(
        account,
        {
            "at": now_iso,
            "type": "track-close",
            "coin": tracker["coin"],
            "reason": real_reason,
            "real_r": entry["real_r"],
            "shadow_exit": bool(shadow_exit),
            "comparison": entry["comparison"],
        },
    )


def shadow_b_update(
    account: dict[str, Any],
    prices: dict[str, float],
    now_iso: str,
) -> list[dict[str, Any]]:
    """Voer de ladder één keer uit in shadow: trackers bijwerken, niets uitvoeren.

    Aanroepen met verse prijzen in elke cyclus en in elke guard-stap. Retourneert
    de schaduwevents van deze run (informatief, nooit echte engine-events).
    """
    shadow_b_ensure(account)
    events: list[dict[str, Any]] = []
    trackers = account["shadow_b"]["positions"]
    for coin in sorted(list(trackers)):
        tracker = trackers.get(coin)
        position = account["positions"].get(coin)
        price = prices.get(coin)
        if tracker is None or position is None or price is None:
            continue
        if tracker.get("shadow_exit"):
            continue  # ladder al uitgestapt; de echte trade loopt door
        direction = 1.0 if tracker["side"] == "long" else -1.0
        r = _shadow_r_from_price(tracker, price)
        if r is not None:
            tracker["mfe_r"] = max(tracker["mfe_r"], r)
            tracker["mae_r"] = min(tracker["mae_r"], r)
        if direction * (price - tracker["fav_price"]) > 0:
            tracker["fav_price"] = price

        sl_dist = None
        if tracker.get("actual_sl"):
            sl_dist = abs(tracker["entry_price"] - tracker["actual_sl"])

        # 1) Exitcheck eerst (conservatief): raakt de prijs de ladder-SL?
        stop = tracker.get("shadow_stop")
        if stop is not None and direction * (price - stop) <= 0:
            r_exit = _shadow_r_from_price(tracker, stop)
            phase = tracker["phase"]
            reason = "shadow-stop" if phase == 0 else (
                "shadow-BE-lock" if phase == 1 else "shadow-trailing-stop"
            )
            exit_event = {
                "at": now_iso,
                "price": round(float(stop), 6),
                "r": round(r_exit, 3) if r_exit is not None else None,
                "phase": phase,
                "reason": reason,
            }
            tracker["shadow_exit"] = exit_event
            events.append({"type": "shadow-exit", "coin": coin, **exit_event})
            _shadow_log(account, {"at": now_iso, "type": "shadow-exit", "coin": coin, **exit_event})
            continue

        # 2) Fase-upgrades daarna (alleen met een geldige SL-afstand en R).
        if sl_dist and r is not None:
            if tracker["phase"] == 0 and r >= 1.0:
                tracker["phase"] = 1
                tracker["shadow_stop"] = tracker["be_price"]
                events.append({"type": "shadow-be-lock", "coin": coin, "at": now_iso,
                               "level": round(tracker["be_price"], 6), "r": round(r, 3)})
                _shadow_log(account, {"at": now_iso, "type": "be-lock", "coin": coin,
                                      "level": round(tracker["be_price"], 6), "r": round(r, 3)})
            if tracker["phase"] == 1 and r >= 2.0:
                tracker["phase"] = 2
                events.append({"type": "shadow-trailing-start", "coin": coin, "at": now_iso,
                               "r": round(r, 3)})
                _shadow_log(account, {"at": now_iso, "type": "trailing-start", "coin": coin,
                                      "r": round(r, 3)})
            if tracker["phase"] == 2:
                trail_level = tracker["fav_price"] - direction * sl_dist
                if direction * (trail_level - float(tracker["shadow_stop"])) > 0:
                    tracker["shadow_stop"] = round(trail_level, 6)
                    events.append({"type": "shadow-trail-update", "coin": coin, "at": now_iso,
                                   "level": tracker["shadow_stop"]})
                    _shadow_log(account, {"at": now_iso, "type": "trail-update", "coin": coin,
                                          "level": tracker["shadow_stop"]})
    return events


def shadow_b_summary(account: dict[str, Any]) -> dict[str, Any]:
    """Cumulatieve shadow-statistieken over het journaal (deterministisch)."""
    state = account.get("shadow_b")
    journal = state.get("journal", []) if isinstance(state, dict) else []
    resolved = [j for j in journal if j.get("delta_r") is not None]
    sum_real = sum(j["real_r"] for j in resolved)
    sum_shadow = sum(j["shadow_r"] for j in resolved)
    return {
        "trades": len(journal),
        "resolved": len(resolved),
        "sum_real_r": round(sum_real, 3),
        "sum_shadow_r": round(sum_shadow, 3),
        "delta_r": round(sum_shadow - sum_real, 3),
        "unresolved": len(journal) - len(resolved),
    }


def shadow_b_report_lines(account: dict[str, Any], prices: dict[str, float]) -> list[str]:
    """Markdown-sectie voor het cyclusrapport (geen model-prompt-input)."""
    state = account.get("shadow_b")
    if not isinstance(state, dict) or state.get("version") != SHADOW_B_VERSION:
        return []
    trackers = state.get("positions") or {}
    journal = state.get("journal") or []
    if not trackers and not journal:
        return []
    lines = [
        "## Shadow-exitladder (Upgrade B, meekijkend)",
        "",
        "*R-gebaseerd exit-systeem in test: logt wat de ladder zou doen "
        "(BE-lock op +1R, trailing vanaf +2R) zonder iets uit te voeren. "
        "Het model ziet deze data bewust niet, zodat de vergelijking zuiver blijft.*",
        "",
    ]
    if trackers:
        lines.append("| Coin | Richting | R nu | MFE-R | MAE-R | Fase | Shadow-SL | Status |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for coin, tracker in sorted(trackers.items()):
            price = prices.get(coin)
            r_now = _shadow_r_from_price(tracker, price) if price else None
            shadow_exit = tracker.get("shadow_exit")
            status = (
                f"schaduw-exit op {_fmt_price(shadow_exit['price'])} (r {shadow_exit['r']})"
                if shadow_exit
                else "ladder actief"
            )
            lines.append(
                f"| {coin} | {tracker['side']} | {_fmt_num(r_now, 2)} | "
                f"{_fmt_num(tracker['mfe_r'], 2)} | {_fmt_num(tracker['mae_r'], 2)} | "
                f"{_SHADOW_PHASE_LABELS.get(tracker['phase'], tracker['phase'])} | "
                f"{_fmt_price(tracker.get('shadow_stop')) if tracker.get('shadow_stop') else '-'} | {status} |"
            )
        lines.append("")
    summary = shadow_b_summary(account)
    if summary["resolved"]:
        lines.append(
            f"- **Vergelijking tot nu toe:** {summary['resolved']} vergeleken trades: "
            f"echte exits {summary['sum_real_r']:+.2f} R vs ladder {summary['sum_shadow_r']:+.2f} R "
            f"(**delta {summary['delta_r']:+.2f} R** voor de ladder), "
            f"{summary['trades']} gejounnaalde trades totaal."
        )
    elif summary["trades"]:
        lines.append(
            f"- Nog geen volledig vergeleken trades ({summary['trades']} gejournalaal; "
            "de vergelijking vult zich zodra ladder- en echte exit samenkomen)."
        )
    recent_log = (state.get("log") or [])[-3:]
    if recent_log:
        lines.append("- Laatste schaduwevents: " + "; ".join(
            f"{e.get('type')} {e.get('coin', '')}".strip() for e in recent_log
        ))
    return lines


# ---------------------------------------------------------------------------
# Live trailing-ladder (v2 exit-engine; promotie van Upgrade B)
#
# In v2 (``exit_engine == "ladder"``) beheert de ladder de exits ZELF, in
# plaats van alleen model-close/SL/TP. 1R = initiële SL-afstand x size (USD).
#   - uPnL >= be_lock_r (default +1R): SL naar breakeven + rondje fees
#   - uPnL >= trail_start_r (default +2R): SL trailt trail_dist_r (default
#     1R) achter de gunstigste prijs
#   - optioneel tp_r: take-profit op entry + tp_r x SL-afstand (engine legt
#     die bij de open over het model-TP heen, 0 = uit)
# De ladder wijzigt de ECHTE stop_loss van de positie en sluit bij een
# ladder-stop via de gewone engine (fees, balans en journaal kloppen daardoor
# gewoon). Alle knoppen zitten in de run-input zodat zonder herdeploy te
# tunen is. In v1-modus (``exit_engine == "model"``) gebeurt hier niets.
# ---------------------------------------------------------------------------

LADDER_VERSION = 1

_LADDER_PHASE_LABELS = {0: "initieel", 1: "BE-lock", 2: "trailing"}

# Exit-redenen die als "stop-type" tellen voor de cooldown-regel (v2).
STOP_REASONS = ("stop", "ladder-stop", "ladder-be-lock", "ladder-trailing-stop")

_LADDER_REASON_BY_PHASE = {0: "ladder-stop", 1: "ladder-be-lock", 2: "ladder-trailing-stop"}


def ladder_cfg_from_params(params: dict[str, Any]) -> dict[str, float]:
    """Normaliseer de ladder-knoppen uit ``params`` (defaults = v1-shadow)."""
    cfg = params.get("ladder_cfg") if isinstance(params.get("ladder_cfg"), dict) else {}
    return {
        "be_lock_r": max(0.1, float(cfg.get("be_lock_r", 1.0))),
        "trail_start_r": max(0.2, float(cfg.get("trail_start_r", 2.0))),
        "trail_dist_r": max(0.1, float(cfg.get("trail_dist_r", 1.0))),
        "tp_r": max(0.0, float(cfg.get("tp_r", 0.0))),
    }


def ladder_state_for(position: dict[str, Any]) -> dict[str, Any] | None:
    """Ladder-tracking voor een net geopende positie; None zonder SL."""
    sl = position.get("stop_loss")
    entry_price = float(position["entry_price"])
    if not sl:
        return None
    direction = 1.0 if position["side"] == "long" else -1.0
    unit_fee = entry_price * TAKER_FEE_RATE * 2  # rondje taker-fees per unit
    return {
        "version": LADDER_VERSION,
        "phase": 0,
        "entry_price": entry_price,
        "sl_dist": abs(entry_price - float(sl)),
        "r_unit_usd": round(abs(entry_price - float(sl)) * position["size"], 4),
        "be_price": entry_price + direction * unit_fee,
        "fav_price": entry_price,
        "mfe_r": 0.0,
        "mae_r": 0.0,
        "opened_at": position.get("opened_at"),
    }


def ladder_r(price: float, state: dict[str, Any]) -> float | None:
    """R van een prijs t.o.v. entry; None zonder geldige SL-afstand."""
    sl_dist = float(state.get("sl_dist") or 0.0)
    if sl_dist <= 0:
        return None
    direction = 1.0 if state["side"] == "long" else -1.0
    return direction * (price - state["entry_price"]) / sl_dist


def ladder_manage_exits(
    account: dict[str, Any],
    prices: dict[str, float],
    now_iso: str,
    params: dict[str, Any],
) -> list[dict[str, Any]]:
    """Voer de live ladder één keer uit: fase-upgrades, trail-updates, stops.

    Aanroepen met verse prijzen vóór de model-acties (net als
    ``process_forced_exits``). Retourneert engine-events (echte closes en
    ladder-mutaties) voor het cyclusrapport.
    """
    if params.get("exit_engine") != "ladder":
        return []
    cfg = ladder_cfg_from_params(params)
    events: list[dict[str, Any]] = []
    for coin in sorted(list(account["positions"])):
        position = account["positions"].get(coin)
        state = (position or {}).get("ladder_state")
        price = prices.get(coin)
        if position is None or state is None or price is None:
            continue
        state["side"] = position["side"]  # gemak voor ladder_r
        direction = 1.0 if position["side"] == "long" else -1.0
        r = ladder_r(price, state)
        if r is not None:
            state["mfe_r"] = max(state["mfe_r"], r)
            state["mae_r"] = min(state["mae_r"], r)
        if direction * (price - state["fav_price"]) > 0:
            state["fav_price"] = price

        # 1) Exitcheck eerst (conservatief): raakt de prijs de ladder-SL?
        stop = position.get("stop_loss")
        if stop is not None and direction * (price - stop) <= 0:
            reason = _LADDER_REASON_BY_PHASE.get(state["phase"], "ladder-stop")
            position["close_reason"] = f"ladder-stop (fase {state['phase']})"
            events.append(close_position(account, coin, float(stop), now_iso, reason))
            continue

        # 2) Fase-upgrades daarna (alleen met een geldige R).
        if r is None:
            continue
        if state["phase"] == 0 and r >= cfg["be_lock_r"]:
            state["phase"] = 1
            position["stop_loss"] = state["be_price"]
            events.append({
                "type": "ladder-be-lock", "coin": coin, "at": now_iso,
                "level": round(state["be_price"], 6), "r": round(r, 3),
            })
        if state["phase"] == 1 and r >= cfg["trail_start_r"]:
            state["phase"] = 2
            events.append({
                "type": "ladder-trailing-start", "coin": coin, "at": now_iso,
                "r": round(r, 3),
            })
        if state["phase"] == 2:
            trail_level = state["fav_price"] - direction * cfg["trail_dist_r"] * state["sl_dist"]
            current = position.get("stop_loss")
            if current is None or direction * (trail_level - current) > 0:
                position["stop_loss"] = round(trail_level, 6)
                events.append({
                    "type": "ladder-trail-update", "coin": coin, "at": now_iso,
                    "level": position["stop_loss"],
                })
    return events


def ladder_report_lines(account: dict[str, Any], prices: dict[str, float]) -> list[str]:
    """Markdown-sectie over de actieve ladder-posities voor het rapport."""
    states = [
        (coin, pos, pos.get("ladder_state"))
        for coin, pos in sorted(account.get("positions", {}).items())
        if pos.get("ladder_state")
    ]
    if not states:
        return []
    lines = [
        "## Trailing-ladder (v2 exit-engine, live)",
        "",
        "*BE-lock op +be_lock_r, trailing vanaf +trail_start_r; de engine "
        "beheert de stops zelf.*",
        "",
        "| Coin | Richting | R nu | MFE-R | MAE-R | Fase | Ladder-SL |",
        "|---|---|---|---|---|---|---|",
    ]
    for coin, pos, state in states:
        state = dict(state)
        state["side"] = pos["side"]
        price = prices.get(coin)
        r_now = ladder_r(price, state) if price else None
        lines.append(
            f"| {coin} | {pos['side']} | {_fmt_num(r_now, 2)} | "
            f"{_fmt_num(state['mfe_r'], 2)} | {_fmt_num(state['mae_r'], 2)} | "
            f"{_LADDER_PHASE_LABELS.get(state['phase'], state['phase'])} | "
            f"{_fmt_price(pos.get('stop_loss'))} |"
        )
    lines.append("")
    return lines


# ---------------------------------------------------------------------------
# Seed: compacte account-snapshot voor herstart en continue-as-new
# ---------------------------------------------------------------------------

SEED_VERSION = 1
SEED_ACTIONS = (
    "open", "close", "stop", "target", "liquidated",
    "ladder-stop", "ladder-be-lock", "ladder-trailing-stop",
    "regime-exit",
)


def seed_from_account(account: dict[str, Any]) -> dict[str, Any]:
    """Compacte, JSON-serisaliseerbare snapshot van het account.

    Bedoeld als slaapstand die twee kanten op werkt: :func:`account_from_seed`
    bouwt er een identiek draaiend account mee terug, en de workflow gebruikt
    hem als carry-forward state bij continue-as-new (history-reset) en als
    handmatige historie-import na een beëindigde run. Open posities horen
    bewust niet in een seed: seed-herstel gebeurt altijd plat.
    """
    state = account.get("shadow_b") or {}
    return {
        "version": SEED_VERSION,
        "balance": float(account["balance"]),
        "realized_pnl": float(account["realized_pnl"]),
        "fees_paid": float(account["fees_paid"]),
        "cycles": int(account.get("cycles") or 0),
        "started_at": account.get("started_at") or None,
        "equity_high": max(
            float(account.get("equity_high") or 0.0), float(account["balance"])
        ),
        "day_start_equity": float(account.get("day_start_equity") or 0.0) or None,
        "halted": bool(account.get("halted", False)),
        "halt_reason": account.get("halt_reason") or None,
        "trades": [dict(t) for t in (account.get("trades") or [])],
        "shadow_journal": [dict(j) for j in (state.get("journal") or [])],
        "shadow_log": [dict(e) for e in (state.get("log") or [])[-SHADOW_B_MAX_LOG:]],
        "ev_journal": [
            dict(j) for j in ((account.get("ev_gate") or {}).get("journal") or [])
        ],
    }


def account_from_seed(
    seed: dict[str, Any],
    now_iso: str,
    start_balance_usd: float = 1000.0,
) -> dict[str, Any]:
    """Reconstrueer een paper-account uit een seed (historie-import).

    Alle regels worden streng gevalideerd: een onvolledige of inconsistente
    seed gooit een duidelijke ValueError in plaats van stilletjes half te
    starten. Positions zijn nooit seedbaar (herstel gebeurt plat);
    ``shadow_journal`` is optioneel, ``cycles``/``started_at``/``equity_high``
    zetten de historie van het experiment voort.
    """
    if not isinstance(seed, dict):
        raise ValueError("seed moet een JSON-object zijn")
    try:
        version = int(seed.get("version", SEED_VERSION))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"seed['version'] is geen getal: {exc}") from exc
    if version != SEED_VERSION:
        raise ValueError(f"onbekende seed-versie: {version} (verwacht {SEED_VERSION})")

    trades = seed.get("trades", [])
    if not isinstance(trades, list):
        raise ValueError("seed['trades'] moet een lijst zijn")
    journal = seed.get("shadow_journal", [])
    if journal is None:
        journal = []
    if not isinstance(journal, list):
        raise ValueError("seed['shadow_journal'] moet een lijst zijn")
    ev_journal = seed.get("ev_journal", [])
    if ev_journal is None:
        ev_journal = []
    if not isinstance(ev_journal, list):
        raise ValueError("seed['ev_journal'] moet een lijst zijn")

    account = new_account(
        _seed_float(seed.get("start_balance", start_balance_usd), "seed.start_balance", minimum=0.0),
        now_iso,
    )
    account["trades"] = [_seed_trade_row(raw, i) for i, raw in enumerate(trades)]

    account["balance"] = _seed_float(seed.get("balance"), "seed.balance")
    account["realized_pnl"] = _seed_float(seed.get("realized_pnl"), "seed.realized_pnl")
    account["fees_paid"] = _seed_float(seed.get("fees_paid"), "seed.fees_paid", minimum=0.0)
    account["cycles"] = int(
        _seed_float(seed.get("cycles", 0), "seed.cycles", minimum=0.0)
    )
    started_at = seed.get("started_at")
    if started_at:
        account["started_at"] = _seed_iso(started_at, "seed.started_at")
    equity_high = seed.get("equity_high")
    account["equity_high"] = max(
        _seed_float(equity_high, "seed.equity_high") if equity_high is not None else account["balance"],
        account["balance"],
    )
    day_start_equity = seed.get("day_start_equity")
    account["day_start_equity"] = (
        _seed_float(day_start_equity, "seed.day_start_equity")
        if day_start_equity is not None
        else account["balance"]
    )
    account["day_key"] = day_key(now_iso)
    account["halted"] = bool(seed.get("halted", False))
    account["halt_reason"] = seed.get("halt_reason") or None

    shadow_b_ensure(account)
    if journal:
        account["shadow_b"]["journal"] = [
            _seed_shadow_entry(raw, i) for i, raw in enumerate(journal)
        ]
    shadow_log = seed.get("shadow_log") or []
    if isinstance(shadow_log, list) and shadow_log:
        account["shadow_b"]["log"] = [dict(e) for e in shadow_log]
    # v5 EV-gate: optioneel journaal (verdict vs. echte uitkomst per trade).
    # Oudere seeds zonder ev_journal starten gewoon met een lege gate-state.
    hl_ev_gate.ev_gate_ensure(account)
    if ev_journal:
        account["ev_gate"]["journal"] = [
            _seed_ev_entry(raw, i) for i, raw in enumerate(ev_journal)
        ]
    return account


def _seed_float(value: Any, field: str, minimum: float | None = None) -> float:
    """Strikte float-validatie voor seed-velden (geen bools, geen NaN/inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} moet een getal zijn, got: {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} moet eindig zijn, got: {value!r}")
    if minimum is not None and number < minimum:
        raise ValueError(f"{field} moet >= {minimum} zijn, got: {number!r}")
    return number


def _seed_iso(value: Any, field: str) -> str:
    """Valideer een ISO-timestamp en normaliseer 'Z' naar '+00:00'."""
    text = str(value or "").strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"{field} is geen geldige ISO-timestamp: {value!r}") from exc
    return text


def _seed_trade_row(raw: Any, index: int) -> dict[str, Any]:
    """Valideer en normaliseer één journal-rij uit een seed."""
    where = f"seed['trades'][{index}]"
    if not isinstance(raw, dict):
        raise ValueError(f"{where} moet een object zijn")
    coin = str(raw.get("coin") or "").upper().strip()
    if not coin:
        raise ValueError(f"{where}: 'coin' ontbreekt")
    side = str(raw.get("side") or "").lower()
    if side not in ("long", "short"):
        raise ValueError(f"{where}: 'side' moet 'long' of 'short' zijn, got: {side!r}")
    action = str(raw.get("action") or "").lower()
    if action not in SEED_ACTIONS:
        raise ValueError(
            f"{where}: 'action' moet een van {SEED_ACTIONS} zijn, got: {action!r}"
        )
    price = _seed_float(raw.get("price"), f"{where}.price", minimum=0.0)
    if price <= 0:
        raise ValueError(f"{where}.price moet > 0 zijn")
    size = _seed_float(raw.get("size"), f"{where}.size", minimum=0.0)
    if size <= 0:
        raise ValueError(f"{where}.size moet > 0 zijn")
    leverage = int(_seed_float(raw.get("leverage", 1), f"{where}.leverage", minimum=1.0))
    margin = _seed_float(raw.get("margin", 0.0), f"{where}.margin", minimum=0.0)
    fee = _seed_float(raw.get("fee", 0.0), f"{where}.fee", minimum=0.0)
    notional = raw.get("notional")
    if notional is None:
        notional = price * size
    pnl = None
    if action != "open":
        pnl = _seed_float(raw.get("pnl"), f"{where}.pnl")
    lessons_raw = raw.get("lessons")
    if lessons_raw is not None:
        if not isinstance(lessons_raw, list):
            raise ValueError(f"{where}.lessons moet een lijst zijn")
        lessons = [str(lesson)[:300] for lesson in lessons_raw][:MAX_LESSONS]
    else:
        lessons = None
    return {
        "coin": coin,
        "side": side,
        "action": action,
        "price": price,
        "size": size,
        "notional": _seed_float(notional, f"{where}.notional", minimum=0.0),
        "leverage": leverage,
        "margin": margin,
        "pnl": pnl,
        "fee": fee,
        "at": _seed_iso(raw.get("at"), f"{where}.at"),
        "reason": str(raw.get("reason") or "")[:300],
        **({"regime": str(raw["regime"])[:40]} if raw.get("regime") else {}),
        **({"lessons": lessons} if lessons else {}),
    }


def _seed_shadow_entry(raw: Any, index: int) -> dict[str, Any]:
    """Valideer en normaliseer één shadow-journaal-entry uit een seed."""
    where = f"seed['shadow_journal'][{index}]"
    if not isinstance(raw, dict):
        raise ValueError(f"{where} moet een object zijn")
    coin = str(raw.get("coin") or "").upper().strip()
    if not coin:
        raise ValueError(f"{where}: 'coin' ontbreekt")
    side = str(raw.get("side") or "").lower()
    if side not in ("long", "short"):
        raise ValueError(f"{where}: 'side' moet 'long' of 'short' zijn, got: {side!r}")
    opened_at = _seed_iso(raw.get("opened_at"), f"{where}.opened_at")
    closed_at = _seed_iso(raw.get("closed_at"), f"{where}.closed_at")
    shadow_exit = raw.get("shadow_exit")
    if shadow_exit is not None and not isinstance(shadow_exit, dict):
        raise ValueError(f"{where}.shadow_exit moet een object of null zijn")
    entry = {
        "coin": coin,
        "side": side,
        "opened_at": opened_at,
        "closed_at": closed_at,
        "reason": str(raw.get("reason") or ""),
        "r_unit_usd": _opt_seed_float(raw.get("r_unit_usd"), f"{where}.r_unit_usd"),
        "mfe_r": _opt_seed_float(raw.get("mfe_r"), f"{where}.mfe_r") or 0.0,
        "mae_r": _opt_seed_float(raw.get("mae_r"), f"{where}.mae_r") or 0.0,
        "phase_at_close": int(
            _seed_float(raw.get("phase_at_close", 0), f"{where}.phase_at_close", minimum=0.0)
        ),
        "shadow_stop_at_close": _opt_seed_float(
            raw.get("shadow_stop_at_close"), f"{where}.shadow_stop_at_close"
        ),
        "real_exit_price": _seed_float(raw.get("real_exit_price"), f"{where}.real_exit_price"),
        "real_r": _opt_seed_float(raw.get("real_r"), f"{where}.real_r"),
        "shadow_exit": dict(shadow_exit) if shadow_exit else None,
        "shadow_r": _opt_seed_float(raw.get("shadow_r"), f"{where}.shadow_r"),
        "delta_r": _opt_seed_float(raw.get("delta_r"), f"{where}.delta_r"),
        "comparison": str(raw.get("comparison") or "onbekend"),
    }
    return entry


def _seed_ev_entry(raw: Any, index: int) -> dict[str, Any]:
    """Valideer en normaliseer één EV-gate-journaal-entry uit een seed."""
    where = f"seed['ev_journal'][{index}]"
    if not isinstance(raw, dict):
        raise ValueError(f"{where} moet een object zijn")
    coin = str(raw.get("coin") or "").upper().strip()
    if not coin:
        raise ValueError(f"{where}: 'coin' ontbreekt")
    side = str(raw.get("side") or "").lower()
    if side not in ("long", "short"):
        raise ValueError(f"{where}: 'side' moet 'long' of 'short' zijn, got: {side!r}")
    verdict = str(raw.get("verdict") or "").lower().strip()
    if verdict not in ("pass", "block", "geen-data"):
        raise ValueError(
            f"{where}: 'verdict' moet 'pass', 'block' of 'geen-data' zijn, got: {verdict!r}"
        )
    opened_at = _seed_iso(raw.get("opened_at"), f"{where}.opened_at")
    closed_at = _seed_iso(raw.get("closed_at"), f"{where}.closed_at")
    win_chance = raw.get("win_chance")
    if win_chance is not None and not (0.0 <= _seed_float(win_chance, f"{where}.win_chance") <= 1.0):
        raise ValueError(f"{where}.win_chance moet tussen 0 en 1 liggen")
    return {
        "coin": coin,
        "side": side,
        "opened_at": opened_at,
        "closed_at": closed_at,
        "reason": str(raw.get("reason") or "")[:300],
        "verdict": verdict,
        "would_pass": bool(raw.get("would_pass", verdict != "block")),
        "win_chance": _opt_seed_float(win_chance, f"{where}.win_chance"),
        "ev_r": _opt_seed_float(raw.get("ev_r"), f"{where}.ev_r"),
        "rr": _opt_seed_float(raw.get("rr"), f"{where}.rr"),
        "samples": int(
            _seed_float(raw.get("samples", 0), f"{where}.samples", minimum=0.0)
        ),
        "regime": (str(raw["regime"])[:40] if raw.get("regime") else None),
        "real_r": _opt_seed_float(raw.get("real_r"), f"{where}.real_r"),
    }


def _opt_seed_float(value: Any, field: str) -> float | None:
    """Optioneel seed-getal: None en afwezig zijn geldig, anders strikt."""
    if value is None:
        return None
    return _seed_float(value, field)


def new_account(start_balance_usd: float, now_iso: str) -> dict[str, Any]:
    """Fresh paper account state (JSON-serializable, engine-owned)."""
    balance = float(start_balance_usd)
    return {
        "started_at": now_iso,
        "balance": balance,
        "positions": {},
        "trades": [],
        "realized_pnl": 0.0,
        "fees_paid": 0.0,
        "day_key": day_key(now_iso),
        "day_start_equity": balance,
        "equity_high": balance,
        "cycles": 0,
        "last_cycle_at": None,
        "halted": False,
        "halt_reason": None,
        "shadow_b": _shadow_b_state(),
    }


def day_key(now_iso: str) -> str:
    """UTC date (YYYY-MM-DD) of an ISO timestamp; marks the trading day."""
    try:
        return datetime.fromisoformat(now_iso).astimezone(timezone.utc).date().isoformat()
    except (TypeError, ValueError):
        return "1970-01-01"


def liq_price_for(entry_price: float, side: str, leverage: int) -> float:
    """Approximate liquidation price at ~90% of the 1/leverage margin distance."""
    distance = entry_price * (LIQ_BUFFER / max(1, leverage))
    if side == "short":
        return entry_price + distance
    return entry_price - distance


def position_unrealized(position: dict[str, Any], price: float) -> float:
    """Unrealized PnL of one position at ``price`` (excludes fees/funding)."""
    direction = 1.0 if position["side"] == "long" else -1.0
    return (price - position["entry_price"]) * position["size"] * direction


def account_equity(account: dict[str, Any], prices: dict[str, float]) -> float:
    """Free balance plus margin plus unrealized PnL of open positions."""
    equity = account["balance"]
    for coin, position in account["positions"].items():
        price = prices.get(coin)
        equity += position["margin"]
        if price is not None:
            equity += position_unrealized(position, price)
    return equity


def available_balance(account: dict[str, Any]) -> float:
    """Balance not locked in positions."""
    return account["balance"]


def day_pnl_pct(account: dict[str, Any], prices: dict[str, float]) -> float:
    """Equity change since the start of the current trading day, percent."""
    start = account.get("day_start_equity") or 0.0
    if start <= 0:
        return 0.0
    return (account_equity(account, prices) - start) / start * 100.0


def circuit_breaker_tripped(
    account: dict[str, Any],
    prices: dict[str, float],
    daily_loss_limit_pct: float,
) -> bool:
    """True when today's equity loss reached the configured limit."""
    return day_pnl_pct(account, prices) <= -abs(float(daily_loss_limit_pct))


def coin_max_leverage(meta_rows: dict[str, dict[str, Any]], coin: str) -> int | None:
    """Max leverage Hyperliquid allows for a coin, from meta; None unknown."""
    value = (meta_rows.get(coin) or {}).get("max_leverage")
    return int(value) if value else None


def validate_action(
    action: dict[str, Any],
    account: dict[str, Any],
    prices: dict[str, float],
    params: dict[str, Any],
    meta_rows: dict[str, dict[str, Any]],
) -> tuple[bool, str]:
    """Deterministic pre-trade risk check; returns (ok, reason).

    Every rule is enforced by the engine, never trusted to the model: the
    model proposes, this function disposes. ``params`` carries
    ``max_leverage``, ``max_margin_fraction``, ``max_open_positions``,
    ``daily_loss_limit_pct`` and ``universe``.
    """
    kind = str(action.get("action", "")).lower()
    coin = str(action.get("coin", "")).upper()

    if kind == "none":
        return False, "geen actie"
    if coin not in params["universe"]:
        return False, f"coin {coin} zit niet in het universum"
    if coin not in prices or prices[coin] <= 0:
        return False, f"geen geldige prijs voor {coin}"

    if kind == "close":
        if coin not in account["positions"]:
            return False, f"geen open positie in {coin} om te sluiten"
        return True, "ok"

    if kind != "open":
        return False, f"onbekende actie: {kind}"

    side = str(action.get("direction", "")).lower()
    if side not in ("long", "short"):
        return False, f"richting moet long of short zijn, got: {side}"
    if coin in account["positions"]:
        return False, f"er staat al een positie open in {coin}"
    if len(account["positions"]) >= int(params["max_open_positions"]):
        return False, f"max {params['max_open_positions']} open posities bereikt"
    if account.get("halted"):
        return False, f"nieuwe entries geblokkeerd: {account.get('halt_reason', 'circuit breaker')}"

    # --- v2 harde risicoregels (alleen actief met hard_risk_rules) ---
    hard = bool(params.get("hard_risk_rules"))
    if hard and account.get("last_stop_cycle") == account.get("cycles"):
        return False, (
            "cooldown: deze cyclus is een stop-type exit geweest, "
            "nieuwe entries pas weer in de volgende cyclus"
        )

    leverage = action.get("leverage")
    if not isinstance(leverage, int) or isinstance(leverage, bool):
        return False, "leverage moet een geheel getal zijn"
    if leverage < 1:
        return False, "leverage moet minimaal 1 zijn"
    cap = int(params["max_leverage"])
    coin_cap = coin_max_leverage(meta_rows, coin)
    if coin_cap is not None:
        cap = min(cap, coin_cap)
    if leverage > cap:
        return False, f"leverage {leverage} boven limiet {cap} voor {coin}"

    margin_fraction = action.get("margin_fraction")
    if not isinstance(margin_fraction, (int, float)) or isinstance(margin_fraction, bool):
        return False, "margin_fraction moet een getal zijn"
    margin_fraction = float(margin_fraction)
    margin_cap = float(params["max_margin_fraction"])
    if hard:
        streak = int(
            params.get("margin_throttle_streak", 3)
        )
        if performance_stats(account).get("loss_streak_now", 0) >= streak:
            margin_cap *= 0.5  # marge-throttle: verliesreeks -> halve limiet
    if margin_fraction <= 0 or margin_fraction > margin_cap:
        return False, (
            f"margin_fraction {margin_fraction} buiten (0, {margin_cap}]"
        )

    if circuit_breaker_tripped(account, prices, params["daily_loss_limit_pct"]):
        return False, "dagverlieslimiet bereikt: geen nieuwe entries vandaag"

    equity = account_equity(account, prices)
    margin_usd = margin_fraction * equity
    if margin_usd > available_balance(account):
        return False, "vrije balans dekt de marge niet"

    stop = action.get("stop_loss")
    if stop is not None:
        stop = _to_float(stop)
        if stop is None or stop <= 0:
            return False, "stop_loss moet een positief getal zijn"
        if side == "long" and stop >= prices[coin]:
            return False, "stop_loss voor een long moet onder de prijs liggen"
        if side == "short" and stop <= prices[coin]:
            return False, "stop_loss voor een short moet boven de prijs liggen"
    target = action.get("take_profit")
    if target is not None:
        target = _to_float(target)
        if target is None or target <= 0:
            return False, "take_profit moet een positief getal zijn"
        if side == "long" and target <= prices[coin]:
            return False, "take_profit voor een long moet boven de prijs liggen"
        if side == "short" and target >= prices[coin]:
            return False, "take_profit voor een short moet onder de prijs liggen"

    if hard:
        # SL en TP zijn in v2 verplicht: zonder beide geen R:R en geen
        # fee-throttle te berekenen.
        if stop is None:
            return False, "hard_risk_rules: een open zonder stop_loss is geweigerd"
        if target is None:
            return False, "hard_risk_rules: een open zonder take_profit is geweigerd"
        min_rr = max(0.0, float(params.get("min_rr", 1.2)))
        sl_dist = abs(prices[coin] - stop)
        tp_dist = abs(target - prices[coin])
        if sl_dist <= 0:
            return False, "hard_risk_rules: SL-afstand moet > 0 zijn"
        if tp_dist / sl_dist < min_rr:
            return False, (
                f"hard_risk_rules: R:R {tp_dist / sl_dist:.2f} onder minimum {min_rr}"
            )
        # Fee-throttle: verwachte brutowinst (TP-afstand) moet ruim boven de
        # round-trip fees uitkomen, anders is churn netto verlies.
        equity = account_equity(account, prices)
        notional = margin_fraction * equity * leverage
        size = notional / prices[coin]
        roundtrip_fee = notional * 2.0 * TAKER_FEE_RATE
        expected_gain = tp_dist * size
        gain_multiple = max(1.0, float(params.get("fee_gain_multiple", 3.0)))
        if expected_gain <= gain_multiple * roundtrip_fee:
            return False, (
                f"fee-throttle: verwachte winst {expected_gain:.2f} USD is niet "
                f"> {gain_multiple:.0f}x de round-trip fees ({roundtrip_fee:.2f} USD)"
            )
    return True, "ok"


def _record_trade(account: dict[str, Any], trade: dict[str, Any]) -> None:
    """Append a trade and trim the log to the last MAX_TRADES_KEPT entries."""
    account["trades"].append(trade)
    if len(account["trades"]) > MAX_TRADES_KEPT:
        del account["trades"][:-MAX_TRADES_KEPT]


def open_position(
    account: dict[str, Any],
    action: dict[str, Any],
    price: float,
    now_iso: str,
) -> dict[str, Any]:
    """Execute a validated open at ``price``; mutates the account.

    ``action["_equity"]`` is injected by :func:`apply_actions` so sizing uses
    the up-to-date equity at execution time.
    """
    coin = str(action["coin"]).upper()
    side = str(action["direction"]).lower()
    leverage = int(action["leverage"])
    margin = float(action["margin_fraction"]) * float(action["_equity"])
    notional = margin * leverage
    size = notional / price
    fee = notional * TAKER_FEE_RATE
    account["balance"] -= margin + fee
    account["fees_paid"] += fee
    stop = _to_float(action.get("stop_loss"))
    target = _to_float(action.get("take_profit"))
    # v2 ladder-modus: tp_r-knop legt een R-gebaseerd TP over het model heen
    # (0 = uit; dan blijft het model-TP staan). De SL-afstand blijft leidend.
    tp_override = _to_float(action.get("_tp_override"))
    if tp_override is not None and stop is not None:
        direction = 1.0 if str(action.get("direction", "long")).lower() == "long" else -1.0
        target = price + direction * tp_override * abs(price - stop)
    position = {
        "coin": coin,
        "side": side,
        "size": size,
        "entry_price": price,
        "leverage": leverage,
        "margin": margin,
        "liq_price": liq_price_for(price, side, leverage),
        "stop_loss": stop,
        "take_profit": target,
        "opened_at": now_iso,
    }
    ladder_state = action.get("_ladder_state")
    if isinstance(ladder_state, dict):
        position["ladder_state"] = dict(ladder_state)
    # v5 regime-engine: regime bij entry vastleggen op de positie en in de
    # trade-rij, zodat regime-accuratesse later meetbaar is.
    regime = action.get("_regime")
    if regime:
        position["regime"] = str(regime)
    # Les-effectiviteit (v2): welke lessen waren actief bij de entry?
    active_lessons = [
        str(lesson)[:300] for lesson in (action.get("_active_lessons") or [])
    ][:MAX_LESSONS]
    account["positions"][coin] = position
    _record_trade(
        account,
        {
            "coin": coin,
            "side": side,
            "action": "open",
            "price": price,
            "size": size,
            "notional": notional,
            "leverage": leverage,
            "margin": margin,
            "pnl": None,
            "fee": fee,
            "at": now_iso,
            "reason": str(action.get("rationale", ""))[:300],
            **({"regime": str(regime)} if regime else {}),
            **({"lessons": active_lessons} if active_lessons else {}),
        },
    )
    shadow_b_on_open(account, position, now_iso)
    # v5 EV-gate: verdict van de gate meenemen op de tracker, zodat de
    # uitkomst van de trade er later tegenaan gelegd kan worden.
    ev_verdict = action.get("_ev")
    if isinstance(ev_verdict, dict):
        hl_ev_gate.ev_gate_on_open(account, position, ev_verdict, now_iso)
    return {"type": "open", "coin": coin, "side": side, "price": price,
            "size": size, "leverage": leverage, "margin": margin, "fee": fee}


def close_position(
    account: dict[str, Any],
    coin: str,
    price: float,
    now_iso: str,
    reason: str,
) -> dict[str, Any]:
    """Close a position at ``price`` and settle margin + PnL - fee."""
    position = account["positions"].get(coin)
    if position is None:
        return {"type": "skipped", "coin": coin, "reason": "positie bestaat niet"}
    pnl = position_unrealized(position, price)
    notional = abs(price * position["size"])
    fee = notional * TAKER_FEE_RATE
    account["balance"] += position["margin"] + pnl - fee
    account["fees_paid"] += fee
    account["realized_pnl"] += pnl
    if reason in STOP_REASONS:
        # v2 cooldown-regel: in deze cyclus geen nieuwe entries meer.
        account["last_stop_cycle"] = account.get("cycles")
    del account["positions"][coin]
    _record_trade(
        account,
        {
            "coin": coin,
            "side": position["side"],
            "action": reason,
            "price": price,
            "size": position["size"],
            "notional": notional,
            "leverage": position["leverage"],
            "margin": position["margin"],
            "pnl": round(pnl, 2),
            "fee": fee,
            "at": now_iso,
            "reason": position.get("close_reason", ""),
        },
    )
    shadow_b_on_close(account, coin, price, now_iso, reason)
    # v5 EV-gate: journaal-entry met verdict vs. echte uitkomst (real R).
    hl_ev_gate.ev_gate_on_close(account, position, price, now_iso, reason)
    return {"type": "close", "coin": coin, "price": price, "pnl": pnl,
            "fee": fee, "reason": reason}


def apply_actions(
    account: dict[str, Any],
    actions: list[dict[str, Any]],
    prices: dict[str, float],
    now_iso: str,
    params: dict[str, Any],
    meta_rows: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Validate and execute the model's proposed actions for one cycle.

    Closes are processed before opens (frees margin), each action is
    validated independently, and rejected actions become "rejected" events
    instead of raising. ``_equity`` is injected per action so open sizing
    uses the up-to-date equity.
    """
    events: list[dict[str, Any]] = []
    ordered = sorted(
        actions,
        key=lambda a: 0 if str(a.get("action", "")).lower() == "close" else 1,
    )
    for action in ordered:
        ok, reason = validate_action(action, account, prices, params, meta_rows)
        if not ok:
            if str(action.get("action", "")).lower() == "none":
                continue
            events.append(
                {"type": "rejected", "coin": str(action.get("coin", "")),
                 "action": str(action.get("action", "")), "reason": reason}
            )
            continue
        coin = str(action["coin"]).upper()
        if str(action["action"]).lower() == "close":
            events.append(
                close_position(account, coin, prices[coin], now_iso, "close")
            )
        else:
            # v5 regime-engine: kill switch ná de algemene validatie, vóór
            # executie. Drawdown-limiet, long-verbod in FREE FALL,
            # margeplafonds in NERVOUS/FREE FALL en geen entry zonder
            # regime-data. Geweigerd = event, nooit een crash.
            if params.get("regime_engine"):
                regimes = params.get("regimes") or {}
                equity_now = account_equity(account, prices)
                ok2, reason2 = hl_regime.kill_switch_check(
                    action,
                    equity_now,
                    float(account.get("equity_high") or equity_now),
                    params,
                    regimes,
                )
                if not ok2:
                    events.append(
                        {"type": "rejected", "coin": coin,
                         "action": str(action.get("action", "")),
                         "reason": reason2}
                    )
                    continue
                info = regimes.get(coin) or {}
                action = dict(action)
                action["_regime"] = info.get("regime")
            else:
                action = dict(action)
            # v5 EV-gate (verwachtingswaarde-poort): ná de algemene
            # validatie en de regime-kill-switch, vóór executie. In
            # shadow-modus alleen meten (event + verdict op de actie),
            # in enforce-modus opens met EV onder de drempel weigeren.
            # Te weinig historische samples = doorgelaten: de gate
            # blokkeert nooit op onbekendheid, alleen op gemeten EV.
            if params.get("ev_gate"):
                ev_verdict = hl_ev_gate.gate_evaluate(
                    action,
                    prices.get(coin),
                    (params.get("candles") or {}).get(coin),
                    params,
                    params.get("regimes") or {},
                )
                if ev_verdict["verdict"] == "block" and params.get(
                    "ev_gate_mode", "shadow"
                ) == "enforce":
                    events.append(
                        {"type": "rejected", "coin": coin,
                         "action": str(action.get("action", "")),
                         "reason": ev_verdict["reason"]}
                    )
                    continue
                if ev_verdict["verdict"] == "block":
                    events.append(
                        {"type": "ev-shadow", "coin": coin,
                         "side": str(action.get("direction", "")),
                         "verdict": "block-als-enforce",
                         "win_chance": ev_verdict["win_chance"],
                         "ev_r": ev_verdict["ev_r"],
                         "samples": ev_verdict["samples"]}
                    )
                action["_ev"] = ev_verdict
            action["_equity"] = account_equity(account, prices)
            if params.get("exit_engine") == "ladder":
                # v2: ladder-state meenemen en actieve lessen vastleggen voor
                # de les-effectiviteitsmeting; tp_r legt eventueel een
                # R-gebaseerd TP over het model-TP heen.
                cfg = ladder_cfg_from_params(params)
                if cfg["tp_r"] > 0 and action.get("stop_loss") is not None:
                    action["_tp_override"] = cfg["tp_r"]
                probe_position = {
                    "side": str(action.get("direction", "long")).lower(),
                    "entry_price": prices[coin],
                    "size": 1.0,
                    "stop_loss": _to_float(action.get("stop_loss")),
                    "take_profit": _to_float(action.get("take_profit")),
                    "opened_at": now_iso,
                }
                state = ladder_state_for(probe_position)
                if state is not None:
                    action["_ladder_state"] = state
            if params.get("hard_risk_rules"):
                stats = performance_stats(account)
                action["_active_lessons"] = learning_lessons(stats)
            events.append(
                open_position(account, action, prices[coin], now_iso)
            )
    return events


def process_forced_exits(
    account: dict[str, Any],
    prices: dict[str, float],
    now_iso: str,
) -> list[dict[str, Any]]:
    """Check every open position against liq, stop and target at current price.

    - Liquidation: price crossed the approximate liq price -> the full
      margin is lost (pnl = -margin), trade action "liquidated".
    - Stop loss / take profit: closed at the stop/target level.
    """
    events: list[dict[str, Any]] = []
    for coin in sorted(list(account["positions"])):
        position = account["positions"].get(coin)
        if position is None:
            continue
        price = prices.get(coin)
        if price is None:
            continue
        long = position["side"] == "long"
        liq = position["liq_price"]
        stop = position.get("stop_loss")
        target = position.get("take_profit")
        if (long and price <= liq) or (not long and price >= liq):
            # Liquidation: the position's margin is lost entirely. The locked
            # margin simply never returns to the balance (no extra fee).
            account["balance"] += 0.0
            account["realized_pnl"] -= position["margin"]
            del account["positions"][coin]
            _record_trade(
                account,
                {
                    "coin": coin,
                    "side": position["side"],
                    "action": "liquidated",
                    "price": liq,
                    "size": position["size"],
                    "notional": abs(liq * position["size"]),
                    "leverage": position["leverage"],
                    "margin": position["margin"],
                    "pnl": round(-position["margin"], 2),
                    "fee": 0.0,
                    "at": now_iso,
                    "reason": "liquidatieprijs benaderd (gesimuleerd)",
                },
            )
            shadow_b_on_close(account, coin, liq, now_iso, "liquidated")
            events.append(
                {"type": "liquidated", "coin": coin, "price": liq,
                 "pnl": -position["margin"], "reason": "liquidated"}
            )
            continue
        if stop is not None and ((long and price <= stop) or (not long and price >= stop)):
            account["positions"][coin]["close_reason"] = "stop-loss geraakt"
            events.append(close_position(account, coin, stop, now_iso, "stop"))
            continue
        if target is not None and (
            (long and price >= target) or (not long and price <= target)
        ):
            account["positions"][coin]["close_reason"] = "take-profit geraakt"
            events.append(close_position(account, coin, target, now_iso, "target"))
    return events


def regime_exit_positions(
    account: dict[str, Any],
    prices: dict[str, float],
    now_iso: str,
    regimes: dict[str, dict[str, Any] | None],
) -> list[dict[str, Any]]:
    """v5: sluit posities waarvan het regime is doorgeslagen.

    Deterministische exit-regel ("een trade staat zolang het regime klopt"):

    - long in FREE FALL -> direct sluiten (nodsituatie);
    - short in een CALM-uptrend -> thesis onhoudbaar, sluiten.

    Alleen actief met ``regime_engine``; zonder regime-data blijft de
    positie gewoon staan (de SL/TP-engine blijft altijd draaien).
    """
    events: list[dict[str, Any]] = []
    for coin in sorted(list(account["positions"])):
        position = account["positions"].get(coin)
        price = prices.get(coin)
        info = regimes.get(coin)
        if position is None or price is None or not info:
            continue
        regime = info.get("regime")
        if regime == "FREE FALL" and position["side"] == "long":
            account["positions"][coin]["close_reason"] = (
                "regime-exit: FREE FALL (long verboden in noodsituatie)"
            )
            events.append(close_position(account, coin, price, now_iso, "regime-exit"))
        elif regime == "CALM" and position["side"] == "short" and info.get("trend") == "up":
            account["positions"][coin]["close_reason"] = (
                "regime-exit: CALM-uptrend (short-thesis onhoudbaar)"
            )
            events.append(close_position(account, coin, price, now_iso, "regime-exit"))
    return events


def next_cycle_delay_seconds(now_iso: str, cycle_minute: int = 5) -> float:
    """Seconds to sleep until the next wall-clock slot at ``cycle_minute``.

    Aligned cycles run a few minutes past each hour (:05 by default) instead
    of drifting with the cycle duration: every cycle then sees the hour's
    freshest news feeds, and at 00/04/08/12/16/20 UTC a freshly closed 4h
    candle. A cycle that ends less than a minute before the next slot (rare)
    waits for the following hour to avoid a tight loop.
    """
    try:
        now = datetime.fromisoformat(now_iso)
    except (TypeError, ValueError):
        return 3600.0
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    now = now.astimezone(timezone.utc)
    minute = max(0, min(59, int(cycle_minute)))
    slot = now.replace(minute=minute, second=0, microsecond=0)
    if slot <= now:
        slot += timedelta(hours=1)
    delay = (slot - now).total_seconds()
    if delay < 60:
        slot += timedelta(hours=1)
        delay = (slot - now).total_seconds()
    return delay


def guard_sleep_steps(target_delay: float, guard_seconds: int) -> list[float]:
    """Split a wait into guard steps whose final step lands on the slot.

    The last step is the remainder, so the model cycle always starts at its
    slot even when guard wakes would otherwise coincide with it. With
    ``guard_seconds <= 0`` the wait is a single unguarded sleep.
    """
    target = max(0.0, float(target_delay))
    guard = float(guard_seconds or 0)
    if guard <= 0 or target <= guard:
        return [target]
    steps: list[float] = []
    remaining = target
    while remaining > guard:
        steps.append(guard)
        remaining -= guard
    steps.append(remaining)
    return steps


def roll_day_if_needed(
    account: dict[str, Any],
    now_iso: str,
    prices: dict[str, float],
) -> bool:
    """Start a new trading day at a UTC date change: reset the day baseline.

    Also lifts the daily-loss halt: a new day gets a fresh loss limit.
    """
    key = day_key(now_iso)
    if key == account["day_key"]:
        return False
    account["day_key"] = key
    account["day_start_equity"] = account_equity(account, prices)
    if account.get("halted"):
        account["halted"] = False
        account["halt_reason"] = None
    return True


def update_circuit_breaker(
    account: dict[str, Any],
    prices: dict[str, float],
    daily_loss_limit_pct: float,
) -> bool:
    """Trip the entries-halt when the daily loss limit is hit; idempotent."""
    if account.get("halted"):
        return True
    if circuit_breaker_tripped(account, prices, daily_loss_limit_pct):
        account["halted"] = True
        account["halt_reason"] = (
            f"dagverlieslimiet {-abs(float(daily_loss_limit_pct)):.0f}% bereikt"
        )
        return True
    return False


# --------------------------------------------------------------------------
# Trade history and learning (deterministic, in-context)
# --------------------------------------------------------------------------

MAX_JOURNAL_TRADES = 12  # closed trades shown in the prompt journal
MAX_LESSONS = 4  # deterministic coaching rules kept in the prompt

_EXIT_LABELS = {
    "close": "model-close",
    "stop": "stop-loss",
    "target": "take-profit",
    "liquidated": "LIQUIDATIE",
    "ladder-stop": "ladder-stop",
    "ladder-be-lock": "ladder-BE-lock",
    "ladder-trailing-stop": "ladder-trailing-stop",
}


def pair_round_trips(trades: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pair each opening trade with its closing trade per coin.

    Trades with ``action == "open"`` open a round trip; the first trade of
    the same coin that carries a ``pnl`` (close, stop, target, liquidated)
    closes it. Closes without a recorded open are kept with ``entry=None``
    so no information is silently dropped.
    """
    pending: dict[str, list[dict[str, Any]]] = {}
    pairs: list[dict[str, Any]] = []
    for trade in trades or []:
        action = str(trade.get("action", ""))
        coin = str(trade.get("coin", ""))
        if action == "open":
            pending.setdefault(coin, []).append(trade)
        elif trade.get("pnl") is not None:
            entry = pending.get(coin)
            if entry:
                pairs.append({"entry": entry.pop(0), "exit": trade})
            else:
                pairs.append({"entry": None, "exit": trade})
    return pairs


def performance_stats(account: dict[str, Any]) -> dict[str, Any]:
    """Deterministic performance metrics over closed round-trip trades.

    All numbers come straight from the trade log; no model judgement is
    involved. Win/loss counts use the recorded PnL (fees excluded, they are
    reported separately through ``account['fees_paid']``).
    """
    pairs = pair_round_trips(account.get("trades", []))
    closed = [p for p in pairs if p["entry"] is not None]
    wins = [p for p in closed if float(p["exit"]["pnl"]) > 0]
    losses = [p for p in closed if float(p["exit"]["pnl"]) < 0]

    def _side_breakdown(side: str) -> dict[str, Any]:
        sel = [p for p in closed if p["entry"]["side"] == side]
        return {
            "count": len(sel),
            "wins": sum(1 for p in sel if float(p["exit"]["pnl"]) > 0),
            "pnl": round(sum(float(p["exit"]["pnl"]) for p in sel), 2),
        }

    def _coin_breakdown() -> dict[str, dict[str, Any]]:
        by_coin: dict[str, dict[str, Any]] = {}
        for p in closed:
            coin = p["entry"]["coin"]
            slot = by_coin.setdefault(coin, {"count": 0, "wins": 0, "pnl": 0.0})
            slot["count"] += 1
            if float(p["exit"]["pnl"]) > 0:
                slot["wins"] += 1
            slot["pnl"] = round(slot["pnl"] + float(p["exit"]["pnl"]), 2)
        return by_coin

    def _streaks() -> tuple[int, int]:
        current = longest = 0
        for p in closed:
            if float(p["exit"]["pnl"]) < 0:
                current += 1
                longest = max(longest, current)
            else:
                current = 0
        return current, longest

    exits: dict[str, int] = {}
    for p in closed:
        label = str(p["exit"].get("action", "close"))
        exits[label] = exits.get(label, 0) + 1

    loss_streak_now, longest_loss_streak = _streaks()
    best = max(closed, key=lambda p: float(p["exit"]["pnl"]), default=None)
    worst = min(closed, key=lambda p: float(p["exit"]["pnl"]), default=None)

    def _avg_lev(trades_subset: list[dict[str, Any]]) -> float | None:
        levs = [p["exit"].get("leverage") or p["entry"].get("leverage")
                for p in trades_subset]
        levs = [lev for lev in levs if lev]
        return sum(levs) / len(levs) if levs else None

    return {
        "closed": len(closed),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": round(len(wins) / len(closed) * 100.0, 1) if closed else None,
        "total_pnl": round(sum(float(p["exit"]["pnl"]) for p in closed), 2),
        "avg_win": round(sum(float(p["exit"]["pnl"]) for p in wins) / len(wins), 2)
        if wins else None,
        "avg_loss": round(sum(float(p["exit"]["pnl"]) for p in losses) / len(losses), 2)
        if losses else None,
        "by_side": {"long": _side_breakdown("long"), "short": _side_breakdown("short")},
        "by_coin": _coin_breakdown(),
        "exits": exits,
        "loss_streak_now": loss_streak_now,
        "longest_loss_streak": longest_loss_streak,
        "best": best,
        "worst": worst,
        "avg_win_leverage": _avg_lev(wins),
        "avg_loss_leverage": _avg_lev(losses),
    }


def learning_lessons(stats: dict[str, Any]) -> list[str]:
    """Deterministic coaching rules derived from the performance stats.

    Small, conservative and fully rule-based: the model receives these as
    hard-won context, not as new risk limits (those stay in validate_action).
    """
    lessons: list[str] = []
    if not stats or not stats.get("closed"):
        return lessons
    if stats["loss_streak_now"] >= 3:
        lessons.append(
            f"Verliesreeks van {stats['loss_streak_now']} trades op een rij: wees "
            "extra selectief en overweeg een kleinere margin_fraction tot de reeks gebroken is."
        )
    for side in ("long", "short"):
        block = stats["by_side"][side]
        if block["count"] >= 3 and block["pnl"] < 0:
            lessons.append(
                f"{side}-trades hebben tot nu toe netto verlies opgeleverd "
                f"({block['count']} trades, {_fmt_signed(block['pnl'])} USD): vraag "
                f"een sterker bevestigd signaal voordat je weer {side} opent."
            )
    if stats["exits"].get("liquidated"):
        lessons.append(
            f"Er {is_zijn(stats['exits']['liquidated'])} liquidatie(s) geweest: houd "
            "meer afstand tot de benaderde liquidatieprijs (lagere leverage of ruimere stop)."
        )
    if stats["closed"] >= 5 and stats["win_rate"] is not None and stats["win_rate"] < 40:
        lessons.append(
            f"Win-rate is {stats['win_rate']:.0f}% over {stats['closed']} trades: verscherp "
            "je entry-criteria en wacht op duidelijke bevestiging."
        )
    if (
        stats["avg_win_leverage"] is not None
        and stats["avg_loss_leverage"] is not None
        and stats["avg_loss_leverage"] > stats["avg_win_leverage"]
        and stats["closed"] >= 3
    ):
        lessons.append(
            f"Verliezende trades liepen gemiddeld op {stats['avg_loss_leverage']:.1f}x leverage "
            f"tegen {stats['avg_win_leverage']:.1f}x bij winnaars: verlaag leverage bij twijfel."
        )
    return lessons[:MAX_LESSONS]


def is_zijn(count: int) -> str:
    """Dutch agreement helper: 'is 1' vs 'zijn 2+'."""
    return "is" if count == 1 else "zijn"


def _journal_line(pair: dict[str, Any]) -> str:
    """One-line journal entry for a closed round trip (newest last)."""
    entry, exit_trade = pair["entry"], pair["exit"]
    pnl = float(exit_trade["pnl"])
    margin = float(entry.get("margin") or 0.0)
    pnl_pct = (pnl / margin * 100.0) if margin > 0 else None
    label = _EXIT_LABELS.get(str(exit_trade.get("action", "close")), "close")
    extra = str(exit_trade.get("reason") or "")
    rationale = str(entry.get("reason") or "")[:120]
    parts = [
        f"{exit_trade.get('at', '?')} {entry['coin']} {entry['side']} "
        f"{exit_trade.get('leverage') or entry.get('leverage')}x: "
        f"in @ {entry.get('price')}, uit @ {exit_trade.get('price')} ({label}",
        f"pnl {_fmt_signed(pnl)} USD"
        + (f" ({pnl_pct:+.0f}% op marge)" if pnl_pct is not None else ""),
    ]
    if extra:
        parts.append(f"reden: {extra[:80]}")
    if rationale:
        parts.append(f"entry-idee: {rationale}")
    return " | ".join(parts)


def learning_block(account: dict[str, Any]) -> str:
    """Performance history + journal + lessons as a prompt block.

    Returns an empty string when no round trip has closed yet: there is
    nothing to learn from yet, so the prompt stays compact.
    """
    stats = performance_stats(account)
    if not stats["closed"]:
        return ""
    pairs = pair_round_trips(account.get("trades", []))
    closed = [p for p in pairs if p["entry"] is not None]
    sides = ", ".join(
        f"{side} {block['count']} ({block['wins']} winst, {_fmt_signed(block['pnl'])} USD)"
        for side, block in stats["by_side"].items()
        if block["count"]
    )
    coins = ", ".join(
        f"{coin} {block['count']}x ({_fmt_signed(block['pnl'])} USD)"
        for coin, block in sorted(stats["by_coin"].items())
    )
    exits = ", ".join(
        f"{count}x {_EXIT_LABELS.get(label, label)}"
        for label, count in sorted(stats["exits"].items())
    )
    lines = [
        f"- gesloten trades: {stats['closed']} | win-rate "
        f"{stats['win_rate']:.0f}% | netto resultaat {_fmt_signed(stats['total_pnl'])} USD (excl. fees)",
        f"- per richting: {sides or 'geen'}",
        f"- per coin: {coins or 'geen'}",
        f"- exits: {exits or 'geen'}",
        f"- verliesreeks nu: {stats['loss_streak_now']} | langste: {stats['longest_loss_streak']}",
        "JOURNAAL (nieuwste eerst):",
    ]
    for pair in list(reversed(closed))[:MAX_JOURNAL_TRADES]:
        lines.append(f"  - {_journal_line(pair)}")
    lessons = learning_lessons(stats)
    if lessons:
        lines.append("LESSEN (deterministisch afgeleid uit je trades):")
        for lesson in lessons:
            lines.append(f"  - {lesson}")
    return "\n".join(lines)


def learning_report_lines(account: dict[str, Any]) -> list[str]:
    """Compact performance summary + lessons for the Markdown cycle report."""
    stats = performance_stats(account)
    if not stats["closed"]:
        return []
    lines = [
        f"- **Gesloten trades:** {stats['closed']} | **Win-rate:** {stats['win_rate']:.0f}% "
        f"| **Netto resultaat:** {_fmt_signed(stats['total_pnl'])} USD (excl. fees, "
        f"fees totaal {_fmt_num(account.get('fees_paid', 0.0), 2)} USD)",
        f"- **Exits:** "
        + ", ".join(
            f"{count}x {_EXIT_LABELS.get(label, label)}"
            for label, count in sorted(stats["exits"].items())
        )
        + f" | verliesreeks nu: {stats['loss_streak_now']}, langste: {stats['longest_loss_streak']}",
    ]
    lessons = learning_lessons(stats)
    if lessons:
        lines.append("**Lessen voor volgende trades:**")
        lines.extend(f"- {lesson}" for lesson in lessons)
    return lines


# --------------------------------------------------------------------------
# Prompt building and report rendering
# --------------------------------------------------------------------------

def _fmt_price(value: float | int | None) -> str:
    if value is None:
        return "-"
    if value >= 1000:
        return f"{value:,.0f}".replace(",", ".")
    if value >= 1:
        return f"{value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{value:.6f}"


def _fmt_pct(value: float | int | None) -> str:
    if value is None:
        return "-"
    return f"{value:+.2f}%"


def _fmt_num(value: float | int | None, digits: int = 1) -> str:
    if value is None:
        return "-"
    return f"{float(value):,.{digits}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _fmt_signed(value: float | int | None) -> str:
    if value is None:
        return "-"
    if value > 0:
        return "+" + _fmt_num(value, 2)
    return _fmt_num(value, 2)


def _fmt_news_date(iso: str | None) -> str:
    if not iso:
        return "-"
    try:
        dt = datetime.fromisoformat(iso)
        return dt.strftime("%d-%m %H:%M") + " UTC"
    except ValueError:
        return "-"


def compact_market_for_prompt(rows: list[dict[str, Any]], candles: dict[str, list[dict[str, Any]]]) -> str:
    """Compact market block for the model prompt."""
    lines = []
    for row in rows:
        lines.append(
            f"- {row['coin']}: prijs {row['price']}, 24u {_fmt_pct(row['day_change_pct'])}, "
            f"trend {row['trend']}, RSI {row['rsi_14'] if row['rsi_14'] is not None else '-'}, "
            f"SMA20 {row['sma_20']}, SMA50 {row['sma_50']}, vol {row['volatility_pct']}%, "
            f"funding {row['funding']}, OI {row['open_interest']}, "
            f"max leverage {row['max_leverage']}"
        )
        candle_list = candles.get(row["coin"], [])
        if candle_list:
            recent = candle_list[-PROMPT_CANDLES:]
            closes = ",".join(f"{c['c']:.4g}" for c in recent)
            lines.append(f"  laatste {len(recent)} closes: {closes}")
    return "\n".join(lines)


def account_state_for_prompt(
    account: dict[str, Any],
    prices: dict[str, float],
) -> str:
    """Current paper account state as a prompt block."""
    equity = account_equity(account, prices)
    day_pnl = day_pnl_pct(account, prices)
    lines = [
        f"- vrije balans: {_fmt_num(account['balance'], 2)} USD",
        f"- equity (incl. open posities): {_fmt_num(equity, 2)} USD",
        f"- dagresultaat: {_fmt_pct(day_pnl)}",
        f"- gerealiseerd totaal: {_fmt_signed(account['realized_pnl'])} USD",
        f"- betaalde fees totaal: {_fmt_num(account['fees_paid'], 2)} USD",
        f"- entries geblokkeerd: {'JA - ' + str(account['halt_reason']) if account.get('halted') else 'nee'}",
        f"- open posities: {len(account['positions'])}",
    ]
    for coin, pos in sorted(account["positions"].items()):
        price = prices.get(coin)
        unrealized = position_unrealized(pos, price) if price else 0.0
        lines.append(
            f"  - {coin} {pos['side']}: size {_fmt_num(pos['size'], 4)}, entry "
            f"{pos['entry_price']}, lev {pos['leverage']}x, marge {_fmt_num(pos['margin'], 2)}, "
            f"liq ~{pos['liq_price']}, uPnL {_fmt_signed(unrealized)}"
            + (f", SL {pos['stop_loss']}" if pos.get("stop_loss") else "")
            + (f", TP {pos['take_profit']}" if pos.get("take_profit") else "")
        )
    recent = account["trades"][-8:]
    if recent:
        lines.append("- laatste trades:")
        for trade in recent:
            lines.append(
                f"  - {trade['at']} {trade['action']} {trade['coin']} {trade['side']} "
                f"@ {trade['price']} (pnl {trade['pnl']})"
            )
    return "\n".join(lines)


def events_block(events: list[dict[str, Any]]) -> str:
    """Human-readable one-line summary per engine event."""
    lines = []
    for event in events:
        kind = event.get("type")
        if kind == "open":
            lines.append(
                f"- OPEN {event['coin']} {event['side']} @ {_fmt_price(event['price'])} "
                f"({event['leverage']}x, marge {_fmt_num(event['margin'], 2)} USD)"
            )
        elif kind == "close":
            lines.append(
                f"- CLOSE {event['coin']} @ {_fmt_price(event['price'])} "
                f"(pnl {_fmt_signed(event.get('pnl'))} USD, reden {event.get('reason')})"
            )
        elif kind == "rejected":
            lines.append(
                f"- GEWEIGERD {event.get('action')} {event.get('coin')}: {event.get('reason')}"
            )
        elif kind == "skipped":
            lines.append(f"- OVERGESLAGEN {event.get('coin')}: {event.get('reason')}")
        elif kind == "ev-shadow":
            wc = event.get("win_chance")
            wc_txt = f"{wc * 100:.0f}%" if isinstance(wc, (int, float)) else "-"
            ev = event.get("ev_r")
            ev_txt = f"{ev:+.2f}R" if isinstance(ev, (int, float)) else "-"
            lines.append(
                f"- EV-SHADOW {event.get('coin')} {event.get('side')}: zou in "
                f"enforce geblokkeerd zijn (winkans {wc_txt}, EV {ev_txt}, "
                f"{event.get('samples', 0)} samples) - shadow-modus laat de "
                "trade door voor de meting"
            )
        else:
            lines.append(f"- {event}")
    return "\n".join(lines)


def exit_rules_lines(params: dict[str, Any]) -> str:
    """V2-specifieke risicoregels voor de prompt (leeg in v1-modus)."""
    if params.get("exit_engine") != "ladder":
        return ""
    cfg = ladder_cfg_from_params(params)
    lines = [
        f"8. EXIT-ENGINE (live trailing-ladder): geef bij elke open ALTIJD een "
        f"stop_loss. De engine zet op +{cfg['be_lock_r']:g}R de SL op breakeven en "
        f"trailt vanaf +{cfg['trail_start_r']:g}R met {cfg['trail_dist_r']:g}R achter het "
        f"gunstigste prijspunt; ladder-stops sluiten automatisch.",
    ]
    if cfg["tp_r"] > 0:
        lines.append(
            f"9. Take-profit ligt op +{cfg['tp_r']:g}R (door de engine geplaatst); "
            "een eigen take_profit wordt genegeerd."
        )
    if params.get("hard_risk_rules"):
        min_rr = max(0.0, float(params.get("min_rr", 1.2)))
        gain_multiple = max(1.0, float(params.get("fee_gain_multiple", 3.0)))
        lines.append(
            f"10. Harde regels: SL én TP verplicht bij elke open; minimale R:R "
            f"{min_rr:g}; verwachte TP-winst > {gain_multiple:g}x de round-trip fees "
            "(0,09% van het notional); geen nieuwe entry in een cyclus direct na een "
            "stop-type exit; bij een verliesreeks van 3+ halveert de engine de "
            "marge-limiet. Voorstellen buiten deze regels worden geweigerd."
        )
    lines.append(
        "- De ladder beschermt je posities: je hoeft winnende posities niet "
        "handmatig te sluiten, maar slechte theses wel (model-close blijft mogelijk)."
    )
    return "\n".join(lines)


def build_cycle_prompt(
    rows: list[dict[str, Any]],
    candles: dict[str, list[dict[str, Any]]],
    account: dict[str, Any],
    prices: dict[str, float],
    params: dict[str, Any],
    fear_greed: dict[str, Any] | None,
    news: list[dict[str, Any]],
    news_sentiment: dict[str, Any] | None,
    coin_mentions: list[dict[str, Any]],
) -> str:
    """Full Dutch cycle prompt for the Mistral model."""
    fg_block = "-"
    if fear_greed:
        fg_block = (
            f"{fear_greed['value']}/100 ({fear_greed['classification']}), "
            f"1d {_fmt_signed(fear_greed.get('change_1d'))}, "
            f"7d {_fmt_signed(fear_greed.get('change_7d'))}"
        )
    news_lines = (
        "\n".join(
            f"- [{item['sentiment']}] ({item['source']}, {_fmt_news_date(item['published'])}) {item['title']}"
            for item in news
        )
        or "geen koppen"
    )
    ns_block = "-"
    if news_sentiment:
        ns_block = (
            f"{news_sentiment['label']} (gem. score {news_sentiment['average_score']}, "
            f"{news_sentiment['positive']} positief / {news_sentiment['negative']} negatief / "
            f"{news_sentiment['neutral']} neutraal van {news_sentiment['total']})"
        )
    mentions_block = (
        ", ".join(f"{m['coin']} ({m['count']}x)" for m in coin_mentions) or "geen"
    )
    regime_block = ""
    if params.get("regime_engine"):
        regime_block = (
            hl_regime.regime_block_for_prompt(params.get("regimes") or {})
            + "\n\n"
        )
    return f"""Je bent een crypto trading-agent die een papieren (paper) account beheert op Hyperliquid perpetuals. Beoordeel per cyclus de markt en beslis welke acties het account nu uitvoert. Je stuurt NIETS live: een deterministische engine valideert en simuleert elke actie tegen de risicoregels.

MARKTDATA (Hyperliquid, live):
{compact_market_for_prompt(rows, candles)}

{regime_block}MARKT-SENTIMENT (Fear & Greed Index):
{fg_block}

NIEUWSKOPPEN (laatste ~48 uur, met deterministische sentiment-score):
{news_lines}

NIEUWS-SAMENVATTING: {ns_block}
MUNTVERMELDINGEN: {mentions_block}

ACCOUNTSTATUS (paper):
{account_state_for_prompt(account, prices)}

PRESTATIEVERLEDEN (leer van je eigen trades):
{learning_block(account) or "nog geen gesloten trades; er valt nog niets uit eigen historie te leren"}

RISICOREGELS (door de engine afgedwongen, voorstellen buiten deze regels worden geweigerd):
1. Max leverage per positie: {params['max_leverage']}x (of lager als de coin minder toestaat).
2. Max marge per trade: {int(params['max_margin_fraction'] * 100)}% van de equity (margin_fraction).
3. Max {params['max_open_positions']} open posities tegelijk, 1 per coin.
4. Dagverlieslimiet {params['daily_loss_limit_pct']}%: daarna blokkeert de engine nieuwe entries tot de volgende UTC-dag.
5. Taker fee 0,045% bij open en close; liquidatieprijs is een benadering op ~{int(LIQ_BUFFER * 100)}% van de 1/leverage-marge.
6. Risicoprofiel: {params['risk_profile']}. Funding wordt in de simulatie niet meegenomen.
7. Sentiment en nieuws zijn contextsignalen: speculeer niet buiten de gegeven data.
{exit_rules_lines(params)}
BESLISSCHEMA (antwoord uitsluitend als JSON conform het schema):
- Beslis per coin in het universum: "open" (long of short), "close" (alleen als er een positie open staat), of "none".
- Wees selectief: alleen een "open" als setup, trend en sentiment samenwijzen; een lege actielijst is een prima uitkomst.
- Geef bij elke open een stop_loss en take_profit (long: SL onder entry, TP boven entry; short omgekeerd), en een korte rationale in het Nederlands.
- Sluit posities die hun thesis verliezen of bij bedreigend nieuws/technisch breuk.
- Neem het prestatieverleden mee: herhaal aanpak die winst opleverde, pas aan wat verlies opleverde, en volg de lessen tenzij de verse marktdata duidelijk anders zegt.
- Houd rekening met de accountstatus: margin_fraction is een fractie van de equity (bijv. 0.05 = 5%)."""


def render_cycle_report(
    now_iso: str,
    rows: list[dict[str, Any]],
    account: dict[str, Any],
    prices: dict[str, float],
    params: dict[str, Any],
    fear_greed: dict[str, Any] | None,
    news: list[dict[str, Any]],
    news_sentiment: dict[str, Any] | None,
    decision: dict[str, Any],
    events: list[dict[str, Any]],
    model: str,
) -> str:
    """Dutch Markdown report of one completed agent cycle."""
    equity = account_equity(account, prices)
    day_pnl = day_pnl_pct(account, prices)
    lines: list[str] = []
    lines.append("# Hyperliquid Trading Agent - cyclusrapport")
    lines.append("")
    lines.append(f"**Tijd:** {now_iso} | **Modus:** paper | **Model:** {model} | **Profiel:** {params['risk_profile']} | **Cyclus:** {account['cycles']}")
    lines.append("")
    lines.append("## Markt")
    lines.append("")
    lines.append("| Coin | Prijs | 24u | Trend | RSI | Funding | Max lev |")
    lines.append("|---|---|---|---|---|---|---|")
    for row in rows:
        lines.append(
            f"| {row['coin']} | {_fmt_price(row['price'])} | {_fmt_pct(row['day_change_pct'])} "
            f"| {row['trend']} | {row['rsi_14'] if row['rsi_14'] is not None else '-'} "
            f"| {row['funding'] if row['funding'] is not None else '-'} "
            f"| {row['max_leverage'] if row['max_leverage'] is not None else '-'} |"
        )
    lines.append("")
    if params.get("dynamic_universe"):
        picked = ", ".join(params.get("dynamic_picks") or []) or "geen (geen kandidaat door de filters)"
        lines.append(
            f"**Dynamisch universum deze cyclus:** {picked} "
            "(gekozen op hoogste 24u USD-volume, memecoins uitgesloten)"
        )
        lines.append("")
    if params.get("regime_engine"):
        lines.append("## Regimes (v5)")
        lines.append("")
        lines.append("| Coin | Regime | Trend | Vol | Vol-ratio | 6-bar |")
        lines.append("|---|---|---|---|---|---|")
        for coin, info in sorted((params.get("regimes") or {}).items()):
            if not info:
                lines.append(f"| {coin} | UNKNOWN | - | - | - | - |")
                continue
            lines.append(
                f"| {coin} | **{info['regime']}** | {info['trend']} "
                f"| {info['vol_now']}% | {info['vol_ratio']} | {info['return_6b']}% |"
            )
        lines.append("")
    if fear_greed:
        lines.append("## Sentiment")
        lines.append("")
        lines.append(
            f"Fear & Greed Index: **{fear_greed['value']}/100** ({fear_greed['classification']}), "
            f"1d {_fmt_signed(fear_greed.get('change_1d'))}, 7d {_fmt_signed(fear_greed.get('change_7d'))}."
        )
        lines.append("")
    if news:
        lines.append("## Nieuws (laatste ~48 uur)")
        lines.append("")
        if news_sentiment:
            lines.append(
                f"Samenvatting: **{news_sentiment['label']}** (gem. score {news_sentiment['average_score']}, "
                f"{news_sentiment['positive']} positief / {news_sentiment['negative']} negatief / "
                f"{news_sentiment['neutral']} neutraal)."
            )
            lines.append("")
        lines.append("| Kop | Bron | Sentiment |")
        lines.append("|---|---|---|")
        for item in news:
            title = item["title"].replace("|", "\\|")
            lines.append(f"| {title} | {item['source']} | {item['sentiment']} |")
        lines.append("")
    lines.append("## Account (paper)")
    lines.append("")
    lines.append(
        f"- **Vrije balans:** {_fmt_num(account['balance'], 2)} USD | "
        f"**Equity:** {_fmt_num(equity, 2)} USD | "
        f"**Dagresultaat:** {_fmt_pct(day_pnl)}"
    )
    lines.append(
        f"- **Gerealiseerd totaal:** {_fmt_signed(account['realized_pnl'])} USD | "
        f"**Fees betaald:** {_fmt_num(account['fees_paid'], 2)} USD | "
        f"**Posities open:** {len(account['positions'])}"
    )
    if account.get("halted"):
        lines.append(f"- ⚠️ **Entries geblokkeerd:** {account.get('halt_reason')}")
    lines.append("")
    learning_lines = learning_report_lines(account)
    if learning_lines:
        lines.append("## Prestatieverleden (leren van trades)")
        lines.append("")
        lines.extend(learning_lines)
        lines.append("")
    if account["positions"]:
        lines.append("| Coin | Richting | Size | Entry | Lev | Marge | Liq ~ | uPnL | SL | TP |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for coin, pos in sorted(account["positions"].items()):
            price = prices.get(coin)
            unrealized = position_unrealized(pos, price) if price else 0.0
            lines.append(
                f"| {coin} | {pos['side']} | {_fmt_num(pos['size'], 4)} | {_fmt_price(pos['entry_price'])} "
                f"| {pos['leverage']}x | {_fmt_num(pos['margin'], 2)} | {_fmt_price(pos['liq_price'])} "
                f"| {_fmt_signed(unrealized)} | {pos.get('stop_loss') or '-'} | {pos.get('take_profit') or '-'} |"
            )
        lines.append("")
    lines.extend(shadow_b_report_lines(account, prices))
    lines.extend(ladder_report_lines(account, prices))
    if params.get("ev_gate"):
        lines.extend(hl_ev_gate.ev_gate_report_lines(account, params))
        lines.append("")
    lines.append("## Beslissingen")
    lines.append("")
    lines.append(f"**Marktbeeld:** {decision.get('market_view', '-')}")
    lines.append("")
    lines.append(decision.get("rationale", ""))
    lines.append("")
    taken = events_block(events) or "- geen acties deze cyclus"
    lines.append("**Uitgevoerd door de engine:**")
    lines.append("")
    lines.append(taken)
    lines.append("")
    if decision.get("key_risks"):
        lines.append("**Belangrijkste risico's:**")
        lines.append("")
        for risk in decision["key_risks"]:
            lines.append(f"- {risk}")
        lines.append("")
    lines.append("---")
    lines.append(
        "*Paper-simulatie op basis van publieke Hyperliquid-data. Geen financieel advies; "
        "heuristische liquidatie- en fee-benadering, geen funding-simulatie.*"
    )
    return "\n".join(lines)
