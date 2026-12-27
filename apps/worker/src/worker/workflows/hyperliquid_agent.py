"""Hyperliquid trading agent: a durable, stateful paper-trading workflow.

Runs as a single long-lived execution on a managed deployment. Every cycle it
pulls live Hyperliquid market data (public info API, no key), Fear & Greed and
news headlines, shows a Mistral model the full market + paper-account state,
and lets a deterministic risk engine validate and simulate the model's
proposed actions against the account.

Everything here is PAPER ONLY: orders are simulated at live mid prices on an
in-account balance. Live trading is deliberately not implemented; asking for
``trading_mode="live"`` raises a clear error. No exchange credentials exist
anywhere in this code.

State lives on the workflow class (``self.account``), persisted by the
workflow engine across cycles and restarts. The paper account can be inspected
with the ``get_account``/``get_last_cycle`` queries and reset with the
``reset_account`` update.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta

from pydantic import BaseModel, Field

import mistralai.workflows as workflows
from mistralai.workflows.plugins.mistralai import (
    ChatCompletionRequest,
    UserMessage,
    chat_parse_to_model,
)

from worker.workflows import hl_analysis, hl_ev_gate, hl_regime

RISK_PROFILES = ("conservative", "balanced", "aggressive")
TRADING_MODES = ("paper",)  # live is deliberately not supported (yet)
EXIT_ENGINES = ("model", "ladder")  # v1: model-close | v2: live trailing-ladder

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}

# Feature-detection: oudere SDK's kennen continue-as-new nog niet. Dan draait
# de agent gewoon door zonder history-reset, net als voorheen.
_HAS_CONTINUE_AS_NEW = hasattr(workflows.workflow, "continue_as_new") and hasattr(
    workflows.workflow, "should_continue_as_new"
)

_INTERVAL_MS = {
    "15m": 15 * 60 * 1000,
    "1h": 60 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
    "1d": 24 * 60 * 60 * 1000,
}

HL_INFO_URL = "https://api.hyperliquid.xyz/info"


class AgentInput(BaseModel):
    """Configuration for the whole trading-agent run."""

    universe: list[str] = Field(default=["BTC", "ETH", "SOL"], min_length=1, max_length=5)
    interval: str = "4h"
    candles_limit: int = Field(default=180, ge=60, le=500)
    model: str = "mistral-medium-latest"
    risk_profile: str = "balanced"
    report_language: str = "nl"
    news_max_items: int = Field(default=10, ge=0, le=25)
    max_leverage: int = Field(default=5, ge=1, le=5)
    max_margin_fraction: float = Field(default=0.10, ge=0.01, le=0.25)
    max_open_positions: int = Field(default=3, ge=1, le=5)
    daily_loss_limit_pct: float = Field(default=5.0, ge=1.0, le=25.0)
    start_balance_usd: float = Field(default=1000.0, ge=100.0, le=1_000_000.0)
    cycle_seconds: int = Field(default=3600, ge=300, le=86_400)
    align_to_hour: bool = True
    cycle_minute: int = Field(default=5, ge=0, le=59)
    guard_seconds: int = Field(default=900, ge=0, le=3600)  # 0 = guard uit
    trading_mode: str = "paper"
    # --- v2-knoppen (defaults = exact v1-gedrag, zodat v1 niets verandert) ---
    exit_engine: str = Field(
        default="model",
        description=(
            "'model' (v1: model-close + SL/TP) of 'ladder' (v2: live "
            "trailing-ladder beheert de exits: BE-lock op +be_lock_r, "
            "trailing vanaf +trail_start_r met trail_dist_r achter de top)."
        ),
    )
    be_lock_r: float = Field(default=1.0, ge=0.1, le=10.0)
    trail_start_r: float = Field(default=2.0, ge=0.2, le=20.0)
    trail_dist_r: float = Field(default=1.0, ge=0.1, le=10.0)
    tp_r: float = Field(
        default=0.0,
        ge=0.0,
        le=10.0,
        description=(
            "Take-profit op entry + tp_r x SL-afstand; 0 = uit (model-TP "
            "of geen TP blijft staan)."
        ),
    )
    hard_risk_rules: bool = Field(
        default=False,
        description=(
            "v2-harde risicoregels: SL+TP verplicht, minimale R:R, "
            "fee-throttle, cooldown na stop-type exit, marge-throttle bij "
            "een verliesreeks van 3+."
        ),
    )
    min_rr: float = Field(default=1.2, ge=0.0, le=10.0)
    fee_gain_multiple: float = Field(default=3.0, ge=1.0, le=50.0)
    margin_throttle_streak: int = Field(default=3, ge=1, le=20)
    # --- v5-knoppen (regime-engine; defaults uit = v1/v2-gedrag ongewijzigd) ---
    regime_engine: bool = Field(
        default=False,
        description=(
            "v5: classificeert per coin elke cyclus het regime (CALM / "
            "RANGING / NERVOUS / FREE FALL), stuurt het playbook mee aan "
            "het model, sluit posities waarvan het regime omslaat "
            "(regime-exit) en draait een kill switch vóór elke open: "
            "drawdown-limiet vanaf de equity-top, long-verbod in FREE "
            "FALL, margeplafonds in NERVOUS/FREE FALL, geen entry zonder "
            "regime-data."
        ),
    )
    regime_freefall_return_pct: float = Field(
        default=-3.0, ge=-50.0, le=0.0,
        description="6-bar rendement (in %) waaronder + vol-surge = FREE FALL.",
    )
    regime_freefall_vol_multiple: float = Field(
        default=1.5, ge=1.0, le=10.0,
        description="Vol-ratio (nu vs. baseline) die bij een scherpe daling FREE FALL markeert.",
    )
    regime_nervous_vol_multiple: float = Field(
        default=1.8, ge=1.1, le=10.0,
        description="Vol-ratio waarboven het regime NERVOUS is.",
    )
    regime_kill_dd_pct: float = Field(
        default=10.0, ge=2.0, le=50.0,
        description="Kill switch: drawdown-percentage vanaf de equity-top dat nieuwe entries blokkeert.",
    )
    regime_nervous_margin_cap: float = Field(
        default=0.025, ge=0.005, le=0.25,
        description="Max margin_fraction voor nieuwe entries in NERVOUS en FREE FALL (shorts).",
    )
    # --- v5-knoppen: dynamisch universum (top-liquiditeits-coin bovenop de vaste lijst) ---
    dynamic_universe: bool = Field(
        default=False,
        description=(
            "v5: kies elke cyclus automatisch extra munten bovenop het vaste "
            "universum: alleen liquiditeitscoins met 24u USD-volume boven de "
            "drempel, nooit memecoins of expliciet geweigerde tickers, "
            "gerangschikt op hoogste 24u-volume."
        ),
    )
    dynamic_max_extra: int = Field(default=1, ge=0, le=2)
    dynamic_min_day_volume_usd: float = Field(
        default=20_000_000.0, ge=1_000_000.0, le=10_000_000_000.0,
        description="Minimale 24u USD-volume (dayNtlVlm) voor een dynamische kandidaat.",
    )
    dynamic_deny: list[str] = Field(
        default_factory=list,
        description="Extra tickers die nooit dynamisch gekozen worden (naast de memecoin-denylist).",
    )
    # --- v5-knoppen: EV-gate (verwachtingswaarde-poort, probability-analyse) ---
    ev_gate: bool = Field(
        default=False,
        description=(
            "v5: verwachtingswaarde-poort vóór elke open. De engine schat "
            "empirisch (walk-forward over de candle-historie, optioneel "
            "alleen bars in hetzelfde regime) hoe vaak de prijs bij deze "
            "trade-geometrie vóór het SL eerst het TP raakt, en weigert in "
            "enforce-modus opens met EV onder de drempel. In shadow-modus "
            "wordt alleen gemeten: het journaal koppelt het verdict aan de "
            "echte uitkomst, zodat forceren pas na bewijs wordt aangezet."
        ),
    )
    ev_gate_mode: str = Field(
        default="shadow",
        description=(
            "'shadow' (alleen meten, nooit blokkeren; het model ziet de "
            "EV-data niet) of 'enforce' (opens met EV onder de drempel "
            "worden geweigerd; te weinig historische samples = doorgelaten)."
        ),
    )
    ev_min_ev_r: float = Field(
        default=0.2, ge=0.0, le=10.0,
        description="Minimale verwachtingswaarde in R (EV = winkans x R:R - (1 - winkans)) voor een open.",
    )
    ev_min_samples: int = Field(
        default=30, ge=5, le=500,
        description="Minimaal aantal opgeloste historische simulaties (TP- of SL-geraakt) vóór er een EV-verdict is.",
    )
    ev_horizon_bars: int = Field(
        default=96, ge=10, le=500,
        description="Hoeveel bars vooruit elke historische simulatie loopt (96 x 15m = 24 uur).",
    )
    ev_same_regime_only: bool = Field(
        default=True,
        description="Alleen historische bars in hetzelfde regime meetellen voor de winkans (aanbevolen; uit = alle bars).",
    )
    seed: dict | None = Field(
        default=None,
        description=(
            "Optionele historie-import (account-snapshot) om de run mee te "
            "starten: trades, shadow-journaal, balance, lessen-context. "
            "Strikt gevalideerd door hl_analysis.account_from_seed; bij een "
            "foutieve seed faalt de start duidelijk in plaats van stil."
        ),
    )


class TradeAction(BaseModel):
    """One proposed action; validated and simulated by the risk engine."""

    action: str = Field(description="'open', 'close' of 'none'")
    coin: str = Field(description="coin uit het universum, bijv. BTC")
    direction: str = Field(default="long", description="'long' of 'short'")
    leverage: int = Field(default=1, ge=1, le=25)
    margin_fraction: float = Field(
        default=0.05, description="fractie van de equity als marge, bijv. 0.05 = 5%"
    )
    stop_loss: float | None = None
    take_profit: float | None = None
    rationale: str = ""


class CycleDecision(BaseModel):
    """Structured model output for one agent cycle."""

    market_view: str
    rationale: str
    key_risks: list[str] = Field(default_factory=list)
    actions: list[TradeAction] = Field(default_factory=list)


@workflows.activity()
async def now_utc() -> str:
    """Wall clock, only ever read in an activity (the workflow body stays deterministic)."""
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


async def _hl_post(client, body: dict) -> dict | list | None:
    """One POST to the Hyperliquid info API with retry on transient errors."""
    last_error = "no attempt made"
    for attempt in range(4):
        resp = await client.post(HL_INFO_URL, json=body)
        if resp.status_code == 200:
            return resp.json()
        last_error = f"HTTP {resp.status_code}"
        if resp.status_code in _RETRYABLE_STATUS:
            await asyncio.sleep(1.5 * (2**attempt))
            continue
        break
    raise RuntimeError(f"Hyperliquid info failed ({body.get('type')}): {last_error}")


@workflows.activity()
async def fetch_hl_market(coins: list[str], interval: str, candles_limit: int) -> dict:
    """Fetch mids, meta+ctxs and candles for the universe from Hyperliquid.

    Coins whose candle request fails are still tradable on their mid price;
    a missing candle series only means no technical indicators for that coin.
    """
    import time

    import httpx

    async with httpx.AsyncClient(timeout=30.0) as client:
        mids_payload = await _hl_post(client, {"type": "allMids"})
        meta_payload = await _hl_post(client, {"type": "metaAndAssetCtxs"})

        interval_ms = _INTERVAL_MS.get(interval)
        if interval_ms is None:
            raise ValueError(f"interval moet een van {sorted(_INTERVAL_MS)} zijn")
        start_ms = int(time.time() * 1000) - candles_limit * interval_ms
        candles: dict[str, list] = {}
        for coin in coins:
            try:
                payload = await _hl_post(
                    client,
                    {
                        "type": "candleSnapshot",
                        "req": {
                            "coin": coin,
                            "interval": interval,
                            "startTime": start_ms,
                        },
                    },
                )
            except RuntimeError:
                continue  # no indicators for this coin, not fatal
            if isinstance(payload, list):
                candles[coin] = payload

    return {
        "mids": mids_payload,
        "meta": meta_payload,
        "candles": candles,
    }


@workflows.activity()
async def fetch_meta_and_ctxs() -> dict | list | None:
    """Raw metaAndAssetCtxs payload (voor de dynamische universum-keuze)."""
    import httpx

    async with httpx.AsyncClient(timeout=30.0) as client:
        return await _hl_post(client, {"type": "metaAndAssetCtxs"})


@workflows.activity()
async def fetch_mid_prices(coins: list[str]) -> dict[str, float]:
    """Cheap guard activity: only current mid prices for the universe.

    Used between full cycles to enforce SL/TP/liquidation without a model
    call; a single allMids request, no candles, no meta.
    """
    import httpx

    async with httpx.AsyncClient(timeout=30.0) as client:
        mids_payload = await _hl_post(client, {"type": "allMids"})
    prices = hl_analysis.parse_all_mids(mids_payload)
    wanted = {c.upper() for c in coins}
    return {coin.upper(): price for coin, price in prices.items() if coin.upper() in wanted}


@workflows.activity()
async def fetch_fear_greed() -> dict | None:
    """Fear & Greed Index (alternative.me); None when unreachable (non-fatal)."""
    import httpx

    async with httpx.AsyncClient(timeout=30.0) as client:
        for attempt in range(3):
            try:
                resp = await client.get(
                    "https://api.alternative.me/fng/", params={"limit": 8}
                )
            except httpx.HTTPError:
                break
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in _RETRYABLE_STATUS:
                await asyncio.sleep(1.5 * (2**attempt))
                continue
            break
    return None


@workflows.activity()
async def fetch_news_feeds() -> dict[str, str]:
    """Raw RSS XML per feed; unreachable feeds are simply absent."""
    import httpx

    feeds: dict[str, str] = {}
    async with httpx.AsyncClient(
        timeout=30.0, headers={"User-Agent": "hyperliquid-trading-agent/1.0 (+rss)"}
    ) as client:
        for source, url in hl_analysis.NEWS_FEEDS.items():
            try:
                resp = await client.get(url)
            except httpx.HTTPError:
                continue
            if resp.status_code == 200 and resp.text:
                feeds[source] = resp.text
    return feeds


@workflows.workflow.define(
    name="hyperliquid-trading-agent",
    workflow_display_name="Hyperliquid Trading Agent",
    # The platform default execution_timeout is 1 hour; this agent is a
    # long-running loop, so it opts into a full year. When the event history
    # nears its cap the loop continues-as-new with the full account state as
    # seed, so a fresh execution takes over without losing any memory.
    execution_timeout=timedelta(days=365),
    workflow_description=(
        "Duurzame paper-trading-agent voor Hyperliquid perpetuals met leverage "
        "(max 5x, max 10% marge per trade, max 3 posities, dagverlieslimiet). "
        "Haalt elke cyclus live Hyperliquid-data, Fear & Greed en cryptonieuws, "
        "laat een Mistral-model acties voorstellen en simuleert de orders op "
        "een paper-account via een deterministische risico-engine. Alleen "
        "paper; live traden is bewust niet geimplementeerd. Geen financieel advies."
    ),
)
class HyperliquidTradingAgent:
    def __init__(self):
        self.account: dict | None = None
        self.last_cycle: dict | None = None
        self.started_at: str | None = None
        self.last_error: str | None = None

    @workflows.workflow.query(name="get_account")
    def get_account(self) -> dict | None:
        """Current paper account state: balance, positions, trades, halt status."""
        return self.account

    @workflows.workflow.query(name="get_last_cycle")
    def get_last_cycle(self) -> dict | None:
        """Summary + Markdown report of the most recent completed cycle."""
        return self.last_cycle

    @workflows.workflow.update(name="reset_account")
    async def reset_account(self, start_balance_usd: float = 1000.0) -> dict:
        """Reset the paper account to a fresh balance (positions are dropped)."""
        now = await now_utc()
        self.account = hl_analysis.new_account(float(start_balance_usd), now)
        self.last_cycle = None
        return {"ok": True, "account": self.account}

    @workflows.workflow.update(name="set_entries_halted")
    def set_entries_halted(self, halted: bool, reason: str = "handmatig") -> dict:
        """Manually block (or re-allow) new entries; closes always remain possible."""
        self.account["halted"] = bool(halted)
        self.account["halt_reason"] = reason if halted else None
        return {"ok": True, "halted": self.account["halted"]}

    async def _run_cycle(self, inp: AgentInput) -> None:
        """One full trading cycle: data -> forced exits -> model -> engine -> report."""
        now = await now_utc()
        universe = [c.upper() for c in inp.universe]
        params = {
            "universe": universe,
            "max_leverage": inp.max_leverage,
            "max_margin_fraction": inp.max_margin_fraction,
            "max_open_positions": inp.max_open_positions,
            "daily_loss_limit_pct": inp.daily_loss_limit_pct,
            "risk_profile": inp.risk_profile,
            "exit_engine": inp.exit_engine,
            "ladder_cfg": {
                "be_lock_r": inp.be_lock_r,
                "trail_start_r": inp.trail_start_r,
                "trail_dist_r": inp.trail_dist_r,
                "tp_r": inp.tp_r,
            },
            "hard_risk_rules": inp.hard_risk_rules,
            "min_rr": inp.min_rr,
            "fee_gain_multiple": inp.fee_gain_multiple,
            "margin_throttle_streak": inp.margin_throttle_streak,
            "regime_engine": inp.regime_engine,
            "dynamic_universe": inp.dynamic_universe,
            "dynamic_min_day_volume_usd": inp.dynamic_min_day_volume_usd,
            "dynamic_deny": inp.dynamic_deny,
            "regime_freefall_return_pct": inp.regime_freefall_return_pct,
            "regime_freefall_vol_multiple": inp.regime_freefall_vol_multiple,
            "regime_nervous_vol_multiple": inp.regime_nervous_vol_multiple,
            "regime_kill_dd_pct": inp.regime_kill_dd_pct,
            "regime_nervous_margin_cap": inp.regime_nervous_margin_cap,
            "ev_gate": inp.ev_gate,
            "ev_gate_mode": inp.ev_gate_mode,
            "ev_min_ev_r": inp.ev_min_ev_r,
            "ev_min_samples": inp.ev_min_samples,
            "ev_horizon_bars": inp.ev_horizon_bars,
            "ev_same_regime_only": inp.ev_same_regime_only,
        }
        account = self.account
        account["cycles"] += 1
        account["last_cycle_at"] = now

        # v5 dynamisch universum: bovenop het vaste universum worden per
        # cyclus automatisch liquiditeits-munten gekozen (hoogste 24u
        # USD-volume boven de drempel, nooit memecoins). Zonder geschikte
        # kandidaat draait het vaste universum gewoon alleen.
        dynamic_extra: list[str] = []
        if inp.dynamic_universe and inp.dynamic_max_extra > 0:
            meta_raw = await fetch_meta_and_ctxs()
            dynamic_extra = hl_analysis.select_dynamic_coins(
                meta_raw,
                universe,
                inp.dynamic_max_extra,
                inp.dynamic_min_day_volume_usd,
                inp.dynamic_deny,
            )
            for coin in dynamic_extra:
                if coin not in universe:
                    universe.append(coin)
            params["universe"] = universe
        account["dynamic_universe"] = list(dynamic_extra)
        params["dynamic_picks"] = list(dynamic_extra)

        market = await fetch_hl_market(params["universe"], inp.interval, inp.candles_limit)
        mids = hl_analysis.parse_all_mids(market["mids"])
        meta_rows = hl_analysis.parse_meta_and_ctxs(market["meta"], params["universe"])
        candles = {
            coin: hl_analysis.parse_candles(rows)
            for coin, rows in market["candles"].items()
        }
        # v5 EV-gate: de gate leest de candle-historie per coin (walk-forward
        # kans-schatting). Alleen in de params hangen als de gate aan staat.
        if inp.ev_gate:
            params["candles"] = candles
        prices = {coin: mids[coin] for coin in params["universe"] if coin in mids}
        if not prices:
            raise RuntimeError("Geen bruikbare Hyperliquid-mids voor het universum.")

        # 1. New trading day? Reset the day baseline and lift a stale halt.
        hl_analysis.roll_day_if_needed(account, now, prices)

        # 2. Forced exits on open positions (liq, stop, target) at current prices.
        forced_events = hl_analysis.process_forced_exits(account, prices, now)

        # 2b. v2: de live trailing-ladder beheert de stops zelf (fase-upgrades,
        # trail-updates, ladder-stops) vóórdat het model iets voorstelt.
        # In v1-modus (exit_engine="model") gebeurt hier niets.
        forced_events += hl_analysis.ladder_manage_exits(account, prices, now, params)

        # 2c. v5: regime-exits. Elke coin is per cyclus geclassificeerd in
        # CALM / RANGING / NERVOUS / FREE FALL; posities waarvan het regime
        # is doorgeslagen (longs in FREE FALL, shorts in een CALM-uptrend)
        # sluit de engine vóór het model. In v1/v2-modus gebeurt hier niets.
        regimes = None
        if inp.regime_engine:
            regimes = hl_regime.classify_all(
                candles, hl_regime.regime_cfg_from_params(params)
            )
            params["regimes"] = regimes
            forced_events += hl_analysis.regime_exit_positions(
                account, prices, now, regimes
            )

        # 3. Market context: sentiment and news.
        fear_greed_raw = await fetch_fear_greed()
        fear_greed = hl_analysis.parse_fear_greed(fear_greed_raw) if fear_greed_raw else None
        feeds_xml = await fetch_news_feeds()
        news = hl_analysis.merge_news(
            {
                source: hl_analysis.parse_rss_feed(xml_text, source)
                for source, xml_text in feeds_xml.items()
            },
            max_items=inp.news_max_items,
        )
        news_sentiment = hl_analysis.summarize_news_sentiment(news)
        coin_mentions = hl_analysis.coin_mention_counts(news, params["universe"])

        rows = hl_analysis.build_market_rows(prices, meta_rows, candles)

        # 4. Model decides; the engine validates and simulates.
        prompt = hl_analysis.build_cycle_prompt(
            rows, candles, account, prices, params, fear_greed, news, news_sentiment, coin_mentions
        )
        request = ChatCompletionRequest(model=inp.model, messages=[UserMessage(content=prompt)])
        decision = await chat_parse_to_model(CycleDecision, request)

        events = forced_events + hl_analysis.apply_actions(
            account,
            [a.model_dump() for a in decision.actions],
            prices,
            now,
            params,
            meta_rows,
        )
        hl_analysis.update_circuit_breaker(account, prices, inp.daily_loss_limit_pct)

        # Shadow exit-ladder (Upgrade B): meekijken met verse prijzen, nooit uitvoeren.
        # Bewust ná apply_actions: nieuwe posities krijgen dan direct een tracker.
        # In v2 (ladder-modus) is de ladder LIVE en is de shadow-versie uit.
        if inp.exit_engine != "ladder":
            hl_analysis.shadow_b_update(account, prices, now)

        report_markdown = hl_analysis.render_cycle_report(
            now_iso=now,
            rows=rows,
            account=account,
            prices=prices,
            params=params,
            fear_greed=fear_greed,
            news=news,
            news_sentiment=news_sentiment,
            decision=decision.model_dump(),
            events=events,
            model=inp.model,
        )
        equity = hl_analysis.account_equity(account, prices)
        account["equity_high"] = max(account.get("equity_high", equity), equity)
        self.last_cycle = {
            "cycle": account["cycles"],
            "at": now,
            "equity": round(equity, 2),
            "day_pnl_pct": round(hl_analysis.day_pnl_pct(account, prices), 2),
            "open_positions": len(account["positions"]),
            "events": events,
            "market_view": decision.market_view,
            "report_markdown": report_markdown,
        }
        self.last_error = None

    async def _run_guard(self, inp: AgentInput) -> list[dict]:
        """Lightweight SL/TP/liquidation check between full cycles.

        No model call: the deterministic engine runs ``process_forced_exits``
        against fresh mid prices. Forced exits land in the trade log via the
        engine itself and are surfaced in ``get_last_cycle``.
        """
        now = await now_utc()
        coins = [c.upper() for c in inp.universe]
        prices = await fetch_mid_prices(coins)
        events = hl_analysis.process_forced_exits(self.account, prices, now)
        # v2: de ladder draait ook op guard-cadence mee (indien actief).
        events += hl_analysis.ladder_manage_exits(
            self.account, prices, now,
            {
                "exit_engine": inp.exit_engine,
                "ladder_cfg": {
                    "be_lock_r": inp.be_lock_r,
                    "trail_start_r": inp.trail_start_r,
                    "trail_dist_r": inp.trail_dist_r,
                    "tp_r": inp.tp_r,
                },
            },
        )
        # Shadow exit-ladder (Upgrade B) draait mee op guard-cadence (elke 15 min),
        # net als de echte ladder later zou doen; loggen, nooit uitvoeren.
        # In v2 (ladder-modus) is de ladder live en de shadow uit.
        if inp.exit_engine != "ladder":
            hl_analysis.shadow_b_update(self.account, prices, now)
        if events and self.last_cycle is not None:
            self.last_cycle["events"] = events
            self.last_cycle["guard_at"] = now
        return events

    async def _sleep_to_next_cycle(self, input: AgentInput) -> None:
        """Sleep until the next cycle slot, guarding open positions.

        The target slot is computed ONCE; the wait is then split into guard
        steps (``guard_seconds``, default 15 min, 0 = off). The last step
        always ends exactly on the slot so the model cycle runs there,
        regardless of guard timing. Without open positions the agent sleeps
        straight to the slot. A guard step that closes the last position
        bails out and sleeps the remaining time.
        """
        now = await now_utc()
        if input.align_to_hour:
            target_delay = hl_analysis.next_cycle_delay_seconds(now, input.cycle_minute)
        else:
            target_delay = float(input.cycle_seconds)
        steps = hl_analysis.guard_sleep_steps(target_delay, input.guard_seconds)
        if len(steps) == 1:
            await workflows.workflow.sleep(max(1, int(steps[0])))
            return
        for index, step in enumerate(steps):
            await workflows.workflow.sleep(max(1, int(step)))
            if index == len(steps) - 1:
                return
            if not self.account.get("positions"):
                remaining = sum(steps[index + 1:])
                await workflows.workflow.sleep(max(1, int(remaining)))
                return
            try:
                await self._run_guard(input)
            except Exception as exc:  # noqa: BLE001 - guard failure must not kill the loop
                self.last_error = f"guard: {type(exc).__name__}: {exc}"

    @workflows.workflow.entrypoint
    async def run(self, input: AgentInput) -> None:
        if input.trading_mode not in TRADING_MODES:
            raise ValueError(
                "Deze agent draait alleen in paper-modus. Live traden is "
                "bewust niet geimplementeerd; niets in deze code kan orders "
                "plaatsen of bevat exchange-credentials."
            )
        if input.risk_profile not in RISK_PROFILES:
            raise ValueError(
                f"risk_profile moet een van {RISK_PROFILES} zijn, got: {input.risk_profile}"
            )
        if input.interval not in hl_analysis.INTERVALS:
            raise ValueError(
                f"interval moet een van {hl_analysis.INTERVALS} zijn, got: {input.interval}"
            )
        if input.exit_engine not in EXIT_ENGINES:
            raise ValueError(
                f"exit_engine moet een van {EXIT_ENGINES} zijn, got: {input.exit_engine}"
            )
        if input.ev_gate and input.ev_gate_mode not in hl_ev_gate.EV_GATE_MODES:
            raise ValueError(
                f"ev_gate_mode moet een van {hl_ev_gate.EV_GATE_MODES} zijn, "
                f"got: {input.ev_gate_mode}"
            )

        now = await now_utc()
        self.started_at = now
        if input.seed:
            # Historie-import: het account (trades, shadow-journaal, lessen-
            # context, balance) komt terug uit een snapshot van een eerdere
            # run. Strikte validatie; een slechte seed laat de start duidelijk
            # falen zodat er nooit stilletjes half gestart wordt.
            self.account = hl_analysis.account_from_seed(
                input.seed, now, input.start_balance_usd
            )
        else:
            self.account = hl_analysis.new_account(input.start_balance_usd, now)
        self.last_cycle = None
        self.last_error = None

        # The agent never dies: a failing cycle (API down, model error) is
        # recorded and the loop simply tries again after the next sleep.
        # First cycle runs immediately at start; later cycles align to a
        # fixed wall-clock slot (HH:cycle_minute, default :05 past the hour)
        # so the schedule never drifts and feeds/candles are freshest.
        # Between slots, open positions are guarded every guard_seconds.
        while True:
            try:
                await self._run_cycle(input)
            except Exception as exc:  # noqa: BLE001 - the loop must survive
                self.last_error = f"{type(exc).__name__}: {exc}"

            # History-bescherming: zodra de event-hist van deze executie bijna
            # vol is, start een verse run met het account als seed (continue-
            # as-new, alleen mogelijk zonder open posities). Zo kan de agent
            # in principe onbeperkt doorlopen en blijft het geheugen bewaard.
            if (
                _HAS_CONTINUE_AS_NEW
                and not self.account.get("positions")
                and workflows.workflow.should_continue_as_new()
            ):
                workflows.workflow.continue_as_new(
                    input.model_copy(
                        update={
                            "seed": hl_analysis.seed_from_account(self.account),
                        }
                    )
                )
                return

            await self._sleep_to_next_cycle(input)
