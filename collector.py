import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from config import ASSETS, DEFAULT_TF, DISPLAY_TZ
from collectors import (
    fetch_cftc_cot,
    fetch_cnn_fear_greed,
    fetch_daily_closes,
    fetch_economic_calendar,
    fetch_fred_volatility,
    fetch_intraday_candles,
    fetch_options_chain,
    fetch_polymarket_events,
)

log = logging.getLogger("marketradar")


def _timed(name, fn, default, *args):
    """Виконує fetch-функцію, міряє час і ніколи не кидає виняток назовні."""
    t0 = time.perf_counter()
    err = None
    try:
        res = fn(*args)
    except Exception as exc:  # noqa: BLE001
        log.exception("Джерело %s впало", name)
        res, err = default, str(exc)
    return name, res, round((time.perf_counter() - t0) * 1000), err


def _run_parallel(jobs: list) -> dict:
    """jobs: [(name, fn, default, *args)] -> {name: (result, ms, err)}"""
    with ThreadPoolExecutor(max_workers=max(1, len(jobs))) as pool:
        futures = [pool.submit(_timed, *job) for job in jobs]
        return {name: (res, ms, err) for name, res, ms, err in (f.result() for f in futures)}


def _health(source: str, ok: bool, ms: int, note: str = "", na: bool = False, empty_ok: bool = False) -> dict:
    """status: ok | fail | n/a (не застосовно) | empty (порожньо — подій немає або джерело мовчить)."""
    if na:
        status = "n/a"
    elif ok:
        status = "ok"
    else:
        status = "empty" if (empty_ok and not note) else "fail"
    return {"source": source, "status": status, "ms": ms, "note": note}


def collect_market_bundle(asset_key: str, interval: str = DEFAULT_TF) -> dict:
    """Швидкі дані (кеш ~5 хв): свічки та опціонний ланцюжок. Запити йдуть паралельно."""
    cfg = ASSETS[asset_key]
    r = _run_parallel([
        ("candles", fetch_intraday_candles, pd.DataFrame(), cfg["futures"], interval),
        ("options", fetch_options_chain, (pd.DataFrame(), 0.0, "Резервний режим (без ланцюжка)"), cfg["etf"]),
    ])
    candles, c_ms, c_err = r["candles"]
    (opt_df, etf_spot, opt_source), o_ms, o_err = r["options"]
    current_price = float(candles["Close"].iloc[-1]) if not candles.empty else 0.0

    tz = ZoneInfo(DISPLAY_TZ)
    return {
        "asset_key": asset_key,
        "interval": interval,
        "config": cfg,
        "updated_utc": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
        "updated_local": datetime.now(tz).strftime("%H:%M:%S"),
        "candles": candles,
        "current_price": current_price,
        "options_df": opt_df,
        "etf_spot": etf_spot,
        "options_source": opt_source,
        "health": [
            _health(f"Свічки {cfg['futures']} (yfinance)", not candles.empty, c_ms, c_err or ""),
            _health(f"Опціони {cfg['etf']}", not opt_df.empty, o_ms, o_err or opt_source),
        ],
    }


def collect_macro_bundle(asset_key: str) -> dict:
    """Повільні дані (кеш ~30 хв): настрої, волатильність, COT, календар, Polymarket."""
    cfg = ASSETS[asset_key]
    r = _run_parallel([
        ("sentiment", fetch_cnn_fear_greed, {"ok": False}),
        ("volatility", fetch_fred_volatility, {"ok": False}, cfg["vol_fred"]),
        ("cot", fetch_cftc_cot, {"ok": False, "reason": "Тимчасово недоступне API CFTC."}, cfg["cftc_code"]),
        ("calendar", fetch_economic_calendar, [], cfg["currency"]),
        ("polymarket", fetch_polymarket_events, [], cfg["keywords"]),
        ("daily", fetch_daily_closes, pd.Series(dtype=float), cfg["futures"]),
    ])
    sentiment, s_ms, s_err = r["sentiment"]
    volatility, v_ms, v_err = r["volatility"]
    cot, cot_ms, cot_err = r["cot"]
    calendar, cal_ms, cal_err = r["calendar"]
    polymarket, p_ms, p_err = r["polymarket"]
    daily, d_ms, d_err = r["daily"]

    return {
        "sentiment": sentiment,
        "volatility": volatility,
        "cot": cot,
        "calendar": calendar,
        "polymarket": polymarket,
        "daily_closes": daily,
        "macro_updated_utc": datetime.now(timezone.utc).strftime("%H:%M UTC"),
        "health": [
            _health("CNN Fear & Greed", sentiment.get("ok", False), s_ms, s_err or ""),
            _health(f"FRED {cfg['vol_fred']}", volatility.get("ok", False), v_ms, v_err or ""),
            _health("CFTC COT", cot.get("ok", False), cot_ms, cot_err or cot.get("reason", ""), na=bool(cot.get("na"))),
            _health("Економічний календар", bool(calendar), cal_ms, cal_err or "", empty_ok=True),
            _health("Polymarket", bool(polymarket), p_ms, p_err or "", empty_ok=True),
            _health(f"Денні закриття {cfg['futures']} (для EWMA-σ)", len(daily) >= 20, d_ms, d_err or "", empty_ok=True),
        ],
    }


def merge_bundles(market: dict, macro: dict) -> dict:
    merged = {**market, **macro}
    merged["health"] = market.get("health", []) + macro.get("health", [])
    return merged


def collect_asset_bundle(asset_key: str, interval: str = DEFAULT_TF) -> dict:
    """Сумісність зі старим API: усе разом."""
    return merge_bundles(collect_market_bundle(asset_key, interval), collect_macro_bundle(asset_key))
