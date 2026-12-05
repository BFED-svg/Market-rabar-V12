import io
import json
import logging
import re
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

try:
    from curl_cffi import requests as cffi_requests
    HAS_CFFI = True
except ImportError:
    HAS_CFFI = False

from config import CANDLES_TAIL, DAILY_HISTORY_PERIOD, DEFAULT_TF, DISPLAY_TZ, HEADERS, OPTION_EXPIRIES, TIMEFRAMES

log = logging.getLogger("marketradar")


def _http_get(url: str, headers: dict = None, params: dict = None, timeout: int = 12):
    hdrs = headers or HEADERS
    if HAS_CFFI:
        resp = cffi_requests.get(url, headers=hdrs, params=params, impersonate="chrome", timeout=timeout)
    else:
        resp = requests.get(url, headers=hdrs, params=params, timeout=timeout)
    resp.raise_for_status()
    return resp


# ───────────────────────── Свічки ─────────────────────────

def fetch_intraday_candles(futures_ticker: str, interval: str = DEFAULT_TF, tail=CANDLES_TAIL) -> pd.DataFrame:
    """Свічки з yfinance. Time — у DISPLAY_TZ; Session — торговий день (для POC/VWAP). tail=None — без обрізання (для перевірки журналу)."""
    tf = TIMEFRAMES.get(interval, TIMEFRAMES[DEFAULT_TF])
    try:
        df = yf.Ticker(futures_ticker).history(period=tf["period"], interval=tf["yf"])
        if df is None or df.empty:
            return pd.DataFrame()
        df = df.reset_index()
        time_col = "Datetime" if "Datetime" in df.columns else "Date"
        t = pd.to_datetime(df[time_col])
        if t.dt.tz is None:
            t = t.dt.tz_localize("UTC")
        # Ф'ючерсна сесія стартує о 18:00 ET попереднього дня: зсуваємо, щоб день не рвався опівночі
        shift = pd.Timedelta(hours=6) if futures_ticker.endswith("=F") else pd.Timedelta(0)
        df["Session"] = (t + shift).dt.date
        df["Time"] = t.dt.tz_convert(DISPLAY_TZ)
        df = df.dropna(subset=["Open", "High", "Low", "Close"])
        out = df[["Time", "Session", "Open", "High", "Low", "Close", "Volume"]]
        return (out.tail(tail) if tail else out).reset_index(drop=True)
    except Exception:
        log.exception("Свічки %s (%s) недоступні", futures_ticker, interval)
    return pd.DataFrame()


def fetch_daily_closes(futures_ticker: str) -> pd.Series:
    """Денні закриття (для EWMA-σ). Повертає Series з індексом-датою; порожній Series — якщо джерело недоступне."""
    try:
        df = yf.Ticker(futures_ticker).history(period=DAILY_HISTORY_PERIOD, interval="1d")
        if df is None or df.empty:
            return pd.Series(dtype=float)
        s = df["Close"].dropna().astype(float)
        idx = pd.to_datetime(s.index)
        s.index = idx.tz_localize(None) if getattr(idx, "tz", None) is not None else idx
        return s
    except Exception:
        log.exception("Денні закриття %s недоступні", futures_ticker)
    return pd.Series(dtype=float)


# ───────────────────────── Опціони ─────────────────────────

def fetch_options_nasdaq(etf_symbol: str) -> tuple:
    url = f"https://api.nasdaq.com/api/quote/{etf_symbol}/option-chain"
    # limit збільшено: при 120 рядках відповідь могла обрізатися посеред ланцюжка страйків
    params = {"assetclass": "etf", "limit": 400, "fromdate": "all", "todate": "all",
              "excode": "oprac", "callput": "callput", "money": "all", "type": "all"}
    hdrs = {
        **HEADERS,
        "Origin": "https://www.nasdaq.com",
        "Referer": f"https://www.nasdaq.com/market-activity/etf/{etf_symbol.lower()}/option-chain",
    }
    resp = _http_get(url, headers=hdrs, params=params, timeout=15)
    data = resp.json()
    rows = (data.get("data") or {}).get("table", {}).get("rows", []) or []
    last_trade = (data.get("data") or {}).get("lastTrade", "")
    spot = 0.0
    if "$" in str(last_trade):
        try:
            spot = float(str(last_trade).split("$")[1].split()[0].replace(",", ""))
        except Exception:
            spot = 0.0

    def _to_int(val):
        s = str(val).replace(",", "").strip()
        try:
            return int(float(s)) if s and s != "--" else 0
        except ValueError:
            return 0

    records = []
    current_exp = ""
    for r in rows:
        if r.get("expirygroup"):
            current_exp = str(r["expirygroup"]).strip()
            continue
        strike_raw = str(r.get("strike", "")).replace(",", "").strip()
        if not strike_raw:
            continue
        try:
            strike = float(strike_raw)
        except ValueError:
            continue
        exp = current_exp or "nearest"
        # IV у цьому API немає: NaN, далі analysis підставить IV із індексу волатильності
        records.append({"exp": exp, "type": "C", "strike": strike,
                        "oi": _to_int(r.get("c_Openinterest")), "volume": _to_int(r.get("c_Volume")), "iv": np.nan})
        records.append({"exp": exp, "type": "P", "strike": strike,
                        "oi": _to_int(r.get("p_Openinterest")), "volume": _to_int(r.get("p_Volume")), "iv": np.nan})

    df = pd.DataFrame(records)
    if not df.empty:
        exps = list(dict.fromkeys(df["exp"]))          # порядок експірацій як у відповіді
        if len(exps) > 1:
            exps = exps[:-1]                           # остання група могла бути обрізана лімітом — не довіряємо їй
        df = df[df["exp"].isin(exps[:OPTION_EXPIRIES])].copy()
    return df, spot, "Nasdaq Official API"


def _yahoo_side(side: pd.DataFrame, opt_type: str, exp: str) -> pd.DataFrame:
    iv = pd.to_numeric(side.get("impliedVolatility"), errors="coerce")
    return pd.DataFrame({
        "exp": exp,
        "type": opt_type,
        "strike": pd.to_numeric(side["strike"], errors="coerce").astype(float),
        "oi": pd.to_numeric(side.get("openInterest"), errors="coerce").fillna(0).astype(int),
        "volume": pd.to_numeric(side.get("volume"), errors="coerce").fillna(0).astype(int),
        "iv": iv.where(iv > 1e-4),   # нульові/сміттєві IV -> NaN
    })


def fetch_options_yahoo(etf_symbol: str) -> tuple:
    t = yf.Ticker(etf_symbol)
    hist = t.history(period="1d")
    spot = float(hist["Close"].iloc[-1]) if not hist.empty else 0.0
    exps = t.options
    if not exps:
        return pd.DataFrame(), spot, "Yahoo Finance (немає експірацій)"
    # Беремо кілька найближчих експірацій із відкритим інтересом (щотижневі/щоденні опціони дають основну гамму)
    frames = []
    for exp in exps[:OPTION_EXPIRIES]:
        try:
            chain = t.option_chain(exp)
        except Exception:
            log.exception("Yahoo ланцюжок %s (%s) недоступний", etf_symbol, exp)
            continue
        part = pd.concat([_yahoo_side(chain.calls, "C", exp), _yahoo_side(chain.puts, "P", exp)], ignore_index=True)
        if part["oi"].sum() > 0:
            frames.append(part)
    if not frames:
        return pd.DataFrame(), spot, "Yahoo Finance (порожній ланцюжок)"
    return pd.concat(frames, ignore_index=True), spot, f"Yahoo Options ({', '.join(f['exp'].iloc[0] for f in frames)})"


def fetch_options_chain(etf_symbol: str) -> tuple:
    try:
        df, spot, src = fetch_options_nasdaq(etf_symbol)
        if not df.empty and (df["oi"].sum() > 0 or df["volume"].sum() > 0):
            return df, spot, src
    except Exception:
        log.exception("Nasdaq options %s недоступні", etf_symbol)
    try:
        df, spot, src = fetch_options_yahoo(etf_symbol)
        if not df.empty:
            return df, spot, src
    except Exception:
        log.exception("Yahoo options %s недоступні", etf_symbol)
    return pd.DataFrame(), 0.0, "Резервний режим (без ланцюжка)"


# ───────────────────────── Макро ─────────────────────────

def fetch_cnn_fear_greed() -> dict:
    try:
        url = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"
        hdrs = {**HEADERS, "Referer": "https://edition.cnn.com/markets/fear-and-greed"}
        data = _http_get(url, headers=hdrs, timeout=10).json()
        fg = data.get("fear_and_greed", {})
        pcr = data.get("put_call_options", {})
        prev = fg.get("previous_close")
        score = round(float(fg.get("score", 50)), 1)
        return {
            "ok": True,
            "score": score,
            "delta": round(score - float(prev), 1) if prev is not None else None,
            "rating": str(fg.get("rating", "neutral")).capitalize(),
            "pcr_score": round(float(pcr.get("score", 50)), 1) if pcr else None,
            "pcr_rating": str(pcr.get("rating", "")).capitalize() if pcr else "",
        }
    except Exception:
        log.exception("CNN Fear & Greed недоступний")
        return {"ok": False}


def fetch_fred_volatility(series_id: str) -> dict:
    if not series_id:
        return {"ok": False}
    try:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        text = _http_get(url, timeout=10).text
        df = pd.read_csv(io.StringIO(text))
        date_col, val_col = df.columns[0], df.columns[1]
        df[val_col] = pd.to_numeric(df[val_col], errors="coerce")   # "." (вихідні) -> NaN
        df = df.dropna(subset=[val_col])
        if len(df) >= 2:
            val = float(df[val_col].iloc[-1])
            prev = float(df[val_col].iloc[-2])
            return {"ok": True, "date": str(df[date_col].iloc[-1]), "value": round(val, 2), "delta": round(val - prev, 2)}
    except Exception:
        log.exception("FRED %s недоступний", series_id)
    return {"ok": False}


def _cot_net(row: dict) -> int:
    def g(key):
        return int(float(row.get(key, 0) or 0))
    return (g("asset_mgr_positions_long") - g("asset_mgr_positions_short")) + \
           (g("lev_money_positions_long") - g("lev_money_positions_short"))


def fetch_cftc_cot(cftc_code: str) -> dict:
    if not cftc_code:
        return {"ok": False, "na": True, "reason": "Для європейського DE40 (Eurex) звіти CFTC США не публікуються."}
    try:
        url = "https://publicreporting.cftc.gov/resource/gpe5-46if.json"
        params = {"$where": f"cftc_contract_market_code='{cftc_code}'",
                  "$order": "report_date_as_yyyy_mm_dd DESC", "$limit": 2}
        rows = _http_get(url, params=params, timeout=12).json()
        if rows:
            net = _cot_net(rows[0])
            prev_net = _cot_net(rows[1]) if len(rows) > 1 else None
            return {
                "ok": True,
                "date": str(rows[0].get("report_date_as_yyyy_mm_dd", ""))[:10],
                "net_inst": net,
                "delta": (net - prev_net) if prev_net is not None else None,
                "bias": "Бичачий (Long)" if net > 0 else "Ведмежий (Short)",
            }
    except Exception:
        log.exception("CFTC COT %s недоступний", cftc_code)
    return {"ok": False, "reason": "Тимчасово недоступне API CFTC."}


def fetch_economic_calendar(currency: str) -> list:
    """Події на сьогодні (за DISPLAY_TZ). Час у фіді — з зсувом пояса, тому конвертуємо коректно."""
    try:
        tz = ZoneInfo(DISPLAY_TZ)
        url = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
        events = _http_get(url, timeout=10).json()
        now_local = pd.Timestamp.now(tz=tz)
        out = []
        for ev in events:
            impact = str(ev.get("impact", ""))
            ev_curr = str(ev.get("country", "")).upper()
            if impact not in {"High", "Medium"} or ev_curr not in {currency, "USD"}:
                continue
            try:
                dt = pd.to_datetime(ev.get("date"), utc=True).tz_convert(tz)
            except Exception:
                continue
            if dt.date() != now_local.date():
                continue
            out.append({
                "dt": dt,
                "time": dt.strftime("%H:%M"),
                "past": bool(dt <= now_local),
                "currency": ev_curr,
                "impact": "🔴 Висока" if impact == "High" else "🟠 Середня",
                "title": ev.get("title", ""),
                "forecast": ev.get("forecast", "—") or "—",
                "previous": ev.get("previous", "—") or "—",
            })
        out.sort(key=lambda e: e["dt"])
        for e in out:
            e.pop("dt")
        return out[:8]
    except Exception:
        log.exception("Економічний календар недоступний")
        return []


def _loads_list(value) -> list:
    if isinstance(value, list):
        return value
    if isinstance(value, str) and value.startswith("["):
        try:
            parsed = json.loads(value)   # раніше тут був eval() на зовнішніх даних — небезпечно
            return parsed if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            return []
    return []


def fetch_polymarket_events(keywords: list) -> list:
    try:
        url = "https://gamma-api.polymarket.com/events"
        params = {"active": "true", "closed": "false", "limit": 60, "order": "volume24hr", "ascending": "false"}
        events = _http_get(url, params=params, timeout=10).json()
        patterns = [re.compile(r"\b" + re.escape(k) + r"\b") for k in keywords]   # "rate" більше не збігається з "separate"
        matched = []
        for ev in events:
            title = str(ev.get("title", ""))
            low = title.lower()
            if not any(p.search(low) for p in patterns):
                continue
            prob_str = ""
            markets = ev.get("markets") or []
            if markets:
                prices = _loads_list(markets[0].get("outcomePrices"))
                outcomes = _loads_list(markets[0].get("outcomes"))
                try:
                    probs = [float(p) for p in prices]
                    if probs:
                        idx = next((i for i, o in enumerate(outcomes) if str(o).lower() == "yes"), int(np.argmax(probs)))
                        label = "Так" if idx < len(outcomes) and str(outcomes[idx]).lower() == "yes" else \
                            (str(outcomes[idx]) if idx < len(outcomes) else "Лідер")
                        prob_str = f" ({label}: {probs[idx] * 100:.0f}%)"
                except (ValueError, TypeError):
                    pass
            matched.append(f"{title}{prob_str}")
        return matched[:4]
    except Exception:
        log.exception("Polymarket недоступний")
        return []
