"""Журнал прогнозів MarketRadar: записує кожен прогноз і сам перевіряє, що збулося.

Навіщо: історії опціонів немає, тому GEX, стіни й Gamma Flip неможливо перевірити заднім числом. Журнал накопичує
власну статистику: чи збуваються цілі з заявленою ймовірністю (калібрування), чи правильний напрям.

Запис робиться не частіше, ніж раз на FORECAST_LOG_MIN_INTERVAL_MIN хвилин на актив. Перевірка: коли сесія
закінчилась, за свічками перевіряємо, чи торкнулась ціна цілі (high/low у вікні від запису до кінця сесії).

Запуск із консолі (звіт і вигрузка):  python forecast_log.py [--csv out.csv]
"""
import logging
import os
import sqlite3
import sys

import numpy as np
import pandas as pd

from config import (FORECAST_LOG_ENABLED, FORECAST_LOG_EXPIRE_HOURS, FORECAST_LOG_MIN_INTERVAL_MIN, FORECAST_LOG_PATH)

log = logging.getLogger("marketradar")

COLUMNS = [
    ("ts_utc", "TEXT"), ("asset", "TEXT"), ("tf", "TEXT"), ("price", "REAL"), ("target", "REAL"),
    ("direction", "TEXT"), ("raw_direction", "TEXT"), ("regime", "TEXT"), ("touch_prob", "REAL"),
    ("calibrated", "INTEGER"), ("sigma_pct", "REAL"), ("sigma_rem_pts", "REAL"), ("frac", "REAL"),
    ("net_gex_m", "REAL"), ("call_wall", "REAL"), ("put_wall", "REAL"), ("gamma_flip", "REAL"),
    ("max_pain", "REAL"), ("vwap", "REAL"), ("poc", "REAL"), ("confidence", "TEXT"), ("edge", "TEXT"),
    ("has_options", "INTEGER"), ("horizon_end_utc", "TEXT"),
    # результат
    ("status", "TEXT"), ("hit_target", "INTEGER"), ("max_high", "REAL"), ("min_low", "REAL"),
    ("close_px", "REAL"), ("resolved_utc", "TEXT"),
]


def _path() -> str:
    return os.environ.get("MR_LOG_PATH", FORECAST_LOG_PATH)


def _conn() -> sqlite3.Connection:
    path = _path()
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    con = sqlite3.connect(path, timeout=10)
    cols = ", ".join(f"{n} {t}" for n, t in COLUMNS)
    con.execute(f"CREATE TABLE IF NOT EXISTS forecasts (id INTEGER PRIMARY KEY AUTOINCREMENT, {cols})")
    return con


def _num(x):
    try:
        x = float(x)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def horizon_end_utc(cfg: dict, now_utc: pd.Timestamp):
    """Кінець найближчої біржової сесії (UTC, без tz): до цього моменту перевіряємо, чи збулась ціль."""
    sess, tz = cfg.get("session"), cfg.get("tz")
    if not sess or not tz:
        return now_utc + pd.Timedelta(hours=8)
    h, m = (int(x) for x in sess[1].split(":"))
    loc = now_utc.tz_localize("UTC").tz_convert(tz)
    end = loc.replace(hour=h, minute=m, second=0, microsecond=0)
    while loc.weekday() >= 5 or loc >= end:     # вихідний або сесія вже завершилась → наступний робочий день
        loc = (loc + pd.Timedelta(days=1)).replace(hour=0, minute=0)
        end = loc.replace(hour=h, minute=m, second=0, microsecond=0)
    return end.tz_convert("UTC").tz_localize(None)


def log_forecast(asset: str, tf: str, m: dict, cfg: dict, now_utc: pd.Timestamp) -> bool:
    """Записує прогноз, якщо від попереднього запису по цьому активу минуло достатньо часу. Ніколи не кидає виняток."""
    if not FORECAST_LOG_ENABLED:
        return False
    try:
        fc, em = m["forecast"], m.get("expected_move") or {}
        with _conn() as con:
            last = con.execute("SELECT ts_utc FROM forecasts WHERE asset=? ORDER BY id DESC LIMIT 1", (asset,)).fetchone()
            if last and (now_utc - pd.Timestamp(last[0])) < pd.Timedelta(minutes=FORECAST_LOG_MIN_INTERVAL_MIN):
                return False
            row = {
                "ts_utc": now_utc.isoformat(), "asset": asset, "tf": tf, "price": _num(m["current_price"]),
                "target": _num(fc["target"]), "direction": fc["direction"], "raw_direction": fc.get("raw_direction"),
                "regime": fc["regime"], "touch_prob": _num(fc["touch_prob"]), "calibrated": int(bool(fc.get("calibrated"))),
                "sigma_pct": _num(em.get("pct")), "sigma_rem_pts": _num(fc.get("sigma_rem_points")),
                "frac": _num(fc.get("session_fraction")), "net_gex_m": _num(m.get("net_gex_m")),
                "call_wall": _num(m.get("call_wall")), "put_wall": _num(m.get("put_wall")),
                "gamma_flip": _num(m.get("gamma_flip")), "max_pain": _num(m.get("max_pain")),
                "vwap": _num(m.get("vwap")), "poc": _num(m.get("poc_price")), "confidence": fc["confidence"],
                "edge": fc.get("edge"), "has_options": int(bool(m.get("has_options"))),
                "horizon_end_utc": horizon_end_utc(cfg, now_utc).isoformat(), "status": "pending",
            }
            if row["price"] is None or row["target"] is None:
                return False
            names = ", ".join(row)
            con.execute(f"INSERT INTO forecasts ({names}) VALUES ({', '.join('?' * len(row))})", list(row.values()))
        return True
    except Exception:
        log.exception("Не вдалося записати прогноз у журнал")
        return False


def _bar_minutes(t: pd.Series) -> float:
    d = t.sort_values().diff().dropna().dt.total_seconds() / 60.0
    d = d[(d > 0) & (d <= 24 * 60)]
    return float(d.median()) if len(d) else 5.0


def resolve_rows(pending: pd.DataFrame, candles: pd.DataFrame, now_utc: pd.Timestamp) -> list:
    """Чиста функція: для записів, чия сесія завершилась, рахує результат за свічками. Повертає [(id, оновлення)]."""
    if pending.empty or candles is None or candles.empty:
        return []
    t = pd.to_datetime(candles["Time"])
    t = (t.dt.tz_convert("UTC") if t.dt.tz is not None else t).dt.tz_localize(None)
    c = pd.DataFrame({"t": t, "h": candles["High"].astype(float), "l": candles["Low"].astype(float),
                      "c": candles["Close"].astype(float)}).sort_values("t")
    step = pd.Timedelta(minutes=_bar_minutes(c["t"]))
    out = []
    for _, r in pending.iterrows():
        ts, end = pd.Timestamp(r["ts_utc"]), pd.Timestamp(r["horizon_end_utc"])
        if now_utc < end:
            continue                                                # сесія ще триває
        covered = c["t"].min() <= ts + 2 * step and c["t"].max() >= end - 2 * step
        if not covered:
            if now_utc - end > pd.Timedelta(hours=FORECAST_LOG_EXPIRE_HOURS):
                out.append((int(r["id"]), {"status": "nodata", "resolved_utc": now_utc.isoformat()}))
            continue
        w = c[(c["t"] >= ts) & (c["t"] < end)]
        if w.empty:
            continue
        hi, lo, last = float(w["h"].max()), float(w["l"].min()), float(w["c"].iloc[-1])
        hit = int(hi >= r["target"]) if r["target"] > r["price"] else int(lo <= r["target"])
        out.append((int(r["id"]), {"status": "resolved", "hit_target": hit, "max_high": hi, "min_low": lo,
                                   "close_px": last, "resolved_utc": now_utc.isoformat()}))
    return out


def resolve_pending(now_utc: pd.Timestamp, get_candles, asset: str = None) -> int:
    """Перевіряє прострочені записи. get_candles(asset) -> DataFrame свічок; викликається лише якщо є що перевіряти."""
    if not FORECAST_LOG_ENABLED:
        return 0
    try:
        with _conn() as con:
            q = "SELECT * FROM forecasts WHERE status='pending' AND horizon_end_utc <= ?"
            args = [now_utc.isoformat()]
            if asset:
                q += " AND asset=?"; args.append(asset)
            pend = pd.read_sql_query(q, con, params=args)
            n = 0
            for a, grp in pend.groupby("asset"):
                for rid, upd in resolve_rows(grp, get_candles(a), now_utc):
                    sets = ", ".join(f"{k}=?" for k in upd)
                    con.execute(f"UPDATE forecasts SET {sets} WHERE id=?", [*upd.values(), rid])
                    n += 1
        return n
    except Exception:
        log.exception("Не вдалося перевірити прогнози журналу")
        return 0


def load_all() -> pd.DataFrame:
    try:
        with _conn() as con:
            return pd.read_sql_query("SELECT * FROM forecasts ORDER BY id", con)
    except Exception:
        log.exception("Журнал прогнозів недоступний")
        return pd.DataFrame()


P_BINS = [0.0, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0001]


def summarize(df: pd.DataFrame = None) -> dict:
    """Статистика якості: калібрування ймовірностей дотику, Brier, точність напряму. Усе лише по перевірених записах."""
    df = load_all() if df is None else df
    res = {"total": int(len(df)), "pending": 0, "resolved": 0, "nodata": 0, "calibration": pd.DataFrame(),
           "brier": None, "brier_base": None, "direction": pd.DataFrame()}
    if df.empty:
        return res
    res["pending"] = int((df["status"] == "pending").sum())
    res["nodata"] = int((df["status"] == "nodata").sum())
    r = df[df["status"] == "resolved"]
    res["resolved"] = int(len(r))
    if r.empty:
        return res
    p = r.dropna(subset=["touch_prob", "hit_target"])
    if len(p):
        b = pd.cut(p["touch_prob"], P_BINS, right=False)
        cal = p.groupby(b, observed=True).agg(n=("hit_target", "size"), p_середня=("touch_prob", "mean"), факт=("hit_target", "mean"))
        res["calibration"] = cal.reset_index().rename(columns={"touch_prob": "діапазон p"})
        res["brier"] = float(((p["touch_prob"] - p["hit_target"]) ** 2).mean())
        base = float(p["hit_target"].mean())
        res["brier_base"] = float(((base - p["hit_target"]) ** 2).mean())    # прогноз «завжди середня частота»
    d = r[r["raw_direction"].isin(["up", "down"]) & r["close_px"].notna()].copy()
    if len(d):
        d["ok"] = np.sign(d["close_px"] - d["price"]) == np.where(d["raw_direction"] == "up", 1, -1)
        res["direction"] = d.groupby("asset").agg(n=("ok", "size"), збіг=("ok", "mean")).reset_index()
    return res


if __name__ == "__main__":
    data = load_all()
    s = summarize(data)
    print(f"Записів: {s['total']} | перевірено {s['resolved']} | очікують {s['pending']} | без даних {s['nodata']}")
    if s["brier"] is not None:
        print(f"Brier ймовірності дотику: {s['brier']:.4f} (базова лінія «середня частота»: {s['brier_base']:.4f}; менше — краще)")
    if not s["calibration"].empty:
        print(s["calibration"].to_string(index=False))
    if not s["direction"].empty:
        print("\nЗбіг напряму (raw_direction) із рухом до кінця сесії:")
        print(s["direction"].to_string(index=False))
    if "--csv" in sys.argv:
        out = sys.argv[sys.argv.index("--csv") + 1]
        data.to_csv(out, index=False)
        print("CSV збережено:", out)
