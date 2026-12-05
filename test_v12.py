import os, sys, tempfile, importlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
os.environ["MR_LOG_PATH"] = os.path.join(tempfile.mkdtemp(), "log.db")
import config, analysis, forecast_log
from config import ASSETS

rng = np.random.default_rng(1)
# денні закриття (проста випадкова ходьба ~1% на день)
days = pd.bdate_range("2026-01-01", "2026-12-04")
daily = pd.Series(25000 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days)))), index=days)

def candles(now_utc, n=160, start=25000.0, drift=0.0):
    t = pd.date_range(end=now_utc, periods=n, freq="5min")
    c = start * np.exp(np.cumsum(rng.normal(drift, 0.0007, n)))
    o = np.r_[start, c[:-1]]
    df = pd.DataFrame({"Time": t.tz_localize("UTC").tz_convert("Europe/Kyiv"), "Open": o,
                       "High": np.maximum(o, c) * 1.0003, "Low": np.minimum(o, c) * 0.9997, "Close": c,
                       "Volume": rng.integers(100, 1000, n)})
    df["Session"] = (df["Time"].dt.tz_convert("UTC") - pd.Timedelta(hours=18)).dt.date   # груба сесія
    return df

def opts(spot, call_heavy=True):
    rows = []
    for k in np.arange(spot * 0.95, spot * 1.05, spot * 0.005):
        k = round(k, 0)
        rows.append({"exp": "2026-12-07", "type": "C", "strike": k, "oi": int(5000 * (2 if call_heavy else 0.4)), "volume": 100, "iv": np.nan})
        rows.append({"exp": "2026-12-07", "type": "P", "strike": k, "oi": int(5000 * (0.4 if call_heavy else 2)), "volume": 100, "iv": np.nan})
    return pd.DataFrame(rows)

now = pd.Timestamp("2026-12-04 17:30")   # п'ятниця 12:30 ET — сесія США триває
def bundle(asset, call_heavy=True, daily_=daily, drift=0.0):
    cfg = ASSETS[asset]; c = candles(now, drift=drift)
    spot = float(c["Close"].iloc[-1])
    return {"candles": c, "options_df": opts(spot / 50, call_heavy), "current_price": spot, "etf_spot": spot / 50,
            "volatility": {"ok": True, "value": 20.0}, "config": cfg, "interval": "5m", "cot": {"ok": False},
            "daily_closes": daily_}

ok = lambda cond, msg: print(("PASS " if cond else "FAIL ") + msg) or (cond or sys.exit(1))

# 1. калібрування завантажено, діапазони є
b = bundle("US100"); m = analysis.analyze_market_data(b, now)
em = m["expected_move"]; fc = m["forecast"]
ok(fc["calibrated"], "calibration.json завантажено")
ok(set(em["ranges"]) == {0.5, 0.8} and em["ranges"][0.8]["mult"] > em["ranges"][0.5]["mult"], f"діапазони 50/80%: множники {em['ranges'][0.5]['mult']:.2f}/{em['ranges'][0.8]['mult']:.2f}")
ok(em["realized_kind"] == "EWMA денних", f"реалізована σ = EWMA денних ({em['realized_pct']:.2f}%)")
ok(abs(em["realized_pct"] - 1.0) < 0.35, "EWMA σ близька до закладеного 1%")

# 2. ймовірність дотику: монотонність і порівняння зі старою формулою
p = [analysis._touch_prob(d * 25000 * 0.01, 25000, 0.01, 0.5) for d in (0.1, 0.5, 1.0, 2.0)]
ok(all(p[i] > p[i + 1] for i in range(3)), f"p спадає з відстанню: {[round(x, 3) for x in p]}")
ok(analysis._touch_prob(0.5 * 250, 25000, 0.01, 0.75) > analysis._touch_prob(0.5 * 250, 25000, 0.01, 0.25), "p зростає із залишком сесії")
pc = analysis._touch_prob(0.5 * 250, 25000, 0.01, 0.5)
old = 2 * (1 - analysis.norm.cdf(0.5 / np.sqrt(0.5)))
ok(0.2 < pc < 0.35 and pc < old - 0.1, f"p(0.5σ, f=0.5) = {pc:.2f} проти {old:.2f} за старою формулою")

# 3. edge: none (US30) не заявляє напрям; weak (US100) — з приміткою; конфіденція ніколи «підвищена»
for asset in ("US100", "US30", "DE40"):
    for ch in (True, False):
        for dr in (0.002, -0.002, 0.0):
            bb = bundle(asset, ch, drift=dr); mm = analysis.analyze_market_data(bb, now); f = mm["forecast"]
            ok(f["confidence"] in ("низька", "помірна"), f"{asset} call_heavy={ch} drift={dr}: довіра '{f['confidence']}', напрям {f['direction']} (raw {f['raw_direction']})")
            if ASSETS[asset]["dir_edge"] == "none":
                ok(f["direction"] == "range", f"  {asset}: напрям не заявляється")
                ok(f["invalidation"] is None, f"  {asset}: без рівня скасування")
            if f["raw_direction"] != "range" and f["touch_prob"] is not None:
                ok(0 <= f["touch_prob"] <= 1, "  p у [0,1]")

# 4. запасний режим: без денної історії — внутрішньоденна σ; без файлу — стара формула
m2 = analysis.analyze_market_data(bundle("US100", daily_=None), now)
ok(m2["expected_move"]["realized_kind"].startswith("внутр"), "без денної історії — запасна внутрішньоденна σ")
analysis._CAL.update(loaded=True, data=None)
m3 = analysis.analyze_market_data(bundle("US100"), now)
ok(m3["forecast"]["calibrated"] is False and any("calibration.json" in n for n in m3["forecast"]["notes"]), "без файлу калібрування — попередження в примітках")
ok(m3["expected_move"]["ranges"][0.8]["mult"] == analysis.norm.ppf(0.9), "без файлу — діапазони за нормальним розподілом")
analysis._CAL.update(loaded=False, data=None)

# 5. логер: запис, дедуплікація, перевірка результату
cfg = ASSETS["US100"]
mm = analysis.analyze_market_data(bundle("US100", drift=0.001), now)
ok(forecast_log.log_forecast("US100", "5m", mm, cfg, now), "запис додано")
ok(not forecast_log.log_forecast("US100", "5m", mm, cfg, now + pd.Timedelta(minutes=10)), "дедуплікація (10 хв)")
ok(forecast_log.log_forecast("US100", "5m", mm, cfg, now + pd.Timedelta(minutes=40)), "новий запис після 40 хв")
df = forecast_log.load_all(); print(df[["ts_utc", "price", "target", "touch_prob", "horizon_end_utc", "status"]].to_string(index=False))
ok(df["horizon_end_utc"].iloc[0] == "2026-12-04T21:00:00", f"кінець сесії US = 21:00 UTC: {df['horizon_end_utc'].iloc[0]}")
# до кінця сесії нічого не перевіряється
ok(forecast_log.resolve_pending(now + pd.Timedelta(minutes=50), lambda a: candles(now + pd.Timedelta(hours=4), 300)) == 0, "до кінця сесії — без перевірки")
# після кінця сесії: свічки, що покривають вікно, з підтвердженою ціллю
price0 = float(df["price"].iloc[0]); tgt = float(df["target"].iloc[0])
end = pd.Timestamp("2026-12-04 21:05")
t = pd.date_range("2026-12-04 17:00", end, freq="5min")
c = pd.DataFrame({"Time": t.tz_localize("UTC").tz_convert("Europe/Kyiv"), "Open": price0, "High": max(price0, tgt) * 1.01,
                  "Low": min(price0, tgt) * 0.99, "Close": price0 * 1.001, "Volume": 1})
n = forecast_log.resolve_pending(end, lambda a: c)
ok(n == 2, f"перевірено {n} записи")
s = forecast_log.summarize(); print({k: v for k, v in s.items() if k not in ("calibration", "direction")}); print(s["calibration"])
ok(s["resolved"] == 2 and s["pending"] == 0, "статистика: 2 перевірено, 0 очікують")
# свічки, що не покривають вікно → не рахуємо
forecast_log.log_forecast("US100", "5m", mm, cfg, pd.Timestamp("2026-12-07 15:00"))
ok(forecast_log.resolve_pending(pd.Timestamp("2026-12-07 22:00"), lambda a: c) == 0, "свічки не покривають вікно — запис лишається очікувати")
print("\nУСІ ТЕСТИ ПРОЙДЕНО")
