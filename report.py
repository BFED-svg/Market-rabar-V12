"""Звіт бектесту цінових частин прогнозу MarketRadar (те, що можна перевірити без історії опціонів).

  1. Якість оцінок σ дня (QLIKE: менше — краще; покриття ±1σ; ціль для нормального розподілу ≈68%).
  2. Збіг напряму сигналів (імпульс, відхилення від VWAP/відкриття) з рухом до кінця сесії.
  3. (за наявності файлів індексів волатильності) вага імпліцитної частини σ: суміш індекс/EWMA.

Запуск:
  python backtest/report.py --us30 US30_H2.csv --ustec USTEC_H2.csv --de40 DE40_H2.csv \\
         [--vxd VXDCLS.csv --vxn VXNCLS.csv --vix VIX_H2.csv]
Формат індексів: FRED (observation_date,значення) для --vxd/--vxn; MT5 для --vix. Час свічок — серверний (США-синхронний).
"""
import argparse

import numpy as np
import pandas as pd

from build_calibration import load, sessions

START = "2021-01-01"
CFG = {"US30": (16, 24), "USTEC": (16, 24), "DE40": (10, 18)}


def ql(sig, r):
    return float(np.mean(np.log(sig ** 2) + r ** 2 / sig ** 2))


def session_frame(d, h0, h1):
    sess = sessions(d, h0, h1, 2.0)
    s = pd.DataFrame({"o": {k: g["Open"].iloc[0] for k, g in sess}, "c": {k: g["Close"].iloc[-1] for k, g in sess},
                      "h": {k: g["High"].max() for k, g in sess}, "l": {k: g["Low"].min() for k, g in sess}})
    s["ret"] = np.log(s.c / s.o)                   # рух усередині сесії
    s["cc"] = np.log(s.c / s.c.shift(1))           # закриття → закриття (як діапазон дня у додатку)
    return s


def sigma_methods(s):
    r2 = s.ret ** 2
    out = pd.DataFrame(index=s.index)
    out["короткий realized (5 дн.)"] = s.ret.abs().rolling(5).mean().shift(1) * np.sqrt(np.pi / 2)
    out["RMS 20 дн."] = np.sqrt(r2.rolling(20).mean().shift(1))
    out["EWMA λ=0.94"] = np.sqrt(r2.ewm(alpha=0.06).mean().shift(1))
    X = pd.DataFrame({"d": r2.shift(1), "w": r2.rolling(5).mean().shift(1), "m": r2.rolling(22).mean().shift(1)})
    har = pd.Series(np.nan, index=s.index)
    for yr in range(2021, int(s.index.year.max()) + 1):        # розширюване вікно, перенавчання щороку
        tr = (s.index < f"{yr}-01-01") & X.notna().all(axis=1)
        te = (s.index >= f"{yr}-01-01") & (s.index < f"{yr + 1}-01-01") & X.notna().all(axis=1)
        if tr.sum() < 200 or not te.any():
            continue
        beta = np.linalg.lstsq(np.c_[np.ones(tr.sum()), X[tr].values], r2[tr].values, rcond=None)[0]
        har[te] = np.sqrt(np.clip(np.c_[np.ones(te.sum()), X[te].values] @ beta, 1e-8, None))
    out["HAR (1/5/22 дн.)"] = har
    return out


def direction(d, s, h0, h1):
    rows = []
    for day, g in d[(d.index.hour >= h0) & (d.index.hour < h1)].groupby(d[(d.index.hour >= h0) & (d.index.hour < h1)].index.normalize()):
        if len(g) < 4 or day not in s.index or day < pd.Timestamp(START):
            continue
        pos = d.index.get_loc(g.index[0])
        if pos < 14:
            continue
        p0 = g["Close"].iloc[0]
        vwap = (g["High"].iloc[0] + g["Low"].iloc[0] + g["Close"].iloc[0]) / 3
        rows.append({"fwd": np.log(g["Close"].iloc[-1] / p0), "mom": np.log(p0 / d["Close"].iloc[pos - 12]),
                     "vs_open": np.log(p0 / g["Open"].iloc[0]), "vs_vwap": np.log(p0 / vwap),
                     "sig": s["ret"].abs().rolling(20).mean().shift(1).get(day, np.nan)})
    D = pd.DataFrame(rows).dropna()
    res = {}
    for name in ("mom", "vs_open", "vs_vwap"):
        m = D[name].abs() > 0.1 * D["sig"]
        hit = (np.sign(D[name][m]) == np.sign(D["fwd"][m])).mean()
        res[name] = f"{hit * 100:.1f}% (n={int(m.sum())}, z={(hit - .5) / (0.5 / np.sqrt(m.sum())):+.1f})"
    m = (np.sign(D.vs_vwap) == np.sign(D.mom)) & (D.mom.abs() > 0.1 * D.sig) & (D.vs_vwap.abs() > 0.0003)
    hit = (np.sign(D.mom[m]) == np.sign(D.fwd[m])).mean()
    res["VWAP+імпульс (логіка v11)"] = f"{hit * 100:.1f}% (n={int(m.sum())}, z={(hit - .5) / (0.5 / np.sqrt(m.sum())):+.1f})"
    return res


def index_series(path, kind):
    if kind == "fred":
        x = pd.read_csv(path); x.columns = ["date", "v"]
        x["date"] = pd.to_datetime(x["date"]); x["v"] = pd.to_numeric(x["v"], errors="coerce")
        return x.dropna().set_index("date")["v"].shift(1)         # значення попереднього дня — без заглядання вперед
    v = pd.read_csv(path, sep=";")
    v["ts"] = pd.to_datetime(v["Date"] + " " + v["Time"], format="%Y.%m.%d %H:%M")
    return v.set_index("ts")["Close"]


def main():
    ap = argparse.ArgumentParser()
    for k in ("us30", "ustec", "de40", "vxd", "vxn", "vix"):
        ap.add_argument(f"--{k}")
    a = ap.parse_args()
    idx = {"US30": (a.vxd, "fred", "VXD"), "USTEC": (a.vxn, "fred", "VXN"), "DE40": (a.vix, "mt5", "VIX (проксі)")}
    for name, path in (("US30", a.us30), ("USTEC", a.ustec), ("DE40", a.de40)):
        if not path:
            continue
        h0, h1 = CFG[name]
        d = load(path); s = session_frame(d, h0, h1)
        print(f"\n================ {name} ================")
        sm = sigma_methods(s).loc[START:]
        t = pd.concat([sm, s.loc[START:, "ret"]], axis=1).dropna()
        print(f"[1] σ сесії (рух усередині сесії), {len(t)} сесій")
        for c in sm.columns:
            z = t["ret"] / t[c]
            print(f"   {c:26s} QLIKE {ql(t[c], t['ret']):7.3f}   покриття ±1σ {(z.abs() < 1).mean() * 100:5.1f}%")
        print("[2] збіг напряму сигналів з рухом до кінця сесії:")
        for k, v in direction(d, s, h0, h1).items():
            print(f"   {k:26s} {v}")
        p, kind, label = idx[name]
        if p:
            ser = index_series(p, kind)
            g = s.copy()
            g["ew"] = np.sqrt((g.cc ** 2).ewm(alpha=0.06).mean().shift(1))
            if kind == "fred":
                g["imp"] = ser.reindex(g.index, method="ffill", tolerance=pd.Timedelta(days=5)).values / 100 / np.sqrt(252)
            else:
                g["imp"] = ser.reindex(g.index + pd.Timedelta(hours=h0 - 2), method="ffill", tolerance=pd.Timedelta(days=4)).values / 100 / np.sqrt(252)
            g = g.loc[START:].dropna(subset=["imp", "ew", "cc"])
            k = np.sqrt(np.mean(g.cc ** 2) / np.mean(g.imp ** 2))
            print(f"[3] суміш {label}/EWMA для руху закриття→закриття, {len(g)} сесій; факт/{label} = {k:.2f}")
            for w in (0.0, 0.3, 0.5, 0.7, 1.0):
                sg = w * g.imp + (1 - w) * g.ew
                z = g.cc / sg
                print(f"   вага індексу {w:.1f}: QLIKE {ql(sg, g.cc):7.3f}   покриття ±1σ {(z.abs() < 1).mean() * 100:5.1f}%")


if __name__ == "__main__":
    main()
