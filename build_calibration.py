"""Будує calibration.json для MarketRadar v12 з історичних свічок (формат MT5: Date;Time;Open;High;Low;Close;...).

Що калібрується (усе — у одиницях σ дня, де σ = EWMA(λ=0.94) денних прибутковостей закриття→закриття сесії):
  1. Ймовірність дотику рівня до кінця сесії: таблиця p(відстань у σ, частка сесії, що залишилась).
     Замінює формулу 2·(1−Φ(d/σ)), яка завищувала ймовірність на 10–20 п.п.
  2. Квантилі |рух дня|/σ — для діапазонів 50% / 68% / 80% / 90% з урахуванням товстих хвостів.

Запуск:
  python backtest/build_calibration.py --us30 US30_H2.csv --ustec USTEC_H2.csv --de40 DE40_H2.csv
Для 5-хвилинних даних вкажіть --bar-hours 0.0833 --us-session 16:24 --de-session 10:18 (час серверний).
"""
import argparse
import json
from datetime import date

import numpy as np
import pandas as pd
from scipy.stats import norm

D_GRID = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
QUANTILES = [0.5, 0.68, 0.8, 0.9]
EWMA_ALPHA = 0.06            # λ = 0.94 (RiskMetrics)
MIN_SIGMA_HISTORY = 30


def load(path: str) -> pd.DataFrame:
    d = pd.read_csv(path, sep=";")
    d["ts"] = pd.to_datetime(d["Date"] + " " + d["Time"], format="%Y.%m.%d %H:%M")
    return d.set_index("ts")[["Open", "High", "Low", "Close"]].astype(float)


def sessions(d: pd.DataFrame, h0: int, h1: int, bar_hours: float) -> list:
    """Повні сесії (бари з годиною початку в [h0, h1)); повертає список DataFrame за днями."""
    x = d[(d.index.hour >= h0) & (d.index.hour < h1)]
    need = int(round((h1 - h0) / bar_hours))
    out = []
    for day, g in x.groupby(x.index.normalize()):
        if len(g) == need:
            out.append((day, g))
    return out


def build_records(name: str, sess: list) -> tuple:
    """Повертає (рядки для таблиці дотиків, рядки z-оцінок руху дня)."""
    closes = pd.Series({day: g["Close"].iloc[-1] for day, g in sess})
    cc = np.log(closes / closes.shift(1))
    ew = np.sqrt((cc ** 2).ewm(alpha=EWMA_ALPHA, min_periods=MIN_SIGMA_HISTORY).mean().shift(1))
    touch_rows, z_rows = [], []
    for day, g in sess:
        sg = ew.get(day)
        if sg is None or not np.isfinite(sg) or sg <= 0:
            continue
        if np.isfinite(cc.get(day, np.nan)):
            z_rows.append({"asset": name, "day": day, "z": abs(cc[day]) / sg})
        n = len(g)
        for j in range(-1, n - 1):                    # j=-1: рішення на відкритті; j>=0: після закриття бару j
            price = g["Open"].iloc[0] if j < 0 else g["Close"].iloc[j]
            rest = g.iloc[j + 1:]
            f = (n - 1 - j) / n if j >= 0 else 1.0
            touch_rows.append({"asset": name, "day": day, "f": f,
                               "up": np.log(rest["High"].max() / price) / sg,
                               "dn": np.log(price / rest["Low"].min()) / sg, "sigma": sg})
    return touch_rows, z_rows


def make_table(T: pd.DataFrame, f_grid: list) -> np.ndarray:
    tab = np.zeros((len(f_grid), len(D_GRID)))
    for i, f in enumerate(f_grid):
        if f == 0.0:
            tab[i] = [1.0] + [0.0] * (len(D_GRID) - 1)
            continue
        g = T[np.isclose(T["f"], f)]
        for k, d in enumerate(D_GRID):
            tab[i, k] = 1.0 if d == 0 else 0.5 * ((g["up"] >= d).mean() + (g["dn"] >= d).mean())
    tab = np.minimum.accumulate(tab, axis=1)          # не зростає з відстанню
    tab = np.maximum.accumulate(tab, axis=0)          # не спадає зі збільшенням залишку сесії
    return tab


def lookup(tab, f_grid, d, f):
    """Білінійна інтерполяція (та сама, що використовує analysis.py)."""
    d = min(max(d, 0.0), D_GRID[-1])
    f = min(max(f, 0.0), 1.0)
    col = np.array([np.interp(d, D_GRID, tab[i]) for i in range(len(f_grid))])
    return float(np.interp(f, f_grid, col))


def brier(T: pd.DataFrame, predict) -> float:
    errs = []
    for d in D_GRID[1:]:
        for side in ("up", "dn"):
            o = (T[side] >= d).astype(float).to_numpy()
            p = np.array([predict(d, f) for f in T["f"]])
            errs.append(np.mean((p - o) ** 2))
    return float(np.mean(errs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--us30"); ap.add_argument("--ustec"); ap.add_argument("--de40")
    ap.add_argument("--out", default="calibration.json")
    ap.add_argument("--train-end", default="2024-12-31", help="межа навчання для чесної перевірки поза вибіркою")
    ap.add_argument("--start", default="2021-01-01", help="початок (до цього EWMA ще не прогрітий)")
    ap.add_argument("--bar-hours", type=float, default=2.0)
    ap.add_argument("--us-session", default="16:24", help="години серверного часу, напр. 16:24 (US) ")
    ap.add_argument("--de-session", default="10:18")
    a = ap.parse_args()

    us = tuple(int(x) for x in a.us_session.split(":"))
    de = tuple(int(x) for x in a.de_session.split(":"))
    srcs = [("US30", a.us30, us), ("USTEC", a.ustec, us), ("DE40", a.de40, de)]
    T_all, Z_all = [], []
    for name, path, (h0, h1) in srcs:
        if not path:
            continue
        t, z = build_records(name, sessions(load(path), h0, h1, a.bar_hours))
        T_all += t; Z_all += z
        print(f"{name}: {len(t)} точок рішення, {len(z)} сесій")
    T, Z = pd.DataFrame(T_all), pd.DataFrame(Z_all)
    T = T[T["day"] >= a.start]; Z = Z[Z["day"] >= a.start]
    f_grid = [0.0] + sorted(T["f"].round(6).unique().tolist())

    tr, te = T[T["day"] <= a.train_end], T[T["day"] > a.train_end]
    ztr, zte = Z[Z["day"] <= a.train_end], Z[Z["day"] > a.train_end]
    tab_tr = make_table(tr, f_grid)

    def gauss(d, f):                                   # стара формула v11 (σ залишку = σ·√f)
        s = np.sqrt(max(f, 1e-6))
        return min(1.0, 2.0 * (1.0 - norm.cdf(d / s)))

    print(f"\n=== Перевірка поза вибіркою: навчання ≤ {a.train_end} ({len(tr)} точок), тест після ({len(te)} точок) ===")
    if len(te):
        b_old = brier(te, gauss)
        b_new = brier(te, lambda d, f: lookup(tab_tr, f_grid, d, f))
        print(f"Brier (менше — краще): формула v11 {b_old:.4f} → калібрована таблиця {b_new:.4f}  ({(1 - b_new / b_old) * 100:+.1f}%)")
        print("d (σ)   f     v11    таблиця  факт(тест)")
        for d in (0.3, 0.5, 1.0):
            for f in (0.25, 0.5, 0.75):
                g = te[np.isclose(te["f"], f)]
                emp = 0.5 * ((g["up"] >= d).mean() + (g["dn"] >= d).mean())
                print(f"{d:4.1f}  {f:4.2f}  {gauss(d, f) * 100:5.1f}%  {lookup(tab_tr, f_grid, d, f) * 100:6.1f}%  {emp * 100:6.1f}%")

    qs = {str(q): float(Z["z"].quantile(q)) for q in QUANTILES}
    print("\nКвантилі |рух дня|/σ (усі дані):", {k: round(v, 2) for k, v in qs.items()},
          "| нормальний розподіл дав би", {str(q): round(float(norm.ppf(0.5 + q / 2)), 2) for q in QUANTILES})
    if len(zte):
        q_tr = {q: float(ztr["z"].quantile(q)) for q in QUANTILES}
        print("Покриття на тесті з квантилями навчання:", {str(q): f"{(zte['z'] <= v).mean() * 100:.0f}%" for q, v in q_tr.items()})

    tab_full = make_table(T, f_grid)
    out = {"version": 12, "built": date.today().isoformat(), "d_grid": D_GRID, "f_grid": f_grid,
           "touch": np.round(tab_full, 4).tolist(), "abs_z_quantiles": qs,
           "meta": {"sessions": int(len(Z)), "points": int(len(T)), "start": a.start, "bar_hours": a.bar_hours,
                    "sigma": "EWMA(0.94) денних прибутковостей закриття→закриття сесії",
                    "assets": [s[0] for s in srcs if s[1]]}}
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("\nЗбережено", a.out)


if __name__ == "__main__":
    main()
