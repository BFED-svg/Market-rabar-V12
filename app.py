import hmac
import inspect
import os
import time
from datetime import timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import forecast_log
from analysis import analyze_market_data
from collector import collect_macro_bundle, collect_market_bundle, merge_bundles
from collectors import fetch_intraday_candles
from config import (
    ASSETS,
    DEFAULT_TF,
    DISPLAY_TZ_LABEL,
    FORECAST_LOG_ENABLED,
    MACRO_TTL_SECONDS,
    REFRESH_INTERVAL_SECONDS,
    TIMEFRAMES,
)

st.set_page_config(
    page_title="MarketRadar V12 — US100 / US30 / DE40",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Повністю ховаємо верхній системний бар Streamlit, щоб кнопки ніколи не перекривалися
st.markdown(
    """
    <style>
        header[data-testid="stHeader"] { display: none !important; height: 0px !important; }
        [data-testid="stToolbar"] { display: none !important; }
        #MainMenu { visibility: hidden !important; }
        .block-container, [data-testid="stAppViewBlockContainer"] {
            padding-top: 1.2rem !important; padding-bottom: 2rem !important;
            padding-left: 1.2rem !important; padding-right: 1.2rem !important;
            max-width: 1400px !important;
        }
        div.stButton > button { width: 100%; font-weight: 600; border-radius: 8px; padding: 0.45rem 0.6rem; }
        @media (max-width: 768px) {
            .block-container, [data-testid="stAppViewBlockContainer"] {
                padding-top: 0.8rem !important; padding-left: 0.6rem !important; padding-right: 0.6rem !important;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def _stretch(fn) -> dict:
    """Нові версії Streamlit прибирають use_container_width на користь width='stretch' — підтримуємо обидві."""
    try:
        if "width" in inspect.signature(fn).parameters:
            return {"width": "stretch"}
    except (TypeError, ValueError):
        pass
    return {"use_container_width": True}


BTN = _stretch(st.button)
PLOT = _stretch(st.plotly_chart)
TABLE = _stretch(st.dataframe)

# ───────────────────────── Авторизація ─────────────────────────
DEFAULT_PASSWORD = "2026"   # лише запасний варіант; задай APP_PASSWORD у Secrets або змінних середовища
MAX_ATTEMPTS = 5
LOCK_SECONDS = 60


def _configured_password() -> str:
    pwd = os.environ.get("APP_PASSWORD", "")
    if not pwd:
        try:
            pwd = str(st.secrets.get("APP_PASSWORD", ""))
        except Exception:
            pwd = ""
    return pwd


def check_password() -> bool:
    if st.session_state.get("authenticated"):
        return True

    configured = _configured_password()
    expected = configured or DEFAULT_PASSWORD
    st.session_state["default_pw"] = not configured

    st.markdown("<div class='notranslate' translate='no'>", unsafe_allow_html=True)
    st.subheader("🔐 MarketRadar V12 — Вхід")

    lock_until = st.session_state.get("lock_until", 0.0)
    locked = time.time() < lock_until
    if locked:
        st.error(f"Забагато спроб. Спробуй за {int(lock_until - time.time()) + 1} с.")

    pwd = st.text_input("Введіть пароль доступу:", type="password", disabled=locked)
    if st.button("Увійти", type="primary", disabled=locked):
        # Порівняння за постійний час. Лічильник спроб прив'язаний до сесії — це легкий захист, а не повноцінний брутфорс-ліміт.
        if hmac.compare_digest(pwd.encode("utf-8"), str(expected).encode("utf-8")):
            st.session_state["authenticated"] = True
            st.session_state["fails"] = 0
            st.rerun()
        else:
            fails = st.session_state.get("fails", 0) + 1
            st.session_state["fails"] = fails
            if fails >= MAX_ATTEMPTS:
                st.session_state["lock_until"] = time.time() + LOCK_SECONDS
                st.session_state["fails"] = 0
            st.error("Невірний пароль.")
    st.markdown("</div>", unsafe_allow_html=True)
    return False


if not check_password():
    st.stop()

if "selected_asset" not in st.session_state:
    st.session_state["selected_asset"] = "US100"
if "selected_tf" not in st.session_state:
    st.session_state["selected_tf"] = DEFAULT_TF

st.markdown("<div class='notranslate' translate='no'>", unsafe_allow_html=True)
st.markdown("### 📊 MarketRadar V12 — Аналітика рівнів ліквідності")

if st.session_state.get("default_pw"):
    st.warning("Використовується пароль за замовчуванням. Задай `APP_PASSWORD` у Secrets (Streamlit Cloud) або змінній середовища.")

# ───────────────────────── Верхня панель ─────────────────────────
asset_keys = list(ASSETS.keys())
tf_keys = list(TIMEFRAMES.keys())
cols = st.columns([1.1] * len(asset_keys) + [1.0, 1.0, 1.2])

for col, key in zip(cols[: len(asset_keys)], asset_keys):
    with col:
        if st.button(
            f"{ASSETS[key]['flag']} {ASSETS[key]['short']}",
            type="primary" if st.session_state["selected_asset"] == key else "secondary",
            key=f"asset_{key}",
            **BTN,
        ):
            st.session_state["selected_asset"] = key
            st.rerun()

with cols[len(asset_keys)]:
    cur_tf = st.session_state["selected_tf"] if st.session_state["selected_tf"] in tf_keys else DEFAULT_TF
    tf_choice = st.selectbox("Таймфрейм", tf_keys, index=tf_keys.index(cur_tf), label_visibility="collapsed")
    if tf_choice != st.session_state["selected_tf"]:
        st.session_state["selected_tf"] = tf_choice
        st.rerun()

with cols[len(asset_keys) + 1]:
    if st.button("🔄 Оновити", key="refresh", **BTN):
        st.cache_data.clear()
        st.rerun()

with cols[len(asset_keys) + 2]:
    auto_refresh = st.toggle("Авто-оновлення", value=True, help=f"Кожні {REFRESH_INTERVAL_SECONDS // 60} хв")


# ───────────────────────── Кеш: ринок і макро окремо ─────────────────────────
@st.cache_data(ttl=REFRESH_INTERVAL_SECONDS, show_spinner="Завантаження свічок та опціонів...")
def get_market_bundle(asset_key: str, interval: str):
    return collect_market_bundle(asset_key, interval=interval)


@st.cache_data(ttl=MACRO_TTL_SECONDS, show_spinner=False)
def get_macro_bundle(asset_key: str):
    return collect_macro_bundle(asset_key)


@st.cache_data(ttl=1800, show_spinner=False)
def get_resolution_candles(asset_key: str):
    """Повна історія 5-хвилинних свічок (без обрізання) — лише для перевірки журналу прогнозів."""
    return fetch_intraday_candles(ASSETS[asset_key]["futures"], "5m", tail=None)


# ───────────────────────── Допоміжне ─────────────────────────
LAYERS = ["Call/Put Wall", "Max Pain", "POC", "VWAP", "Gamma Flip", "Value Area (70%)", "Очікуваний діапазон дня"]
DEFAULT_LAYERS = ["Call/Put Wall", "Max Pain", "POC", "VWAP", "Gamma Flip"]
STATUS_ICON = {"ok": "🟢 ок", "fail": "🔴 збій", "n/a": "⚪ н/з", "empty": "🟡 порожньо"}


def _f(v, nd: int = 1, suffix: str = "") -> str:
    return "н/д" if v is None else f"{v:,.{nd}f}{suffix}"


def build_price_chart(bundle: dict, m: dict, tf: str, layers: list):
    candles = bundle["candles"]
    price = m["current_price"]
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=candles["Time"], open=candles["Open"], high=candles["High"], low=candles["Low"], close=candles["Close"],
            name=bundle["asset_key"], increasing_line_color="#16a34a", decreasing_line_color="#dc2626",
        )
    )

    if "VWAP" in layers and m["vwap_series"] is not None and not m["vwap_series"].empty:
        vs = m["vwap_series"]
        fig.add_trace(go.Scatter(x=vs["Time"], y=vs["VWAP"], mode="lines", name="VWAP",
                                 line=dict(color="#0ea5e9", width=1.8)))
    if "Value Area (70%)" in layers and m["vah"] is not None and m["val"] is not None:
        fig.add_hrect(y0=m["val"], y1=m["vah"], fillcolor="rgba(217,119,6,0.09)", line_width=0)
    em = m["expected_move"]
    if "Очікуваний діапазон дня" in layers and em:
        rg = em.get("ranges") or {}
        if rg:   # v12: ймовірнісні діапазони (зовнішній 80%, внутрішній 50%) замість єдиного ±1σ
            for lvl, alpha in sorted(rg.items(), reverse=True):
                fig.add_hrect(y0=rg[lvl]["low"], y1=rg[lvl]["high"], fillcolor=f"rgba(124,58,237,{alpha * 0.1:.3f})", line_width=0)
        else:
            fig.add_hrect(y0=em["low"], y1=em["high"], fillcolor="rgba(124,58,237,0.05)", line_width=0)

    levels = []
    if "Call/Put Wall" in layers:
        levels += [(m["call_wall"], "Call Wall", "#dc2626", "solid"), (m["put_wall"], "Put Wall", "#16a34a", "solid")]
    if "Max Pain" in layers:
        levels.append((m["max_pain"], "Max Pain", "#2563eb", "dash"))
    if "POC" in layers:
        levels.append((m["poc_price"], "Volume POC" if m["profile_volume_based"] else "TPO POC", "#d97706", "dot"))
    if "Gamma Flip" in layers:
        levels.append((m["gamma_flip"], "Gamma Flip", "#7c3aed", "dashdot"))

    # Вісь Y підлаштовуємо під свічки + близькі рівні (±1.2%), щоб далекі стіни не «стискали» свічки
    lo, hi = float(candles["Low"].min()), float(candles["High"].max())
    outside = []
    drawn = 0
    for y, label, color, dash in levels:
        if y is None:
            continue
        if price and abs(y - price) / price <= 0.012:
            lo, hi = min(lo, y), max(hi, y)
            fig.add_hline(y=y, line_color=color, line_dash=dash, line_width=1.5,
                          annotation_text=f"{label} {y:,.1f}",
                          annotation_position="top left" if drawn % 2 == 0 else "top right",
                          annotation_font_size=11, annotation_font_color=color)
            drawn += 1
        else:
            outside.append(f"{label} {y:,.1f}")
    t = m["forecast"]["target"]
    if price and abs(t - price) / price <= 0.012:
        lo, hi = min(lo, t), max(hi, t)
    pad = (hi - lo) * 0.12 or 1.0
    fig.update_yaxes(range=[lo - pad, hi + pad])

    fc = m["forecast"]
    target = fc["target"]
    last_time = candles["Time"].iloc[-1]
    last_close = float(candles["Close"].iloc[-1])
    future_time = last_time + timedelta(minutes=TIMEFRAMES[tf]["minutes"] * 9)
    p = fc["touch_prob"]
    label = {"up": "Сценарій ▲", "down": "Сценарій ▼", "range": "Магніт"}[fc["direction"]]
    label += f": {target:,.1f}" + (f" (P≈{p * 100:.0f}%)" if p is not None else "")
    fig.add_trace(
        go.Scatter(
            x=[last_time, future_time], y=[last_close, target],
            mode="lines+markers+text", name="Сценарій",
            line=dict(color="#7c3aed", width=2.5, dash="dot"), marker=dict(size=[6, 10], color="#7c3aed"),
            text=["", label], textposition="middle right",
        )
    )
    if fc["invalidation"] is not None and price and abs(fc["invalidation"] - price) / price <= 0.012:
        fig.add_hline(y=fc["invalidation"], line_color="#6b7280", line_dash="dot", line_width=1,
                      annotation_text=f"Скасування {fc['invalidation']:,.1f}", annotation_position="bottom right",
                      annotation_font_size=10, annotation_font_color="#6b7280")
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])   # без порожніх вихідних
    fig.update_layout(
        height=450, margin=dict(l=10, r=70, t=15, b=15), xaxis_rangeslider_visible=False, template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig, outside


def render_bias(m: dict):
    b = m["bias"]
    icon = "🟢" if "Бичачий" in b["label"] else "🔴" if "Ведмежий" in b["label"] else "⚪"
    st.markdown(f"**Контекст:** {icon} {b['label']} (бал {b['score']:+d} з ±{b['max']})")
    with st.expander("З чого складається оцінка"):
        if b["components"]:
            st.dataframe(
                pd.DataFrame(b["components"]).rename(columns={"name": "Фактор", "score": "Бал", "detail": "Пояснення"}),
                hide_index=True, **TABLE,
            )
        st.caption({"none": "Бектест 2021–2026: для цього активу сигнали напряму не дали переваги над 50%.",
                    "weak": "Бектест 2021–2026: перевага сигналів напряму слабка (≈53–56% збігів)."}.get(b.get("edge"), "")
                   + " Це зведення стану ринку за прозорими правилами, а не торговий сигнал і не фінансова порада.")


def render_forecast(m: dict):
    fc = m["forecast"]
    icon = {"up": "🟢 ▲ вгору", "down": "🔴 ▼ вниз", "range": "⚪ діапазон"}[fc["direction"]]
    c = st.columns(4)
    c[0].metric("Сценарій дня", icon)
    c[1].metric("Ціль / магніт", _f(fc["target"]),
                help="Обмежена типовим рухом (σ) на залишок сесії — далекі рівні не показуються як ціль")
    c[2].metric("Ймовірність дотику", "—" if fc["touch_prob"] is None else f"≈{fc['touch_prob'] * 100:.0f}%",
                help="Шанс торкнутися цілі до кінця сесії. Калібровано на історії 2021–2026 (залежить від відстані в σ і частки сесії, що залишилась). Не гарантія й не сигнал.")
    c[3].metric("Скасування", _f(fc["invalidation"]),
                help="Якщо ціна закріпилась за цим рівнем, базовий сценарій не працює")
    st.caption(f"Довіра до сценарію: **{fc['confidence']}** (евристика) · залишилось ≈{fc['session_fraction'] * 100:.0f}% сесії"
               + (f" · σ на залишок ≈ ±{fc['sigma_rem_points']:,.0f} пунктів" if fc["sigma_rem_points"] else ""))
    if fc.get("edge") == "none":
        st.caption("🔬 Бектест: для цього активу напрям за VWAP/імпульсом історично не краще за 50% — спирайтеся на діапазони та ймовірності, а не на напрям.")
    for n in fc["notes"]:
        st.warning(n)
    if m.get("etf_stale") and m["has_options"]:
        st.caption("ℹ️ Біржа США зараз закрита: ціна ETF із останнього закриття, тому опціонні рівні наближені.")
    if fc["scenarios"]:
        with st.expander("Сценарії"):
            for sc in fc["scenarios"]:
                lvl = "" if sc["level"] is None else f" — **{sc['level']:,.1f}**"
                st.write(f"• **{sc['name']}**{lvl}: {sc['text']}")


def render_dashboard(asset_key: str, tf: str):
    market = get_market_bundle(asset_key, tf)
    macro = get_macro_bundle(asset_key)
    bundle = merge_bundles(market, macro)
    m = analyze_market_data(bundle)
    cfg = bundle["config"]
    if FORECAST_LOG_ENABLED:
        now_utc = pd.Timestamp.now(tz="UTC").tz_localize(None)
        forecast_log.log_forecast(asset_key, tf, m, cfg, now_utc)
        forecast_log.resolve_pending(now_utc, get_resolution_candles)

    st.caption(
        f"Актив: **{cfg['name']}** | Опціони: **{bundle['options_source']}** | "
        f"Оновлено: **{bundle['updated_local']} ({DISPLAY_TZ_LABEL})** | Макро: **{bundle['macro_updated_utc']}**"
    )

    (st.info if m["has_options"] else st.warning)(f"**Висновок:** {m['summary']}")
    render_forecast(m)
    render_bias(m)

    # Метрики
    r1 = st.columns(5)
    r1[0].metric("Поточна ціна", _f(m["current_price"]))
    r1[1].metric("🔴 Call Wall (Спротив)", _f(m["call_wall"]))
    r1[2].metric("🔵 Max Pain (Магніт)", _f(m["max_pain"]))
    r1[3].metric("🟢 Put Wall (Підтримка)", _f(m["put_wall"]))
    r1[4].metric("⚡ Net GEX", "н/д" if not m["has_options"] else f"{m['net_gex_m']:+,.1f}M $")

    em = m["expected_move"]
    r2 = st.columns(5)
    r2[0].metric("🟣 Gamma Flip", _f(m["gamma_flip"]))
    r2[1].metric("VWAP сесії", _f(m["vwap"]), help=None if m["profile_volume_based"] else "У цього інструмента немає обсягу — VWAP не рахується")
    r2[2].metric("POC сесії", _f(m["poc_price"]), help="За обсягом" if m["profile_volume_based"] else "За часом (TPO): обсягу в даних немає")
    r2[3].metric(
        "Очікуваний рух дня",
        "н/д" if not em else f"±{em['points']:,.0f}",
        delta=None if not em else f"±{em['pct']:.2f}%",
        delta_color="off",
        help=None if not em else (f"σ сесії ≈ {em['source']}; діапазон від {em['ref_label']} ({em['ref']:,.1f})"
                                  + (" · індекс волатильності — проксі" if em["proxy"] else "")),
    )
    r2[4].metric("Put/Call (за OI)", _f(m["pcr"], 2), help="Вище 1 — путів більше, ніж колів")
    if em and em.get("ranges"):
        txt = " · ".join(f"**{int(lvl * 100)}%**: {v['low']:,.0f} — {v['high']:,.0f}" for lvl, v in sorted(em["ranges"].items()))
        st.caption(f"Діапазон дня від {em['ref_label']} ({em['ref']:,.0f}): {txt}"
                   + ("" if em.get("ranges_calibrated") else " · (без калібрування: нормальний розподіл, хвости недооцінені)"))

    # Графік
    st.markdown(f"**Графік {cfg['name']} ({tf}, час: {DISPLAY_TZ_LABEL})**")
    layers = st.multiselect("Шари на графіку", LAYERS, default=DEFAULT_LAYERS, key="layers")
    if not bundle["candles"].empty:
        fig, outside = build_price_chart(bundle, m, tf, layers)
        st.plotly_chart(fig, **PLOT)
        if outside:
            st.caption("Рівні поза видимою зоною графіка: " + " · ".join(outside))
    else:
        st.warning("Свічковий графік тимчасово недоступний для цього тікера.")

    # Опціони по страйках
    with st.expander("📊 Опціони по рівнях: відкритий інтерес та GEX"):
        if m["has_options"]:
            tab_oi, tab_gex = st.tabs(["Відкритий інтерес + обсяг", "GEX по страйках"])
            with tab_oi:
                sc = m["strikes_chart"]
                bar = go.Figure()
                bar.add_trace(go.Bar(x=sc["index_strike"], y=sc["C"], name="Call (Спротив)", marker_color="#dc2626"))
                bar.add_trace(go.Bar(x=sc["index_strike"], y=sc["P"], name="Put (Підтримка)", marker_color="#16a34a"))
                bar.add_vline(x=m["current_price"], line_dash="dash", line_color="#111827")
                bar.update_layout(barmode="group", height=300, margin=dict(l=10, r=10, t=10, b=10), template="plotly_white")
                st.plotly_chart(bar, **PLOT)
            with tab_gex:
                gx = m["gex_chart"]
                gfig = go.Figure(go.Bar(x=gx["index_strike"], y=gx["net_gex_m"], name="Net GEX, M$",
                                        marker_color=["#16a34a" if v >= 0 else "#dc2626" for v in gx["net_gex_m"]]))
                gfig.add_vline(x=m["current_price"], line_dash="dash", line_color="#111827")
                if m["gamma_flip"]:
                    gfig.add_vline(x=m["gamma_flip"], line_dash="dashdot", line_color="#7c3aed",
                                   annotation_text=f"Flip {m['gamma_flip']:,.1f}", annotation_font_color="#7c3aed")
                gfig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), template="plotly_white", yaxis_title="M$ на 1%")
                st.plotly_chart(gfig, **PLOT)
                st.caption("Зелене — дилери стабілізують ціну (колова гамма), червоне — посилюють рух (путова гамма).")
        else:
            st.caption("Недостатньо даних по страйках для побудови графіків.")

    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🧭 Настрої ринку та Волатильність")
        sent = bundle["sentiment"]
        if sent.get("ok"):
            d = f", {sent['delta']:+.1f} до вчора" if sent.get("delta") is not None else ""
            st.write(f"**CNN Fear & Greed:** `{sent['score']}/100` ({sent['rating']}{d})")
            if sent.get("pcr_score") is not None:
                st.write(f"**Put/Call Options Index:** `{sent['pcr_score']}/100` ({sent['pcr_rating']})")
        else:
            st.caption("Індекс настроїв CNN тимчасово недоступний.")

        vol = bundle["volatility"]
        if vol.get("ok"):
            st.write(f"**{cfg['vol_name']} (ФРС США):** `{vol['value']}` ({vol['delta']:+.2f} за день, дата: {vol['date']})")
        else:
            st.caption("Індекс волатильності FRED тимчасово недоступний.")

        cot = bundle["cot"]
        if cot.get("ok"):
            w = f", {cot['delta']:+,d} за тиждень" if cot.get("delta") is not None else ""
            st.write(f"**CFTC COT (Фонди, {cot['date']}):** `{cot['net_inst']:+,d}` контр.{w} → **{cot['bias']}**")
        else:
            st.caption(cot.get("reason", "Дані CFTC COT недоступні."))

    with col2:
        st.subheader(f"📅 Новини сьогодні ({DISPLAY_TZ_LABEL}) та Ринки прогнозів")
        cal = bundle["calendar"]
        if cal:
            for ev in cal:
                line = f"{ev['impact']} **{ev['time']}** [{ev['currency']}] {ev['title']} (прогноз: `{ev['forecast']}`, попер.: `{ev['previous']}`)"
                st.write(f"~~{line}~~ ✅" if ev["past"] else f"⏳ {line}")
        else:
            st.caption("Важливих макроекономічних подій на сьогодні не знайдено.")

        poly = bundle["polymarket"]
        if poly:
            st.markdown("**Polymarket (активні ставки):**")
            for p in poly:
                st.write(f"• {p}")

    if FORECAST_LOG_ENABLED:
        with st.expander("🧪 Якість прогнозів (журнал)"):
            stats = forecast_log.summarize()
            st.caption(f"Записів: {stats['total']} · перевірено: {stats['resolved']} · очікують кінця сесії: {stats['pending']} · без даних: {stats['nodata']}. "
                       "Прогнози записуються автоматично (не частіше разу на 30 хв на актив) і перевіряються після закриття сесії за 5-хвилинними свічками.")
            if stats["brier"] is not None:
                st.write(f"Brier ймовірності дотику: **{stats['brier']:.3f}** (базова лінія «середня частота»: {stats['brier_base']:.3f}; менше — краще)")
            if not stats["calibration"].empty:
                st.dataframe(stats["calibration"].astype({"діапазон p": str}), hide_index=True, **TABLE)
            if not stats["direction"].empty:
                st.markdown("**Збіг напряму з рухом до кінця сесії**")
                st.dataframe(stats["direction"], hide_index=True, **TABLE)
            if stats["total"] == 0:
                st.info("Журнал порожній — накопичується під час роботи. На Streamlit Cloud файли тимчасові: задайте MR_LOG_PATH на постійний диск або періодично вигружайте CSV.")
            else:
                st.download_button("Завантажити журнал (CSV)", forecast_log.load_all().to_csv(index=False).encode("utf-8"),
                                   file_name="forecast_log.csv", mime="text/csv")

    with st.expander("🩺 Стан джерел даних"):
        health = pd.DataFrame(bundle["health"])
        health["status"] = health["status"].map(STATUS_ICON)
        st.dataframe(
            health.rename(columns={"source": "Джерело", "status": "Статус", "ms": "мс", "note": "Примітка"}),
            hide_index=True, **TABLE,
        )

    st.caption("Інформація має аналітичний характер і не є фінансовою порадою. Дані з відкритих джерел можуть запізнюватися або бути неповними.")


# Авто-оновлення: лише цей блок перемальовується за таймером (потрібен Streamlit ≥ 1.37)
fragment = st.fragment(run_every=REFRESH_INTERVAL_SECONDS if auto_refresh else None)(render_dashboard)
fragment(st.session_state["selected_asset"], st.session_state["selected_tf"])

st.markdown("</div>", unsafe_allow_html=True)
