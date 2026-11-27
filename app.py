"""SolSense — пользовательский интерфейс (Streamlit).

Запуск:  streamlit run app.py   (или ./run.sh)
"""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import config
from solsense import pipeline, report
from solsense.onchain import METRIC_INFO
from solsense.storage import Storage

st.set_page_config(page_title="SolSense — анализ Solana", page_icon="◎", layout="wide")

GREEN, RED, GREY, BLUE, ORANGE = "#1a9850", "#d73027", "#8c8c8c", "#2b6cb0", "#dd6b20"
LABEL_RU = {"positive": "положительная", "neutral": "нейтральная", "negative": "отрицательная"}


@st.cache_resource
def get_store() -> Storage:
    return Storage()


store = get_store()


def fmt_score(v):
    return "нет данных" if v is None else f"{v:+.0f}"


def fmt_money(v):
    if v is None:
        return "—"
    for div, suf in ((1e12, " трлн"), (1e9, " млрд"), (1e6, " млн")):
        if abs(v) >= div:
            return f"${v / div:,.2f}{suf}"
    return f"${v:,.2f}"


def sig_icon(v):
    return "🟢" if v > 0 else "🔴" if v < 0 else "⚪"


# ================================================================ боковая панель
with st.sidebar:
    st.title("◎ SolSense")
    st.caption("Комплексный анализ криптовалюты: технический, фундаментальный, ончейн, настроения")
    asset = st.selectbox("Криптовалюта", [config.MAIN_ASSET],
                         format_func=lambda a: f"{config.ASSETS[a]['name']} ({a})")
    st.caption(f"Объект сравнения: {config.ASSETS[config.BENCHMARK_ASSET]['name']}")
    preset = st.radio("Период анализа", ["30 дней", "90 дней", "180 дней", "365 дней", "Свои даты"],
                      index=1, horizontal=True)
    today = date.today()
    if preset == "Свои даты":
        c1, c2 = st.columns(2)
        start_d = c1.date_input("С", today - timedelta(days=90))
        end_d = c2.date_input("По", today)
    else:
        end_d = today
        start_d = today - timedelta(days=int(preset.split()[0]))
    start, end = start_d.isoformat(), end_d.isoformat()

    st.divider()
    if st.button("① Загрузить данные из источников", type="primary"):
        with st.spinner("Запрашиваю Binance, CoinGecko, DefiLlama, Solana RPC, новости…"):
            st.session_state["fetch_status"] = pipeline.fetch_all(store, asset, start=start, end=end)
        with st.spinner("Считаю…"):
            st.session_state["result"] = pipeline.run_analysis(store, start, end, asset, mode="live")
    if st.button("② Пересчитать по сохранённым данным", 
                 help="Без обращения к интернету: расчёт за выбранный период по данным из базы. "
                      "Одинаковые данные дают одинаковый результат."):
        with st.spinner("Считаю…"):
            st.session_state["result"] = pipeline.run_analysis(store, start, end, asset, mode="recalc")
    st.caption(f"База данных: `{config.DB_PATH.name}`")
    last = store.last_fetch_time("binance")
    st.caption(f"Последняя загрузка цен: {last[:16].replace('T', ' ') + ' UTC' if last else 'ещё не было'}")

if "fetch_status" in st.session_state:
    fs = pd.DataFrame(st.session_state["fetch_status"])
    skipped = fs.get("пропущен", pd.Series(False, index=fs.index))
    bad = fs[~fs["ok"]]
    with st.expander(f"Статус загрузки: успешно {int((fs['ok'] & ~skipped).sum())} из {int((~skipped).sum())}"
                     + (f" · ошибок {len(bad)}" if len(bad) else ""), expanded=bool(len(bad))):
        for row in fs.itertuples():
            text = row.сообщение + (f" (частично: {row.предупреждение})" if row.предупреждение else "")
            (st.info if getattr(row, "пропущен", False) else
             st.error if not row.ok else st.warning if row.предупреждение else st.success)(
                f"**{row.источник}** — {text}")

res = st.session_state.get("result")
if res is None:
    st.header("SolSense — аналитическая система Solana")
    st.info("Нажмите **«① Загрузить данные из источников»** слева. Система получит данные из внешних "
            "API, сохранит их в базу и выполнит анализ. Если данные уже загружались ранее, можно "
            "нажать **«② Пересчитать»** — расчёт выполнится без интернета.")
    st.stop()

tabs = st.tabs(["Главная", "Технический анализ", "Фундаментальный анализ", "Ончейн-анализ",
                "Анализ настроений", "Комплексный анализ", "История", "Исходные данные"])

# ================================================================ 1. Главная
with tabs[0]:
    mkt = res.get("market") or {}
    prices = res["prices"]
    last_close = prices["close"].dropna().iloc[-1] if "close" in prices and prices["close"].notna().any() else None
    st.subheader(f"{config.ASSETS[asset]['name']} ({asset}) · {res['period_start']} — {res['period_end']}")
    c = st.columns(5)
    price = mkt.get("price_usd") or last_close
    c[0].metric("Текущая цена", "—" if price is None else f"${price:,.2f}",
                None if mkt.get("change_24h_pct") is None else f"{mkt['change_24h_pct']:+.2f}% за 24 ч")
    if last_close is not None and prices["close"].notna().sum() > 1:
        first = prices["close"].dropna().iloc[0]
        c[1].metric("Изменение за период", f"{last_close / first - 1:+.1%}")
    c[2].metric("Интегральная оценка S", report.overall_score_text(res))
    c[3].metric("Достоверность (Confidence)", f"{res['confidence']:.0f}%")
    upd = (mkt.get("_fetched_at") or res["created_at"])[:16].replace("T", " ")
    c[4].metric("Данные обновлены (UTC)", upd)
    box = {"ok": st.success, "preliminary": st.warning, "insufficient": st.error}[res["verdict_code"]]
    box(f"**{res['verdict']}**")
    for w in res["warnings"]:
        st.warning(w)
    if "close" in prices:
        fig = go.Figure(go.Scatter(x=prices.index, y=prices["close"], line=dict(color=BLUE), name="Цена"))
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), title="Цена SOL, USD")
        st.plotly_chart(fig)
    bm = res.get("benchmark")
    if bm:
        st.caption(f"Сравнение с BTC за период: SOL {bm['sol_return']:+.1%}, BTC {bm['btc_return']:+.1%}, "
                   f"корреляция дневных доходностей {bm['corr']:+.2f}")

# ================================================================ 2. Технический анализ
with tabs[1]:
    ta = res["ta"]
    if ta.get("score") is None:
        st.error(ta.get("message", "Технический анализ не выполнен"))
    else:
        d = ta["data"]
        c = st.columns(4)
        c[0].metric("Оценка модуля", fmt_score(ta["score"]))
        c[1].metric("Тренд", ta["trend"])
        c[2].metric("Поддержка", "—" if not ta["support"] else f"${ta['support']['level']:,.2f}")
        c[3].metric("Сопротивление", "—" if not ta["resistance"] else f"${ta['resistance']['level']:,.2f}")
        show = st.multiselect("Показать на графике", ["SMA20", "SMA50", "EMA12", "EMA26", "Bollinger Bands",
                                                     "Уровни"], default=["SMA20", "SMA50", "Bollinger Bands", "Уровни"])
        fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                            row_heights=[0.5, 0.15, 0.175, 0.175],
                            subplot_titles=("Цена и индикаторы", "Объём", "RSI(14)", "MACD(12, 26, 9)"))
        fig.add_trace(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"],
                                     close=d["close"], name="SOL"), row=1, col=1)
        for name, col, color in [("SMA20", "sma20", ORANGE), ("SMA50", "sma50", BLUE),
                                 ("EMA12", "ema12", "#805ad5"), ("EMA26", "ema26", "#319795")]:
            if name in show:
                fig.add_trace(go.Scatter(x=d.index, y=d[col], name=name, line=dict(color=color, width=1.3)),
                              row=1, col=1)
        if "Bollinger Bands" in show:
            fig.add_trace(go.Scatter(x=d.index, y=d["bb_upper"], name="BB верх", line=dict(color=GREY, dash="dot")), row=1, col=1)
            fig.add_trace(go.Scatter(x=d.index, y=d["bb_lower"], name="BB низ", line=dict(color=GREY, dash="dot"),
                                     fill="tonexty", fillcolor="rgba(140,140,140,0.08)"), row=1, col=1)
        if "Уровни" in show:
            for lvl, color in ((ta["support"], GREEN), (ta["resistance"], RED)):
                if lvl:
                    fig.add_hline(y=lvl["level"], line=dict(color=color, dash="dash"), row=1, col=1)
        vol_colors = [GREEN if c >= o else RED for c, o in zip(d["close"], d["open"])]
        fig.add_trace(go.Bar(x=d.index, y=d["volume"], marker_color=vol_colors, name="Объём"), row=2, col=1)
        fig.add_trace(go.Scatter(x=d.index, y=d["rsi"], name="RSI", line=dict(color="#805ad5")), row=3, col=1)
        fig.add_hrect(y0=70, y1=100, fillcolor=RED, opacity=0.08, line_width=0, row=3, col=1)
        fig.add_hrect(y0=0, y1=30, fillcolor=GREEN, opacity=0.08, line_width=0, row=3, col=1)
        fig.add_trace(go.Scatter(x=d.index, y=d["macd"], name="MACD", line=dict(color=BLUE)), row=4, col=1)
        fig.add_trace(go.Scatter(x=d.index, y=d["signal"], name="Сигнальная", line=dict(color=ORANGE)), row=4, col=1)
        fig.add_trace(go.Bar(x=d.index, y=d["hist"], name="Гистограмма",
                             marker_color=[GREEN if h >= 0 else RED for h in d["hist"]]), row=4, col=1)
        fig.update_layout(height=900, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=40, b=10),
                          legend=dict(orientation="h", y=1.02))
        st.plotly_chart(fig)
        st.markdown("#### Технические сигналы")
        for s in ta["signals"]:
            st.markdown(f"{sig_icon(s['signal'])} **{s['name']}** ({s['signal']:+d}) — {s['explanation']}")
        st.caption(f"Оценка = сумма пяти сигналов × 20 = {ta['score']:+.0f}. За 90 дней: дней в зоне "
                   f"перекупленности {ta['overbought_days_90']}, перепроданности {ta['oversold_days_90']}.")

# ================================================================ 3. Фундаментальный анализ
with tabs[2]:
    fa = res["fa"]
    mkt = res.get("market") or {}
    c = st.columns(4)
    c[0].metric("Оценка модуля", fmt_score(fa.get("score")))
    c[1].metric("Market Cap", fmt_money(mkt.get("market_cap_usd")))
    c[2].metric("FDV", fmt_money(mkt.get("fdv_usd")))
    circ = mkt.get("circulating_supply") or (res.get("rpc") or {}).get("circulating_supply")
    c[3].metric("В обращении", "—" if not circ else f"{circ / 1e6:,.0f} млн SOL")
    if fa.get("message"):
        st.error(fa["message"])
    rows = [{"Направление": cr["name"],
             "Балл": "нет данных" if cr["score"] is None else f"{cr['score']:+d}",
             "Обоснование": cr["explanation"], "Влияние на токен": cr["effect"], "Источник": cr["source"]}
            for cr in fa.get("criteria", [])]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("Шкала: +2 положительное влияние … −2 отрицательное. Оценка модуля = средний балл "
               "оценённых направлений × 50. При оценке менее 5 из 8 направлений модуль не рассчитывается.")
    if fa.get("risks"):
        st.warning("Фундаментальные риски: " + ", ".join(fa["risks"]))

# ================================================================ 4. Ончейн-анализ
with tabs[3]:
    on = res["on"]
    rpc = res.get("rpc") or {}
    c = st.columns(5)
    c[0].metric("Оценка модуля", fmt_score(on.get("score")))
    c[1].metric("Доля стейкинга", "—" if rpc.get("staking_ratio") is None else f"{rpc['staking_ratio']:.1%}")
    c[2].metric("Активные валидаторы", "—" if rpc.get("validators_active") is None else f"{rpc['validators_active']:,.0f}")
    c[3].metric("Польз. TPS", "—" if rpc.get("tps_user") is None else f"{rpc['tps_user']:,.0f}")
    c[4].metric("Инфляция", "—" if rpc.get("inflation_rate") is None else f"{rpc['inflation_rate']:.2%}")
    if on.get("message"):
        st.error(on["message"])
    for dv in on.get("divergences", []):
        st.warning(dv)
    wide = res["onchain_wide"]
    prices = res["prices"]
    avail = [m for m in ["tvl", "fees", "revenue", "dex_volume", "stablecoins"]
             if m in wide.columns and wide[m].notna().any()]
    if avail:
        metric = st.selectbox("Показатель на фоне цены", avail, format_func=lambda m: METRIC_INFO[m][0])
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(x=wide.index, y=wide[metric], name=METRIC_INFO[metric][0],
                                 line=dict(color=ORANGE)), secondary_y=False)
        if "close" in prices:
            fig.add_trace(go.Scatter(x=prices.index, y=prices["close"], name="Цена SOL",
                                     line=dict(color=BLUE, width=1)), secondary_y=True)
        fig.update_yaxes(title_text=METRIC_INFO[metric][0], secondary_y=False)
        fig.update_yaxes(title_text="Цена, USD", secondary_y=True)
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h"))
        st.plotly_chart(fig)
    if on.get("metrics"):
        st.dataframe(pd.DataFrame([{
            "Показатель": m["name"], "Источник": m["source"], "Последнее значение": f"{m['last']:,.4g}",
            "Изменение": f"{m['change']:+.1%}", "Сигнал": f"{m['signal']:+.2f}", "Динамика": m["trend"],
            "Корреляция с ценой": "—" if m["corr_with_price"] is None else f"{m['corr_with_price']:+.2f}",
            "Что означает": m["meaning"]} for m in on["metrics"]]), hide_index=True)
        with st.expander("Как получены выводы"):
            for m in on["metrics"]:
                st.markdown(f"- {m['explanation']}")
    if on.get("snapshots"):
        st.caption("Снимки Solana RPC копятся при каждой загрузке; показатель входит в оценку, когда "
                   f"история охватывает ≥ {config.ONCHAIN_PARAMS['snapshot_min_days']} дней: "
                   + ", ".join(f"{s['name']} — {s['points']} снимк., {s['span_days']} дн." for s in on["snapshots"]))
    if on.get("missing"):
        st.caption("Нет данных: " + ", ".join(on["missing"]))

# ================================================================ 5. Анализ настроений
with tabs[4]:
    sa = res["sa"]
    cnt = sa.get("counts", {})
    c = st.columns(5)
    c[0].metric("Оценка модуля", fmt_score(sa.get("score")))
    c[1].metric("Исследовано публикаций", cnt.get("used", 0), f"собрано {cnt.get('collected', 0)}")
    used = max(1, cnt.get("used", 0))
    c[2].metric("Положительные", f"{cnt.get('positive', 0) / used:.0%}")
    c[3].metric("Нейтральные", f"{cnt.get('neutral', 0) / used:.0%}")
    c[4].metric("Отрицательные", f"{cnt.get('negative', 0) / used:.0%}")
    if sa.get("message"):
        (st.error if sa.get("score") is None else st.warning)(sa["message"])
    if cnt:
        st.caption(f"Отсеяно: не о Solana — {cnt['collected'] - cnt['relevant']}, реклама — {cnt['ads']}, "
                   f"дубли — {cnt['duplicates']}. Помечено для ручной проверки (сарказм, неоднозначность) — "
                   f"{cnt['flagged_manual']}.")
    fg = sa.get("fear_greed")
    if fg:
        st.info(f"Глобальный индекс страха и жадности: **{fg['value']:.0f} ({fg['label']})** на {fg['date']}. "
                "Это настроение всего криптовалютного рынка, а не Solana, поэтому в оценку модуля он не входит.")
    daily = sa.get("daily")
    if daily is not None and len(daily):
        fig = go.Figure()
        fig.add_trace(go.Bar(x=daily["day"], y=daily["index"], name="Индекс за день",
                             marker_color=[GREEN if v > 0 else RED if v < 0 else GREY for v in daily["index"]]))
        fig.add_trace(go.Scatter(x=daily["day"], y=daily["index_7d"], name="Среднее за 7 дней",
                                 line=dict(color=BLUE)))
        fig.update_layout(height=320, title="Динамика настроений (−100…+100)", margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig)
    if sa.get("top_events"):
        st.markdown("#### Наиболее значимые информационные события")
        for ev in sa["top_events"]:
            st.markdown(f"- {ev['published_at'][:10]} · **{ev['title']}** ({ev['source']}) — "
                        f"{LABEL_RU.get(ev['final_label'], ev['final_label'])}, тон {ev['compound']:+.2f}")
        if sa.get("score_without_top3") is not None and sa.get("score") is not None:
            st.caption(f"Влияние крупных новостей: индекс {sa['score']:+.0f}, без трёх самых громких "
                       f"публикаций {sa['score_without_top3']:+.0f}.")
    acc = sa.get("accuracy")
    if acc:
        st.success(f"Ручная проверка: размечено {acc['checked']} публикаций ({acc['share']:.0%} учтённых), "
                   f"совпадение с автоматической классификацией {acc['accuracy']:.0%}.")
    table = sa.get("table")
    if table is not None and len(table):
        st.markdown("#### Публикации и ручная проверка классификации")
        st.caption("В колонке «Ручная оценка» выберите правильную тональность и нажмите «Сохранить». "
                   "Методичка требует проверить вручную не менее 20 % публикаций.")
        view = table[["id", "published_at", "source", "title", "hits", "compound", "auto_label", "status",
                      "manual_label"]].copy()
        view["published_at"] = view["published_at"].str[:10]
        edited = st.data_editor(
            view, hide_index=True, key="manual_editor",
            disabled=["id", "published_at", "source", "title", "hits", "compound", "auto_label", "status"],
            column_config={
                "id": None,
                "published_at": "Дата", "source": "Источник", "title": "Заголовок",
                "hits": "Найденные слова (вес)", "compound": st.column_config.NumberColumn("Тон", format="%.2f"),
                "auto_label": "Автооценка", "status": "Статус",
                "manual_label": st.column_config.SelectboxColumn(
                    "Ручная оценка", options=["positive", "neutral", "negative"]),
            })
        if st.button("Сохранить ручную разметку"):
            changed = edited[edited["manual_label"].fillna("") != view["manual_label"].fillna("")]
            for row in changed.itertuples():
                store.set_manual_label(row.id, row.manual_label if isinstance(row.manual_label, str) else None)
            st.success(f"Сохранено: {len(changed)}. Нажмите «② Пересчитать», чтобы учесть разметку.")

# ================================================================ 6. Комплексный анализ
with tabs[5]:
    c = st.columns(3)
    c[0].metric("Интегральная оценка S", report.overall_score_text(res))
    c[1].metric("Confidence Score", f"{res['confidence']:.0f}%")
    c[2].metric("Расчёт №", res.get("run_id", "—"))
    box = {"ok": st.success, "preliminary": st.warning, "insufficient": st.error}[res["verdict_code"]]
    box(f"**{res['verdict']}**")
    names = {"TA": "Технический", "FA": "Фундаментальный", "ON": "Ончейн", "SA": "Настроения"}
    sc = res["scores"]
    fig = go.Figure(go.Bar(
        x=[names[k] for k in sc], y=[v if v is not None else 0 for v in sc.values()],
        marker_color=[GREY if v is None else GREEN if v > 0 else RED for v in sc.values()],
        text=[fmt_score(v) for v in sc.values()], textposition="outside"))
    fig.update_layout(height=320, yaxis=dict(range=[-110, 110], title="Оценка модуля"),
                      title="Оценки модулей (−100…+100)", margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig)
    st.dataframe(pd.DataFrame([{
        "Модуль": names[k], "Оценка": fmt_score(sc[k]),
        "Базовый вес": config.WEIGHTS[k],
        "Применённый вес": round(res["used_weights"].get(k, 0), 3),
        "Вклад в S": "—" if k not in res["contributions"] else f"{res['contributions'][k]:+.1f}"}
        for k in sc]), hide_index=True)
    st.latex(r"S = 0{,}30 \cdot TA + 0{,}25 \cdot FA + 0{,}25 \cdot ON + 0{,}20 \cdot SA")
    st.caption("Если модуль не рассчитан, его вес распределяется пропорционально между остальными.")
    st.markdown("#### Confidence Score")
    comp_names = {"completeness": "Полнота данных", "freshness": "Актуальность", "reliability": "Надёжность источников",
                  "gaps": "Отсутствие пропусков", "period_alignment": "Согласованность периодов"}
    st.dataframe(pd.DataFrame([{"Компонент": comp_names[k], "Вес": config.CONFIDENCE_WEIGHTS[k],
                                "Значение (0…1)": v}
                               for k, v in res["confidence_components"].items()]), hide_index=True)
    st.markdown("#### Противоречия между модулями")
    if res["contradictions"]:
        for cc in res["contradictions"]:
            st.warning(f"**{cc['modules']}.** {cc['text']} {cc['why']}")
    else:
        st.write("Существенных противоречий (разные знаки при |оценке| ≥ 20) не выявлено.")
    st.markdown("#### Выявленные риски")
    if res["risks"]:
        for r in res["risks"]:
            st.markdown(f"- {r}")
    else:
        st.write("Существенных рисков по правилам системы не выявлено.")
    st.markdown("#### Аналитическое заключение")
    st.write(res["conclusion"])
    c1, c2 = st.columns(2)
    c1.download_button("Скачать отчёт (HTML)", report.html_report(res),
                       file_name=f"solsense_report_{res['period_end']}.html", mime="text/html")
    c2.download_button("Скачать исходные и обработанные данные (ZIP)", report.csv_bundle(res, store),
                       file_name=f"solsense_data_{res['period_end']}.zip", mime="application/zip")

# ================================================================ 7. История
with tabs[6]:
    runs = store.load_runs(asset)
    if runs.empty:
        st.info("История пуста.")
    else:
        st.dataframe(runs.rename(columns={"id": "№", "created_at": "Время расчёта", "period_start": "С",
                                          "period_end": "По", "mode": "Режим", "ta": "TA", "fa": "FA",
                                          "on": "ON", "sa": "SA", "s": "S", "confidence": "Confidence",
                                          "verdict": "Вывод", "asset": "Актив"}), hide_index=True)
        fig = go.Figure(go.Scatter(x=runs["created_at"], y=runs["s"], mode="lines+markers", name="S"))
        fig.update_layout(height=280, title="Интегральная оценка в истории расчётов",
                          margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig)
        rid = st.selectbox("Открыть расчёт", runs["id"].tolist())
        old = store.load_run(int(rid))
        if old:
            st.write(f"Период {old['period_start']} — {old['period_end']}, S = "
                     f"{'—' if old['S'] is None else round(old['S'], 1)}, Confidence {old['confidence']}%")
            st.text(old.get("conclusion", ""))

# ================================================================ 8. Исходные данные
with tabs[7]:
    st.caption("Данные из базы за выбранный период — как они получены из источников.")
    choice = st.selectbox("Таблица", ["Цены SOL", "Цены BTC", "Ончейн-ряды (DefiLlama)",
                                      "Снимки Solana RPC", "Публикации", "Fear & Greed",
                                      "Рыночные данные CoinGecko", "Журнал загрузок"])
    s, e = res["period_start"], res["period_end"]
    if choice == "Цены SOL":
        st.dataframe(store.load_prices(asset, s, e), hide_index=True)
    elif choice == "Цены BTC":
        st.dataframe(store.load_prices(config.BENCHMARK_ASSET, s, e), hide_index=True)
    elif choice == "Ончейн-ряды (DefiLlama)":
        st.dataframe(store.load_onchain_series(asset, s, e), hide_index=True)
    elif choice == "Снимки Solana RPC":
        st.dataframe(store.load_onchain_snapshots(asset, e), hide_index=True)
    elif choice == "Публикации":
        st.dataframe(store.load_news(asset, s, e), hide_index=True)
    elif choice == "Fear & Greed":
        st.dataframe(store.load_fear_greed(s, e), hide_index=True)
    elif choice == "Рыночные данные CoinGecko":
        st.json(res.get("market") or {})
    else:
        st.dataframe(store.load_fetch_log(100), hide_index=True)
    st.markdown("#### Контроль качества данных")
    st.dataframe(pd.DataFrame(res["quality"]), hide_index=True)
