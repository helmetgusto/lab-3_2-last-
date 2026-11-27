"""Формирование отчёта (HTML) и выгрузка данных (CSV)."""
from __future__ import annotations

import html
import io
import zipfile

import pandas as pd


def _fmt(v, digits=1):
    return "—" if v is None else f"{v:+.{digits}f}"


def overall_score_text(res: dict) -> str:
    """Представление S по уже рассчитанному статусу, без изменения расчёта."""
    if res["verdict_code"] == "insufficient":
        return "Недостаточно данных для комплексной оценки"
    return _fmt(res["S"])


def html_report(res: dict) -> str:
    sc = res["scores"]
    rows = "".join(
        f"<tr><td>{n}</td><td>{_fmt(sc[k])}</td><td>{res['used_weights'].get(k, 0):.2f}</td></tr>"
        for k, n in [("TA", "Технический анализ"), ("FA", "Фундаментальный анализ"),
                     ("ON", "Ончейн-анализ"), ("SA", "Анализ настроений")])
    ta_rows = "".join(f"<tr><td>{s['name']}</td><td>{s['signal']:+d}</td>"
                      f"<td>{html.escape(s['explanation'])}</td></tr>"
                      for s in res["ta"].get("signals", []))
    def fa_score(c):
        return "нет данных" if c["score"] is None else f"{c['score']:+d}"
    fa_rows = "".join(f"<tr><td>{c['name']}</td><td>{fa_score(c)}</td>"
                      f"<td>{html.escape(c['explanation'])}</td></tr>"
                      for c in res["fa"].get("criteria", []))
    on_rows = "".join(f"<tr><td>{m['name']}</td><td>{m['change']:+.1%}</td><td>{m['signal']:+.2f}</td>"
                      f"<td>{html.escape(m['explanation'])}</td></tr>"
                      for m in res["on"].get("metrics", []))
    contr = "".join(f"<li><b>{c['modules']}</b>: {html.escape(c['text'])} {html.escape(c['why'])}</li>"
                    for c in res["contradictions"]) or "<li>Не выявлено</li>"
    warns = "".join(f"<li>{html.escape(w)}</li>" for w in res["warnings"]) or "<li>Нет</li>"
    concl = "".join(f"<p>{html.escape(p)}</p>" for p in res["conclusion"].split("\n\n"))
    score_summary = overall_score_text(res)
    if res["verdict_code"] != "insufficient":
        score_summary = "S = " + score_summary
    return f"""<!DOCTYPE html><html lang="ru"><head><meta charset="utf-8">
<title>SolSense — отчёт {res['asset']} {res['period_start']}…{res['period_end']}</title>
<style>body{{font-family:-apple-system,Segoe UI,Arial,sans-serif;max-width:960px;margin:32px auto;
color:#1d1d1f;line-height:1.5}}table{{border-collapse:collapse;width:100%;margin:12px 0}}
td,th{{border:1px solid #ddd;padding:6px 8px;text-align:left;vertical-align:top;font-size:14px}}
th{{background:#f4f4f6}}h1{{margin-bottom:0}}.big{{font-size:28px;font-weight:600}}</style></head><body>
<h1>SolSense — аналитическое заключение</h1>
<p>{res['asset']} · период {res['period_start']} — {res['period_end']} · расчёт {res['created_at']}
{f"· № {res['run_id']}" if res.get('run_id') else ''}</p>
<p class="big">{html.escape(score_summary)} · достоверность {res['confidence']:.0f}%</p><p><b>{html.escape(res['verdict'])}</b></p>
<h2>Оценки модулей</h2><table><tr><th>Модуль</th><th>Оценка (−100…+100)</th><th>Вес</th></tr>{rows}</table>
<h2>Заключение</h2>{concl}
<h2>Противоречия между модулями</h2><ul>{contr}</ul>
<h2>Технический анализ</h2><table><tr><th>Индикатор</th><th>Сигнал</th><th>Объяснение</th></tr>{ta_rows}</table>
<h2>Фундаментальный анализ</h2><table><tr><th>Направление</th><th>Балл</th><th>Обоснование</th></tr>{fa_rows}</table>
<h2>Ончейн-анализ</h2><table><tr><th>Показатель</th><th>Изменение</th><th>Сигнал</th><th>Объяснение</th></tr>{on_rows}</table>
<h2>Предупреждения о данных</h2><ul>{warns}</ul>
<p style="color:#666;font-size:13px">Отчёт сформирован автоматически. Не является инвестиционной рекомендацией.</p>
</body></html>"""


def csv_bundle(res: dict, store) -> bytes:
    """ZIP с исходными и обработанными данными за период."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        def put(name, df):
            if df is not None and len(df):
                z.writestr(name, df.to_csv(index=isinstance(df.index, pd.Index) and df.index.name is not None))
        s, e = res["period_start"], res["period_end"]
        put("raw_prices_SOL.csv", store.load_prices(res["asset"], s, e))
        put("raw_prices_BTC.csv", store.load_prices("BTC", s, e))
        put("raw_onchain_series.csv", store.load_onchain_series(res["asset"], s, e))
        put("raw_onchain_snapshots.csv", store.load_onchain_snapshots(res["asset"], e))
        put("raw_news.csv", store.load_news(res["asset"], s, e))
        put("raw_fear_greed.csv", store.load_fear_greed(s, e))
        if res["ta"].get("data") is not None:
            put("processed_indicators.csv", res["ta"]["data"])
        if res["sa"].get("table") is not None and len(res["sa"]["table"]):
            put("processed_sentiment.csv", res["sa"]["table"].drop(columns=["text"], errors="ignore"))
        put("processed_onchain_metrics.csv", pd.DataFrame(res["on"].get("metrics", [])))
        put("processed_fundamental_criteria.csv", pd.DataFrame(res["fa"].get("criteria", [])))
        z.writestr("report.html", html_report(res))
    return buf.getvalue()
