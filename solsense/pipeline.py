"""Оркестратор: загрузка данных и полный цикл анализа.

fetch_all()    — получает данные из всех источников и сохраняет в БД;
run_analysis() — считает все модули ТОЛЬКО по данным из БД за выбранный
                 период. Поэтому повторный расчёт за тот же период на тех же
                 данных даёт тот же результат (воспроизводимость).
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import config
from . import fa, onchain, scoring, sentiment, ta
from .quality import check_daily_series, freshness_score
from .sources import market, news as news_src, onchain as onchain_src
from .storage import Storage, now_iso


# ============================================================ загрузка
def fetch_all(store: Storage, asset: str = config.MAIN_ASSET, *,
              start: str | None = None, end: str | None = None) -> list[dict]:
    cfg = config.ASSETS[asset]
    status = []

    def record(label, res, saved="", skipped=False):
        store.log_fetch(res.source, res.ok, res.error or saved)
        status.append({"источник": label, "ok": res.ok,
                       "сообщение": saved if res.ok else res.error,
                       "предупреждение": res.error if res.ok and res.error else "",
                       "пропущен": skipped})

    for sym in (asset, config.BENCHMARK_ASSET):
        c = config.ASSETS[sym]
        res = market.fetch_binance_klines(c["binance_symbol"])
        if not res.ok:  # резерв
            record(f"Binance {c['binance_symbol']}", res)
            res = market.fetch_coingecko_history(c["coingecko_id"])
        if res.ok:
            n = store.save_prices(sym, res.data, res.source, res.fetched_at)
            record(f"Цены {sym} ({res.source})", res, f"сохранено {n} дней")
        else:
            record(f"Цены {sym} (резерв CoinGecko)", res)

    res = market.fetch_coingecko_fundamentals(cfg["coingecko_id"])
    if res.ok:
        store.save_fundamentals(asset, res.data, res.source, res.fetched_at)
    record("CoinGecko: Market Cap, FDV, предложение", res, "получено")

    res = onchain_src.fetch_defillama(cfg["defillama_chain"], cfg["defillama_protocol"])
    if res.ok:
        n = store.save_onchain_series(asset, res.data, res.source, res.fetched_at)
        record("DefiLlama: TVL, комиссии, DEX, стейблкоины", res, f"сохранено {n} точек")
    else:
        record("DefiLlama: TVL, комиссии, DEX, стейблкоины", res)

    res = onchain_src.fetch_solana_rpc(cfg["rpc_url"])
    if res.ok:
        store.save_onchain_snapshot(asset, res.data, res.source, res.fetched_at)
    record("Solana RPC: стейкинг, валидаторы, инфляция, TPS", res, "снимок сохранён")

    res = news_src.fetch_cryptopanic(cfg["cryptopanic_code"])
    if not config.CRYPTOPANIC_API_KEY:
        record("CryptoPanic: новости", res,
               "пропущен: необязательный источник, ключ CRYPTOPANIC_API_KEY не задан", skipped=True)
    elif res.ok:
        n = store.save_news(asset, res.data, res.fetched_at)
        record("CryptoPanic: новости", res, f"получено {len(res.data)}, новых {n}")
    else:
        record("CryptoPanic: новости", res)

    res = news_src.fetch_rss(config.RSS_FEEDS, start=start, end=end,
                             keywords=cfg.get("news_keywords"))
    if res.ok:
        n = store.save_news(asset, res.data, res.fetched_at)
        record("RSS криптоСМИ", res, f"получено {len(res.data)}, новых {n}")
    else:
        record("RSS криптоСМИ", res)

    res = news_src.fetch_fear_greed()
    if res.ok:
        store.save_fear_greed(res.data)
    record("Fear & Greed Index", res, "получено")
    return status


# ============================================================ анализ
def _snapshot_at(snaps: pd.DataFrame, end: str) -> dict:
    if snaps.empty:
        return {}
    last = snaps.sort_values("date").groupby("metric").tail(1)
    out = dict(zip(last["metric"], last["value"]))
    out["_date"] = last["date"].max()
    return out


def run_analysis(store: Storage, start: str, end: str, asset: str = config.MAIN_ASSET,
                 mode: str = "live", now: datetime | None = None, save: bool = True) -> dict:
    cfg = config.ASSETS[asset]
    real_now = now or datetime.now(timezone.utc)
    # для расчёта за прошлый период «сейчас» = конец периода
    ref_now = min(real_now, (pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)).to_pydatetime())
    warmup_start = (pd.Timestamp(start) - pd.Timedelta(days=120)).strftime("%Y-%m-%d")
    reports, warnings, sources_used = [], [], set()

    # ---------- цены (с запасом 120 дней для «прогрева» индикаторов)
    raw = store.load_prices(asset, warmup_start, end)
    prices, rep_p = check_daily_series(raw, f"Цены {asset}", "close", warmup_start, end, now=ref_now)
    period_mask = prices.index >= start
    rep_p_period = copy.copy(rep_p)
    rep_p_period.expected_days = int(period_mask.sum())
    rep_p_period.missing_days = [d for d in rep_p.missing_days if d >= start]
    reports.append(rep_p_period)
    warnings += rep_p.warnings
    if not raw.empty:
        sources_used.update(raw["source"].unique())

    bench_raw = store.load_prices(config.BENCHMARK_ASSET, start, end)
    bench, rep_b = check_daily_series(bench_raw, f"Цены {config.BENCHMARK_ASSET}", "close", start, end,
                                      now=ref_now)

    # ---------- технический анализ
    ta_res = ta.analyze(prices[["open", "high", "low", "close", "volume"]]) \
        if "close" in prices.columns else {"score": None, "status": "insufficient",
                                           "message": "Нет ценовых данных", "signals": []}
    if ta_res.get("data") is not None:
        ta_res["data"] = ta_res["data"].loc[ta_res["data"].index >= start]

    # ---------- ончейн-ряды
    oc_raw = store.load_onchain_series(asset, warmup_start, end)
    wide = pd.DataFrame(index=pd.date_range(warmup_start, end, freq="D").strftime("%Y-%m-%d"))
    for metric, grp in (oc_raw.groupby("metric") if not oc_raw.empty else []):
        clean, rep = check_daily_series(grp[["date", "value"]], f"Ончейн: {metric}", "value",
                                        warmup_start, end, now=ref_now)
        wide[metric] = clean["value"]
        rep.expected_days = int((clean.index >= start).sum())
        rep.missing_days = [d for d in rep.missing_days if d >= start]
        reports.append(rep)
        warnings += rep.warnings
        sources_used.add("defillama")
    snaps = store.load_onchain_snapshots(asset, end)
    if not snaps.empty:
        sources_used.add("solana_rpc")
    price_series = prices["close"] if "close" in prices.columns else pd.Series(dtype=float)
    on_period = wide.loc[wide.index >= (pd.Timestamp(start) - pd.Timedelta(days=60)).strftime("%Y-%m-%d")]
    on_res = onchain.analyze(on_period, snaps, price_series)

    # ---------- фундаментальный анализ
    mkt = store.load_latest_fundamentals(asset, end)
    if mkt:
        sources_used.add("coingecko")
        age = (ref_now - datetime.fromisoformat(mkt["_fetched_at"])).total_seconds() / 3600
        if age > config.STALE_HOURS:
            warnings.append(f"Рыночные показатели CoinGecko устарели ({mkt['_fetched_at'][:16]})")
    rpc = _snapshot_at(snaps, end)
    facts = fa.load_facts(asset)
    if facts:
        sources_used.add("config")
    fa_res = fa.analyze(mkt, rpc, wide, facts, end)
    if fa_res["stale_facts"]:
        warnings.append("Устаревшие факты в fundamentals.json (старше 90 дней): "
                        + ", ".join(fa_res["stale_facts"]))

    # ---------- настроения
    news_df = store.load_news(asset, start, end)
    news_df = news_src.filter_relevant_news(news_df, cfg.get("news_keywords", []))
    if not news_df.empty:
        sources_used.update(news_df["fetched_from"].unique())
    fg = store.load_fear_greed(start, end)
    sa_res = sentiment.analyze(news_df, cfg.get("news_keywords", []), fg)

    # ---------- комплексная оценка
    scores = {"TA": ta_res.get("score"), "FA": fa_res.get("score"),
              "ON": on_res.get("score"), "SA": sa_res.get("score")}
    comb = scoring.combine(scores)

    sa_used = sa_res.get("counts", {}).get("used", 0)
    completeness = np.mean([
        1.0 if scores["TA"] is not None else 0.0,
        fa_res.get("evaluated", 0) / 8,
        min(1.0, len(on_res.get("metrics", [])) / 8),
        min(1.0, sa_used / config.SENTIMENT_PARAMS["min_posts"]),
    ])
    gap_reports = [r for r in reports if r.expected_days]
    gaps = 1 - np.mean([r.gap_share for r in gap_reports]) if gap_reports else 0.0
    reliability = np.mean([config.SOURCE_RELIABILITY.get(s, 0.5) for s in sources_used]) \
        if sources_used else 0.0

    def covers(first: str | None, last: str | None) -> float:
        if not first or not last:
            return 0.0
        ok_end = pd.Timestamp(last) >= pd.Timestamp(end) - pd.Timedelta(days=3)
        ok_start = pd.Timestamp(first) <= pd.Timestamp(start) + pd.Timedelta(days=7)
        return 1.0 if ok_end and ok_start else 0.5 if ok_end or ok_start else 0.0
    align = [covers(raw["date"].min() if not raw.empty else None, rep_p.last_date)]
    align.append(covers(oc_raw["date"].min() if not oc_raw.empty else None,
                        oc_raw["date"].max() if not oc_raw.empty else None))
    nd = news_df["published_at"].str[:10] if not news_df.empty else pd.Series(dtype=str)
    align.append(covers(nd.min() if len(nd) else None, nd.max() if len(nd) else None))
    conf = scoring.confidence({
        "completeness": completeness, "freshness": freshness_score(reports),
        "reliability": reliability, "gaps": gaps, "period_alignment": float(np.mean(align)),
    })
    code, verdict_text = scoring.verdict(comb["S"], conf["value"], scores)

    risks = []
    if ta_res.get("signals"):
        r = next(s for s in ta_res["signals"] if s["name"] == "RSI")["value"]
        if r >= config.TA_PARAMS["rsi_overbought"]:
            risks.append("RSI в зоне перекупленности — риск коррекции")
    risks += [f"Фундаментальный риск: {c['name'].lower()} — {c['explanation']}"
              for c in fa_res.get("criteria", []) if c["score"] is not None and c["score"] < 0]
    risks += on_res.get("divergences", [])
    if sa_res.get("score_without_top3") is not None and sa_res.get("score") is not None \
            and abs(sa_res["score"] - sa_res["score_without_top3"]) > 20:
        risks.append("Индекс настроений сильно зависит от 3 крупнейших новостей "
                     f"({sa_res['score']:+.0f} → {sa_res['score_without_top3']:+.0f} без них)")

    # сравнение с BTC
    bench_cmp = None
    if "close" in bench.columns and "close" in prices.columns:
        a = prices.loc[prices.index >= start, "close"].dropna()
        b = bench["close"].dropna()
        j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
        if len(j) > 10:
            bench_cmp = {"sol_return": float(j["a"].iloc[-1] / j["a"].iloc[0] - 1),
                         "btc_return": float(j["b"].iloc[-1] / j["b"].iloc[0] - 1),
                         "corr": float(j["a"].pct_change().corr(j["b"].pct_change())),
                         "series": (j / j.iloc[0] * 100)}

    result = {
        "created_at": now_iso(), "asset": asset, "period_start": start, "period_end": end,
        "mode": mode, "scores": scores, "S": comb["S"], "used_weights": comb["used_weights"],
        "contributions": comb["contributions"], "confidence": conf["value"],
        "confidence_components": conf["components"], "verdict_code": code, "verdict": verdict_text,
        "contradictions": scoring.find_contradictions(scores), "risks": risks,
        "warnings": warnings, "quality": [r.to_dict() for r in reports],
        "params": {"TA": config.TA_PARAMS, "ON": config.ONCHAIN_PARAMS,
                   "SA": config.SENTIMENT_PARAMS, "weights": config.WEIGHTS,
                   "confidence_weights": config.CONFIDENCE_WEIGHTS},
        "ta": ta_res, "fa": fa_res, "on": on_res, "sa": sa_res, "market": mkt, "rpc": rpc,
        "benchmark": bench_cmp, "prices": prices.loc[prices.index >= start],
        "onchain_wide": wide.loc[wide.index >= start],
    }
    result["conclusion"] = scoring.conclusion(asset, result)
    if save:
        result["run_id"] = store.save_run(_serializable(result))
    return result


def _serializable(res: dict) -> dict:
    """Для истории сохраняем результаты без больших таблиц."""
    out = {k: v for k, v in res.items() if k not in ("prices", "onchain_wide")}
    out["ta"] = {k: v for k, v in res["ta"].items() if k != "data"}
    out["sa"] = {k: v for k, v in res["sa"].items() if k not in ("table", "daily")}
    if res.get("benchmark"):
        out["benchmark"] = {k: v for k, v in res["benchmark"].items() if k != "series"}
    return out
