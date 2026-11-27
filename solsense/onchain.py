"""Модуль ончейн-анализа.

Дневные ряды DefiLlama (TVL, комиссии, доходы, объём DEX, стейблкоины)
и снимки Solana RPC (доля стейкинга, валидаторы, TPS). Для каждого
показателя: динамика (последние 30 дней к предыдущим 30), сигнал
−1…+1, корреляция дневных изменений с ценой SOL и проверка расхождения
«цена растёт — активность падает».
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config

METRIC_INFO = {
    "tvl": ("Total Value Locked", "Средства, заблокированные в протоколах сети (USD)", 1),
    "fees": ("Комиссии сети", "Комиссии, уплаченные пользователями за транзакции (USD/день)", 1),
    "revenue": ("Доход сети", "Часть комиссий, сжигаемая или удерживаемая протоколом (USD/день)", 1),
    "dex_volume": ("Объём DEX", "Объём торгов на децентрализованных биржах сети (USD/день)", 1),
    "stablecoins": ("Стейблкоины в сети", "Капитализация стейблкоинов в сети (USD)", 1),
    "staking_ratio": ("Доля стейкинга", "Доля SOL, заблокированная в стейкинге", 1),
    "validators_active": ("Активные валидаторы", "Число валидаторов с активным стейком", 1),
    "tps_user": ("Пользовательские TPS", "Транзакции в секунду без служебных голосований", 1),
}
SCORED_SNAPSHOT_METRICS = ["staking_ratio", "validators_active", "tps_user"]


def _window_change(s: pd.Series, w: int) -> float | None:
    s = s.dropna()
    if len(s) < 2 * w * 0.8:  # нужно ≥80 % данных в обоих окнах
        return None
    recent, before = s.iloc[-w:], s.iloc[-2 * w:-w]
    if before.mean() == 0 or len(before) < w * 0.8:
        return None
    return float(recent.mean() / before.mean() - 1)


def analyze(series: pd.DataFrame, snapshots: pd.DataFrame, price: pd.Series,
            p: dict | None = None) -> dict:
    """series: широкая таблица date × metric; snapshots: длинная (metric, date, value);
    price: цена закрытия SOL по датам."""
    p = p or config.ONCHAIN_PARAMS
    w = p["window_days"]
    metrics, missing = [], []

    def evaluate(key, s, source):
        name, meaning, direction = METRIC_INFO[key]
        change = _window_change(s, w)
        corr = None
        joined = pd.concat([s.rename("m"), price.rename("p")], axis=1).dropna()
        if len(joined) >= 20:
            corr = float(joined["m"].pct_change().corr(joined["p"].pct_change()))
            if np.isnan(corr):
                corr = None
        if change is None:
            missing.append(name)
            return
        sig = float(np.clip(change / p["change_norm"], -1, 1)) * direction
        price_ch = _window_change(price, w)
        divergence = None
        if price_ch is not None and abs(change) > 0.05 and abs(price_ch) > 0.05 \
                and np.sign(change) != np.sign(price_ch):
            divergence = (f"Расхождение: цена {'растёт' if price_ch > 0 else 'падает'} ({price_ch:+.0%}), "
                          f"а {name.lower()} {'растёт' if change > 0 else 'снижается'} ({change:+.0%})")
        trend = "рост" if change > 0.05 else "снижение" if change < -0.05 else "стабильно"
        metrics.append({
            "key": key, "name": name, "meaning": meaning, "source": source,
            "last": float(s.dropna().iloc[-1]), "change": change, "signal": sig, "trend": trend,
            "corr_with_price": corr, "divergence": divergence,
            "explanation": (f"{name}: среднее за последние {w} дн. к предыдущим {w} дн. {change:+.1%} "
                            f"({trend}). Сигнал = изменение / {p['change_norm']:.0%}, ограничен ±1 → {sig:+.2f}."
                            + (f" Корреляция дневных изменений с ценой: {corr:+.2f}." if corr is not None else "")),
        })

    for key in ["tvl", "fees", "revenue", "dex_volume", "stablecoins"]:
        if series is not None and key in series.columns:
            evaluate(key, series[key], "DefiLlama")
        else:
            missing.append(METRIC_INFO[key][0])

    snap_info = []
    if snapshots is not None and not snapshots.empty:
        for key in SCORED_SNAPSHOT_METRICS:
            s = snapshots[snapshots["metric"] == key].set_index("date")["value"].sort_index()
            if s.empty:
                continue
            span = (pd.Timestamp(s.index.max()) - pd.Timestamp(s.index.min())).days
            snap_info.append({"key": key, "name": METRIC_INFO[key][0], "last": float(s.iloc[-1]),
                              "points": len(s), "span_days": span})
            if span >= p["snapshot_min_days"] and len(s) >= 2:
                ch = float(s.iloc[-1] / s.iloc[0] - 1) if s.iloc[0] else 0.0
                sig = float(np.clip(ch / p["change_norm"], -1, 1))
                metrics.append({"key": key, "name": METRIC_INFO[key][0], "meaning": METRIC_INFO[key][1],
                                "source": "Solana RPC", "last": float(s.iloc[-1]), "change": ch,
                                "signal": sig, "trend": "рост" if ch > 0.05 else "снижение" if ch < -0.05 else "стабильно",
                                "corr_with_price": None, "divergence": None,
                                "explanation": f"{METRIC_INFO[key][0]}: изменение за {span} дн. накопленных "
                                               f"снимков {ch:+.1%} → сигнал {sig:+.2f}."})

    divergences = [m["divergence"] for m in metrics if m["divergence"]]
    if len(metrics) < p["min_metrics"]:
        return {"score": None, "status": "insufficient", "metrics": metrics, "snapshots": snap_info,
                "missing": missing, "divergences": divergences,
                "message": f"Недостаточно ончейн-данных: доступно {len(metrics)} показателей, "
                           f"нужно ≥ {p['min_metrics']}. Расчёт модуля не выполняется."}
    score = float(np.mean([m["signal"] for m in metrics]) * 100)
    return {"score": score, "status": "ok", "metrics": metrics, "snapshots": snap_info,
            "missing": missing, "divergences": divergences, "message": ""}
