"""Модуль фундаментального анализа.

8 направлений оцениваются по шкале −2…+2 по явным правилам. Каждое
правило связывает характеристику проекта с экономическим последствием
для токена. Направление без данных получает статус «нет данных» и не
участвует в среднем; если оценено меньше 5 из 8 — модуль не оценивается.
"""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pandas as pd

import config

MIN_CRITERIA = 5
FACT_MAX_AGE_DAYS = 90


def load_facts(asset: str) -> dict:
    path = config.DATA_DIR / "fundamentals.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get(asset, {})


def _fact_fresh(fact: dict, ref_date: str) -> bool:
    try:
        age = (pd.Timestamp(ref_date) - pd.Timestamp(fact["date"])).days
        return age <= FACT_MAX_AGE_DAYS
    except (KeyError, ValueError):
        return False


def _crit(name, score, explanation, effect, data=None, source=""):
    return {"name": name, "score": score, "explanation": explanation,
            "effect": effect, "data": data, "source": source}


def _pct_change(series: pd.Series, days: int) -> float | None:
    s = series.dropna()
    if len(s) < days + 1:
        return None
    base = s.iloc[-1 - days]
    return float(s.iloc[-1] / base - 1) if base else None


def analyze(market: dict | None, rpc: dict | None, onchain: pd.DataFrame | None,
            facts: dict, ref_date: str) -> dict:
    market, rpc = market or {}, rpc or {}
    crit = []
    stale_facts = [k for k, f in facts.items() if isinstance(f, dict) and not _fact_fresh(f, ref_date)]

    def series(metric):
        if onchain is None or onchain.empty or metric not in onchain.columns:
            return pd.Series(dtype=float)
        return onchain[metric]

    # 1. Экономическая модель (экспертный факт с источником)
    f = facts.get("token_utility")
    if f and _fact_fresh(f, ref_date):
        crit.append(_crit("Экономическая модель", int(f["score"]), f"{f['value']}. {f['reason']}",
                          "Спрос на токен растёт вместе с использованием сети", source=f["source"]))
    else:
        crit.append(_crit("Экономическая модель", None, "Нет актуального описания модели токена",
                          "", source="data/fundamentals.json"))

    # 2. Токеномика: доля уже обращающихся токенов и наличие лимита
    circ, total = market.get("circulating_supply") or rpc.get("circulating_supply"), \
        market.get("total_supply") or rpc.get("total_supply")
    if circ and total:
        ratio = circ / total
        sc = 1 if ratio >= 0.85 else 0 if ratio >= 0.70 else -1
        no_cap = market.get("max_supply") is None
        if no_cap:
            sc -= 1
        crit.append(_crit("Токеномика", max(-2, min(2, sc)),
            f"В обращении {circ/1e6:,.0f} млн из {total/1e6:,.0f} млн ({ratio:.0%}). "
            f"Правило: ≥85 % → +1, 70–85 % → 0, <70 % → −1"
            + ("; максимального предложения нет → −1." if no_cap else "."),
            "Чем меньше токенов ещё не вышло в обращение, тем ниже будущее давление продаж; "
            "отсутствие лимита означает бессрочную эмиссию",
            {"circulating": circ, "total": total, "ratio": ratio}, "CoinGecko / Solana RPC"))
    else:
        crit.append(_crit("Токеномика", None, "Нет данных о предложении", ""))

    # 3. Рыночная оценка: MC/FDV и MC/TVL
    mc, fdv = market.get("market_cap_usd"), market.get("fdv_usd")
    tvl = series("tvl").dropna()
    parts, notes = [], []
    if mc and fdv:
        r = mc / fdv
        parts.append(1 if r >= 0.9 else 0 if r >= 0.7 else -1)
        notes.append(f"MC/FDV = {r:.2f} (≥0,9 → +1; 0,7–0,9 → 0; <0,7 → −1)")
    if mc and len(tvl):
        r2 = mc / tvl.iloc[-1]
        parts.append(1 if r2 < 10 else 0 if r2 <= 30 else -1)
        notes.append(f"MC/TVL = {r2:.1f} (<10 → +1; 10–30 → 0; >30 → −1)")
    if parts:
        crit.append(_crit("Рыночная оценка", int(round(np.mean(parts))), "; ".join(notes) + ".",
            "Высокое MC/TVL — рынок оценивает токен дороже, чем объём экономики на сети; "
            "низкое MC/FDV — будущая эмиссия размоет долю держателей",
            {"market_cap": mc, "fdv": fdv}, "CoinGecko / DefiLlama"))
    else:
        crit.append(_crit("Рыночная оценка", None, "Нет Market Cap / FDV", ""))

    # 4. Распределение (децентрализация стейка): коэффициент Накамото
    nk = rpc.get("nakamoto_coefficient")
    if nk:
        sc = 2 if nk >= 20 else 1 if nk >= 10 else 0 if nk >= 5 else -2
        crit.append(_crit("Распределение токенов", sc,
            f"Коэффициент Накамото = {int(nk)}: столько крупнейших валидаторов вместе контролируют > 1/3 "
            f"стейка (≥20 → +2; 10–19 → +1; 5–9 → 0; <5 → −2). Активных валидаторов: "
            f"{rpc.get('validators_active')}.",
            "Чем выше концентрация, тем выше риск цензуры и сговора, что снижает доверие к сети",
            {"nakamoto": nk}, "Solana RPC getVoteAccounts"))
    else:
        crit.append(_crit("Распределение токенов", None, "Нет данных о валидаторах", ""))

    # 5. Эмиссионная политика: инфляция и её снижение
    infl = rpc.get("inflation_rate")
    if infl is not None:
        sc = 2 if infl <= 0.01 else 1 if infl < 0.02 else -1 if infl <= 0.05 else -2
        pol = facts.get("inflation_policy", {})
        bonus = 1 if pol.get("disinflation_approved") and _fact_fresh(pol, ref_date) else 0
        stake = rpc.get("staking_ratio")
        txt = (f"Годовая инфляция {infl:.2%} (≤1 % → +2; <2 % → +1; 2–5 % → −1; >5 % → −2)"
               + (f"; одобрено ускорение снижения инфляции → +1" if bonus else "")
               + (f". В стейкинге {stake:.0%} SOL: держатели вне стейкинга размываются на {infl:.1%} в год."
                  if stake else "."))
        crit.append(_crit("Эмиссионная политика", max(-2, min(2, sc + bonus)), txt,
            "Инфляция — постоянное предложение новых токенов, которое рынок должен поглотить",
            {"inflation": infl, "staking_ratio": stake}, "Solana RPC getInflationRate"))
    else:
        crit.append(_crit("Эмиссионная политика", None, "Нет данных об инфляции", ""))

    # 6. Технология: измеренная пропускная способность + факт об обновлении
    tps = rpc.get("tps_user") or rpc.get("tps_total")
    cons = facts.get("consensus", {})
    if tps is not None or cons:
        sc = 0
        notes = []
        if tps is not None:
            sc += 1 if tps >= 500 else 0
            notes.append(f"измеренная нагрузка {tps:,.0f} пользовательских транзакций/с (≥500 → +1)")
        if cons.get("upgrade_live") and _fact_fresh(cons, ref_date):
            sc += 1
            notes.append(f"{cons['value']} → +1")
        crit.append(_crit("Технология", min(2, sc), "; ".join(notes) + ".",
            "Высокая пропускная способность и быстрая финальность позволяют сети обслуживать "
            "массовые приложения, что поддерживает спрос на комиссии",
            {"tps": tps}, "Solana RPC / solana.com"))
    else:
        crit.append(_crit("Технология", None, "Нет данных", ""))

    # 7. Экосистема: динамика TVL и стейблкоинов за 90 дней
    ch = [x for x in (_pct_change(series("tvl"), 90), _pct_change(series("stablecoins"), 90))
          if x is not None]
    if ch:
        sig = [1 if x > 0.10 else -1 if x < -0.10 else 0 for x in ch]
        crit.append(_crit("Экосистема", int(np.sign(sum(sig))) if sum(sig) else 0,
            "Изменение за 90 дней: " + ", ".join(f"{x:+.0%}" for x in ch)
            + " (TVL, стейблкоины; >+10 % → +1, <−10 % → −1).",
            "Рост капитала в приложениях сети увеличивает транзакционный спрос на SOL",
            {"changes": ch}, "DefiLlama"))
    else:
        crit.append(_crit("Экосистема", None, "Нет истории TVL / стейблкоинов", ""))

    # 8. Экономическая активность: покрывают ли комиссии сети эмиссию
    fees = series("fees").dropna()
    price = market.get("price_usd")
    if len(fees) >= 30 and infl is not None and total and price:
        annual_fees = fees.tail(30).mean() * 365
        emission_usd = infl * total * price
        cover = annual_fees / emission_usd if emission_usd else 0
        sc = 2 if cover >= 0.5 else 1 if cover >= 0.2 else 0 if cover >= 0.05 else -1
        crit.append(_crit("Экономическая активность", sc,
            f"Комиссии сети ~${annual_fees/1e6:,.0f} млн в год (по последним 30 дням) против эмиссии "
            f"~${emission_usd/1e6:,.0f} млн в год: покрытие {cover:.0%} "
            f"(≥50 % → +2; 20–50 % → +1; 5–20 % → 0; <5 % → −1).",
            "Если пользователи платят комиссиями сопоставимо с эмиссией, сеть экономически "
            "самоокупаема и меньше зависит от инфляции",
            {"annual_fees": annual_fees, "emission_usd": emission_usd}, "DefiLlama / RPC / CoinGecko"))
    else:
        crit.append(_crit("Экономическая активность", None,
                          "Нет истории комиссий, инфляции или цены", ""))

    scored = [c["score"] for c in crit if c["score"] is not None]
    risks = [c["name"] for c in crit if c["score"] is not None and c["score"] < 0]
    if len(scored) < MIN_CRITERIA:
        return {"score": None, "status": "insufficient", "criteria": crit, "risks": risks,
                "message": f"Недостаточно информации: оценено {len(scored)} из 8 направлений "
                           f"(нужно ≥ {MIN_CRITERIA})", "stale_facts": stale_facts,
                "evaluated": len(scored)}
    return {"score": float(np.mean(scored) * 50), "status": "ok", "criteria": crit,
            "risks": risks, "message": "", "stale_facts": stale_facts, "evaluated": len(scored)}
