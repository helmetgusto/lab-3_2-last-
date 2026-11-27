"""Модуль технического анализа.

Рассчитывает индикаторы, превращает каждый в сигнал −1 / 0 / +1 с
текстовым объяснением и нормализует сумму пяти сигналов к −100…+100.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from . import indicators as ind


def compute_indicators(df: pd.DataFrame, p: dict | None = None) -> pd.DataFrame:
    p = p or config.TA_PARAMS
    out = df.copy()
    c = out["close"]
    out[f"sma{p['sma_short']}"] = ind.sma(c, p["sma_short"])
    out[f"sma{p['sma_long']}"] = ind.sma(c, p["sma_long"])
    out[f"ema{p['ema_fast']}"] = ind.ema(c, p["ema_fast"])
    out[f"ema{p['ema_slow']}"] = ind.ema(c, p["ema_slow"])
    out["rsi"] = ind.rsi(c, p["rsi_period"])
    out = out.join(ind.macd(c, p["ema_fast"], p["ema_slow"], p["macd_signal"]))
    out = out.join(ind.bollinger(c, p["bb_period"], p["bb_std"]))
    out["vol_short"] = out["volume"].rolling(p["volume_short"]).mean()
    out["vol_long"] = out["volume"].rolling(p["volume_long"]).mean()
    return out


def _signal(value: int, name: str, text: str, raw) -> dict:
    return {"name": name, "signal": value, "explanation": text, "value": raw}


def analyze(df: pd.DataFrame, p: dict | None = None) -> dict:
    """df: дневные данные (date-index, open/high/low/close/volume), уже проверенные."""
    p = p or config.TA_PARAMS
    df = df.dropna(subset=["close"])
    need = max(p["sma_long"], p["ema_slow"] + p["macd_signal"]) + 1
    if len(df) < need:
        return {"score": None, "status": "insufficient",
                "message": f"Недостаточно данных для технического анализа: {len(df)} дней, нужно ≥ {need}",
                "signals": [], "data": None}

    d = compute_indicators(df, p)
    last, prev = d.iloc[-1], d.iloc[-2]
    price = last["close"]
    s_short, s_long = last[f"sma{p['sma_short']}"], last[f"sma{p['sma_long']}"]
    signals = []

    # 1. Тренд по скользящим средним и наклону SMA_long
    slope_base = d[f"sma{p['sma_long']}"].iloc[-1 - p["trend_slope_days"]]
    slope = s_long / slope_base - 1 if slope_base and not np.isnan(slope_base) else 0.0
    if price > s_long and s_short > s_long and slope > p["trend_slope_threshold"]:
        trend, v = "восходящий", 1
    elif price < s_long and s_short < s_long and slope < -p["trend_slope_threshold"]:
        trend, v = "нисходящий", -1
    else:
        trend, v = "боковое движение", 0
    signals.append(_signal(v, "Тренд (SMA)",
        f"Цена {price:.2f}, SMA{p['sma_short']} = {s_short:.2f}, SMA{p['sma_long']} = {s_long:.2f}, "
        f"наклон SMA{p['sma_long']} за {p['trend_slope_days']} дн. {slope:+.1%}. Состояние: {trend}. "
        f"Восходящий тренд — цена и короткая средняя выше длинной и длинная растёт быстрее "
        f"{p['trend_slope_threshold']:.0%}.", round(slope, 4)))

    # 2. RSI — перекупленность / перепроданность / импульс
    r = last["rsi"]
    if r >= p["rsi_overbought"]:
        v, txt = -1, "зона перекупленности: высокий риск коррекции"
    elif r <= p["rsi_oversold"]:
        v, txt = 1, "зона перепроданности: возможен отскок"
    elif r > 55:
        v, txt = 1, "покупатели сильнее продавцов (RSI выше 55)"
    elif r < 45:
        v, txt = -1, "продавцы сильнее покупателей (RSI ниже 45)"
    else:
        v, txt = 0, "нейтральная зона 45–55"
    signals.append(_signal(v, "RSI", f"RSI({p['rsi_period']}) = {r:.1f} — {txt}.", round(r, 2)))

    # 3. MACD — импульс
    m, sg, h, h_prev = last["macd"], last["signal"], last["hist"], prev["hist"]
    if m > sg and h >= h_prev:
        v, txt = 1, "MACD выше сигнальной линии и гистограмма растёт — импульс вверх"
    elif m < sg and h <= h_prev:
        v, txt = -1, "MACD ниже сигнальной линии и гистограмма снижается — импульс вниз"
    else:
        v, txt = 0, "импульс ослабевает (гистограмма развернулась), сигнал не подтверждён"
    cross = ""
    if np.sign(h) != np.sign(h_prev):
        cross = " Сегодня произошло пересечение MACD и сигнальной линии."
    signals.append(_signal(v, "MACD",
        f"MACD = {m:.3f}, сигнальная = {sg:.3f}, гистограмма = {h:.3f}: {txt}.{cross}", round(h, 4)))

    # 4. Полосы Боллинджера — волатильность и крайние положения
    pb, width = last["bb_pctb"], last["bb_width"]
    width_med = d["bb_width"].tail(120).median()
    vol_txt = ("волатильность ниже обычной (полосы сужены)" if width < 0.8 * width_med
               else "волатильность выше обычной (полосы расширены)" if width > 1.2 * width_med
               else "волатильность обычная")
    if pb > 1:
        v, txt = -1, "цена выше верхней полосы — движение перерастянуто"
    elif pb < 0:
        v, txt = 1, "цена ниже нижней полосы — движение перерастянуто вниз"
    else:
        v, txt = 0, "цена внутри полос"
    signals.append(_signal(v, "Bollinger Bands",
        f"%B = {pb:.2f}, ширина полос {width:.1%} (медиана за 120 дн. {width_med:.1%}): {txt}; {vol_txt}.",
        round(pb, 3)))

    # 5. Объём — подтверждает ли движение цены
    ch = price / d["close"].iloc[-1 - p["volume_short"]] - 1
    ratio = last["vol_short"] / last["vol_long"] if last["vol_long"] else np.nan
    if ratio >= p["volume_confirm_ratio"] and ch > 0:
        v, txt = 1, "рост цены подтверждён повышенным объёмом"
    elif ratio >= p["volume_confirm_ratio"] and ch < 0:
        v, txt = -1, "падение цены подтверждено повышенным объёмом"
    else:
        v, txt = 0, "объём не подтверждает движение (обычный или пониженный)"
    signals.append(_signal(v, "Объём",
        f"Изменение цены за {p['volume_short']} дн. {ch:+.1%}, средний объём за {p['volume_short']} дн. "
        f"к {p['volume_long']} дн. = {ratio:.2f}: {txt}.", round(float(ratio), 3)))

    total = sum(s["signal"] for s in signals)
    sr = ind.support_resistance(df, p["sr_lookback"], p["sr_window"], p["sr_merge_pct"])

    zones = d["rsi"].tail(90)
    return {
        "score": float(total * 20),
        "status": "ok",
        "message": "",
        "signals": signals,
        "trend": trend,
        "price": float(price),
        "support": sr["support"],
        "resistance": sr["resistance"],
        "levels": sr["levels"],
        "overbought_days_90": int((zones >= p["rsi_overbought"]).sum()),
        "oversold_days_90": int((zones <= p["rsi_oversold"]).sum()),
        "data": d,
    }
