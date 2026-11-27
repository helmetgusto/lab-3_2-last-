"""Технические индикаторы — собственная реализация по классическим формулам.

Готовые библиотеки технического анализа не используются: каждая формула
записана явно, а правильность проверяется ручным расчётом (tests/ и
docs/rsi_sma_manual_check.xlsx).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(close: pd.Series, n: int) -> pd.Series:
    """Простая скользящая средняя: среднее последних n цен закрытия."""
    return close.rolling(window=n, min_periods=n).mean()


def ema(close: pd.Series, n: int) -> pd.Series:
    """Экспоненциальная средняя: EMA_t = α·P_t + (1−α)·EMA_{t−1}, α = 2/(n+1).

    Начальное значение — SMA первых n цен (классический вариант),
    поэтому первые n−1 значений не определены.
    """
    alpha = 2 / (n + 1)
    values = close.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    valid = np.where(~np.isnan(values))[0]
    if len(valid) < n:
        return pd.Series(out, index=close.index)
    start = valid[0]
    seed_end = start + n - 1
    out[seed_end] = values[start:seed_end + 1].mean()
    for i in range(seed_end + 1, len(values)):
        v = values[i] if not np.isnan(values[i]) else out[i - 1]
        out[i] = alpha * v + (1 - alpha) * out[i - 1]
    return pd.Series(out, index=close.index)


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Индекс относительной силы по Уайлдеру.

    1. Изменение цены Δ_t = P_t − P_{t−1}; рост U = max(Δ, 0), падение D = max(−Δ, 0).
    2. Первые средние: AvgU, AvgD — простые средние за n изменений.
    3. Далее сглаживание Уайлдера: Avg_t = (Avg_{t−1}·(n−1) + X_t) / n.
    4. RS = AvgU / AvgD;  RSI = 100 − 100 / (1 + RS).
    """
    delta = close.diff().to_numpy(dtype=float)
    up = np.where(delta > 0, delta, 0.0)
    down = np.where(delta < 0, -delta, 0.0)
    out = np.full(len(close), np.nan)
    if len(close) <= n:
        return pd.Series(out, index=close.index)
    avg_u = up[1:n + 1].mean()
    avg_d = down[1:n + 1].mean()

    def calc(u, d):
        if d == 0:
            return 100.0 if u > 0 else 50.0
        return 100 - 100 / (1 + u / d)

    out[n] = calc(avg_u, avg_d)
    for i in range(n + 1, len(close)):
        avg_u = (avg_u * (n - 1) + up[i]) / n
        avg_d = (avg_d * (n - 1) + down[i]) / n
        out[i] = calc(avg_u, avg_d)
    return pd.Series(out, index=close.index)


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """MACD = EMA_fast − EMA_slow; сигнальная линия = EMA_signal(MACD); гистограмма = разность."""
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return pd.DataFrame({"macd": line, "signal": sig, "hist": line - sig})


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0) -> pd.DataFrame:
    """Полосы Боллинджера: SMA_n ± k·σ_n (σ — стандартное отклонение генеральной совокупности)."""
    mid = sma(close, n)
    std = close.rolling(window=n, min_periods=n).std(ddof=0)
    upper, lower = mid + k * std, mid - k * std
    return pd.DataFrame({"bb_mid": mid, "bb_upper": upper, "bb_lower": lower,
                         "bb_pctb": (close - lower) / (upper - lower),
                         "bb_width": (upper - lower) / mid})


def support_resistance(df: pd.DataFrame, lookback: int = 90, window: int = 5,
                       merge_pct: float = 0.03) -> dict:
    """Уровни по локальным экстремумам за lookback дней.

    Точка — локальный минимум (максимум), если её low (high) меньше (больше)
    всех значений в окне ±window дней. Близкие уровни (в пределах merge_pct)
    объединяются; сила уровня = число касаний.
    """
    d = df.tail(lookback)
    lows, highs = d["low"].to_numpy(), d["high"].to_numpy()
    pivots = []
    for i in range(window, len(d) - window):
        if lows[i] == lows[i - window:i + window + 1].min():
            pivots.append(lows[i])
        if highs[i] == highs[i - window:i + window + 1].max():
            pivots.append(highs[i])
    levels: list[list[float]] = []
    for p in sorted(pivots):
        if levels and abs(p - np.mean(levels[-1])) / np.mean(levels[-1]) <= merge_pct:
            levels[-1].append(p)
        else:
            levels.append([p])
    merged = [{"level": float(np.mean(g)), "touches": len(g)} for g in levels]
    price = float(d["close"].iloc[-1])
    supports = [l for l in merged if l["level"] < price]
    resistances = [l for l in merged if l["level"] > price]
    return {
        "levels": merged,
        "support": max(supports, key=lambda l: l["level"]) if supports else None,
        "resistance": min(resistances, key=lambda l: l["level"]) if resistances else None,
    }
