"""Проверка правильности математических расчётов индикаторов.

RSI сверяется с эталонным примером Уайлдера из ChartSchool (StockCharts),
SMA и EMA — с ручным расчётом. Тот же расчёт вручную выполнен формулами
в docs/rsi_sma_manual_check.xlsx.
"""
import numpy as np
import pandas as pd
import pytest

from solsense import indicators as ind

# Эталонные цены и значения RSI(14) из примера StockCharts ChartSchool
PRICES = [44.3389, 44.0902, 44.1497, 43.6124, 44.3278, 44.8264, 45.0955, 45.4245, 45.8433,
          46.0826, 45.8931, 46.0328, 45.6140, 46.2820, 46.2820, 46.0028, 46.0328, 46.4116,
          46.2222, 45.6439, 46.2122, 46.2521, 45.7137, 46.4515, 45.7835, 45.3548, 44.0288,
          44.1783, 44.2181, 44.5672, 43.4205, 42.6628, 43.1314]
RSI_REFERENCE = [70.53, 66.32, 66.55, 69.41, 66.36, 57.97, 62.93, 63.26, 56.06, 62.38,
                 54.71, 50.42, 39.99, 41.46, 41.87, 45.46, 37.30, 33.08, 37.77]


def test_rsi_matches_reference():
    got = ind.rsi(pd.Series(PRICES), 14).dropna().round(2).tolist()
    assert got == pytest.approx(RSI_REFERENCE, abs=0.01)


def test_rsi_manual_first_value():
    """Первое значение RSI вручную: средние рост и падение за 14 изменений."""
    p = np.array(PRICES[:15])
    d = np.diff(p)
    avg_gain = d[d > 0].sum() / 14
    avg_loss = -d[d < 0].sum() / 14
    manual = 100 - 100 / (1 + avg_gain / avg_loss)
    assert ind.rsi(pd.Series(PRICES), 14).iloc[14] == pytest.approx(manual, abs=1e-9)
    assert manual == pytest.approx(70.53, abs=0.01)


def test_sma_manual():
    s = pd.Series([10, 11, 12, 13, 14, 15], dtype=float)
    out = ind.sma(s, 3)
    assert np.isnan(out.iloc[1])
    assert out.iloc[2] == pytest.approx((10 + 11 + 12) / 3)
    assert out.iloc[5] == pytest.approx((13 + 14 + 15) / 3)


def test_ema_manual():
    s = pd.Series([10, 11, 12, 13, 14], dtype=float)
    out = ind.ema(s, 3)                     # α = 2/(3+1) = 0,5
    assert out.iloc[2] == pytest.approx(11.0)            # старт = SMA(10, 11, 12)
    assert out.iloc[3] == pytest.approx(0.5 * 13 + 0.5 * 11.0)   # 12,0
    assert out.iloc[4] == pytest.approx(0.5 * 14 + 0.5 * 12.0)   # 13,0


def test_macd_is_difference_of_emas():
    s = pd.Series(PRICES)
    m = ind.macd(s, 3, 6, 3)
    assert m["macd"].iloc[-1] == pytest.approx(ind.ema(s, 3).iloc[-1] - ind.ema(s, 6).iloc[-1])
    assert m["hist"].iloc[-1] == pytest.approx(m["macd"].iloc[-1] - m["signal"].iloc[-1])


def test_bollinger_manual():
    s = pd.Series([1, 2, 3, 4, 5], dtype=float)
    bb = ind.bollinger(s, 5, 2)
    std = np.std([1, 2, 3, 4, 5])           # генеральная σ = √2
    assert bb["bb_mid"].iloc[-1] == pytest.approx(3)
    assert bb["bb_upper"].iloc[-1] == pytest.approx(3 + 2 * std)
    assert bb["bb_lower"].iloc[-1] == pytest.approx(3 - 2 * std)


def test_no_lookahead():
    """Индикатор в момент t не зависит от будущих цен."""
    s = pd.Series(PRICES)
    full = ind.rsi(s, 14)
    cut = ind.rsi(s.iloc[:25], 14)
    assert full.iloc[:25].round(10).equals(cut.round(10))
