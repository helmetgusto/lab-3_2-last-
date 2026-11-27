"""8 обязательных тестовых ситуаций из методички (Этап V)."""
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import requests

import config
from conftest import END, NOW, START, fill_store, make_prices
from solsense import pipeline, scoring
from solsense.quality import check_daily_series
from solsense.sources import market
from solsense.sources.base import SourceError
from solsense.storage import Storage


# 1. Получение корректных рыночных данных → успешная загрузка и расчёт индикаторов
def test_1_correct_data(store):
    fill_store(store)
    r = pipeline.run_analysis(store, START, END, now=NOW, save=False)
    assert r["ta"]["status"] == "ok"
    assert r["scores"]["TA"] is not None and -100 <= r["scores"]["TA"] <= 100
    d = r["ta"]["data"]
    for col in ["sma20", "sma50", "ema12", "ema26", "rsi", "macd", "bb_upper"]:
        assert d[col].notna().all(), col
    assert r["verdict_code"] in ("ok", "preliminary")


# 2. Отсутствие данных за период → корректная обработка пропусков
def test_2_missing_days():
    df = make_prices(100)
    holes = df.drop(index=[50, 51, 70, 71, 72, 73, 74, 75]).reset_index(drop=True)
    start, end = df["date"].iloc[0], df["date"].iloc[-1]
    clean, rep = check_daily_series(holes, "SOL", "close", start, end, now=NOW)
    assert len(rep.missing_days) == 8
    assert clean["close"].iloc[50:52].notna().all()        # короткий пропуск заполнен
    assert clean["close"].iloc[70:76].isna().sum() == 3    # длинный — частично пуст (лимит 3 дня)
    assert any("пропущено" in w for w in rep.warnings)


# 3. Недоступность API → вывод сообщения об ошибке, программа не падает
def test_3_api_unavailable(store, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setattr(config, "CRYPTOPANIC_API_KEY", "")
    monkeypatch.setattr(config, "HTTP_RETRIES", 1)
    fill_store(store)
    before = pipeline.run_analysis(store, START, END, now=NOW, save=False)
    prices_before = store.load_prices("SOL")
    empty = Storage(":memory:")
    with mock.patch("requests.request", side_effect=requests.ConnectionError("нет сети")), \
         mock.patch("requests.get", side_effect=requests.ConnectionError("нет сети")):
        res = market.fetch_binance_klines("SOLUSDT")
        assert not res.ok and "нет сети" in res.error
        for database in (store, empty):
            status = pipeline.fetch_all(database, start=START, end=END)
            skipped = [s for s in status if s["пропущен"]]
            active = [s for s in status if not s["пропущен"]]
            assert len(skipped) == 1 and skipped[0]["источник"] == "CryptoPanic: новости"
            assert skipped[0]["ok"] and "пропущен" in skipped[0]["сообщение"]
            assert active and all(not s["ok"] for s in active)
            assert all("нет сети" in s["сообщение"] for s in active)
            log = database.load_fetch_log()
            assert (log.loc[log["source"] != "cryptopanic", "ok"] == 0).all()
            assert (log.loc[log["source"] == "cryptopanic", "ok"] == 1).all()
        # Сбой источников не мешает анализу ранее сохранённых данных.
        after = pipeline.run_analysis(store, START, END, now=NOW, save=False)
        assert after["scores"] == before["scores"]
        assert after["S"] == before["S"] and after["confidence"] == before["confidence"]
        pd.testing.assert_frame_equal(store.load_prices("SOL"), prices_before)
        # Пустая база не вызывает сбоя и не даёт достаточной комплексной оценки.
        result = pipeline.run_analysis(empty, START, END, now=NOW, save=False)
        assert result["verdict_code"] == "insufficient"
        assert "Недостаточно данных" in result["verdict"]
        assert all(value is None for value in result["scores"].values())
    empty.conn.close()


# 4. Получение устаревших данных → предупреждение пользователю
def test_4_stale_data(store):
    fill_store(store)
    late_now = NOW + pd.Timedelta(days=5)
    end = (late_now - pd.Timedelta(days=1)).strftime("%Y-%m-%d")      # анализ «по сегодня»
    r = pipeline.run_analysis(store, START, end, now=late_now, save=False)
    assert any("устарели" in w for w in r["warnings"])
    assert r["confidence_components"]["freshness"] < 1


# 5. Появление аномального значения → проверка и обработка
def test_5_anomaly():
    df = make_prices(100)
    df.loc[60, "close"] = df.loc[60, "close"] * 10                      # ошибочный «скачок» ×10
    df.loc[80, "close"] = -5                                             # невозможная цена
    clean, rep = check_daily_series(df, "SOL", "close", df["date"].iloc[0], df["date"].iloc[-1], now=NOW)
    assert len(rep.anomalies) == 2
    assert clean["close"].iloc[60] == pytest.approx(df["close"].iloc[59])   # заменено предыдущим
    assert (clean["close"] > 0).all()


# 6. Отсутствие ончейн-данных → исключение некорректного расчёта
def test_6_no_onchain(store):
    fill_store(store, onchain=False, rpc=False)
    r = pipeline.run_analysis(store, START, END, now=NOW, save=False)
    assert r["scores"]["ON"] is None
    assert r["on"]["status"] == "insufficient"
    assert "ON" not in r["used_weights"]                                 # вес перераспределён
    assert sum(r["used_weights"].values()) == pytest.approx(1.0)


# 7. Противоречие между модулями → отображение аналитического конфликта
def test_7_contradiction():
    scores = {"TA": 60.0, "FA": 10.0, "ON": -45.0, "SA": 30.0}
    found = scoring.find_contradictions(scores)
    pairs = {c["modules"] for c in found}
    assert "TA vs ON" in pairs and "ON vs SA" in pairs
    assert "TA vs FA" not in pairs                                       # |FA| < 20 — не конфликт
    assert all(c["why"] for c in found)


# 8. Повторный расчёт за тот же период → воспроизводимость результата
def test_8_reproducible(store):
    fill_store(store)
    r1 = pipeline.run_analysis(store, START, END, now=NOW)
    r2 = pipeline.run_analysis(store, START, END, now=NOW)
    assert r1["scores"] == r2["scores"]
    assert r1["S"] == r2["S"] and r1["confidence"] == r2["confidence"]
    runs = store.load_runs()
    assert len(runs) == 2                                                # оба расчёта в истории
    assert store.load_run(int(runs["id"].iloc[0]))["S"] == pytest.approx(r1["S"])
