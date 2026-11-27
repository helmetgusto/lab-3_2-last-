"""Регрессия отображения insufficient в реальном интерфейсе и HTML."""
from pathlib import Path
import re

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import config
from conftest import END, NOW, START, fill_store
from solsense import pipeline, report, scoring


@pytest.mark.parametrize("case", ["one_module", "two_modules", "low_confidence"])
def test_insufficient_hides_overall_score_in_ui_and_html(store, monkeypatch, tmp_path, case):
    fill_store(store)
    result = pipeline.run_analysis(store, START, END, now=NOW, save=False)
    if case != "low_confidence":
        missing = ["FA", "ON", "SA"] if case == "one_module" else ["ON", "SA"]
        for key in missing:
            result["scores"][key] = None
            result[key.lower()]["score"] = None
    result.update(scoring.combine(result["scores"]))
    result["confidence"] = 35.0 if case == "low_confidence" else 95.0
    result["verdict_code"], result["verdict"] = scoring.verdict(
        result["S"], result["confidence"], result["scores"])
    result["conclusion"] = scoring.conclusion("SOL", result)
    assert result["verdict_code"] == "insufficient" and result["S"] is not None

    html = report.html_report(result)
    summary = re.search(r'<p class="big">(.*?)</p>', html).group(1)
    message = "Недостаточно данных для комплексной оценки"
    assert message in summary and "S = " not in summary
    # Доступные отдельные модули продолжают отображаться в отчёте.
    assert f'Технический анализ</td><td>{result["scores"]["TA"]:+.1f}' in html

    # UI работает с отдельной тестовой БД, исходная база не открывается.
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "ui_test.db")
    st.cache_resource.clear()
    app = AppTest.from_file(str(Path(config.BASE_DIR) / "app.py"), default_timeout=20)
    app.session_state["result"] = result
    app.run()
    assert not app.exception
    overall = [m for m in app.metric if m.label == "Интегральная оценка S"]
    assert len(overall) == 2  # Главная и Комплексный анализ.
    assert all(m.value == message for m in overall)
    assert any(m.label == "Оценка модуля" and m.value == f'{result["scores"]["TA"]:+.0f}'
               for m in app.metric)
    st.cache_resource.clear()
