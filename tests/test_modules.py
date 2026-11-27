"""Дополнительные проверки модулей."""
import pandas as pd
import pytest

from conftest import END, NOW, START, fill_store, make_news
from solsense import pipeline, scoring, sentiment
from solsense.sources.news import parse_rss


def test_sentiment_basic_rules():
    assert sentiment.score_text("Solana price surges")["compound"] > 0.15
    assert sentiment.score_text("Solana network hacked")["compound"] < -0.15
    # отрицание меняет знак
    assert sentiment.score_text("Solana network not affected by outage")["compound"] > 0
    # сарказм помечается
    assert sentiment.score_text('So "decentralized", yeah right')["sarcasm"]


def test_sentiment_filters():
    df = sentiment.process(make_news(), [r"\bsolana\b", r"\bSOL\b"])
    assert df.loc[df["title"].str.contains("presale"), "is_ad"].all()
    assert df.loc[df["title"].str.startswith("Bitcoin"), "relevant"].eq(False).all()
    assert df["is_duplicate"].sum() == 1


def test_sentiment_min_posts():
    few = make_news().head(5)
    r = sentiment.analyze(few, [r"\bsolana\b", r"\bSOL\b"])
    assert r["score"] is None and r["status"] == "insufficient"


def test_manual_labels_accuracy(store):
    fill_store(store)
    news = store.load_news("SOL")
    for nid in news["id"].head(10):
        store.set_manual_label(nid, "positive")
    r = sentiment.analyze(store.load_news("SOL"), [r"\bsolana\b", r"\bSOL\b"])
    assert r["accuracy"]["checked"] >= 8
    assert 0 <= r["accuracy"]["accuracy"] <= 1


def test_weights_renormalization():
    c = scoring.combine({"TA": 50.0, "FA": None, "ON": 50.0, "SA": None})
    assert c["S"] == pytest.approx(50.0)
    assert sum(c["used_weights"].values()) == pytest.approx(1.0)


def test_interpretation_bounds():
    assert scoring.interpret(30) == "Преимущественно положительная совокупность сигналов"
    assert scoring.interpret(9.5) == "Нейтральное состояние"
    assert scoring.interpret(-10) == "Умеренно отрицательная оценка"
    assert scoring.interpret(-100) == "Преимущественно отрицательная совокупность сигналов"


def test_low_confidence_gives_insufficient():
    code, text = scoring.verdict(40.0, 35.0, {"TA": 40, "FA": 40, "ON": 40, "SA": 40})
    assert code == "insufficient" and "Недостаточно данных" in text


def test_fa_insufficient_when_few_criteria():
    from solsense import fa
    r = fa.analyze(None, None, None, {}, END)
    assert r["score"] is None and r["status"] == "insufficient"


def test_rss_parser():
    xml = """<rss><channel><item><title>Solana rallies</title><link>https://x/1</link>
    <description>&lt;p&gt;SOL up&lt;/p&gt;</description><pubDate>Fri, 20 Nov 2026 10:00:00 GMT</pubDate>
    </item></channel></rss>"""
    rows = parse_rss(xml, "Test")
    assert rows[0]["title"] == "Solana rallies" and rows[0]["summary"] == "SOL up"
    assert rows[0]["published_at"].startswith("2026-11-20")


def test_benchmark_and_conclusion(store):
    fill_store(store)
    r = pipeline.run_analysis(store, START, END, now=NOW, save=False)
    assert r["benchmark"] is not None and -1 <= r["benchmark"]["corr"] <= 1
    assert "Интегральная оценка" in r["conclusion"]
