"""Настройки SolSense.

Все параметры расчётов собраны здесь, чтобы их можно было обосновать
и изменить без правки кода модулей. Параметры сохраняются вместе
с каждым расчётом в истории (воспроизводимость).
"""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = Path(os.getenv("SOLSENSE_DB", DATA_DIR / "solsense.db"))


def _load_env() -> None:
    """Читает файл .env (ключи API) без сторонних библиотек."""
    env_file = BASE_DIR / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env()

COINGECKO_API_KEY = os.getenv("COINGECKO_API_KEY", "")
CRYPTOPANIC_API_KEY = os.getenv("CRYPTOPANIC_API_KEY", "")

# ---------------------------------------------------------------- активы
# Чтобы добавить новую криптовалюту, достаточно добавить запись сюда.
ASSETS = {
    "SOL": {
        "name": "Solana",
        "binance_symbol": "SOLUSDT",
        "coingecko_id": "solana",
        "defillama_chain": "Solana",
        "defillama_protocol": "solana",
        "rpc_url": "https://api.mainnet-beta.solana.com",
        "news_keywords": [r"\bsolana\b", r"\bSOL\b", r"\balpenglow\b", r"\bfiredancer\b"],
        "cryptopanic_code": "SOL",
    },
    "BTC": {  # объект сравнения: только рыночные данные
        "name": "Bitcoin",
        "binance_symbol": "BTCUSDT",
        "coingecko_id": "bitcoin",
    },
}
MAIN_ASSET = "SOL"
BENCHMARK_ASSET = "BTC"

# ---------------------------------------------------- технический анализ
TA_PARAMS = {
    "sma_short": 20,
    "sma_long": 50,
    "ema_fast": 12,
    "ema_slow": 26,
    "macd_signal": 9,
    "rsi_period": 14,
    "rsi_overbought": 70,
    "rsi_oversold": 30,
    "bb_period": 20,
    "bb_std": 2.0,
    "volume_short": 5,
    "volume_long": 20,
    "volume_confirm_ratio": 1.2,
    "trend_slope_days": 10,
    "trend_slope_threshold": 0.02,  # 2 % за 10 дней
    "sr_lookback": 90,
    "sr_window": 5,
    "sr_merge_pct": 0.03,
}

# ---------------------------------------------------- ончейн-анализ
ONCHAIN_PARAMS = {
    "window_days": 30,          # сравниваем последние 30 дней с предыдущими 30
    "change_norm": 0.20,        # изменение на 20 % = максимальный сигнал ±1
    "min_metrics": 3,           # минимум показателей для оценки модуля
    "snapshot_min_days": 7,     # снимкам RPC нужно ≥7 дней истории для оценки
}

# ---------------------------------------------------- настроения
SENTIMENT_PARAMS = {
    "min_posts": 30,            # рекомендация методички
    "min_posts_hard": 10,       # меньше — модуль не оценивается
    "pos_threshold": 0.15,
    "neg_threshold": -0.15,
    "duplicate_similarity": 0.85,
    "trusted_source_weight": 1.0,
    "unknown_source_weight": 0.5,
    "max_item_weight_share": 0.10,  # одна новость не даёт больше 10 % веса
}

TRUSTED_NEWS_SOURCES = [
    "cointelegraph", "coindesk", "decrypt", "theblock", "the block", "blockworks",
    "reuters", "bloomberg", "cnbc", "forbes", "fortune", "dlnews", "dl news",
    "bitcoinmagazine", "cryptoslate", "cryptobriefing", "beincrypto", "u.today",
    "solana.com", "messari", "coinbase",
]

RSS_FEEDS = {
    "Cointelegraph Solana": "https://cointelegraph.com/rss/tag/solana",
    "Google News Solana": "https://news.google.com/rss/search?q=Solana+(crypto+OR+blockchain+OR+token+OR+staking+OR+ETF)&hl=en-US&gl=US&ceid=US:en",
    "NewsBTC Solana": "https://www.newsbtc.com/news/solana/feed/",
    "Cointelegraph": "https://cointelegraph.com/rss",
    "Decrypt": "https://decrypt.co/feed",
    "The Block": "https://www.theblock.co/rss.xml",
    "CoinDesk": "https://www.coindesk.com/arc/outboundfeeds/rss/",
}

# ---------------------------------------------------- комплексная оценка
WEIGHTS = {"TA": 0.30, "FA": 0.25, "ON": 0.25, "SA": 0.20}

INTERPRETATION = [
    (30, "Преимущественно положительная совокупность сигналов"),
    (10, "Умеренно положительная оценка"),
    (-9, "Нейтральное состояние"),
    (-29, "Умеренно отрицательная оценка"),
    (-101, "Преимущественно отрицательная совокупность сигналов"),
]

CONFIDENCE_WEIGHTS = {
    "completeness": 0.30,
    "freshness": 0.25,
    "reliability": 0.20,
    "gaps": 0.15,
    "period_alignment": 0.10,
}
CONFIDENCE_MIN = 50       # ниже — «Недостаточно данных для комплексной оценки»
CONFIDENCE_PRELIM = 70    # ниже — «предварительная оценка»
CONTRADICTION_MIN = 20    # модули противоречат, если |оценка| ≥ 20 и знаки разные

SOURCE_RELIABILITY = {   # надёжность категорий источников
    "binance": 1.0, "solana_rpc": 1.0, "coingecko": 0.8, "defillama": 0.8,
    "cryptopanic": 0.6, "rss": 0.6, "config": 0.7,
}

STALE_HOURS = 48          # данные старше — «устарели»
ANOMALY_Z = 5.0           # аномалия: дневное изменение > 5 робастных σ

HTTP_TIMEOUT = 10
HTTP_RETRIES = 3
CACHE_MINUTES = 15
