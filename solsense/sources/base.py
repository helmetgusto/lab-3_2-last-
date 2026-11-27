"""Общая часть всех источников данных.

Каждый источник — отдельный адаптер с методом fetch(), который всегда
возвращает SourceResult. Ошибка сети не роняет программу: результат
помечается ok=False, текст ошибки показывается пользователю, а система
продолжает работать с остальными источниками и сохранёнными данными.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import requests

import config


@dataclass
class SourceResult:
    source: str                      # имя источника, напр. "binance"
    ok: bool
    data: Any = None                 # pandas.DataFrame, dict или list
    error: str = ""
    fetched_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )


class SourceError(Exception):
    pass


def http_json(method: str, url: str, *, params=None, json_body=None, headers=None) -> Any:
    """HTTP-запрос с тайм-аутом и повторами (пауза 1, 2, 4 с)."""
    last_error: Exception | None = None
    for attempt in range(config.HTTP_RETRIES):
        try:
            resp = requests.request(
                method, url, params=params, json=json_body,
                headers={"User-Agent": "SolSense/1.0 (student project)", **(headers or {})},
                timeout=config.HTTP_TIMEOUT,
            )
            if resp.status_code == 429:  # превышен лимит запросов
                raise SourceError(f"лимит запросов (HTTP 429) у {url}")
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, ValueError, SourceError) as exc:
            last_error = exc
            if attempt < config.HTTP_RETRIES - 1:
                time.sleep(2 ** attempt)
    raise SourceError(f"{url}: {last_error}")


def http_text(url: str) -> str:
    last_error: Exception | None = None
    for attempt in range(config.HTTP_RETRIES):
        try:
            resp = requests.get(url, timeout=config.HTTP_TIMEOUT,
                                headers={"User-Agent": "Mozilla/5.0 SolSense/1.0"})
            resp.raise_for_status()
            return resp.text
        except requests.RequestException as exc:
            last_error = exc
            if attempt < config.HTTP_RETRIES - 1:
                time.sleep(2 ** attempt)
    raise SourceError(f"{url}: {last_error}")
