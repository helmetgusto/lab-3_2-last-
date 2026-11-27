"""Проверка доступности всех источников данных без интерфейса.

Запуск:  source .venv/bin/activate && python check_sources.py
Выводит статус каждого источника; полезно для диагностики перед защитой.
"""
from solsense import pipeline
from solsense.storage import Storage

if __name__ == "__main__":
    store = Storage()
    for row in pipeline.fetch_all(store):
        mark = "OK " if row["ok"] else "ERR"
        extra = f"  [частично: {row['предупреждение']}]" if row["предупреждение"] else ""
        print(f"[{mark}] {row['источник']}: {row['сообщение']}{extra}")
