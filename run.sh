#!/bin/bash
# Запуск SolSense на macOS / Linux.
# Первый запуск: создаёт виртуальное окружение и ставит библиотеки (~2–3 мин).
# Следующие запуски: сразу открывает программу в браузере.
set -e
cd "$(dirname "$0")"

PY=""
for cand in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    if "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
      PY="$cand"; break
    fi
  fi
done
if [ -z "$PY" ]; then
  echo "Нужен Python 3.10 или новее. Скачайте установщик: https://www.python.org/downloads/macos/"
  exit 1
fi

if [ ! -d ".venv" ]; then
  echo "Создаю виртуальное окружение ($($PY --version))…"
  "$PY" -m venv .venv
fi
source .venv/bin/activate

if [ ! -f ".venv/.installed" ] || [ requirements.txt -nt ".venv/.installed" ]; then
  echo "Устанавливаю библиотеки…"
  python -m pip install --upgrade pip -q
  python -m pip install -r requirements.txt -q
  touch .venv/.installed
fi

if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "Создан файл .env. Основной сценарий работает без ключей; дополнительные ключи необязательны (см. README)."
fi

if [ "$1" = "test" ]; then
  python -m pytest -v tests
else
  echo "Открываю SolSense в браузере… (остановить: Ctrl+C)"
  python -m streamlit run app.py
fi
