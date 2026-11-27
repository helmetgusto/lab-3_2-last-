#!/bin/bash
# Двойное нажатие в Finder запускает существующий проект и открывает браузер.
set -u
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd -P)"
cd "$PROJECT_DIR" || exit 1
export PATH="$PROJECT_DIR/.venv/bin:/opt/homebrew/bin:/usr/local/bin:/Library/Frameworks/Python.framework/Versions/Current/bin:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"
export STREAMLIT_SERVER_HEADLESS=true
PORT="${STREAMLIT_SERVER_PORT:-8501}"
URL="http://localhost:$PORT"

fail() {
  printf '\nНе удалось запустить SolSense: %s\n' "$1"
  printf 'Папка проекта: %s\n' "$PROJECT_DIR"
  if [ -t 0 ]; then read -r -p 'Нажмите Enter, чтобы закрыть окно… ' _; fi
  exit 1
}

[ -f app.py ] && [ -f run.sh ] || fail 'рядом с файлом запуска должны находиться app.py и run.sh. Не переносите этот файл отдельно от проекта.'

# Повторное нажатие открывает уже работающий экземпляр из этой же папки.
LISTENERS="$(/usr/sbin/lsof -nP -t -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true)"
if [ -n "$LISTENERS" ]; then
  SAME_PROJECT=false
  for pid in $LISTENERS; do
    SERVER_DIR="$(/usr/sbin/lsof -a -p "$pid" -d cwd -Fn 2>/dev/null | /usr/bin/sed -n 's/^n//p')"
    [ "$SERVER_DIR" = "$PROJECT_DIR" ] && SAME_PROJECT=true
  done
  [ "$SAME_PROJECT" = true ] || fail "порт $PORT занят другой программой. Закройте её или используйте уже запущенный SolSense из рабочей папки."
  /usr/bin/curl --noproxy '*' -fsS --max-time 3 "$URL/_stcore/health" >/dev/null || fail 'программа ещё запускается или не отвечает. Повторите нажатие через несколько секунд.'
  /usr/bin/open "$URL" || fail "не удалось открыть браузер. Откройте $URL вручную."
  printf 'SolSense уже работает: %s\n' "$URL"
  exit 0
fi

printf 'Запускаю SolSense. Оставьте это окно открытым.\n'
bash run.sh &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true; exit 130' INT TERM
for ((attempt=0; attempt<240; attempt++)); do
  if /usr/bin/curl --noproxy '*' -fsS --max-time 1 "$URL/_stcore/health" >/dev/null 2>&1; then
    /usr/bin/open "$URL" || fail "откройте $URL вручную."
    printf '\nSolSense открыт: %s\nДля остановки нажмите Ctrl+C.\n' "$URL"
    wait "$SERVER_PID"
    exit $?
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    wait "$SERVER_PID"
    fail 'смотрите сообщение выше. При первом запуске нужны Python 3.10+ и интернет для установки библиотек.'
  fi
  sleep 1
done
printf '\nУстановка занимает больше времени. После появления Local URL откройте %s.\n' "$URL"
wait "$SERVER_PID"
