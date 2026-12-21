#!/bin/bash
# Open the dashboard from this computer instead of Streamlit Cloud.
#
# Starts the app on http://localhost:8501 if it isn't running yet, waits until
# it answers, then opens it in the default browser. Running it again just opens
# the browser. The desktop shortcut "NFL Dashboard (Local)" calls this script.
#
#   scripts/run_local.sh          start (if needed) and open
#   scripts/run_local.sh stop     stop the local app
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PORT=8501
URL="http://localhost:$PORT"
LOG="$HOME/Library/Logs/nfl-dashboard.log"

up() { curl -sf -o /dev/null --max-time 2 "$URL/_stcore/health"; }

if [ "$1" = "stop" ]; then
    pat="streamlit run app/main.py --server.port $PORT"
    pkill -f "$pat" || { echo "Not running."; exit 0; }
    # A hung server ignores the polite stop; give it 5 seconds, then force it.
    for _ in $(seq 1 10); do pgrep -f "$pat" > /dev/null || break; sleep 0.5; done
    pkill -9 -f "$pat" 2> /dev/null
    echo "Stopped."
    exit 0
fi

# The app runs in its own environment matching Streamlit Cloud (Python 3.13 and
# requirements.txt), separate from .venv, which the data scripts use. Built
# with uv the first time.
APP_ENV="$ROOT/.venv-app"
if [ ! -x "$APP_ENV/bin/streamlit" ]; then
    UV="$(command -v uv || echo "$HOME/.local/bin/uv")"
    "$UV" venv -q -p 3.13 "$APP_ENV" && VIRTUAL_ENV="$APP_ENV" "$UV" pip install -q -r "$ROOT/requirements.txt" \
        || { osascript -e 'display alert "Could not build the app environment" message "Install uv, or run: uv venv -p 3.13 .venv-app && uv pip install -r requirements.txt"'; exit 1; }
fi

if ! up; then
    cd "$ROOT" || exit 1
    nohup "$APP_ENV/bin/streamlit" run app/main.py --server.port $PORT \
        --server.headless true --browser.gatherUsageStats false > "$LOG" 2>&1 &
    for _ in $(seq 1 90); do up && break; sleep 0.5; done
fi

if up; then
    open "$URL"
else
    osascript -e "display alert \"NFL Dashboard didn't start\" message \"See $LOG for the error.\""
    exit 1
fi
