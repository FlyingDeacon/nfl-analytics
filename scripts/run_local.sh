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
    pkill -f "streamlit run app/main.py --server.port $PORT" && echo "Stopped." || echo "Not running."
    exit 0
fi

if ! up; then
    cd "$ROOT" || exit 1
    nohup "$ROOT/.venv/bin/streamlit" run app/main.py --server.port $PORT \
        --server.headless true --browser.gatherUsageStats false > "$LOG" 2>&1 &
    for _ in $(seq 1 90); do up && break; sleep 0.5; done
fi

if up; then
    open "$URL"
else
    osascript -e "display alert \"NFL Dashboard didn't start\" message \"See $LOG for the error.\""
    exit 1
fi
