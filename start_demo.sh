#!/usr/bin/env bash
# macOS / Linux: ./start_demo.sh   (checks the setup, prepares the data and starts the demo)
cd "$(dirname "$0")"
PY="python3"
if [ -x ".venv311/bin/python" ]; then PY=".venv311/bin/python"; elif [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; fi
"$PY" check_setup.py
"$PY" start_demo.py "$@"
