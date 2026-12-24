#!/usr/bin/env bash
# run the lab venv python from this folder: ./py.sh r5h.py ...
cd "$(dirname "$0")"
exec "$HOME/.ml_researcher/lab_venv/bin/python" -I "$@"
