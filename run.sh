#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [[ -f ".venv/bin/activate" ]]; then
  source ".venv/bin/activate"
elif [[ -f "../.venv/bin/activate" ]]; then
  source "../.venv/bin/activate"
fi

uvicorn app.main:app \
  --host "${AI_ENGINE_HOST:-0.0.0.0}" \
  --port "${AI_ENGINE_PORT:-1307}" \
  --reload
