#!/usr/bin/env bash
cd "$(dirname "$0")" && python -m uvicorn api:app --host 0.0.0.0 --port 8000
