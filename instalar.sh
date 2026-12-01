#!/usr/bin/env bash
# Crea .venv e instala las dependencias SOLO dentro del entorno virtual.
# No instala paquetes del sistema, no crea servicios ni modifica la sesión.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
if [ ! -x .venv/bin/python ]; then
    "$PY" -m venv .venv
fi
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install --no-deps -r requirements-mediapipe.txt
# Por si algo arrastró el OpenCV con Qt: dejar solo el headless.
if .venv/bin/pip show opencv-contrib-python >/dev/null 2>&1; then
    .venv/bin/pip uninstall -y opencv-contrib-python
    .venv/bin/pip install --force-reinstall --no-deps opencv-python-headless
fi

MODELO=models/hand_landmarker.task
if [ ! -s "$MODELO" ]; then
    mkdir -p models
    curl -fsSL --retry 3 -o "$MODELO" \
        https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
fi

.venv/bin/python main.py --diagnostico
