#!/usr/bin/env python3
"""Gestos Hyprland — punto de entrada.

    python main.py                 abre la interfaz y empieza a reconocer
    python main.py --simular       reconoce pero no ejecuta acciones
    python main.py --diagnostico   comprueba el entorno y sale

Al cerrar la ventana (o pulsar ESC / Ctrl+C) se detiene el reconocimiento, se
libera la cámara y el proceso termina por completo. No se crean servicios,
demonios ni procesos en segundo plano.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
VENV_PY = RAIZ / ".venv" / "bin" / "python"


def _usar_venv() -> None:
    """Si se lanza con el Python del sistema (`python main.py`), reemplaza el
    proceso por el del entorno virtual (exec: no queda ningún proceso extra)."""
    if sys.prefix != sys.base_prefix or not VENV_PY.exists():
        return
    if os.environ.get("GESTOS_SIN_REEXEC"):
        return
    os.environ["GESTOS_SIN_REEXEC"] = "1"
    os.execv(str(VENV_PY), [str(VENV_PY), str(Path(__file__).resolve()), *sys.argv[1:]])


def main() -> int:
    _usar_venv()

    import argparse
    import logging

    sys.path.insert(0, str(RAIZ))
    from src import configuracion

    ap = argparse.ArgumentParser(description="Control gestual del escritorio Hyprland mediante webcam")
    ap.add_argument("--config", type=Path, default=configuracion.RUTA_CONFIG, help="ruta de config.json")
    ap.add_argument("--simular", action="store_true", help="reconocer gestos sin ejecutar acciones")
    ap.add_argument("--diagnostico", action="store_true", help="comprobar el entorno y salir")
    ap.add_argument("-v", "--verbose", action="store_true", help="registro detallado")
    args = ap.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    # MediaPipe/absl es muy verboso en stderr
    os.environ.setdefault("GLOG_minloglevel", "2")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    cfg = configuracion.cargar(args.config)
    if args.simular:
        cfg.acciones.ejecutar = False
    if cfg.rendimiento.sin_gpu:
        # Antes de crear la interfaz: nadie debe cargar EGL antes que esto.
        from src.deteccion import desactivar_gpu
        desactivar_gpu()

    if args.diagnostico:
        from src import diagnostico
        return 0 if diagnostico.ejecutar(cfg) else 1

    import signal

    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from src.interfaz import VentanaPrincipal

    app = QApplication(sys.argv)
    app.setApplicationName("gestos-hyprland")
    app.setDesktopFileName("gestos-hyprland")
    ventana = VentanaPrincipal(cfg, args.config)

    # Ctrl+C / SIGTERM en la terminal => cierre ordenado (libera la cámara)
    signal.signal(signal.SIGINT, lambda *_: ventana.close())
    signal.signal(signal.SIGTERM, lambda *_: ventana.close())
    latido = QTimer()
    latido.timeout.connect(lambda: None)   # deja a Python atender señales
    latido.start(200)

    ventana.show()
    try:
        codigo = app.exec()
    finally:
        ventana.procesador.detener()   # idempotente: garantiza la liberación
    logging.getLogger("main").info("Fin del programa")
    return codigo


if __name__ == "__main__":
    sys.exit(main())
