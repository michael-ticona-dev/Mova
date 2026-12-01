#!/usr/bin/env python3
"""Benchmark de rendimiento (no forma parte de la aplicación).

    .venv/bin/python tools/benchmark.py              # cámara real 8 s + sintético
    .venv/bin/python tools/benchmark.py --sin-camara # solo partes sintéticas
    .venv/bin/python tools/benchmark.py --json salida.json

Siempre en MODO SIMULACIÓN: no mueve el puntero, no hace scroll ni cambia de
workspace. Con cámara mide la cadena real (captura -> MediaPipe -> motor ->
dibujo). Los resultados dependen de la escena (si hay o no una mano delante).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "tests"))
os.environ.setdefault("GLOG_minloglevel", "2")

import numpy as np  # noqa: E402


def pct(v, p):
    return float(np.percentile(v, p)) if len(v) else float("nan")


def resumen(v):
    return {"p50": round(pct(v, 50), 2), "p95": round(pct(v, 95), 2), "max": round(max(v), 2) if v else None}


def camara(segundos: float, max_manos: int | None = None) -> dict:
    from src import configuracion
    from src.procesador import Procesador
    cfg = configuracion.cargar(RAIZ / "config.json", crear_si_falta=False)
    cfg.acciones.ejecutar = False
    cfg.scroll.alta_resolucion = False      # el benchmark no crea la rueda virtual
    if max_manos:
        cfg.deteccion.max_manos = max_manos
    datos = {"lat": [], "inf": [], "proc": [], "fps": [], "fps_cam": [], "mano": 0, "n": 0}
    t_ini = [None]

    def cb(frame, est, info):
        if frame is None or info.camara != "ACTIVA":
            return
        if t_ini[0] is None:
            t_ini[0] = time.monotonic()
        if time.monotonic() - t_ini[0] < 1.0:      # calentamiento
            return
        datos["n"] += 1
        datos["mano"] += est.mano is not None
        datos["lat"].append(info.latencia_ms)
        datos["inf"].append(info.inferencia_ms)
        datos["proc"].append(info.procesado_ms)
        datos["fps"].append(info.fps)
        datos["fps_cam"].append(info.fps_camara)

    p = Procesador(cfg, cb)
    p.iniciar()
    time.sleep(segundos + 1.0)
    t0 = time.monotonic()
    p.detener()
    cierre = (time.monotonic() - t0) * 1000
    return {"fotogramas": datos["n"], "con_mano": datos["mano"],
            "fps_proceso": resumen(datos["fps"]), "fps_camara": resumen(datos["fps_cam"]),
            "captura_a_decision_ms": resumen(datos["lat"]), "inferencia_ms": resumen(datos["inf"]),
            "cpu_fotograma_ms": resumen(datos["proc"]), "cierre_ms": round(cierre, 1),
            "camara_liberada": not p.camara.abierta, "error": p.error_fatal}


def sintetico() -> dict:
    """Coste del motor de gestos + dibujo por fotograma (sin cámara ni MediaPipe)."""
    from sinteticos import ABIERTA, mano_en
    from src.configuracion import Configuracion
    from src.controlador import MotorGestos
    from src.dibujo import dibujar
    m = MotorGestos(Configuracion())
    img0 = np.full((480, 640, 3), 80, np.uint8)
    t_motor, t_dib = [], []
    t = 0.0
    for i in range(600):
        t += 1 / 30
        x = 320 + 120 * math.sin(i / 15)
        y = 260 + 60 * math.cos(i / 23)
        manos = [mano_en((x, y), ABIERTA)]
        a = time.perf_counter()
        try:
            est, _ = m.procesar(t, manos, (640, 480))
        except TypeError:
            est, _ = m.procesar(t, manos)
        b = time.perf_counter()
        img = img0.copy()
        dibujar(img, est, True, True, None)
        c = time.perf_counter()
        t_motor.append((b - a) * 1000)
        t_dib.append((c - b) * 1000)
    return {"motor_ms": resumen(t_motor[30:]), "dibujo_ms": resumen(t_dib[30:])}


def salida() -> dict:
    """Coste de enviar un evento al escritorio, con operaciones SIN efecto."""
    r = {}
    yd = shutil.which("ydotool")
    if yd:
        ts = []
        for _ in range(15):
            a = time.perf_counter()
            subprocess.run([yd, "mousemove", "--", "0", "0"], capture_output=True, timeout=2)
            ts.append((time.perf_counter() - a) * 1000)
        r["ydotool_subproceso_ms"] = resumen(ts)
    try:
        from src.hyprland import HyprlandIPC
        ipc = HyprlandIPC()
        if ipc.disponible:
            ts = []
            for _ in range(30):
                a = time.perf_counter()
                ipc.comando("j/cursorpos")
                ts.append((time.perf_counter() - a) * 1000)
            r["hyprland_ipc_ms"] = resumen(ts)
    except Exception as e:  # pragma: no cover
        r["hyprland_ipc_error"] = str(e)
    try:
        from src.uinput import DispositivoVirtual
        d = DispositivoVirtual()
        if d.disponible:
            d.abrir()
            ts = []
            for _ in range(200):
                a = time.perf_counter()
                d.sincronizar()          # solo SYN_REPORT: sin efecto
                ts.append((time.perf_counter() - a) * 1000)
            d.cerrar()
            r["uinput_evento_ms"] = resumen(ts)
    except ImportError:
        pass
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--segundos", type=float, default=8.0)
    ap.add_argument("--sin-camara", action="store_true")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--max-manos", type=int)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    res = {"sintetico": sintetico(), "salida": salida()}
    if not args.sin_camara:
        res["camara"] = camara(args.segundos, args.max_manos)
    texto = json.dumps(res, indent=2, ensure_ascii=False)
    print(texto)
    if args.json:
        args.json.write_text(texto + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
