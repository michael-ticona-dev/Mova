#!/usr/bin/env python3
"""Mide el consumo REAL de la aplicación durante un tiempo (no forma parte de ella).

    .venv/bin/python tools/medir_consumo.py --segundos 300
    .venv/bin/python tools/medir_consumo.py --segundos 300 --interfaz   # con la ventana (offscreen)
    .venv/bin/python tools/medir_consumo.py --json consumo.json

Siempre en MODO SIMULACIÓN (no mueve el puntero ni ejecuta acciones) y sin la
rueda virtual. Usa la cámara real. Cada segundo anota RAM residente, CPU del
proceso (% de un núcleo, todos los hilos), FPS procesados y tiempo por
fotograma; al final resume y estima la tendencia de la RAM (MB/min) con una
regresión lineal sobre la parte estable (tras el calentamiento).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
os.environ.setdefault("GLOG_minloglevel", "2")

import numpy as np  # noqa: E402

from src.metricas import MedidorProceso, ram_mb  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--segundos", type=float, default=60.0)
    ap.add_argument("--calentamiento", type=float, default=10.0, help="segundos excluidos de la tendencia")
    ap.add_argument("--interfaz", action="store_true", help="incluir la ventana Qt (plataforma offscreen)")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--sin-reposo", action="store_true", help="desactivar el modo reposo (FPS completos sin mano)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    ram_inicio = ram_mb()
    from src import configuracion
    cfg = configuracion.cargar(RAIZ / "config.json", crear_si_falta=False)
    cfg.acciones.ejecutar = False
    cfg.scroll.alta_resolucion = False
    if args.sin_reposo:
        cfg.rendimiento.fps_reposo = 0

    medidor = MedidorProceso(1.0)
    filas: list[dict] = []
    estado = {"mano": 0, "n": 0, "err": None, "t0": time.monotonic()}

    def al_fotograma(frame, est, info):
        if info.camara == "ERROR":
            estado["err"] = info.detalle
        if frame is None or info.camara != "ACTIVA":
            return
        estado["n"] += 1
        estado["mano"] += est.mano is not None
        m = medidor.registrar(info.procesado_ms)
        if m is not None:
            filas.append({"t": round(time.monotonic() - estado["t0"], 1), "ram_mb": round(m.ram_mb, 1),
                          "cpu": round(m.cpu, 1), "fps": round(m.fps, 1),
                          "ms_fotograma": round(m.ms_fotograma, 2), "ms_max": round(m.ms_fotograma_max, 2),
                          "hilos": m.hilos, "con_mano": estado["mano"]})
            estado["mano"] = 0
            if len(filas) % 30 == 0:
                print(f"  t={filas[-1]['t']:.0f}s {m.texto}", flush=True)

    if args.interfaz:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from src import interfaz
        app = QApplication.instance() or QApplication([])
        v = interfaz.VentanaPrincipal(cfg, RAIZ / ".medicion-config.json")
        original = v.procesador.al_fotograma

        def doble(frame, est, info):
            original(frame, est, info)
            al_fotograma(frame, est, info)
        v.procesador.al_fotograma = doble
        v.show()
        fin = time.monotonic() + args.segundos
        while time.monotonic() < fin:
            app.processEvents()
            time.sleep(0.005)
        v.close()
        app.processEvents()
        proc = v.procesador
    else:
        from src.procesador import Procesador
        proc = Procesador(cfg, al_fotograma)
        proc.iniciar()
        time.sleep(args.segundos)
        proc.detener()

    estables = [f for f in filas if f["t"] >= args.calentamiento]
    res: dict = {"segundos": args.segundos, "interfaz": args.interfaz, "reposo": not args.sin_reposo,
                 "error_camara": estado["err"],
                 "ram_antes_de_importar_mb": round(ram_inicio, 1), "muestras": len(filas),
                 "fotogramas": estado["n"], "camara_liberada": not proc.camara.abierta}
    if estables:
        t = np.array([f["t"] for f in estables])
        ram = np.array([f["ram_mb"] for f in estables])
        pend = float(np.polyfit(t, ram, 1)[0]) * 60 if len(t) > 2 else 0.0
        ms = np.array([f["ms_fotograma"] for f in estables])
        res.update({
            "ram_mb": {"inicio": float(ram[0]), "final": float(ram[-1]), "max": float(ram.max()),
                       "tendencia_mb_por_min": round(pend, 3)},
            "cpu_pct_un_nucleo": {"media": round(float(np.mean([f["cpu"] for f in estables])), 1),
                                  "p95": round(float(np.percentile([f["cpu"] for f in estables], 95)), 1)},
            "fps": {"media": round(float(np.mean([f["fps"] for f in estables])), 1),
                    "min": round(float(np.min([f["fps"] for f in estables])), 1)},
            "ms_por_fotograma": {"media": round(float(ms.mean()), 2),
                                 "p95": round(float(np.percentile(ms, 95)), 2),
                                 "max": round(float(max(f["ms_max"] for f in estables)), 2)},
            "segundos_con_mano": sum(1 for f in estables if f["con_mano"]),
            "hilos": estables[-1]["hilos"],
        })
    texto = json.dumps(res, indent=2, ensure_ascii=False)
    print(texto)
    if args.json:
        args.json.write_text(json.dumps({"resumen": res, "muestras": filas}, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
