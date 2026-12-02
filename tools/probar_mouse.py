#!/usr/bin/env python3
"""Prueba guiada con la mano real de los dos modos del mouse (solo índice =
mover; índice + pulgar = clic con el cursor quieto). No forma parte de la
aplicación: no mueve el cursor ni hace clic.

    .venv/bin/python tools/probar_mouse.py
    .venv/bin/python tools/probar_mouse.py --salida pulgar.json

Usa la misma cadena que la aplicación (detector + MotorGestos) y, en cada
prueba, cuenta los fotogramas de cada modo (MOUSE_MOVE / MOUSE_CLICK /
MOUSE_DISABLED), los cambios de modo, los parpadeos del pulgar en pantalla,
los clics, cuánto se mueven en la imagen las puntas del
índice (8) y del pulgar (4) y cuánto se movería el cursor en pantalla.
Cierra la aplicación antes: la cámara solo admite un programa.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
os.environ.setdefault("GLOG_minloglevel", "2")

import numpy as np  # noqa: E402

from src import configuracion  # noqa: E402
from src.gestos import _largo_palma  # noqa: E402
from src.acciones import TipoAccion  # noqa: E402
from src.camara import Camara  # noqa: E402
from src.controlador import MotorGestos  # noqa: E402
from src.deteccion import DetectorManos  # noqa: E402

# (clave, instrucción, segundos). Entra primero en el modo clic con la «L».
PRUEBAS = [
    ("0_solo_indice", "SOLO EL ÍNDICE (pulgar recogido). Muévelo: el cursor se mueve.", 4),
    ("1_mover_pulgar", "Levanta el PULGAR («L») y muévelo SIN tocar el índice.", 6),
    ("2_acercar_lento", "Acerca el pulgar al índice MUY DESPACIO hasta tocar, y sepáralo. 2 veces (2 clics).", 10),
    ("3_acercar_rapido", "Junta y separa RÁPIDO las puntas 4 veces (4 clics).", 6),
    ("4_flexionar_pulgar", "FLEXIONANDO el pulgar, júntalo con el índice y separa. 3 veces (3 clics).", 9),
    ("5_flexionar_ambos", "Flexiona ÍNDICE y PULGAR a la vez hasta juntar las puntas, y separa. 3 veces (3 clics).", 9),
    ("6_mantener", "Junta las puntas y MANTENLAS juntas (1 clic).", 5),
    ("7_8_repetir", "Separa y vuelve a juntar 5 veces seguidas (5 clics).", 9),
]


def cuenta_atras(texto: str, segundos: int = 3) -> None:
    print(f"\n>>> {texto}")
    for i in range(segundos, 0, -1):
        print(f"    empieza en {i}…", end="\r", flush=True)
        time.sleep(1)
    print("    GRABANDO…           ", flush=True)


def rango(p: np.ndarray) -> float:
    """Recorrido robusto (p95 de la distancia a la mediana), en px."""
    if len(p) < 2:
        return 0.0
    return float(np.percentile(np.linalg.norm(p - np.median(p, axis=0), axis=1), 95))


def grabar(cam, det, motor: MotorGestos, segundos: float, t0: float) -> list[dict]:
    filas, n = [], 0
    fin = time.monotonic() + segundos
    while time.monotonic() < fin:
        dato = cam.ultimo(n, timeout=0.5)
        if dato is None:
            continue
        frame, t_cap, n = dato
        h, w = frame.shape[:2]
        manos = det.detectar(frame, int((t_cap - t0) * 1000))
        est, acciones = motor.procesar(t_cap - t0, manos, (w, h))
        m = est.mano
        filas.append({
            "t": round(t_cap - t0, 4),
            "gesto": est.gesto.value,
            "modo": est.modo_mouse,
            "pulgar_visible": "pulgar" in est.dedos,
            "l8": None if m is None else [round(float(v), 2) for v in m.puntos[8, :2]],
            "l4": None if m is None else [round(float(v), 2) for v in m.puntos[4, :2]],
            "cursor": None if est.puntero is None else [round(float(v), 1) for v in est.puntero.objetivo],
            "clic": est.clic.estado if est.clic is not None else None,
            "dist": None if est.clic is None else round(est.clic.distancia, 3),
            "ruido": None if est.clic is None else round(est.clic.ruido, 4),
            "fallo": None if est.clic is None else (est.clic.fallo, est.clic.t_fallo),
            # Última falange del pulgar / palma: valida FALANGE_PULGAR_MAX con tu mano.
            "falange": None if m is None else round(float(
                np.linalg.norm(m.mundo[4] - m.mundo[3]) / _largo_palma(m.mundo)), 3),
            "clics": sum(a.tipo == TipoAccion.CLIC_IZQUIERDO for a in acciones),
        })
    return filas


def resumen(clave: str, filas: list[dict]) -> dict:
    n = max(len(filas), 1)
    r = {"prueba": clave, "fotogramas": len(filas),
         "MOVE_%": round(100 * sum(f["modo"] == "MOUSE_MOVE" for f in filas) / n),
         "CLICK_%": round(100 * sum(f["modo"] == "MOUSE_CLICK" for f in filas) / n),
         "DISABLED_%": round(100 * sum(f["modo"] == "MOUSE_DISABLED" for f in filas) / n),
         "clics": sum(f["clics"] for f in filas),
         "cambios_de_modo": sum(a["modo"] != b["modo"] for a, b in zip(filas, filas[1:])),
         "parpadeos_pulgar": sum(a["pulgar_visible"] != b["pulgar_visible"] for a, b in zip(filas, filas[1:]))}
    # Intentos de clic fallidos (bajadas sin clic) y su motivo; ruido de la distancia.
    fallos = {f["fallo"] for f in filas if f.get("fallo") and f["fallo"][0]}
    r["intentos_fallidos"] = sorted(m for m, _ in fallos)
    dist = [f["dist"] for f in filas if f.get("dist") is not None]
    if dist:
        r["distancia_min_max"] = [min(dist), max(dist)]
    fal = [f["falange"] for f in filas if f.get("falange") is not None]
    if fal:
        r["falange_pulgar_p50_max"] = [round(float(np.median(fal)), 3), max(fal)]
    ruido = [f["ruido"] for f in filas if f.get("ruido") is not None]
    if ruido:
        r["ruido_sigma"] = ruido[-1]
    movidos = [f["cursor"] for f in filas if f["cursor"] is not None]
    r["cursor_px_pantalla"] = round(rango(np.array(movidos)), 1) if len(movidos) > 1 else 0.0
    con = [f for f in filas if f["l8"] is not None]
    if len(con) < 5:
        return r
    r["indice_8_px_imagen"] = round(rango(np.array([f["l8"] for f in con])), 1)
    r["pulgar_4_px_imagen"] = round(rango(np.array([f["l4"] for f in con])), 1)
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--salida", type=Path, help="guardar landmarks 4 y 8, modo y cursor (JSON, sin imágenes)")
    ap.add_argument("--solo", nargs="*", help="claves de las pruebas a ejecutar")
    args = ap.parse_args()
    cfg = configuracion.cargar(configuracion.RUTA_CONFIG, crear_si_falta=False)
    pruebas = [p for p in PRUEBAS if not args.solo or p[0] in args.solo]
    det = DetectorManos(cfg.deteccion, cfg.ruta_modelo())
    cam = Camara(cfg.camara)
    motor = MotorGestos(cfg)
    datos, resumenes = {}, []
    try:
        cam.iniciar_captura()
        print(f"Cámara {cam.resolucion[0]}x{cam.resolucion[1]}. Ponte frente a la cámara a tu distancia habitual.")
        t0 = time.monotonic()
        for clave, texto, seg in pruebas:
            cuenta_atras(texto)
            filas = grabar(cam, det, motor, seg, t0)
            datos[clave] = filas
            r = resumen(clave, filas)
            resumenes.append(r)
            print("    -> " + " · ".join(f"{k} {v}" for k, v in r.items() if k != "prueba"))
    except KeyboardInterrupt:
        print("\nInterrumpido.")
    finally:
        cam.liberar()
        det.cerrar()
    print("\nRESUMEN")
    print(json.dumps(resumenes, ensure_ascii=False, indent=1))
    if args.salida:
        args.salida.write_text(json.dumps({"resumen": resumenes, "datos": datos}, ensure_ascii=False))
        print(f"Datos guardados en {args.salida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
