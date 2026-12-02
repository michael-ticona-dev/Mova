#!/usr/bin/env python3
"""Prueba guiada con la mano real (no forma parte de la aplicación).

    .venv/bin/python tools/probar_posturas.py
    .venv/bin/python tools/probar_posturas.py --salida posturas.json

Pide cada postura en la terminal, la registra unos segundos y resume qué
reconoció el clasificador fotograma a fotograma (y el gesto ya estabilizado).
No mueve el puntero ni ejecuta acciones. No guarda imágenes: con --salida
guarda solo los landmarks y las medidas, útiles para ajustar umbrales y
convertirlos en pruebas de regresión.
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
from src.camara import Camara  # noqa: E402
from src.deteccion import DetectorManos, seleccionar_mano  # noqa: E402
from src.gestos import AnalizadorPostura, Estabilizador, Gesto, medidas_pulgar_completas  # noqa: E402

# (clave, instrucción, gesto esperado, segundos)
PRUEBAS = [
    ("indice", "Levanta SOLO el ÍNDICE (pulgar recogido o relajado). Muévelo despacio.", Gesto.INDICE, 5),
    ("indice_pulgar_suelto", "SOLO el ÍNDICE con el pulgar LIGERAMENTE separado, natural.", Gesto.INDICE, 5),
    ("indice_rapido", "SOLO el ÍNDICE moviéndolo RÁPIDO a izquierda y derecha, y arriba y abajo.", Gesto.INDICE, 6),
    ("indice_giros", "SOLO el ÍNDICE girando un poco la muñeca y acercando/alejando la mano.", Gesto.INDICE, 6),
    ("pistola", "ÍNDICE y PULGAR claramente fuera (forma de «L» / pistola).", Gesto.INDICE, 5),
    ("pinza", "ÍNDICE y PULGAR en «L»: JUNTA y SEPARA las puntas varias veces (clic).", Gesto.INDICE, 6),
    ("pulgar_arriba", "PULGAR ARRIBA (puño con el pulgar hacia arriba).", Gesto.PULGAR_ARRIBA, 4),
    ("pulgar_arriba_girado", "PULGAR ARRIBA girando la muñeca y moviendo la mano.", Gesto.PULGAR_ARRIBA, 5),
    ("puno_pulgar_lateral", "PUÑO con el PULGAR extendido hacia un LADO (no hacia arriba).", Gesto.PUNO, 4),
    ("abierta_pulgar_natural", "MANO ABIERTA con el pulgar en su posición NATURAL (sin forzarlo).",
     Gesto.MANO_ABIERTA, 4),
    ("abierta_pulgar_camara", "MANO ABIERTA con el pulgar SEPARADO hacia la cámara.", Gesto.MANO_ABIERTA, 4),
    ("abierta_girada", "MANO ABIERTA girándola e inclinándola despacio.", Gesto.MANO_ABIERTA, 6),
    ("puno", "PUÑO cerrado.", Gesto.PUNO, 4),
    ("abierta", "MANO ABIERTA (cinco dedos).", Gesto.MANO_ABIERTA, 4),
    ("dos", "DOS DEDOS (índice y medio).", Gesto.DOS_DEDOS, 4),
    ("recuperacion", "Muestra el ÍNDICE, SACA la mano del encuadre ~1 s y vuelve a mostrar el ÍNDICE.", Gesto.INDICE, 6),
]


def cuenta_atras(texto: str, segundos: int = 3) -> None:
    print(f"\n>>> {texto}")
    for i in range(segundos, 0, -1):
        print(f"    empieza en {i}…", end="\r", flush=True)
        time.sleep(1)
    print("    GRABANDO…           ", flush=True)


def grabar(cam: Camara, det: DetectorManos, cfg, segundos: float, t0: float) -> list[dict]:
    postura = AnalizadorPostura(exigir_pulgar=cfg.deteccion.exigir_pulgar,
                                visibilidad_minima=cfg.deteccion.visibilidad_minima)
    estab = Estabilizador(cfg.seguimiento.frames_estabilizacion)
    filas, n, previa = [], 0, None
    fin = time.monotonic() + segundos
    while time.monotonic() < fin:
        dato = cam.ultimo(n, timeout=0.5)
        if dato is None:
            continue
        frame, t_cap, n = dato
        manos = det.detectar(frame, int((t_cap - t0) * 1000))
        mano = seleccionar_mano(manos, cfg.deteccion.mano_preferida, previa)
        fila = {"t": round(t_cap - t0, 4), "inferencia_ms": round(det.inferencia_ms, 1), "mano": mano is not None}
        if mano is None:
            fila["gesto"] = Gesto.NINGUNO.value
            fila["estable"] = estab.actualizar(Gesto.NINGUNO).value
        else:
            previa = mano.centro_palma
            g, d = postura.analizar(mano, frame.shape[0])
            mp = medidas_pulgar_completas(mano.puntos_3d)
            fila.update(gesto=g.value, estable=estab.actualizar(g).value, dedos=d.nombres,
                        puntuacion=[round(x, 3) for x in d.puntuacion],
                        pulgar={"rectitud": round(mp.rectitud, 1), "separacion": round(mp.separacion, 3),
                                "abduccion": round(mp.abduccion, 1), "direccion": round(mp.direccion, 3),
                                "lejania": round(mp.lejania, 3), "elevacion": round(mp.elevacion, 1),
                                "cuerda": round(mp.cuerda, 3), "fuera": round(d.pulgar_fuera, 3),
                                "extendido": d.extendidos[0]},
                        pinza=round(d.pinza, 3), alcance_indice=round(d.alcance_indice, 3),
                        puntos=np.round(mano.puntos, 2).tolist(),
                        mundo=None if mano.mundo is None else np.round(mano.mundo, 5).tolist(),
                        lado=mano.lateralidad, confianza=round(mano.puntuacion, 3), dentro=round(mano.dentro, 3))
        filas.append(fila)
    return filas


def resumen(clave: str, esperado: Gesto, filas: list[dict]) -> dict:
    n = len(filas)
    con_mano = [f for f in filas if f["mano"]]
    ok_crudo = sum(f["gesto"] == esperado.value for f in filas)
    ok_estable = sum(f["estable"] == esperado.value for f in filas)
    # Hueco más largo sin el gesto esperado (estable), en ms, una vez reconocido por primera vez
    hueco, inicio, primero = 0.0, None, None
    for f in filas:
        bien = f["estable"] == esperado.value
        if bien and primero is None:
            primero = f["t"]
        if primero is None:
            continue
        if not bien and inicio is None:
            inicio = f["t"]
        elif bien and inicio is not None:
            hueco = max(hueco, f["t"] - inicio)
            inicio = None
    otros: dict[str, int] = {}
    for f in filas:
        if f["gesto"] != esperado.value:
            otros[f["gesto"]] = otros.get(f["gesto"], 0) + 1
    pul = [f["puntuacion"][0] for f in con_mano]
    ext = [f["pulgar"]["extendido"] for f in con_mano]
    r = {"prueba": clave, "esperado": esperado.value, "fotogramas": n,
         "fps": round(n / max(filas[-1]["t"] - filas[0]["t"], 1e-3), 1) if n > 1 else 0,
         "mano_detectada_%": round(100 * len(con_mano) / max(n, 1)),
         "acierto_fotograma_%": round(100 * ok_crudo / max(n, 1)),
         "acierto_estable_%": round(100 * ok_estable / max(n, 1)),
         "hueco_max_ms": round(hueco * 1000), "otras_lecturas": otros}
    if pul:
        r["pulgar_puntuacion_p5_p50_p95"] = [round(float(np.percentile(pul, q)), 2) for q in (5, 50, 95)]
        r["pulgar_levantado_%"] = round(100 * sum(ext) / len(ext))
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--salida", type=Path, help="guardar landmarks y medidas (JSON, sin imágenes)")
    ap.add_argument("--solo", nargs="*", help="claves de las pruebas a ejecutar")
    args = ap.parse_args()
    cfg = configuracion.cargar(configuracion.RUTA_CONFIG, crear_si_falta=False)
    pruebas = [p for p in PRUEBAS if not args.solo or p[0] in args.solo]
    det = DetectorManos(cfg.deteccion, cfg.ruta_modelo())
    cam = Camara(cfg.camara)
    datos, resumenes = {}, []
    try:
        cam.iniciar_captura()
        print(f"Cámara {cam.resolucion[0]}x{cam.resolucion[1]}. Ponte frente a la cámara a tu distancia habitual.")
        t0 = time.monotonic()
        for clave, texto, esperado, seg in pruebas:
            cuenta_atras(texto)
            filas = grabar(cam, det, cfg, seg, t0)
            datos[clave] = {"esperado": esperado.value, "fotogramas": filas}
            r = resumen(clave, esperado, filas)
            resumenes.append(r)
            print(f"    -> estable {r['acierto_estable_%']} % · fotograma {r['acierto_fotograma_%']} % · "
                  f"mano {r['mano_detectada_%']} % · hueco máx. {r['hueco_max_ms']} ms · otras {r['otras_lecturas']}")
    except KeyboardInterrupt:
        print("\nInterrumpido.")
    finally:
        cam.liberar()
        det.cerrar()
    print("\nRESUMEN")
    print(json.dumps(resumenes, ensure_ascii=False, indent=1))
    if args.salida:
        args.salida.write_text(json.dumps({"resolucion": cam.resolucion, "resumen": resumenes, "datos": datos},
                                          ensure_ascii=False))
        print(f"Datos guardados en {args.salida} (solo landmarks, sin imágenes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
