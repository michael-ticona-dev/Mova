#!/usr/bin/env python3
"""Prueba REAL del clic de pinza: 30 intentos (6 tipos x 5) con tu mano.

    .venv/bin/python tools/probar_clic.py                  # prueba guiada (cámara)
    .venv/bin/python tools/probar_clic.py --repetir prueba_clic.npz   # repetir sin cámara

Usa la misma cadena que la aplicación (detector + MotorGestos con tu
config.json), pero NO hace clics ni mueve el cursor. Por cada tipo de pinza
cuenta los clics detectados y los intentos perdidos, y para cada intento
perdido dice en qué falló (no entró en el modo clic, no bajó del umbral,
postura, cooldown...). Mide la latencia del clic, los FPS reales y el tiempo
de proceso por fotograma.

Guarda los landmarks crudos (sin imágenes, ~2 MB) en `--guardar`: con
`--repetir` se vuelve a analizar la misma sesión con el código y la
configuración actuales, sin repetir la prueba.
Cierra antes la aplicación: la cámara solo admite un programa.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
os.environ.setdefault("GLOG_minloglevel", "2")

import numpy as np  # noqa: E402

from src import configuracion  # noqa: E402
from src.acciones import TipoAccion  # noqa: E402
from src.controlador import MotorGestos  # noqa: E402
from src.deteccion import Mano  # noqa: E402

INTENTOS = 5
# (clave, instrucción, segundos)
PRUEBAS = [
    ("lenta", "Pinza LENTA: junta las puntas despacio (~1 s), sepáralas.", 22),
    ("rapida", "Pinza RÁPIDA: junta y separa las puntas de golpe.", 12),
    ("suave", "Pinza SUAVE: acerca las puntas hasta casi tocarse, sin apretar.", 15),
    ("pulgar_flexionado", "Con el PULGAR FLEXIONADO, llévalo a la punta del índice.", 15),
    ("indice_flexionado", "Con el ÍNDICE FLEXIONADO, llévalo a la punta del pulgar.", 15),
    ("ambos_flexionados", "Flexiona ÍNDICE y PULGAR a la vez hasta juntar las puntas.", 15),
]
# Un intento visible = la distancia (cruda, mediana de 3) baja de
# INTENTO_BAJO después de haber estado por encima de INTENTO_ALTO.
INTENTO_BAJO = 0.50
INTENTO_ALTO = 0.60


def cuenta_atras(texto: str, segundos: int = 3) -> None:
    print(f"\n>>> {texto}\n    {INTENTOS} veces. Entre una y otra puedes volver a «solo índice» o quedarte en la «L».")
    for i in range(segundos, 0, -1):
        print(f"    empieza en {i}…", end="\r", flush=True)
        time.sleep(1)
    print("    ¡YA!                ", flush=True)


# ------------------------------------------------------------- grabación

def grabar(cam, det, segundos: float, t0: float, motor: MotorGestos) -> dict:
    """Landmarks crudos de cada fotograma (y el clic en vivo, para avisar)."""
    t, pres, pts, mun, lado, punt, dentro, proc = [], [], [], [], [], [], [], []
    n, fin, tam, clics = 0, time.monotonic() + segundos, (640, 480), 0
    while time.monotonic() < fin:
        dato = cam.ultimo(n, timeout=0.5)
        if dato is None:
            continue
        frame, t_cap, n = dato
        h, w = frame.shape[:2]
        tam = (w, h)
        c0 = time.perf_counter()
        manos = det.detectar(frame, int((t_cap - t0) * 1000))
        _, acciones = motor.procesar(t_cap - t0, manos, tam)
        proc.append((time.perf_counter() - c0) * 1000)
        if any(a.tipo == TipoAccion.CLIC_IZQUIERDO for a in acciones):
            clics += 1
            print(f"    clic {clics}", flush=True)
        t.append(t_cap - t0)
        m = manos[0] if manos else None
        pres.append(m is not None)
        pts.append(m.puntos if m is not None else np.zeros((21, 3)))
        mun.append(m.mundo if m is not None and m.mundo is not None else np.zeros((21, 3)))
        lado.append(m.lateralidad if m is not None else "")
        punt.append(m.puntuacion if m is not None else 0.0)
        dentro.append(m.dentro if m is not None else 0.0)
    return {"t": np.array(t), "presente": np.array(pres), "puntos": np.array(pts, np.float32),
            "mundo": np.array(mun, np.float32), "lado": np.array(lado), "puntuacion": np.array(punt),
            "dentro": np.array(dentro), "proceso_ms": np.array(proc), "tamano": np.array(tam)}


# ------------------------------------------------------------- análisis

def reproducir(g: dict, motor: MotorGestos) -> list[dict]:
    """Pasa la grabación por el motor actual: una fila por fotograma."""
    filas, tam = [], tuple(int(x) for x in g["tamano"])
    for i, t in enumerate(g["t"]):
        manos = []
        if g["presente"][i]:
            mundo = g["mundo"][i].astype(float)
            manos = [Mano(puntos=g["puntos"][i].astype(float), lateralidad=str(g["lado"][i]),
                          puntuacion=float(g["puntuacion"][i]),
                          mundo=mundo if np.any(mundo) else None, dentro=float(g["dentro"][i]))]
        est, acciones = motor.procesar(float(t), manos, tam)
        lc, d = est.clic, est.estado_dedos
        filas.append({
            "t": float(t), "mano": bool(manos), "modo": est.modo_mouse, "gesto": est.gesto.value,
            "cruda": None if d is None or not manos else float(d.pinza),
            "umbral": None if lc is None else lc.umbral,
            "fallo": None if lc is None else lc.fallo,
            "clic": any(a.tipo == TipoAccion.CLIC_IZQUIERDO for a in acciones),
        })
    return filas


def intentos(filas: list[dict]) -> list[tuple[int, int]]:
    """Tramos [inicio, fin] en que las puntas se juntan (intentos visibles)."""
    d = np.array([np.nan if f["cruda"] is None else f["cruda"] for f in filas])
    med = np.array([np.nanmedian(d[max(0, i - 1):i + 2]) if np.any(~np.isnan(d[max(0, i - 1):i + 2]))
                    else np.nan for i in range(len(d))])
    tramos, dentro, ini, alto = [], False, 0, False
    for i, x in enumerate(med):
        if np.isnan(x):
            continue
        if not dentro:
            alto = alto or x >= INTENTO_ALTO
            if alto and x < INTENTO_BAJO:
                dentro, ini = True, i
        elif x >= INTENTO_ALTO:
            tramos.append((ini, i))
            dentro, alto = False, True
    if dentro:
        tramos.append((ini, len(med) - 1))
    return tramos


def analizar(clave: str, filas: list[dict], cierre: float, proceso_ms: np.ndarray) -> dict:
    clic_idx = [i for i, f in enumerate(filas) if f["clic"]]
    tramos = intentos(filas)
    lat, perdidos, en_tramo = [], [], set()
    for a, b in tramos:
        dentro = [i for i in clic_idx if a - 2 <= i <= b + 2]
        en_tramo.update(dentro)
        cruces = [i for i in range(a, b + 1) if filas[i]["cruda"] is not None and filas[i]["cruda"] <= cierre]
        if dentro:
            if cruces:     # desde que las puntas pasan el umbral hasta el clic (negativo = antes)
                lat.append((filas[dentro[0]]["t"] - filas[cruces[0]]["t"]) * 1000)
            continue
        tr = filas[a:b + 1]
        dmin = min(f["cruda"] for f in tr if f["cruda"] is not None)
        modos = {f["modo"] for f in tr}
        if "MOUSE_CLICK" not in modos:
            motivo = f"no entró en el modo clic (modos {sorted(modos)}, gestos {sorted({f['gesto'] for f in tr})})"
        else:
            # El detector anota el motivo al reabrir: el primero nuevo tras el intento.
            previo = filas[a - 1].get("fallo") if a > 0 else None
            fallos = [f["fallo"] for f in filas[a:b + 15] if f.get("fallo") and f["fallo"] != previo]
            motivo = fallos[0] if fallos else f"distancia mínima {dmin:.2f} (umbral {cierre:.2f})"
        perdidos.append(f"t={tr[0]['t']:.1f}s mín {dmin:.2f}: {motivo}")
    n = len(filas)
    dur = filas[-1]["t"] - filas[0]["t"] if n > 1 else 0.0
    r = {"prueba": clave, "esperados": INTENTOS, "clics": len(clic_idx), "intentos_vistos": len(tramos),
         "detectados": min(len(clic_idx), INTENTOS),
         "perdidos": max(0, INTENTOS - len(clic_idx)),
         "clics_fuera_de_un_intento": len(set(clic_idx) - en_tramo),
         "fps": round((n - 1) / dur, 1) if dur > 0 else 0.0,
         "con_mano_%": round(100 * sum(f["mano"] for f in filas) / max(n, 1))}
    if lat:
        r["latencia_ms_p50_max"] = [round(float(np.median(lat))), round(float(max(lat)))]
    if len(proceso_ms):
        r["proceso_ms_p50_p95"] = [round(float(np.percentile(proceso_ms, 50)), 1),
                                   round(float(np.percentile(proceso_ms, 95)), 1)]
    r["motivos_perdidos"] = perdidos
    return r


def informe(sesion: dict[str, dict], cfg) -> None:
    motor = MotorGestos(cfg)          # una sesión continua, como en la aplicación
    tot_d = tot_e = 0
    print(f"\nUmbral de cierre {cfg.clic.cierre:.2f} palmas · sensibilidad {cfg.clic.sensibilidad}")
    for clave, _, _ in PRUEBAS:
        if clave not in sesion:
            continue
        g = sesion[clave]
        r = analizar(clave, reproducir(g, motor), cfg.clic.cierre, g.get("proceso_ms", np.array([])))
        tot_d += r["detectados"]
        tot_e += r["esperados"]
        motivos = r.pop("motivos_perdidos")
        print(f"\n{clave:18s} " + " · ".join(f"{k} {v}" for k, v in r.items() if k != "prueba"))
        for m in motivos:
            print(f"    perdido: {m}")
    if tot_e:
        print(f"\nTOTAL: {tot_d}/{tot_e} clics detectados ({100 * tot_d / tot_e:.0f} %), {tot_e - tot_d} perdidos")


def guardar(ruta: Path, sesion: dict[str, dict]) -> None:
    plano = {f"{clave}__{k}": v for clave, g in sesion.items() for k, v in g.items()}
    np.savez_compressed(ruta, **plano)


def cargar(ruta: Path) -> dict[str, dict]:
    z = np.load(ruta, allow_pickle=False)
    sesion: dict[str, dict] = {}
    for k in z.files:
        clave, campo = k.split("__", 1)
        sesion.setdefault(clave, {})[campo] = z[k]
    return sesion


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--guardar", type=Path, default=Path("prueba_clic.npz"), help="landmarks grabados (npz)")
    ap.add_argument("--repetir", type=Path, help="analizar una grabación anterior sin cámara")
    ap.add_argument("--solo", nargs="*", help="claves de las pruebas a ejecutar")
    args = ap.parse_args()
    cfg = configuracion.cargar(configuracion.RUTA_CONFIG, crear_si_falta=False)
    if args.repetir:
        informe(cargar(args.repetir), cfg)
        return 0
    from src.camara import Camara
    from src.deteccion import DetectorManos
    det = DetectorManos(cfg.deteccion, cfg.ruta_modelo())
    cam = Camara(cfg.camara)
    motor = MotorGestos(cfg)
    sesion: dict[str, dict] = {}
    try:
        cam.iniciar_captura()
        print(f"Cámara {cam.resolucion[0]}x{cam.resolucion[1]}. Empieza con SOLO EL ÍNDICE levantado, "
              "a tu distancia habitual.")
        t0 = time.monotonic()
        for clave, texto, seg in PRUEBAS:
            if args.solo and clave not in args.solo:
                continue
            cuenta_atras(texto)
            sesion[clave] = grabar(cam, det, seg, t0, motor)
    except KeyboardInterrupt:
        print("\nInterrumpido.")
    finally:
        cam.liberar()
        det.cerrar()
    if sesion:
        guardar(args.guardar, sesion)
        print(f"\nLandmarks guardados en {args.guardar} (repetir el análisis: --repetir {args.guardar})")
        informe(sesion, cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
