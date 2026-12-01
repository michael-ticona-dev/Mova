"""Nodo de calibración personal (guiada, controlada y reversible).

No entrena ningún modelo ni cambia nada «a ciegas»: mide cómo mueves TÚ la
mano en cinco pasos cortos, propone valores para parámetros que ya existen
en config.json y solo se aplican si los aceptas. Se pueden deshacer
editando config.json o pulsando «Valores predeterminados».

Pasos (cada uno avanza solo mientras la postura pedida se reconoce):
  1. NEUTRAL         mano abierta quieta en tu posición natural (2,5 s)
                     -> temblor de la palma, velocidad en reposo
  2. ÍNDICE QUIETO   solo el índice, quieto (2 s)
                     -> temblor de la punta del índice
  3. ÁREA            con el índice, recorre el área cómoda (6 s)
                     -> área de la imagen que se mapea a la pantalla
  4. DESLIZAMIENTOS  mano abierta, 4 deslizamientos a tu ritmo (máx. 20 s)
                     -> velocidad y recorrido típicos
  5. VERTICAL        mano abierta, sube y baja cómodamente (5 s)
                     -> recorrido vertical cómodo (rango del scroll)

Valores derivados (siempre dentro de márgenes seguros):
  movimiento.velocidad_reposo, movimiento.velocidad_minima,
  movimiento.umbral_desplazamiento, scroll.zona_muerta, scroll.rango,
  puntero.area_*, puntero.zona_muerta_px, y el registro calibracion.*.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .configuracion import Configuracion
from .gestos import Gesto
from .puntero import PUNTA


@dataclass
class Paso:
    clave: str
    instruccion: str
    gesto: Gesto
    duracion: float            # s de muestras válidas necesarias
    maximo: float = 0.0        # s máximos (0 = sin límite); para DESLIZAMIENTOS


PASOS = (
    Paso("NEUTRAL", "Mano ABIERTA y QUIETA en tu posición natural", Gesto.MANO_ABIERTA, 2.5),
    Paso("INDICE_QUIETO", "Solo el ÍNDICE extendido, QUIETO", Gesto.INDICE, 2.0),
    Paso("AREA", "Con el ÍNDICE, recorre despacio el área cómoda (las 4 esquinas)", Gesto.INDICE, 6.0),
    Paso("DESLIZAMIENTOS", "Mano ABIERTA: 4 deslizamientos izquierda/derecha a tu ritmo",
         Gesto.MANO_ABIERTA, 0.0, 20.0),
    Paso("VERTICAL", "Mano ABIERTA: sube y baja la mano cómodamente", Gesto.MANO_ABIERTA, 5.0),
)
DESLIZAMIENTOS_NECESARIOS = 4


def _clip(v: float, lo: float, hi: float) -> float:
    return float(min(max(v, lo), hi))


@dataclass
class Muestras:
    palma_pos: list = field(default_factory=list)      # (x, y) px
    palma_tam: list = field(default_factory=list)
    vel_reposo: list = field(default_factory=list)     # palmas/s
    punta_quieta: list = field(default_factory=list)   # (x, y) normalizada
    punta_area: list = field(default_factory=list)
    picos: list = field(default_factory=list)          # palmas/s por deslizamiento
    recorridos: list = field(default_factory=list)     # palmas por deslizamiento
    vertical: list = field(default_factory=list)       # |dy| palmas desde la posición natural


class Calibrador:
    def __init__(self, ancho_pantalla: float = 1920.0):
        self.ancho_pantalla = ancho_pantalla
        self.indice = 0
        self.m = Muestras()
        self.t_valido = 0.0          # s acumulados de muestras válidas en el paso
        self.t_inicio_paso: float | None = None
        self._t_prev: float | None = None
        self._pos_prev: np.ndarray | None = None
        self._seg: dict | None = None     # deslizamiento en curso
        self.terminado = False
        self.aviso = ""

    # ------------------------------------------------------------- estado
    @property
    def paso(self) -> Paso | None:
        return PASOS[self.indice] if self.indice < len(PASOS) else None

    @property
    def progreso(self) -> float:
        p = self.paso
        if p is None:
            return 1.0
        if p.clave == "DESLIZAMIENTOS":
            return min(1.0, len(self.m.picos) / DESLIZAMIENTOS_NECESARIOS)
        return min(1.0, self.t_valido / p.duracion)

    @property
    def texto(self) -> str:
        p = self.paso
        if p is None:
            return "Calibración completa: revisa los valores y pulsa «Aplicar y guardar»"
        n = f"Paso {self.indice + 1}/{len(PASOS)}: {p.instruccion}"
        if p.clave == "DESLIZAMIENTOS":
            n += f" ({len(self.m.picos)}/{DESLIZAMIENTOS_NECESARIOS})"
        return n + (f" — {self.aviso}" if self.aviso else "")

    def _siguiente(self, t: float) -> None:
        self.indice += 1
        self.t_valido = 0.0
        self.t_inicio_paso = t
        self._seg = None
        if self.indice >= len(PASOS):
            self.terminado = True

    # ---------------------------------------------------------- alimentar
    def alimentar(self, t: float, est, tamano: tuple[int, int]) -> None:
        """Una muestra por fotograma (EstadoMotor del motor de gestos)."""
        p = self.paso
        if p is None:
            return
        if self.t_inicio_paso is None:
            self.t_inicio_paso = t
        dt = 0.0 if self._t_prev is None else min(max(t - self._t_prev, 0.0), 0.1)
        self._t_prev = t
        mano = est.mano
        if mano is None or est.gesto != p.gesto:
            self.aviso = "esperando la postura indicada"
            self._pos_prev = None
            self._seg = None
            if p.maximo and t - self.t_inicio_paso > p.maximo:
                self._siguiente(t)
            return
        self.aviso = ""
        w, h = tamano
        palma = max(float(est.palma or mano.tamano_palma), 1.0)
        pos = est.ejes.pos if est.ejes is not None else mano.centro_palma
        punta = np.array([mano.puntos[PUNTA, 0] / w, mano.puntos[PUNTA, 1] / h])

        if p.clave == "NEUTRAL":
            self.m.palma_pos.append(np.asarray(pos, float))
            self.m.palma_tam.append(palma)
            self.m.vel_reposo.append(float(est.velocidad))
        elif p.clave == "INDICE_QUIETO":
            self.m.punta_quieta.append(punta)
        elif p.clave == "AREA":
            self.m.punta_area.append(punta)
        elif p.clave == "DESLIZAMIENTOS":
            self._deslizamientos(t, dt, np.asarray(pos, float), palma)
        elif p.clave == "VERTICAL" and self.m.palma_pos:
            neutral = np.mean(self.m.palma_pos, axis=0)
            self.m.vertical.append(abs(float(pos[1] - neutral[1])) / palma)

        self.t_valido += dt
        if p.clave == "DESLIZAMIENTOS":
            if len(self.m.picos) >= DESLIZAMIENTOS_NECESARIOS or t - self.t_inicio_paso > p.maximo:
                self._siguiente(t)
        elif self.t_valido >= p.duracion:
            self._siguiente(t)

    def _deslizamientos(self, t: float, dt: float, pos: np.ndarray, palma: float) -> None:
        prev, self._pos_prev = self._pos_prev, pos
        if prev is None or dt <= 0:
            return
        vx = (pos[0] - prev[0]) / dt / palma
        if self._seg is None:
            if abs(vx) > 1.2:
                self._seg = {"t0": t, "x0": prev[0], "pico": abs(vx), "signo": np.sign(vx)}
            return
        seg = self._seg
        if np.sign(vx) == seg["signo"] and abs(vx) > 0.6:
            seg["pico"] = max(seg["pico"], abs(vx))
            return
        recorrido = abs(pos[0] - seg["x0"]) / palma
        if recorrido >= 0.6 and t - seg["t0"] <= 1.2:
            self.m.picos.append(seg["pico"])
            self.m.recorridos.append(recorrido)
        self._seg = None

    # ----------------------------------------------------------- resultado
    def proponer(self) -> dict[str, float]:
        """Valores nuevos (ruta -> valor) a partir de lo medido. Solo incluye
        los parámetros con muestras suficientes."""
        m, r = self.m, {}
        if len(m.palma_pos) >= 20:
            pos = np.array(m.palma_pos)
            tam = float(np.median(m.palma_tam))
            ruido = float(np.max(np.std(pos, axis=0))) / tam
            r["calibracion.ruido_palma"] = round(ruido, 4)
            r["scroll.zona_muerta"] = round(_clip(8.0 * ruido, 0.35, 0.9), 2)
            reposo = float(np.percentile(m.vel_reposo, 95))
            r["movimiento.velocidad_reposo"] = round(_clip(2.5 * reposo, 0.6, 1.6), 2)
        area = None
        if len(m.punta_area) >= 30:
            a = np.array(m.punta_area)
            x0, x1 = np.percentile(a[:, 0], [3, 97])
            y0, y1 = np.percentile(a[:, 1], [3, 97])
            area = []
            for lo, hi in ((x0, x1), (y0, y1)):
                c, mitad = (lo + hi) / 2, max((hi - lo) / 2 * 0.92, 0.125)   # algo dentro del extremo
                area += [_clip(c - mitad, 0.0, 0.9), _clip(c + mitad, 0.1, 1.0)]
            r["puntero.area_x_min"], r["puntero.area_x_max"] = round(area[0], 3), round(area[1], 3)
            r["puntero.area_y_min"], r["puntero.area_y_max"] = round(area[2], 3), round(area[3], 3)
        if len(m.punta_quieta) >= 20:
            q = np.array(m.punta_quieta)
            ruido_i = float(np.max(np.std(q, axis=0)))
            r["calibracion.ruido_indice"] = round(ruido_i, 5)
            ancho_area = (area[1] - area[0]) if area else 0.64
            px = ruido_i / ancho_area * self.ancho_pantalla
            r["puntero.zona_muerta_px"] = round(_clip(2.5 * px, 1.5, 12.0), 1)
        if len(m.picos) >= 2:
            pico = float(np.median(m.picos))
            rec = float(np.median(m.recorridos))
            r["calibracion.velocidad_pico"] = round(pico, 2)
            r["calibracion.recorrido"] = round(rec, 2)
            r["movimiento.velocidad_minima"] = round(_clip(0.45 * pico, 1.5, 4.5), 2)
            r["movimiento.umbral_desplazamiento"] = round(_clip(0.5 * rec, 0.7, 1.6), 2)
        if len(m.vertical) >= 30:
            comodo = float(np.percentile(m.vertical, 90))
            zona = r.get("scroll.zona_muerta", 0.5)
            r["scroll.rango"] = round(_clip(0.9 * (comodo - zona), 0.6, 2.5), 2)
        return r

    @staticmethod
    def aplicar(cfg: Configuracion, valores: dict[str, float]) -> list[tuple[str, object, object]]:
        """Escribe los valores en la configuración. Devuelve (ruta, antes, después)."""
        cambios = []
        for ruta, v in valores.items():
            seccion, clave = ruta.split(".")
            obj = getattr(cfg, seccion)
            antes = getattr(obj, clave)
            setattr(obj, clave, type(antes)(v))
            cambios.append((ruta, antes, getattr(obj, clave)))
        cfg.calibracion.fecha = time.strftime("%Y-%m-%d %H:%M")
        return cambios
