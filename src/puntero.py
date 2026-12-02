"""MÓDULO A — movimiento del cursor (lógica pura): punta del índice -> posición
en pantalla.

ÚNICA fuente de coordenadas del cursor: el landmark 8 (INDEX_FINGER_TIP).
Nunca otro landmark, ni el pulgar, ni promedios, ni un punto que cambie según
el gesto o la cantidad de dedos. El clic de pinza (clic.py, módulo B) no
recibe ni modifica nada de aquí.

Cadena, en cada fotograma de la cámara (30 Hz):
  1. Posición normalizada de la punta del índice (0..1, imagen ya espejada;
     se corrige si la cámara no espeja o si `invertir_x`).
  2. Filtro One Euro adaptativo: en reposo corta casi todo el temblor; al
     moverse rápido apenas añade retraso.
  3. Zona muerta «pegajosa»: mientras el dedo se mueve menos que
     `zona_muerta_px` (en píxeles de pantalla) desde el último objetivo, el
     objetivo no cambia. Elimina la vibración del cursor con el dedo quieto.
  4. Mapeo del área calibrada de la imagen a la pantalla completa, con la
     sensibilidad (área más pequeña = menos recorrido), y recorte a los
     límites del monitor.
El resultado es un OBJETIVO. El hilo de salida (salida_continua.py) mueve
el cursor hacia él a 120 Hz con un muelle amortiguado, velocidad y
aceleración limitadas: así el movimiento es continuo entre fotogramas y no
hay saltos al entrar, al salir ni al recuperar el seguimiento.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .configuracion import ConfigPuntero
from .deteccion import INDICE, Mano
from .movimiento import OneEuro

PUNTA = INDICE[3]          # landmark 8: la única entrada del cursor


@dataclass
class Pantalla:
    x: float = 0.0
    y: float = 0.0
    ancho: float = 1920.0
    alto: float = 1080.0

    def recortar(self, p: np.ndarray) -> np.ndarray:
        return np.array([min(max(p[0], self.x), self.x + self.ancho - 1),
                         min(max(p[1], self.y), self.y + self.alto - 1)])


@dataclass
class LecturaPuntero:
    punta_px: np.ndarray         # punta del índice en la imagen (px)
    punta_norm: np.ndarray       # 0..1 filtrada
    objetivo: np.ndarray         # px de pantalla (global)
    corte_hz: float              # frecuencia de corte actual del filtro (estado del filtrado)
    en_reposo: bool              # la zona muerta está reteniendo el objetivo


class MapeadorPuntero:
    def __init__(self, cfg: ConfigPuntero, espejo: bool = True):
        self.cfg = cfg
        self.espejo = espejo
        self.pantalla = Pantalla()
        self.filtro = OneEuro(cfg.filtro_min_cutoff, cfg.filtro_beta)
        self.reiniciar()

    def reiniciar(self) -> None:
        """Al dejar el gesto o perder la mano: la siguiente muestra empieza de cero
        (el hilo de salida se encarga de que el cursor no salte)."""
        self.filtro.reiniciar()
        self.objetivo: np.ndarray | None = None
        self.ultima: LecturaPuntero | None = None

    def area(self) -> tuple[float, float, float, float]:
        """Área de la imagen mapeada a la pantalla, escalada por la sensibilidad."""
        c = self.cfg
        cx, cy = (c.area_x_min + c.area_x_max) / 2, (c.area_y_min + c.area_y_max) / 2
        sx = (c.area_x_max - c.area_x_min) / 2 / c.sensibilidad
        sy = (c.area_y_max - c.area_y_min) / 2 / c.sensibilidad
        return cx - sx, cy - sy, cx + sx, cy + sy

    def a_pantalla(self, n: np.ndarray) -> np.ndarray:
        x0, y0, x1, y1 = self.area()
        u = np.clip([(n[0] - x0) / (x1 - x0), (n[1] - y0) / (y1 - y0)], 0.0, 1.0)
        p = self.pantalla
        return p.recortar(np.array([p.x + u[0] * (p.ancho - 1), p.y + u[1] * (p.alto - 1)]))

    def actualizar(self, t: float, mano: Mano, tamano: tuple[int, int]) -> LecturaPuntero:
        c = self.cfg
        self.filtro.min_cutoff, self.filtro.beta = c.filtro_min_cutoff, c.filtro_beta
        w, h = tamano
        punta = mano.puntos[PUNTA, :2].astype(float)
        n = np.array([punta[0] / w, punta[1] / h])
        if (not self.espejo) != c.invertir_x:
            n[0] = 1.0 - n[0]
        nf = self.filtro(t, n)
        crudo = self.a_pantalla(nf)
        reposo = False
        if self.objetivo is None:
            self.objetivo = crudo
        else:
            d = float(np.linalg.norm(crudo - self.objetivo))
            if d <= c.zona_muerta_px:
                reposo = True                      # vibración: se mantiene el objetivo
            else:
                # Sale de la zona muerta sin escalón: avanza solo lo que excede el radio
                self.objetivo = self.objetivo + (crudo - self.objetivo) * (1 - c.zona_muerta_px / d)
        self.ultima = LecturaPuntero(punta, nf, self.objetivo.copy(), self.filtro.corte, reposo)
        return self.ultima
