"""Análisis del movimiento de la mano: suavizado, velocidad y detección de
deslizamientos / scroll con máquina de estados.

Unidades: las posiciones están en píxeles, pero todos los umbrales se expresan
en "palmas" (longitud muñeca -> nudillo medio), así un gesto requiere el mismo
recorrido físico con la mano cerca o lejos de la cámara.

Estados:
  NEUTRAL            la mano está en reposo o iniciando un movimiento; se
                     puede disparar UN deslizamiento.
  ESPERANDO_NEUTRAL  tras una acción: se ignora todo movimiento (incluido el
                     regreso de la mano) hasta que pasa el cooldown y la mano
                     queda quieta cerca del punto de partida (o quieta un rato
                     largo en cualquier sitio).
Así, mover la mano a la derecha produce exactamente un evento.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import Enum

import numpy as np

from .configuracion import ConfigMovimiento, ConfigScroll


class OneEuro:
    """Filtro One Euro (Casiez et al. 2012): suaviza mucho en reposo (quita el
    temblor) y poco en movimientos rápidos (sin retraso perceptible)."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.01, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x: np.ndarray | None = None
        self._dx: np.ndarray | None = None
        self._t: float | None = None
        self.corte = min_cutoff        # frecuencia de corte usada en la última muestra (Hz)

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, t: float, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self._x is None or self._t is None or t <= self._t:
            self._x, self._dx, self._t = x.copy(), np.zeros_like(x), t
            return x.copy()
        dt = t - self._t
        dx = (x - self._x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self._dx = a_d * dx + (1 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self._dx))
        self.corte = cutoff
        a = self._alpha(cutoff, dt)
        self._x = a * x + (1 - a) * self._x
        self._t = t
        return self._x.copy()

    def reiniciar(self) -> None:
        self._x = self._dx = self._t = None
        self.corte = self.min_cutoff


class EstadoMov(str, Enum):
    NEUTRAL = "NEUTRAL"
    ESPERANDO_NEUTRAL = "ESPERANDO NEUTRAL"


@dataclass
class Evento:
    tipo: str          # "deslizamiento" | "scroll"
    direccion: str     # "izquierda" | "derecha" | "arriba" | "abajo"
    clics: int = 0     # solo scroll


class AnalizadorMovimiento:
    VENTANA_VEL = 0.09   # s de historial para estimar la velocidad
    VEL_RETIRADA = 9.0   # palmas/s: más rápido en vertical = retirar la mano, no scroll

    def __init__(self, mov: ConfigMovimiento, scr: ConfigScroll,
                 min_cutoff: float = 1.2, beta: float = 0.01):
        self.mov = mov
        self.scr = scr
        self.filtro = OneEuro(min_cutoff, beta)
        self.reiniciar()

    # ------------------------------------------------------------------ estado
    def reiniciar(self) -> None:
        """Olvida todo (p. ej. al perder la mano)."""
        self.filtro.reiniciar()
        self.hist: deque[tuple[float, np.ndarray]] = deque()
        self.pos: np.ndarray | None = None
        self.palma: float | None = None
        self.vel = np.zeros(2)          # palmas/s
        self._t_prev: float | None = None
        self._t_quieto: float | None = None
        self.reanclar()

    def reanclar(self) -> None:
        """Exige quietud antes de aceptar movimientos (cambio de gesto, activación)."""
        self.estado = EstadoMov.ESPERANDO_NEUTRAL
        self._t_quieto = None           # exige quietud NUEVA a partir de ahora
        self.t_disparo = -math.inf
        self.ancla_disparo: np.ndarray | None = None
        self.ancla: np.ndarray | None = None
        self.centro: np.ndarray | None = None
        self._reset_trayecto()
        self._reset_scroll()

    def _reset_trayecto(self) -> None:
        self.t_inicio_mov: float | None = None
        self.pico = np.zeros(2)
        self.deriva = False

    def _reset_scroll(self) -> None:
        self.t_fuera_zona: float | None = None
        self.scroll_activo = False
        # Velocidad OBJETIVO del scroll continuo (clics/s; + = la mano está
        # ARRIBA del centro). La rampa de aceleración y el envío los hace el
        # hilo de salida (salida_continua.py).
        self.velocidad_scroll = 0.0
        self.dir_scroll = 0.0

    # ------------------------------------------------------------ propiedades
    @property
    def quieta(self) -> bool:
        return float(np.linalg.norm(self.vel)) < self.mov.velocidad_reposo

    def tiempo_quieta(self, t: float) -> float:
        return 0.0 if self._t_quieto is None else t - self._t_quieto

    @property
    def direccion(self) -> str:
        """Dirección instantánea para mostrar en la interfaz."""
        if self.pos is None:
            return "—"
        if self.quieta:
            return "QUIETA"
        vx, vy = self.vel
        if abs(vx) >= abs(vy):
            return "DERECHA" if vx > 0 else "IZQUIERDA"
        return "ABAJO" if vy > 0 else "ARRIBA"

    def desplazamiento_scroll(self) -> float:
        """Desplazamiento vertical respecto al centro (palmas, + = arriba)."""
        if self.pos is None or self.centro is None or not self.palma:
            return 0.0
        return float(-(self.pos[1] - self.centro[1]) / self.palma)

    # ------------------------------------------------------------ actualización
    def actualizar(self, t: float, pos: np.ndarray, palma: float,
                   horizontal: bool = True, vertical: bool = True) -> list[Evento]:
        """Procesa una muestra. `horizontal`/`vertical` indican qué ejes pueden
        generar eventos con el gesto actual."""
        pos = self.filtro(t, pos)
        self.palma = palma if self.palma is None else 0.85 * self.palma + 0.15 * palma
        dt = 0.0 if self._t_prev is None else min(max(t - self._t_prev, 0.0), 0.15)
        self._t_prev = t
        self.pos = pos

        # Velocidad por diferencia sobre una ventana corta (robusta a fotogramas perdidos)
        self.hist.append((t, pos))
        while len(self.hist) > 2 and t - self.hist[0][0] > self.VENTANA_VEL:
            self.hist.popleft()
        t0, p0 = self.hist[0]
        if t - t0 > 1e-3:
            self.vel = (pos - p0) / (t - t0) / self.palma
        if self.quieta:
            if self._t_quieto is None:
                self._t_quieto = t
        else:
            self._t_quieto = None

        if self.ancla is None:
            self.ancla = pos.copy()
        if self.centro is None:
            self.centro = pos.copy()

        eventos: list[Evento] = []
        if self.estado == EstadoMov.ESPERANDO_NEUTRAL:
            self._esperar_neutral(t, pos)
            return eventos

        ev = self._deslizamiento(t, pos, horizontal, vertical)
        if ev is not None:
            eventos.append(ev)
            self.estado = EstadoMov.ESPERANDO_NEUTRAL
            self.t_disparo = t
            self.ancla_disparo = self.ancla.copy()
            self._reset_trayecto()
            self._reset_scroll()
            return eventos

        if vertical and self.scr.modo == "joystick":
            ev = self._joystick(t, dt, pos)
            if ev is not None:
                eventos.append(ev)
        else:
            self._reset_scroll()
        return eventos

    def _esperar_neutral(self, t: float, pos: np.ndarray) -> None:
        if t - self.t_disparo < self.mov.cooldown_ms / 1000:
            return
        quieta = self.tiempo_quieta(t) if self.quieta else 0.0
        if quieta <= 0:
            return
        cerca = (self.ancla_disparo is None or
                 np.linalg.norm(pos - self.ancla_disparo) / self.palma <= self.mov.radio_neutral)
        if (cerca and quieta >= self.mov.tiempo_reposo_ms / 1000) or \
                quieta >= self.mov.tiempo_reanclaje_ms / 1000:
            self.estado = EstadoMov.NEUTRAL
            self.ancla = pos.copy()
            self.centro = pos.copy()
            self._reset_trayecto()
            self._reset_scroll()

    def _deslizamiento(self, t: float, pos: np.ndarray, horizontal: bool, vertical: bool) -> Evento | None:
        m = self.mov
        if self.quieta:
            # En reposo el ancla sigue a la mano: la deriva lenta nunca se acumula.
            self.ancla = pos.copy()
            self._reset_trayecto()
            if not self.scroll_activo and self.centro is not None and \
                    np.linalg.norm(pos - self.centro) / self.palma < self.scr.zona_muerta:
                self.centro += 0.05 * (pos - self.centro)   # absorbe deriva del centro
            return None

        if self.t_inicio_mov is None:
            self.t_inicio_mov = t
            self.pico = np.zeros(2)
        self.pico = np.maximum(self.pico, np.abs(self.vel))
        if self.deriva:
            return None
        if t - self.t_inicio_mov > m.duracion_maxima_ms / 1000:
            self.deriva = True      # movimiento demasiado lento: no es un gesto
            return None

        dx, dy = (pos - self.ancla) / self.palma
        if horizontal and not self.scroll_activo:
            s = m.sensibilidad_horizontal
            if abs(dx) >= m.umbral_desplazamiento / s and abs(dx) >= m.relacion_eje * abs(dy) \
                    and self.pico[0] >= m.velocidad_minima / s:
                return Evento("deslizamiento", "derecha" if dx > 0 else "izquierda")
        if vertical and self.scr.modo == "gesto":
            s = m.sensibilidad_vertical
            if abs(dy) >= m.umbral_desplazamiento / s and abs(dy) >= m.relacion_eje * abs(dx) \
                    and self.pico[1] >= m.velocidad_minima / s:
                return Evento("scroll", "abajo" if dy > 0 else "arriba", self.scr.clics_por_gesto)
        return None

    @property
    def en_movimiento(self) -> bool:
        """Hay un trayecto en curso (posible deslizamiento)."""
        return self.estado == EstadoMov.NEUTRAL and self.t_inicio_mov is not None and not self.quieta

    def al_perder(self, t: float, horizontal: bool) -> Evento | None:
        """La mano desapareció (desenfoque o salida del encuadre). Si en ese
        momento iba en un deslizamiento horizontal rápido y claro que ya había
        recorrido buena parte del umbral, se completa el gesto: es lo que pasa
        al deslizar con decisión hacia el borde de la imagen."""
        m = self.mov
        if not horizontal or not self.en_movimiento or self.deriva or self.scroll_activo:
            return None
        if self.pos is None or self.ancla is None or not self.palma:
            return None
        if t - self.t_inicio_mov > m.duracion_maxima_ms / 1000:
            return None
        s = m.sensibilidad_horizontal
        dx, dy = (self.pos - self.ancla) / self.palma
        vx = self.vel[0]
        if abs(dx) >= 0.5 * m.umbral_desplazamiento / s and abs(dx) >= m.relacion_eje * abs(dy) \
                and abs(vx) >= m.velocidad_minima / s and np.sign(vx) == np.sign(dx):
            self.estado = EstadoMov.ESPERANDO_NEUTRAL
            self.t_disparo = t
            self.ancla_disparo = self.ancla.copy()
            self._reset_trayecto()
            self._reset_scroll()
            return Evento("deslizamiento", "derecha" if dx > 0 else "izquierda")
        return None

    def _joystick(self, t: float, dt: float, pos: np.ndarray) -> Evento | None:
        """Scroll continuo con la mano plana: fija la VELOCIDAD OBJETIVO.

        * Velocidad proporcional al desplazamiento vertical respecto al centro,
          con una curva (`curva` > 1 = más control fino cerca de la zona muerta)
          y limitada a `velocidad` (máximo).
        * Histéresis: empieza al salir de la zona muerta y solo se detiene al
          volver a zona_muerta * histeresis, o si la mano regresa hacia el
          centro con decisión. Así no se para y arranca en el borde.
        * Sin impulsos ni clics enteros: la aceleración y la frenada
          progresivas y el envío en fracciones de clic a 120 Hz los hace el
          hilo de salida, desacoplado de los 30 FPS de la cámara.
        La posición ya llega filtrada (One Euro adaptativo).
        """
        s, m = self.scr, self.mov
        o = (pos - self.centro) / self.palma
        arriba = -o[1]
        zona = s.zona_muerta / m.sensibilidad_vertical
        vmin_h = m.velocidad_minima / m.sensibilidad_horizontal
        vx, vy = self.vel
        if self.scroll_activo:
            salida = zona * s.histeresis
            # Solo un deslizamiento horizontal claro corta un scroll en curso.
            horizontal = abs(vx) >= 2 * vmin_h and abs(vx) > 2 * abs(vy)
            fuera = (abs(arriba) > salida and abs(arriba) >= 0.5 * abs(o[0]) and not horizontal
                     and np.sign(arriba) == self.dir_scroll)
        else:
            horizontal = abs(vx) >= vmin_h
            fuera = abs(arriba) > zona and abs(arriba) >= abs(o[0]) and not horizontal
        if not fuera:
            self._reset_scroll()
            return None
        # Mano regresando hacia el centro con decisión: el usuario quiere parar.
        regresando = -vy * arriba < 0 and abs(vy) > 2 * m.velocidad_reposo
        if self.t_fuera_zona is None:
            self.t_fuera_zona = t
        if t - self.t_fuera_zona < s.retardo_inicio_ms / 1000:
            return None
        # Un movimiento vertical muy rápido es la mano retirándose del encuadre,
        # no un scroll: se espera a que se modere (o a que pase un rato).
        if not self.scroll_activo and abs(vy) > self.VEL_RETIRADA and \
                t - self.t_fuera_zona < max(0.2, s.retardo_inicio_ms / 1000):
            return None
        if not self.scroll_activo:
            self.scroll_activo = True
            self.dir_scroll = float(np.sign(arriba))
        rango = s.rango / m.sensibilidad_vertical
        frac = min(1.0, max(0.0, (abs(arriba) - zona) / rango))
        objetivo = 0.0 if regresando else s.velocidad * (0.12 + 0.88 * frac ** s.curva)
        self.velocidad_scroll = self.dir_scroll * objetivo
        return None
