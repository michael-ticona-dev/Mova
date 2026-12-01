"""Nodo de selección: una sola persona, una sola mano por sesión.

Reglas:
  * Mientras se sigue a una mano, en cada fotograma solo se acepta la
    candidata que está donde cabe esperar que esté la seguida (puerta de
    continuidad: distancia en palmas y tamaño parecido). Cualquier otra mano
    se ignora, aunque sea más grande o esté más centrada.
  * El LADO (derecha/izquierda) se fija con la primera mano estable de la
    sesión (votación de varios fotogramas, robusta a errores puntuales de la
    etiqueta de MediaPipe). Nunca se cambia automáticamente: solo con
    `liberar()` (botón «Cambiar de mano») o con `mano_preferida`.
  * Mientras se sigue a la mano por continuidad, un error puntual de la
    etiqueta de MediaPipe no la descarta: es la misma mano física.
  * Si la mano seguida desaparece: durante `tiempo_recuperacion_ms` solo se
    vuelve a aceptar una mano del mismo lado cerca de donde se perdió
    (recuperación controlada). Después, una del mismo lado en cualquier
    sitio. Una mano del otro lado nunca se acepta.

No se usa un detector de personas: MediaPipe Pose añadiría ~15-30 ms de CPU
por fotograma y no distingue a quién pertenece cada mano. La continuidad, el
lado y el tamaño bastan para el caso de uso (una persona frente a la
cámara) y no cuestan nada.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .deteccion import Mano

PUERTA_PALMAS = 1.6          # salto máximo por fotograma (más que un deslizamiento rápido)
RADIO_RECUPERACION = 3.0     # palmas alrededor del último punto conocido
TAMANO_MIN, TAMANO_MAX = 0.6, 1.65
VOTOS_LADO = 6               # fotogramas para fijar el lado


@dataclass
class ResultadoSeleccion:
    mano: Mano | None
    ignoradas: int = 0
    estado: str = "SIN MANO"     # SIGUIENDO | RECUPERANDO | SIN MANO | OTRA MANO IGNORADA
    lado: str | None = None      # lado fijado para la sesión


class SelectorMano:
    def __init__(self, preferida: str = "cualquiera", bloquear: bool = True,
                 tiempo_recuperacion_ms: int = 1500):
        self.preferida = preferida
        self.bloquear = bloquear
        self.tiempo_recuperacion = tiempo_recuperacion_ms / 1000
        self.liberar()

    def liberar(self) -> None:
        """Olvida la mano y el lado de la sesión (botón «Cambiar de mano»)."""
        self.lado: str | None = self.preferida if self.preferida in ("derecha", "izquierda") else None
        self._votos: deque[str] = deque(maxlen=VOTOS_LADO)
        self._olvidar_pista()

    def _olvidar_pista(self) -> None:
        self.pos: np.ndarray | None = None
        self.vel = np.zeros(2)
        self.palma: float | None = None
        self.t: float | None = None
        self.t_perdida: float | None = None

    def perder(self) -> None:
        """La mano seguida ya no está (pérdida larga): empieza la recuperación."""
        if self.pos is not None and self.t_perdida is None:
            self.t_perdida = self.t

    def _compatible_tamano(self, m: Mano) -> bool:
        if self.palma is None:
            return True
        r = m.tamano_palma / self.palma
        return TAMANO_MIN <= r <= TAMANO_MAX

    def seleccionar(self, t: float, manos: list[Mano], siguiendo: bool) -> ResultadoSeleccion:
        """`siguiendo`: el motor aún considera viva la pista (pérdida breve tolerada)."""
        del_lado = [m for m in manos if self.lado is None or m.lateralidad == self.lado]
        elegida, estado = None, "SIN MANO"

        if not self.bloquear:
            elegida = self._elegir_libre(manos)
            estado = "SIGUIENDO" if elegida is not None else "SIN MANO"
        elif self.pos is not None and siguiendo and self.t_perdida is None:
            # Continuidad: la candidata más cercana a la posición prevista
            dt = min(max(t - (self.t or t), 0.0), 0.2)
            prevista = self.pos + self.vel * dt
            puerta = PUERTA_PALMAS * (self.palma or 1.0) * max(1.0, dt * 30)
            cand = [(float(np.linalg.norm(m.centro_palma - prevista)), m) for m in manos
                    if self._compatible_tamano(m)]
            cand = [c for c in cand if c[0] <= puerta]
            if cand:
                elegida = min(cand, key=lambda c: c[0])[1]
                estado = "SIGUIENDO"
            elif manos:
                estado = "OTRA MANO IGNORADA"
        else:
            # Adquisición o recuperación controlada
            recuperando = (self.t_perdida is not None and self.pos is not None and
                           t - self.t_perdida <= self.tiempo_recuperacion)
            cand = del_lado
            if recuperando:
                radio = RADIO_RECUPERACION * (self.palma or 1.0)
                cand = [m for m in cand if float(np.linalg.norm(m.centro_palma - self.pos)) <= radio
                        and self._compatible_tamano(m)]
            if cand:
                elegida = max(cand, key=lambda m: m.tamano_palma)
                estado = "RECUPERANDO" if recuperando else "SIGUIENDO"
                if self.t_perdida is not None:
                    self._olvidar_pista()
            elif manos:
                estado = "OTRA MANO IGNORADA"

        if elegida is not None:
            self._actualizar_pista(t, elegida)
        return ResultadoSeleccion(elegida, len(manos) - (elegida is not None), estado, self.lado)

    def _elegir_libre(self, manos: list[Mano]) -> Mano | None:
        cand = [m for m in manos if self.preferida not in ("derecha", "izquierda")
                or m.lateralidad == self.preferida]
        if not cand:
            return None
        if self.pos is not None and len(cand) > 1:
            return min(cand, key=lambda m: float(np.linalg.norm(m.centro_palma - self.pos)))
        return max(cand, key=lambda m: m.tamano_palma)

    def _actualizar_pista(self, t: float, m: Mano) -> None:
        c = m.centro_palma
        if self.pos is not None and self.t is not None and t > self.t:
            v = (c - self.pos) / (t - self.t)
            self.vel = 0.5 * self.vel + 0.5 * v
        self.pos = c.copy()
        self.palma = m.tamano_palma if self.palma is None else 0.8 * self.palma + 0.2 * m.tamano_palma
        self.t = t
        self.t_perdida = None
        if self.lado is None and self.bloquear:
            self._votos.append(m.lateralidad)
            if len(self._votos) == VOTOS_LADO:
                self.lado = max(set(self._votos), key=self._votos.count)
