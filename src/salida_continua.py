"""Nodo de salida continua: puntero y scroll a `frecuencia_hz` (120 Hz).

La cámara entrega 30 fotogramas por segundo, uno cada 33 ms. Si el cursor o
el scroll se movieran solo al llegar cada fotograma, avanzarían a saltos.
Aquí el motor solo fija OBJETIVOS (posición del puntero, velocidad del
scroll) y un hilo propio los alcanza de forma continua:

  * Puntero: muelle críticamente amortiguado hacia el objetivo, con
    velocidad (`velocidad_maxima`) y aceleración (`aceleracion`) limitadas.
    El muelle sigue también la VELOCIDAD del objetivo (estimada entre dos
    fotogramas consecutivos) y prolonga el objetivo a esa velocidad durante,
    como mucho, un intervalo de fotograma (`prediccion`): a velocidad
    constante el cursor no se queda atrás ni avanza a saltos de 30 Hz. Con
    el dedo quieto la velocidad estimada es 0 y el comportamiento es el de
    un muelle simple.
    La velocidad es continua entre fotogramas: sin escalones, sin rebotes
    y sin saltos al activar el gesto (parte de la posición REAL del cursor)
    ni al recuperar el seguimiento. Se envía por IPC a Hyprland
    (`hl.dsp.cursor.move`, ~0,1 ms) solo cuando el píxel cambia.
  * Scroll: la velocidad real sigue a la objetivo con una rampa de
    aceleración y otra de frenada (progresivas), limitada a la máxima. Se
    integra en unidades de 1/120 de clic y se envía en fracciones (rueda de
    alta resolución) o, si no hay, en clics enteros con ydotool. Solo se
    envía un evento cuando se acumula al menos UMBRAL_UNIDADES: sin
    inundar de eventos.
  * `detener_todo()` (puño): para el puntero y el scroll EN EL ACTO, sin
    frenada y sin enviar nada pendiente.
Este hilo no toma decisiones: solo ejecuta lo que el motor le pide.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .configuracion import ConfigPuntero, ConfigScroll
from .puntero import Pantalla

log = logging.getLogger(__name__)

UNIDADES_CLIC = 120
UMBRAL_UNIDADES = 6           # 1/20 de clic: menos se acumula para el siguiente envío
REFRESCO_PANTALLA_S = 3.0


@dataclass
class EstadoSalida:
    puntero_activo: bool = False
    puntero: tuple[float, float] | None = None       # posición enviada (px pantalla)
    puntero_objetivo: tuple[float, float] | None = None
    puntero_velocidad: float = 0.0                   # px/s
    scroll_velocidad: float = 0.0                    # clics/s reales (+ = rueda arriba)
    scroll_objetivo: float = 0.0
    eventos_s: float = 0.0                           # envíos por segundo (puntero + scroll)
    latencia_ms: float = 0.0                         # captura del fotograma -> envío
    rueda: str = "—"                                 # ALTA RESOLUCIÓN | CLICS (ydotool) | NO DISPONIBLE
    pantalla: Pantalla | None = None


class ControlContinuo:
    def __init__(self, puntero: ConfigPuntero, scroll: ConfigScroll, *,
                 mover_cursor: Callable[[int, int], None] | None = None,
                 leer_cursor: Callable[[], tuple[float, float] | None] | None = None,
                 leer_pantalla: Callable[[], Pantalla | None] | None = None,
                 rueda_hi_res: Callable[[int], None] | None = None,
                 rueda_clics: Callable[[int], None] | None = None,
                 activo: Callable[[], bool] = lambda: True):
        self.cp, self.cs = puntero, scroll
        self._mover = mover_cursor
        self._leer_cursor = leer_cursor
        self._leer_pantalla = leer_pantalla
        self._hi_res = rueda_hi_res
        self._clics = rueda_clics
        self._activo = activo
        self._lock = threading.Lock()
        self._parar = threading.Event()
        self._hilo: threading.Thread | None = None
        self.pantalla = Pantalla()
        self._t_pantalla = -math.inf
        self.estado = EstadoSalida(rueda="ALTA RESOLUCIÓN" if rueda_hi_res else
                                   "CLICS (ydotool)" if rueda_clics else "NO DISPONIBLE")
        self._enviados = 0
        self._t_cuenta = time.monotonic()
        # puntero
        self._p_obj: np.ndarray | None = None
        self._p_t_origen: float | None = None
        self._p_activo = False
        self._p_arrancar = False
        self.p: np.ndarray | None = None
        self.v = np.zeros(2)
        self._p_enviado: tuple[int, int] | None = None
        self._p_vref = np.zeros(2)          # velocidad del objetivo (px/s)
        self._p_edad = 0.0                  # s desde el último objetivo
        self._p_intervalo = 1 / 30          # s entre los dos últimos objetivos
        # scroll
        self._s_obj = 0.0
        self._s_t_origen: float | None = None
        self.vs = 0.0
        self._acc = 0.0

    # ---------------------------------------------------- órdenes del motor
    def puntero_objetivo(self, objetivo: np.ndarray, t_origen: float | None = None) -> None:
        with self._lock:
            nuevo = np.asarray(objetivo, dtype=float).copy()
            vref = np.zeros(2)
            if not self._p_activo:
                self._p_activo = True
                self._p_arrancar = True        # partir de la posición real del cursor
            elif self._p_obj is not None and t_origen is not None and self._p_t_origen is not None:
                dt = t_origen - self._p_t_origen
                if 0.005 < dt < 0.2:           # fotogramas consecutivos (no tras una pérdida)
                    vref = (nuevo - self._p_obj) / dt
                    n = float(np.linalg.norm(vref))
                    if n > self.cp.velocidad_maxima:
                        vref *= self.cp.velocidad_maxima / n
                    self._p_intervalo = dt
            self._p_vref = vref
            self._p_edad = 0.0
            self._p_obj = nuevo
            self._p_t_origen = t_origen

    def puntero_soltar(self) -> None:
        """El gesto de puntero terminó: el cursor se queda donde está."""
        with self._lock:
            self._p_activo = False
            self._p_obj = None
            self.v = np.zeros(2)
            self._p_vref = np.zeros(2)

    def scroll_objetivo(self, velocidad: float, t_origen: float | None = None) -> None:
        """clics/s, + = rueda hacia arriba (contenido sube). 0 = frenar progresivamente."""
        with self._lock:
            self._s_obj = float(velocidad)
            if velocidad:
                self._s_t_origen = t_origen

    def detener_todo(self) -> None:
        """Bloqueo (puño): todo se detiene en el acto, sin frenada."""
        with self._lock:
            self._p_activo = False
            self._p_obj = None
            self.v = np.zeros(2)
            self._p_vref = np.zeros(2)
            self._s_obj = 0.0
            self.vs = 0.0
            self._acc = 0.0

    # ------------------------------------------------------------------ hilo
    def iniciar(self) -> None:
        if self._hilo is None or not self._hilo.is_alive():
            self._parar.clear()
            self._hilo = threading.Thread(target=self._bucle, name="salida-continua", daemon=True)
            self._hilo.start()

    def detener(self) -> None:
        self._parar.set()
        if self._hilo is not None:
            self._hilo.join(timeout=1.0)
        self._hilo = None

    def _bucle(self) -> None:
        periodo = 1.0 / max(30, self.cp.frecuencia_hz)
        t_prev = time.monotonic()
        while not self._parar.is_set():
            t = time.monotonic()
            dt = min(t - t_prev, 0.05)
            t_prev = t
            try:
                self.tick(dt, t)
            except Exception:
                log.exception("Error en la salida continua")
            espera = periodo - (time.monotonic() - t)
            if espera > 0:
                self._parar.wait(espera)

    # --------------------------------------------------------------- un paso
    def tick(self, dt: float, ahora: float | None = None) -> None:
        ahora = time.monotonic() if ahora is None else ahora
        self._refrescar_pantalla(ahora)
        with self._lock:
            envio_p = self._paso_puntero(dt)
            envio_s = self._paso_scroll(dt)
            t_origen = self._p_t_origen if envio_p else self._s_t_origen if envio_s else None
        enviar = self._activo()
        if envio_p is not None and enviar and self._mover is not None:
            self._mover(*envio_p)
            self._enviados += 1
        if envio_s and enviar:
            if self._hi_res is not None:
                self._hi_res(envio_s)
            elif self._clics is not None:
                self._clics(envio_s // UNIDADES_CLIC if envio_s > 0 else -((-envio_s) // UNIDADES_CLIC))
            self._enviados += 1
        e = self.estado
        if t_origen is not None and (envio_p is not None or envio_s):
            e.latencia_ms = (time.monotonic() - t_origen) * 1000
        if ahora - self._t_cuenta >= 1.0:
            e.eventos_s = self._enviados / (ahora - self._t_cuenta)
            self._enviados, self._t_cuenta = 0, ahora
        e.puntero_activo = self._p_activo
        e.puntero = None if self.p is None else (float(self.p[0]), float(self.p[1]))
        e.puntero_objetivo = None if self._p_obj is None else (float(self._p_obj[0]), float(self._p_obj[1]))
        e.puntero_velocidad = float(np.linalg.norm(self.v))
        e.scroll_velocidad = self.vs
        e.scroll_objetivo = self._s_obj
        e.pantalla = self.pantalla

    def _refrescar_pantalla(self, ahora: float) -> None:
        if self._leer_pantalla is None or ahora - self._t_pantalla < REFRESCO_PANTALLA_S:
            return
        self._t_pantalla = ahora
        try:
            p = self._leer_pantalla()
            if p is not None:
                self.pantalla = p
        except Exception as e:
            log.debug("No se pudo leer la pantalla: %s", e)

    def _paso_puntero(self, dt: float) -> tuple[int, int] | None:
        if not self._p_activo or self._p_obj is None or dt <= 0:
            return None
        c = self.cp
        # Objetivo prolongado a su propia velocidad, como mucho un intervalo
        # de fotograma (si el siguiente no llega, el objetivo se detiene).
        k = max(0.0, min(1.0, c.prediccion))
        self._p_edad += dt
        vref = self._p_vref * k
        if vref.any():
            horizonte = min(self._p_edad, self._p_intervalo, 0.05)
            T = self.pantalla.recortar(self._p_obj + vref * horizonte)
            if self._p_edad > min(self._p_intervalo, 0.05):
                vref = np.zeros(2)                 # ya no hay más recorrido previsto
        else:
            T = self.pantalla.recortar(self._p_obj)
        if self._p_arrancar:
            self._p_arrancar = False
            actual = None
            if self._leer_cursor is not None:
                try:
                    actual = self._leer_cursor()
                except Exception:
                    actual = None
            self.p = np.array(actual, dtype=float) if actual is not None else T.copy()
            self.v = np.zeros(2)
            self._p_enviado = (int(round(self.p[0])), int(round(self.p[1])))
        tau = c.suavizado_ms / 1000
        if tau <= 0:
            paso = T - self.p
            n = float(np.linalg.norm(paso))
            lim = c.velocidad_maxima * dt
            self.p = self.p + (paso if n <= lim else paso * lim / n)
            self.v = np.zeros(2)
        else:
            w = 2.0 / tau                        # retraso ante un movimiento uniforme ≈ tau
            sub = max(1, math.ceil(w * dt / 0.4))   # integración estable
            h = dt / sub
            for _ in range(sub):
                a = w * w * (T - self.p) + 2 * w * (vref - self.v)
                na = float(np.linalg.norm(a))
                if na > c.aceleracion:
                    a *= c.aceleracion / na
                self.v = self.v + a * h
                # Límite de velocidad: la máxima y la que aún permite frenar
                # antes del objetivo con la aceleración disponible (sin pasarse),
                # relativa a la velocidad del propio objetivo si se está moviendo.
                d = float(np.linalg.norm(T - self.p))
                vmax = min(c.velocidad_maxima,
                           float(np.linalg.norm(vref)) + math.sqrt(2 * c.aceleracion * d) + 1.0)
                nv = float(np.linalg.norm(self.v))
                if nv > vmax:
                    self.v *= vmax / nv
                nuevo = self.p + self.v * h
                if float(np.dot(T - nuevo, T - self.p)) < 0:
                    # Cruzaría el objetivo: se queda en él, a su velocidad (sin rebote).
                    nuevo, self.v = T.copy(), vref.copy()
                self.p = nuevo
            if float(np.linalg.norm(T - self.p)) < 0.35 and float(np.linalg.norm(self.v)) < 8:
                self.p, self.v = T.copy(), np.zeros(2)
        self.p = self.pantalla.recortar(self.p)
        px = (int(round(self.p[0])), int(round(self.p[1])))
        if px == self._p_enviado:
            return None
        self._p_enviado = px
        return px

    def _paso_scroll(self, dt: float) -> int:
        c = self.cs
        obj = max(-c.velocidad, min(c.velocidad, self._s_obj))
        if obj == self.vs:
            pass
        elif obj * self.vs >= 0 and abs(obj) > abs(self.vs):
            d = c.aceleracion * dt                       # acelerar progresivamente
            self.vs = min(self.vs + d, obj) if obj > self.vs else max(self.vs - d, obj)
        else:
            d = c.desaceleracion * dt                    # frenar progresivamente (o invertir pasando por 0)
            self.vs = min(self.vs + d, obj) if obj > self.vs else max(self.vs - d, obj)
        if self.vs == 0.0:
            self._acc = 0.0 if obj == 0.0 else self._acc
            return 0
        self._acc += self.vs * UNIDADES_CLIC * dt
        umbral = UMBRAL_UNIDADES if self._hi_res is not None else UNIDADES_CLIC
        if abs(self._acc) < umbral:
            return 0
        if self._hi_res is not None:
            n = int(self._acc)
        else:
            n = int(self._acc / UNIDADES_CLIC) * UNIDADES_CLIC
        self._acc -= n
        return n
