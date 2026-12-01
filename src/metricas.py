"""Métricas reales del proceso: RAM, CPU, FPS y tiempo por fotograma.

Sin dependencias externas: la RAM se lee de /proc/self/status (VmRSS = memoria
física residente ahora, VmHWM = pico) y la CPU de os.times() (tiempo de CPU
de TODOS los hilos del proceso, incluidos los de MediaPipe). El porcentaje de
CPU está referido a UN núcleo, como en `top`: 100 % = un núcleo entero.

Se muestrea como mucho una vez por segundo (leer /proc cuesta ~20 µs), así que
medir no añade carga apreciable.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass


def _leer_status() -> dict[str, int]:
    """Campos de memoria de /proc/self/status, en KiB."""
    datos: dict[str, int] = {}
    try:
        with open("/proc/self/status", "rb") as f:
            for linea in f:
                if linea.startswith((b"VmRSS:", b"VmHWM:", b"Threads:")):
                    clave, valor = linea.split(b":", 1)
                    datos[clave.decode()] = int(valor.split()[0])
    except (OSError, ValueError):
        pass
    return datos


def ram_mb() -> float:
    """Memoria residente actual del proceso (MiB)."""
    return _leer_status().get("VmRSS", 0) / 1024


@dataclass
class Muestra:
    ram_mb: float = 0.0          # residente ahora
    ram_pico_mb: float = 0.0     # máximo residente desde que arrancó el proceso
    cpu: float = 0.0             # % de un núcleo durante el último intervalo
    hilos: int = 0
    fps: float = 0.0             # fotogramas procesados por segundo (último intervalo)
    ms_fotograma: float = 0.0    # media del tiempo de procesamiento por fotograma
    ms_fotograma_max: float = 0.0

    @property
    def texto(self) -> str:
        return (f"RAM {self.ram_mb:.0f} MB · CPU {self.cpu:.0f} % · "
                f"{self.fps:.1f} FPS · {self.ms_fotograma:.1f} ms/fotograma")


class MedidorProceso:
    """Acumula fotogramas y, cada `intervalo` segundos, toma una muestra de RAM
    y CPU. `registrar()` es O(1) y no reserva memoria."""

    def __init__(self, intervalo: float = 1.0):
        self.intervalo = intervalo
        self.ultima = Muestra()
        self._t0 = time.monotonic()
        self._cpu0 = self._cpu()
        self._n = 0
        self._suma_ms = 0.0
        self._max_ms = 0.0

    @staticmethod
    def _cpu() -> float:
        t = os.times()
        return t.user + t.system

    def registrar(self, ms_fotograma: float, ahora: float | None = None) -> Muestra | None:
        """Anota un fotograma procesado. Devuelve una muestra nueva cuando
        termina un intervalo (si no, None)."""
        self._n += 1
        self._suma_ms += ms_fotograma
        if ms_fotograma > self._max_ms:
            self._max_ms = ms_fotograma
        return self.tick(ahora)

    def tick(self, ahora: float | None = None) -> Muestra | None:
        """Cierra el intervalo si ya ha pasado (también sin fotogramas)."""
        ahora = time.monotonic() if ahora is None else ahora
        dt = ahora - self._t0
        if dt < self.intervalo:
            return None
        cpu = self._cpu()
        st = _leer_status()
        self.ultima = Muestra(
            ram_mb=st.get("VmRSS", 0) / 1024,
            ram_pico_mb=st.get("VmHWM", 0) / 1024,
            cpu=100.0 * (cpu - self._cpu0) / dt,
            hilos=st.get("Threads", 0),
            fps=self._n / dt,
            ms_fotograma=self._suma_ms / self._n if self._n else 0.0,
            ms_fotograma_max=self._max_ms,
        )
        self._t0, self._cpu0 = ahora, cpu
        self._n, self._suma_ms, self._max_ms = 0, 0.0, 0.0
        return self.ultima
