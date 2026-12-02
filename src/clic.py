"""MÓDULO B — detección del clic (lógica pura): juntar las puntas del índice
(landmark 8) y del pulgar (landmark 4) con la postura del puntero = UN clic
izquierdo. Su entrada es la distancia entre esas dos puntas (normalizada por
la palma, ver gestos.medir_pinza); su salida, si hay que hacer clic. Nunca
recibe ni modifica las coordenadas del cursor (puntero.py, módulo A).

Máquina de estados (una unión = un clic):
  READY           puntas separadas (> umbral_apertura) con el pulgar fuera: listo.
  PINCH_DETECTED  puntas juntas (< umbral_cierre): tras `confirmacion_ms`, UN clic.
  PINCH_HELD      siguen juntas: no se repite.
  RELEASED        separadas (> umbral_apertura) durante `liberacion_ms`: se rearma -> READY.
  (ESPERANDO: en el puntero pero sin armar, p. ej. pulgar recogido;
   INACTIVO: fuera del puntero o gesto desactivado.)
Nueva unión desde READY: otro clic (respetando `cooldown_ms`).

Protecciones contra clics accidentales:
  * Histéresis: entre los dos umbrales no cambia nada (ni se confirma un
    cierre ni se libera un clic), así el ruido de los landmarks en el límite
    no produce clics.
  * Hay que ARMAR el gesto viéndolo abierto: llegar a la postura ya con las
    puntas juntas (o con el pulgar recogido junto al índice) no hace clic.
  * Una lectura dudosa de la postura cancela la confirmación en curso, pero
    no rearma: un parpadeo nunca produce un segundo clic.
  * Salir del puntero (otro gesto, puño, mano perdida) lo reinicia todo.

El clic no toca el puntero: se ejecuta donde esté el cursor en ese momento.
"""

from __future__ import annotations

from dataclasses import dataclass

from .configuracion import ConfigClic

INACTIVO = "INACTIVO"              # fuera del puntero o gesto desactivado
ESPERANDO = "ESPERANDO"            # en el puntero, falta ver las puntas separadas con el pulgar fuera
READY = "READY"                    # armado: juntar las puntas hará clic
PINCH_DETECTED = "PINCH_DETECTED"  # puntas juntas: confirmando / clic registrado en este fotograma
PINCH_HELD = "PINCH_HELD"          # clic hecho y puntas aún juntas: sin repetir
RELEASED = "RELEASED"              # puntas separadas tras el clic: rearmando


@dataclass
class LecturaClic:
    estado: str = INACTIVO
    distancia: float = 0.0       # puntas, en longitudes de palma
    progreso: float = 0.0        # 0..1 de la confirmación del cierre
    clic: bool = False           # se hizo clic en este fotograma
    t_clic: float = -1e9         # instante del último clic


class DetectorClic:
    def __init__(self, cfg: ConfigClic):
        self.cfg = cfg
        self.t_clic = -1e9           # el cooldown sobrevive a los reinicios
        self.reiniciar()

    def reiniciar(self) -> None:
        self.armado = False
        self.pulsado = False
        self._t_cierre: float | None = None
        self._t_apertura: float | None = None
        self.lectura = LecturaClic(t_clic=self.t_clic)

    def actualizar(self, t: float, distancia: float, postura_valida: bool,
                   pulgar_levantado: bool) -> LecturaClic:
        """Un fotograma con el puntero activo. `postura_valida`: la lectura
        instantánea es la del puntero (medio, anular y meñique doblados);
        `pulgar_levantado`: el pulgar está extendido (necesario para armar)."""
        c = self.cfg
        lec = LecturaClic(distancia=distancia, t_clic=self.t_clic)
        if not postura_valida:
            self._t_cierre = None
        elif distancia <= c.umbral_cierre:
            self._t_apertura = None
            if self.armado and not self.pulsado:
                if self._t_cierre is None:
                    self._t_cierre = t
                lec.progreso = min(1.0, (t - self._t_cierre) / max(c.confirmacion_ms / 1000, 1e-6))
                if (t - self._t_cierre >= c.confirmacion_ms / 1000
                        and t - self.t_clic >= c.cooldown_ms / 1000):
                    self.pulsado, self.armado = True, False
                    self._t_cierre = None
                    self.t_clic = t
                    lec.clic, lec.t_clic, lec.progreso = True, t, 1.0
        elif distancia >= c.umbral_apertura:
            self._t_cierre = None
            if self.pulsado:
                if self._t_apertura is None:
                    self._t_apertura = t
                if t - self._t_apertura >= c.liberacion_ms / 1000:
                    self.pulsado = False
            if not self.pulsado:
                # Armado = «L» abierta. Recoger el pulgar junto al índice desarma.
                self.armado = pulgar_levantado
        else:
            # Franja de histéresis: ni confirma un cierre ni libera un clic.
            self._t_cierre = None
            self._t_apertura = None
        if lec.clic or self._t_cierre is not None:
            lec.estado = PINCH_DETECTED
        elif self.pulsado:
            lec.estado = RELEASED if self._t_apertura is not None else PINCH_HELD
        else:
            lec.estado = READY if self.armado else ESPERANDO
        self.lectura = lec
        return lec
