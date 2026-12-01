"""Sistema de coordenadas X/Y de la mano (lógica pura, sin cámara ni dibujo).

Convenciones (imagen ya espejada, como un selfie):
  * X positivo = derecha del usuario, X negativo = izquierda.
  * Y positivo = abajo, Y negativo = arriba (convención de imagen).

Dos medidas distintas:
  * Posición normalizada (`x_norm`, `y_norm`, de -1 a 1 desde el centro de la
    imagen): solo informativa y válida con cualquier resolución de cámara.
  * Desplazamiento (`dx`, `dy`, en «palmas» desde el punto neutral donde la
    mano se quedó quieta): es lo que deciden los gestos. Al medirse en palmas,
    el mismo recorrido físico vale lo mismo con la mano cerca o lejos y con
    cualquier resolución.

Cuadrantes (respecto al punto neutral), con la numeración matemática y el eje
Y hacia arriba:
      Q2 (X- Y-) | Q1 (X+ Y-)
     ------------+------------
      Q3 (X- Y+) | Q4 (X+ Y+)
Dentro de la zona muerta (un rectángulo alrededor del punto neutral) el
cuadrante es CENTRO: ese desplazamiento nunca dispara una acción. Si solo un
eje sale de la zona muerta, la lectura es ese semieje (EJE X-, EJE Y+...): así
un deslizamiento horizontal con dy≈0 no salta entre Q2 y Q3 por el ruido.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CENTRO = "CENTRO"
CUADRANTES = {
    (True, True): "Q1 X+ Y-",     # derecha, arriba
    (False, True): "Q2 X- Y-",    # izquierda, arriba
    (False, False): "Q3 X- Y+",   # izquierda, abajo
    (True, False): "Q4 X+ Y+",    # derecha, abajo
}

EJE_DIRECCION = {
    "IZQUIERDA": "IZQUIERDA (X-)",
    "DERECHA": "DERECHA (X+)",
    "ARRIBA": "ARRIBA (Y-)",
    "ABAJO": "ABAJO (Y+)",
}


@dataclass
class LecturaEjes:
    origen: np.ndarray            # punto neutral (px) donde se cruzan los ejes
    pos: np.ndarray               # posición filtrada de la mano (px)
    dx: float                     # desplazamiento en palmas (+ = derecha)
    dy: float                     # desplazamiento en palmas (+ = abajo)
    zona_x: float                 # semiancho de la zona muerta (palmas)
    zona_y: float                 # semialto de la zona muerta (palmas)
    cuadrante: str                # CENTRO | Q1 X+ Y- | ...
    x_norm: float | None = None   # -1..1 desde el centro de la imagen
    y_norm: float | None = None

    @property
    def en_zona_muerta(self) -> bool:
        return self.cuadrante == CENTRO


def normalizar(pos: np.ndarray, tamano: tuple[int, int] | None) -> tuple[float | None, float | None]:
    """Posición en píxeles -> (-1..1, -1..1) desde el centro de la imagen."""
    if not tamano or tamano[0] <= 0 or tamano[1] <= 0:
        return None, None
    ancho, alto = tamano
    return float(2 * pos[0] / ancho - 1), float(2 * pos[1] / alto - 1)


def cuadrante(dx: float, dy: float, zona_x: float, zona_y: float) -> str:
    """Cuadrante del desplazamiento (palmas): CENTRO dentro de la zona muerta,
    EJE X± / EJE Y± si solo un eje sale de ella, Qn si salen los dos."""
    fuera_x, fuera_y = abs(dx) > zona_x, abs(dy) > zona_y
    if not fuera_x and not fuera_y:
        return CENTRO
    if not fuera_y:
        return "EJE X+" if dx > 0 else "EJE X-"
    if not fuera_x:
        return "EJE Y+" if dy > 0 else "EJE Y-"
    return CUADRANTES[(dx >= 0, dy <= 0)]


def leer(pos: np.ndarray, origen: np.ndarray, palma: float, zona_x: float, zona_y: float,
         tamano: tuple[int, int] | None = None) -> LecturaEjes:
    palma = max(float(palma), 1e-6)
    dx, dy = ((np.asarray(pos, dtype=float) - np.asarray(origen, dtype=float)) / palma).tolist()
    xn, yn = normalizar(pos, tamano)
    return LecturaEjes(origen=np.asarray(origen, dtype=float).copy(), pos=np.asarray(pos, dtype=float).copy(),
                       dx=dx, dy=dy, zona_x=zona_x, zona_y=zona_y,
                       cuadrante=cuadrante(dx, dy, zona_x, zona_y), x_norm=xn, y_norm=yn)


def etiqueta_direccion(direccion: str) -> str:
    """'IZQUIERDA' -> 'IZQUIERDA (X-)'; QUIETA y '—' no cambian."""
    return EJE_DIRECCION.get(direccion, direccion)
