"""Área de control (lógica pura): un rectángulo configurable sobre la imagen.

Mientras el punto de referencia (centro de la palma o punta del índice) está
DENTRO, los gestos funcionan exactamente igual que sin área. Cuando lo CRUZA
por un borde, se informa de ese cruce UNA sola vez:

  * Detección de transición, no de posición: estar fuera no dispara nada;
    solo el paso de dentro a fuera.
  * Histéresis (`margen`): «fuera» exige pasar el borde por el margen y
    «dentro» exige volver a entrar el margen. El temblor sobre el borde no
    produce cruces repetidos.
  * Rearme: tras un cruce (o si el movimiento ya lo aprovechó un
    deslizamiento o el scroll, ver `consumir`) no hay otro hasta que el punto
    vuelve a entrar y el movimiento termina (`puede_armar`: la mano vuelve a
    estar en reposo). Así un mismo movimiento nunca produce dos acciones.
  * Confirmación: el punto debe seguir fuera, con la mano visible, durante
    `confirmacion_ms`. Si vuelve a entrar o la mano desaparece antes (p. ej.
    al bajarla para retirarla del encuadre), el cruce se cancela.
  * Cooldown entre dos cruces que disparan acción.
  * Si el área cambia (se mueve o se redimensiona desde el panel) o se pierde
    la mano, el estado se olvida: hace falta ver el punto dentro antes del
    siguiente cruce (así redimensionar el área sobre una mano quieta no dispara nada).

Las coordenadas son fracciones 0..1 de la imagen (ya espejada), así que el
área se adapta a cualquier resolución de cámara.
"""

from __future__ import annotations

from dataclasses import dataclass

from .configuracion import AREA_MINIMA, ConfigAreaControl

DENTRO = "DENTRO"
IZQUIERDA = "IZQUIERDA"
DERECHA = "DERECHA"
ARRIBA = "ARRIBA"
ABAJO = "ABAJO"
DESCONOCIDA = "—"
BORDES = (IZQUIERDA, DERECHA, ARRIBA, ABAJO)


# ------------------------------------------------------------------ geometría

def caja(cfg: ConfigAreaControl) -> tuple[float, float, float, float]:
    """(x0, y0, x1, y1) en fracciones de la imagen."""
    return cfg.x_min, cfg.y_min, cfg.x_max, cfg.y_max


def _fijar(cfg: ConfigAreaControl, cx: float, cy: float, ancho: float, alto: float) -> None:
    """Asigna el área a partir de su centro y tamaño, siempre dentro de la
    imagen y con un tamaño mínimo (desplaza el centro si haría falta)."""
    ancho = min(max(ancho, AREA_MINIMA), 1.0)
    alto = min(max(alto, AREA_MINIMA), 1.0)
    cx = min(max(cx, ancho / 2), 1 - ancho / 2)
    cy = min(max(cy, alto / 2), 1 - alto / 2)
    cfg.x_min, cfg.x_max = round(cx - ancho / 2, 4), round(cx + ancho / 2, 4)
    cfg.y_min, cfg.y_max = round(cy - alto / 2, 4), round(cy + alto / 2, 4)


def medidas(cfg: ConfigAreaControl) -> tuple[float, float, float, float]:
    """(centro x, centro y, ancho, alto)."""
    return ((cfg.x_min + cfg.x_max) / 2, (cfg.y_min + cfg.y_max) / 2,
            cfg.x_max - cfg.x_min, cfg.y_max - cfg.y_min)


def fijar(cfg: ConfigAreaControl, cx: float | None = None, cy: float | None = None,
          ancho: float | None = None, alto: float | None = None) -> None:
    """Cambia solo lo indicado (centro y/o tamaño)."""
    x, y, w, h = medidas(cfg)
    _fijar(cfg, x if cx is None else cx, y if cy is None else cy,
           w if ancho is None else ancho, h if alto is None else alto)


def escalar(cfg: ConfigAreaControl, factor: float) -> None:
    """Agranda (>1) o reduce (<1) el área alrededor de su centro conservando
    la proporción (si choca con el borde de la imagen, no la deforma)."""
    x, y, w, h = medidas(cfg)
    # El factor máximo/mínimo que admiten ambos lados, para no deformarla.
    f = min(factor, 1.0 / w, 1.0 / h) if factor > 1 else max(factor, AREA_MINIMA / w, AREA_MINIMA / h)
    _fijar(cfg, x, y, w * f, h * f)


def mover(cfg: ConfigAreaControl, dx: float = 0.0, dy: float = 0.0) -> None:
    x, y, w, h = medidas(cfg)
    _fijar(cfg, x + dx, y + dy, w, h)


def centrar(cfg: ConfigAreaControl) -> None:
    _, _, w, h = medidas(cfg)
    _fijar(cfg, 0.5, 0.5, w, h)


def restaurar(cfg: ConfigAreaControl) -> None:
    d = ConfigAreaControl()
    cfg.x_min, cfg.x_max, cfg.y_min, cfg.y_max = d.x_min, d.x_max, d.y_min, d.y_max


# ----------------------------------------------------------------- detección

@dataclass
class LecturaArea:
    caja: tuple[float, float, float, float]
    ref: tuple[float, float] | None     # punto de referencia (fracciones) o None
    zona: str = DESCONOCIDA             # DENTRO | IZQUIERDA | DERECHA | ARRIBA | ABAJO | —
    armada: bool = False                # un cruce ahora dispararía
    cruce: str | None = None            # borde cruzado en ESTE fotograma
    accion: str = ""                    # acción ejecutada por el cruce (o vacío)
    motivo: str = ""                    # por qué un cruce no ejecutó nada
    t_cruce: float = -1e9               # instante del último cruce (para resaltarlo)
    borde_cruce: str | None = None      # último borde cruzado


class DetectorArea:
    def __init__(self, cfg: ConfigAreaControl):
        self.cfg = cfg
        self._caja: tuple[float, float, float, float] | None = None
        self.t_ultimo_disparo = -1e9
        self.t_cruce = -1e9
        self.borde_cruce: str | None = None
        self.reentrada = False      # en el último fotograma volvió a entrar tras un disparo
        self.reiniciar()

    def reiniciar(self) -> None:
        """Olvida dónde estaba el punto (mano perdida, área cambiada)."""
        self.zona = DESCONOCIDA
        self.armada = False
        self.disparada = False      # el último cruce ejecutó una acción y aún no se ha vuelto a entrar
        self.pendiente: tuple[str, float] | None = None   # cruce esperando confirmación

    def consumir(self) -> None:
        """El movimiento en curso ya produjo una acción por otra vía (un
        deslizamiento o el scroll): el cruce de este recorrido no cuenta."""
        self.armada = False
        self.pendiente = None

    def cancelar_pendiente(self) -> None:
        """La mano no se ve en este fotograma: un cruce sin confirmar se anula."""
        self.pendiente = None

    def _clasificar(self, x: float, y: float) -> str | None:
        """Zona con histéresis: None = franja intermedia (se conserva la anterior)."""
        x0, y0, x1, y1 = self._caja
        m = self.cfg.margen
        if x0 + m <= x <= x1 - m and y0 + m <= y <= y1 - m:
            return DENTRO
        exceso = {IZQUIERDA: x0 - m - x, DERECHA: x - (x1 + m), ARRIBA: y0 - m - y, ABAJO: y - (y1 + m)}
        borde, valor = max(exceso.items(), key=lambda kv: kv[1])
        return borde if valor > 0 else None

    def actualizar(self, t: float, ref: tuple[float, float] | None,
                   puede_armar: bool = True) -> LecturaArea:
        """Procesa la posición del punto de referencia en un fotograma.
        `cruce` se rellena solo cuando se confirma una salida que empezó
        estando armada y ha pasado el cooldown. `puede_armar`: False mientras
        dura un movimiento que ya produjo una acción (no se rearma dentro)."""
        c = caja(self.cfg)
        if c != self._caja:
            self._caja = c
            self.reiniciar()
        lec = LecturaArea(caja=c, ref=ref)
        reentrada = False
        if ref is None:
            self.zona = DESCONOCIDA
            self.armada = False
        else:
            nueva = self._clasificar(*ref)
            if nueva == DENTRO:
                if self.zona != DENTRO and self.disparada:
                    reentrada = True
                self.zona = DENTRO
                self.armada = self.armada or puede_armar
                self.disparada = False
                self.pendiente = None
            elif nueva is not None:
                if self.zona == DENTRO and self.armada:
                    self.armada = False
                    self.pendiente = (nueva, t)
                elif self.zona == DENTRO:
                    # Salió, pero el recorrido ya se había usado: no es un cruce nuevo.
                    self.t_cruce, self.borde_cruce = t, nueva
                    lec.motivo = "movimiento ya usado"
                self.zona = nueva
            if self.pendiente is not None:
                borde, t0 = self.pendiente
                if self.zona != borde:
                    self.pendiente = None          # cambió de zona: no se confirma
                elif t - t0 >= self.cfg.confirmacion_ms / 1000:
                    self.pendiente = None
                    self.t_cruce, self.borde_cruce = t, borde
                    if t - self.t_ultimo_disparo >= self.cfg.cooldown_ms / 1000:
                        lec.cruce = borde
                    else:
                        lec.motivo = "cooldown"
        lec.zona, lec.armada = self.zona, self.armada
        lec.t_cruce, lec.borde_cruce = self.t_cruce, self.borde_cruce
        self.reentrada = reentrada
        return lec

    def disparo(self, t: float) -> None:
        """El cruce de este fotograma ejecutó una acción."""
        self.t_ultimo_disparo = t
        self.disparada = True

    @property
    def esperando_reentrada(self) -> bool:
        return self.disparada
