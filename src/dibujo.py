"""Superposiciones sobre el vídeo (en memoria; nunca se guarda ninguna imagen)."""

from __future__ import annotations

import math
import unicodedata
from collections import deque
from functools import lru_cache

import cv2
import numpy as np

from . import clic as pinza
from .controlador import MOUSE_CLICK, EstadoMotor
from .deteccion import CONEXIONES, Mano

BLANCO = (245, 245, 245)
GRIS = (150, 150, 150)
GRIS_OSCURO = (80, 80, 80)
PUNTAS = (4, 8, 12, 16, 20)
FILAS_PANEL = 8
PANEL_ANCHO = 380
PANEL_ALTO = 6 + 19 * FILAS_PANEL + 8


# Color FIJO de cada dedo (BGR), siempre el mismo en todos los fotogramas:
# pulgar naranja rojizo, índice verde, medio azul, anular magenta, meñique
# amarillo. Tonos separados entre sí para que no se confundan ni atenuados.
# Extendido: color pleno, trazo grueso, articulaciones rellenas y anillo en la
# punta. Doblado: el MISMO color más tenue, trazo fino y articulaciones huecas.
COLORES_DEDOS = ((40, 120, 255), (80, 220, 80), (255, 165, 50), (220, 90, 220), (60, 215, 240))
COLOR_PALMA = (170, 170, 170)
ACENTO = (60, 200, 255)        # ámbar: cruce de un borde del área de control
COLOR_AREA = (255, 215, 150)   # azul claro: área de control (distinta del área gris del puntero)
COLOR_AREA_TENUE = (150, 125, 85)
_DEDO_DE = {}
for _d, _idx in enumerate(((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))):
    for _i in _idx:
        _DEDO_DE[_i] = _d
NOMBRES = ("pulgar", "índice", "medio", "anular", "meñique")

# Escala de las coordenadas de la imagen original a la vista donde se dibuja
# (la vista puede estar reducida). La fija dibujar() en cada fotograma.
_ESCALA = [1.0]


def _p(v) -> tuple[int, int]:
    """Punto ya en coordenadas de la vista."""
    return int(round(float(v[0]))), int(round(float(v[1])))


def _q(v) -> tuple[int, int]:
    """Punto en coordenadas de la imagen original (landmarks, ejes) -> vista."""
    e = _ESCALA[0]
    return int(round(float(v[0]) * e)), int(round(float(v[1]) * e))


def _atenuar(color: tuple[int, int, int], f: float = 0.55) -> tuple[int, int, int]:
    return tuple(int(c * f) for c in color)


COLORES_DOBLADOS = tuple(_atenuar(c) for c in COLORES_DEDOS)
# Segmentos de cada dedo (incluida muñeca -> base del pulgar) y de la palma.
_SEGMENTOS_DEDO = tuple((a, b, _DEDO_DE[b]) for a, b in CONEXIONES
                        if (a == 0 and b == 1) or (_DEDO_DE.get(a) is not None and _DEDO_DE.get(a) == _DEDO_DE.get(b)))
_SEGMENTOS_PALMA = tuple((a, b) for a, b in CONEXIONES
                         if not ((a == 0 and b == 1) or (_DEDO_DE.get(a) is not None and _DEDO_DE.get(a) == _DEDO_DE.get(b))))


def dibujar_mano(img: np.ndarray, mano: Mano, extendidos: list[str] | None = None) -> None:
    """Esqueleto de la mano con la identidad de cada dedo (ver COLORES_DEDOS)."""
    pts = [_q(q) for q in mano.puntos]
    ext = [NOMBRES[d] in (extendidos or ()) for d in range(5)]
    for a, b in _SEGMENTOS_PALMA:
        cv2.line(img, pts[a], pts[b], COLOR_PALMA, 1, cv2.LINE_AA)
    for a, b, d in _SEGMENTOS_DEDO:
        if ext[d]:
            cv2.line(img, pts[a], pts[b], COLORES_DEDOS[d], 3, cv2.LINE_AA)
        else:
            cv2.line(img, pts[a], pts[b], COLORES_DOBLADOS[d], 2, cv2.LINE_AA)
    cv2.circle(img, pts[0], 4, BLANCO, -1, cv2.LINE_AA)
    for i in range(1, 21):
        d = _DEDO_DE[i]
        q = pts[i]
        r = 5 if i in PUNTAS else 3
        if ext[d]:
            cv2.circle(img, q, r, COLORES_DEDOS[d], -1, cv2.LINE_AA)
            cv2.circle(img, q, r, (0, 0, 0), 1, cv2.LINE_AA)
        else:
            # Hueca con el borde del color del dedo: se ve doblado sin perder su identidad.
            cv2.circle(img, q, r, (20, 20, 20), -1, cv2.LINE_AA)
            cv2.circle(img, q, r, COLORES_DEDOS[d], 1, cv2.LINE_AA)
    for d in range(5):
        if ext[d]:
            cv2.circle(img, pts[PUNTAS[d]], 10, COLORES_DEDOS[d], 2, cv2.LINE_AA)


ETIQUETA_ACCION = {
    "WORKSPACE SIGUIENTE": "WS SIG.", "WORKSPACE ANTERIOR": "WS ANT.",
    "SCROLL ARRIBA": "SCROLL ARRIBA", "SCROLL ABAJO": "SCROLL ABAJO",
    "PESTAÑA SIGUIENTE": "PEST. SIG.", "PESTAÑA ANTERIOR": "PEST. ANT.",
}


def dibujar_area(img: np.ndarray, caja: tuple[float, float, float, float], est: EstadoMotor,
                 etiquetas: dict[str, str] | None = None) -> None:
    """Área de control: contorno con esquinas marcadas, punto de referencia,
    acción de cada borde y el borde cruzado resaltado unos instantes.
    Discontinua mientras espera a que la mano vuelva a entrar."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = int(caja[0] * w), int(caja[1] * h), int(caja[2] * w) - 1, int(caja[3] * h) - 1
    lec = est.area
    esperando = lec is not None and lec.zona not in ("DENTRO", "—") and not lec.armada
    esquinas = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    if esperando:
        for i in range(4):
            _discontinua(img, esquinas[i], esquinas[(i + 1) % 4], COLOR_AREA_TENUE, 1, 8, 6)
    else:
        cv2.rectangle(img, (x0, y0), (x1, y1), COLOR_AREA_TENUE, 1)
    # Esquinas en L (se ven con cualquier fondo)
    L = max(10, min(22, (x1 - x0) // 8, (y1 - y0) // 8))
    for (cx, cy), (sx, sy) in zip(esquinas, ((1, 1), (-1, 1), (-1, -1), (1, -1))):
        cv2.line(img, (cx, cy), (cx + sx * L, cy), COLOR_AREA, 3, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + sy * L), COLOR_AREA, 3, cv2.LINE_AA)
    bordes = {"IZQUIERDA": ((x0, y0), (x0, y1)), "DERECHA": ((x1, y0), (x1, y1)),
              "ARRIBA": ((x0, y0), (x1, y0)), "ABAJO": ((x0, y1), (x1, y1))}
    if lec is not None and lec.borde_cruce in bordes and est.t_fotograma - lec.t_cruce < 0.6:
        a, b = bordes[lec.borde_cruce]
        cv2.line(img, a, b, ACENTO if lec.accion else GRIS, 4, cv2.LINE_AA)
    for borde, txt in (etiquetas or {}).items():
        txt = ETIQUETA_ACCION.get(txt, txt)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        org = {"IZQUIERDA": (x0 + 6, (y0 + y1) // 2), "DERECHA": (x1 - tw - 6, (y0 + y1) // 2),
               "ARRIBA": ((x0 + x1 - tw) // 2, y0 + th + 6), "ABAJO": ((x0 + x1 - tw) // 2, y1 - 6)}[borde]
        _texto(img, txt, org, 0.38, COLOR_AREA)
    if lec is not None and lec.ref is not None:
        r = (int(lec.ref[0] * w), int(lec.ref[1] * h))
        color = BLANCO if lec.zona == "DENTRO" else ACENTO
        cv2.circle(img, r, 4, color, -1, cv2.LINE_AA)
        cv2.circle(img, r, 8, color, 1, cv2.LINE_AA)


def _origen_ejes(img: np.ndarray, est: EstadoMotor) -> tuple[int, int]:
    """Cruce de los ejes: el punto neutral de la mano o, sin él, el centro de la imagen."""
    h, w = img.shape[:2]
    if est.ejes is None:
        return w // 2, h // 2
    ox, oy = _q(est.ejes.origen)
    return min(max(ox, 0), w - 1), min(max(oy, 0), h - 1)


def dibujar_ejes(img: np.ndarray, est: EstadoMotor) -> None:
    """Ejes X/Y, los cuatro cuadrantes, la zona muerta y el desplazamiento de la mano."""
    h, w = img.shape[:2]
    ox, oy = _origen_ejes(img, est)
    lec = est.ejes
    activo = lec.cuadrante if lec is not None and est.mano is not None else None
    cv2.line(img, (0, oy), (w - 1, oy), GRIS_OSCURO, 1, cv2.LINE_AA)
    cv2.line(img, (ox, 0), (ox, h - 1), GRIS_OSCURO, 1, cv2.LINE_AA)
    # Semieje activo (la mano solo ha salido de la zona muerta por un eje)
    semiejes = {"EJE X-": (0, oy), "EJE X+": (w - 1, oy), "EJE Y-": (ox, 0), "EJE Y+": (ox, h - 1)}
    if activo in semiejes:
        cv2.line(img, (ox, oy), semiejes[activo], BLANCO, 2, cv2.LINE_AA)
    _texto(img, "X-", (6, oy - 6), 0.42, GRIS)
    _texto(img, "X+", (w - 26, oy - 6), 0.42, GRIS)
    # "Y-" bajo el panel de texto si el eje vertical pasa por debajo de él
    _texto(img, "Y-", (ox + 6, 14 if ox + 6 > PANEL_ANCHO else PANEL_ALTO + 14), 0.42, GRIS)
    _texto(img, "Y+", (ox + 6, h - 6), 0.42, GRIS)
    # Etiquetas de cuadrante a media distancia de cada semieje; la activa en blanco.
    for nombre, (x, y) in (("Q1 X+ Y-", ((ox + w) // 2 - 30, oy - 10)),
                           ("Q2 X- Y-", (ox // 2 - 30, oy - 10)),
                           ("Q3 X- Y+", (ox // 2 - 30, oy + 20)),
                           ("Q4 X+ Y+", ((ox + w) // 2 - 30, oy + 20))):
        _texto(img, nombre, (x, y), 0.42, BLANCO if nombre == activo else GRIS_OSCURO,
               2 if nombre == activo else 1)
    if lec is None or est.mano is None or est.palma <= 0:
        return
    # Zona muerta: rectángulo alrededor del punto neutral (resaltado si la mano está dentro).
    zx, zy = int(lec.zona_x * est.palma * _ESCALA[0]), int(lec.zona_y * est.palma * _ESCALA[0])
    color = BLANCO if lec.en_zona_muerta else GRIS
    cv2.rectangle(img, (ox - zx, oy - zy), (ox + zx, oy + zy), color, 1, cv2.LINE_AA)
    # Desplazamiento real: vector desde el punto neutral hasta la mano.
    px, py = _q(lec.pos)
    if not lec.en_zona_muerta:
        cv2.arrowedLine(img, (ox, oy), (px, py), BLANCO, 2, cv2.LINE_AA, tipLength=0.12)


def dibujar_guias(img: np.ndarray, est: EstadoMotor) -> None:
    dibujar_ejes(img, est)
    if est.mano is None:
        return
    c = est.mano.centro_palma
    # Punto de seguimiento
    cv2.circle(img, _q(c), 6, BLANCO, 2, cv2.LINE_AA)
    # Arco de progreso para gestos mantenidos (activación, pausa, confirmación)
    if 0.0 < est.progreso < 1.0:
        r = max(18, int(est.palma * 0.6 * _ESCALA[0]))
        cv2.ellipse(img, _q(c), (r, r), -90, 0, 360 * est.progreso, BLANCO, 3, cv2.LINE_AA)


def estado_visual(est: EstadoMotor) -> str:
    """ESTABLE | INCIERTO | PERDIDO | BLOQUEADO | SIN MANO (para marcos y etiquetas)."""
    if est.bloqueado:
        return "BLOQUEADO"
    if est.seguimiento.startswith("PERDIDO"):
        return "PERDIDO"
    if est.mano is None:
        return "SIN MANO"
    if est.seguimiento.startswith("INCIERTO"):
        return "INCIERTO"
    return "ESTABLE"


def _discontinua(img, a, b, color, grosor, trazo=10, hueco=8) -> None:
    a, b = np.array(a, float), np.array(b, float)
    n = float(np.linalg.norm(b - a))
    if n < 1:
        return
    d = (b - a) / n
    x = 0.0
    while x < n:
        cv2.line(img, _p(a + d * x), _p(a + d * min(x + trazo, n)), color, grosor, cv2.LINE_AA)
        x += trazo + hueco


def dibujar_marco(img: np.ndarray, est: EstadoMotor) -> None:
    """Marco del vídeo según el estado del seguimiento:
    ESTABLE fino continuo · INCIERTO discontinuo · PERDIDO punteado oscuro ·
    BLOQUEADO grueso con rótulo central."""
    h, w = img.shape[:2]
    modo = estado_visual(est)
    esquinas = [(1, 1), (w - 2, 1), (w - 2, h - 2), (1, h - 2)]
    if modo == "ESTABLE":
        cv2.rectangle(img, (1, 1), (w - 2, h - 2), BLANCO, 2)
    elif modo == "INCIERTO":
        for i in range(4):
            _discontinua(img, esquinas[i], esquinas[(i + 1) % 4], GRIS, 3)
    elif modo == "PERDIDO":
        for i in range(4):
            _discontinua(img, esquinas[i], esquinas[(i + 1) % 4], GRIS_OSCURO, 3, trazo=3, hueco=9)
    elif modo == "BLOQUEADO":
        cv2.rectangle(img, (3, 3), (w - 4, h - 4), BLANCO, 7)
        txt = "PUNO - BLOQUEADO"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        x0, y0 = (w - tw) // 2, h // 2
        roi = img[max(y0 - th - 14, 0):min(y0 + 14, h), max(x0 - 16, 0):min(x0 + tw + 16, w)]
        roi[:] = roi // 4
        _texto(img, txt, (x0, y0), 0.9, BLANCO, 2)


class Trazo:
    """Recorrido reciente de la punta del índice (solo mientras hay puntero)."""

    def __init__(self, n: int = 24):
        self.puntos: deque = deque(maxlen=n)

    def actualizar(self, est: EstadoMotor) -> None:
        if est.puntero is None:
            self.puntos.clear()
        else:
            self.puntos.append(_q(est.puntero.punta_px))


def dibujar_puntero(img: np.ndarray, est: EstadoMotor, info, trazo: Trazo, area) -> None:
    """Área calibrada (cámara -> pantalla), recorrido del índice, posición
    estimada del cursor dentro del área y minimapa de la pantalla."""
    h, w = img.shape[:2]
    pts = list(trazo.puntos)
    for i in range(1, len(pts)):
        g = 1 + (2 * i) // max(len(pts), 1)
        cv2.line(img, pts[i - 1], pts[i], GRIS if i < len(pts) - 6 else BLANCO, g, cv2.LINE_AA)
    sal = getattr(info, "salida", None) if info is not None else None
    if est.puntero is None and not (sal and sal.puntero_activo):
        return
    if area is not None:
        x0, y0, x1, y1 = area
        a0, a1 = (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h))
        for i, (p, q) in enumerate(((a0, (a1[0], a0[1])), ((a1[0], a0[1]), a1), (a1, (a0[0], a1[1])), ((a0[0], a1[1]), a0))):
            _discontinua(img, p, q, GRIS, 1, 6, 6)
    if sal is None or sal.puntero is None or sal.pantalla is None:
        return
    pan = sal.pantalla
    u = ((sal.puntero[0] - pan.x) / max(pan.ancho - 1, 1), (sal.puntero[1] - pan.y) / max(pan.alto - 1, 1))
    if area is not None:
        x0, y0, x1, y1 = area
        cam = (int((x0 + u[0] * (x1 - x0)) * w), int((y0 + u[1] * (y1 - y0)) * h))
        cv2.drawMarker(img, cam, BLANCO, cv2.MARKER_TILTED_CROSS, 14, 2, cv2.LINE_AA)
    # Minimapa de la pantalla (esquina superior derecha)
    mw = 120
    mh = int(mw * pan.alto / max(pan.ancho, 1))
    mx, my = w - mw - 10, 10
    roi = img[my:my + mh, mx:mx + mw]
    roi[:] = roi // 3
    cv2.rectangle(img, (mx, my), (mx + mw, my + mh), GRIS, 1)
    cv2.circle(img, (mx + int(u[0] * mw), my + int(u[1] * mh)), 4, BLANCO, -1, cv2.LINE_AA)
    _texto(img, f"{sal.puntero[0]:.0f},{sal.puntero[1]:.0f}", (mx + 2, my + mh + 14), 0.4, GRIS)


@lru_cache(maxsize=512)
def _ascii(texto: str) -> str:
    """Las fuentes Hershey de OpenCV no tienen tildes ni eñes."""
    return unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()


def _texto(img, txt, org, escala=0.5, color=BLANCO, grosor=1) -> None:
    cv2.putText(img, _ascii(txt), org, cv2.FONT_HERSHEY_SIMPLEX, escala, (0, 0, 0), grosor + 2, cv2.LINE_AA)
    cv2.putText(img, _ascii(txt), org, cv2.FONT_HERSHEY_SIMPLEX, escala, color, grosor, cv2.LINE_AA)


def textos_ejes(est: EstadoMotor) -> tuple[str, str, str]:
    """(posición X/Y normalizada, desplazamiento en palmas, cuadrante) para mostrar."""
    lec = est.ejes
    if est.mano is None or lec is None:
        return "-", "-", "-"
    pos = (f"X {lec.x_norm:+.2f}  Y {lec.y_norm:+.2f}" if lec.x_norm is not None
           else f"X {lec.pos[0]:.0f}px  Y {lec.pos[1]:.0f}px")
    desp = f"dX {lec.dx:+.2f}  dY {lec.dy:+.2f} palmas"
    cuad = lec.cuadrante + (" (zona muerta)" if lec.en_zona_muerta else "")
    return pos, desp, cuad


def dibujar_panel(img: np.ndarray, est: EstadoMotor, info) -> None:
    """Resumen legible sobre el vídeo: clasificación, ejes, dirección, acción y seguimiento."""
    hay = est.mano is not None
    pos, desp, cuad = textos_ejes(est)
    accion = info.accion if info is not None and info.accion else (est.interpretacion if hay else "-")
    filas = [
        ("ESTADO", est.estado.value + (" (quieta para activar)" if est.fase == "ACTIVANDO" else "")),
        ("MANO", est.clasificacion if hay else "SIN MANO"),
        ("POSICION", pos),
        ("DESPLAZ.", desp),
        ("CUADRANTE", cuad),
        ("DIRECCION", est.movimiento if hay else "-"),
        ("ACCION", accion if accion != "—" else "-"),
        ("SEGUIM.", est.seguimiento),
    ]
    x, y = 12, 22
    # Fondo oscurecido (no opaco): los ejes y la mano siguen viéndose debajo.
    # Solo se toca la región del panel, así que el coste es mínimo.
    x2, y2 = min(PANEL_ANCHO, img.shape[1]), min(PANEL_ALTO, img.shape[0])
    roi = img[6:y2, 6:x2]
    roi[:] = roi // 3
    for k, v in filas:
        _texto(img, f"{k}:", (x, y), 0.42, GRIS)
        _texto(img, v, (x + 92, y), 0.42, BLANCO, 1)
        y += 19
    # Estado de cada dedo (P I M A Me) con el color del dedo: relleno = dedo del
    # gesto reconocido (en el modo clic, pulgar e índice aunque se flexionen);
    # la barra, la puntuación instantánea de extensión (diagnóstico).
    d = est.estado_dedos
    if hay and d is not None:
        h = img.shape[0]
        activos = [NOMBRES[i] in est.dedos for i in range(5)]
        for i, (letra, e, sc) in enumerate(zip(("P", "I", "M", "A", "Me"), activos, d.puntuacion)):
            cx = 22 + i * 34
            c = COLORES_DEDOS[i]
            cv2.circle(img, (cx, h - 46), 11, c if e else COLORES_DOBLADOS[i], -1 if e else 2, cv2.LINE_AA)
            _texto(img, letra, (cx - 6 - (4 if len(letra) > 1 else 0), h - 20), 0.42, BLANCO)
            cv2.line(img, (cx - 11, h - 64), (cx + 11, h - 64), GRIS_OSCURO, 2)
            cv2.line(img, (cx - 11, h - 64), (cx - 11 + int(22 * sc), h - 64), c, 2)
    if info is not None:
        h, w = img.shape[:2]
        x0, y0 = max(w - 300, 0), max(h - 88, 0)
        roi = img[y0:h - 6, x0:w - 6]
        roi[:] = roi // 3
        modo = estado_visual(est)
        conf = f" {est.mano.puntuacion:.2f}" if est.mano is not None else ""
        _texto(img, f"DETECCION: {modo}{conf}", (x0 + 8, h - 48), 0.45,
               BLANCO if modo in ("ESTABLE", "BLOQUEADO") else GRIS, 1)
        _texto(img, f"{info.fps:.0f} FPS proc. / {info.fps_camara:.0f} cam.   inf. {info.inferencia_ms:.0f} ms",
               (x0 + 8, h - 30), 0.42, BLANCO)
        _texto(img, f"latencia {info.latencia_ms:.0f} ms   {info.procesado_ms:.0f} ms/fotograma",
               (x0 + 8, h - 13), 0.42, GRIS)
        m = getattr(info, "metricas", None)
        if m is not None and m.ram_mb:
            _texto(img, f"RAM {m.ram_mb:.0f} MB   CPU {m.cpu:.0f} %" + ("   REPOSO" if info.reposo else ""),
                   (x0 + 8, h - 66), 0.42, BLANCO)


def dibujar_gesto(img: np.ndarray, est: EstadoMotor) -> None:
    """Gesto reconocido en grande (arriba a la derecha del panel): lo que el
    sistema está haciendo ahora, y debajo la lectura instantánea si difiere."""
    if est.mano is None and not est.seguimiento.startswith("PERDIDO"):
        return
    txt = est.clasificacion if est.mano is not None else "SEGUIMIENTO PERDIDO"
    if est.modo_mouse == MOUSE_CLICK:
        txt += " -> MODO CLIC"
        if est.clic is not None and est.t_fotograma - est.clic.t_clic < DESTELLO_CLIC_S:
            txt += ": CLIC"
    elif est.puntero is not None:
        txt += " -> MOVER MOUSE"
    elif est.scroll_objetivo:
        txt += " -> SCROLL"
    h, w = img.shape[:2]
    escala = 0.8
    (tw, th), _ = cv2.getTextSize(_ascii(txt), cv2.FONT_HERSHEY_SIMPLEX, escala, 2)
    x0 = max(PANEL_ANCHO + 14, (w - tw) // 2) if w - tw > 2 * PANEL_ANCHO else max(w - tw - 16, 0)
    y0 = PANEL_ALTO + th + 18 if x0 < PANEL_ANCHO + 14 else th + 18
    roi = img[max(y0 - th - 10, 0):min(y0 + 10, h), max(x0 - 10, 0):min(x0 + tw + 10, w)]
    roi[:] = roi // 3
    _texto(img, txt, (x0, y0), escala, BLANCO, 2)
    if est.mano is not None and est.gesto_crudo != est.gesto:
        _texto(img, f"lectura: {est.gesto_crudo.value}", (x0, y0 + 22), 0.45, GRIS)


# Línea entre las puntas del pulgar y del índice en el modo clic:
# discontinua = sin armar, gris = READY / RELEASED, blanca = PINCH_DETECTED
# (confirmando), ámbar = clic y PINCH_HELD.
DESTELLO_CLIC_S = 0.25


def dibujar_pinza(img: np.ndarray, est: EstadoMotor) -> None:
    lc, mano = est.clic, est.mano
    if lc is None or mano is None:
        return
    a, b = _q(mano.puntos[4]), _q(mano.puntos[8])
    reciente = est.t_fotograma - lc.t_clic < DESTELLO_CLIC_S
    if lc.estado == pinza.ESPERANDO:
        _discontinua(img, a, b, GRIS_OSCURO, 1, 5, 5)
        return
    color = (ACENTO if reciente or lc.estado == pinza.PINCH_HELD
             else BLANCO if lc.estado == pinza.PINCH_DETECTED else GRIS)
    cv2.line(img, a, b, color, 1 if lc.estado in (pinza.READY, pinza.RELEASED) else 2, cv2.LINE_AA)
    m = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
    if reciente:
        cv2.circle(img, m, 6 + int(10 * (est.t_fotograma - lc.t_clic) / DESTELLO_CLIC_S), ACENTO, 2, cv2.LINE_AA)
    # Diagnóstico junto a la pinza: distancia actual / distancia a la que hará clic.
    _texto(img, f"{lc.distancia:.2f}/{lc.umbral:.2f}" if lc.umbral > 0 else f"{lc.distancia:.2f}",
           (m[0] + 8, m[1] - 8), 0.4, color)


_TRAZO = Trazo()


def dibujar(img: np.ndarray, est: EstadoMotor, mostrar_landmarks: bool, mostrar_guias: bool,
            info=None, trazo: Trazo | None = None, area=None, escala: float = 1.0,
            area_control=None, etiquetas_area: dict[str, str] | None = None) -> None:
    """`area`: área de la imagen mapeada a la pantalla (x0, y0, x1, y1) en 0..1.
    `escala`: tamaño de `img` respecto a la imagen en la que se detectó la mano
    (los landmarks y los ejes están en píxeles de esa imagen).
    `area_control`: (x0, y0, x1, y1) del área de control, o None si está desactivada."""
    _ESCALA[0] = escala
    trazo = trazo or _TRAZO
    trazo.actualizar(est)
    if area_control is not None:
        dibujar_area(img, area_control, est, etiquetas_area)
    if est.mano is not None and mostrar_landmarks:
        dibujar_mano(img, est.mano, est.dedos)
    if mostrar_guias:
        dibujar_guias(img, est)
    dibujar_puntero(img, est, info, trazo, area)
    dibujar_pinza(img, est)
    dibujar_marco(img, est)
    dibujar_panel(img, est, info)
    dibujar_gesto(img, est)
    if info is not None and getattr(info, "calibracion", ""):
        h, w = img.shape[:2]
        roi = img[h - 92:h - 56, 0:w]
        roi[:] = roi // 3
        _texto(img, "CALIBRANDO: " + info.calibracion[:70], (10, h - 76), 0.42, BLANCO)
        cv2.rectangle(img, (10, h - 66), (10 + int((w - 20) * info.calibracion_progreso), h - 62), BLANCO, -1)
