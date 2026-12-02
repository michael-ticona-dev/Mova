"""Generador de manos sintéticas (21 landmarks en píxeles) para pruebas.

Modelo: muñeca en el origen, dedos apuntando a -y (arriba en imagen), la
flexión de cada articulación dobla el dedo hacia la cámara (-z), como ocurre
al cerrar la mano frente a la webcam.
"""

from __future__ import annotations

import math

import numpy as np

from src.deteccion import Mano

# Posiciones de los nudillos (MCP) relativas a la muñeca, en "palmas"
MCP = {1: (-0.30, -0.95), 2: (-0.10, -1.00), 3: (0.10, -0.95), 4: (0.28, -0.85)}
LARGOS = {1: (0.45, 0.28, 0.24), 2: (0.50, 0.32, 0.25), 3: (0.47, 0.30, 0.24), 4: (0.36, 0.24, 0.21)}

EXTENDIDO = (0.0, 0.0, 0.0)
DOBLADO = (math.radians(95), math.radians(100), math.radians(60))


def _dedo(base: np.ndarray, largos, flex) -> list[np.ndarray]:
    pts, p, a = [], base.copy(), 0.0
    for L, f in zip(largos, flex):
        a += f
        p = p + L * np.array([0.0, -math.cos(a), -math.sin(a)])
        pts.append(p.copy())
    return pts


def mano(dedos: tuple[bool, bool, bool, bool, bool] = (True,) * 5, *, palma: float = 70.0,
         centro=(320.0, 300.0), rot_deg: float = 0.0, pulgar_arriba: bool = False,
         lado: str = "derecha") -> Mano:
    """dedos: (pulgar, índice, medio, anular, meñique) extendido sí/no."""
    P = np.zeros((21, 3))
    P[0] = (0, 0, 0)
    # Pulgar: CMC, MCP, IP, TIP hacia -x (extendido) o cruzando la palma (doblado)
    if dedos[0]:
        cmc = np.array([-0.25, -0.20, 0.0])
        d = np.array([-0.85, -0.55, 0.0]); d /= np.linalg.norm(d)
        P[1], P[2], P[3], P[4] = cmc, cmc + 0.35 * d, cmc + 0.65 * d, cmc + 0.90 * d
    else:
        P[1] = (-0.25, -0.20, 0.0)
        P[2] = (-0.42, -0.45, -0.10)
        P[3] = (-0.25, -0.62, -0.25)
        P[4] = (-0.05, -0.65, -0.32)
    for i in range(1, 5):
        base = np.array([*MCP[i], 0.0])
        idx = 1 + 4 * i
        P[idx] = base
        P[idx + 1:idx + 4] = _dedo(base, LARGOS[i], EXTENDIDO if dedos[i] else DOBLADO)

    if pulgar_arriba:
        rot_deg += 90.0
        # El pulgar arriba se gira hacia arriba: dirección (-1,0) -> (0,-1)
        if dedos[0]:
            cmc = P[1].copy()
            d = np.array([-1.0, -0.15, 0.0]); d /= np.linalg.norm(d)
            P[2], P[3], P[4] = cmc + 0.35 * d, cmc + 0.65 * d, cmc + 0.95 * d

    r = math.radians(rot_deg)
    R = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    P = P @ R.T
    # Escalar a píxeles: la palma (muñeca -> nudillo medio) mide ~`palma` px
    P *= palma / 1.0
    # Desplazar para que el centroide de la palma quede en `centro`
    c = P[[0, 5, 9, 13, 17], :2].mean(axis=0)
    P[:, 0] += centro[0] - c[0]
    P[:, 1] += centro[1] - c[1]
    return Mano(puntos=P, lateralidad=lado, puntuacion=0.98)


ABIERTA = (True, True, True, True, True)
PUNO = (False, False, False, False, False)
DOS = (False, True, True, False, False)
INDICE = (False, True, False, False, False)
PULGAR = (True, False, False, False, False)


def mano_en(pos, dedos=ABIERTA, palma=70.0, **kw) -> Mano:
    return mano(dedos, palma=palma, centro=pos, **kw)


# ---------------------------------------------------------------------------
# Manos 3D con orientación arbitraria (para probar invariancia a la rotación)
# ---------------------------------------------------------------------------

RELAJADO = (math.radians(12), math.radians(18), math.radians(10))   # dedo extendido natural
A_MEDIAS = (math.radians(55), math.radians(70), math.radians(35))   # doblado sin apretar


def _forma(dedos, flex_ext=EXTENDIDO, flex_dob=DOBLADO) -> np.ndarray:
    """Forma 3D de la mano en «palmas», muñeca en el origen, palma hacia +z
    (hacia la cámara), dedos hacia -y."""
    P = np.zeros((21, 3))
    if dedos[0]:
        cmc = np.array([-0.25, -0.20, 0.0])
        d = np.array([-0.85, -0.55, 0.05]); d /= np.linalg.norm(d)
        P[1], P[2], P[3], P[4] = cmc, cmc + 0.35 * d, cmc + 0.65 * d, cmc + 0.90 * d
    else:
        P[1] = (-0.25, -0.20, 0.0)
        P[2] = (-0.42, -0.45, 0.10)
        P[3] = (-0.25, -0.62, 0.25)
        P[4] = (-0.05, -0.65, 0.32)
    for i in range(1, 5):
        base = np.array([*MCP[i], 0.0])
        idx = 1 + 4 * i
        P[idx] = base
        pts, p, a = [], base.copy(), 0.0
        for L, f in zip(LARGOS[i], flex_ext if dedos[i] else flex_dob):
            a += f
            p = p + L * np.array([0.0, -math.cos(a), math.sin(a)])   # se dobla hacia la palma (+z)
            pts.append(p.copy())
        P[idx + 1:idx + 4] = pts
    return P


def _rot(yaw, pitch, roll) -> np.ndarray:
    """yaw: giro sobre el eje vertical (90° = de costado); pitch: inclinación
    hacia/desde la cámara; roll: rotación en el plano de la imagen."""
    y, p, r = (math.radians(v) for v in (yaw, pitch, roll))
    Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    Rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    return Rz @ Rx @ Ry


def mano3d(dedos=ABIERTA, *, yaw=0.0, pitch=0.0, roll=0.0, palma=70.0, centro=(320.0, 260.0),
           flex_ext=EXTENDIDO, flex_dob=DOBLADO, ruido_mundo=0.0, ruido_img=0.0,
           rng: np.random.Generator | None = None, lado="derecha") -> Mano:
    """Mano con orientación 3D arbitraria. Devuelve landmarks de imagen (px,
    con z en la escala de x, como MediaPipe) y landmarks del mundo (metros)."""
    rng = rng or np.random.default_rng(0)
    F = _forma(dedos, flex_ext, flex_dob)
    # Palma hacia la cámara: en coordenadas de imagen la cámara está en -z.
    F[:, 2] *= -1
    if lado == "izquierda":
        F[:, 0] *= -1
    else:
        # Mano derecha en imagen espejada: pulgar hacia -x (ya lo está).
        pass
    R = _rot(yaw, pitch, roll)
    W = F @ R.T
    mundo = (W - W[[0, 5, 9, 13, 17]].mean(axis=0)) * 0.085   # palma ~8.5 cm
    if ruido_mundo:
        mundo = mundo + rng.normal(0, ruido_mundo, mundo.shape)
    P = W * palma
    c = P[[0, 5, 9, 13, 17], :2].mean(axis=0)
    P[:, 0] += centro[0] - c[0]
    P[:, 1] += centro[1] - c[1]
    if ruido_img:
        P = P + rng.normal(0, ruido_img, P.shape) * np.array([1, 1, 3])   # z mucho más ruidosa
    return Mano(puntos=P, lateralidad=lado, puntuacion=0.97, mundo=mundo)


# ---------------------------------------------------------------------------
# Pulgar anatómico (para las pruebas del pulgar)
# ---------------------------------------------------------------------------
# Proporciones tomadas de la mano de referencia de MediaPipe, en «palmas»
# (muñeca -> nudillo medio = 1): la base del pulgar (CMC) está hacia fuera y
# cerca de la muñeca; metacarpo 0.39, falange proximal 0.32, distal 0.26.
CMC_PULGAR = np.array([-0.30, -0.20, 0.0])
LARGOS_PULGAR = (0.39, 0.32, 0.26)


def _girar(v: np.ndarray, hacia: np.ndarray, grados: float) -> np.ndarray:
    """Gira el vector unitario `v` `grados` hacia la dirección `hacia` (en su plano)."""
    h = hacia - (hacia @ v) * v
    n = np.linalg.norm(h)
    if n < 1e-9:
        return v
    h /= n
    a = math.radians(grados)
    return v * math.cos(a) + h * math.sin(a)


def forma_pulgar(dedos=PUNO, *, abduccion: float = 35.0, palmar: float = 0.0,
                 flex_mcp: float = 0.0, flex_ip: float = 0.0, cmc=None) -> np.ndarray:
    """Forma 3D (palmas; dedos hacia -y, lado del pulgar -x, palma hacia +z,
    como `_forma`) con un pulgar articulado:
      abduccion: ° del metacarpo del pulgar desde el eje de los dedos hacia
                 fuera en el plano de la palma (0 = paralelo al índice, 90 = «L»);
      palmar:    ° de elevación fuera del plano, hacia el lado de la palma;
      flex_mcp, flex_ip: flexión de cada articulación (dobla la punta hacia
                 la palma y hacia el meñique, como al cerrar el pulgar)."""
    F = _forma((False,) + tuple(dedos[1:]))
    c = np.array(CMC_PULGAR if cmc is None else cmc, dtype=float)
    d = np.array([0.0, -1.0, 0.0])
    d = _girar(d, np.array([-1.0, 0.0, 0.0]), abduccion)
    d = _girar(d, np.array([0.0, 0.0, 1.0]), palmar)
    flexion = np.array([0.6, 0.0, 0.8])          # hacia el meñique y la palma
    pts, p = [c], c.copy()
    for largo, f in zip(LARGOS_PULGAR, (0.0, flex_mcp, flex_ip)):
        if f:
            d = _girar(d, flexion, f)
        p = p + largo * d
        pts.append(p.copy())
    F[1:5] = pts
    return F


def mano_desde_forma(F: np.ndarray, *, yaw=0.0, pitch=0.0, roll=0.0, palma=70.0,
                     centro=(640.0, 360.0), lado="derecha", ruido_mundo=0.0, ruido_img=0.0,
                     rng: np.random.Generator | None = None) -> Mano:
    """Coloca una forma (como las de `_forma`) en la imagen con una orientación."""
    rng = rng or np.random.default_rng(0)
    W = F.copy()
    W[:, 2] *= -1
    if lado == "izquierda":
        W[:, 0] *= -1
    W = W @ _rot(yaw, pitch, roll).T
    mundo = (W - W[[0, 5, 9, 13, 17]].mean(axis=0)) * 0.085
    if ruido_mundo:
        mundo = mundo + rng.normal(0, ruido_mundo, mundo.shape)
    P = W * palma
    c = P[[0, 5, 9, 13, 17], :2].mean(axis=0)
    P[:, 0] += centro[0] - c[0]
    P[:, 1] += centro[1] - c[1]
    if ruido_img:
        P = P + rng.normal(0, ruido_img, P.shape) * np.array([1, 1, 3])
    return Mano(puntos=P, lateralidad=lado, puntuacion=0.97, mundo=mundo)


# ---------------------------------------------------------------------------
# Scroll continuo -> «clics» equivalentes (para las pruebas)
# ---------------------------------------------------------------------------

class IntegradorScroll:
    """El motor fija una velocidad objetivo de rueda (clics/s, + = arriba).
    Integrándola se obtienen los clics que se habrían enviado sin la rampa
    de la salida continua: sirve para comprobar dirección, continuidad y
    proporcionalidad del scroll."""

    def __init__(self):
        self.acc = 0.0

    def __call__(self, objetivo: float, dt: float) -> list:
        from src.acciones import TipoAccion
        self.acc += objetivo * dt
        n = int(self.acc)
        if n == 0:
            return []
        self.acc -= n
        return [(TipoAccion.SCROLL_ARRIBA if n > 0 else TipoAccion.SCROLL_ABAJO, abs(n))]


# ---------------------------------------------------------------------------
# Pinza índice-pulgar (clic)
# ---------------------------------------------------------------------------

FLEX_INDICE_PINZA = (30.0, 35.0, 15.0)    # índice apuntando, algo curvado (como al pellizcar)


def forma_pinza(separacion: float = 0.0, *, flex_indice=FLEX_INDICE_PINZA, dedos=INDICE) -> np.ndarray:
    """Forma 3D (como `_forma`) con la punta del pulgar a `separacion` palmas
    de la punta del índice, apartándose hacia fuera y hacia la palma (0 =
    puntas en contacto). El pulgar es una cadena CMC -> MCP -> punta resuelta
    para alcanzar ese punto; si no llega, sus falanges se alargan (es una mano
    sintética: lo que importa es dónde quedan las puntas)."""
    F = _forma(dedos, flex_ext=tuple(math.radians(f) for f in flex_indice))
    T = F[8] + 0.05 * AFUERA + separacion * AFUERA   # en contacto: las yemas, no el mismo punto
    return pulgar_hasta(F, T)


AFUERA = np.array([-0.75, 0.25, 0.60]) / np.linalg.norm([-0.75, 0.25, 0.60])


def pulgar_hasta(F: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Pone en la forma `F` un pulgar (CMC -> MCP -> IP -> punta) cuya punta
    queda en `T` (palmas). Si no llega, sus falanges se alargan."""
    F = F.copy()
    c = CMC_PULGAR.copy()
    v = T - c
    L = float(np.linalg.norm(v))
    meta, resto = LARGOS_PULGAR[0], LARGOS_PULGAR[1] + LARGOS_PULGAR[2]
    k = max(1.0, L / (0.95 * (meta + resto)))
    meta, resto = meta * k, resto * k
    x = (L * L + meta * meta - resto * resto) / (2 * L)
    h = math.sqrt(max(meta * meta - x * x, 0.0))
    codo = np.array([-1.0, 0.0, 0.3])                # el nudillo del pulgar queda hacia fuera
    codo -= (codo @ v) / (L * L) * v
    codo /= np.linalg.norm(codo)
    mcp = c + x * v / L + h * codo
    ip = mcp + (T - mcp) * LARGOS_PULGAR[1] / (LARGOS_PULGAR[1] + LARGOS_PULGAR[2])
    F[1:5] = [c, mcp, ip, T]
    return F


def forma_pinza_flexionada(flex_indice, punta_pulgar) -> np.ndarray:
    """Índice con la flexión `flex_indice` (°) y la punta del pulgar en
    `punta_pulgar(F)` (función de la forma, en palmas): permite juntar las
    puntas flexionando el índice, el pulgar o los dos."""
    F = _forma(INDICE, flex_ext=tuple(math.radians(f) for f in flex_indice))
    return pulgar_hasta(F, np.asarray(punta_pulgar(F), dtype=float))


def mano_pinza(separacion: float = 0.0, **kw) -> Mano:
    """`kw`: orientación/posición de `mano_desde_forma` y `flex_indice`/`dedos` de `forma_pinza`."""
    forma = {k: kw.pop(k) for k in ("flex_indice", "dedos") if k in kw}
    return mano_desde_forma(forma_pinza(separacion, **forma), **kw)
