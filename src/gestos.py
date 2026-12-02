"""Clasificación de la postura de la mano a partir de los 21 landmarks.

Reconocimiento independiente de la orientación
----------------------------------------------
Nada se decide con coordenadas verticales («la punta está más arriba que el
nudillo»), que fallan en cuanto la mano se gira o se pone de costado. Cada
dedo se evalúa con medidas que son invariantes a la rotación y a la escala,
calculadas sobre los landmarks 3D del mundo de MediaPipe (forma real de la
mano en metros) o, si no están, sobre los landmarks de imagen con su z:

  * ángulos de las articulaciones PIP y DIP (rectitud del dedo),
  * ángulo en el nudillo MCP (dedo plegado desde la base),
  * relación cuerda/longitud: distancia MCP->punta frente a la suma de las
    falanges (1.0 = dedo recto, ~0.4 = dedo enroscado),
  * alcance: la punta debe quedar más lejos de la muñeca que la PIP.

Las medidas se combinan en una puntuación 0..1 por dedo. Con histéresis por
dedo (umbral distinto para pasar a extendido y para volver a doblado) un dedo
que está en el límite no parpadea entre estados. Las puntuaciones en la franja
intermedia se tratan como «inciertas»: si afectan a la decisión, la mano se
clasifica como INCIERTA y no se ejecuta ninguna acción.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from .deteccion import ANULAR, INDICE, MEDIO, MENIQUE, MUNECA, PULGAR, Mano


class Gesto(str, Enum):
    NINGUNO = "NINGUNO"
    MANO_ABIERTA = "MANO ABIERTA"
    PUNO = "PUÑO"
    DOS_DEDOS = "DOS DEDOS"
    PULGAR_ARRIBA = "PULGAR ARRIBA"
    INDICE = "ÍNDICE"
    OTRO = "OTRO"
    INCIERTO = "INCIERTA"


NOMBRES_DEDOS = ("pulgar", "índice", "medio", "anular", "meñique")
DEDOS_LARGOS = (INDICE, MEDIO, ANULAR, MENIQUE)

# Puntuación (0..1) a partir de la cual un dedo pasa a extendido / doblado.
# Entre ambos valores el dedo conserva su estado anterior (histéresis).
UMBRAL_EXTENDER = 0.60
UMBRAL_DOBLAR = 0.40
# Sin estado previo, por debajo/encima de esto la lectura es fiable.
UMBRAL_SEGURO_EXT = 0.62
UMBRAL_SEGURO_DOB = 0.38

# Compatibilidad: valores usados antes y que otros módulos podían importar.
ANGULO_DEDO_EXTENDIDO = 155.0
ANGULO_DEDO_DOBLADO = 120.0


def _angulo(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Ángulo en b (grados) entre los segmentos b->a y b->c."""
    v1, v2 = a - b, c - b
    n = math.sqrt(float(v1 @ v1) * float(v2 @ v2))
    if n < 1e-12:
        return 180.0
    return math.degrees(math.acos(max(-1.0, min(1.0, float(v1 @ v2) / n))))


def _rampa(x: float, lo: float, hi: float) -> float:
    """0 por debajo de lo, 1 por encima de hi, lineal entre ambos."""
    return max(0.0, min(1.0, (x - lo) / (hi - lo)))


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    d = a - b
    return math.sqrt(float(d @ d))


# --------------------------------------------------------------- puntuaciones

def puntuar_dedo_largo(p: np.ndarray, dedo: tuple[int, int, int, int]) -> tuple[float, float]:
    """(puntuación 0..1 de extensión, ángulo medio PIP/DIP) de un dedo largo."""
    mcp, pip, dip, tip = (p[i] for i in dedo)
    muneca = p[MUNECA]
    a_pip = _angulo(mcp, pip, dip)
    a_dip = _angulo(pip, dip, tip)
    a_mcp = _angulo(muneca, mcp, pip)
    rect = (a_pip + a_dip) / 2

    falanges = _dist(pip, mcp) + _dist(dip, pip) + _dist(tip, dip)
    cuerda = _dist(tip, mcp) / falanges if falanges > 1e-9 else 0.0
    d_pip = _dist(pip, muneca)
    alcance = _dist(tip, muneca) / d_pip if d_pip > 1e-9 else 0.0

    s_rect = _rampa(rect, 115.0, 160.0)
    s_cuerda = _rampa(cuerda, 0.60, 0.92)
    s_mcp = _rampa(a_mcp, 110.0, 150.0)
    s_alcance = _rampa(alcance, 1.0, 1.35)
    puntuacion = 0.40 * s_rect + 0.30 * s_cuerda + 0.15 * s_mcp + 0.15 * s_alcance
    return puntuacion, rect


@dataclass
class MedidasPulgar:
    """Medidas del pulgar en el marco PROPIO de la palma (invariantes a la
    rotación, a la escala y a la lateralidad):
      x = radial (del meñique hacia el índice, es decir, hacia el pulgar),
      y = hacia los dedos (muñeca -> nudillo medio, ortogonalizado),
    Distancias en anchos de palma (nudillo índice -> nudillo meñique)."""
    rectitud: float      # ° media de los ángulos MCP e IP (180 = recto)
    separacion: float    # punta -> landmark más cercano de los dedos largos
    abduccion: float     # ° (con signo) entre MCP->punta y el metacarpo del índice
    direccion: float     # componente radial de la dirección MCP->punta (-1..1); < 0 = cruza la palma
    lejania: float       # punta -> centro de la palma
    elevacion: float     # ° de la dirección MCP->punta fuera del plano de la palma
    cuerda: float        # |CMC->punta| / longitud del pulgar (1 = recto; ~0.7 = doblado)


def _ancho_palma(p: np.ndarray) -> float:
    return max(_dist(p[INDICE[0]], p[MENIQUE[0]]), 0.6 * _dist(p[MUNECA], p[MEDIO[0]]), 1e-9)


def medidas_pulgar_completas(p: np.ndarray) -> MedidasPulgar:
    cmc, mcp, ip, tip = (p[i] for i in PULGAR)
    rect = (_angulo(cmc, mcp, ip) + _angulo(mcp, ip, tip)) / 2
    ancho = _ancho_palma(p)
    resto = p[5:21] - tip
    separacion = math.sqrt(float(np.min(np.einsum("ij,ij->i", resto, resto)))) / ancho
    # Marco de la palma
    x = p[INDICE[0]] - p[MENIQUE[0]]
    nx = math.sqrt(float(x @ x)) or 1e-12
    x = x / nx
    y = p[MEDIO[0]] - p[MUNECA]
    y = y - float(y @ x) * x
    ny = math.sqrt(float(y @ y)) or 1e-12
    y = y / ny
    n = np.cross(x, y)
    u = tip - mcp
    nu = math.sqrt(float(u @ u))
    u = u / nu if nu > 1e-12 else u
    direccion = float(u @ x)
    elevacion = math.degrees(math.asin(min(1.0, abs(float(u @ n)))))
    centro = p[[0, 5, 9, 13, 17]].mean(axis=0)
    lejania = _dist(tip, centro) / ancho
    meta = p[INDICE[0]] - p[MUNECA]
    abd = _angulo(tip, mcp, mcp + meta)
    if float((tip - mcp) @ x) < 0:
        abd = -abd
    largo = _dist(mcp, cmc) + _dist(ip, mcp) + _dist(tip, ip)
    cuerda = _dist(tip, cmc) / largo if largo > 1e-12 else 0.0
    return MedidasPulgar(rect, separacion, abd, direccion, lejania, elevacion, cuerda)


def medidas_pulgar(p: np.ndarray) -> tuple[float, float, float]:
    """(rectitud °, separación, abducción °) del pulgar, invariantes a la
    orientación y a la escala:

      * rectitud: media de los ángulos en MCP e IP (180° = recto);
      * separación: distancia de la punta del pulgar al landmark más cercano
        de los cuatro dedos largos, en anchos de palma. Un pulgar relajado,
        pegado al índice o apoyado sobre los dedos doblados queda a menos de
        ~0.5 anchos aunque esté recto; fuera («L», pulgar arriba) a ~1;
      * abducción: ángulo entre el pulgar (MCP->punta) y el metacarpo del
        índice (muñeca->MCP), con signo: negativo si la punta va hacia el
        meñique (pulgar cruzando la palma)."""
    cmc, mcp, ip, tip = (p[i] for i in PULGAR)
    rect = (_angulo(cmc, mcp, ip) + _angulo(mcp, ip, tip)) / 2
    ancho = max(_dist(p[INDICE[0]], p[MENIQUE[0]]), 0.6 * _dist(p[MUNECA], p[MEDIO[0]]), 1e-9)
    resto = p[5:21] - tip
    separacion = math.sqrt(float(np.min(np.einsum("ij,ij->i", resto, resto)))) / ancho
    meta = p[INDICE[0]] - p[MUNECA]
    abd = _angulo(tip, mcp, mcp + meta)
    # Signo: hacia el lado del pulgar (lejos del meñique) o cruzando la palma.
    lateral = p[INDICE[0]] - p[MENIQUE[0]]
    if float((tip - mcp) @ lateral) < 0:
        abd = -abd
    return rect, separacion, abd


def puntuar_pulgar(p: np.ndarray) -> tuple[float, float]:
    """(puntuación 0..1 de EXTENSIÓN, ángulo medio). ¿Está el pulgar levantado?

    Lógica propia del pulgar (su anatomía no es la de los dedos largos), en el
    marco de la palma, así que vale igual de frente, girada, inclinada, de
    costado y para la mano izquierda o la derecha. Extendido =
      * apunta hacia FUERA o hacia la cámara, no hacia el meñique
        (`direccion`: un pulgar doblado cruza la palma y apunta al meñique);
      * su punta está SEPARADA de los dedos largos y LEJOS del centro de la
        palma (un pulgar recto pero pegado al índice no está levantado);
      * y es razonablemente recto (solo matiza: un pulgar arriba con la IP
        algo flexionada sigue contando).
    Sirve para el pulgar vertical («pulgar arriba»), lateral («L»), separado
    hacia la cámara (abducción palmar) y el pulgar natural de la mano abierta,
    cuya base ya está desplazada hacia fuera: su ángulo con el índice es
    pequeño (~15°) aunque esté claramente levantado.

    Con el índice, un pulgar levantado o no da el mismo gesto (el puntero);
    el motor lo usa para elegir el modo del mouse (mover o clic)."""
    return _puntuar_pulgar(medidas_pulgar_completas(p))


def _puntuar_pulgar(m: MedidasPulgar) -> tuple[float, float]:
    s_dir = _rampa(m.direccion, -0.15, 0.10)
    s_sep = _rampa(m.separacion, 0.42, 0.62)
    s_lejos = _rampa(m.lejania, 0.98, 1.20)
    # Rectitud: ángulos articulares o, si el ruido de profundidad los
    # estropea, la relación cuerda/longitud (mucho menos sensible al ruido).
    s_rect = max(_rampa(m.rectitud, 135.0, 158.0), _rampa(m.cuerda, 0.88, 0.95))
    s = s_dir * min(s_sep, s_lejos) * (0.55 + 0.45 * s_rect)
    return s, m.rectitud


def puntuar_pulgar_fuera(p: np.ndarray) -> float:
    """0..1: pulgar CLARAMENTE abierto hacia fuera («pistola» / «L»), con el
    criterio estricto de siempre: separado de la mano Y formando un ángulo
    claro con el índice. Solo se usa con `exigir_pulgar` (dos dedos con el
    pulgar claramente fuera no cuentan) y como diagnóstico."""
    rect, sep, abd = medidas_pulgar(p)
    s_rect = _rampa(rect, 120.0, 150.0)
    s_sep = _rampa(sep, 0.60, 1.00)
    s_abd = _rampa(abd, 22.0, 42.0)
    return min(s_sep, s_abd) * (0.75 + 0.25 * s_rect)


# ------------------------------------------------------------------ estados

@dataclass
class EstadoDedos:
    extendidos: tuple[bool, bool, bool, bool, bool]
    rectitud: tuple[float, float, float, float, float]   # ángulo medio por dedo
    puntuacion: tuple[float, ...] = (0.0,) * 5            # 0 = doblado, 1 = extendido
    inciertos: tuple[bool, ...] = (False,) * 5            # lectura dentro de la franja dudosa
    # 0..1: pulgar CLARAMENTE abierto hacia fuera («L»). Distinto de
    # puntuacion[0] (¿está levantado?). Solo para `exigir_pulgar` y diagnóstico.
    pulgar_fuera: float = 0.0
    # Pinza: distancia punta del pulgar (4) -> punta del índice (8) y alcance
    # de la punta del índice desde el centro de la palma, ambos en LONGITUDES
    # DE PALMA (muñeca -> nudillo medio): no dependen de la distancia a la
    # cámara. Ver `medir_pinza`.
    pinza: float = math.inf
    alcance_indice: float = 0.0
    # Cuánto «manda» la pinza: distancia 4-8 dividida entre la distancia de la
    # punta del pulgar al dedo largo más cercano de medio, anular o meñique.
    # < 1: la punta del pulgar va hacia la del índice (pinza, aunque los dos
    # dedos estén flexionados); en un puño el pulgar descansa sobre los otros.
    pinza_dominancia: float = math.inf
    # Punta del pulgar -> centro de la palma (anchos de palma): un pulgar
    # recogido queda pegado a la palma (< ~1); opuesto para pellizcar, no.
    pulgar_lejania: float = 0.0
    # Última falange del pulgar (3 -> 4), en longitudes de palma. Un hueso no
    # cambia de largo: si sale mucho más largo de lo posible, la punta del
    # pulgar está mal estimada y la distancia de la pinza no es fiable.
    falange_pulgar: float = 0.0

    @property
    def pinza_fiable(self) -> bool:
        return self.falange_pulgar <= FALANGE_PULGAR_MAX

    @property
    def cantidad(self) -> int:
        return sum(self.extendidos)

    @property
    def nombres(self) -> list[str]:
        return [n for n, e in zip(NOMBRES_DEDOS, self.extendidos) if e]


# Largo máximo plausible de la última falange del pulgar (longitudes de
# palma). Sintético: 0,42; con la punta mal estimada encima del índice, 0,83.
# Real (adulto): ~0,3. Sin validar con landmarks reales (tools/probar_mouse.py).
FALANGE_PULGAR_MAX = 0.70


def _largo_palma(p: np.ndarray) -> float:
    """Muñeca -> nudillo medio (con mínimo por la anchura de la palma): una
    medida rígida de la mano, que no cambia al mover los dedos."""
    return max(_dist(p[MUNECA], p[MEDIO[0]]), 1.1 * _dist(p[INDICE[0]], p[MENIQUE[0]]), 1e-9)


def medir_pinza(p: np.ndarray) -> tuple[float, float, float]:
    """(distancia entre las puntas del pulgar y del índice, alcance de la
    punta del índice desde el centro de la palma, en longitudes de palma; y
    dominancia de la pinza, ver EstadoDedos.pinza_dominancia).

    Normalizar por la palma hace que el umbral valga igual con la mano cerca
    o lejos de la cámara. Con los landmarks del mundo (metros) la medida es
    además 3D: no cambia al girar la mano."""
    largo = _largo_palma(p)
    centro = p[[0, 5, 9, 13, 17]].mean(axis=0)
    d48 = _dist(p[PULGAR[3]], p[INDICE[3]])
    resto = p[9:21] - p[PULGAR[3]]
    otros = math.sqrt(float(np.min(np.einsum("ij,ij->i", resto, resto))))
    return d48 / largo, _dist(p[INDICE[3]], centro) / largo, d48 / max(otros, 1e-9)


def _puntuaciones(p: np.ndarray) -> tuple[list[float], list[float], MedidasPulgar]:
    sc, rc = [], []
    mp = medidas_pulgar_completas(p)
    s, r = _puntuar_pulgar(mp)
    sc.append(s)
    rc.append(r)
    for dedo in DEDOS_LARGOS:
        s, r = puntuar_dedo_largo(p, dedo)
        sc.append(s)
        rc.append(r)
    return sc, rc, mp


def analizar_dedos(p: np.ndarray, previos: tuple[bool, ...] | None = None) -> EstadoDedos:
    """p: (21, 3) (mundo en metros o imagen en píxeles: es invariante a la escala).
    `previos`: estado anterior de cada dedo para aplicar histéresis."""
    sc, rc, mp = _puntuaciones(p)
    ext, inc = [], []
    for i, s in enumerate(sc):
        if previos is not None:
            # Con estado previo, la franja intermedia conserva ese estado.
            e = s >= UMBRAL_DOBLAR if previos[i] else s >= UMBRAL_EXTENDER
            dudoso = False
        else:
            e = s >= 0.5
            dudoso = UMBRAL_SEGURO_DOB < s < UMBRAL_SEGURO_EXT
        ext.append(bool(e))
        inc.append(bool(dudoso))
    pinza, alcance, dominancia = medir_pinza(p)
    return EstadoDedos(extendidos=tuple(ext), rectitud=tuple(rc),
                       puntuacion=tuple(sc), inciertos=tuple(inc),
                       pulgar_fuera=puntuar_pulgar_fuera(p),
                       pinza=pinza, alcance_indice=alcance,
                       pinza_dominancia=dominancia, pulgar_lejania=mp.lejania,
                       falange_pulgar=_dist(p[PULGAR[2]], p[PULGAR[3]]) / _largo_palma(p))


# --------------------------------------------------------------- orientación

@dataclass
class Orientacion:
    giro: float = 0.0          # 0° = palma/dorso de frente a la cámara, 90° = de costado
    cara: str = "—"            # PALMA | DORSO
    inclinacion: float = 0.0   # rotación en el plano de la imagen (0° = dedos hacia arriba)
    cabeceo: float = 0.0       # + = dedos hacia la cámara, - = alejándose

    @property
    def vista(self) -> str:
        if self.giro < 30:
            return "FRONTAL"
        if self.giro < 60:
            return "GIRADA"
        return "DE COSTADO"

    @property
    def texto(self) -> str:
        return (f"{self.vista} {self.giro:.0f}° · {self.cara} · "
                f"incl. {self.inclinacion:+.0f}° · cab. {self.cabeceo:+.0f}°")


def estimar_orientacion(mano: Mano) -> Orientacion:
    """Normal de la palma (muñeca, nudillo índice, nudillo meñique) en 3D."""
    w = mano.puntos_3d
    vi, vm = w[INDICE[0]] - w[MUNECA], w[MENIQUE[0]] - w[MUNECA]
    n = np.cross(vi, vm)
    nn = float(np.linalg.norm(n))
    if nn < 1e-12:
        return Orientacion()
    n /= nn
    giro = math.degrees(math.acos(min(1.0, abs(float(n[2])))))
    # Imagen espejada: mano derecha con la palma hacia la cámara => n_z > 0.
    hacia_camara = (n[2] > 0) == (mano.lateralidad == "derecha")
    eje = w[[5, 9, 13, 17]].mean(axis=0) - w[MUNECA]
    ne = float(np.linalg.norm(eje)) or 1e-12
    cabeceo = math.degrees(math.asin(max(-1.0, min(1.0, -float(eje[2]) / ne))))
    e2 = mano.puntos[[5, 9, 13, 17], :2].mean(axis=0) - mano.puntos[MUNECA, :2]
    inclinacion = math.degrees(math.atan2(float(e2[0]), -float(e2[1])))
    return Orientacion(giro=giro, cara="PALMA" if hacia_camara else "DORSO",
                       inclinacion=inclinacion, cabeceo=cabeceo)


# -------------------------------------------------------------- clasificación

# Pinza índice-pulgar cerrada (clic): al juntar las puntas el índice se curva
# y puede leerse como doblado o dudoso. Si las puntas están a menos de esto
# (longitudes de palma), la punta del índice sigue lejos de la palma y los
# otros tres dedos están doblados, la postura sigue siendo la del puntero.
PINZA_POSTURA = 0.45
# En un puño la punta del índice queda junto a la palma (~0.4; ~0.75 con el
# puño flojo); al pellizcar con el índice apuntando, lejos (~0.9-1.2).
ALCANCE_INDICE_PINZA = 0.85
# Y el índice debe estar claramente MÁS extendido que los otros tres: en un
# puño flojo todos están igual de doblados (y el pulgar puede quedar cerca).
VENTAJA_INDICE_PINZA = 0.20


def _tres_doblados(d: EstadoDedos) -> bool:
    """Medio, anular y meñique CLARAMENTE doblados (ni extendidos, ni a medias,
    ni con lectura dudosa)."""
    return (not any(d.extendidos[2:]) and not any(d.inciertos[2:])
            and max(d.puntuacion[2:]) <= UMBRAL_EXTENDER - 0.05)


def pinza_en_postura(d: EstadoDedos) -> bool:
    """Puntas del índice y del pulgar juntas con la postura del puntero."""
    return (d.pinza <= PINZA_POSTURA and d.alcance_indice >= ALCANCE_INDICE_PINZA
            and d.puntuacion[1] - max(d.puntuacion[2:]) >= VENTAJA_INDICE_PINZA
            and _tres_doblados(d))


# Postura del MODO CLIC (solo se usa dentro de él, ver controlador.py y
# modo_clic.py): una vez reconocidos índice + pulgar, la extensión de esos dos
# dedos deja de importar. Al acercar las puntas flexionando el índice, el
# pulgar o los dos, la lectura instantánea puede ser PUÑO, INCIERTA u OTRA;
# sigue siendo la postura del clic si:
#   * medio, anular y meñique siguen sin extender;
#   * la punta del índice no está metida en la palma (en un puño, sí);
#   * con las puntas cerca (< umbral_apertura), la del pulgar va hacia la del
#     índice y no descansa sobre los otros dedos (dominancia < 1); con las
#     puntas aún lejos, o eso o el índice todavía a medio extender.
# Manos sintéticas: pinza flexionada alcance 0,45-1,1 y dominancia 0,16-0,93;
# puño cerrado alcance 0,37; puño flojo pinza 0,47, dominancia 1,13 e índice
# tan doblado como los demás.
ALCANCE_PINZA_FLEXIONADA = 0.55
DOMINANCIA_PINZA = 1.0
INDICE_MINIMO_CLIC = 0.35


def postura_de_clic(d: EstadoDedos, umbral_apertura: float) -> bool:
    """Índice y pulgar en cualquier grado de flexión, con los otros tres sin
    extender (solo tiene sentido dentro del modo clic)."""
    if any(d.extendidos[2:]) or d.alcance_indice < ALCANCE_PINZA_FLEXIONADA:
        return False
    if d.pinza < umbral_apertura:
        return d.pinza_dominancia < DOMINANCIA_PINZA
    return d.pinza_dominancia < DOMINANCIA_PINZA or d.puntuacion[1] >= INDICE_MINIMO_CLIC


def _clasificar_estado(p: np.ndarray, d: EstadoDedos, exigir_pulgar: bool = False) -> Gesto:
    pulgar, indice, medio, anular, menique = d.extendidos
    inc = d.inciertos
    largos = (indice, medio, anular, menique)

    if pinza_en_postura(d):
        # Índice y pulgar juntándose para hacer clic: sigue siendo el puntero
        # (nunca INCIERTA ni PUÑO por el índice curvado).
        return Gesto.INDICE

    if all(largos):
        if any(inc[1:]) or (exigir_pulgar and (not pulgar or inc[0])):
            return Gesto.INCIERTO
        return Gesto.MANO_ABIERTA

    if indice and medio and not anular and not menique:
        if any(inc[1:]):
            return Gesto.INCIERTO
        # Anular y meñique deben estar claramente doblados (no «a medias»).
        if max(d.puntuacion[3], d.puntuacion[4]) > UMBRAL_EXTENDER - 0.05:
            return Gesto.INCIERTO
        if exigir_pulgar and d.pulgar_fuera > 0.8:
            return Gesto.OTRO
        return Gesto.DOS_DEDOS

    if not any(largos):
        if pulgar:
            # Pulgar arriba: la punta apunta hacia arriba en la imagen y queda por
            # encima del resto de la mano (aquí sí importa la vertical: es el gesto).
            mcp, tip = p[PULGAR[1], :2], p[PULGAR[3], :2]
            v = tip - mcp
            n = float(np.linalg.norm(v))
            hacia_arriba = n > 0 and (-v[1] / n) > 0.7
            encima = tip[1] < p[[5, 6, 9, 10], 1].min()
            if hacia_arriba and encima:
                return Gesto.PULGAR_ARRIBA
        return Gesto.PUNO

    if indice and not medio and not anular and not menique:
        # Puntero: el índice, con medio, anular y meñique claramente doblados.
        # El pulgar es libre: recogido, relajado o extendido («L»: postura
        # lista para hacer clic juntando las puntas, ver clic.py).
        if any(inc[1:4]) or inc[4] or max(d.puntuacion[2:]) > UMBRAL_EXTENDER - 0.05:
            return Gesto.INCIERTO
        return Gesto.INDICE

    return Gesto.OTRO


# Puntuación máxima de los dedos largos para considerar un puño «claro»
# (bloqueo inmediato). Un dedo a medio doblar no basta: evita bloquear por
# un desenfoque durante un deslizamiento.
PUNO_CLARO_MAX = 0.20


def puno_claro(gesto: Gesto, d: EstadoDedos) -> bool:
    return gesto == Gesto.PUNO and max(d.puntuacion[1:]) < PUNO_CLARO_MAX


def clasificar(p: np.ndarray, mundo: np.ndarray | None = None,
               previos: tuple[bool, ...] | None = None,
               exigir_pulgar: bool = False) -> tuple[Gesto, EstadoDedos]:
    """Clasifica la postura instantánea (sin estabilizar).
    p: landmarks de imagen (píxeles); mundo: landmarks 3D del mundo si existen."""
    d = analizar_dedos(mundo if mundo is not None else p, previos)
    return _clasificar_estado(p, d, exigir_pulgar), d


@dataclass
class AnalizadorPostura:
    """Clasificador con memoria: histéresis por dedo y control de visibilidad."""
    exigir_pulgar: bool = False
    visibilidad_minima: float = 0.85     # fracción de landmarks dentro del encuadre
    palma_minima_px: float = 22.0        # mano demasiado lejos/pequeña => no fiable
    _previos: tuple[bool, ...] | None = field(default=None, init=False)

    def reiniciar(self) -> None:
        self._previos = None

    def analizar(self, mano: Mano, alto_imagen: float | None = None) -> tuple[Gesto, EstadoDedos]:
        """`alto_imagen` (px): si se da, el tamaño mínimo de la palma escala con la
        resolución (`palma_minima_px` está referido a 480 px de alto)."""
        gesto, d = clasificar(mano.puntos, mano.mundo, self._previos, self.exigir_pulgar)
        self._previos = d.extendidos
        minima = self.palma_minima_px * (alto_imagen / 480.0 if alto_imagen else 1.0)
        if mano.dentro < self.visibilidad_minima or mano.tamano_palma < minima:
            gesto = Gesto.INCIERTO
        return gesto, d


class Estabilizador:
    """Acepta un nuevo gesto solo tras `n` fotogramas consecutivos iguales."""

    def __init__(self, n: int = 3):
        self.n = max(1, n)
        self.estable = Gesto.NINGUNO
        self._candidato = Gesto.NINGUNO
        self._cuenta = 0

    def actualizar(self, gesto: Gesto) -> Gesto:
        if gesto == self._candidato:
            self._cuenta += 1
        else:
            self._candidato = gesto
            self._cuenta = 1
        if self._cuenta >= self.n and self.estable != self._candidato:
            self.estable = self._candidato
        return self.estable

    def reiniciar(self) -> None:
        self.estable = Gesto.NINGUNO
        self._candidato = Gesto.NINGUNO
        self._cuenta = 0

    def forzar(self, gesto: Gesto) -> None:
        """Fija el gesto estable de inmediato (bloqueo por puño)."""
        self.estable = self._candidato = gesto
        self._cuenta = self.n
