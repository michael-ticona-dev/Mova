"""Mouse en dos modos: solo índice = mover; índice + pulgar = clic (cursor quieto).

SIMULADO: manos sintéticas (tests/sinteticos.py: forma_pinza) y un ejecutor
con un clic falso. Cubre las pruebas pedidas:
  1. solo el índice: el cursor se mueve;
  2. índice + pulgar: el cursor deja de moverse (modo clic);
  3. juntar las puntas: un clic;
  4. mantenerlas juntas: no se repite;
  5. separar y volver a juntar: otro clic;
  6. volver a solo el índice: vuelve el movimiento;
  7. solo el pulgar: el cursor no se mueve.
Los umbrales siguen sin validar con landmarks reales: tools/probar_posturas.py
registra la distancia de la pinza con tu mano (prueba «pinza»).
"""

import time

import numpy as np
import pytest

import sinteticos as st
from src import clic as pinza
from src.acciones import Accion, Ejecutor, TipoAccion
from src.clic import DetectorClic
from src.configuracion import ConfigAcciones, ConfigClic, Configuracion, desde_dict
from src.controlador import (ACCIONES_POR_ESTADO, MOUSE_CLICK, MOUSE_DISABLED, MOUSE_MOVE,
                             EstadoGesto, MotorGestos)
from src.modo_clic import FRAMES_ENTRADA, SALIDA_CLIC_LENTA_S, SALIDA_CLIC_S
from src.gestos import AnalizadorPostura, Gesto, clasificar
from src.puntero import Pantalla

DT = 1 / 30
# Fotogramas con «solo índice» (pulgar recogido) para volver a mover
# Como mucho, fotogramas con «solo índice» (pulgar recogido) para volver a
# mover: SALIDA_CLIC_S más el retraso del filtro de las medidas del pulgar.
FRAMES_SALIDA_CLIC = 9
ABIERTA_L = 0.8      # separación (palmas) de la «L»: puntas claramente separadas
JUNTAS = 0.0
# Como en una mano real, el índice se curva al juntar las puntas.
FLEX_L = (30.0, 35.0, 15.0)
FLEX_PINZA = (50.0, 55.0, 25.0)


CURVA_DESDE = 0.6    # el índice empieza a curvarse al acercar las puntas


def flex_para(sep: float) -> tuple:
    k = min(1.0, max(0.0, 1.0 - sep / CURVA_DESDE))
    return tuple(a + (b - a) * k for a, b in zip(FLEX_L, FLEX_PINZA))
POSES = [dict(), dict(yaw=40), dict(yaw=-60), dict(pitch=25), dict(roll=35), dict(roll=-90),
         dict(yaw=25, roll=-20)]


# ------------------------------------------------------------ detector puro

class Secuencia:
    """Máquina de estados del clic con distancias ideales (sin el filtro, que
    se prueba aparte)."""

    def __init__(self, filtrar=False, **cfg):
        self.d = DetectorClic(ConfigClic(**cfg), filtrar=filtrar)
        self.t = 0.0
        self.clics = 0

    def __call__(self, distancia, n=1, valida=True):
        for _ in range(n):
            self.t += DT
            lec = self.d.actualizar(self.t, distancia, valida)
            self.clics += lec.clic
        return lec


def test_secuencia_completa_un_clic_por_union():
    s = Secuencia()
    assert s(0.9, 5).estado == pinza.READY and s.clics == 0          # 1. separadas: nada
    s(0.1, 3)
    assert s.clics == 1                                               # 2. juntas: un clic
    assert s(0.1, 60).estado == pinza.PINCH_HELD and s.clics == 1        # 3. mantenidas 2 s: sin repetir
    assert s(0.9, 1).estado == pinza.RELEASED                         # 4. separadas: rearmando...
    assert s(0.9, 4).estado == pinza.READY                            #    ...y rearmado
    assert s(0.1, 1).estado == pinza.PINCH_DETECTED and s.clics == 2 or s(0.1, 1).clic
    s(0.1, 3)
    assert s.clics == 2                                               # 5. nueva unión: otro clic


def test_estados_en_orden():
    s = Secuencia()
    vistos = []
    for d, n in ((0.9, 3), (0.1, 6), (0.9, 5), (0.1, 6), (0.9, 5)):
        for _ in range(n):
            e = s(d).estado
            if not vistos or vistos[-1] != e:
                vistos.append(e)
    ciclo = [pinza.PINCH_DETECTED, pinza.PINCH_HELD, pinza.RELEASED, pinza.READY]
    assert vistos == [pinza.READY] + ciclo + ciclo and s.clics == 2


@pytest.mark.parametrize("uniones", [1, 2, 3, 5])
def test_cada_union_un_clic(uniones):
    s = Secuencia()
    s(0.9, 5)
    for _ in range(uniones):
        s(0.1, 6)
        s(0.9, 6)
    assert s.clics == uniones


def test_confirmacion_temporal_un_fotograma_junto_no_basta():
    s = Secuencia(confirmacion_ms=50)
    s(0.9, 3)
    s(0.1, 1)
    s(0.9, 1)
    assert s.clics == 0
    s(0.1, 3)
    assert s.clics == 1


def test_histeresis_el_ruido_en_el_limite_no_produce_clics():
    """Oscilar alrededor del umbral de cierre sin pasar el de apertura: tras
    el primer clic, nunca otro."""
    s = Secuencia()
    s(0.9, 3)
    c = ConfigClic()
    rng = np.random.default_rng(1)
    for _ in range(90):
        s(float(rng.uniform(c.umbral_cierre - 0.08, c.umbral_apertura - 0.01)))
    assert s.clics == 1


def test_reabrir_menos_del_recorrido_de_rearme_no_rearma():
    """Histéresis relativa: tras el clic, subir menos de `recorrido_rearme`
    desde el mínimo no rearma; subir eso (aunque sea poco) sí."""
    c = ConfigClic()
    s = Secuencia()
    s(0.9, 3)
    s(0.1, 3)
    s(0.1 + c.recorrido_rearme - 0.04, 10)              # «a medio separar»
    s(0.1, 3)
    assert s.clics == 1
    s(0.1 + c.recorrido_rearme + 0.03, 4)               # un poco más: rearma
    s(0.1, 3)
    assert s.clics == 2


def test_liberacion_exige_separar_un_tiempo():
    s = Secuencia(liberacion_ms=100)
    s(0.9, 3)
    s(0.1, 3)
    s(0.9, 1)                         # un solo fotograma separado (ruido)
    s(0.1, 3)
    assert s.clics == 1


def test_cooldown_entre_clics():
    s = Secuencia(cooldown_ms=500, liberacion_ms=0)
    s(0.9, 1)
    s(0.1, 2)
    s(0.9, 1)
    s(0.1, 4)                         # dentro del cooldown: aún no
    assert s.clics == 1
    s(0.1, 15)                        # sigue junto: al cumplirse el cooldown, el clic llega
    assert s.clics == 2


def test_llegar_ya_con_las_puntas_juntas_no_hace_clic():
    s = Secuencia()
    s(0.1, 30)
    assert s.clics == 0


def test_solo_cuenta_la_distancia_llegar_juntas_no_hace_clic():
    """El detector no mira la extensión de los dedos: llegar al modo clic con
    las puntas ya juntas arma ahí (no pueden bajar más: sin clic); al
    separarlas y volver a juntarlas, la unión es un clic."""
    s = Secuencia()
    assert s(0.1, 5).estado == pinza.READY and s.clics == 0
    s(0.9, 2)
    s(0.1, 3)
    assert s.clics == 1


def test_pinza_suave_sin_tocarse_hace_clic():
    """Margen de proximidad: basta acercar las puntas por debajo de
    `umbral_cierre`, sin que se toquen."""
    c = ConfigClic()
    s = Secuencia()
    s(0.8, 5)
    s(c.umbral_cierre - 0.01, 3)
    assert s.clics == 1


@pytest.mark.parametrize("abierta", [0.40, 0.45])
def test_l_poco_abierta_se_arma_y_hace_clic(abierta):
    """Una «L» poco abierta (por debajo de `umbral_apertura`) se arma en su
    sitio: quieta no hace clic; al cerrar `recorrido`, sí."""
    c = ConfigClic()
    s = Secuencia()
    s(abierta, 60)
    assert s.clics == 0
    s(min(abierta - c.recorrido, c.umbral_cierre) - 0.01, 3)
    assert s.clics == 1


def test_20_clics_seguidos_reabriendo_poco():
    c = ConfigClic()
    s = Secuencia()
    s(0.5, 5)
    for _ in range(20):
        s(0.1, 4)
        s(0.1 + c.recorrido_rearme + 0.05, 4)
    assert s.clics == 20


def test_el_ultimo_intento_fallido_queda_explicado():
    """Diagnóstico: una bajada que no llega al umbral queda registrada con su motivo."""
    s = Secuencia()
    s(0.9, 5)
    s(0.45, 4)                        # baja, pero no por debajo de umbral_cierre
    lec = s(0.9, 4)
    assert s.clics == 0 and "no bajó" in lec.fallo
    s(0.1, 3, valida=False)
    lec = s(0.9, 4)
    assert s.clics == 0 and lec.fallo == "postura no válida"


def test_postura_dudosa_cancela_la_confirmacion_sin_rearmar():
    s = Secuencia(confirmacion_ms=60)
    s(0.9, 3)
    s(0.1, 1)
    s(0.1, 1, valida=False)           # la postura deja de ser la del puntero
    s(0.1, 1)
    assert s.clics == 0               # la confirmación empezó de nuevo
    s(0.1, 2)
    assert s.clics == 1
    s(0.1, 5, valida=False)
    s(0.1, 5)
    assert s.clics == 1               # un parpadeo no produce un segundo clic


# ------------------------------------------------------------ clasificación

@pytest.mark.parametrize("lado", ["derecha", "izquierda"])
@pytest.mark.parametrize("pose", POSES)
@pytest.mark.parametrize("sep", [0.0, 0.1, 0.3, 0.8])
def test_pinza_abierta_o_cerrada_es_el_puntero(sep, pose, lado):
    m = st.mano_pinza(sep, lado=lado, **pose)
    g, d = clasificar(m.puntos, m.mundo)
    assert g == Gesto.INDICE, (sep, pose, lado, d.puntuacion, d.pinza)


@pytest.mark.parametrize("palma", [30.0, 70.0, 160.0])
@pytest.mark.parametrize("mundo", [True, False])
def test_distancia_normalizada_cerca_o_lejos_de_la_camara(palma, mundo):
    """La misma pinza a distintas distancias de la cámara (tamaño de la mano en
    la imagen): la distancia entre puntas, en palmas, no cambia."""
    c = ConfigClic()
    for sep, juntas in ((JUNTAS, True), (ABIERTA_L, False)):
        m = st.mano_pinza(sep, palma=palma)
        _, d = clasificar(m.puntos, m.mundo if mundo else None)
        assert (d.pinza <= c.umbral_cierre) == juntas, (palma, mundo, sep, d.pinza)
        assert (d.pinza >= c.umbral_apertura) != juntas


@pytest.mark.parametrize("pose", POSES)
def test_indice_curvado_al_pellizcar_no_es_puno_ni_incierto(pose):
    """Al pellizcar con fuerza el índice se curva y por sí solo se leería
    dudoso: con las puntas juntas y lejos de la palma sigue siendo el puntero."""
    m = st.mano_pinza(0.0, flex_indice=(50, 55, 25), **pose)
    g, d = clasificar(m.puntos, m.mundo)
    assert g == Gesto.INDICE, (pose, d.puntuacion, d.pinza, d.alcance_indice)


@pytest.mark.parametrize("dedos", [st.ABIERTA, (True, True, True, False, False), (True, True, True, True, False),
                                   (True, True, False, False, True)])
@pytest.mark.parametrize("pose", POSES[:4])
def test_pinza_con_otros_dedos_extendidos_no_es_el_puntero(dedos, pose):
    for sep in (JUNTAS, ABIERTA_L):
        m = st.mano_pinza(sep, dedos=dedos, **pose)
        g, d = clasificar(m.puntos, m.mundo)
        assert g != Gesto.INDICE, (dedos, pose, sep, d.puntuacion)


@pytest.mark.parametrize("flex", [st.A_MEDIAS, st.DOBLADO])
def test_puno_flojo_con_el_pulgar_cerca_no_es_pinza(flex):
    m = st.mano3d(st.PUNO, flex_dob=flex)
    g, _ = clasificar(m.puntos, m.mundo)
    assert g in (Gesto.PUNO, Gesto.INCIERTO, Gesto.OTRO)


# ------------------------------------------------------- motor de gestos
# Dos modos excluyentes dentro del puntero:
#   solo índice (pulgar doblado)  -> MOUSE_MOVE: el cursor sigue al landmark 8, sin clic;
#   índice + pulgar («L»)         -> MOUSE_CLICK: cursor quieto, solo el clic.

SOLO = "solo"        # `sep` especial: solo el índice, pulgar doblado


def mano_escena(sep, centro, dedos=st.INDICE, flex=None, ruido=0.0, ruido_img=0.0, rng=None):
    if sep == SOLO:
        F = st._forma(dedos, flex_ext=tuple(np.radians(f) for f in (flex or FLEX_L)))
        return st.mano_desde_forma(F, centro=centro, ruido_mundo=ruido, ruido_img=ruido_img, rng=rng)
    return st.mano_pinza(sep, dedos=dedos, centro=centro, flex_indice=flex or flex_para(sep),
                         ruido_mundo=ruido, ruido_img=ruido_img, rng=rng)


class Escena:
    def __init__(self, cfg=None):
        self.cfg = cfg or Configuracion()
        self.m = MotorGestos(self.cfg)
        self.m.puntero.pantalla = Pantalla(0, 0, 1920, 1080)
        self.t = 0.0
        self.p = np.array([640.0, 360.0])
        self.rng = np.random.default_rng(0)
        self.hist = []

    def frame(self, sep=ABIERTA_L, dedos=st.INDICE, ruido=0.0004, ruido_img=0.0, flex=None, mano=None):
        """`sep`: separación de las puntas («L»), o SOLO (solo el índice)."""
        self.t += DT
        m = mano or mano_escena(sep, tuple(self.p), dedos, flex, ruido, ruido_img, self.rng)
        est, acc = self.m.procesar(self.t, [m], (1280, 720))
        self.hist.append((est, acc))
        return est

    def frames(self, n, **kw):
        for _ in range(n):
            self.frame(**kw)
        return self.hist[-1][0]

    def clics(self, desde=0):
        return sum(a.tipo == TipoAccion.CLIC_IZQUIERDO for _, acc in self.hist[desde:] for a in acc)

    def activar(self):
        """Solo el índice, quieto 0,4 s: modo movimiento."""
        est = self.frames(12, sep=SOLO)
        assert est.estado == EstadoGesto.PUNTERO and est.modo_mouse == MOUSE_MOVE
        assert est.puntero is not None and est.clic is None
        return est

    def modo_clic(self):
        """Activa y levanta el pulgar («L», puntas separadas): modo clic, armado."""
        self.activar()
        est = self.frames(3)
        assert est.modo_mouse == MOUSE_CLICK and est.puntero is None
        if self.cfg.gestos.clic_pinza:
            assert est.clic is not None and est.clic.estado == pinza.READY
        return est

    def modos(self, desde=0):
        return [est.modo_mouse for est, _ in self.hist[desde:]]


def nunca_a_la_vez(e):
    """Movimiento y clic nunca en el mismo fotograma."""
    for est, _ in e.hist:
        assert not (est.puntero is not None and est.clic is not None)
        assert (est.puntero is None) or est.modo_mouse == MOUSE_MOVE
        assert (est.clic is None) or est.modo_mouse == MOUSE_CLICK


def test_1_solo_indice_mueve_el_cursor_sin_clic():
    e = Escena()
    e.activar()
    x0 = e.hist[-1][0].puntero.objetivo[0]
    for _ in range(20):
        e.p = e.p + np.array([8.0, 2.0])
        e.frame(sep=SOLO)
    assert e.hist[-1][0].puntero.objetivo[0] - x0 > 200
    assert set(e.modos(12)) == {MOUSE_MOVE} and e.clics() == 0
    nunca_a_la_vez(e)


def test_2_indice_y_pulgar_el_cursor_deja_de_moverse():
    """Al levantar el pulgar el cursor se para: aunque la mano (y el índice) se
    muevan, el motor no da ningún objetivo y no hay clic sin juntar las puntas."""
    e = Escena()
    e.modo_clic()
    n0 = len(e.hist)
    for i in range(40):
        e.p = e.p + np.array([10.0, -4.0])
        e.frame(sep=float(0.85 + 0.45 * np.sin(i / 3)))    # el pulgar se mueve (0,4-1,3), sin tocar
    assert set(e.modos(n0)) == {MOUSE_CLICK}
    assert all(est.puntero is None for est, _ in e.hist[n0:])
    assert e.clics() == 0
    nunca_a_la_vez(e)


def test_entrar_en_modo_clic_se_confirma_en_varios_fotogramas():
    """Un fotograma suelto con el pulgar fuera no cambia de modo; mantenido,
    en ~100 ms se entra en el modo clic y el cursor se para sin objetivo residual."""
    e = Escena()
    e.activar()
    est = e.frame()
    assert est.modo_mouse == MOUSE_MOVE                     # aún sin confirmar
    e.frames(2, sep=SOLO)
    assert e.hist[-1][0].modo_mouse == MOUSE_MOVE           # era un parpadeo
    n = 0
    while e.hist[-1][0].modo_mouse != MOUSE_CLICK:
        e.frame()
        n += 1
        assert n <= 4
    assert n >= FRAMES_ENTRADA
    assert e.hist[-1][0].puntero is None and e.m.puntero.objetivo is None


def test_3_a_5_secuencia_de_clics():
    e = Escena()
    e.modo_clic()
    assert e.clics() == 0
    e.frames(4, sep=JUNTAS)
    assert e.clics() == 1                                  # 3. juntar: un clic
    e.frames(45, sep=JUNTAS)
    assert e.clics() == 1                                  # 4. 1,5 s juntas: sin repetir
    assert e.hist[-1][0].clic.estado == pinza.PINCH_HELD
    est = e.frames(6, sep=ABIERTA_L)
    assert est.clic.estado == pinza.READY                  # separar: rearma
    e.frames(4, sep=JUNTAS)
    assert e.clics() == 2                                  # 5. volver a juntar: otro clic
    assert set(e.modos(15)) == {MOUSE_CLICK}               # la pinza nunca sale del modo clic
    nunca_a_la_vez(e)


@pytest.mark.parametrize("uniones", [1, 2, 3])
def test_cada_union_un_clic_con_cierre_gradual(uniones):
    e = Escena()
    e.modo_clic()
    for i in range(uniones):
        for sep in np.linspace(ABIERTA_L, 0.0, 6):
            e.frame(sep=float(sep))
        e.frames(4, sep=JUNTAS)
        assert e.clics() == i + 1
        for sep in np.linspace(0.0, ABIERTA_L, 6):
            e.frame(sep=float(sep))
    assert e.clics() == uniones
    assert all(est.puntero is None for est, _ in e.hist[15:])


def test_mantener_varios_segundos_un_solo_clic():
    e = Escena()
    e.modo_clic()
    e.frames(120, sep=JUNTAS, ruido=0.0012)
    assert e.clics() == 1 and e.hist[-1][0].modo_mouse == MOUSE_CLICK


def test_6_volver_a_solo_indice_recupera_el_movimiento():
    """Tras el clic, recoger el pulgar: en FRAMES_SALIDA_CLIC fotogramas vuelve
    el movimiento, y el cursor sigue de nuevo al landmark 8 (desde cero)."""
    e = Escena()
    e.modo_clic()
    e.frames(4, sep=JUNTAS)
    e.frames(6, sep=ABIERTA_L)
    n0 = len(e.hist)
    while e.hist[-1][0].modo_mouse != MOUSE_MOVE:
        e.frame(sep=SOLO)
        assert len(e.hist) - n0 <= FRAMES_SALIDA_CLIC
    assert (len(e.hist) - n0) * DT >= SALIDA_CLIC_S        # condición mantenida, no un fotograma
    assert e.hist[-1][0].puntero is not None
    assert all(est.puntero is None for est, _ in e.hist[n0:-1])   # sin movimiento a medias
    x0 = e.hist[-1][0].puntero.objetivo[0]
    for _ in range(15):
        e.p = e.p + np.array([10.0, 0.0])
        e.frame(sep=SOLO)
    assert e.hist[-1][0].puntero.objetivo[0] - x0 > 150
    assert e.clics() == 1
    nunca_a_la_vez(e)


def test_parpadeo_del_pulgar_no_mueve_el_cursor():
    """En modo clic, uno o dos fotogramas con el pulgar leído doblado no
    devuelven el movimiento."""
    e = Escena()
    e.modo_clic()
    n0 = len(e.hist)
    for _ in range(5):
        e.frames(2, sep=SOLO)
        e.frames(3)
    assert set(e.modos(n0)) == {MOUSE_CLICK}
    assert all(est.puntero is None for est, _ in e.hist[n0:])


def test_con_las_puntas_juntas_sigue_en_modo_clic():
    """Al juntar las puntas el pulgar puede leerse doblado: el modo no cambia."""
    e = Escena()
    e.modo_clic()
    n0 = len(e.hist)
    e.frames(30, sep=JUNTAS)
    e.frames(30, sep=0.3)
    assert set(e.modos(n0)) == {MOUSE_CLICK}


def test_7_solo_pulgar_cursor_inmovil():
    e = Escena()
    e.activar()
    n0 = len(e.hist)
    for _ in range(30):
        e.p = e.p + np.array([6.0, 0.0])
        e.frame(mano=st.mano3d(st.PULGAR, centro=tuple(e.p)))
    tras_gracia = [est for est, _ in e.hist[n0 + 10:]]
    assert all(est.modo_mouse == MOUSE_DISABLED and est.puntero is None for est in tras_gracia)
    assert e.clics() == 0


def test_transiciones_sin_clics_accidentales():
    """La mano aparece ya con las puntas juntas, o se suelta la pinza a medias
    para volver al índice: ningún clic."""
    e = Escena()
    e.frames(20, sep=JUNTAS)                    # aparece con las puntas juntas: no hace clic
    assert e.hist[-1][0].modo_mouse == MOUSE_CLICK
    assert e.clics() == 0
    e = Escena()
    e.modo_clic()
    for sep in np.linspace(ABIERTA_L, 0.35, 4):  # empieza a cerrar...
        e.frame(sep=float(sep))
    e.frames(FRAMES_SALIDA_CLIC + 2, sep=SOLO)   # ...y vuelve al índice solo
    assert e.hist[-1][0].modo_mouse == MOUSE_MOVE
    assert e.m.clic.lectura.estado == pinza.INACTIVO
    assert e.clics() == 0


@pytest.mark.parametrize("n", [1, 4, 8, 15])
def test_pinza_directa_desde_solo_indice_hace_un_clic(n):
    """Causa de los clics perdidos con la mano real: al pellizcar, el pulgar
    nunca se lee «extendido», así que juntar las puntas desde «solo índice»
    no entraba en el modo clic. Ahora la pinza entra y hace UN clic, en n
    fotogramas de cierre, y otra pinza directa tras volver al índice, otro."""
    FL = tuple(np.radians(f) for f in FLEX_L)
    solo = st._forma(st.INDICE, flex_ext=FL)
    destino = solo[8] + np.array([0.0, 0.02, 0.0])
    e = Escena()
    e.activar()
    for vuelta in range(2):
        n0 = len(e.hist)
        camino = [st.pulgar_hasta(solo, solo[4] + (destino - solo[4]) * k) for k in np.linspace(0, 1, n + 1)[1:]]
        hacer(e, camino + [camino[-1]] * 8)
        assert e.clics(n0) == 1
        assert e.hist[-1][0].modo_mouse == MOUSE_CLICK
        hacer(e, camino[::-1] + [solo] * 12)
        assert e.hist[-1][0].modo_mouse == MOUSE_MOVE
        assert e.clics(n0) == 1


def test_doblar_el_indice_con_el_pulgar_recogido_no_entra_en_el_modo_clic():
    """El índice que se dobla hacia un pulgar recogido no es una pinza
    (la punta del pulgar sigue más cerca de los otros dedos)."""
    e = Escena()
    e.activar()
    n0 = len(e.hist)
    for f in np.linspace(0, 1, 10):
        flex = tuple(np.radians(a + (b - a) * f) for a, b in zip(FLEX_L, (85.0, 85.0, 50.0)))
        hacer(e, [st._forma(st.INDICE, flex_ext=flex)])
    assert all(est.modo_mouse != MOUSE_CLICK for est, _ in e.hist[n0:])
    assert e.clics(n0) == 0


def test_movimiento_rapido_mientras_se_hace_clic():
    """Vaivén rápido de la mano en modo clic: un clic y el cursor nunca se mueve."""
    e = Escena()
    e.modo_clic()
    n0 = len(e.hist)
    c0 = e.p.copy()
    for i in range(30):
        e.p = c0 + np.array([180.0 * np.sin(2 * np.pi * 2 * (i + 1) * DT), 40.0 * np.sin(2 * np.pi * 3 * (i + 1) * DT)])
        e.frame(sep=JUNTAS if 8 <= i < 22 else ABIERTA_L, ruido=0.0015)
    assert e.clics(n0) == 1
    assert all(est.puntero is None for est, _ in e.hist[n0:])


def test_modulo_a_solo_depende_del_landmark_8():
    """Cambiar cualquier otro landmark (pulgar incluido) no cambia el cursor."""
    from src.configuracion import ConfigPuntero
    from src.puntero import MapeadorPuntero
    rng = np.random.default_rng(5)
    a, b = MapeadorPuntero(ConfigPuntero()), MapeadorPuntero(ConfigPuntero())
    for i in range(60):
        m = st.mano_pinza(float(rng.uniform(0, 1.2)), centro=(640 + 3 * i, 360.0))
        otro = st.mano_pinza(0.0, centro=(640 + 3 * i, 360.0))
        otro.puntos[:] = rng.uniform(0, 1280, otro.puntos.shape)
        otro.puntos[8] = m.puntos[8]
        np.testing.assert_array_equal(a.actualizar(i * DT, m, (1280, 720)).objetivo,
                                      b.actualizar(i * DT, otro, (1280, 720)).objetivo)


def test_en_modo_movimiento_el_cursor_es_el_del_landmark_8():
    """Fotograma a fotograma, el objetivo del motor es el de un mapeador que
    solo recibe el landmark 8."""
    from src.deteccion import Mano
    from src.puntero import MapeadorPuntero
    e = Escena()
    e.activar()
    e.m.puntero.reiniciar()
    ref = MapeadorPuntero(e.cfg.puntero, e.cfg.camara.espejo)
    ref.pantalla = Pantalla(0, 0, 1920, 1080)
    for i in range(40):
        e.p = e.p + np.array([5.0, 2.0 * np.sin(i / 4)])
        e.t += DT
        m = mano_escena(SOLO, tuple(e.p))
        est, _ = e.m.procesar(e.t, [m], (1280, 720))
        solo8 = np.zeros_like(m.puntos)
        solo8[8] = m.puntos[8]
        np.testing.assert_array_equal(est.puntero.objetivo,
                                      ref.actualizar(e.t, Mano(puntos=solo8, lateralidad=m.lateralidad,
                                                               puntuacion=m.puntuacion), (1280, 720)).objetivo)


def test_otros_dedos_extendidos_nunca_hacen_clic():
    for dedos in (st.ABIERTA, (True, True, True, False, False)):
        e = Escena()
        e.frames(12, dedos=dedos)
        for _ in range(4):
            e.frames(4, sep=JUNTAS, dedos=dedos)
            e.frames(4, sep=ABIERTA_L, dedos=dedos)
        assert e.clics() == 0, dedos
        assert all(est.clic is None and est.modo_mouse == MOUSE_DISABLED for est, _ in e.hist)


def test_clic_desactivado_la_l_tampoco_mueve():
    cfg = Configuracion()
    cfg.gestos.clic_pinza = False
    e = Escena(cfg)
    e.modo_clic()
    e.frames(4, sep=JUNTAS)
    assert e.clics() == 0 and e.hist[-1][0].puntero is None


def test_sin_activar_no_hay_clic():
    e = Escena()
    e.frames(2)                     # aún no estable ni activada
    e.frames(3, sep=JUNTAS)
    assert e.clics() == 0


def test_puno_reinicia_el_clic():
    e = Escena()
    e.modo_clic()
    e.frames(4, sep=JUNTAS)
    assert e.clics() == 1
    for _ in range(10):
        e.t += DT
        est, _ = e.m.procesar(e.t, [st.mano3d(st.PUNO, centro=tuple(e.p))], (1280, 720))
    assert e.m.bloqueado and e.m.clic.lectura.estado == pinza.INACTIVO
    assert est.modo_mouse == MOUSE_DISABLED


def test_el_clic_solo_pertenece_al_puntero():
    for estado, permitidas in ACCIONES_POR_ESTADO.items():
        assert (TipoAccion.CLIC_IZQUIERDO in permitidas) == (estado == EstadoGesto.PUNTERO)


def test_estabilizador_sin_parpadeos_durante_la_pinza():
    """Toda la secuencia abrir/cerrar se lee como el puntero en cada fotograma."""
    a = AnalizadorPostura()
    rng = np.random.default_rng(3)
    for sep in list(np.linspace(0.8, 0.0, 10)) * 3:
        m = st.mano_pinza(float(sep), ruido_mundo=0.001, rng=rng)
        assert a.analizar(m)[0] == Gesto.INDICE, sep


# -------------------------------------------------------------- ejecución

class YdotoolFalso:
    disponible = True

    def __init__(self):
        self.clics = 0

    def clic_izquierdo(self):
        self.clics += 1


def test_ejecutor_usa_el_clic_propio_y_si_falla_ydotool():
    y = YdotoolFalso()
    hechos = []
    ej = Ejecutor(ConfigAcciones(), ydotool=y, clic=lambda: hechos.append(1) or "uinput")
    r = ej.ejecutar(Accion(TipoAccion.CLIC_IZQUIERDO))
    assert r.estado == "EJECUTADO" and r.detalle == "uinput" and hechos == [1] and y.clics == 0

    def falla():
        raise OSError("sin uinput")
    ej = Ejecutor(ConfigAcciones(), ydotool=y, clic=falla)
    r = ej.ejecutar(Accion(TipoAccion.CLIC_IZQUIERDO))
    assert r.estado == "EJECUTADO" and r.detalle == "ydotool" and y.clics == 1


def test_modo_simulacion_no_hace_clic():
    y = YdotoolFalso()
    ej = Ejecutor(ConfigAcciones(ejecutar=False), ydotool=y, clic=lambda: pytest.fail("no debe hacer clic"))
    assert ej.ejecutar(Accion(TipoAccion.CLIC_IZQUIERDO)).estado == "SIMULADO" and y.clics == 0


def test_un_clic_atrasado_se_descarta():
    resultados = []
    y = YdotoolFalso()
    ej = Ejecutor(ConfigAcciones(), resultados.append, ydotool=y, clic=lambda: "uinput")
    ej.encolar(Accion(TipoAccion.CLIC_IZQUIERDO, t=time.monotonic() - 1.0))
    ej.encolar(Accion(TipoAccion.CLIC_IZQUIERDO))
    ej.iniciar()
    for _ in range(100):
        if len(resultados) == 2:
            break
        time.sleep(0.01)
    ej.detener()
    assert [r.estado for r in resultados] == ["RECHAZADO", "EJECUTADO"]


def test_dispositivo_uinput_pulsa_y_suelta(monkeypatch):
    from src import uinput
    d = uinput.DispositivoVirtual()
    escritos = []
    d._fd = 99
    monkeypatch.setattr(d, "_escribir", escritos.append)
    d.clic(pausa_s=0)
    assert escritos == [[(uinput.EV_KEY, uinput.BTN_LEFT, 1), (uinput.EV_SYN, uinput.SYN_REPORT, 0)],
                        [(uinput.EV_KEY, uinput.BTN_LEFT, 0), (uinput.EV_SYN, uinput.SYN_REPORT, 0)]]
    d._fd = None


# ------------------------------------------------------------ configuración

def test_umbrales_configurables_y_validados():
    cfg, avisos = desde_dict({"clic": {"umbral_cierre": 0.2, "umbral_apertura": 0.5}})
    assert (cfg.clic.umbral_cierre, cfg.clic.umbral_apertura) == (0.2, 0.5) and not avisos
    cfg, avisos = desde_dict({"clic": {"umbral_cierre": 0.5, "umbral_apertura": 0.4}})
    assert avisos and cfg.clic.umbral_cierre < cfg.clic.umbral_apertura


# ------------------------------------- pinza flexionada (cualquier dedo, cualquier flexión)
# Tras entrar en el modo clic con la «L», las puntas se juntan de distintas
# maneras. En todas: un clic por unión, el modo clic no se pierde, el cursor
# no se mueve y la pinza nunca se lee como puño (ni bloquea).

L_PULGAR = st.forma_pinza(ABIERTA_L, flex_indice=FLEX_L)[4]     # punta del pulgar en la «L»
FIN_INDICE = (60.0, 75.0, 45.0)                               # índice muy flexionado
N_CIERRE = 8                                                  # ~0,27 s para juntar


def lerp(a, b, k):
    return tuple(x + (y - x) * k for x, y in zip(a, b))


def contacto(F):
    return F[8] + 0.05 * st.AFUERA


def punta_indice(flex):
    return st.forma_pinza(0.0, flex_indice=flex)[8]


def union_pulgar_se_acerca():
    """1. Índice quieto (FLEX_L); el pulgar va de la «L» hasta la punta."""
    return [st.forma_pinza_flexionada(FLEX_L, lambda F, k=k: np.asarray(L_PULGAR) + (contacto(F) - L_PULGAR) * k)
            for k in np.linspace(0, 1, N_CIERRE)]


def union_indice_se_acerca(fin=FIN_INDICE):
    """2/4. El pulgar se coloca enfrente y se queda quieto; solo el índice se
    flexiona hasta tocarlo."""
    T = contacto(st._forma(st.INDICE, flex_ext=tuple(np.radians(f) for f in fin)))
    oponer = [st.forma_pinza_flexionada(FLEX_L, lambda F, k=k: np.asarray(L_PULGAR) + (T - L_PULGAR) * k)
              for k in np.linspace(0, 1, 4)]
    return oponer + [st.forma_pinza_flexionada(lerp(FLEX_L, fin, k), lambda F: T)
                     for k in np.linspace(0, 1, N_CIERRE)]


def union_ambos(fin=(50.0, 60.0, 35.0)):
    """3/6. Los dos se acercan a la vez: el índice se flexiona y el pulgar va
    a su encuentro."""
    return [st.forma_pinza_flexionada(lerp(FLEX_L, fin, k),
                                      lambda F, k=k: np.asarray(L_PULGAR) + (contacto(F) - L_PULGAR) * k)
            for k in np.linspace(0, 1, N_CIERRE)]


def union_pulgar_flexionado():
    """5. Índice quieto; el pulgar se FLEXIONA (su punta describe un arco
    hacia la palma) hasta tocar la punta del índice."""
    curva = np.array([0.35, 0.05, 0.45])
    return [st.forma_pinza_flexionada(
        FLEX_L, lambda F, k=k: np.asarray(L_PULGAR) + (contacto(F) - L_PULGAR) * k + np.sin(np.pi * k) * curva)
        for k in np.linspace(0, 1, N_CIERRE)]


UNIONES = {"pulgar_se_acerca": union_pulgar_se_acerca, "indice_se_acerca": union_indice_se_acerca,
           "ambos_se_acercan": union_ambos, "solo_indice_flexionado": lambda: union_indice_se_acerca((55.0, 70.0, 40.0)),
           "solo_pulgar_flexionado": union_pulgar_flexionado, "ambos_muy_flexionados": lambda: union_ambos((65.0, 75.0, 45.0))}


def hacer(e, formas, ruido=0.0004):
    for F in formas:
        e.frame(mano=st.mano_desde_forma(F, centro=tuple(e.p), ruido_mundo=ruido, rng=e.rng))


def pinza_completa(e, union, mantener=6):
    """Juntar (con la `union` dada), mantener y deshacer el camino."""
    formas = union()
    hacer(e, formas)
    hacer(e, [formas[-1]] * mantener)
    hacer(e, formas[::-1])


def sin_romper_el_modo_clic(e, n0):
    for est, acc in e.hist[n0:]:
        assert est.modo_mouse == MOUSE_CLICK, est.gesto_crudo
        assert est.puntero is None and not est.bloqueado
        assert all(a.tipo != TipoAccion.BLOQUEAR for a in acc)


@pytest.mark.parametrize("union", list(UNIONES))
def test_pinza_flexionada_un_clic(union):
    """Pruebas 1-6: cualquier manera de juntar las puntas = un clic."""
    e = Escena()
    e.modo_clic()
    n0 = len(e.hist)
    pinza_completa(e, UNIONES[union])
    assert e.clics() == 1, union
    sin_romper_el_modo_clic(e, n0)


@pytest.mark.parametrize("union", list(UNIONES))
def test_pinza_flexionada_mantenida_y_repetida(union):
    """7-8. Mantener 2 s: sin repetir. Separar y volver a juntar: otro clic."""
    e = Escena()
    e.modo_clic()
    n0 = len(e.hist)
    pinza_completa(e, UNIONES[union], mantener=60)
    assert e.clics() == 1
    pinza_completa(e, UNIONES[union])
    assert e.clics() == 2
    sin_romper_el_modo_clic(e, n0)


def test_9_varios_clics_seguidos_mezclando_maneras():
    e = Escena()
    e.modo_clic()
    n0 = len(e.hist)
    orden = list(UNIONES) * 2
    for u in orden:
        pinza_completa(e, UNIONES[u], mantener=3)
    assert e.clics() == len(orden)
    sin_romper_el_modo_clic(e, n0)


def test_pinza_flexionada_con_la_mano_en_movimiento():
    e = Escena()
    e.modo_clic()
    n0 = len(e.hist)
    for u in UNIONES:
        for F in UNIONES[u]() + [None] * 4:
            e.p = e.p + np.array([3.0, -1.0])
            if F is not None:
                ultima = F
            e.frame(mano=st.mano_desde_forma(ultima, centro=tuple(e.p), ruido_mundo=0.001, rng=e.rng))
        hacer(e, UNIONES[u]()[::-1])
    assert e.clics() == len(UNIONES)
    sin_romper_el_modo_clic(e, n0)


def test_la_pinza_flexionada_sin_modo_clic_no_cambia_nada():
    """Fuera del modo clic no hay persistencia: el clasificador decide como siempre."""
    from src.gestos import AnalizadorPostura
    a = AnalizadorPostura()
    g, _ = a.analizar(st.mano_desde_forma(union_ambos((65.0, 75.0, 45.0))[-1]))
    assert g != Gesto.INDICE                     # lectura instantánea: no es el puntero


def test_en_modo_clic_un_puno_de_verdad_sigue_bloqueando():
    e = Escena()
    e.modo_clic()
    for flex in (st.DOBLADO,):
        for _ in range(6):
            e.frame(mano=st.mano3d(st.PUNO, flex_dob=flex, centro=tuple(e.p)))
        assert e.m.bloqueado, flex
        assert e.hist[-1][0].modo_mouse == MOUSE_DISABLED


def test_salida_lenta_con_el_pulgar_opuesto_sin_recoger():
    """Índice recto y pulgar enfrente (preparado para pellizcar, no recogido):
    sigue en modo clic un buen rato; solo tras SALIDA_CLIC_LENTA_S vuelve a mover."""
    e = Escena()
    e.modo_clic()
    T = contacto(st._forma(st.INDICE, flex_ext=tuple(np.radians(f) for f in FIN_INDICE)))
    F = st.forma_pinza_flexionada(FLEX_L, lambda _: T)
    n0 = len(e.hist)
    hacer(e, [F] * int(SALIDA_CLIC_LENTA_S / DT))
    assert set(e.modos(n0)) == {MOUSE_CLICK}               # nunca antes de SALIDA_CLIC_LENTA_S
    hacer(e, [F] * 9)                                      # + retraso del filtro (≤ 0,3 s)
    assert e.hist[-1][0].modo_mouse == MOUSE_MOVE


def test_indice_enrollado_del_todo_es_puno():
    """Límite deliberado: con el índice enrollado del todo (70/85/55°) la punta
    acaba dentro de la palma, como en un puño; la seguridad manda y bloquea."""
    from src.gestos import postura_de_clic
    from src.gestos import AnalizadorPostura
    _, d = AnalizadorPostura().analizar(st.mano_desde_forma(union_indice_se_acerca((70.0, 85.0, 55.0))[-1]))
    assert not postura_de_clic(d, ConfigClic().umbral_apertura)


# ------------------------------------------------- filtro de la distancia (B)

def _primer_clic(seq, filtrar):
    d = DetectorClic(ConfigClic(), filtrar=filtrar)
    for i, x in enumerate(seq):
        if d.actualizar((i + 1) * DT, x, True).clic:
            return i


@pytest.mark.parametrize("n,margen", [(1, 1), (3, 1), (8, 1), (30, 2)])
def test_el_filtro_apenas_retrasa_el_clic(n, margen):
    """Juntar las puntas en n fotogramas: como mucho 1 fotograma (33 ms) más
    tarde; en un cierre lento (1 s), 2 (la distancia baja 0,03 por fotograma:
    el filtro va 0,06 palmas por detrás)."""
    seq = [0.9] * 10 + list(np.linspace(0.9, 0.05, n)) + [0.05] * 10
    assert _primer_clic(seq, True) - _primer_clic(seq, False) <= margen


def test_el_filtro_reduce_los_clics_duplicados_con_ruido():
    """Puntas juntas 2 s con ruido fuerte de los landmarks (también con las
    puntas separadas: el ruido es de la cámara). Como en la aplicación, un
    detector por sesión que se reinicia en cada entrada al modo clic (la
    estimación del ruido sobrevive): ninguna pinza con un segundo clic con
    σ 0,10, y con filtro no más que sin él."""
    def duplicados(filtrar, sigma):
        rng = np.random.default_rng(1)
        d = DetectorClic(ConfigClic(), filtrar=filtrar)
        t, n_dup = 0.0, 0
        for _ in range(100):
            d.reiniciar()
            n = 0
            for _ in range(10):
                t += DT
                d.actualizar(t, 0.9 + rng.normal(0, sigma) * 1.4, True)
            for _ in range(60):
                t += DT
                n += d.actualizar(t, 0.2 + abs(rng.normal(0, sigma)) + rng.normal(0, sigma), True).clic
            n_dup += n > 1
        return n_dup
    assert duplicados(True, 0.10) == 0
    # σ 0,14 en la distancia es muy superior al de 5 mm por landmark (≈0,08):
    # medido 1/100 (una reapertura imitada por el ruido 1,2 s después).
    assert duplicados(True, 0.14) <= 1
    assert duplicados(True, 0.14) <= duplicados(False, 0.14)


def test_la_estimacion_del_ruido_sobrevive_al_reinicio():
    d = DetectorClic(ConfigClic())
    rng = np.random.default_rng(0)
    for i in range(60):
        d.actualizar((i + 1) * DT, 0.8 + rng.normal(0, 0.1), True)
    r = d.ruido
    assert r > 0.02
    d.reiniciar()
    assert d.ruido == r


# -------------------------------- estabilidad con ruido de los landmarks (A + B)

@pytest.mark.parametrize("union", list(UNIONES))
@pytest.mark.parametrize("frames", [5, 30])
def test_sin_parpadeos_con_ruido(union, frames):
    """Pinzas lentas y rápidas con ruido como el de MediaPipe (4 mm en 3D, 2 px
    en la imagen): el modo no cambia, el pulgar mostrado no parpadea y cada
    unión da exactamente un clic."""
    for seed in range(4):
        e = Escena()
        e.rng = np.random.default_rng(seed)
        e.modo_clic()
        n0 = len(e.hist)
        fs = UNIONES[union]()
        fs = [fs[i] for i in np.linspace(0, len(fs) - 1, frames).round().astype(int)]
        for F in fs + [fs[-1]] * 10 + fs[::-1] + [fs[0]] * 10:
            e.frame(mano=st.mano_desde_forma(F, centro=tuple(e.p), ruido_mundo=0.004, ruido_img=2.0, rng=e.rng))
        H = e.hist[n0:]
        assert {est.modo_mouse for est, _ in H} == {MOUSE_CLICK}, (union, frames, seed)
        assert all("pulgar" in est.dedos and "índice" in est.dedos for est, _ in H)
        assert e.clics(n0) == 1, (union, frames, seed)
        assert all(est.puntero is None and not est.bloqueado for est, _ in H)


# ------------------------------------------ pérdidas temporales y detecciones defectuosas

def sin_mano(e, n):
    for _ in range(n):
        e.t += DT
        e.hist.append(e.m.procesar(e.t, [], (1280, 720)))


def test_perdida_breve_mantiene_el_modo_y_el_clic_sigue():
    """MediaPipe pierde la mano ~200 ms: se conserva el modo clic (sin clic ni
    movimiento durante la pérdida) y al volver la pinza funciona."""
    e = Escena()
    e.modo_clic()
    n0 = len(e.hist)
    sin_mano(e, 6)
    assert all(est.modo_mouse == MOUSE_CLICK and est.puntero is None for est, _ in e.hist[n0:])
    e.frames(3)
    assert e.hist[-1][0].modo_mouse == MOUSE_CLICK
    e.frames(4, sep=JUNTAS)
    assert e.clics() == 1


def test_perdida_larga_no_mantiene_el_estado():
    """Si la mano se pierde de verdad (más de `seguimiento.tiempo_perdida_ms`),
    el modo se olvida: al volver hay que activarse de nuevo."""
    e = Escena()
    e.modo_clic()
    sin_mano(e, int(e.cfg.seguimiento.tiempo_perdida_ms / 1000 / DT) + 3)
    assert e.m.modo_mouse == MOUSE_DISABLED
    est = e.frame(sep=JUNTAS)
    assert est.modo_mouse == MOUSE_DISABLED and e.clics() == 0


@pytest.mark.parametrize("n_malos", [1, 2])
def test_landmark_del_pulgar_defectuoso_no_hace_clic(n_malos):
    """Uno o dos fotogramas con la punta del pulgar mal estimada encima de la
    del índice (puntas separadas en realidad): ni clic ni cambio de modo."""
    e = Escena()
    e.modo_clic()
    n0 = len(e.hist)
    for _ in range(3):
        e.frames(6)
        for _ in range(n_malos):
            m = mano_escena(ABIERTA_L, tuple(e.p), rng=e.rng)
            m.puntos[4] = m.puntos[8] + 2.0
            m.mundo[4] = m.mundo[8] + 0.002
            e.frame(mano=m)
    e.frames(6)
    assert e.clics() == 0
    assert set(e.modos(n0)) == {MOUSE_CLICK}
