"""Reconocimiento independiente de la orientación de la mano.

Manos sintéticas 3D con giro (yaw, 90° = de costado), cabeceo (pitch) e
inclinación (roll), ruido en los landmarks y dedos en posturas naturales.
"""

import itertools
import math

import numpy as np
import pytest

from sinteticos import IntegradorScroll, A_MEDIAS, ABIERTA, DOS, PUNO, RELAJADO, mano3d
from src.acciones import TipoAccion
from src.configuracion import Configuracion
from src.controlador import MotorGestos
from src.gestos import AnalizadorPostura, Gesto, clasificar, estimar_orientacion

YAWS = (0, 25, 50, 70, 85, -25, -50, -70, -85)
PITCHES = (-35, 0, 35)
ROLLS = (-40, 0, 40)
ORIENTACIONES = list(itertools.product(YAWS, PITCHES, ROLLS))


def _tasa(dedos, esperado, **kw):
    rng = np.random.default_rng(3)
    aciertos = confusiones = 0
    for y, p, r in ORIENTACIONES:
        m = mano3d(dedos, yaw=y, pitch=p, roll=r, ruido_mundo=0.002, ruido_img=1.0, rng=rng, **kw)
        g = clasificar(m.puntos, m.mundo)[0]
        aciertos += g == esperado
        confusiones += g in (Gesto.MANO_ABIERTA, Gesto.DOS_DEDOS) and g != esperado
    return aciertos / len(ORIENTACIONES), confusiones


@pytest.mark.parametrize("dedos,esperado", [(ABIERTA, Gesto.MANO_ABIERTA), (DOS, Gesto.DOS_DEDOS),
                                            (PUNO, Gesto.PUNO)])
def test_postura_en_todas_las_orientaciones(dedos, esperado):
    tasa, confusiones = _tasa(dedos, esperado)
    assert tasa >= 0.97
    assert confusiones == 0


def test_posturas_naturales_no_se_confunden_entre_dos_y_cinco():
    """Dedos extendidos relajados y doblados sin apretar: puede quedar alguna
    lectura INCIERTA (sin acción), pero nunca dos dedos <-> cinco dedos."""
    t5, c5 = _tasa(ABIERTA, Gesto.MANO_ABIERTA, flex_ext=RELAJADO, flex_dob=A_MEDIAS)
    t2, c2 = _tasa(DOS, Gesto.DOS_DEDOS, flex_ext=RELAJADO, flex_dob=A_MEDIAS)
    assert t5 >= 0.95 and t2 >= 0.85
    assert c5 == 0 and c2 == 0


@pytest.mark.parametrize("yaw", [0, 45, 80, -80])
def test_dos_dedos_de_frente_girada_y_de_costado(yaw):
    m = mano3d(DOS, yaw=yaw, ruido_mundo=0.002)
    g, d = clasificar(m.puntos, m.mundo)
    assert g == Gesto.DOS_DEDOS
    assert d.extendidos[1:] == (True, True, False, False)


def test_no_usa_solo_la_vertical_mano_horizontal_e_invertida():
    """Mano apuntando a un lado o hacia abajo: con coordenadas verticales
    ingenuas los dedos «no estarían arriba»; con ángulos 3D da igual."""
    for roll in (90, -90, 180):
        assert clasificar(*(lambda m: (m.puntos, m.mundo))(mano3d(ABIERTA, roll=roll)))[0] == Gesto.MANO_ABIERTA
        assert clasificar(*(lambda m: (m.puntos, m.mundo))(mano3d(DOS, roll=roll)))[0] == Gesto.DOS_DEDOS


def test_sin_landmarks_del_mundo_usa_los_de_imagen():
    for y in (0, 40, -40):
        m = mano3d(DOS, yaw=y)
        assert clasificar(m.puntos)[0] == Gesto.DOS_DEDOS


def test_histeresis_por_dedo_evita_parpadeo():
    """Anular en el límite (puntuación ~0.5): sin histéresis oscilaría; con ella
    se mantiene el estado previo."""
    a = AnalizadorPostura()
    limite = (math.radians(32), math.radians(40), math.radians(22))
    assert a.analizar(mano3d(ABIERTA))[0] == Gesto.MANO_ABIERTA
    rng = np.random.default_rng(0)
    gestos = {a.analizar(mano3d(ABIERTA, flex_ext=limite, ruido_mundo=0.0015, rng=rng))[0]
              for _ in range(60)}
    assert gestos == {Gesto.MANO_ABIERTA}


def test_mano_cortada_por_el_borde_es_incierta():
    a = AnalizadorPostura()
    m = mano3d(ABIERTA)
    m.dentro = 0.6
    assert a.analizar(m)[0] == Gesto.INCIERTO


def test_mano_demasiado_pequena_es_incierta():
    a = AnalizadorPostura()
    assert a.analizar(mano3d(ABIERTA, palma=12))[0] == Gesto.INCIERTO


def test_exigir_pulgar():
    m = mano3d((False, True, True, True, True))
    assert clasificar(m.puntos, m.mundo)[0] == Gesto.MANO_ABIERTA
    assert clasificar(m.puntos, m.mundo, exigir_pulgar=True)[0] == Gesto.INCIERTO


def test_orientacion_estimada():
    assert estimar_orientacion(mano3d(ABIERTA)).vista == "FRONTAL"
    assert estimar_orientacion(mano3d(ABIERTA)).cara == "PALMA"
    assert estimar_orientacion(mano3d(ABIERTA, yaw=45)).vista == "GIRADA"
    assert estimar_orientacion(mano3d(ABIERTA, yaw=85)).vista == "DE COSTADO"
    assert estimar_orientacion(mano3d(ABIERTA, yaw=180)).cara == "DORSO"
    assert estimar_orientacion(mano3d(ABIERTA, lado="izquierda", palma=70)).cara == "PALMA"
    assert abs(estimar_orientacion(mano3d(ABIERTA, roll=30)).inclinacion - 30) < 3


# ------------------------------------------------------- motor completo en 3D

DT = 1 / 30


class Escena3D:
    def __init__(self, cfg=None, **pose):
        self.cfg = cfg or Configuracion()
        self.m = MotorGestos(self.cfg)
        self.t = 0.0
        self.p = np.array([320.0, 260.0])
        self.acciones = []
        self.scroll = IntegradorScroll()
        self.est = None
        self.rng = np.random.default_rng(0)
        self.pose = pose

    def frame(self, dedos=ABIERTA, visible=True, **kw):
        self.t += DT
        pose = {**self.pose, **kw}
        manos = [mano3d(dedos, centro=self.p + self.rng.normal(0, 1.0, 2), ruido_mundo=0.0015,
                        ruido_img=0.8, rng=self.rng, **pose)] if visible else []
        self.est, acc = self.m.procesar(self.t, manos)
        self.acciones += [(a.tipo, a.clics) for a in acc]
        self.acciones += self.scroll(self.est.scroll_objetivo, DT)

    def quieto(self, s, dedos=ABIERTA, **kw):
        for _ in range(int(s * 30)):
            self.frame(dedos, **kw)

    def mover(self, dx, dy, s, dedos=ABIERTA, **kw):
        n = int(s * 30)
        ini = self.p.copy()
        for i in range(1, n + 1):
            self.p = ini + np.array([dx, dy]) * (0.5 - 0.5 * math.cos(math.pi * i / n))
            self.frame(dedos, **kw)

    def tipos(self):
        return [t for t, _ in self.acciones]


@pytest.mark.parametrize("pose", [dict(), dict(yaw=40), dict(yaw=-35, pitch=25), dict(roll=30),
                                  dict(yaw=60, roll=-20)])
def test_workspaces_con_mano_inclinada(pose):
    e = Escena3D(**pose)
    e.quieto(0.4)
    e.mover(160, 0, 0.3)
    e.quieto(0.8)
    e.mover(-160, 0, 0.6)      # regreso: no dispara
    e.quieto(0.8)
    e.mover(-160, 0, 0.3)
    e.quieto(0.6)
    # Primero X+ (derecha) = anterior; luego X- (izquierda) = siguiente.
    assert e.tipos() == [TipoAccion.WORKSPACE_ANTERIOR, TipoAccion.WORKSPACE_SIGUIENTE]


@pytest.mark.parametrize("pose", [dict(), dict(yaw=80), dict(yaw=-80), dict(yaw=50, pitch=-25)])
def test_pestanas_con_dos_dedos_de_frente_y_de_costado(pose):
    e = Escena3D(**pose)
    e.quieto(0.4, DOS)
    e.mover(160, 0, 0.3, DOS)
    e.quieto(0.8, DOS)
    e.mover(-160, 0, 0.6, DOS)
    e.quieto(0.8, DOS)
    e.mover(-160, 0, 0.3, DOS)
    e.quieto(0.6, DOS)
    # Primero X+ (derecha) = anterior; luego X- (izquierda) = siguiente.
    assert e.tipos() == [TipoAccion.PESTANA_ANTERIOR, TipoAccion.PESTANA_SIGUIENTE]


def test_scroll_continuo_no_se_corta_por_parpadeos_de_postura():
    e = Escena3D(yaw=30)
    e.quieto(0.4)
    e.mover(0, 100, 0.35)
    n0 = len(e.acciones)
    huecos, ultimo = [], e.t
    for i in range(60):        # 2 s manteniendo la mano abajo, con parpadeos
        dedos = DOS if i % 15 in (3, 4) else ABIERTA     # 2 fotogramas "dos dedos"
        visible = i % 20 != 10                           # y pérdidas de un fotograma
        antes = len(e.acciones)
        e.frame(dedos, visible=visible)
        if len(e.acciones) > antes:
            huecos.append(e.t - ultimo)
            ultimo = e.t
    clics = sum(c for t, c in e.acciones[n0:])
    assert {t for t, _ in e.acciones} == {TipoAccion.SCROLL_ARRIBA}    # mano abajo (Y+)
    assert clics >= 10
    assert max(huecos) < 0.35, "el scroll no debe detenerse y reiniciarse"


def test_scroll_proporcional_al_desplazamiento():
    def clics(dy):
        e = Escena3D()
        e.quieto(0.4)
        e.mover(0, dy, 0.3)
        e.quieto(1.0)
        return sum(c for _, c in e.acciones)
    poco, mucho = clics(55), clics(140)
    assert 0 < poco < mucho


def test_scroll_arranca_rapido():
    e = Escena3D()
    e.quieto(0.4)
    t0 = e.t
    ini = e.p.copy()
    t_primero = None
    for i in range(1, 30):      # baja la mano ~1.4 palmas en 0.3 s y la mantiene
        f = min(1.0, i / 9)
        e.p = ini + np.array([0, 100.0 * (0.5 - 0.5 * math.cos(math.pi * f))])
        e.frame()
        # Con la rueda de alta resolución el primer envío sale en cuanto la
        # velocidad objetivo deja de ser 0 (fracciones de clic a 120 Hz).
        if e.est.scroll_objetivo and t_primero is None:
            t_primero = e.t - t0
    assert t_primero is not None and t_primero <= 0.25, t_primero


def test_dos_dedos_nunca_hace_scroll_ni_workspace():
    e = Escena3D(yaw=75)
    e.quieto(0.4, DOS)
    e.mover(0, 110, 0.3, DOS)
    e.quieto(1.0, DOS)
    assert e.acciones == []


def test_mano_tapada_no_ejecuta_acciones():
    e = Escena3D()
    e.quieto(0.4)
    m_orig = e.m.procesar

    def tapada(t, manos):
        for m in manos:
            m.dentro = 0.5
        return m_orig(t, manos)
    e.m.procesar = tapada
    e.quieto(0.5)               # lectura INCIERTA mantenida más que la gracia
    e.mover(160, 0, 0.3)
    e.quieto(0.5)
    assert e.acciones == []
    assert e.est.gesto == Gesto.INCIERTO


def test_perdida_y_recuperacion_de_seguimiento():
    e = Escena3D()
    e.quieto(0.4)
    for _ in range(20):         # ~0.66 s sin mano: se reinicia
        e.frame(visible=False)
    assert e.est.fase == "SIN MANO"
    e.quieto(0.4)               # vuelve: reactivación rápida
    assert e.est.fase == "ACTIVO"
    e.mover(-160, 0, 0.3)
    e.quieto(0.5)
    assert e.tipos() == [TipoAccion.WORKSPACE_SIGUIENTE]


def test_deslizamientos_repetidos_sin_duplicados():
    e = Escena3D()
    e.quieto(0.4)
    for _ in range(3):
        e.mover(-160, 0, 0.25)
        e.mover(160, 0, 0.25)   # regreso inmediato y rápido
        e.quieto(0.35)
    assert e.tipos() == [TipoAccion.WORKSPACE_SIGUIENTE] * 3
