"""Puntero con un solo índice: clasificación estricta, mapeo a pantalla,
límites, temblor, entrada/salida sin saltos, pérdida y recuperación.
SIMULADO: manos sintéticas y un cursor falso (no mueve el cursor real)."""

import math

import numpy as np
import pytest

from sinteticos import ABIERTA, DOS, INDICE, PUNO, mano3d, mano_en
from src.configuracion import ConfigPuntero, ConfigScroll, Configuracion
from src.controlador import EstadoGesto, MotorGestos
from src.gestos import AnalizadorPostura, Gesto
from src.puntero import MapeadorPuntero, Pantalla
from src.salida_continua import ControlContinuo

DT = 1 / 30
PISTOLA = (True, True, False, False, False)
TRES = (False, True, True, True, False)
CUERNOS = (False, True, False, False, True)
MEDIO = (False, False, True, False, False)
POSES = [dict(), dict(yaw=45), dict(yaw=80), dict(yaw=-70), dict(roll=40), dict(yaw=30, pitch=25)]


def gesto3d(dedos, **pose):
    a = AnalizadorPostura()
    for _ in range(3):
        g, _ = a.analizar(mano3d(dedos, **pose))
    return g


# ------------------------------------------------------------ clasificación

@pytest.mark.parametrize("pose", POSES)
def test_un_solo_indice_se_detecta_en_varias_orientaciones(pose):
    assert gesto3d(INDICE, **pose) == Gesto.INDICE


@pytest.mark.parametrize("pose", POSES)
@pytest.mark.parametrize("dedos", [DOS, TRES, CUERNOS, MEDIO, ABIERTA, PUNO])
def test_combinaciones_incorrectas_no_son_puntero(dedos, pose):
    assert gesto3d(dedos, **pose) != Gesto.INDICE


@pytest.mark.parametrize("pose", POSES)
def test_indice_y_pulgar_en_l_tambien_mueve_el_puntero(pose):
    """La «L» es la postura del clic de pinza: el puntero sigue con el índice."""
    assert gesto3d(PISTOLA, **pose) == Gesto.INDICE


# ------------------------------------------------------------- mapeo puro

def mapeador(**kw):
    m = MapeadorPuntero(ConfigPuntero(**kw))
    m.pantalla = Pantalla(0, 0, 1920, 1080)
    return m


def test_mapeo_del_area_a_la_pantalla_completa_y_limites():
    m = mapeador()
    c = m.cfg
    assert tuple(m.a_pantalla(np.array([c.area_x_min, c.area_y_min]))) == (0, 0)
    assert tuple(m.a_pantalla(np.array([c.area_x_max, c.area_y_max]))) == (1919, 1079)
    centro = m.a_pantalla(np.array([(c.area_x_min + c.area_x_max) / 2, (c.area_y_min + c.area_y_max) / 2]))
    assert centro == pytest.approx([959.5, 539.5])
    # Fuera del área (o de la imagen): se recorta al borde, nunca fuera de la pantalla
    for n in ([-0.5, -0.5], [1.5, 1.5], [0.0, 1.0], [1.0, 0.0]):
        p = m.a_pantalla(np.array(n))
        assert 0 <= p[0] <= 1919 and 0 <= p[1] <= 1079


def test_pantalla_desplazada_en_el_layout():
    m = mapeador()
    m.pantalla = Pantalla(1920, 0, 2560, 1440)      # segundo monitor a la derecha
    p = m.a_pantalla(np.array([0.0, 0.0]))
    assert tuple(p) == (1920, 0)
    p = m.a_pantalla(np.array([1.0, 1.0]))
    assert tuple(p) == (1920 + 2559, 1439)


def test_sensibilidad_reduce_el_recorrido_necesario():
    normal, sensible = mapeador(), mapeador(sensibilidad=2.0)
    a = np.array([0.6, 0.45])
    dn = abs(normal.a_pantalla(a)[0] - 959.5)
    ds = abs(sensible.a_pantalla(a)[0] - 959.5)
    assert ds == pytest.approx(2 * dn, rel=0.01)


def test_inversion_horizontal():
    m = mapeador()
    tam = (640, 480)
    der = mano_en((420.0, 240.0), INDICE)
    izq = mano_en((220.0, 240.0), INDICE)
    xd = m.actualizar(0.0, der, tam).objetivo[0]
    m.reiniciar()
    xi = m.actualizar(0.0, izq, tam).objetivo[0]
    assert xd > xi                                  # imagen espejada: derecha = derecha
    for cfg in (dict(invertir_x=True),):
        mi = mapeador(**cfg)
        xd2 = mi.actualizar(0.0, der, tam).objetivo[0]
        mi.reiniciar()
        xi2 = mi.actualizar(0.0, izq, tam).objetivo[0]
        assert xd2 < xi2
    sin_espejo = MapeadorPuntero(ConfigPuntero(), espejo=False)
    sin_espejo.pantalla = Pantalla(0, 0, 1920, 1080)
    xd3 = sin_espejo.actualizar(0.0, der, tam).objetivo[0]
    sin_espejo.reiniciar()
    assert xd3 < sin_espejo.actualizar(0.0, izq, tam).objetivo[0]


def test_dedo_quieto_con_temblor_no_mueve_el_objetivo():
    m = mapeador()
    rng = np.random.default_rng(1)
    objetivos = []
    for i in range(90):
        pos = np.array([320.0, 240.0]) + rng.normal(0, 1.2, 2)   # temblor ~1 px en la cámara
        objetivos.append(m.actualizar(i * DT, mano_en(pos, INDICE), (640, 480)).objetivo)
    o = np.array(objetivos[15:])
    assert np.ptp(o[:, 0]) <= 2 * m.cfg.zona_muerta_px + 1
    assert np.ptp(o[:, 1]) <= 2 * m.cfg.zona_muerta_px + 1


def test_movimiento_del_dedo_se_sigue_con_precision():
    m = mapeador()
    for i in range(60):
        x = 250 + 3 * i                              # recorre 180 px de la cámara
        lec = m.actualizar(i * DT, mano_en((x, 240.0), INDICE), (640, 480))
    esperado = m.a_pantalla(lec.punta_norm)
    assert np.linalg.norm(lec.objetivo - esperado) <= m.cfg.zona_muerta_px + 1e-6


# ------------------------------------------------------- salida continua

class Cursor:
    def __init__(self, x=100.0, y=100.0):
        self.pos = (x, y)
        self.envios = []

    def mover(self, x, y):
        self.pos = (x, y)
        self.envios.append((x, y))

    def leer(self):
        return self.pos


def control(cursor, **kw):
    c = ControlContinuo(ConfigPuntero(**kw), ConfigScroll(), mover_cursor=cursor.mover,
                        leer_cursor=cursor.leer, leer_pantalla=lambda: Pantalla(0, 0, 1920, 1080))
    c.tick(0.0, 0.0)          # lee la pantalla
    return c


def correr(c, segundos, hz=120, t0=0.0):
    for i in range(int(segundos * hz)):
        c.tick(1 / hz, t0 + i / hz)


def test_al_activar_parte_del_cursor_real_sin_salto():
    cur = Cursor(100, 100)
    c = control(cur)
    c.puntero_objetivo(np.array([1500.0, 900.0]))
    correr(c, 1 / 120)
    primero = cur.envios[0]
    assert math.dist(primero, (100, 100)) < 5, primero      # arranca desde donde estaba
    correr(c, 1.5)
    assert cur.pos == (1500, 900)


def test_velocidad_maxima_y_limites_de_pantalla():
    cur = Cursor(0, 0)
    c = control(cur, velocidad_maxima=2000)
    c.puntero_objetivo(np.array([5000.0, -300.0]))          # fuera de la pantalla
    correr(c, 2.0)
    pasos = np.diff(np.array([(0, 0)] + cur.envios, float), axis=0)
    assert np.linalg.norm(pasos, axis=1).max() <= 2000 / 120 + 1.5
    assert all(0 <= x <= 1919 and 0 <= y <= 1079 for x, y in cur.envios)
    assert cur.pos == (1919, 0)


def test_movimiento_suave_sin_rebote():
    cur = Cursor(500, 500)
    c = control(cur)
    c.puntero_objetivo(np.array([900.0, 500.0]))
    correr(c, 1.0)
    xs = [x for x, _ in cur.envios]
    assert max(xs) <= 900, "sin sobrepasar el objetivo (amortiguamiento crítico)"
    assert all(b >= a for a, b in zip(xs, xs[1:])), "monótono: sin vibración"


def test_objetivo_a_30hz_produce_movimiento_continuo_a_120hz():
    cur = Cursor(500, 500)
    c = control(cur)
    t = 0.0
    for k in range(30):                    # el dedo se mueve 600 px/s, objetivo cada 33 ms
        c.puntero_objetivo(np.array([500.0 + 20 * k, 500.0]))
        for _ in range(4):
            c.tick(1 / 120, t)
            t += 1 / 120
    xs = np.array([x for x, _ in cur.envios[20:]], float)
    pasos = np.diff(xs)
    assert pasos.min() >= 0
    assert pasos.max() < 3 * np.median(pasos) + 1, "sin escalones de 30 Hz"


def test_recuperacion_tras_perder_la_mano_sin_salto():
    cur = Cursor(800, 500)
    c = control(cur, velocidad_maxima=3000)
    c.puntero_objetivo(np.array([800.0, 500.0]))
    correr(c, 0.3)
    c.puntero_soltar()                     # se pierde la mano
    correr(c, 0.3)
    n = len(cur.envios)
    c.puntero_objetivo(np.array([1600.0, 900.0]))   # reaparece lejos
    correr(c, 0.05)
    nuevos = np.array([(800, 500)] + cur.envios[n:], float)
    assert np.linalg.norm(np.diff(nuevos, axis=0), axis=1).max() <= 3000 / 120 + 1.5


def test_soltar_detiene_el_cursor():
    cur = Cursor(0, 0)
    c = control(cur)
    c.puntero_objetivo(np.array([1000.0, 1000.0]))
    correr(c, 0.1)
    c.puntero_soltar()
    n = len(cur.envios)
    correr(c, 0.5)
    assert len(cur.envios) == n


# -------------------------------------------------- integración con el motor

class Escena:
    def __init__(self, cfg=None):
        self.cfg = cfg or Configuracion()
        self.m = MotorGestos(self.cfg)
        self.m.puntero.pantalla = Pantalla(0, 0, 1920, 1080)
        self.t = 0.0
        self.p = np.array([320.0, 260.0])
        self.rng = np.random.default_rng(0)
        self.hist = []

    def frame(self, dedos=INDICE, visible=True):
        self.t += DT
        manos = [mano_en(self.p + self.rng.normal(0, 0.8, 2), dedos)] if visible else []
        est, acc = self.m.procesar(self.t, manos, (640, 480))
        self.hist.append((est, acc))
        return est

    def quieto(self, s, dedos=INDICE):
        for _ in range(int(s * 30)):
            self.frame(dedos)

    def mover(self, dx, dy, s, dedos=INDICE):
        n = int(s * 30)
        ini = self.p.copy()
        for i in range(1, n + 1):
            self.p = ini + np.array([dx, dy]) * (i / n)
            self.frame(dedos)


def test_el_puntero_solo_se_activa_con_el_indice_confirmado_y_activado():
    e = Escena()
    est = e.frame()
    assert est.puntero is None                         # aún sin estabilizar ni activar
    e.quieto(0.4)
    est = e.hist[-1][0]
    assert est.estado == EstadoGesto.PUNTERO and est.puntero is not None
    e.quieto(0.4, DOS)
    assert e.hist[-1][0].puntero is None


def test_el_puntero_sigue_al_indice_y_no_emite_acciones():
    e = Escena()
    e.quieto(0.4)
    x0 = e.hist[-1][0].puntero.objetivo[0]
    e.mover(150, 0, 0.5)
    e.quieto(0.3)
    x1 = e.hist[-1][0].puntero.objetivo[0]
    assert x1 - x0 > 300
    assert all(acc == [] for _, acc in e.hist)


def test_parpadeo_breve_de_postura_no_corta_el_puntero():
    e = Escena()
    e.quieto(0.4)
    for i in range(30):
        e.frame(DOS if i % 10 == 3 else INDICE)        # un fotograma dudoso cada 10
        assert e.hist[-1][0].puntero is not None


def test_puntero_deshabilitado():
    cfg = Configuracion()
    cfg.gestos.puntero = False
    e = Escena(cfg)
    e.quieto(0.6)
    assert all(est.puntero is None for est, _ in e.hist)
