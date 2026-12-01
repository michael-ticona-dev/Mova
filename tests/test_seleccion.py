"""Una sola persona, una sola mano: manos adicionales, lado fijado, pérdida y
recuperación controlada. SIMULADO con manos sintéticas."""

import numpy as np

from sinteticos import ABIERTA, mano_en
from src.acciones import TipoAccion
from src.configuracion import Configuracion
from src.controlador import EstadoGesto, MotorGestos

DT = 1 / 30


class Escena:
    def __init__(self, cfg=None):
        self.cfg = cfg or Configuracion()
        self.m = MotorGestos(self.cfg)
        self.t = 0.0
        self.hist = []

    @property
    def est(self):
        return self.hist[-1][0]

    def acciones(self):
        return [a.tipo for _, acc in self.hist for a in acc]

    def frame(self, manos):
        self.t += DT
        est, acc = self.m.procesar(self.t, manos, (640, 480))
        self.hist.append((est, acc))
        return est


def der(x, y=260.0, palma=70.0):
    return mano_en((x, y), ABIERTA, palma=palma, lado="derecha")


def izq(x, y=260.0, palma=70.0):
    return mano_en((x, y), ABIERTA, palma=palma, lado="izquierda")


def test_segunda_mano_es_ignorada_aunque_sea_mas_grande():
    e = Escena()
    for _ in range(20):
        e.frame([der(320)])
    for _ in range(30):
        est = e.frame([der(320), izq(120, palma=110)])
        assert est.mano.lateralidad == "derecha"
        assert est.ignoradas == 1
    assert e.est.lado_sesion == "derecha"


def test_otra_mano_que_se_mueve_no_ejecuta_acciones():
    e = Escena()
    for _ in range(20):
        e.frame([der(320)])               # mano propia quieta y activada
    for i in range(1, 15):                # otra persona desliza su mano
        e.frame([der(320), izq(560 - 30 * i)])
    for _ in range(20):
        e.frame([der(320), izq(140)])
    assert e.acciones() == []


def test_lado_fijado_no_cambia_si_aparece_solo_la_otra_mano():
    e = Escena()
    for _ in range(20):
        e.frame([der(320)])
    for _ in range(20):                   # la mano derecha se va
        e.frame([])
    assert e.est.estado == EstadoGesto.SIN_MANO
    for _ in range(30):                   # aparece una izquierda
        est = e.frame([izq(320)])
        assert est.mano is None and est.seleccion == "OTRA MANO IGNORADA"
    est = e.frame([der(330)])             # vuelve la derecha: se recupera
    assert est.mano is not None and est.mano.lateralidad == "derecha"


def test_salto_brusco_de_posicion_no_se_adopta_como_la_misma_mano():
    """Con max_manos=1, MediaPipe puede pasar a seguir a otra mano lejana del
    mismo lado: no es la mano seguida."""
    e = Escena()
    for _ in range(20):
        e.frame([der(320)])
    est = e.frame([der(560, y=120)])
    assert est.mano is None


def test_recuperacion_controlada_cerca_y_despues_en_cualquier_sitio():
    e = Escena()
    for _ in range(20):
        e.frame([der(320)])
    for _ in range(12):                   # ~0.4 s: pérdida larga (> 350 ms)
        e.frame([])
    assert e.est.estado == EstadoGesto.SIN_MANO
    # Dentro de la ventana de recuperación: lejos no, cerca sí
    assert e.frame([der(600, y=100)]).mano is None
    assert e.frame([der(340)]).mano is not None
    assert e.est.seleccion == "RECUPERANDO"


def test_tras_la_ventana_de_recuperacion_se_acepta_en_cualquier_sitio():
    e = Escena()
    for _ in range(20):
        e.frame([der(320)])
    for _ in range(70):                   # > 350 ms + 1500 ms
        e.frame([])
    assert e.frame([der(600, y=100)]).mano is not None


def test_la_mano_recuperada_debe_volver_a_activarse():
    e = Escena()
    for _ in range(20):
        e.frame([der(320)])
    for _ in range(15):
        e.frame([])
    for i in range(1, 10):                # vuelve ya moviéndose: nada
        e.frame([der(320 - 18 * i)])
    assert e.acciones() == []
    assert not e.est.armado


def test_cambiar_de_mano_libera_el_lado():
    e = Escena()
    for _ in range(20):
        e.frame([der(320)])
    e.m.liberar_mano()
    for _ in range(20):
        est = e.frame([izq(320)])
    assert est.mano is not None and est.lado_sesion == "izquierda"


def test_sin_bloqueo_de_mano_se_comporta_como_antes():
    cfg = Configuracion()
    cfg.deteccion.bloquear_mano = False
    e = Escena(cfg)
    for _ in range(10):
        e.frame([der(320)])
    est = e.frame([izq(320)])
    assert est.mano is not None


def test_mano_preferida_fija_el_lado_desde_el_principio():
    cfg = Configuracion()
    cfg.deteccion.mano_preferida = "izquierda"
    e = Escena(cfg)
    for _ in range(10):
        est = e.frame([der(320)])
    assert est.mano is None
    assert e.frame([izq(320)]).mano is not None


def test_deslizamiento_rapido_no_rompe_la_continuidad():
    e = Escena()
    for _ in range(20):
        e.frame([der(320)])
    for i in range(1, 9):                 # 240 px en 8 fotogramas (~3,5 palmas en 0,27 s)
        est = e.frame([der(320 - 30 * i)])
        assert est.mano is not None
    assert TipoAccion.WORKSPACE_SIGUIENTE in e.acciones()
