"""Motor de gestos completo con manos sintéticas a 30 FPS."""

import math

import numpy as np

from sinteticos import IntegradorScroll, ABIERTA, DOS, INDICE, PULGAR, PUNO, mano_en
from src.acciones import TipoAccion
from src.configuracion import Configuracion
from src.controlador import MotorGestos

DT = 1 / 30


class Escena:
    def __init__(self, cfg=None):
        self.cfg = cfg or Configuracion()
        self.m = MotorGestos(self.cfg)
        self.t = 0.0
        self.p = np.array([320.0, 260.0])
        self.acciones = []
        self.scroll = IntegradorScroll()
        self.est = None
        self.rng = np.random.default_rng(0)

    def frame(self, dedos=ABIERTA, visible=True, **kw):
        self.t += DT
        manos = [mano_en(self.p + self.rng.normal(0, 1.0, 2), dedos, **kw)] if visible else []
        self.est, acc = self.m.procesar(self.t, manos)
        self.acciones += [a.tipo for a in acc]
        self.acciones += [t for t, _ in self.scroll(self.est.scroll_objetivo, DT)]

    def quieto(self, s, dedos=ABIERTA, **kw):
        for _ in range(int(s * 30)):
            self.frame(dedos, **kw)

    def mover(self, dx, dy, s, dedos=ABIERTA):
        n = int(s * 30)
        ini = self.p.copy()
        for i in range(1, n + 1):
            self.p = ini + np.array([dx, dy]) * (0.5 - 0.5 * math.cos(math.pi * i / n))
            self.frame(dedos)


def test_activacion_y_cambio_de_workspace_unico():
    e = Escena()
    e.quieto(0.7)
    assert e.est.armado and e.est.fase == "ACTIVO"
    e.mover(-160, 0, 0.3)
    e.quieto(1.0)
    assert e.acciones == [TipoAccion.WORKSPACE_SIGUIENTE]


# --- direcciones de cada gesto, una por prueba (especificación de ejes X/Y)

def test_mano_abierta_izquierda_x_negativo_workspace_siguiente():
    e = Escena()
    e.quieto(0.7)
    e.mover(-160, 0, 0.3)
    e.quieto(1.0)
    assert e.acciones == [TipoAccion.WORKSPACE_SIGUIENTE]


def test_mano_abierta_derecha_x_positivo_workspace_anterior():
    e = Escena()
    e.quieto(0.7)
    e.mover(160, 0, 0.3)
    e.quieto(1.0)
    assert e.acciones == [TipoAccion.WORKSPACE_ANTERIOR]


def test_dos_dedos_izquierda_pestana_siguiente():
    e = Escena()
    e.quieto(0.7, DOS)
    e.mover(-160, 0, 0.3, DOS)
    e.quieto(1.0, DOS)
    assert e.acciones == [TipoAccion.PESTANA_SIGUIENTE]


def test_dos_dedos_derecha_pestana_anterior():
    e = Escena()
    e.quieto(0.7, DOS)
    e.mover(160, 0, 0.3, DOS)
    e.quieto(1.0, DOS)
    assert e.acciones == [TipoAccion.PESTANA_ANTERIOR]


def test_mano_plana_arriba_y_negativo_scroll_abajo():
    e = Escena()
    e.quieto(0.7)
    e.mover(0, -90, 0.4)
    e.quieto(0.8)
    assert e.acciones and set(e.acciones) == {TipoAccion.SCROLL_ABAJO}
    assert e.est.clasificacion == "PLANA"


def test_mano_plana_abajo_y_positivo_scroll_arriba():
    e = Escena()
    e.quieto(0.7)
    e.mover(0, 90, 0.4)
    e.quieto(0.8)
    assert e.acciones and set(e.acciones) == {TipoAccion.SCROLL_ARRIBA}
    assert e.est.clasificacion == "PLANA"


def test_mano_que_entra_moviendose_no_dispara():
    e = Escena()
    e.mover(200, 0, 0.3)       # aparece ya en movimiento, sin activación
    e.quieto(0.1)
    assert e.acciones == []


def test_dos_dedos_pestanas_segun_especificacion():
    e = Escena()
    e.quieto(0.7, DOS)
    e.mover(-160, 0, 0.3, DOS)
    e.quieto(1.0, DOS)
    e.mover(160, 0, 0.6, DOS)  # retorno lento al centro: no dispara
    e.quieto(1.0, DOS)
    e.mover(160, 0, 0.3, DOS)
    e.quieto(1.0, DOS)
    # Izquierda = pestaña siguiente (Ctrl+Tab); derecha = anterior (Ctrl+Shift+Tab)
    assert e.acciones == [TipoAccion.PESTANA_SIGUIENTE, TipoAccion.PESTANA_ANTERIOR]


def test_dos_dedos_no_hace_scroll():
    e = Escena()
    e.quieto(0.7, DOS)
    e.mover(0, -100, 0.3, DOS)
    e.quieto(1.0, DOS)
    assert e.acciones == []


def test_scroll_invertido():
    cfg = Configuracion()
    cfg.scroll.invertir = True
    e = Escena(cfg)
    e.quieto(0.7)
    e.mover(0, 90, 0.4)
    e.quieto(0.8)
    assert set(e.acciones) == {TipoAccion.SCROLL_ABAJO}


def test_cambio_de_gesto_no_se_interpreta_como_movimiento():
    e = Escena()
    e.quieto(0.7)
    e.quieto(0.2, DOS)         # cambia de postura y enseguida se mueve
    e.mover(160, 0, 0.3, DOS)
    e.quieto(1.0, DOS)
    assert e.acciones == []


def test_parpadeo_de_postura_durante_el_deslizamiento_no_lo_anula():
    """Caso real del registro: DOS DEDOS -> ÍNDICE por desenfoque a mitad del gesto."""
    e = Escena()
    e.quieto(0.7, DOS)
    ini = e.p.copy()
    for i in range(1, 10):
        e.p = ini + np.array([-160.0, 0]) * (0.5 - 0.5 * math.cos(math.pi * i / 9))
        e.frame(INDICE if 3 <= i <= 8 else DOS)
    e.quieto(1.0, DOS)
    assert e.acciones == [TipoAccion.PESTANA_SIGUIENTE]


def test_deslizamiento_que_sale_del_encuadre():
    """Caso real del registro: la mano se pierde a mitad del deslizamiento."""
    e = Escena()
    e.quieto(0.7)
    ini = e.p.copy()
    for i in range(1, 5):      # recorre menos del umbral y desaparece
        e.p = ini + np.array([18.0 * i, 0])
        e.frame()
    assert e.acciones == [], "aún no debe haber disparado con la mano visible"
    e.frame(visible=False)
    assert e.acciones == [TipoAccion.WORKSPACE_ANTERIOR]     # iba hacia X+
    for _ in range(20):
        e.frame(visible=False)
    assert e.acciones == [TipoAccion.WORKSPACE_ANTERIOR]


def test_mano_que_se_retira_hacia_abajo_no_dispara():
    e = Escena()
    e.quieto(0.7)
    ini = e.p.copy()
    for i in range(1, 6):
        e.p = ini + np.array([0, 35.0 * i])
        e.frame()
    for _ in range(20):
        e.frame(visible=False)
    assert e.acciones == []


def test_puno_pausa_opcional_y_mano_abierta_reanuda():
    """Comportamiento anterior, ahora opcional (gestos.pausa_puno = true)."""
    cfg = Configuracion()
    cfg.gestos.pausa_puno = True
    e = Escena(cfg)
    e.quieto(0.7)
    e.quieto(1.0, PUNO)
    assert e.acciones == [TipoAccion.BLOQUEAR, TipoAccion.PAUSAR]
    assert e.est.pausado
    e.quieto(0.3)
    e.mover(160, 0, 0.3)       # pausado: sin acción
    e.quieto(0.3)
    assert e.acciones == [TipoAccion.BLOQUEAR, TipoAccion.PAUSAR]
    e.quieto(1.2)              # mano abierta quieta => reanuda
    assert e.acciones == [TipoAccion.BLOQUEAR, TipoAccion.PAUSAR, TipoAccion.REANUDAR]
    assert not e.est.pausado
    e.quieto(0.4)
    e.mover(-160, 0, 0.3)
    e.quieto(1.0)
    assert e.acciones[-1] == TipoAccion.WORKSPACE_SIGUIENTE


def test_pulgar_arriba_confirma_una_vez():
    e = Escena()
    e.quieto(2.0, PULGAR, pulgar_arriba=True)
    assert e.acciones == [TipoAccion.CONFIRMAR]


def test_gesto_deshabilitado():
    cfg = Configuracion()
    cfg.gestos.workspaces = False
    e = Escena(cfg)
    e.quieto(0.7)
    e.mover(160, 0, 0.3)
    e.quieto(1.0)
    assert e.acciones == []


def test_perdida_breve_se_tolera_y_larga_reinicia():
    e = Escena()
    e.quieto(0.7)
    for _ in range(4):         # ~130 ms sin mano
        e.frame(visible=False)
    assert e.est.fase == "SEGUIMIENTO PERDIDO"
    e.quieto(0.1)
    assert e.est.armado
    for _ in range(15):        # 500 ms sin mano
        e.frame(visible=False)
    assert e.est.fase == "SIN MANO"
    e.frame()
    assert not e.est.armado


def test_mano_preferida():
    cfg = Configuracion()
    cfg.deteccion.mano_preferida = "izquierda"
    e = Escena(cfg)
    e.quieto(0.7)              # solo hay mano derecha
    assert e.est.fase == "SIN MANO"
