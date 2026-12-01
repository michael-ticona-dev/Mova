"""Pruebas de la máquina de estados de movimiento con trayectorias sintéticas
a 30 FPS. Palma = 70 px (mano a ~50 cm de una webcam 640x480)."""

import math

import numpy as np
import pytest

from src.configuracion import ConfigMovimiento, ConfigScroll
from src.movimiento import AnalizadorMovimiento, EstadoMov, OneEuro

FPS = 30
DT = 1 / FPS
PALMA = 70.0


class Sim:
    def __init__(self, mov=None, scr=None, x=320.0, y=260.0, semilla=0):
        self.a = AnalizadorMovimiento(mov or ConfigMovimiento(), scr or ConfigScroll())
        self.t = 0.0
        self.p = np.array([x, y])
        self.eventos = []
        self.rng = np.random.default_rng(semilla)
        self.ruido = 1.5   # px de temblor natural + ruido de landmarks

    def paso(self, h=True, v=True, saltar=False):
        self.t += DT
        if saltar:
            return
        q = self.p + self.rng.normal(0, self.ruido, 2)
        self.eventos += [(round(self.t, 3), e) for e in self.a.actualizar(self.t, q, PALMA, h, v)]

    def quieto(self, s, **kw):
        for _ in range(int(s * FPS)):
            self.paso(**kw)

    def mover(self, dx, dy, s, perdidos=(), **kw):
        """Movimiento con perfil de velocidad suave (seno) durante s segundos."""
        n = max(1, int(s * FPS))
        ini = self.p.copy()
        for i in range(1, n + 1):
            f = 0.5 - 0.5 * math.cos(math.pi * i / n)
            self.p = ini + np.array([dx, dy]) * f
            self.paso(saltar=i in perdidos, **kw)

    def tipos(self, tipo=None):
        return [(e.tipo, e.direccion) for _, e in self.eventos if tipo is None or e.tipo == tipo]


def nueva(**kw):
    s = Sim(**kw)
    s.quieto(0.6)     # alcanza NEUTRAL
    assert s.a.estado == EstadoMov.NEUTRAL
    return s


def test_un_deslizamiento_produce_un_solo_evento():
    s = nueva()
    s.mover(160, 10, 0.3)
    s.quieto(1.5)
    assert s.tipos("deslizamiento") == [("deslizamiento", "derecha")]


def test_izquierda():
    s = nueva()
    s.mover(-160, 0, 0.3)
    s.quieto(1.0)
    assert s.tipos("deslizamiento") == [("deslizamiento", "izquierda")]


def test_regreso_de_la_mano_no_dispara_en_sentido_contrario():
    s = nueva()
    s.mover(160, 0, 0.3)
    s.mover(-160, 0, 0.3)      # vuelve enseguida (sin pausa)
    s.quieto(1.0)
    assert s.tipos("deslizamiento") == [("deslizamiento", "derecha")]


def test_regreso_rapido_tras_pausa_corta_tampoco_dispara():
    s = nueva()
    s.mover(160, 0, 0.3)
    s.quieto(0.3)              # pausa breve dentro del cooldown
    s.mover(-160, 0, 0.3)
    s.quieto(1.0)
    assert s.tipos("deslizamiento") == [("deslizamiento", "derecha")]


def test_dos_deslizamientos_con_retorno_a_neutral():
    s = nueva()
    for _ in range(2):
        s.mover(160, 0, 0.3)
        s.quieto(0.2)
        s.mover(-160, 0, 0.6)   # retorno lento
        s.quieto(0.7)
    assert s.tipos("deslizamiento") == [("deslizamiento", "derecha")] * 2


def test_temblor_no_genera_eventos():
    s = nueva()
    s.ruido = 4.0
    s.quieto(5.0)
    assert s.eventos == []


def test_deriva_lenta_no_es_gesto():
    s = nueva()
    s.mover(250, 0, 4.0)       # 3.5 palmas en 4 s
    s.quieto(0.5)
    assert s.tipos("deslizamiento") == []


def test_movimiento_corto_bajo_umbral_no_dispara():
    s = nueva()
    s.mover(45, 0, 0.15)       # 0.65 palmas
    s.quieto(1.0)
    assert s.tipos("deslizamiento") == []


def test_movimiento_diagonal_ambiguo_no_dispara():
    s = nueva()
    s.mover(130, 120, 0.3)
    s.quieto(1.0)
    assert s.tipos("deslizamiento") == []


def test_sensibilidad_baja_exige_mas_recorrido():
    s = nueva(mov=ConfigMovimiento(sensibilidad_horizontal=0.5))
    s.mover(110, 0, 0.3)       # ~1.6 palmas: suficiente con 1.0, no con 0.5
    s.quieto(1.0)
    assert s.tipos("deslizamiento") == []
    s2 = nueva()
    s2.mover(110, 0, 0.3)
    s2.quieto(1.0)
    assert len(s2.tipos("deslizamiento")) == 1


def test_fotogramas_perdidos_en_mitad_del_gesto():
    s = nueva()
    s.mover(160, 0, 0.3, perdidos={3, 4, 5})   # desenfoque de movimiento
    s.quieto(1.0)
    assert s.tipos("deslizamiento") == [("deslizamiento", "derecha")]


def test_eje_horizontal_deshabilitado():
    s = nueva()
    s.mover(160, 0, 0.3, h=False)
    s.quieto(1.0, h=False)
    assert s.tipos("deslizamiento") == []


# ------------------------------------------------------------------ scroll

def _vel(s):
    """Velocidad objetivo del joystick (clics/s, + = mano ARRIBA del centro)."""
    return s.a.velocidad_scroll


def test_joystick_arriba_continuo_y_se_detiene_al_volver():
    s = nueva()
    s.mover(0, -90, 0.4)       # ~1.3 palmas arriba
    vels = []
    for _ in range(30):
        s.paso()
        vels.append(_vel(s))
    assert all(v > 0 for v in vels), "continuo mientras se mantiene arriba"
    assert max(vels) <= ConfigScroll().velocidad
    s.mover(0, 90, 0.4)        # vuelve al centro
    s.quieto(0.5)
    assert _vel(s) == 0.0 and not s.a.scroll_activo
    assert s.tipos("deslizamiento") == []


def test_joystick_abajo():
    s = nueva()
    s.mover(0, 90, 0.4)
    s.quieto(0.5)
    assert _vel(s) < 0


def test_joystick_zona_muerta():
    s = nueva()
    s.mover(0, -25, 0.3)       # 0.36 palmas < zona muerta 0.5
    for _ in range(60):
        s.paso()
        assert _vel(s) == 0.0


def test_joystick_velocidad_proporcional_y_limitada():
    vels = []
    for dy in (-45, -70, -110, -250):
        s = nueva()
        s.mover(0, dy, 0.3)
        s.quieto(0.3)
        vels.append(_vel(s))
    assert vels[0] < vels[1] < vels[2] <= vels[3]
    assert vels[3] == pytest.approx(ConfigScroll().velocidad)    # saturada en el máximo


def test_velocidad_scroll_configurable():
    lento, rapido = nueva(scr=ConfigScroll(velocidad=4)), nueva(scr=ConfigScroll(velocidad=16))
    for s in (lento, rapido):
        s.mover(0, -120, 0.3)
        s.quieto(0.5)
    assert _vel(rapido) == pytest.approx(4 * _vel(lento))


def test_joystick_sin_saltos_con_ruido():
    """Con la mano mantenida y ruido de landmarks, la velocidad objetivo no
    oscila bruscamente entre fotogramas (la posición ya llega filtrada)."""
    s = nueva()
    s.ruido = 3.0
    s.mover(0, -100, 0.3)
    s.quieto(0.3)
    vels = []
    for _ in range(60):
        s.paso()
        vels.append(_vel(s))
    assert min(vels) > 0
    saltos = np.abs(np.diff(vels))
    assert saltos.max() < 0.08 * ConfigScroll().velocidad, saltos.max()


def test_deslizamiento_horizontal_no_provoca_scroll():
    s = nueva()
    s.mover(160, -30, 0.3)
    s.quieto(1.0)
    assert s.tipos("scroll") == []
    assert len(s.tipos("deslizamiento")) == 1


def test_scroll_en_modo_gesto_un_golpe_por_deslizamiento():
    s = nueva(scr=ConfigScroll(modo="gesto", clics_por_gesto=5))
    s.mover(0, -150, 0.3)
    s.quieto(1.0)
    ev = [e for _, e in s.eventos]
    assert len(ev) == 1 and ev[0].direccion == "arriba" and ev[0].clics == 5


def test_reanclar_exige_quietud():
    s = nueva()
    s.a.reanclar()
    s.mover(160, 0, 0.3)       # moverse justo tras reanclar: ignorado
    s.quieto(1.0)
    assert s.eventos == []


# ------------------------------------------------------------------ filtro

def test_one_euro_reduce_ruido_en_reposo():
    f = OneEuro(1.2, 0.01)
    rng = np.random.default_rng(1)
    crudo = [np.array([100.0, 100.0]) + rng.normal(0, 3, 2) for _ in range(120)]
    filtrado = [f(i / 30, c) for i, c in enumerate(crudo)]
    assert np.std([p[0] for p in filtrado[30:]]) < 0.5 * np.std([p[0] for p in crudo[30:]])


def test_one_euro_sigue_movimientos_rapidos():
    f = OneEuro(1.2, 0.01)
    for i in range(10):
        f(i / 30, np.array([0.0, 0.0]))
    out = None
    for i in range(10, 20):
        out = f(i / 30, np.array([(i - 9) * 20.0, 0.0]))
    assert out[0] > 0.8 * 200
