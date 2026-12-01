"""Salida continua del scroll y protocolo uinput. SIMULADO: sumideros falsos
y un descriptor falso (no se crea ningún dispositivo real)."""

import struct

import numpy as np
import pytest

from src import uinput
from src.configuracion import ConfigPuntero, ConfigScroll
from src.salida_continua import UMBRAL_UNIDADES, ControlContinuo

HZ = 120


class Rueda:
    def __init__(self):
        self.envios = []       # (t, unidades)
        self.t = 0.0

    def __call__(self, n):
        self.envios.append((self.t, n))


def control(scr=None, hi_res=True):
    r = Rueda()
    clics = []
    c = ControlContinuo(ConfigPuntero(), scr or ConfigScroll(),
                        rueda_hi_res=r if hi_res else None, rueda_clics=clics.append)
    return c, r, clics


def correr(c, r, s, t0=0.0):
    for i in range(int(s * HZ)):
        r.t = t0 + i / HZ
        c.tick(1 / HZ, r.t)
    return t0 + int(s * HZ) / HZ


def test_aceleracion_progresiva_hasta_la_velocidad_maxima():
    scr = ConfigScroll(velocidad=12, aceleracion=40)
    c, r, _ = control(scr)
    c.scroll_objetivo(-50.0)                  # pide más que el máximo
    vels = []
    for i in range(HZ):
        c.tick(1 / HZ, i / HZ)
        vels.append(c.vs)
    assert vels[0] > -1.0, "no arranca de golpe"
    assert all(b <= a + 1e-9 for a, b in zip(vels, vels[1:])), "acelera de forma monótona"
    assert min(vels) == pytest.approx(-12), "limitada a la velocidad máxima"
    saltos = np.abs(np.diff(vels))
    assert saltos.max() <= 40 / HZ + 1e-9


def test_desaceleracion_progresiva_al_soltar():
    scr = ConfigScroll(velocidad=12, desaceleracion=60)
    c, r, _ = control(scr)
    c.scroll_objetivo(12.0)
    t = correr(c, r, 1.0)
    c.scroll_objetivo(0.0)
    vels = []
    for i in range(HZ):
        c.tick(1 / HZ, t + i / HZ)
        vels.append(c.vs)
    assert vels[0] > 11, "no se para en seco"
    assert vels[-1] == 0.0
    assert np.abs(np.diff(vels)).max() <= 60 / HZ + 1e-9


def test_cambio_de_sentido_pasa_por_cero_sin_salto():
    c, r, _ = control(ConfigScroll(velocidad=12))
    c.scroll_objetivo(12.0)
    t = correr(c, r, 1.0)
    c.scroll_objetivo(-12.0)
    vels = []
    for i in range(2 * HZ):
        c.tick(1 / HZ, t + i / HZ)
        vels.append(c.vs)
    assert np.abs(np.diff(vels)).max() <= ConfigScroll().desaceleracion / HZ + 1e-9
    assert vels[-1] == pytest.approx(-12)


def test_scroll_continuo_en_ambas_direcciones_y_cantidad_correcta():
    for sentido in (+1, -1):
        c, r, _ = control(ConfigScroll(velocidad=10, aceleracion=1000))
        c.scroll_objetivo(10.0 * sentido)
        correr(c, r, 2.0)
        unidades = [n for _, n in r.envios]
        assert all(np.sign(n) == sentido for n in unidades)
        total = sum(unidades) / 120
        assert total == pytest.approx(20 * sentido, abs=0.5)     # 10 clics/s durante 2 s
        ts = [t for t, _ in r.envios]
        assert max(np.diff(ts)) <= 0.035, "flujo continuo, sin huecos"


def test_no_inunda_de_eventos_y_agrupa_fracciones():
    c, r, _ = control(ConfigScroll(velocidad=2, aceleracion=1000))
    c.scroll_objetivo(2.0)                    # lento: 240 unidades/s
    correr(c, r, 2.0)
    assert len(r.envios) <= 2 * HZ
    assert all(abs(n) >= UMBRAL_UNIDADES for _, n in r.envios)
    assert len(r.envios) <= 2 * 240 / UMBRAL_UNIDADES + 2


def test_detener_todo_para_en_el_acto_sin_enviar_lo_pendiente():
    c, r, _ = control()
    c.scroll_objetivo(12.0)
    t = correr(c, r, 0.5)
    n = len(r.envios)
    c.detener_todo()
    assert c.vs == 0.0
    correr(c, r, 0.5, t)
    assert len(r.envios) == n


def test_sin_alta_resolucion_usa_clics_enteros():
    c, r, clics = control(ConfigScroll(velocidad=10, aceleracion=1000), hi_res=False)
    c.scroll_objetivo(-10.0)
    correr(c, r, 1.0)
    assert clics and all(isinstance(n, int) and n < 0 for n in clics)
    assert sum(clics) == pytest.approx(-10, abs=1)


def test_modo_simulacion_no_envia_nada():
    r = Rueda()
    movs = []
    c = ControlContinuo(ConfigPuntero(), ConfigScroll(), rueda_hi_res=r,
                        mover_cursor=lambda x, y: movs.append((x, y)), activo=lambda: False)
    c.scroll_objetivo(10.0)
    c.puntero_objetivo(np.array([500.0, 500.0]))
    correr(c, r, 0.5)
    assert r.envios == [] and movs == []
    assert c.vs != 0.0                        # se calcula igualmente (diagnóstico)


def test_hilo_de_salida_arranca_y_se_detiene():
    c, r, _ = control()
    c.iniciar()
    c.scroll_objetivo(5.0)
    import time
    time.sleep(0.15)
    c.detener()
    assert c._hilo is None
    assert r.envios, "el hilo envió eventos a ~120 Hz"


# ------------------------------------------------------------ uinput (falso)

class FdFalso:
    def __init__(self, monkeypatch):
        self.escrito = []
        self.ioctls = []
        monkeypatch.setattr(uinput.os, "open", lambda *a: 99)
        monkeypatch.setattr(uinput.os, "close", lambda fd: None)
        monkeypatch.setattr(uinput.os, "write", lambda fd, b: self.escrito.append(b) or len(b))
        monkeypatch.setattr(uinput.fcntl, "ioctl", lambda fd, req, arg=0: self.ioctls.append((req, arg)))

    def eventos(self):
        ev = struct.Struct("llHHi")
        out = []
        for b in self.escrito:
            if len(b) % ev.size == 0 and len(b) < 1000:
                out += [ev.unpack_from(b, i)[2:] for i in range(0, len(b), ev.size)]
        return out


def test_uinput_anuncia_rueda_de_alta_resolucion_y_se_destruye(monkeypatch):
    fd = FdFalso(monkeypatch)
    d = uinput.DispositivoVirtual()
    d.abrir()
    assert (uinput.UI_SET_RELBIT, uinput.REL_WHEEL_HI_RES) in fd.ioctls
    assert (uinput.UI_SET_RELBIT, uinput.REL_WHEEL) in fd.ioctls
    assert (uinput.UI_DEV_CREATE, 0) in fd.ioctls
    d.cerrar()
    assert (uinput.UI_DEV_DESTROY, 0) in fd.ioctls
    assert not d.abierto


def test_uinput_fracciones_y_clic_clasico_al_completar_120(monkeypatch):
    fd = FdFalso(monkeypatch)
    d = uinput.DispositivoVirtual()
    d.abrir()
    fd.escrito.clear()
    for _ in range(5):
        d.rueda(-30)                          # 5 x 1/4 de clic hacia abajo
    ev = fd.eventos()
    hi = [v for t, c, v in ev if t == uinput.EV_REL and c == uinput.REL_WHEEL_HI_RES]
    clasico = [v for t, c, v in ev if t == uinput.EV_REL and c == uinput.REL_WHEEL]
    assert hi == [-30] * 5
    assert clasico == [-1]                    # al completar 120 unidades
    assert sum(1 for t, c, v in ev if t == uinput.EV_SYN) == 5
    with pytest.raises(ValueError):
        d.rueda(1.5)
    d.cerrar()
