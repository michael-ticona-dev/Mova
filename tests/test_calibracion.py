"""Calibración guiada: recorre los cinco pasos con una mano sintética y
comprueba que los valores propuestos son coherentes, seguros y se guardan.
SIMULADO: el comportamiento con TU mano real hay que validarlo físicamente."""

import math

import numpy as np

from sinteticos import ABIERTA, INDICE, mano_en
from src import configuracion
from src.calibracion import PASOS, Calibrador
from src.configuracion import Configuracion
from src.controlador import MotorGestos

DT = 1 / 30


class Sesion:
    def __init__(self, ruido=1.0):
        self.cfg = Configuracion()
        self.m = MotorGestos(self.cfg)
        self.cal = Calibrador(1920)
        self.t = 0.0
        self.p = np.array([320.0, 260.0])
        self.rng = np.random.default_rng(5)
        self.ruido = ruido

    def frame(self, dedos):
        self.t += DT
        m = mano_en(self.p + self.rng.normal(0, self.ruido, 2), dedos)
        est, acc = self.m.procesar(self.t, [m], (640, 480))
        self.cal.alimentar(self.t, est, (640, 480))
        return acc

    def quieto(self, s, dedos):
        for _ in range(int(s * 30)):
            self.frame(dedos)

    def mover(self, dx, dy, s, dedos):
        n = int(s * 30)
        ini = self.p.copy()
        for i in range(1, n + 1):
            self.p = ini + np.array([dx, dy]) * (0.5 - 0.5 * math.cos(math.pi * i / n))
            self.frame(dedos)


def recorrer(ses):
    ses.quieto(3.0, ABIERTA)                       # 1 NEUTRAL
    assert ses.cal.paso.clave == "INDICE_QUIETO"
    ses.quieto(2.6, INDICE)                        # 2 ÍNDICE QUIETO
    assert ses.cal.paso.clave == "AREA"
    for x, y in [(-120, -90), (240, 0), (0, 160), (-240, 0), (120, -70)] * 2:   # 3 ÁREA
        ses.mover(x, y, 0.6, INDICE)
    assert ses.cal.paso.clave == "DESLIZAMIENTOS"
    ses.quieto(0.5, ABIERTA)
    for dx in (-170, 170, -170, 170, -170):         # 4 DESLIZAMIENTOS
        ses.mover(dx, 0, 0.3, ABIERTA)
        ses.quieto(0.6, ABIERTA)
        if ses.cal.paso.clave != "DESLIZAMIENTOS":
            break
    assert ses.cal.paso.clave == "VERTICAL"
    for dy in (-90, 180, -180, 90) * 2:            # 5 VERTICAL
        ses.mover(0, dy, 0.6, ABIERTA)
        if ses.cal.terminado:
            break
    ses.quieto(1.0, ABIERTA)
    assert ses.cal.terminado


def test_calibracion_completa_propone_valores_seguros():
    ses = Sesion()
    recorrer(ses)
    r = ses.cal.proponer()
    for clave in ("scroll.zona_muerta", "movimiento.velocidad_reposo", "puntero.area_x_min",
                  "puntero.zona_muerta_px", "movimiento.velocidad_minima",
                  "movimiento.umbral_desplazamiento", "scroll.rango"):
        assert clave in r, clave
    assert 0.35 <= r["scroll.zona_muerta"] <= 0.9
    assert 1.5 <= r["movimiento.velocidad_minima"] <= 4.5
    assert 0.7 <= r["movimiento.umbral_desplazamiento"] <= 1.6
    assert 0.6 <= r["scroll.rango"] <= 2.5
    assert r["puntero.area_x_max"] - r["puntero.area_x_min"] >= 0.25
    # El área aprendida cubre el recorrido real del índice (~240 px de 640 en X)
    assert 0.3 <= r["puntero.area_x_max"] - r["puntero.area_x_min"] <= 0.6
    assert 1.5 <= r["puntero.zona_muerta_px"] <= 12


def test_durante_la_calibracion_el_motor_sigue_pero_el_procesador_no_actua():
    """El procesador no encola acciones mientras hay un calibrador activo."""
    from src.acciones import Accion, TipoAccion
    from src.controlador import EstadoMotor
    from src.procesador import Procesador
    cfg = Configuracion()
    cfg.scroll.alta_resolucion = False
    p = Procesador(cfg, lambda *a: None)
    p.iniciar_calibracion()
    p._despachar(0.0, EstadoMotor(), [Accion(TipoAccion.WORKSPACE_SIGUIENTE)], (640, 480))
    assert p.ejecutor._cola.empty()
    assert p.salida._activo() is False          # puntero y scroll tampoco se envían
    p.cancelar_calibracion()
    assert p.salida._activo() is True


def test_mas_temblor_da_zonas_muertas_mayores():
    def zona(ruido):
        ses = Sesion(ruido=ruido)
        ses.quieto(3.0, ABIERTA)
        ses.quieto(2.6, INDICE)
        return ses.cal.proponer()
    a, b = zona(0.5), zona(4.0)
    assert b["calibracion.ruido_palma"] > a["calibracion.ruido_palma"]
    assert b["puntero.zona_muerta_px"] > a["puntero.zona_muerta_px"]


def test_postura_equivocada_no_avanza():
    ses = Sesion()
    ses.quieto(3.0, INDICE)                        # pide mano abierta
    assert ses.cal.indice == 0
    assert "esperando" in ses.cal.texto


def test_aplicar_y_guardar(tmp_path):
    ses = Sesion()
    recorrer(ses)
    r = ses.cal.proponer()
    cfg = Configuracion()
    cambios = Calibrador.aplicar(cfg, r)
    assert cambios and cfg.calibracion.fecha
    ruta = tmp_path / "config.json"
    configuracion.guardar(cfg, ruta)
    cfg2 = configuracion.cargar(ruta)
    assert cfg2.scroll.zona_muerta == r["scroll.zona_muerta"]
    assert cfg2.puntero.area_x_min == r["puntero.area_x_min"]
    assert cfg2.calibracion.fecha == cfg.calibracion.fecha


def test_hay_cinco_pasos():
    assert [p.clave for p in PASOS] == ["NEUTRAL", "INDICE_QUIETO", "AREA", "DESLIZAMIENTOS", "VERTICAL"]
