"""Consumo: métricas reales del proceso, memoria sin crecimiento, diezmado de
la cámara en reposo y vista al tamaño del widget. SIMULADO (sin cámara real;
la medición con la cámara está en tools/medir_consumo.py)."""

import math
import os
import threading
import time
import tracemalloc

import numpy as np
import pytest

from sinteticos import ABIERTA, INDICE, mano_en
from src.camara import Camara
from src.configuracion import ConfigCamara, Configuracion
from src.controlador import MotorGestos
from src.dibujo import Trazo, dibujar
from src.metricas import MedidorProceso, ram_mb
from src.puntero import Pantalla


def test_metricas_reales_del_proceso():
    m = MedidorProceso(intervalo=0.2)
    assert ram_mb() > 10                       # lee /proc/self/status
    t0 = time.monotonic()
    x = 0.0
    n = 0
    muestra = None
    while muestra is None:
        x += sum(math.sqrt(i) for i in range(2000))      # algo de CPU
        n += 1
        muestra = m.registrar(2.0)
    dt = time.monotonic() - t0
    assert muestra.ram_mb > 10 and muestra.ram_pico_mb >= muestra.ram_mb
    assert muestra.cpu > 20                    # el bucle ocupaba la CPU
    assert muestra.fps == pytest.approx(n / dt, rel=0.3)
    assert muestra.ms_fotograma == pytest.approx(2.0)
    assert muestra.hilos >= 1
    assert m.registrar(1.0) is None            # hasta el siguiente intervalo no hay muestra nueva


def test_motor_y_dibujo_no_acumulan_memoria():
    """3000 fotogramas (100 s a 30 FPS) del motor + dibujo: la memoria de
    Python asignada al final no crece respecto a la del fotograma 500."""
    cfg = Configuracion()
    m = MotorGestos(cfg)
    m.puntero.pantalla = Pantalla()
    trazo = Trazo()
    img0 = np.full((480, 854, 3), 60, np.uint8)
    img = img0.copy()
    caja = (cfg.area_control.x_min, cfg.area_control.y_min, cfg.area_control.x_max, cfg.area_control.y_max)
    tracemalloc.start()
    try:
        base = None
        for i in range(3000):
            dedos = ABIERTA if (i // 300) % 2 == 0 else INDICE
            pos = (640 + 400 * math.sin(i / 40), 360 + 200 * math.cos(i / 55))
            est, _ = m.procesar(i / 30, [mano_en(pos, dedos, palma=90)] if i % 97 else [], (1280, 720))
            np.copyto(img, img0)
            dibujar(img, est, True, True, None, trazo, m.puntero.area(), escala=854 / 1280,
                    area_control=caja, etiquetas_area=m.etiquetas_area())
            if i == 500:
                base = tracemalloc.get_traced_memory()[0]
        final = tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()
    assert final - base < 256 * 1024, (base, final)          # < 256 KB en 2500 fotogramas


class CapturaFalsa:
    """Sustituye a cv2.VideoCapture: cuenta lecturas con y sin decodificar."""

    def __init__(self):
        self.leidos = 0
        self.grabs = 0

    def isOpened(self):
        return True

    def read(self):
        self.leidos += 1
        time.sleep(0.002)
        return True, np.zeros((8, 8, 3), np.uint8)

    def grab(self):
        self.grabs += 1
        time.sleep(0.002)
        return True

    def set(self, *a):
        return True

    def release(self):
        pass


@pytest.mark.parametrize("diezmado", [1, 2, 3])
def test_camara_en_reposo_solo_decodifica_lo_que_se_usa(diezmado):
    cam = Camara(ConfigCamara(espejo=False))
    falsa = CapturaFalsa()
    cam._cap = falsa
    cam.diezmado = diezmado
    cam._hilo = threading.Thread(target=cam._bucle_captura, daemon=True)
    cam._hilo.start()
    time.sleep(0.3)
    cam._parar.set()
    cam._hilo.join(1.0)
    total = falsa.leidos + falsa.grabs
    assert total > 30
    assert falsa.leidos == pytest.approx(total / diezmado, abs=2)
    assert cam._ultimo is not None             # sigue entregando el fotograma más reciente
    cam._cap = None


def _procesador(cfg=None):
    from src.procesador import Procesador
    cfg = cfg or Configuracion()
    cfg.scroll.alta_resolucion = False
    cfg.acciones.ejecutar = False
    return Procesador(cfg, lambda *a: None)


def test_vista_al_tamano_del_widget_sin_ampliar():
    p = _procesador()
    frame = np.zeros((720, 1280, 3), np.uint8)
    p.tamano_vista = (800, 600)
    vista, escala = p._vista(frame)
    assert vista.shape[1] == 800 and vista.shape[0] == 450 and escala == pytest.approx(0.625)
    p.tamano_vista = (3000, 2000)                       # nunca más que ancho_vista (854)
    assert p._vista(frame)[0].shape[1] == 854
    p.tamano_vista = (300, 200)                         # demasiado pequeño: se dibuja a 640
    assert p._vista(frame)[0].shape[1] == 640
    p.cfg.interfaz.ancho_vista = 0
    p.tamano_vista = None
    assert p._vista(frame)[0] is frame                  # sin reducir: sin copia


def test_un_solo_hilo_de_opencv():
    import cv2
    _procesador()
    assert cv2.getNumThreads() == 1
