"""Rendimiento (coste por fotograma) y cierre completo de hilos y recursos.
Los tiempos son de CPU en ESTE equipo con datos sintéticos; la latencia real
de la cámara y de MediaPipe se mide con tools/benchmark.py."""

import math
import threading
import time

import numpy as np
import pytest

from sinteticos import ABIERTA, INDICE, mano_en
from src.configuracion import ConfigPuntero, ConfigScroll, Configuracion
from src.controlador import MotorGestos
from src.dibujo import Trazo, dibujar
from src.puntero import Pantalla
from src.salida_continua import ControlContinuo


def p95(v):
    return float(np.percentile(v, 95))


@pytest.mark.parametrize("dedos", [ABIERTA, INDICE])
def test_coste_por_fotograma_del_motor_y_del_dibujo(dedos):
    m = MotorGestos(Configuracion())
    m.puntero.pantalla = Pantalla()
    trazo = Trazo()
    img0 = np.full((480, 640, 3), 80, np.uint8)
    t_motor, t_dib = [], []
    for i in range(300):
        t = i / 30
        pos = (320 + 100 * math.sin(i / 12), 260 + 50 * math.cos(i / 17))
        a = time.perf_counter()
        est, _ = m.procesar(t, [mano_en(pos, dedos)], (640, 480))
        b = time.perf_counter()
        img = img0.copy()
        dibujar(img, est, True, True, None, trazo, m.puntero.area())
        c = time.perf_counter()
        t_motor.append((b - a) * 1000)
        t_dib.append((c - b) * 1000)
    # Presupuesto: un fotograma dura 33 ms y MediaPipe usa ~20; lo nuestro, muy poco.
    assert p95(t_motor[30:]) < 3.0, p95(t_motor[30:])
    assert p95(t_dib[30:]) < 6.0, p95(t_dib[30:])


def test_coste_de_un_paso_de_la_salida_continua():
    c = ControlContinuo(ConfigPuntero(), ConfigScroll(), mover_cursor=lambda x, y: None,
                        leer_cursor=lambda: (0.0, 0.0), rueda_hi_res=lambda n: None)
    c.puntero_objetivo(np.array([900.0, 500.0]))
    c.scroll_objetivo(10.0)
    ts = []
    for i in range(1200):
        if i % 4 == 0:
            c.puntero_objetivo(np.array([900.0 + i, 500.0]))
        a = time.perf_counter()
        c.tick(1 / 120, i / 120)
        ts.append((time.perf_counter() - a) * 1000)
    assert p95(ts) < 0.3, p95(ts)          # 120 Hz -> < 4 % de un núcleo


def test_el_motor_no_acumula_estado():
    """Tras muchos fotogramas, las colas internas siguen acotadas."""
    m = MotorGestos(Configuracion())
    for i in range(3000):
        m.procesar(i / 30, [mano_en((320 + 80 * math.sin(i / 9), 260.0), ABIERTA)], (640, 480))
    assert len(m.analizador.hist) < 10


def test_cierre_completo_de_hilos_y_recursos():
    """Procesador REAL (MediaPipe incluido) con una cámara inexistente: se
    comprueba que detener() — lo que hace ESC — termina todos los hilos."""
    from src.procesador import Procesador
    cfg = Configuracion()
    cfg.camara.indice = 63                 # /dev/video63 no existe: nunca se abre tu cámara
    cfg.scroll.alta_resolucion = False     # no crear el dispositivo uinput en las pruebas
    cfg.acciones.ejecutar = False
    eventos = []
    p = Procesador(cfg, lambda f, est, info: eventos.append(info.camara))
    antes = {t.name for t in threading.enumerate()}
    p.iniciar()
    limite = time.monotonic() + 20
    while "ERROR" not in eventos and time.monotonic() < limite:
        time.sleep(0.05)
    assert "ERROR" in eventos, "el bucle llegó a intentar abrir la cámara"
    vivos = {t.name for t in threading.enumerate()} - antes
    assert {"procesador", "ejecutor-acciones", "salida-continua"} <= vivos
    t0 = time.monotonic()
    p.detener()
    cierre = time.monotonic() - t0
    restantes = {t.name for t in threading.enumerate() if t.is_alive()} - antes
    assert restantes == set(), restantes
    assert not p.camara.abierta and not p.rueda.abierto
    assert cierre < 2.0, cierre
