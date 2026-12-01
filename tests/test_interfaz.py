"""Interfaz en modo offscreen (sin pantalla ni cámara): ESC cierra la ventana
y detiene el procesador (que es quien libera la cámara), y las filas de
diagnóstico se rellenan con el estado del motor."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from sinteticos import mano_en  # noqa: E402
from src import interfaz  # noqa: E402
from src.configuracion import Configuracion  # noqa: E402
from src.controlador import MotorGestos  # noqa: E402
from src.procesador import InfoCuadro  # noqa: E402


class ProcesadorFalso:
    def __init__(self, cfg, al_fotograma, al_resultado=None):
        self.iniciado = False
        self.detenido = 0
        self.reconocimiento_activo = True
        self.camara_encendida = True

    def iniciar(self):
        self.iniciado = True

    calibrador = None
    al_calibrar = None

    def cambiar_mano(self):
        pass

    def iniciar_calibracion(self):
        self.calibrador = object()

    def cancelar_calibracion(self):
        self.calibrador = None

    def detener(self, timeout=5.0):
        self.detenido += 1


@pytest.fixture
def ventana(monkeypatch, tmp_path):
    monkeypatch.setattr(interfaz, "Procesador", ProcesadorFalso)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    v = interfaz.VentanaPrincipal(Configuracion(), tmp_path / "config.json")
    v.show()
    app.processEvents()
    yield v, app
    v.close()


def test_esc_cierra_y_detiene_el_procesador(ventana):
    v, app = ventana
    assert v.procesador.iniciado and v.isVisible()
    v.activateWindow()
    QTest.keyClick(v, Qt.Key_Escape)
    app.processEvents()
    assert not v.isVisible()
    assert v.procesador.detenido == 1


def test_filas_de_diagnostico(ventana):
    v, app = ventana
    m = MotorGestos(Configuracion())
    t = 0.0
    for i in range(25):
        t += 1 / 30
        est, _ = m.procesar(t, [mano_en((320.0, 260.0))], (640, 480))
    for i in range(1, 6):
        t += 1 / 30
        est, _ = m.procesar(t, [mano_en((320.0 - 30 * i, 260.0))], (640, 480))
    info = InfoCuadro("ACTIVA", "", 30.0, True, 21.0, fps_camara=30.0, inferencia_ms=17.0)
    # Con «Más opciones» plegado, el diagnóstico no se actualiza (ahorra trabajo).
    v._pintar(np.zeros((480, 640, 3), np.uint8), est, info)
    assert v.valores["CLASIFICACIÓN"].text() == "—"
    v.btn_mas.setChecked(True)
    v._pintar(np.zeros((480, 640, 3), np.uint8), est, info)
    val = {k: l.text() for k, l in v.valores.items()}
    assert val["CLASIFICACIÓN"] == "ABIERTA"
    assert val["POSICIÓN X/Y"].startswith("X ")
    assert "palmas" in val["DESPLAZAMIENTO"]
    assert val["CUADRANTE"].startswith("EJE X-")
    assert val["DIRECCIÓN"] == "IZQUIERDA (X-)"
    assert val["SEGUIMIENTO"].startswith("ESTABLE")
    assert val["FPS PROCESO"].startswith("30")
    assert val["LATENCIA"].startswith("21 ms")


def test_esc_de_punta_a_punta_con_procesador_real(tmp_path):
    """Ventana y procesador REALES (MediaPipe incluido), cámara inexistente
    (/dev/video63) para no abrir la tuya: ESC termina todos los hilos."""
    import threading
    import time
    cfg = Configuracion()
    cfg.camara.indice = 63
    cfg.scroll.alta_resolucion = False
    cfg.acciones.ejecutar = False
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    antes = {t.name for t in threading.enumerate()}
    v = interfaz.VentanaPrincipal(cfg, tmp_path / "config.json")
    v.show()
    limite = time.monotonic() + 20
    while "salida-continua" not in {t.name for t in threading.enumerate()} and time.monotonic() < limite:
        app.processEvents()
        time.sleep(0.05)
    assert {"procesador", "salida-continua"} <= {t.name for t in threading.enumerate()}
    QTest.keyClick(v, Qt.Key_Escape)
    app.processEvents()
    assert not v.isVisible()
    restantes = {t.name for t in threading.enumerate() if t.is_alive()} - antes
    assert restantes == set(), restantes
    assert not v.procesador.camara.abierta


def test_panel_del_area_de_control(ventana):
    """Los controles cambian el área al instante (la lee el procesador en el
    siguiente fotograma) y se mantienen sincronizados entre sí."""
    from src import area_control as area
    v, app = ventana
    a = v.cfg.area_control
    _, _, w, h = area.medidas(a)
    btn = {b.text(): b for b in v.findChildren(QtWidgets.QPushButton)}
    btn["+  Agrandar"].click()
    _, _, w2, h2 = area.medidas(a)
    assert w2 > w and h2 > h and w2 / h2 == pytest.approx(w / h, rel=1e-2)
    btn["−  Reducir"].click()
    btn["−  Reducir"].click()
    assert area.medidas(a)[2] < w
    sl_cx = v._sl_area["cx"][0]
    sl_cx.setValue(35)
    assert area.medidas(a)[0] == pytest.approx(0.35, abs=0.01)
    v._sl_area["ancho"][0].setValue(60)
    assert a.x_max - a.x_min == pytest.approx(0.60, abs=0.01)
    assert v._sl_area["cx"][0].value() == round(area.medidas(a)[0] * 100)   # centro reajustado y sincronizado
    btn["Centrar"].click()
    assert area.medidas(a)[:2] == pytest.approx((0.5, 0.5), abs=0.01)
    btn["Restaurar"].click()
    assert area.caja(a) == area.caja(type(a)())
    assert v._sl_area["ancho"][0].value() == 50
    v.combos_borde["arriba"].setCurrentIndex(v.combos_borde["arriba"].findData("ninguna"))
    assert a.arriba == "ninguna"
    v.cb_referencia.setCurrentIndex(1)
    assert a.referencia == "indice"
    v.chk_area.setChecked(False)
    assert a.activa is False


def test_metricas_en_el_panel_y_tamano_de_la_vista(ventana):
    from src.metricas import Muestra
    v, app = ventana
    m = Muestra(ram_mb=301.4, ram_pico_mb=320, cpu=57.2, hilos=40, fps=30.0, ms_fotograma=14.2)
    info = InfoCuadro("ACTIVA", "", 30.0, True, 21.0, fps_camara=30.0, inferencia_ms=11.0, metricas=m)
    from src.controlador import EstadoMotor
    v._pintar(np.zeros((360, 640, 3), np.uint8), EstadoMotor(), info)
    assert v.metricas["ram"].text() == "301 MB"
    assert v.metricas["cpu"].text() == "57 %"
    assert v.metricas["fps"].text() == "30.0"
    assert v.metricas["ms"].text() == "14.2"
    # El procesador conoce el tamaño útil del vídeo para generar la vista a esa medida.
    assert v.procesador.tamano_vista is not None and v.procesador.tamano_vista[0] > 0
