"""Control por ejes X/Y: coordenadas normalizadas, cuadrantes, zona muerta,
direcciones de cada gesto (una por prueba) y la cadena completa
gesto -> acción -> IPC de Hyprland falso.

Todo es SIMULADO (manos sintéticas y sockets falsos): estas pruebas no
demuestran que el gesto funcione físicamente frente a la cámara."""

import json
import math

import numpy as np
import pytest

from sinteticos import IntegradorScroll, ABIERTA, DOS, mano_en
from src import ejes
from src.acciones import Ejecutor, TipoAccion
from src.configuracion import ConfigAcciones, Configuracion
from src.controlador import MotorGestos, accion_scroll
from src.dibujo import dibujar, textos_ejes
from src.gestos import Gesto
from test_hyprland import HyprFalso

DT = 1 / 30


class Escena:
    """Igual que en test_controlador, con escala configurable: `k` multiplica
    posiciones y tamaño de palma (otra resolución de cámara)."""

    def __init__(self, cfg=None, k=1.0, tamano=(640, 480), ruido=1.0, semilla=0):
        self.cfg = cfg or Configuracion()
        self.m = MotorGestos(self.cfg)
        self.k = k
        self.tamano = (int(tamano[0] * k), int(tamano[1] * k))
        self.t = 0.0
        self.p = np.array([320.0, 260.0])
        self.acciones = []
        self.scroll = IntegradorScroll()
        self.est = None
        self.ruido = ruido
        self.rng = np.random.default_rng(semilla)
        self.al_actuar = None

    def frame(self, dedos=ABIERTA, visible=True):
        self.t += DT
        manos = [mano_en((self.p + self.rng.normal(0, self.ruido, 2)) * self.k, dedos,
                         palma=70.0 * self.k)] if visible else []
        self.est, acc = self.m.procesar(self.t, manos, self.tamano)
        self.acciones += [t for t, _ in self.scroll(self.est.scroll_objetivo, DT)]
        for a in acc:
            self.acciones.append(a.tipo)
            if self.al_actuar:
                self.al_actuar(a)

    def quieto(self, s, dedos=ABIERTA):
        for _ in range(int(s * 30)):
            self.frame(dedos)

    def mover(self, dx, dy, s, dedos=ABIERTA):
        n = int(s * 30)
        ini = self.p.copy()
        for i in range(1, n + 1):
            self.p = ini + np.array([dx, dy]) * (0.5 - 0.5 * math.cos(math.pi * i / n))
            self.frame(dedos)

    def gesto(self, dx, dy, dedos=ABIERTA, retorno=True):
        """Deslizamiento y, opcionalmente, regreso lento al centro."""
        self.mover(dx, dy, 0.3, dedos)
        self.quieto(0.6, dedos)
        if retorno:
            self.mover(-dx, -dy, 0.7, dedos)
            self.quieto(0.7, dedos)


# ------------------------------------------------------------ lógica de ejes

@pytest.mark.parametrize("dx,dy,esperado", [
    (0.0, 0.0, "CENTRO"),
    (0.9, 0.4, "CENTRO"),          # dentro de la zona muerta (1.0 x 0.5)
    (-2.0, 0.1, "EJE X-"),
    (2.0, -0.1, "EJE X+"),
    (0.2, -1.0, "EJE Y-"),
    (-0.2, 1.0, "EJE Y+"),
    (1.5, -1.0, "Q1 X+ Y-"),
    (-1.5, -1.0, "Q2 X- Y-"),
    (-1.5, 1.0, "Q3 X- Y+"),
    (1.5, 1.0, "Q4 X+ Y+"),
])
def test_cuadrantes_y_zona_muerta(dx, dy, esperado):
    assert ejes.cuadrante(dx, dy, 1.0, 0.5) == esperado


def test_ruido_alrededor_del_eje_x_no_alterna_cuadrantes():
    rng = np.random.default_rng(3)
    lecturas = {ejes.cuadrante(-2.0, rng.normal(0, 0.1), 1.0, 0.5) for _ in range(200)}
    assert lecturas == {"EJE X-"}


@pytest.mark.parametrize("tamano", [(640, 480), (1280, 720), (1920, 1080), (320, 240)])
def test_normalizacion_independiente_de_la_resolucion(tamano):
    w, h = tamano
    assert ejes.normalizar(np.array([w / 2, h / 2]), tamano) == (0.0, 0.0)
    assert ejes.normalizar(np.array([0.0, 0.0]), tamano) == (-1.0, -1.0)
    x, y = ejes.normalizar(np.array([0.75 * w, 0.25 * h]), tamano)
    assert x == pytest.approx(0.5) and y == pytest.approx(-0.5)


def test_desplazamiento_en_palmas_no_depende_de_la_escala():
    a = ejes.leer(np.array([200.0, 300.0]), np.array([340.0, 300.0]), 70.0, 1.0, 0.5)
    b = ejes.leer(np.array([600.0, 900.0]), np.array([1020.0, 900.0]), 210.0, 1.0, 0.5)
    assert a.dx == pytest.approx(b.dx) == pytest.approx(-2.0)
    assert a.cuadrante == b.cuadrante == "EJE X-"


def test_mapa_de_scroll():
    assert accion_scroll("arriba") == TipoAccion.SCROLL_ABAJO
    assert accion_scroll("abajo") == TipoAccion.SCROLL_ARRIBA
    assert accion_scroll("arriba", invertir=True) == TipoAccion.SCROLL_ARRIBA


# ------------------------------------------- estado expuesto por el motor

def test_motor_expone_posicion_cuadrante_y_direccion():
    e = Escena()
    e.quieto(0.7)
    assert e.est.ejes is not None and e.est.ejes.cuadrante == "CENTRO"
    assert e.est.ejes.x_norm == pytest.approx(0.0, abs=0.02)
    assert e.est.seguimiento.startswith("ESTABLE")
    e.mover(-160, 0, 0.3)
    assert e.est.ejes.cuadrante == "EJE X-"
    assert e.est.ejes.dx < -1.0
    e2 = Escena()
    e2.quieto(0.7)
    n = int(0.3 * 30)
    ini = e2.p.copy()
    for i in range(1, n):      # a mitad del movimiento la velocidad es máxima
        e2.p = ini + np.array([-160.0, 0]) * (i / n)
        e2.frame()
    assert e2.est.movimiento == "IZQUIERDA (X-)"


def test_seguimiento_perdido_y_sin_mano():
    e = Escena()
    e.quieto(0.7)
    e.frame(visible=False)
    assert e.est.seguimiento.startswith("PERDIDO")
    for _ in range(20):
        e.frame(visible=False)
    assert e.est.seguimiento == "SIN MANO"


# ------------------------------------- direcciones con otras resoluciones

@pytest.mark.parametrize("k", [0.5, 1.0, 2.0, 3.0])
@pytest.mark.parametrize("dedos,dx,dy,esperado", [
    (ABIERTA, -160, 0, TipoAccion.WORKSPACE_SIGUIENTE),
    (ABIERTA, 160, 0, TipoAccion.WORKSPACE_ANTERIOR),
    (DOS, -160, 0, TipoAccion.PESTANA_SIGUIENTE),
    (DOS, 160, 0, TipoAccion.PESTANA_ANTERIOR),
    (ABIERTA, 0, -90, TipoAccion.SCROLL_ABAJO),
    (ABIERTA, 0, 90, TipoAccion.SCROLL_ARRIBA),
])
def test_cada_direccion_con_varias_resoluciones(k, dedos, dx, dy, esperado):
    e = Escena(k=k)
    e.quieto(0.7, dedos)
    e.mover(dx, dy, 0.35, dedos)
    e.quieto(0.6, dedos)
    assert e.acciones and set(e.acciones) == {esperado}


# ------------------------------------------------- separación de gestos

def test_dos_dedos_en_vertical_no_hace_nada():
    for dy in (-110, 110):
        e = Escena()
        e.quieto(0.7, DOS)
        e.mover(0, dy, 0.3, DOS)
        e.quieto(1.0, DOS)
        assert e.acciones == []


def test_deslizamiento_horizontal_de_mano_abierta_no_hace_scroll():
    for dx in (-160, 160):
        e = Escena()
        e.quieto(0.7)
        e.mover(dx, -25, 0.3)
        e.quieto(1.0)
        assert len(e.acciones) == 1
        assert e.acciones[0] in (TipoAccion.WORKSPACE_SIGUIENTE, TipoAccion.WORKSPACE_ANTERIOR)


@pytest.mark.parametrize("dx,dy", [(-160, 0), (160, 0), (0, -100), (0, 100)])
def test_mano_incierta_no_ejecuta_en_ninguna_direccion(dx, dy):
    e = Escena()
    e.quieto(0.7)
    orig = e.m.procesar

    def tapada(t, manos, tamano=None):
        for m in manos:
            m.dentro = 0.5          # mano cortada por el borde => INCIERTA
        return orig(t, manos, tamano)
    e.m.procesar = tapada
    e.quieto(0.5)
    e.mover(dx, dy, 0.3)
    e.quieto(0.8)
    assert e.est.gesto == Gesto.INCIERTO
    assert e.acciones == []


@pytest.mark.parametrize("dedos", [ABIERTA, DOS])
def test_vibraciones_no_activan_acciones(dedos):
    e = Escena(ruido=4.0, semilla=7)   # temblor de ±4 px (~0.06 palmas)
    e.quieto(4.0, dedos)
    assert e.acciones == []
    assert e.est.ejes.cuadrante == "CENTRO"


# ------------------------------- cadena completa contra un Hyprland falso

class HyprConEstado(HyprFalso):
    """Además de registrar, aplica los cambios de workspace."""

    def _responder(self, cmd):
        r = super()._responder(cmd)
        if cmd.startswith("dispatch hl.dsp.focus({ workspace = "):
            self.ws_activo = int(cmd.split("=")[1].split("}")[0])
        return r


@pytest.fixture
def hypr(tmp_path):
    h = HyprConEstado(tmp_path / ".socket.sock", activa="kitty", ws=(1, 2, 3))
    yield h
    h.cerrar()


class YdotoolNulo:
    disponible = False


def _ejecutor(hypr):
    from src.hyprland import HyprlandIPC
    return Ejecutor(ConfigAcciones(), ipc=HyprlandIPC(hypr.ruta), ydotool=YdotoolNulo())


def test_secuencia_de_workspaces_1_2_3_2_1(hypr):
    ej = _ejecutor(hypr)
    e = Escena()
    visitados = [hypr.ws_activo]

    def actuar(a):
        r = ej.ejecutar(a)
        assert r.estado == "EJECUTADO", r
        visitados.append(hypr.ws_activo)
    e.al_actuar = actuar
    e.quieto(0.7)
    e.gesto(-160, 0)      # izquierda -> 2
    e.gesto(-160, 0)      # izquierda -> 3
    e.gesto(160, 0)       # derecha   -> 2
    e.gesto(160, 0)       # derecha   -> 1
    assert visitados == [1, 2, 3, 2, 1]
    assert e.acciones == [TipoAccion.WORKSPACE_SIGUIENTE, TipoAccion.WORKSPACE_SIGUIENTE,
                          TipoAccion.WORKSPACE_ANTERIOR, TipoAccion.WORKSPACE_ANTERIOR]


def test_pestanas_firefox_atajos_reales(hypr):
    hypr.activa = "firefox"
    ej = _ejecutor(hypr)
    e = Escena()
    resultados = []
    e.al_actuar = lambda a: resultados.append(ej.ejecutar(a))
    e.quieto(0.7, DOS)
    e.gesto(-160, 0, DOS)     # izquierda -> Ctrl+Tab
    e.gesto(160, 0, DOS)      # derecha   -> Ctrl+Shift+Tab
    atajos = [c for c in hypr.comandos if "send_shortcut" in c]
    assert [r.estado for r in resultados] == ["EJECUTADO", "EJECUTADO"]
    assert 'mods = "CTRL", key = "Tab"' in atajos[0]
    assert 'mods = "CTRL SHIFT", key = "Tab"' in atajos[1]
    assert all('window = "address:0x55aa01"' in a for a in atajos)


def test_pestanas_rechazadas_si_firefox_no_esta_enfocado(hypr):
    hypr.activa = "kitty"
    ej = _ejecutor(hypr)
    e = Escena()
    resultados = []
    e.al_actuar = lambda a: resultados.append(ej.ejecutar(a))
    e.quieto(0.7, DOS)
    e.gesto(-160, 0, DOS)
    assert [r.estado for r in resultados] == ["RECHAZADO"]
    assert not any("send_shortcut" in c for c in hypr.comandos)


# ------------------------------------------------------------------ dibujo

@pytest.mark.parametrize("tamano", [(640, 480), (1280, 720), (320, 240)])
def test_dibujo_de_ejes_y_cuadrantes(tamano):
    from src.procesador import InfoCuadro
    w, h = tamano
    k = w / 640
    e = Escena(k=k, tamano=(640, 480))
    e.quieto(0.7)
    e.mover(-120, -60, 0.3)
    img = np.zeros((h, w, 3), np.uint8)
    info = InfoCuadro("ACTIVA", "", 30.0, True, 22.0, fps_camara=30.0, inferencia_ms=18.0)
    dibujar(img, e.est, True, True, info)
    assert img.any()
    ox, oy = (int(round(v)) for v in e.est.ejes.origen)
    # Ejes dibujados a través de toda la imagen por el punto neutral
    assert img[oy, 2:w - 2].any(axis=1).mean() > 0.8
    assert img[2:h - 2, ox].any(axis=1).mean() > 0.8
    pos, desp, cuad = textos_ejes(e.est)
    assert pos.startswith("X ") and "palmas" in desp and cuad != "-"


def test_dibujo_sin_mano_muestra_ejes_en_el_centro():
    from src.controlador import EstadoMotor
    img = np.zeros((480, 640, 3), np.uint8)
    dibujar(img, EstadoMotor(), True, True, None)
    assert img[240, 10:630].any(axis=1).mean() > 0.8
    assert img[10:470, 320].any(axis=1).mean() > 0.8
