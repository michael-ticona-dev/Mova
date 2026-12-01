"""Pruebas de la optimización: pulgar frente a índice, puntero fluido,
pérdidas breves, arranque (MediaPipe diferido), cámara y vista reducida.
SIMULADO: manos sintéticas; no abre la cámara ni mueve el cursor real."""

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import sinteticos as st
from sinteticos import INDICE, mano_en
from src.configuracion import ConfigPuntero, ConfigScroll, Configuracion
from src.controlador import EstadoGesto, MotorGestos
from src.deteccion import Mano
from src.gestos import AnalizadorPostura, Gesto, clasificar, medidas_pulgar
from src.puntero import Pantalla
from src.salida_continua import ControlContinuo

RAIZ = Path(__file__).resolve().parent.parent
DT = 1 / 30


# ----------------------------------------------------------------- pulgar

def forma_con_pulgar(abduccion: float, flex_ip: float = 0.0, elevacion: float = 0.0,
                     dedos=INDICE) -> np.ndarray:
    """Forma 3D (en «palmas») con los dedos largos según `dedos` y el pulgar
    girado `abduccion` grados desde el metacarpo del índice hacia fuera
    (0 = pegado y paralelo al índice, ~80 = «L»)."""
    F = st._forma((False,) + tuple(dedos[1:]))
    cmc = np.array([-0.25, -0.20, 0.0])
    eje = F[5] - F[0]
    eje = eje / np.linalg.norm(eje)
    a = math.radians(abduccion)
    giros = [np.array([eje[0] * math.cos(b) - eje[1] * math.sin(b),
                       eje[0] * math.sin(b) + eje[1] * math.cos(b), 0.0]) for b in (a, -a)]
    d = min(giros, key=lambda v: v[0])            # hacia el lado del pulgar (-x)
    d[2] = math.sin(math.radians(elevacion))
    d /= np.linalg.norm(d)
    mcp = cmc + 0.35 * d
    ip = mcp + 0.30 * d
    f = math.radians(flex_ip)
    d2 = d * math.cos(f) + np.array([0.6, 0.0, 0.8]) * math.sin(f)
    d2 /= np.linalg.norm(d2)
    F[1], F[2], F[3], F[4] = cmc, mcp, ip, ip + 0.25 * d2
    return F


def mano_de(F: np.ndarray, yaw=0.0, pitch=0.0, roll=0.0, palma=70.0, centro=(640.0, 360.0)) -> Mano:
    W = F.copy()
    W[:, 2] *= -1
    W = W @ st._rot(yaw, pitch, roll).T
    mundo = (W - W[[0, 5, 9, 13, 17]].mean(axis=0)) * 0.085
    P = W * palma
    c = P[[0, 5, 9, 13, 17], :2].mean(axis=0)
    P[:, 0] += centro[0] - c[0]
    P[:, 1] += centro[1] - c[1]
    return Mano(puntos=P, lateralidad="derecha", puntuacion=0.97, mundo=mundo)


POSES = [dict(), dict(yaw=40), dict(yaw=-60), dict(roll=35), dict(pitch=25), dict(yaw=25, roll=-20)]


@pytest.mark.parametrize("pose", POSES)
@pytest.mark.parametrize("abd,flex", [(0, 0), (0, 35), (10, 0), (20, 0), (20, 30), (28, 0), (30, 25)])
def test_indice_con_pulgar_relajado_o_algo_separado_es_indice(abd, flex, pose):
    """Regla fundamental: con solo el índice levantado se reconoce SOLO el
    índice, aunque el pulgar esté recto, pegado o ligeramente separado."""
    g, d = clasificar(*(lambda m: (m.puntos, m.mundo))(mano_de(forma_con_pulgar(abd, flex), **pose)))
    assert g == Gesto.INDICE, (abd, flex, pose, d.pulgar_fuera)
    # El pulgar puede mostrarse levantado (lo está, anatómicamente), pero no
    # es una «pistola»: el resto de dedos largos sigue siendo solo el índice.
    assert d.nombres[-1:] == ["índice"] and d.extendidos[2:] == (False, False, False)
    assert d.pulgar_fuera < 0.70
    if abd == 0:                      # pegado al índice: ni siquiera levantado
        assert d.nombres == ["índice"]


@pytest.mark.parametrize("pose", POSES)
@pytest.mark.parametrize("abd", [55, 70, 90])
def test_indice_y_pulgar_claramente_fuera_se_identifican_ambos(abd, pose):
    m = mano_de(forma_con_pulgar(abd), **pose)
    g, d = clasificar(m.puntos, m.mundo)
    assert d.nombres == ["pulgar", "índice"]
    assert g == Gesto.OTRO                     # «pistola»: no es el puntero


def test_pulgar_recto_pegado_al_indice_no_cuenta_como_extendido():
    m = mano_de(forma_con_pulgar(0))
    rect, sep, abd = medidas_pulgar(m.mundo)
    assert rect > 170                           # está recto...
    assert sep < 0.6 and abs(abd) < 10          # ...pero pegado al índice
    assert clasificar(m.puntos, m.mundo)[1].extendidos[0] is False


def test_pulgar_cruzando_la_palma_tiene_abduccion_negativa():
    F = forma_con_pulgar(0, dedos=st.ABIERTA)
    F[4] = F[2] + np.array([0.45, -0.25, 0.10])   # punta hacia el meñique, sobre la palma
    _, _, abd = medidas_pulgar(mano_de(F).mundo)
    assert abd < 0


def test_puntero_en_marcha_tolera_un_titubeo_del_pulgar():
    """Histéresis del gesto: con el puntero ya reconocido, un pulgar en la
    zona límite (40°) no lo convierte en «pistola»; desde cero sí lo sería."""
    a = AnalizadorPostura()
    for _ in range(3):
        assert a.analizar(mano_de(forma_con_pulgar(10)))[0] == Gesto.INDICE
    limite = mano_de(forma_con_pulgar(40, flex_ip=30))      # puntuación ~0.73
    assert a.analizar(limite)[0] == Gesto.INDICE
    nuevo = AnalizadorPostura()
    assert nuevo.analizar(limite)[0] == Gesto.OTRO
    # Pulgar claramente fuera: sí cambia, también con el puntero en marcha.
    assert a.analizar(mano_de(forma_con_pulgar(80)))[0] == Gesto.OTRO


def test_pulgar_arriba_y_puno_se_conservan():
    g, _ = clasificar(st.mano(st.PULGAR, pulgar_arriba=True).puntos)
    assert g == Gesto.PULGAR_ARRIBA
    m = st.mano3d(st.PUNO)
    assert clasificar(m.puntos, m.mundo)[0] == Gesto.PUNO


def test_palma_minima_escala_con_la_resolucion():
    a = AnalizadorPostura(palma_minima_px=22.0)
    m = st.mano3d(INDICE, palma=26.0, centro=(640, 360))      # 26 px de palma
    assert a.analizar(m, 480)[0] != Gesto.INCIERTO            # >22 px a 480 de alto
    a.reiniciar()
    assert a.analizar(m, 720)[0] == Gesto.INCIERTO            # <33 px a 720 de alto


# ---------------------------------------------- motor: puntero y pérdidas

def motor_puntero():
    cfg = Configuracion()
    m = MotorGestos(cfg)
    t = 0.0
    for _ in range(20):
        t += DT
        est, _ = m.procesar(t, [mano_en((640, 380), INDICE)], (1280, 720))
    assert est.estado == EstadoGesto.PUNTERO and est.puntero is not None
    return m, t, est


def test_perdida_breve_conserva_el_objetivo_del_puntero():
    m, t, est = motor_puntero()
    objetivo = est.puntero.objetivo.copy()
    est, _ = m.procesar(t + DT, [], (1280, 720))              # un fotograma sin mano
    assert est.puntero is not None
    assert np.allclose(est.puntero.objetivo, objetivo)
    est, _ = m.procesar(t + 0.4, [], (1280, 720))             # pérdida larga: se suelta
    assert est.puntero is None


def test_puntero_continua_tras_recuperar_la_mano():
    m, t, _ = motor_puntero()
    m.procesar(t + DT, [], (1280, 720))
    est, _ = m.procesar(t + 2 * DT, [mano_en((660, 380), INDICE)], (1280, 720))
    assert est.estado == EstadoGesto.PUNTERO and est.puntero is not None


# ---------------------------------------------------- salida continua

class Cursor:
    def __init__(self, x=960.0, y=540.0):
        self.pos = (x, y)

    def mover(self, x, y):
        self.pos = (x, y)

    def leer(self):
        return self.pos


def control(cursor, **kw):
    c = ControlContinuo(ConfigPuntero(**kw), ConfigScroll(), mover_cursor=cursor.mover,
                        leer_cursor=cursor.leer, leer_pantalla=lambda: Pantalla(0, 0, 1920, 1080))
    c.tick(0.0, 0.0)
    return c


def recorrido(prediccion, velocidad=1500.0, segundos=1.0):
    """Objetivo que avanza a velocidad constante (30 Hz); devuelve el error
    medio cursor-objetivo «ideal» en el último medio segundo y el cursor."""
    cur = Cursor(300, 540)
    c = control(cur, prediccion=prediccion)
    errores = []
    for i in range(int(segundos * 120)):
        t = i / 120
        if i % 4 == 0:
            c.puntero_objetivo(np.array([300 + velocidad * t, 540.0]), t)
        c.tick(1 / 120, t)
        if t > segundos / 2:
            errores.append(300 + velocidad * t - cur.pos[0])
    return float(np.mean(errores)), c, cur


def test_seguimiento_de_velocidad_reduce_el_retraso():
    sin, _, _ = recorrido(0.0)
    con, _, _ = recorrido(0.5)
    assert con < 0.75 * sin, (sin, con)


def test_sin_rebote_al_parar():
    cur = Cursor(300, 540)
    c = control(cur, prediccion=1.0)
    t = 0.0
    for i in range(60):
        t = i / 120
        if i % 4 == 0:
            c.puntero_objetivo(np.array([300 + 2000 * t, 540.0]), t)
        c.tick(1 / 120, t)
    final = 300 + 2000 * (56 / 120)
    for i in range(60, 240):                           # el objetivo se queda quieto
        t = i / 120
        if i % 4 == 0:
            c.puntero_objetivo(np.array([final, 540.0]), t)
        c.tick(1 / 120, t)
    assert abs(cur.pos[0] - final) <= 1
    # Como mucho un intervalo de fotograma de prolongación (2000 px/s * 33 ms).
    assert c.estado.puntero_velocidad == 0.0


def test_objetivo_quieto_identico_con_o_sin_prediccion():
    finales = []
    for pr in (0.0, 1.0):
        cur = Cursor(100, 100)
        c = control(cur, prediccion=pr)
        for i in range(120):
            if i % 4 == 0:
                c.puntero_objetivo(np.array([800.0, 600.0]), i / 120)
            c.tick(1 / 120, i / 120)
        finales.append(cur.pos)
    assert finales[0] == finales[1] == (800, 600)


# ------------------------------------------------------------- arranque

def test_mediapipe_se_importa_sin_matplotlib():
    pytest.importorskip("mediapipe")
    codigo = ("import sys; sys.path.insert(0, %r)\n"
              "from src.deteccion import importar_mediapipe\n"
              "mp, B, v = importar_mediapipe()\n"
              "assert v.HandLandmarker is not None\n"
              "print('matplotlib.pyplot' in sys.modules)\n") % str(RAIZ)
    r = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "False"


# --------------------------------------------------------- cámara / vista

def test_control_v4l2_en_dispositivo_inexistente():
    from src.camara import CID_FPS_DINAMICOS, escribir_control, leer_control
    assert leer_control("/dev/no-existe-video", CID_FPS_DINAMICOS) is None
    assert escribir_control("/dev/no-existe-video", CID_FPS_DINAMICOS, 0) is False


def test_dibujo_en_vista_reducida_escala_los_landmarks():
    from src import dibujo
    m, _, est = motor_puntero()
    vista = np.zeros((480, 854, 3), np.uint8)
    dibujo.dibujar(vista, est, True, True, None, dibujo.Trazo(), m.puntero.area(), escala=854 / 1280)
    punta = est.mano.puntos[8, :2] * (854 / 1280)
    x, y = int(round(punta[0])), int(round(punta[1]))
    assert vista[y - 2:y + 3, x - 2:x + 3].any()          # la punta se dibuja donde corresponde
    assert dibujo._q((1280, 720)) == (854, 480)
