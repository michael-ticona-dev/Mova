"""Clic de pinza: índice + pulgar, juntar las puntas = un clic izquierdo.

SIMULADO: manos sintéticas (tests/sinteticos.py: forma_pinza) y un ejecutor
con un clic falso. Cubre las pruebas pedidas:
  1. puntas separadas: no hay clic;
  2. puntas juntas: un clic;
  3. mantenerlas juntas: no se repite;
  4. separarlas: se rearma;
  5. volver a juntarlas: otro clic;
  6. con los otros tres dedos extendidos: nunca hay clic;
  7. movimiento rápido mientras se hace clic: un solo clic y el puntero sigue.
Los umbrales siguen sin validar con landmarks reales: tools/probar_posturas.py
registra la distancia de la pinza con tu mano (prueba «pinza»).
"""

import time

import numpy as np
import pytest

import sinteticos as st
from src import clic as pinza
from src.acciones import Accion, Ejecutor, TipoAccion
from src.clic import DetectorClic
from src.configuracion import ConfigAcciones, ConfigClic, Configuracion, desde_dict
from src.controlador import ACCIONES_POR_ESTADO, EstadoGesto, MotorGestos
from src.gestos import AnalizadorPostura, Gesto, clasificar
from src.puntero import Pantalla

DT = 1 / 30
ABIERTA_L = 0.8      # separación (palmas) de la «L»: puntas claramente separadas
JUNTAS = 0.0
# Como en una mano real, el índice se curva al juntar las puntas.
FLEX_L = (30.0, 35.0, 15.0)
FLEX_PINZA = (50.0, 55.0, 25.0)


CURVA_DESDE = 0.6    # el índice empieza a curvarse al acercar las puntas


def flex_para(sep: float) -> tuple:
    k = min(1.0, max(0.0, 1.0 - sep / CURVA_DESDE))
    return tuple(a + (b - a) * k for a, b in zip(FLEX_L, FLEX_PINZA))
POSES = [dict(), dict(yaw=40), dict(yaw=-60), dict(pitch=25), dict(roll=35), dict(roll=-90),
         dict(yaw=25, roll=-20)]


# ------------------------------------------------------------ detector puro

class Secuencia:
    def __init__(self, **cfg):
        self.d = DetectorClic(ConfigClic(**cfg))
        self.t = 0.0
        self.clics = 0

    def __call__(self, distancia, n=1, valida=True, pulgar=True):
        for _ in range(n):
            self.t += DT
            lec = self.d.actualizar(self.t, distancia, valida, pulgar)
            self.clics += lec.clic
        return lec


def test_secuencia_completa_un_clic_por_union():
    s = Secuencia()
    assert s(0.9, 5).estado == pinza.READY and s.clics == 0          # 1. separadas: nada
    s(0.1, 3)
    assert s.clics == 1                                               # 2. juntas: un clic
    assert s(0.1, 60).estado == pinza.PINCH_HELD and s.clics == 1        # 3. mantenidas 2 s: sin repetir
    assert s(0.9, 1).estado == pinza.RELEASED                         # 4. separadas: rearmando...
    assert s(0.9, 4).estado == pinza.READY                            #    ...y rearmado
    assert s(0.1, 1).estado == pinza.PINCH_DETECTED and s.clics == 2 or s(0.1, 1).clic
    s(0.1, 3)
    assert s.clics == 2                                               # 5. nueva unión: otro clic


def test_estados_en_orden():
    s = Secuencia()
    vistos = []
    for d, n in ((0.9, 3), (0.1, 6), (0.9, 5), (0.1, 6), (0.9, 5)):
        for _ in range(n):
            e = s(d).estado
            if not vistos or vistos[-1] != e:
                vistos.append(e)
    ciclo = [pinza.PINCH_DETECTED, pinza.PINCH_HELD, pinza.RELEASED, pinza.READY]
    assert vistos == [pinza.READY] + ciclo + ciclo and s.clics == 2


@pytest.mark.parametrize("uniones", [1, 2, 3, 5])
def test_cada_union_un_clic(uniones):
    s = Secuencia()
    s(0.9, 5)
    for _ in range(uniones):
        s(0.1, 6)
        s(0.9, 6)
    assert s.clics == uniones


def test_recoger_el_pulgar_desarma():
    s = Secuencia()
    s(0.9, 3)
    assert s(0.9, 1, pulgar=False).estado == pinza.ESPERANDO
    s(0.1, 5)
    assert s.clics == 0


def test_confirmacion_temporal_un_fotograma_junto_no_basta():
    s = Secuencia(confirmacion_ms=50)
    s(0.9, 3)
    s(0.1, 1)
    s(0.9, 1)
    assert s.clics == 0
    s(0.1, 3)
    assert s.clics == 1


def test_histeresis_el_ruido_en_el_limite_no_produce_clics():
    """Oscilar alrededor del umbral de cierre sin pasar el de apertura: tras
    el primer clic, nunca otro."""
    s = Secuencia()
    s(0.9, 3)
    c = ConfigClic()
    rng = np.random.default_rng(1)
    for _ in range(90):
        s(float(rng.uniform(c.umbral_cierre - 0.08, c.umbral_apertura - 0.01)))
    assert s.clics == 1


def test_la_franja_intermedia_no_rearma():
    s = Secuencia()
    s(0.9, 3)
    s(0.1, 3)
    c = ConfigClic()
    s((c.umbral_cierre + c.umbral_apertura) / 2, 10)    # «a medio separar»
    s(0.1, 3)
    assert s.clics == 1


def test_liberacion_exige_separar_un_tiempo():
    s = Secuencia(liberacion_ms=100)
    s(0.9, 3)
    s(0.1, 3)
    s(0.9, 1)                         # un solo fotograma separado (ruido)
    s(0.1, 3)
    assert s.clics == 1


def test_cooldown_entre_clics():
    s = Secuencia(cooldown_ms=500, liberacion_ms=0)
    s(0.9, 1)
    s(0.1, 2)
    s(0.9, 1)
    s(0.1, 4)                         # dentro del cooldown: aún no
    assert s.clics == 1
    s(0.1, 15)                        # sigue junto: al cumplirse el cooldown, el clic llega
    assert s.clics == 2


def test_llegar_ya_con_las_puntas_juntas_no_hace_clic():
    s = Secuencia()
    s(0.1, 30)
    assert s.clics == 0


def test_hay_que_armar_con_el_pulgar_levantado():
    """Índice con el pulgar recogido (puntas lejos, pulgar doblado): no arma."""
    s = Secuencia()
    s(0.9, 5, pulgar=False)
    s(0.1, 5)
    assert s.clics == 0


def test_postura_dudosa_cancela_la_confirmacion_sin_rearmar():
    s = Secuencia(confirmacion_ms=60)
    s(0.9, 3)
    s(0.1, 1)
    s(0.1, 1, valida=False)           # la postura deja de ser la del puntero
    s(0.1, 1)
    assert s.clics == 0               # la confirmación empezó de nuevo
    s(0.1, 2)
    assert s.clics == 1
    s(0.1, 5, valida=False)
    s(0.1, 5)
    assert s.clics == 1               # un parpadeo no produce un segundo clic


# ------------------------------------------------------------ clasificación

@pytest.mark.parametrize("lado", ["derecha", "izquierda"])
@pytest.mark.parametrize("pose", POSES)
@pytest.mark.parametrize("sep", [0.0, 0.1, 0.3, 0.8])
def test_pinza_abierta_o_cerrada_es_el_puntero(sep, pose, lado):
    m = st.mano_pinza(sep, lado=lado, **pose)
    g, d = clasificar(m.puntos, m.mundo)
    assert g == Gesto.INDICE, (sep, pose, lado, d.puntuacion, d.pinza)


@pytest.mark.parametrize("palma", [30.0, 70.0, 160.0])
@pytest.mark.parametrize("mundo", [True, False])
def test_distancia_normalizada_cerca_o_lejos_de_la_camara(palma, mundo):
    """La misma pinza a distintas distancias de la cámara (tamaño de la mano en
    la imagen): la distancia entre puntas, en palmas, no cambia."""
    c = ConfigClic()
    for sep, juntas in ((JUNTAS, True), (ABIERTA_L, False)):
        m = st.mano_pinza(sep, palma=palma)
        _, d = clasificar(m.puntos, m.mundo if mundo else None)
        assert (d.pinza <= c.umbral_cierre) == juntas, (palma, mundo, sep, d.pinza)
        assert (d.pinza >= c.umbral_apertura) != juntas


@pytest.mark.parametrize("pose", POSES)
def test_indice_curvado_al_pellizcar_no_es_puno_ni_incierto(pose):
    """Al pellizcar con fuerza el índice se curva y por sí solo se leería
    dudoso: con las puntas juntas y lejos de la palma sigue siendo el puntero."""
    m = st.mano_pinza(0.0, flex_indice=(50, 55, 25), **pose)
    g, d = clasificar(m.puntos, m.mundo)
    assert g == Gesto.INDICE, (pose, d.puntuacion, d.pinza, d.alcance_indice)


@pytest.mark.parametrize("dedos", [st.ABIERTA, (True, True, True, False, False), (True, True, True, True, False),
                                   (True, True, False, False, True)])
@pytest.mark.parametrize("pose", POSES[:4])
def test_pinza_con_otros_dedos_extendidos_no_es_el_puntero(dedos, pose):
    for sep in (JUNTAS, ABIERTA_L):
        m = st.mano_pinza(sep, dedos=dedos, **pose)
        g, d = clasificar(m.puntos, m.mundo)
        assert g != Gesto.INDICE, (dedos, pose, sep, d.puntuacion)


@pytest.mark.parametrize("flex", [st.A_MEDIAS, st.DOBLADO])
def test_puno_flojo_con_el_pulgar_cerca_no_es_pinza(flex):
    m = st.mano3d(st.PUNO, flex_dob=flex)
    g, _ = clasificar(m.puntos, m.mundo)
    assert g in (Gesto.PUNO, Gesto.INCIERTO, Gesto.OTRO)


# ------------------------------------------------------- motor de gestos

class Escena:
    def __init__(self, cfg=None):
        self.cfg = cfg or Configuracion()
        self.m = MotorGestos(self.cfg)
        self.m.puntero.pantalla = Pantalla(0, 0, 1920, 1080)
        self.t = 0.0
        self.p = np.array([640.0, 360.0])
        self.rng = np.random.default_rng(0)
        self.hist = []

    def frame(self, sep=ABIERTA_L, dedos=st.INDICE, ruido=0.0004, ruido_img=0.0):
        self.t += DT
        m = st.mano_pinza(sep, dedos=dedos, centro=tuple(self.p), flex_indice=flex_para(sep),
                          ruido_mundo=ruido, ruido_img=ruido_img, rng=self.rng)
        est, acc = self.m.procesar(self.t, [m], (1280, 720))
        self.hist.append((est, acc))
        return est

    def frames(self, n, **kw):
        for _ in range(n):
            self.frame(**kw)
        return self.hist[-1][0]

    def clics(self, desde=0):
        return sum(a.tipo == TipoAccion.CLIC_IZQUIERDO for _, acc in self.hist[desde:] for a in acc)

    def activar(self):
        est = self.frames(12)                    # quieta 0,4 s en «L»
        assert est.estado == EstadoGesto.PUNTERO and est.puntero is not None
        if self.cfg.gestos.clic_pinza:
            assert est.clic is not None and est.clic.estado == pinza.READY
        else:
            assert est.clic is None
        return est


def test_motor_secuencia_de_clics():
    e = Escena()
    e.activar()
    assert e.clics() == 0                                  # 1
    e.frames(4, sep=JUNTAS)
    assert e.clics() == 1                                  # 2
    e.frames(45, sep=JUNTAS)
    assert e.clics() == 1                                  # 3: 1,5 s juntas, sin repetir
    est = e.frames(6, sep=ABIERTA_L)
    assert est.clic.estado == pinza.READY                  # 4
    e.frames(4, sep=JUNTAS)
    assert e.clics() == 2                                  # 5
    assert all(est.estado == EstadoGesto.PUNTERO and est.puntero is not None for est, _ in e.hist[12:])


def test_indice_solo_mueve_el_mouse():
    """1. Índice levantado (pulgar recogido): mueve el puntero, sin clic."""
    from test_puntero import Escena as EscenaIndice
    e = EscenaIndice()
    e.quieto(0.4)
    x0 = e.hist[-1][0].puntero.objetivo[0]
    e.mover(120, 0, 0.5)
    assert e.hist[-1][0].puntero.objetivo[0] - x0 > 200
    assert not any(a.tipo == TipoAccion.CLIC_IZQUIERDO for _, acc in e.hist for a in acc)


def test_l_separada_mueve_el_mouse_sin_clic():
    """2. Índice y pulgar separados: el puntero se mueve, nunca hay clic."""
    e = Escena()
    e.activar()
    x0 = e.hist[-1][0].puntero.objetivo[0]
    for _ in range(20):
        e.p = e.p + np.array([8.0, 2.0])
        e.frame()
    assert e.hist[-1][0].puntero.objetivo[0] - x0 > 200
    assert e.clics() == 0


@pytest.mark.parametrize("uniones", [1, 2, 3])
def test_motor_cada_union_un_clic(uniones):
    """3-5. Primera, segunda y tercera unión: un clic cada una."""
    e = Escena()
    e.activar()
    for i in range(uniones):
        for sep in np.linspace(ABIERTA_L, 0.0, 6):
            e.frame(sep=float(sep))
        e.frames(4, sep=JUNTAS)
        assert e.clics() == i + 1
        for sep in np.linspace(0.0, ABIERTA_L, 6):
            e.frame(sep=float(sep))
    assert e.clics() == uniones


def test_mantener_varios_segundos_un_solo_clic():
    """6. Puntas juntas 4 s (con el ruido de los landmarks): un clic."""
    e = Escena()
    e.activar()
    e.frames(120, sep=JUNTAS, ruido=0.0012)
    assert e.clics() == 1
    assert e.hist[-1][0].clic.estado == pinza.PINCH_HELD
    e.frames(6)                                            # 7. separar: rearma
    assert e.hist[-1][0].clic.estado == pinza.READY
    e.frames(4, sep=JUNTAS)
    assert e.clics() == 2


def test_el_clic_no_cambia_las_coordenadas_del_cursor():
    """Con la mano quieta, curvar el índice para juntar las puntas (y volver a
    separarlas) no mueve el cursor. Sin el anclaje se desplazaba ~80 px."""
    e = Escena()
    e.activar()
    o0 = e.hist[-1][0].puntero.objetivo.copy()
    for _ in range(3):
        for sep in list(np.linspace(ABIERTA_L, 0.0, 8)) + [0.0] * 10 + list(np.linspace(0.0, ABIERTA_L, 8)):
            e.frame(sep=float(sep))
            d = np.linalg.norm(e.hist[-1][0].puntero.objetivo - o0)
            assert d <= e.cfg.puntero.zona_muerta_px + 1, (sep, d)
    assert e.clics() == 3


def test_con_las_puntas_juntas_el_cursor_sigue_a_la_mano():
    """El anclaje no congela: mover la mano con la pinza cerrada mueve el cursor."""
    e = Escena()
    e.activar()
    e.frames(5, sep=JUNTAS)
    x0 = e.hist[-1][0].puntero.objetivo[0]
    for _ in range(15):
        e.p = e.p + np.array([10.0, 0.0])
        e.frame(sep=JUNTAS)
    assert e.hist[-1][0].puntero.objetivo[0] - x0 > 250
    assert e.clics() == 1


def test_sin_deriva_tras_muchos_clics():
    """Diez clics seguidos con la mano quieta: el cursor termina donde empezó
    (el anclaje no acumula desfase de un clic a otro)."""
    e = Escena()
    e.activar()
    o0 = e.hist[-1][0].puntero.objetivo.copy()
    for _ in range(10):
        for sep in list(np.linspace(ABIERTA_L, 0.0, 6)) + [0.0] * 4 + list(np.linspace(0.0, ABIERTA_L, 6)):
            e.frame(sep=float(sep))
    e.frames(10)
    assert e.clics() == 10
    assert np.linalg.norm(e.hist[-1][0].puntero.objetivo - o0) <= e.cfg.puntero.zona_muerta_px + 1
    assert e.m.puntero.anclaje == 0.0


def test_anclaje_gradual_sin_saltos():
    """El paso de punta a nudillo es continuo: entre fotogramas consecutivos
    el objetivo nunca da un salto, ni al cerrar ni al abrir."""
    e = Escena()
    e.activar()
    prev = e.hist[-1][0].puntero.objetivo.copy()
    for sep in list(np.linspace(1.2, 0.0, 30)) + list(np.linspace(0.0, 1.2, 30)):
        e.frame(sep=float(sep))
        o = e.hist[-1][0].puntero.objetivo
        assert np.linalg.norm(o - prev) <= e.cfg.puntero.zona_muerta_px + 1, sep
        prev = o.copy()
def test_cierre_gradual_como_una_mano_real():
    e = Escena()
    e.activar()
    for sep in np.linspace(ABIERTA_L, 0.0, 8):            # las puntas se acercan en ~0,25 s
        e.frame(sep=float(sep))
    e.frames(4, sep=JUNTAS)
    for sep in np.linspace(0.0, ABIERTA_L, 8):
        e.frame(sep=float(sep))
    assert e.clics() == 1


def test_movimiento_rapido_mientras_se_hace_clic():
    e = Escena()
    e.activar()
    n0 = len(e.hist)
    c0 = e.p.copy()
    for i in range(30):          # vaivén de ±180 px a 2 Hz: hasta ~2300 px/s (~30 palmas/s)
        e.p = c0 + np.array([180.0 * np.sin(2 * np.pi * 2 * (i + 1) * DT), 40.0 * np.sin(2 * np.pi * 3 * (i + 1) * DT)])
        e.frame(sep=JUNTAS if 8 <= i < 22 else ABIERTA_L, ruido=0.0015)
    assert e.clics(n0) == 1
    assert all(est.puntero is not None for est, _ in e.hist[n0:])


def test_otros_dedos_extendidos_nunca_hacen_clic():
    for dedos in (st.ABIERTA, (True, True, True, False, False)):
        e = Escena()
        e.frames(12, dedos=dedos)
        for _ in range(4):
            e.frames(4, sep=JUNTAS, dedos=dedos)
            e.frames(4, sep=ABIERTA_L, dedos=dedos)
        assert e.clics() == 0, dedos
        assert all(est.clic is None for est, _ in e.hist)


def test_desactivado_no_hace_clic():
    cfg = Configuracion()
    cfg.gestos.clic_pinza = False
    e = Escena(cfg)
    e.frames(12)
    e.frames(4, sep=JUNTAS)
    assert e.clics() == 0 and e.hist[-1][0].puntero is not None


def test_sin_activar_no_hay_clic():
    e = Escena()
    e.frames(2)                     # aún no estable ni activada
    e.frames(3, sep=JUNTAS)
    assert e.clics() == 0


def test_puno_reinicia_el_clic():
    e = Escena()
    e.activar()
    e.frames(4, sep=JUNTAS)
    assert e.clics() == 1
    for _ in range(10):
        e.t += DT
        e.m.procesar(e.t, [st.mano3d(st.PUNO, centro=tuple(e.p))], (1280, 720))
    assert e.m.bloqueado and e.m.clic.lectura.estado == pinza.INACTIVO


def test_el_clic_solo_pertenece_al_puntero():
    for estado, permitidas in ACCIONES_POR_ESTADO.items():
        assert (TipoAccion.CLIC_IZQUIERDO in permitidas) == (estado == EstadoGesto.PUNTERO)


def test_estabilizador_sin_parpadeos_durante_la_pinza():
    """Toda la secuencia abrir/cerrar se lee como el puntero en cada fotograma."""
    a = AnalizadorPostura()
    rng = np.random.default_rng(3)
    for sep in list(np.linspace(0.8, 0.0, 10)) * 3:
        m = st.mano_pinza(float(sep), ruido_mundo=0.001, rng=rng)
        assert a.analizar(m)[0] == Gesto.INDICE, sep


# -------------------------------------------------------------- ejecución

class YdotoolFalso:
    disponible = True

    def __init__(self):
        self.clics = 0

    def clic_izquierdo(self):
        self.clics += 1


def test_ejecutor_usa_el_clic_propio_y_si_falla_ydotool():
    y = YdotoolFalso()
    hechos = []
    ej = Ejecutor(ConfigAcciones(), ydotool=y, clic=lambda: hechos.append(1) or "uinput")
    r = ej.ejecutar(Accion(TipoAccion.CLIC_IZQUIERDO))
    assert r.estado == "EJECUTADO" and r.detalle == "uinput" and hechos == [1] and y.clics == 0

    def falla():
        raise OSError("sin uinput")
    ej = Ejecutor(ConfigAcciones(), ydotool=y, clic=falla)
    r = ej.ejecutar(Accion(TipoAccion.CLIC_IZQUIERDO))
    assert r.estado == "EJECUTADO" and r.detalle == "ydotool" and y.clics == 1


def test_modo_simulacion_no_hace_clic():
    y = YdotoolFalso()
    ej = Ejecutor(ConfigAcciones(ejecutar=False), ydotool=y, clic=lambda: pytest.fail("no debe hacer clic"))
    assert ej.ejecutar(Accion(TipoAccion.CLIC_IZQUIERDO)).estado == "SIMULADO" and y.clics == 0


def test_un_clic_atrasado_se_descarta():
    resultados = []
    y = YdotoolFalso()
    ej = Ejecutor(ConfigAcciones(), resultados.append, ydotool=y, clic=lambda: "uinput")
    ej.encolar(Accion(TipoAccion.CLIC_IZQUIERDO, t=time.monotonic() - 1.0))
    ej.encolar(Accion(TipoAccion.CLIC_IZQUIERDO))
    ej.iniciar()
    for _ in range(100):
        if len(resultados) == 2:
            break
        time.sleep(0.01)
    ej.detener()
    assert [r.estado for r in resultados] == ["RECHAZADO", "EJECUTADO"]


def test_dispositivo_uinput_pulsa_y_suelta(monkeypatch):
    from src import uinput
    d = uinput.DispositivoVirtual()
    escritos = []
    d._fd = 99
    monkeypatch.setattr(d, "_escribir", escritos.append)
    d.clic(pausa_s=0)
    assert escritos == [[(uinput.EV_KEY, uinput.BTN_LEFT, 1), (uinput.EV_SYN, uinput.SYN_REPORT, 0)],
                        [(uinput.EV_KEY, uinput.BTN_LEFT, 0), (uinput.EV_SYN, uinput.SYN_REPORT, 0)]]
    d._fd = None


# ------------------------------------------------------------ configuración

def test_umbrales_configurables_y_validados():
    cfg, avisos = desde_dict({"clic": {"umbral_cierre": 0.2, "umbral_apertura": 0.5}})
    assert (cfg.clic.umbral_cierre, cfg.clic.umbral_apertura) == (0.2, 0.5) and not avisos
    cfg, avisos = desde_dict({"clic": {"umbral_cierre": 0.5, "umbral_apertura": 0.4}})
    assert avisos and cfg.clic.umbral_cierre < cfg.clic.umbral_apertura
