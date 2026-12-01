"""Área de control: geometría, detección de cruces y su integración en el
motor de gestos (pruebas 9-15). SIMULADO: manos sintéticas a 30 FPS en una
imagen de 1280x720; no abre la cámara ni ejecuta acciones."""

import math

import numpy as np
import pytest

from sinteticos import ABIERTA, DOS, INDICE, PUNO, mano_en
from src import area_control as area
from src.acciones import TipoAccion
from src.configuracion import AREA_MINIMA, ConfigAreaControl, Configuracion, desde_dict
from src.controlador import MotorGestos

DT = 1 / 30
TAM = (1280, 720)


# ------------------------------------------------------------------ geometría

def test_agrandar_y_reducir_conservan_la_proporcion_y_el_centro():
    a = ConfigAreaControl()
    cx, cy, w, h = area.medidas(a)
    area.escalar(a, 0.8)
    cx2, cy2, w2, h2 = area.medidas(a)
    assert (cx2, cy2) == pytest.approx((cx, cy))
    assert w2 / h2 == pytest.approx(w / h, rel=1e-3)
    assert w2 == pytest.approx(0.8 * w, rel=1e-3)
    area.escalar(a, 1.25)
    assert area.medidas(a) == pytest.approx((cx, cy, w, h), abs=1e-3)


def test_agrandar_no_se_sale_de_la_imagen_ni_deforma():
    a = ConfigAreaControl()
    _, _, w, h = area.medidas(a)
    for _ in range(20):
        area.escalar(a, 1.1)
    assert 0 <= a.x_min < a.x_max <= 1 and 0 <= a.y_min < a.y_max <= 1
    _, _, w2, h2 = area.medidas(a)
    assert w2 / h2 == pytest.approx(w / h, rel=1e-2)
    for _ in range(60):
        area.escalar(a, 0.8)
    _, _, w3, h3 = area.medidas(a)
    assert min(w3, h3) >= AREA_MINIMA - 1e-9


def test_mover_centrar_fijar_y_restaurar():
    a = ConfigAreaControl()
    area.mover(a, dx=0.5)                       # no puede salirse por la derecha
    assert a.x_max == pytest.approx(1.0) and a.x_max - a.x_min == pytest.approx(0.5)
    area.centrar(a)
    assert area.medidas(a)[:2] == pytest.approx((0.5, 0.5))
    area.fijar(a, ancho=0.3, alto=0.4, cx=0.2)
    assert area.medidas(a) == pytest.approx((0.2, 0.5, 0.3, 0.4))
    area.fijar(a, ancho=0.02)                   # tamaño mínimo
    assert a.x_max - a.x_min == pytest.approx(AREA_MINIMA)
    area.restaurar(a)
    d = ConfigAreaControl()
    assert area.caja(a) == area.caja(d)


def test_area_invalida_en_config_se_corrige():
    cfg, avisos = desde_dict({"area_control": {"x_min": 0.6, "x_max": 0.62}})
    assert any("area_control" in x for x in avisos)
    assert area.caja(cfg.area_control) == area.caja(ConfigAreaControl())
    cfg, avisos = desde_dict({"area_control": {"izquierda": "borrar_todo"}})
    assert cfg.area_control.izquierda == "auto" and avisos


# ------------------------------------------------------- detector (lógica pura)

def recorrido(det, puntos, t0=0.0):
    cruces, t = [], t0
    for p in puntos:
        t += DT
        lec = det.actualizar(t, p)
        if lec.cruce:
            cruces.append(lec.cruce)
            det.disparo(t)
    return cruces, t


def tramo(a, b, n):
    return [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(1, n + 1)]


def test_un_cruce_por_salida_y_rearme_al_volver_a_entrar():
    det = area.DetectorArea(ConfigAreaControl())
    fuera = tramo((0.5, 0.5), (0.1, 0.5), 20) + [(0.1, 0.5)] * 60        # 2 s fuera
    cruces, t = recorrido(det, fuera)
    assert cruces == [area.IZQUIERDA]
    assert det.esperando_reentrada
    cruces, t = recorrido(det, tramo((0.1, 0.5), (0.5, 0.5), 20) + [(0.5, 0.5)] * 30
                          + tramo((0.5, 0.5), (0.1, 0.5), 20) + [(0.1, 0.5)] * 10, t)
    assert cruces == [area.IZQUIERDA]


@pytest.mark.parametrize("destino,borde", [((0.95, 0.5), area.DERECHA), ((0.5, 0.02), area.ARRIBA),
                                           ((0.5, 0.98), area.ABAJO), ((0.05, 0.5), area.IZQUIERDA)])
def test_cada_borde(destino, borde):
    det = area.DetectorArea(ConfigAreaControl())
    cruces, _ = recorrido(det, tramo((0.5, 0.5), destino, 20) + [destino] * 10)
    assert cruces == [borde]


def test_temblor_sobre_el_borde_no_repite():
    det = area.DetectorArea(ConfigAreaControl())
    rng = np.random.default_rng(0)
    x0 = ConfigAreaControl().x_min
    pts = [(0.5, 0.5)] * 3 + [(x0 + rng.normal(0, 0.008), 0.5) for _ in range(150)]
    cruces, _ = recorrido(det, pts)
    assert len(cruces) <= 1


def test_cooldown_entre_cruces():
    cfg = ConfigAreaControl(cooldown_ms=2000, confirmacion_ms=0)
    det = area.DetectorArea(cfg)
    ida_vuelta = tramo((0.5, 0.5), (0.1, 0.5), 5) + tramo((0.1, 0.5), (0.5, 0.5), 5)
    cruces, _ = recorrido(det, ida_vuelta * 3)
    assert cruces == [area.IZQUIERDA]          # las otras dos salidas caen dentro del cooldown


def test_confirmacion_se_cancela_si_vuelve_o_desaparece():
    det = area.DetectorArea(ConfigAreaControl(confirmacion_ms=150))
    # Asoma fuera un instante (2 fotogramas) y vuelve: no cuenta.
    cruces, t = recorrido(det, [(0.5, 0.5), (0.2, 0.5), (0.2, 0.5), (0.5, 0.5)])
    assert cruces == []
    # Sale y la mano desaparece (retirarla del encuadre): no cuenta.
    recorrido(det, [(0.5, 0.5), (0.2, 0.5)], t)
    det.cancelar_pendiente()
    det.reiniciar()
    assert recorrido(det, [(0.2, 0.5)] * 10, t + 1)[0] == []


def test_cambiar_el_area_sobre_una_mano_quieta_no_dispara():
    cfg = ConfigAreaControl()
    det = area.DetectorArea(cfg)
    recorrido(det, [(0.3, 0.5)] * 5)
    area.mover(cfg, dx=0.2)                    # el área se desplaza y el punto queda fuera
    cruces, _ = recorrido(det, [(0.3, 0.5)] * 20, 1.0)
    assert cruces == []


def test_hay_que_ver_el_punto_dentro_antes_del_primer_cruce():
    det = area.DetectorArea(ConfigAreaControl())
    assert recorrido(det, [(0.05, 0.5)] * 30)[0] == []       # aparece ya fuera


def test_misma_area_en_cualquier_resolucion():
    """Coordenadas normalizadas: el área es la misma fracción de la imagen."""
    for tam in ((640, 480), (1280, 720), (1920, 1080)):
        e = Escena(tam=tam)
        e.activar()
        e.empujar(0.12, 0.5)
        e.quieto(0.5)
        assert e.acciones == [TipoAccion.WORKSPACE_SIGUIENTE], tam


# ------------------------------------------------------------ motor completo

class Escena:
    def __init__(self, cfg=None, tam=TAM):
        self.cfg = cfg or Configuracion()
        self.m = MotorGestos(self.cfg)
        self.tam = tam
        self.t = 0.0
        self.p = np.array([tam[0] * 0.5, tam[1] * 0.5])
        self.palma = 0.13 * tam[1]
        self.acciones = []
        self.est = None
        self.rng = np.random.default_rng(0)

    def frame(self, dedos=ABIERTA, visible=True):
        self.t += DT
        manos = [mano_en(self.p + self.rng.normal(0, 0.8, 2), dedos, palma=self.palma)] if visible else []
        self.est, acc = self.m.procesar(self.t, manos, self.tam)
        self.acciones += [a.tipo for a in acc]

    def quieto(self, s, dedos=ABIERTA):
        for _ in range(int(s * 30)):
            self.frame(dedos)

    def activar(self, dedos=ABIERTA):
        self.quieto(0.8, dedos)
        assert self.est.armado

    def empujar(self, fx, fy, dedos=ABIERTA, pico=1.8):
        """Movimiento LENTO hasta (fx, fy): velocidad pico `pico` palmas/s, por
        debajo del mínimo de un deslizamiento (2,6), así que no es un gesto."""
        fin = np.array([fx * self.tam[0], fy * self.tam[1]])
        dist = float(np.linalg.norm(fin - self.p)) / self.palma
        self.mover_a(fx, fy, max(0.2, math.pi / 2 * dist / pico), dedos)

    def mover_a(self, fx, fy, s, dedos=ABIERTA):
        """Movimiento suave hasta (fx, fy) en fracciones de la imagen."""
        n = max(1, int(s * 30))
        ini = self.p.copy()
        fin = np.array([fx * self.tam[0], fy * self.tam[1]])
        for i in range(1, n + 1):
            self.p = ini + (fin - ini) * (0.5 - 0.5 * math.cos(math.pi * i / n))
            self.frame(dedos)


def test_9_cruce_izquierdo_lento_workspace_siguiente_una_vez():
    e = Escena()
    e.activar()
    e.empujar(0.12, 0.5)                 # empuje lento: no es un deslizamiento
    e.quieto(1.5)                        # mantenerse fuera no repite
    assert e.acciones == [TipoAccion.WORKSPACE_SIGUIENTE]
    assert e.est.area.accion == "" and e.est.area.zona == area.IZQUIERDA
    e.mover_a(0.5, 0.5, 0.6)             # volver al centro (rápido): no deshace la acción
    e.quieto(0.6)
    assert e.acciones == [TipoAccion.WORKSPACE_SIGUIENTE]
    e.empujar(0.12, 0.5)                 # segundo cruce: nueva acción
    e.quieto(0.3)
    assert e.acciones == [TipoAccion.WORKSPACE_SIGUIENTE] * 2


def test_10_cruce_derecho_workspace_anterior():
    e = Escena()
    e.activar()
    e.empujar(0.88, 0.5)
    e.quieto(1.0)
    assert e.acciones == [TipoAccion.WORKSPACE_ANTERIOR]


def test_deslizamiento_rapido_que_sale_del_area_es_una_sola_accion():
    e = Escena()
    e.activar()
    e.mover_a(0.1, 0.5, 0.3)             # rápido: dispara el deslizamiento antes del borde
    e.quieto(1.0)
    assert e.acciones == [TipoAccion.WORKSPACE_SIGUIENTE]


@pytest.mark.parametrize("duracion", [0.5, 1.0, 1.5, 2.0])
def test_deslizamiento_que_sigue_hasta_el_borde_no_duplica(duracion):
    """El deslizamiento dispara dentro del área y la mano sigue hasta cruzar
    el borde: sigue siendo UNA acción (antes de corregirlo eran dos)."""
    e = Escena()
    e.activar()
    e.mover_a(0.1, 0.5, duracion)
    e.quieto(1.5)
    assert e.acciones == [TipoAccion.WORKSPACE_SIGUIENTE], duracion


def test_11_cruce_superior_con_scroll_por_gestos():
    """Modo scroll «gesto»: un empuje lento hacia arriba no es un
    deslizamiento; al cruzar el borde superior se hace UN golpe de scroll
    (subir la mano = scroll abajo, como siempre)."""
    cfg = Configuracion()
    cfg.scroll.modo = "gesto"
    e = Escena(cfg)
    e.activar()
    e.empujar(0.5, 0.06)
    e.quieto(1.0)
    assert e.acciones == [TipoAccion.SCROLL_ABAJO]


def test_12_cruce_inferior_con_scroll_por_gestos():
    cfg = Configuracion()
    cfg.scroll.modo = "gesto"
    e = Escena(cfg)
    e.activar()
    e.empujar(0.5, 0.94)
    e.quieto(1.0)
    assert e.acciones == [TipoAccion.SCROLL_ARRIBA]


def test_11_12_con_scroll_continuo_el_cruce_no_duplica_el_scroll():
    """Modo joystick (predeterminado): subir la mano ya hace scroll continuo
    desde que sale de la zona muerta; cruzar el borde no añade otro."""
    e = Escena()
    e.activar()
    e.empujar(0.5, 0.06)
    e.quieto(0.5)
    assert e.est.scroll_objetivo < 0                  # scroll hacia abajo en curso
    assert TipoAccion.SCROLL_ABAJO not in e.acciones and TipoAccion.SCROLL_ARRIBA not in e.acciones


def test_borde_configurado_explicitamente():
    cfg = Configuracion()
    cfg.area_control.arriba = "workspace_siguiente"
    cfg.gestos.scroll = False                          # sin scroll continuo que consuma el movimiento
    e = Escena(cfg)
    e.activar()
    e.empujar(0.5, 0.06)
    e.quieto(0.5)
    assert e.acciones == [TipoAccion.WORKSPACE_SIGUIENTE]


def test_bajar_la_mano_para_retirarla_no_dispara():
    """Cruza el borde inferior al retirarla, pero desaparece antes de que se
    confirme el cruce. (En modo scroll «gesto», bajar así de rápido ya era un
    deslizamiento vertical antes del área; aquí, el modo predeterminado.)"""
    e = Escena()
    e.activar()
    for _ in range(4):                                 # baja deprisa y sale del encuadre
        e.p = e.p + np.array([0, 70.0])
        e.frame()
    for _ in range(30):
        e.frame(visible=False)
    assert e.acciones == []


def test_dos_dedos_borde_izquierdo_pestana_siguiente():
    e = Escena()
    e.activar(DOS)
    e.empujar(0.12, 0.5, DOS)
    e.quieto(0.5, DOS)
    assert e.acciones == [TipoAccion.PESTANA_SIGUIENTE]


def test_respeta_activacion_bloqueo_y_gestos_desactivados():
    # Sin activar: la mano entra ya moviéndose (nunca se queda quieta).
    e = Escena()
    paso = np.array([-1.8 * e.palma / 30, 0.0])        # 1,8 palmas/s constantes
    while e.p[0] > 0.12 * TAM[0]:
        e.p = e.p + paso
        e.frame()
    assert not e.est.armado
    assert e.acciones == []
    # Con el puño (bloqueo): nada más que el propio bloqueo.
    e = Escena()
    e.activar()
    e.quieto(0.3, PUNO)
    e.empujar(0.12, 0.5, PUNO)
    assert set(e.acciones) <= {TipoAccion.BLOQUEAR}
    # Workspaces desactivados: el borde izquierdo no hace nada.
    cfg = Configuracion()
    cfg.gestos.workspaces = False
    e = Escena(cfg)
    e.activar()
    e.empujar(0.12, 0.5)
    e.quieto(0.5)
    assert e.acciones == []


def test_puntero_no_dispara_acciones_de_borde():
    e = Escena()
    e.activar(INDICE)
    e.empujar(0.12, 0.5, INDICE)
    e.quieto(0.5, INDICE)
    assert e.acciones == []
    assert e.est.puntero is not None                  # el puntero sigue funcionando


def test_area_desactivada_se_comporta_como_antes():
    cfg = Configuracion()
    cfg.area_control.activa = False
    e = Escena(cfg)
    e.activar()
    e.empujar(0.12, 0.5)
    e.quieto(0.5)
    assert e.acciones == [] and e.est.area is None


def test_13_cambiar_el_tamano_del_area_cambia_donde_se_dispara():
    cfg = Configuracion()
    e = Escena(cfg)
    e.activar()
    e.empujar(0.3, 0.5)                   # dentro del área predeterminada (0.25..0.75)
    e.quieto(0.5)
    assert e.acciones == []
    area.escalar(cfg.area_control, 0.5)   # más pequeña: ahora 0.375..0.625; la mano queda fuera
    e.quieto(0.5)
    assert e.acciones == []               # cambiar el área no dispara nada
    e.empujar(0.5, 0.5)                   # vuelve a entrar...
    e.quieto(0.5)
    e.empujar(0.3, 0.5)                   # ...y sale por el nuevo borde izquierdo
    e.quieto(0.5)
    assert e.acciones == [TipoAccion.WORKSPACE_SIGUIENTE]


def test_14_15_workspaces_y_scroll_siguen_funcionando_dentro_del_area():
    e = Escena()
    e.activar()
    e.mover_a(0.4, 0.5, 0.25)             # deslizamiento corto dentro del área
    e.quieto(0.5)
    e.empujar(0.5, 0.5)                   # vuelta al punto de partida y quieto (como siempre)
    e.quieto(0.5)
    assert e.acciones == [TipoAccion.WORKSPACE_SIGUIENTE]
    e.mover_a(0.5, 0.38, 0.4)             # subir dentro del área: scroll continuo
    e.quieto(0.4)
    assert e.est.scroll_objetivo < 0
    assert e.acciones == [TipoAccion.WORKSPACE_SIGUIENTE]
