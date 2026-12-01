"""Puño = bloqueo total con prioridad sobre todo, máquina de estados y
exclusividad de acciones. SIMULADO (manos sintéticas, salidas falsas)."""

import math

import numpy as np
import pytest

from sinteticos import ABIERTA, DOS, INDICE, PULGAR, PUNO, mano_en
from src.acciones import Accion, TipoAccion
from src.configuracion import Configuracion
from src.controlador import ACCIONES_POR_ESTADO, EstadoGesto, MotorGestos
from src.puntero import Pantalla

DT = 1 / 30


class Escena:
    def __init__(self, cfg=None):
        self.cfg = cfg or Configuracion()
        self.m = MotorGestos(self.cfg)
        self.m.puntero.pantalla = Pantalla(0, 0, 1920, 1080)
        self.t = 0.0
        self.p = np.array([320.0, 260.0])
        self.rng = np.random.default_rng(0)
        self.hist = []

    @property
    def est(self):
        return self.hist[-1][0]

    def acciones(self):
        return [a.tipo for _, acc in self.hist for a in acc]

    def frame(self, dedos=ABIERTA, visible=True, **kw):
        self.t += DT
        manos = [mano_en(self.p + self.rng.normal(0, 1.0, 2), dedos, **kw)] if visible else []
        est, acc = self.m.procesar(self.t, manos, (640, 480))
        self.hist.append((est, acc))
        return est

    def quieto(self, s, dedos=ABIERTA, **kw):
        for _ in range(int(s * 30)):
            self.frame(dedos, **kw)

    def mover(self, dx, dy, s, dedos=ABIERTA):
        n = int(s * 30)
        ini = self.p.copy()
        for i in range(1, n + 1):
            self.p = ini + np.array([dx, dy]) * (0.5 - 0.5 * math.cos(math.pi * i / n))
            self.frame(dedos)


# ------------------------------------------------------------------ puño

def test_puno_bloquea_en_dos_fotogramas():
    e = Escena()
    e.quieto(0.7)
    n0 = len(e.hist)
    for i in range(1, 4):
        e.frame(PUNO)
        if e.est.bloqueado:
            break
    assert e.est.bloqueado and i <= e.cfg.seguimiento.frames_bloqueo
    assert e.est.estado == EstadoGesto.BLOQUEADO
    assert e.est.fase == "PUÑO — BLOQUEADO"
    assert [a.tipo for _, acc in e.hist[n0:] for a in acc] == [TipoAccion.BLOQUEAR]


def test_puno_detiene_el_scroll_en_curso_en_el_acto():
    e = Escena()
    e.quieto(0.7)
    e.mover(0, -100, 0.35)
    e.quieto(0.3)
    assert e.est.scroll_objetivo != 0
    e.frame(PUNO)
    e.frame(PUNO)
    assert e.est.bloqueado and e.est.scroll_objetivo == 0


def test_puno_detiene_el_puntero_en_el_acto():
    e = Escena()
    e.quieto(0.5, INDICE)
    assert e.est.puntero is not None
    e.frame(PUNO)
    e.frame(PUNO)
    assert e.est.bloqueado and e.est.puntero is None


def test_puno_tiene_prioridad_sobre_un_deslizamiento_en_curso():
    """Sin el bloqueo, el parpadeo de postura en mitad de un deslizamiento se
    congela; el puño claro NO: corta el gesto y no se cambia de workspace."""
    e = Escena()
    e.quieto(0.7)
    ini = e.p.copy()
    for i in range(1, 10):
        e.p = ini + np.array([-160.0, 0]) * (i / 9)
        e.frame(ABIERTA if i < 3 else PUNO)
    e.quieto(1.0, PUNO)
    assert TipoAccion.WORKSPACE_SIGUIENTE not in e.acciones()
    assert e.acciones() == [TipoAccion.BLOQUEAR]


@pytest.mark.parametrize("dedos,dx,dy", [(ABIERTA, -160, 0), (ABIERTA, 160, 0), (ABIERTA, 0, -100),
                                         (ABIERTA, 0, 100), (DOS, -160, 0), (INDICE, 120, 60)])
def test_con_puno_ningun_movimiento_hace_nada(dedos, dx, dy):
    e = Escena()
    e.quieto(0.7)
    e.quieto(0.3, PUNO)
    e.mover(dx, dy, 0.3, PUNO)
    e.quieto(0.8, PUNO)
    assert e.acciones() == [TipoAccion.BLOQUEAR]
    assert all(est.scroll_objetivo == 0 and est.puntero is None for est, _ in e.hist[25:])


def test_al_abrir_la_mano_espera_postura_estable_y_activacion():
    e = Escena()
    e.quieto(0.7)
    e.quieto(0.5, PUNO)
    e.frame(ABIERTA)
    assert e.est.bloqueado, "un solo fotograma abierto no desbloquea"
    e.quieto(0.1)
    assert not e.est.bloqueado and not e.est.armado
    e.mover(-160, 0, 0.3)          # se mueve sin haberse quedado quieto: nada
    e.quieto(0.2)
    assert TipoAccion.WORKSPACE_SIGUIENTE not in e.acciones()
    e.quieto(0.8)
    e.mover(-160, 0, 0.3)          # ya activado
    e.quieto(0.8)
    assert e.acciones()[-1] == TipoAccion.WORKSPACE_SIGUIENTE


def test_puno_a_medias_no_bloquea_al_instante_pero_si_al_estabilizarse():
    """Dedos semidoblados (p. ej. desenfoque) no son un puño CLARO: no
    bloquean en el primer par de fotogramas, pero si la postura se mantiene
    y se estabiliza como puño, también bloquea."""
    from sinteticos import A_MEDIAS, mano3d
    e = Escena()
    e.quieto(0.7)
    bloqueos = []
    for i in range(10):
        e.t += DT
        m = mano3d((False,) * 5, flex_dob=A_MEDIAS, centro=e.p)
        est, _ = e.m.procesar(e.t, [m], (640, 480))
        bloqueos.append(est.bloqueado)
    assert not any(bloqueos[:2])
    assert bloqueos[-1]


# ------------------------------------------------- exclusividad de estados

def test_exclusividad_con_secuencias_aleatorias():
    """En cada fotograma: puntero solo en PUNTERO, scroll solo en ABIERTA,
    nunca los dos a la vez, y las acciones siempre pertenecen al estado."""
    rng = np.random.default_rng(42)
    posturas = [ABIERTA, DOS, INDICE, PUNO, PULGAR]
    e = Escena()
    for _ in range(60):
        d = posturas[rng.integers(len(posturas))]
        kw = {"pulgar_arriba": True} if d is PULGAR else {}
        if rng.random() < 0.5:
            e.quieto(float(rng.uniform(0.1, 0.6)), d, **kw)
        else:
            e.mover(float(rng.uniform(-160, 160)), float(rng.uniform(-110, 110)),
                    float(rng.uniform(0.2, 0.5)), d)
        if rng.random() < 0.1:
            for _ in range(rng.integers(1, 15)):
                e.frame(visible=False)
    vistos = set()
    for est, acc in e.hist:
        vistos.add(est.estado)
        assert not (est.puntero is not None and est.scroll_objetivo != 0)
        if est.puntero is not None:
            assert est.estado == EstadoGesto.PUNTERO
        if est.scroll_objetivo != 0:
            assert est.estado == EstadoGesto.ABIERTA
        for a in acc:
            assert a.tipo in ACCIONES_POR_ESTADO[est.estado], (a.tipo, est.estado)
    assert {EstadoGesto.ABIERTA, EstadoGesto.PESTANAS, EstadoGesto.PUNTERO, EstadoGesto.BLOQUEADO} <= vistos


def test_filtro_de_exclusividad_descarta_acciones_ajenas():
    m = MotorGestos(Configuracion())
    validas = m._filtrar(EstadoGesto.PESTANAS, [Accion(TipoAccion.WORKSPACE_SIGUIENTE),
                                                Accion(TipoAccion.PESTANA_SIGUIENTE),
                                                Accion(TipoAccion.SCROLL_ABAJO)])
    assert [a.tipo for a in validas] == [TipoAccion.PESTANA_SIGUIENTE]
    assert m.descartadas == 2


def test_estados_de_la_maquina():
    e = Escena()
    e.frame(visible=False)
    assert e.est.estado == EstadoGesto.SIN_MANO
    e.quieto(0.3)
    assert e.est.estado == EstadoGesto.ABIERTA
    e.quieto(0.3, DOS)
    assert e.est.estado == EstadoGesto.PESTANAS
    e.quieto(0.3, INDICE)
    assert e.est.estado == EstadoGesto.PUNTERO
    e.quieto(0.3, PUNO)
    assert e.est.estado == EstadoGesto.BLOQUEADO
    orig = e.m.postura.visibilidad_minima
    e.m.postura.visibilidad_minima = 2.0          # toda mano pasa a «tapada»
    e.quieto(0.5)
    assert e.est.estado in (EstadoGesto.BLOQUEADO, EstadoGesto.INCIERTO)
    e.m.postura.visibilidad_minima = orig


# --------------------------------------- procesador: cancelación inmediata

class SalidaFalsa:
    def __init__(self):
        self.registro = []

    def detener_todo(self):
        self.registro.append("detener_todo")

    def puntero_objetivo(self, *a):
        self.registro.append("puntero")

    def puntero_soltar(self):
        pass

    def scroll_objetivo(self, v, *a):
        if v:
            self.registro.append("scroll")


def test_procesador_cancela_lo_pendiente_y_detiene_salidas_al_bloquear():
    from src.controlador import EstadoMotor
    from src.procesador import Procesador
    cfg = Configuracion()
    cfg.scroll.alta_resolucion = False
    p = Procesador(cfg, lambda *a: None)
    p.salida = SalidaFalsa()
    resultados = []
    p.al_resultado = resultados.append
    # Acciones encoladas que aún no se han ejecutado (el hilo del ejecutor no corre)
    p.ejecutor.encolar(Accion(TipoAccion.WORKSPACE_SIGUIENTE))
    p.ejecutor.encolar(Accion(TipoAccion.PESTANA_SIGUIENTE))
    est = EstadoMotor(bloqueado=True, estado=EstadoGesto.BLOQUEADO)
    p._despachar(0.0, est, [Accion(TipoAccion.BLOQUEAR)], (640, 480))
    assert p.ejecutor._cola.empty()
    assert p.salida.registro[0] == "detener_todo"
    assert "puntero" not in p.salida.registro and "scroll" not in p.salida.registro
    assert resultados and "2 pendiente(s) cancelada(s)" in resultados[0].detalle
