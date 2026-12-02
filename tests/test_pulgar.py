"""Reconocimiento del pulgar (src/gestos.py: puntuar_pulgar / puntuar_pulgar_fuera).

SIMULADO: manos sintéticas con un pulgar articulado (tests/sinteticos.py:
forma_pulgar), con las proporciones de la mano de referencia de MediaPipe.
Cubre las pruebas pedidas: pulgar vertical, lateral, índice sin pulgar, dos
dedos, cinco dedos, puño, mano girada/inclinada y movimiento rápido (ruido),
con la mano derecha y la izquierda. Los umbrales siguen sin validar con
landmarks reales: tools/probar_posturas.py los registra con tu mano.
"""

import numpy as np
import pytest

import sinteticos as st
from src.gestos import (AnalizadorPostura, Gesto, clasificar, medidas_pulgar_completas,
                        puntuar_pulgar, puntuar_pulgar_fuera)

# Orientaciones: de frente, girada (yaw), inclinada (pitch), rotada en el
# plano (roll) y combinaciones.
POSES = [dict(), dict(yaw=40), dict(yaw=-60), dict(yaw=70), dict(pitch=25), dict(pitch=-30),
         dict(roll=35), dict(roll=-90), dict(roll=180), dict(yaw=25, roll=-20), dict(yaw=-35, pitch=20)]
LADOS = ["derecha", "izquierda"]

LEVANTADOS = {      # (dedos largos, pulgar) -> el pulgar está levantado
    "natural_mano_abierta": (st.ABIERTA, dict(abduccion=35, flex_mcp=8, flex_ip=10)),
    "natural_mas_cerrado": (st.ABIERTA, dict(abduccion=28, flex_mcp=5, flex_ip=15)),
    "lateral_L": (st.INDICE, dict(abduccion=80)),
    "lateral_con_puno": (st.PUNO, dict(abduccion=85)),
    "vertical_pulgar_arriba": (st.PUNO, dict(abduccion=75, flex_ip=10)),
    "vertical_ip_flexionada": (st.PUNO, dict(abduccion=65, flex_mcp=10, flex_ip=25)),
    "separado_de_la_palma": (st.ABIERTA, dict(abduccion=20, palmar=60)),
    "separado_hacia_camara_con_indice": (st.INDICE, dict(abduccion=15, palmar=70)),
    "separado_con_puno": (st.PUNO, dict(abduccion=25, palmar=55)),
    "abierto_45": (st.INDICE, dict(abduccion=45, palmar=25)),
}
DOBLADOS = {        # el pulgar NO está levantado
    "pegado_al_indice": (st.INDICE, dict(abduccion=3)),
    "pegado_mano_abierta": (st.ABIERTA, dict(abduccion=5)),
    "cruzando_la_palma": (st.ABIERTA, dict(abduccion=10, palmar=30, flex_mcp=55, flex_ip=60)),
    "sobre_el_puno": (st.PUNO, dict(abduccion=12, palmar=35, flex_mcp=40, flex_ip=35)),
    "metido_en_el_puno": (st.PUNO, dict(abduccion=5, palmar=45, flex_mcp=60, flex_ip=70)),
    "doblado_con_indice": (st.INDICE, dict(abduccion=15, palmar=30, flex_mcp=50, flex_ip=60)),
}


def mano(dedos, pulgar, lado="derecha", **pose):
    return st.mano_desde_forma(st.forma_pulgar(dedos, **pulgar), lado=lado, **pose)


# ------------------------------------------------------- puntuación del pulgar

@pytest.mark.parametrize("lado", LADOS)
@pytest.mark.parametrize("pose", POSES)
@pytest.mark.parametrize("nombre", list(LEVANTADOS))
def test_pulgar_levantado_en_cualquier_orientacion(nombre, pose, lado):
    dedos, pulgar = LEVANTADOS[nombre]
    m = mano(dedos, pulgar, lado, **pose)
    s, _ = puntuar_pulgar(m.mundo)
    assert s >= 0.9, (nombre, pose, lado, s, medidas_pulgar_completas(m.mundo))


@pytest.mark.parametrize("lado", LADOS)
@pytest.mark.parametrize("pose", POSES)
@pytest.mark.parametrize("nombre", list(DOBLADOS))
def test_pulgar_doblado_o_pegado_en_cualquier_orientacion(nombre, pose, lado):
    dedos, pulgar = DOBLADOS[nombre]
    m = mano(dedos, pulgar, lado, **pose)
    s, _ = puntuar_pulgar(m.mundo)
    assert s <= 0.1, (nombre, pose, lado, s, medidas_pulgar_completas(m.mundo))


@pytest.mark.parametrize("nombre", list(LEVANTADOS) + list(DOBLADOS))
def test_con_ruido_de_landmarks_no_cambia_de_lado(nombre):
    """Ruido de ~1,5 mm en los landmarks 3D (desenfoque, mano en movimiento)."""
    levantado = nombre in LEVANTADOS
    dedos, pulgar = (LEVANTADOS | DOBLADOS)[nombre]
    rng = np.random.default_rng(7)
    for pose in POSES:
        for _ in range(4):
            m = st.mano_desde_forma(st.forma_pulgar(dedos, **pulgar), ruido_mundo=0.0015, rng=rng, **pose)
            s, _ = puntuar_pulgar(m.mundo)
            assert (s >= 0.6) if levantado else (s <= 0.4), (nombre, pose, s)


def test_antes_fallaba_el_pulgar_natural_y_el_separado_de_la_palma():
    """Regresión del fallo descrito: pulgar claramente levantado leído como
    doblado. Con la lógica anterior estos casos puntuaban 0,00-0,44."""
    for nombre in ("natural_mano_abierta", "separado_de_la_palma", "separado_con_puno"):
        dedos, pulgar = LEVANTADOS[nombre]
        m = mano(dedos, pulgar)
        assert puntuar_pulgar(m.mundo)[0] >= 0.9, nombre
        assert clasificar(m.puntos, m.mundo)[1].extendidos[0], nombre


def test_no_depende_de_la_vertical():
    """Mismo pulgar con la mano hacia arriba, de lado, hacia abajo e invertida."""
    dedos, pulgar = LEVANTADOS["lateral_L"]
    for roll in (0, 90, 180, 270):
        assert puntuar_pulgar(mano(dedos, pulgar, roll=roll).mundo)[0] >= 0.9, roll


@pytest.mark.parametrize("nombre", ["natural_mano_abierta", "lateral_L", "vertical_pulgar_arriba"])
def test_sin_landmarks_del_mundo_usa_los_de_imagen(nombre):
    dedos, pulgar = LEVANTADOS[nombre]
    for pose in POSES[:6]:
        m = mano(dedos, pulgar, **pose)
        assert puntuar_pulgar(m.puntos)[0] >= 0.9, (nombre, pose)


# ------------------------------------------- gestos completos (pruebas 1-7)

def _clasificar(m):
    return clasificar(m.puntos, m.mundo)


@pytest.mark.parametrize("lado", LADOS)
def test_1_pulgar_levantado_verticalmente_es_pulgar_arriba(lado):
    roll = 90 if lado == "derecha" else -90         # el pulgar apunta hacia arriba en la imagen
    for pulgar in (LEVANTADOS["vertical_pulgar_arriba"][1], LEVANTADOS["vertical_ip_flexionada"][1]):
        for extra in (dict(), dict(yaw=30), dict(yaw=-30), dict(pitch=20)):
            g, d = _clasificar(mano(st.PUNO, pulgar, lado, roll=roll, **extra))
            assert g == Gesto.PULGAR_ARRIBA, (lado, pulgar, extra, d.puntuacion)
            assert d.nombres == ["pulgar"]


@pytest.mark.parametrize("lado", LADOS)
@pytest.mark.parametrize("pose", POSES)
def test_2_pulgar_extendido_lateralmente(lado, pose):
    g, d = _clasificar(mano(st.INDICE, dict(abduccion=80), lado, **pose))
    assert d.nombres == ["pulgar", "índice"]
    assert g == Gesto.INDICE                       # «L»: puntero listo para el clic de pinza
    g, d = _clasificar(mano(st.PUNO, dict(abduccion=85), lado, **pose))
    assert d.nombres == ["pulgar"]


@pytest.mark.parametrize("lado", LADOS)
@pytest.mark.parametrize("pose", POSES)
@pytest.mark.parametrize("pulgar", [dict(abduccion=3), dict(abduccion=15, palmar=30, flex_mcp=50, flex_ip=60),
                                    dict(abduccion=35, flex_mcp=8, flex_ip=10)])
def test_3_indice_sin_pulgar_es_el_puntero(lado, pose, pulgar):
    """Índice con el pulgar pegado, doblado o en su posición natural: el
    gesto es el puntero (solo un pulgar CLARAMENTE fuera lo impide)."""
    g, d = _clasificar(mano(st.INDICE, pulgar, lado, **pose))
    assert g == Gesto.INDICE, (pulgar, pose, lado, d.puntuacion, d.pulgar_fuera)
    assert d.extendidos[1:] == (True, False, False, False)


@pytest.mark.parametrize("lado", LADOS)
@pytest.mark.parametrize("pose", POSES)
def test_4_dos_dedos(lado, pose):
    for pulgar in (dict(abduccion=3), dict(abduccion=12, palmar=35, flex_mcp=40, flex_ip=35)):
        g, d = _clasificar(mano(st.DOS, pulgar, lado, **pose))
        assert g == Gesto.DOS_DEDOS, (pulgar, pose, lado)
        assert d.extendidos[1:] == (True, True, False, False)


@pytest.mark.parametrize("lado", LADOS)
@pytest.mark.parametrize("pose", POSES)
def test_5_cinco_dedos_con_el_pulgar_natural(lado, pose):
    g, d = _clasificar(mano(st.ABIERTA, dict(abduccion=35, flex_mcp=8, flex_ip=10), lado, **pose))
    assert g == Gesto.MANO_ABIERTA
    assert d.cantidad == 5, d.puntuacion


@pytest.mark.parametrize("lado", LADOS)
@pytest.mark.parametrize("pose", POSES)
def test_6_puno_cerrado(lado, pose):
    for pulgar in (DOBLADOS["sobre_el_puno"][1], DOBLADOS["metido_en_el_puno"][1]):
        g, d = _clasificar(mano(st.PUNO, pulgar, lado, **pose))
        assert g == Gesto.PUNO, (pulgar, pose, lado)
        assert d.cantidad == 0


@pytest.mark.parametrize("nombre", list(LEVANTADOS) + list(DOBLADOS))
def test_el_pulgar_no_altera_los_otros_cuatro_dedos(nombre):
    dedos, pulgar = (LEVANTADOS | DOBLADOS)[nombre]
    for lado in LADOS:
        for pose in POSES:
            d = _clasificar(mano(dedos, pulgar, lado, **pose))[1]
            assert d.extendidos[1:] == tuple(dedos[1:]), (nombre, pose, lado)


def test_exigir_pulgar_con_el_pulgar_natural():
    m = mano(st.ABIERTA, dict(abduccion=35, flex_mcp=8, flex_ip=10))
    assert clasificar(m.puntos, m.mundo, exigir_pulgar=True)[0] == Gesto.MANO_ABIERTA


# ------------------------------------------------ 8. mano en movimiento rápido

@pytest.mark.parametrize("nombre,levantado", [("natural_mano_abierta", True), ("vertical_pulgar_arriba", True),
                                              ("sobre_el_puno", False), ("pegado_al_indice", False)])
def test_8_movimiento_rapido_sin_parpadeo(nombre, levantado):
    """Secuencia con ruido fuerte intermitente (desenfoque por movimiento) y
    la mano girando: con la histéresis por dedo, el pulgar no parpadea."""
    dedos, pulgar = (LEVANTADOS | DOBLADOS)[nombre]
    rng = np.random.default_rng(3)
    a = AnalizadorPostura()
    estados = []
    for i in range(120):
        ruido = 0.004 if i % 5 == 0 else 0.0015        # un fotograma muy movido de cada cinco
        m = st.mano_desde_forma(st.forma_pulgar(dedos, **pulgar), yaw=20 * np.sin(i / 9),
                                roll=25 * np.cos(i / 13), ruido_mundo=ruido, rng=rng,
                                centro=(640 + 300 * np.sin(i / 4), 360.0))
        estados.append(a.analizar(m, 720)[1].extendidos[0])
    assert all(e == levantado for e in estados), (nombre, estados.count(not levantado))


# --------------------------------------------- «pistola» frente a «levantado»

def test_pistola_solo_con_el_pulgar_claramente_fuera():
    assert puntuar_pulgar_fuera(mano(st.INDICE, dict(abduccion=80)).mundo) >= 0.85
    for pulgar in (dict(abduccion=3), dict(abduccion=35, flex_mcp=8, flex_ip=10), dict(abduccion=28)):
        assert puntuar_pulgar_fuera(mano(st.INDICE, pulgar).mundo) < 0.7, pulgar
