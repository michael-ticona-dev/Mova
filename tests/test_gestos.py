import pytest

from sinteticos import ABIERTA, DOS, INDICE, PULGAR, PUNO, mano
from src.gestos import Estabilizador, Gesto, analizar_dedos, clasificar


@pytest.mark.parametrize("rot", [0, -30, 25])
@pytest.mark.parametrize("palma", [40.0, 70.0, 120.0])
def test_mano_abierta_invariante_rotacion_y_escala(rot, palma):
    g, d = clasificar(mano(ABIERTA, palma=palma, rot_deg=rot).puntos)
    assert g == Gesto.MANO_ABIERTA
    assert d.cantidad == 5
    assert d.nombres == ["pulgar", "índice", "medio", "anular", "meñique"]


@pytest.mark.parametrize("rot", [0, -20, 20])
def test_puno(rot):
    g, d = clasificar(mano(PUNO, rot_deg=rot).puntos)
    assert g == Gesto.PUNO
    assert d.cantidad == 0


@pytest.mark.parametrize("rot", [0, -25, 25])
def test_dos_dedos_indice_y_medio(rot):
    g, d = clasificar(mano(DOS, rot_deg=rot).puntos)
    assert g == Gesto.DOS_DEDOS
    assert d.nombres == ["índice", "medio"]


def test_dos_dedos_con_pulgar_fuera_sigue_siendo_dos_dedos():
    g, _ = clasificar(mano((True, True, True, False, False)).puntos)
    assert g == Gesto.DOS_DEDOS


def test_indice():
    assert clasificar(mano(INDICE).puntos)[0] == Gesto.INDICE


def test_pulgar_arriba():
    g, d = clasificar(mano(PULGAR, pulgar_arriba=True).puntos)
    assert g == Gesto.PULGAR_ARRIBA
    assert d.nombres == ["pulgar"]


def test_pulgar_lateral_no_es_pulgar_arriba():
    # Puño con el pulgar extendido hacia un lado: no apunta arriba
    assert clasificar(mano(PULGAR).puntos)[0] == Gesto.PUNO


def test_tres_dedos_es_otro():
    assert clasificar(mano((False, True, True, True, False)).puntos)[0] == Gesto.OTRO


def test_dedos_individuales():
    d = analizar_dedos(mano((False, True, False, True, False)).puntos)
    assert d.extendidos == (False, True, False, True, False)


def test_estabilizador_exige_fotogramas_consecutivos():
    e = Estabilizador(3)
    assert e.actualizar(Gesto.MANO_ABIERTA) == Gesto.NINGUNO
    assert e.actualizar(Gesto.MANO_ABIERTA) == Gesto.NINGUNO
    assert e.actualizar(Gesto.MANO_ABIERTA) == Gesto.MANO_ABIERTA
    # Un fotograma aislado distinto (ruido) no cambia el gesto estable
    assert e.actualizar(Gesto.PUNO) == Gesto.MANO_ABIERTA
    assert e.actualizar(Gesto.MANO_ABIERTA) == Gesto.MANO_ABIERTA
    for _ in range(2):
        assert e.actualizar(Gesto.PUNO) == Gesto.MANO_ABIERTA
    assert e.actualizar(Gesto.PUNO) == Gesto.PUNO
