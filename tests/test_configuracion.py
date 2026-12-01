import json

from src import configuracion as c


def test_valores_predeterminados_funcionales():
    cfg = c.Configuracion()
    assert cfg.camara.indice == 0 and cfg.camara.fps == 30
    assert cfg.gestos.workspaces and cfg.gestos.scroll and cfg.gestos.pestanas_firefox
    assert cfg.ruta_modelo().name == "hand_landmarker.task"


def test_crea_archivo_si_falta(tmp_path):
    ruta = tmp_path / "config.json"
    cfg = c.cargar(ruta)
    assert ruta.exists()
    assert json.loads(ruta.read_text())["camara"]["indice"] == cfg.camara.indice


def test_fusion_parcial(tmp_path):
    ruta = tmp_path / "config.json"
    ruta.write_text(json.dumps({"movimiento": {"cooldown_ms": 900}, "scroll": {"velocidad": 12}}))
    cfg = c.cargar(ruta)
    assert cfg.movimiento.cooldown_ms == 900
    assert cfg.scroll.velocidad == 12.0 and isinstance(cfg.scroll.velocidad, float)
    assert cfg.movimiento.umbral_desplazamiento == c.ConfigMovimiento().umbral_desplazamiento


def test_valores_invalidos_se_sustituyen():
    cfg, avisos = c.desde_dict({
        "camara": {"indice": -3, "fps": "30", "espejo": "si"},
        "deteccion": {"mano_preferida": "ambas"},
        "scroll": {"modo": "turbo"},
        "movimiento": {"sensibilidad_horizontal": 99},
        "desconocida": 1,
    })
    assert cfg.camara.indice == 0 and cfg.camara.fps == 30 and cfg.camara.espejo is True
    assert cfg.deteccion.mano_preferida == "cualquiera"
    assert cfg.scroll.modo == "joystick"
    assert cfg.movimiento.sensibilidad_horizontal == 1.0
    assert len(avisos) == 7


def test_json_corrupto_usa_predeterminados(tmp_path):
    ruta = tmp_path / "config.json"
    ruta.write_text("{ esto no es json")
    cfg = c.cargar(ruta)
    assert cfg.camara.ancho == c.ConfigCamara().ancho
    assert ruta.read_text() == "{ esto no es json"   # no se sobrescribe el archivo del usuario


def test_guardar_y_cargar(tmp_path):
    ruta = tmp_path / "config.json"
    cfg = c.Configuracion()
    cfg.scroll.velocidad = 15.0
    cfg.gestos.scroll = False
    cfg.acciones.clases_firefox = ["firefox", "librewolf"]
    c.guardar(cfg, ruta)
    cfg2 = c.cargar(ruta)
    assert cfg2.a_dict() == cfg.a_dict()
    assert not list(tmp_path.glob(".config-*"))   # sin temporales huérfanos


def test_config_json_del_proyecto_es_valido():
    datos = json.loads(c.RUTA_CONFIG.read_text())
    _, avisos = c.desde_dict(datos)
    assert avisos == []
