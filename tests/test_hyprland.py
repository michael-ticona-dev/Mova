"""IPC de Hyprland contra un servidor de socket UNIX falso, más la lógica de
workspaces, la verificación de Firefox y el ejecutor de acciones."""

import json
import socket
import threading

import pytest

from src.acciones import Accion, Ejecutor, TipoAccion
from src.configuracion import ConfigAcciones
from src.firefox import AccionRechazada, ControlFirefox, es_firefox
from src.hyprland import HyprlandIPC, calcular_workspace_destino


class HyprFalso:
    """Servidor que imita a Hyprland 0.5x (sintaxis Lua) y registra comandos."""

    def __init__(self, ruta, lua=True, activa="firefox", ws_activo=1, ws=(1, 2, 3)):
        self.ruta = str(ruta)
        self.lua = lua
        self.activa = activa
        self.ws_activo = ws_activo
        self.ws = list(ws)
        self.comandos: list[str] = []
        self.srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.srv.bind(self.ruta)
        self.srv.listen(8)
        self.hilo = threading.Thread(target=self._servir, daemon=True)
        self.hilo.start()

    def _responder(self, cmd: str) -> str:
        if cmd == "j/activewindow":
            if self.activa is None:
                return "{}"
            return json.dumps({"address": "0x55aa01", "class": self.activa, "initialClass": self.activa})
        if cmd == "j/activeworkspace":
            return json.dumps({"id": self.ws_activo, "monitor": "eDP-1"})
        if cmd == "j/workspaces":
            return json.dumps([{"id": w, "monitor": "eDP-1"} for w in self.ws] + [{"id": -98, "monitor": "eDP-1"}])
        if cmd == "j/version":
            return json.dumps({"version": "0.57.2"})
        if cmd.startswith("dispatch "):
            arg = cmd[9:]
            if arg.startswith("hl."):
                return "ok" if self.lua else "Invalid dispatcher"
            return "error: lua" if self.lua else "ok"
        return "unknown request"

    def _servir(self):
        while True:
            try:
                con, _ = self.srv.accept()
            except OSError:
                return
            with con:
                cmd = con.recv(4096).decode()
                self.comandos.append(cmd)
                con.sendall(self._responder(cmd).encode())

    def cerrar(self):
        self.srv.close()


@pytest.fixture
def hypr(tmp_path):
    h = HyprFalso(tmp_path / ".socket.sock")
    yield h
    h.cerrar()


# ----------------------------------------------------------- workspaces

@pytest.mark.parametrize("actual,existentes,paso,esperado", [
    (1, [1, 2, 3], 1, 2),
    (2, [1, 2, 3], -1, 1),
    (3, [1, 2, 3], 1, None),        # último: no se inventa uno nuevo
    (1, [1, 2, 3], -1, None),
    (1, [1, 4, 7], 1, 4),           # salta huecos: solo existentes
    (7, [1, 4, 7], -1, 4),
    (-98, [1, 2], 1, None),         # workspace especial: no navegar
])
def test_destino_workspace(actual, existentes, paso, esperado):
    assert calcular_workspace_destino(actual, existentes, paso) == esperado


def test_destino_ciclico_y_crear():
    assert calcular_workspace_destino(3, [1, 2, 3], 1, ciclico=True) == 1
    assert calcular_workspace_destino(1, [1, 2, 3], -1, ciclico=True) == 3
    assert calcular_workspace_destino(3, [1, 2, 3], 1, crear=True) == 4
    assert calcular_workspace_destino(10, [10], 1, crear=True, maximo=10) is None


# ------------------------------------------------------------------ IPC

def test_ipc_detecta_lua_y_cambia_workspace(hypr):
    ipc = HyprlandIPC(hypr.ruta)
    assert ipc.usa_lua
    ipc.ir_a_workspace(2)
    assert hypr.comandos[-1] == "dispatch hl.dsp.focus({ workspace = 2 })"


def test_ipc_sintaxis_clasica(tmp_path):
    h = HyprFalso(tmp_path / "s.sock", lua=False)
    try:
        ipc = HyprlandIPC(h.ruta)
        assert not ipc.usa_lua
        ipc.ir_a_workspace(3)
        assert h.comandos[-1] == "dispatch workspace 3"
        ipc.enviar_atajo(["CTRL"], "Tab", "0x55aa01")
        assert h.comandos[-1] == "dispatch sendshortcut CTRL, Tab, address:0x55aa01"
    finally:
        h.cerrar()


def test_ipc_valida_parametros(hypr):
    ipc = HyprlandIPC(hypr.ruta)
    for malo in (0, 101, "2; exec rm", True):
        with pytest.raises(ValueError):
            ipc.ir_a_workspace(malo)
    with pytest.raises(ValueError):
        ipc.enviar_atajo(["CTRL"], "Tab", 'x" }) hl.dsp.exec_cmd("evil')
    with pytest.raises(ValueError):
        ipc.enviar_atajo(["CTRL"], "Return", "0x1")
    with pytest.raises(ValueError):
        ipc.enviar_atajo(["META"], "Tab", "0x1")


def test_socket_inexistente(tmp_path):
    from src.hyprland import ErrorHyprland
    ipc = HyprlandIPC(tmp_path / "no-existe.sock")
    assert not ipc.disponible
    with pytest.raises(ErrorHyprland):
        ipc.ventana_activa()


# --------------------------------------------------------------- Firefox

def test_es_firefox():
    assert es_firefox({"class": "firefox"}, ["firefox"])
    assert es_firefox({"class": "org.mozilla.firefox"}, ["firefox", "org.mozilla.firefox"])
    assert not es_firefox({"class": "kitty"}, ["firefox"])
    assert not es_firefox(None, ["firefox"])


def test_pestanas_se_envian_solo_a_firefox(hypr):
    ff = ControlFirefox(HyprlandIPC(hypr.ruta), ["firefox"])
    ff.cambiar_pestana(True)
    assert hypr.comandos[-1] == 'dispatch hl.dsp.send_shortcut({ mods = "CTRL", key = "Tab", window = "address:0x55aa01" })'
    ff.cambiar_pestana(False)
    assert 'mods = "CTRL SHIFT"' in hypr.comandos[-1]


def test_pestanas_rechazadas_si_no_es_firefox(hypr):
    hypr.activa = "kitty"
    ff = ControlFirefox(HyprlandIPC(hypr.ruta), ["firefox"])
    n = len(hypr.comandos)
    with pytest.raises(AccionRechazada):
        ff.cambiar_pestana(True)
    assert not any("send_shortcut" in c for c in hypr.comandos[n:])


# --------------------------------------------------------------- ejecutor

class YdotoolFalso:
    disponible = True

    def __init__(self):
        self.llamadas = []

    def scroll(self, n):
        self.llamadas.append(("scroll", n))

    def combinacion(self, nombre):
        self.llamadas.append(("tecla", nombre))


def test_ejecutor_workspace_y_scroll(hypr):
    y = YdotoolFalso()
    ej = Ejecutor(ConfigAcciones(), ipc=HyprlandIPC(hypr.ruta), ydotool=y)
    r = ej.ejecutar(Accion(TipoAccion.WORKSPACE_SIGUIENTE))
    assert r.estado == "EJECUTADO" and r.detalle == "1 → 2"
    hypr.ws_activo = 3
    r = ej.ejecutar(Accion(TipoAccion.WORKSPACE_SIGUIENTE))
    assert r.estado == "SIN CAMBIO"
    ej.ejecutar(Accion(TipoAccion.SCROLL_ABAJO, clics=3))
    ej.ejecutar(Accion(TipoAccion.SCROLL_ARRIBA, clics=99))
    assert y.llamadas == [("scroll", -3), ("scroll", 20)]


def test_ejecutor_rechaza_pestana_fuera_de_firefox(hypr):
    hypr.activa = "code"
    y = YdotoolFalso()
    ej = Ejecutor(ConfigAcciones(), ipc=HyprlandIPC(hypr.ruta), ydotool=y)
    r = ej.ejecutar(Accion(TipoAccion.PESTANA_SIGUIENTE))
    assert r.estado == "RECHAZADO" and "code" in r.detalle
    assert y.llamadas == []


def test_modo_simulacion_no_ejecuta(hypr):
    y = YdotoolFalso()
    ej = Ejecutor(ConfigAcciones(ejecutar=False), ipc=HyprlandIPC(hypr.ruta), ydotool=y)
    n = len(hypr.comandos)
    assert ej.ejecutar(Accion(TipoAccion.WORKSPACE_SIGUIENTE)).estado == "SIMULADO"
    assert ej.ejecutar(Accion(TipoAccion.SCROLL_ABAJO, clics=2)).estado == "SIMULADO"
    assert hypr.comandos[n:] == [] and y.llamadas == []


def test_hilo_ejecutor_procesa_y_se_detiene(hypr):
    resultados = []
    ev = threading.Event()

    def cb(r):
        resultados.append(r)
        ev.set()

    ej = Ejecutor(ConfigAcciones(), cb, ipc=HyprlandIPC(hypr.ruta), ydotool=YdotoolFalso())
    ej.iniciar()
    ej.encolar(Accion(TipoAccion.WORKSPACE_SIGUIENTE))
    assert ev.wait(2)
    ej.detener()
    assert resultados[0].estado == "EJECUTADO"
    assert not any(t.name == "ejecutor-acciones" for t in threading.enumerate())
