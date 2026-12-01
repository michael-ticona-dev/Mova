"""Cliente del IPC de Hyprland (socket UNIX `.socket.sock`).

Se habla directamente con el socket (sin lanzar `hyprctl` por cada acción).
Soporta la sintaxis de dispatch Lua (Hyprland >= 0.55, `hl.dsp.*`) y la
clásica; se detecta automáticamente con un dispatcher inofensivo (no_op).
Solo se generan comandos a partir de valores validados (enteros, direcciones
hexadecimales y teclas de una lista blanca): nunca texto arbitrario.
"""

from __future__ import annotations

import json
import logging
import os
import re
import socket
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

RE_DIRECCION = re.compile(r"^0x[0-9a-fA-F]{1,16}$")
TECLAS_PERMITIDAS = {"Tab"}
MODIFICADORES_PERMITIDOS = {"CTRL", "SHIFT", "ALT", "SUPER"}


class ErrorHyprland(RuntimeError):
    pass


def ruta_socket_por_defecto() -> Path | None:
    firma = os.environ.get("HYPRLAND_INSTANCE_SIGNATURE")
    if not firma:
        return None
    candidatos = []
    xdg = os.environ.get("XDG_RUNTIME_DIR")
    if xdg:
        candidatos.append(Path(xdg) / "hypr" / firma / ".socket.sock")
    candidatos.append(Path("/tmp/hypr") / firma / ".socket.sock")
    for c in candidatos:
        if c.exists():
            return c
    return None


def _cadena_lua(texto: str) -> str:
    """Literal de cadena Lua seguro."""
    limpio = "".join(ch for ch in texto if ch.isprintable())
    return '"' + limpio.replace("\\", "\\\\").replace('"', '\\"') + '"'


def calcular_workspace_destino(actual: int, existentes: list[int], paso: int, *,
                               ciclico: bool = False, crear: bool = False,
                               maximo: int = 10) -> int | None:
    """Workspace al que ir desde `actual` en la dirección `paso` (+1 / -1).
    Solo considera workspaces normales (id > 0). Devuelve None si no hay destino."""
    if paso not in (1, -1):
        raise ValueError("paso debe ser +1 o -1")
    ids = sorted({w for w in existentes if 0 < w <= maximo} | ({actual} if actual > 0 else set()))
    if actual <= 0:          # en un workspace especial: no navegar
        return None
    if paso > 0:
        mayores = [w for w in ids if w > actual]
        if mayores:
            return mayores[0]
        if crear and actual < maximo:
            return actual + 1
        if ciclico and len(ids) > 1:
            return ids[0]
        return None
    menores = [w for w in ids if w < actual]
    if menores:
        return menores[-1]
    if crear and actual > 1:
        return actual - 1
    if ciclico and len(ids) > 1:
        return ids[-1]
    return None


class HyprlandIPC:
    def __init__(self, ruta_socket: Path | str | None = None, timeout: float = 1.0):
        self.ruta = Path(ruta_socket) if ruta_socket else ruta_socket_por_defecto()
        self.timeout = timeout
        self._lua: bool | None = None

    @property
    def disponible(self) -> bool:
        return self.ruta is not None and self.ruta.exists()

    def comando(self, cmd: str) -> str:
        if not self.disponible:
            raise ErrorHyprland("Socket de Hyprland no disponible (¿estás en una sesión Hyprland?)")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(self.timeout)
            try:
                s.connect(str(self.ruta))
                s.sendall(cmd.encode())
                partes = []
                while True:
                    d = s.recv(65536)
                    if not d:
                        break
                    partes.append(d)
            except OSError as e:
                raise ErrorHyprland(f"IPC: {e}") from e
        return b"".join(partes).decode(errors="replace")

    def consulta(self, nombre: str) -> Any:
        texto = self.comando(f"j/{nombre}")
        try:
            return json.loads(texto)
        except json.JSONDecodeError as e:
            raise ErrorHyprland(f"Respuesta no JSON para {nombre}: {texto[:120]}") from e

    # ---------------------------------------------------------------- consultas
    def version(self) -> str:
        return str(self.consulta("version").get("version", "?"))

    def ventana_activa(self) -> dict | None:
        v = self.consulta("activewindow")
        return v if isinstance(v, dict) and v.get("address") else None

    def workspaces(self) -> list[dict]:
        return list(self.consulta("workspaces"))

    def workspace_activo(self) -> dict:
        return dict(self.consulta("activeworkspace"))

    @property
    def usa_lua(self) -> bool:
        if self._lua is None:
            r = self.comando("dispatch hl.dsp.no_op()").strip()
            self._lua = r == "ok"
            log.info("Hyprland: sintaxis de dispatch %s", "Lua" if self._lua else "clásica")
        return self._lua

    # --------------------------------------------------------------- acciones
    def _dispatch(self, lua: str, clasico: str) -> None:
        cmd = f"dispatch {lua}" if self.usa_lua else f"dispatch {clasico}"
        r = self.comando(cmd).strip()
        if r != "ok":
            raise ErrorHyprland(f"'{cmd}' -> {r.splitlines()[0] if r else 'sin respuesta'}")

    def ir_a_workspace(self, ident: int) -> None:
        if not isinstance(ident, int) or isinstance(ident, bool) or not 1 <= ident <= 100:
            raise ValueError(f"workspace inválido: {ident!r}")
        self._dispatch(f"hl.dsp.focus({{ workspace = {ident} }})", f"workspace {ident}")

    def enviar_atajo(self, mods: list[str], tecla: str, direccion: str) -> None:
        """Envía un atajo SOLO a la ventana indicada (no al foco global)."""
        if tecla not in TECLAS_PERMITIDAS:
            raise ValueError(f"tecla no permitida: {tecla!r}")
        if not mods or any(m not in MODIFICADORES_PERMITIDOS for m in mods):
            raise ValueError(f"modificadores no permitidos: {mods!r}")
        if not RE_DIRECCION.match(direccion):
            raise ValueError(f"dirección de ventana inválida: {direccion!r}")
        m = " ".join(mods)
        self._dispatch(
            f'hl.dsp.send_shortcut({{ mods = "{m}", key = "{tecla}", window = "address:{direccion}" }})',
            f"sendshortcut {m}, {tecla}, address:{direccion}",
        )

    def mover_cursor(self, x: int, y: int) -> None:
        """Coloca el cursor en coordenadas globales del layout (px lógicos)."""
        for v in (x, y):
            if not isinstance(v, int) or isinstance(v, bool) or not -100000 <= v <= 100000:
                raise ValueError(f"coordenada inválida: {v!r}")
        self._dispatch(f"hl.dsp.cursor.move({{ x = {x}, y = {y} }})", f"movecursor {x} {y}")

    def posicion_cursor(self) -> tuple[float, float] | None:
        p = self.consulta("cursorpos")
        if isinstance(p, dict) and "x" in p and "y" in p:
            return float(p["x"]), float(p["y"])
        return None

    def pantalla_activa(self):
        """Geometría lógica (posición y tamaño en el layout) del monitor enfocado."""
        from .puntero import Pantalla
        monitores = self.consulta("monitors")
        if not isinstance(monitores, list) or not monitores:
            return None
        m = next((m for m in monitores if m.get("focused")), monitores[0])
        escala = float(m.get("scale") or 1.0) or 1.0
        w, h = float(m["width"]) / escala, float(m["height"]) / escala
        if int(m.get("transform", 0)) % 2 == 1:      # girado 90/270°
            w, h = h, w
        return Pantalla(float(m.get("x", 0)), float(m.get("y", 0)), w, h)

    def notificar(self, texto: str, ms: int = 1500) -> None:
        ms = int(max(100, min(ms, 10000)))
        if self.usa_lua:
            r = self.comando(f"dispatch hl.notification.create({{ text = {_cadena_lua(texto)}, duration = {ms} }})")
        else:
            limpio = "".join(ch for ch in texto if ch.isprintable())
            r = self.comando(f"notify 1 {ms} 0 {limpio}")
        if r.strip() != "ok":
            log.debug("Notificación no mostrada: %s", r.strip())
