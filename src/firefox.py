"""Cambio de pestañas de Firefox.

Antes de cada envío se consulta la ventana activa por IPC. Si no es Firefox,
la acción se rechaza: nunca se envía Ctrl+Tab a otra aplicación. El atajo se
entrega con `send_shortcut` dirigido a la dirección de esa ventana concreta;
si el dispatcher no existe se usa ydotool (solo tras la misma verificación).
"""

from __future__ import annotations

import logging

from .entradas import Ydotool
from .hyprland import ErrorHyprland, HyprlandIPC

log = logging.getLogger(__name__)


class AccionRechazada(RuntimeError):
    pass


def es_firefox(ventana: dict | None, clases: list[str]) -> bool:
    if not ventana:
        return False
    clases_l = {c.lower() for c in clases}
    return (str(ventana.get("class", "")).lower() in clases_l or
            str(ventana.get("initialClass", "")).lower() in clases_l)


class ControlFirefox:
    def __init__(self, ipc: HyprlandIPC, clases: list[str], ydotool: Ydotool | None = None):
        self.ipc = ipc
        self.clases = clases
        self.ydotool = ydotool

    def ventana_firefox_activa(self) -> dict | None:
        v = self.ipc.ventana_activa()
        return v if es_firefox(v, self.clases) else None

    def cambiar_pestana(self, siguiente: bool) -> str:
        v = self.ventana_firefox_activa()
        if v is None:
            activa = self.ipc.ventana_activa()
            nombre = activa.get("class", "?") if activa else "ninguna"
            raise AccionRechazada(f"la ventana activa no es Firefox ({nombre})")
        mods = ["CTRL"] if siguiente else ["CTRL", "SHIFT"]
        try:
            self.ipc.enviar_atajo(mods, "Tab", v["address"])
            return "send_shortcut"
        except ErrorHyprland as e:
            if self.ydotool is None or not self.ydotool.disponible:
                raise
            log.warning("send_shortcut falló (%s); se usa ydotool", e)
            # Volver a comprobar justo antes de teclear: el foco pudo cambiar.
            if self.ventana_firefox_activa() is None:
                raise AccionRechazada("Firefox dejó de ser la ventana activa") from e
            self.ydotool.combinacion("ctrl+tab" if siguiente else "ctrl+shift+tab")
            return "ydotool"
