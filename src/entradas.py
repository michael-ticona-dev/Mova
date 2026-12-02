"""Simulación de entradas compatible con Wayland mediante ydotool.

ydotool inyecta eventos a través de /dev/uinput usando su demonio `ydotoold`
(que ya debe estar ejecutándose en la sesión: esta aplicación NO lo arranca
ni crea procesos persistentes). Solo se exponen operaciones concretas y
validadas: rueda del ratón, clic izquierdo y combinaciones de teclas de una
lista blanca.
"""

from __future__ import annotations

import logging
import os
import shutil
import stat
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)

# Códigos evdev (linux/input-event-codes.h)
KEY_LEFTCTRL = 29
KEY_LEFTSHIFT = 42
KEY_TAB = 15
COMBINACIONES = {
    "ctrl+tab": (KEY_LEFTCTRL, KEY_TAB),
    "ctrl+shift+tab": (KEY_LEFTCTRL, KEY_LEFTSHIFT, KEY_TAB),
}
MAX_CLICS = 20


class ErrorEntradas(RuntimeError):
    pass


def buscar_socket(preferido: str = "") -> Path | None:
    candidatos = [preferido, os.environ.get("YDOTOOL_SOCKET", "")]
    xdg = os.environ.get("XDG_RUNTIME_DIR")
    if xdg:
        candidatos.append(f"{xdg}/.ydotool_socket")
    candidatos.append("/tmp/.ydotool_socket")
    for c in candidatos:
        if c:
            p = Path(c)
            try:
                if stat.S_ISSOCK(p.stat().st_mode) and os.access(p, os.W_OK):
                    return p
            except OSError:
                continue
    return None


class Ydotool:
    def __init__(self, socket_preferido: str = ""):
        self.binario = shutil.which("ydotool")
        self.socket = buscar_socket(socket_preferido)

    @property
    def disponible(self) -> bool:
        return self.binario is not None and self.socket is not None

    def diagnostico(self) -> str:
        if self.binario is None:
            return "ydotool no instalado (pacman -S ydotool)"
        if self.socket is None:
            return "ydotoold no está en ejecución o su socket no es accesible"
        return f"ydotool OK (socket {self.socket})"

    def _ejecutar(self, args: list[str]) -> None:
        if not self.disponible:
            raise ErrorEntradas(self.diagnostico())
        env = dict(os.environ, YDOTOOL_SOCKET=str(self.socket))
        try:
            r = subprocess.run([self.binario, *args], env=env, capture_output=True,
                               text=True, timeout=2.0)
        except subprocess.TimeoutExpired as e:
            raise ErrorEntradas("ydotool no respondió") from e
        if r.returncode != 0:
            raise ErrorEntradas(f"ydotool: {(r.stderr or r.stdout).strip()[:200]}")
        # ydotool 1.x devuelve 0 aunque no conecte con el demonio; lo avisa por stderr.
        if "failed to connect" in (r.stderr or "").lower():
            raise ErrorEntradas(r.stderr.strip()[:200])

    def scroll(self, clics: int) -> None:
        """clics > 0: rueda hacia arriba; < 0: hacia abajo."""
        if not isinstance(clics, int) or isinstance(clics, bool) or clics == 0:
            raise ValueError(f"clics inválido: {clics!r}")
        clics = max(-MAX_CLICS, min(MAX_CLICS, clics))
        # ydotool 1.0.4: y positivo en la rueda = hacia arriba (angleDelta +120,
        # verificado con una ventana Qt de prueba).
        self._ejecutar(["mousemove", "--wheel", "--", "0", str(clics)])

    def clic_izquierdo(self) -> None:
        """Pulsar y soltar el botón izquierdo donde esté el cursor."""
        self._ejecutar(["click", "0xC0"])     # 0x40 = pulsar, 0x80 = soltar, botón 0 = izquierdo

    def combinacion(self, nombre: str) -> None:
        if nombre not in COMBINACIONES:
            raise ValueError(f"combinación no permitida: {nombre!r}")
        codigos = COMBINACIONES[nombre]
        secuencia = [f"{c}:1" for c in codigos] + [f"{c}:0" for c in reversed(codigos)]
        self._ejecutar(["key", "--key-delay", "8", *secuencia])
