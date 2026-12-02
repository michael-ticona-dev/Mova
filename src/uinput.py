"""Rueda de alta resolución y clic izquierdo mediante un dispositivo uinput propio.

Por qué: ydotoold solo anuncia REL_WHEEL (clics enteros). Un clic de rueda
desplaza de golpe ~3 líneas, y a 30 FPS eso se percibe como tirones. Un
dispositivo con REL_WHEEL_HI_RES permite enviar fracciones de clic (1/120)
a 120 Hz: libinput -> Hyprland -> wl_pointer.axis_value120, y el navegador
desplaza píxel a píxel, como con un touchpad.

Ciclo de vida: el dispositivo existe solo mientras el descriptor está
abierto. cerrar() lo destruye y, si el proceso muere, el kernel lo elimina
igualmente. No se crea ningún servicio ni proceso. Solo se emiten eventos
de rueda: el dispositivo anuncia ejes X/Y y botones solo para que udev lo
clasifique como ratón (si no, libinput lo ignora). Botones: solo el clic
izquierdo del gesto de pinza (pulsar + soltar, nunca se queda pulsado). El
movimiento del cursor no pasa por aquí (lo hace Hyprland por IPC).
"""

from __future__ import annotations

import fcntl
import logging
import os
import struct
import threading
import time

log = logging.getLogger(__name__)

RUTA = "/dev/uinput"

# linux/input-event-codes.h
EV_SYN, EV_KEY, EV_REL = 0x00, 0x01, 0x02
SYN_REPORT = 0
REL_X, REL_Y, REL_HWHEEL, REL_WHEEL = 0x00, 0x01, 0x06, 0x08
REL_WHEEL_HI_RES, REL_HWHEEL_HI_RES = 0x0B, 0x0C
BTN_LEFT, BTN_RIGHT, BTN_MIDDLE = 0x110, 0x111, 0x112
UNIDADES_CLIC = 120

# linux/uinput.h (ioctl)
UI_SET_EVBIT = 0x40045564
UI_SET_KEYBIT = 0x40045565
UI_SET_RELBIT = 0x40045566
UI_DEV_CREATE = 0x5501
UI_DEV_DESTROY = 0x5502

_EVENTO = struct.Struct("llHHi")    # struct input_event (timeval + type + code + value)
MAX_UNIDADES_EVENTO = 20 * UNIDADES_CLIC


class ErrorUinput(RuntimeError):
    pass


def _dispositivo_usuario(nombre: str) -> bytes:
    """struct uinput_user_dev: name[80], input_id, ff_effects_max, abs[4][64]."""
    n = nombre.encode()[:79].ljust(80, b"\0")
    ident = struct.pack("HHHH", 0x06, 0x1209, 0x6E57, 1)   # BUS_VIRTUAL, ids de prueba
    return n + ident + struct.pack("I", 0) + bytes(4 * 64 * 4)


class DispositivoVirtual:
    def __init__(self, nombre: str = "gestos-hyprland rueda virtual"):
        self.nombre = nombre
        self._fd: int | None = None
        # La rueda (hilo de salida) y el clic (hilo del ejecutor) pueden
        # abrirlo a la vez: un solo dispositivo.
        self._lock_apertura = threading.Lock()

    @property
    def disponible(self) -> bool:
        return os.access(RUTA, os.W_OK)

    @property
    def abierto(self) -> bool:
        return self._fd is not None

    def abrir(self) -> None:
        with self._lock_apertura:
            self._abrir()

    def _abrir(self) -> None:
        if self._fd is not None:
            return
        try:
            fd = os.open(RUTA, os.O_WRONLY | os.O_NONBLOCK)
        except OSError as e:
            raise ErrorUinput(f"no se pudo abrir {RUTA}: {e}") from e
        try:
            fcntl.ioctl(fd, UI_SET_EVBIT, EV_KEY)
            fcntl.ioctl(fd, UI_SET_EVBIT, EV_REL)
            for b in (BTN_LEFT, BTN_RIGHT, BTN_MIDDLE):
                fcntl.ioctl(fd, UI_SET_KEYBIT, b)
            for r in (REL_X, REL_Y, REL_WHEEL, REL_HWHEEL, REL_WHEEL_HI_RES, REL_HWHEEL_HI_RES):
                fcntl.ioctl(fd, UI_SET_RELBIT, r)
            os.write(fd, _dispositivo_usuario(self.nombre))
            fcntl.ioctl(fd, UI_DEV_CREATE)
        except OSError as e:
            os.close(fd)
            raise ErrorUinput(f"no se pudo crear el dispositivo uinput: {e}") from e
        self._fd = fd
        self._resto = 0           # unidades hi-res aún no convertidas en clic clásico
        log.info("Rueda virtual de alta resolución creada (%s)", self.nombre)

    def _escribir(self, eventos: list[tuple[int, int, int]]) -> None:
        if self._fd is None:
            raise ErrorUinput("dispositivo cerrado")
        t = time.time()
        seg, us = int(t), int((t % 1) * 1e6)
        datos = b"".join(_EVENTO.pack(seg, us, ty, co, va) for ty, co, va in eventos)
        try:
            os.write(self._fd, datos)
        except OSError as e:
            raise ErrorUinput(f"uinput: {e}") from e

    def rueda(self, unidades: int) -> None:
        """unidades en 1/120 de clic; > 0 = rueda hacia arriba (contenido sube).
        Como un ratón hi-res real, también emite REL_WHEEL al completar un clic."""
        if not isinstance(unidades, int) or isinstance(unidades, bool):
            raise ValueError(f"unidades inválidas: {unidades!r}")
        unidades = max(-MAX_UNIDADES_EVENTO, min(MAX_UNIDADES_EVENTO, unidades))
        if unidades == 0:
            return
        eventos = [(EV_REL, REL_WHEEL_HI_RES, unidades)]
        self._resto += unidades
        clics = int(self._resto / UNIDADES_CLIC)
        if clics:
            self._resto -= clics * UNIDADES_CLIC
            eventos.append((EV_REL, REL_WHEEL, clics))
        eventos.append((EV_SYN, SYN_REPORT, 0))
        self._escribir(eventos)

    def clic(self, pausa_s: float = 0.012) -> None:
        """Clic izquierdo (pulsar y soltar) en la posición actual del cursor.
        La breve pausa entre ambos imita a un ratón real (algunas aplicaciones
        ignoran una pulsación de 0 ms). Siempre se suelta, aunque falle algo."""
        self._escribir([(EV_KEY, BTN_LEFT, 1), (EV_SYN, SYN_REPORT, 0)])
        try:
            time.sleep(pausa_s)
        finally:
            self._escribir([(EV_KEY, BTN_LEFT, 0), (EV_SYN, SYN_REPORT, 0)])

    def sincronizar(self) -> None:
        """Solo SYN_REPORT (sin efecto). Útil para medir el coste de un envío."""
        self._escribir([(EV_SYN, SYN_REPORT, 0)])

    def cerrar(self) -> None:
        fd, self._fd = self._fd, None
        if fd is None:
            return
        try:
            fcntl.ioctl(fd, UI_DEV_DESTROY)
        except OSError:
            pass
        finally:
            os.close(fd)
            log.info("Rueda virtual destruida")

    def __del__(self):  # red de seguridad
        try:
            self.cerrar()
        except Exception:
            pass
