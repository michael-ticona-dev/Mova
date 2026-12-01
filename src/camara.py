"""Captura de vídeo con OpenCV (V4L2). La cámara solo está abierta dentro de
un bloque `with` o entre abrir()/liberar(); liberar() es idempotente.

Captura asíncrona (`iniciar_captura`): un hilo lee la cámara sin parar y
guarda solo el fotograma más reciente. El procesamiento toma siempre el
último (los antiguos se descartan) y la espera de la cámara (~33 ms a 30 FPS)
se solapa con la inferencia del fotograma anterior en lugar de sumarse.
"""

from __future__ import annotations

import fcntl
import logging
import os
import struct
import threading
import time

import cv2
import numpy as np

from .configuracion import ConfigCamara

log = logging.getLogger(__name__)


class ErrorCamara(RuntimeError):
    pass


# --------------------------------------------------------------- V4L2 (ioctl)
# OpenCV no expone todos los controles UVC; los que hacen falta se leen y
# escriben directamente con VIDIOC_G_CTRL / VIDIOC_S_CTRL (struct v4l2_control
# = {u32 id; s32 value}), sin dependencias externas.
_VIDIOC_G_CTRL = 0xC008561B
_VIDIOC_S_CTRL = 0xC008561C
CID_FPS_DINAMICOS = 0x009A0903      # V4L2_CID_EXPOSURE_AUTO_PRIORITY («exposure_dynamic_framerate»)


def leer_control(dispositivo: str, cid: int) -> int | None:
    """Valor de un control V4L2, o None si la cámara no lo tiene."""
    try:
        fd = os.open(dispositivo, os.O_RDWR | os.O_NONBLOCK)
    except OSError:
        return None
    try:
        buf = fcntl.ioctl(fd, _VIDIOC_G_CTRL, struct.pack("Ii", cid, 0))
        return struct.unpack("Ii", buf)[1]
    except OSError:
        return None
    finally:
        os.close(fd)


def escribir_control(dispositivo: str, cid: int, valor: int) -> bool:
    try:
        fd = os.open(dispositivo, os.O_RDWR | os.O_NONBLOCK)
    except OSError:
        return False
    try:
        fcntl.ioctl(fd, _VIDIOC_S_CTRL, struct.pack("Ii", cid, valor))
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


class Camara:
    def __init__(self, cfg: ConfigCamara):
        self.cfg = cfg
        self._cap: cv2.VideoCapture | None = None
        self.resolucion = (0, 0)
        self.fps_reportado = 0.0
        # Captura asíncrona
        self._hilo: threading.Thread | None = None
        self._parar = threading.Event()
        self._cond = threading.Condition()
        self._ultimo: tuple[np.ndarray, float, int] | None = None   # (frame, t_captura, n)
        self._n = 0
        self._consumido = 0
        self.fps_captura = 0.0
        self.descartados = 0
        self._controles_previos: dict[int, int] = {}   # para restaurarlos al liberar
        self._jpeg_crudo = False                        # MJPEG decodificado con cv2.imdecode
        # Modo reposo: decodificar solo 1 de cada `diezmado` fotogramas. Los
        # demás se leen del driver (grab, sin decodificar) para que el
        # siguiente siga siendo el más reciente. 1 = todos.
        self.diezmado = 1

    @property
    def abierta(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def abrir(self) -> None:
        if self.abierta:
            return
        dispositivo = f"/dev/video{self.cfg.indice}"
        if not os.path.exists(dispositivo):
            raise ErrorCamara(f"No existe {dispositivo}")
        if not os.access(dispositivo, os.R_OK | os.W_OK):
            raise ErrorCamara(f"Sin permisos sobre {dispositivo} (¿grupo 'video'?)")

        cap = cv2.VideoCapture(self.cfg.indice, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            raise ErrorCamara(f"OpenCV no pudo abrir {dispositivo} (¿la usa otra aplicación?)")
        if self.cfg.formato:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.cfg.formato))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.ancho)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.alto)
        cap.set(cv2.CAP_PROP_FPS, self.cfg.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # menos latencia
        # MJPEG: la conversión interna del backend V4L2 de OpenCV es lenta (a
        # 1280x720 limita la captura a ~22-24 FPS aunque la cámara dé 30). Se
        # pide el JPEG sin convertir y se decodifica con cv2.imdecode
        # (libjpeg-turbo, ~3 ms a 720p). Si el backend no lo admite, se vuelve
        # a la conversión normal (ver _decodificar).
        self._jpeg_crudo = (self.cfg.formato == "MJPG"
                            and bool(cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)))

        # Primer fotograma: algunas cámaras tardan en arrancar.
        inicio = time.monotonic()
        frame = None
        while time.monotonic() - inicio < 3.0:
            ok, crudo = cap.read()
            frame = self._decodificar(cap, crudo) if ok else None
            if frame is not None:
                break
            time.sleep(0.05)
        if frame is None:
            cap.release()
            raise ErrorCamara(f"{dispositivo} abierta pero no entrega imágenes")

        self._cap = cap
        self.resolucion = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.fps_reportado = float(cap.get(cv2.CAP_PROP_FPS))
        log.info("Cámara %s abierta: %dx%d @ %.0f FPS", dispositivo, *self.resolucion, self.fps_reportado)
        if self.resolucion != (self.cfg.ancho, self.cfg.alto):
            log.warning("La cámara no admite %dx%d; usa %dx%d (v4l2-ctl --list-formats-ext muestra "
                        "las resoluciones disponibles)", self.cfg.ancho, self.cfg.alto, *self.resolucion)
        if self.cfg.fps_constante:
            self._fijar_control(dispositivo, CID_FPS_DINAMICOS, 0, "FPS constantes")

    def _fijar_control(self, dispositivo: str, cid: int, valor: int, nombre: str) -> None:
        previo = leer_control(dispositivo, cid)
        if previo is None:
            log.debug("La cámara no tiene el control %s", nombre)
            return
        if previo == valor:
            return
        if escribir_control(dispositivo, cid, valor):
            self._controles_previos.setdefault(cid, previo)
            log.info("Control de cámara: %s (antes %d, ahora %d)", nombre, previo, valor)

    def _restaurar_controles(self) -> None:
        dispositivo = f"/dev/video{self.cfg.indice}"
        for cid, valor in self._controles_previos.items():
            escribir_control(dispositivo, cid, valor)
        self._controles_previos.clear()

    def _decodificar(self, cap: cv2.VideoCapture, crudo: np.ndarray | None) -> np.ndarray | None:
        """Imagen BGR a partir de lo que entrega cap.read()."""
        if crudo is None:
            return None
        if not self._jpeg_crudo:
            return crudo
        if crudo.ndim == 3 and crudo.shape[2] == 3:
            return crudo                      # el backend ya entregó BGR
        img = cv2.imdecode(crudo.reshape(-1), cv2.IMREAD_COLOR)
        if img is None:
            # Datos que no son JPEG: se desactiva el modo crudo y se sigue con la
            # conversión del backend a partir del siguiente fotograma.
            log.warning("La cámara no entrega JPEG sin convertir; se usa la conversión de OpenCV")
            self._jpeg_crudo = False
            cap.set(cv2.CAP_PROP_CONVERT_RGB, 1)
        return img

    def leer(self) -> np.ndarray | None:
        """Devuelve un fotograma BGR (espejado si así se configura) o None."""
        if not self.abierta:
            return None
        ok, crudo = self._cap.read()
        frame = self._decodificar(self._cap, crudo) if ok else None
        if frame is None:
            return None
        if self.cfg.espejo:
            frame = cv2.flip(frame, 1)
        return frame

    # --------------------------------------------------------- captura asíncrona
    def iniciar_captura(self) -> None:
        """Abre la cámara (si hace falta) y arranca el hilo de captura."""
        self.abrir()
        if self._hilo is not None and self._hilo.is_alive():
            return
        self._parar.clear()
        self._ultimo = None
        self._hilo = threading.Thread(target=self._bucle_captura, name="captura", daemon=True)
        self._hilo.start()

    def _bucle_captura(self) -> None:
        t_prev = None
        fallos = 0
        leidos = 0
        while not self._parar.is_set():
            cap = self._cap
            if cap is None:
                break
            leidos += 1
            if self.diezmado > 1 and leidos % self.diezmado:
                # Reposo: se vacía el búfer del driver sin decodificar (barato).
                if not cap.grab():
                    fallos += 1
                    if fallos > 30:
                        log.warning("La cámara dejó de entregar imágenes")
                        break
                    time.sleep(0.01)
                continue
            ok, crudo = cap.read()
            t = time.monotonic()
            frame = self._decodificar(cap, crudo) if ok else None
            if frame is None:
                fallos += 1
                if fallos > 30:
                    log.warning("La cámara dejó de entregar imágenes")
                    break
                time.sleep(0.01)
                continue
            fallos = 0
            if self.cfg.espejo:
                frame = cv2.flip(frame, 1)
            if t_prev is not None and t > t_prev:
                inst = self.diezmado / (t - t_prev)      # FPS de la CÁMARA, no los decodificados
                self.fps_captura = inst if not self.fps_captura else 0.9 * self.fps_captura + 0.1 * inst
            t_prev = t
            with self._cond:
                if self._ultimo is not None and self._ultimo[2] > self._consumido:
                    self.descartados += 1     # el anterior nunca llegó a procesarse
                self._n += 1
                self._ultimo = (frame, t, self._n)
                self._cond.notify_all()
        with self._cond:
            self._cond.notify_all()

    @property
    def capturando(self) -> bool:
        return self._hilo is not None and self._hilo.is_alive()

    def ultimo(self, desde: int, timeout: float = 0.2) -> tuple[np.ndarray, float, int] | None:
        """Espera un fotograma más nuevo que `desde` y devuelve el más reciente
        (frame BGR, instante de captura, número). None si no llega a tiempo."""
        with self._cond:
            if self._ultimo is None or self._ultimo[2] <= desde:
                self._cond.wait_for(lambda: (self._ultimo is not None and self._ultimo[2] > desde)
                                    or self._parar.is_set() or not self.capturando, timeout)
            if self._ultimo is None or self._ultimo[2] <= desde:
                return None
            self._consumido = self._ultimo[2]
            return self._ultimo

    def _detener_captura(self) -> None:
        self._parar.set()
        if self._hilo is not None:
            self._hilo.join(timeout=2.0)
            if self._hilo.is_alive():
                log.error("El hilo de captura no terminó a tiempo")
        self._hilo = None
        self._ultimo = None

    def liberar(self) -> None:
        self._detener_captura()
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None
                self._restaurar_controles()
                log.info("Cámara liberada")

    def __enter__(self) -> "Camara":
        self.abrir()
        return self

    def __exit__(self, *exc) -> None:
        self.liberar()

    def __del__(self):  # red de seguridad
        try:
            self.liberar()
        except Exception:
            pass
