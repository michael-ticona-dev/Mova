"""Detección de manos y landmarks con MediaPipe Hand Landmarker (CPU, modo VIDEO).

El modo VIDEO de MediaPipe hace seguimiento entre fotogramas (solo vuelve a
ejecutar el detector de palma cuando pierde la mano), lo que da landmarks más
estables y menos carga de CPU que detectar en cada imagen.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .configuracion import ConfigDeteccion

log = logging.getLogger(__name__)

# Índices de landmarks de MediaPipe
MUNECA = 0
PULGAR = (1, 2, 3, 4)        # CMC, MCP, IP, TIP
INDICE = (5, 6, 7, 8)        # MCP, PIP, DIP, TIP
MEDIO = (9, 10, 11, 12)
ANULAR = (13, 14, 15, 16)
MENIQUE = (17, 18, 19, 20)

CONEXIONES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


@dataclass
class Mano:
    puntos: np.ndarray          # (21, 3) en píxeles: x, y, z (z escalado como x)
    lateralidad: str            # "derecha" | "izquierda"
    puntuacion: float
    # Landmarks 3D "del mundo" de MediaPipe (metros, origen en el centro de la
    # mano). Conservan la forma real de la mano con cualquier orientación, así
    # que los ángulos de las articulaciones calculados sobre ellos no dependen
    # de cómo esté girada la mano respecto a la cámara.
    mundo: np.ndarray | None = None
    # Fracción de landmarks dentro del encuadre (1.0 = mano completa visible)
    dentro: float = 1.0

    @property
    def puntos_3d(self) -> np.ndarray:
        """Mejor representación 3D disponible para analizar la forma."""
        return self.mundo if self.mundo is not None else self.puntos

    @property
    def centro_palma(self) -> np.ndarray:
        """Centroide de muñeca y nudillos: punto estable que no depende de los dedos."""
        return self.puntos[[0, 5, 9, 13, 17], :2].mean(axis=0)

    @property
    def tamano_palma(self) -> float:
        """Longitud muñeca -> nudillo medio (px), con mínimo por la anchura de la palma
        para que no colapse cuando la mano se inclina."""
        p = self.puntos
        largo = float(np.linalg.norm(p[9, :2] - p[0, :2]))
        ancho = float(np.linalg.norm(p[17, :2] - p[5, :2]))
        # Con la mano inclinada hacia/desde la cámara la proyección 2D se acorta;
        # la componente z (misma escala que x) lo compensa en parte.
        largo_3d = float(np.linalg.norm(p[9] - p[0]))
        return max(largo, 0.85 * largo_3d, ancho * 1.25, 1.0)


# Módulos de MediaPipe que `import mediapipe` carga siempre pero esta
# aplicación no usa. drawing_utils importa matplotlib.pyplot: ~0,6 s de los
# ~0,8 s que tarda `import mediapipe`. Se cargan de forma diferida
# (importlib.util.LazyLoader): el módulo existe, pero su código solo se
# ejecuta si alguien llega a usar uno de sus atributos.
_MODULOS_DIFERIDOS = frozenset({
    "mediapipe.tasks.python.vision.drawing_utils",
    "mediapipe.tasks.python.vision.drawing_styles",
})


class _BuscadorDiferido:
    """Buscador de importación que envuelve en LazyLoader los módulos anteriores."""

    def find_spec(self, nombre, ruta=None, objetivo=None):
        if nombre not in _MODULOS_DIFERIDOS:
            return None
        import importlib.machinery
        import importlib.util
        spec = importlib.machinery.PathFinder.find_spec(nombre, ruta)
        if spec is not None and spec.loader is not None:
            spec.loader = importlib.util.LazyLoader(spec.loader)
        return spec


def importar_mediapipe():
    """Importa MediaPipe sin cargar lo que no se usa (ver _MODULOS_DIFERIDOS)."""
    import sys
    if "mediapipe" not in sys.modules:
        buscador = _BuscadorDiferido()
        sys.meta_path.insert(0, buscador)
        try:
            import mediapipe  # noqa: F401
        finally:
            sys.meta_path.remove(buscador)
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    return mp, BaseOptions, vision


def desactivar_gpu() -> bool:
    """Evita que MediaPipe cree un contexto EGL/OpenGL de la GPU (no lo usa:
    la inferencia es en CPU) y ahorra ~135 MB de RAM (controlador de la GPU,
    LLVM). libglvnd no encuentra ningún proveedor de EGL y MediaPipe sigue
    solo con CPU; los landmarks son idénticos (comprobado fotograma a
    fotograma). Debe llamarse antes de que nadie cargue EGL en el proceso:
    devuelve False si ya estaba cargado (entonces no tiene efecto)."""
    try:
        with open("/proc/self/maps", encoding="utf-8", errors="replace") as f:
            if "libEGL_" in f.read():
                return False
    except OSError:
        pass
    os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = os.devnull
    return True


class DetectorManos:
    def __init__(self, cfg: ConfigDeteccion, ruta_modelo: Path, sin_gpu: bool = True):
        if not ruta_modelo.exists():
            raise FileNotFoundError(
                f"Modelo no encontrado: {ruta_modelo}. Descárgalo con el comando del README.")
        if sin_gpu and "__EGL_VENDOR_LIBRARY_FILENAMES" not in os.environ and not desactivar_gpu():
            log.info("EGL ya estaba cargado en el proceso: MediaPipe creará su contexto GPU")
        # Importación diferida: MediaPipe tarda en cargarse.
        t0 = time.perf_counter()
        mp, BaseOptions, vision = importar_mediapipe()
        t_import = time.perf_counter() - t0

        self._mp = mp
        self.cfg = cfg
        self._rgb: np.ndarray | None = None
        opciones = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ruta_modelo),
                                     delegate=BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=cfg.max_manos,
            min_hand_detection_confidence=cfg.confianza_deteccion,
            min_hand_presence_confidence=cfg.confianza_presencia,
            min_tracking_confidence=cfg.confianza_seguimiento,
        )
        self._detector = vision.HandLandmarker.create_from_options(opciones)
        self._ultimo_ts = -1
        self.inferencia_ms = 0.0
        log.info("Hand Landmarker listo (CPU, modo VIDEO, %d manos): importación %.0f ms, modelo %.0f ms",
                 cfg.max_manos, t_import * 1000, (time.perf_counter() - t0 - t_import) * 1000)

    def detectar(self, frame_bgr: np.ndarray, t_ms: int) -> list[Mano]:
        # MediaPipe exige marcas de tiempo estrictamente crecientes.
        if t_ms <= self._ultimo_ts:
            t_ms = self._ultimo_ts + 1
        self._ultimo_ts = t_ms

        alto, ancho = frame_bgr.shape[:2]
        # Una única conversión de color; el buffer RGB se reutiliza entre fotogramas.
        if self._rgb is None or self._rgb.shape != frame_bgr.shape:
            self._rgb = np.empty_like(frame_bgr)
        cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB, dst=self._rgb)
        imagen = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=self._rgb)
        t0 = time.perf_counter()
        res = self._detector.detect_for_video(imagen, t_ms)
        self.inferencia_ms = (time.perf_counter() - t0) * 1000

        escala = np.array([ancho, alto, ancho], dtype=np.float64)
        mundos = res.hand_world_landmarks or [None] * len(res.hand_landmarks)
        manos: list[Mano] = []
        for lms, hand, wl in zip(res.hand_landmarks, res.handedness, mundos):
            norm = np.array([(lm.x, lm.y, lm.z) for lm in lms], dtype=np.float64)
            pts = norm * escala
            mundo = np.array([(lm.x, lm.y, lm.z) for lm in wl], dtype=np.float64) if wl else None
            # Margen pequeño: un landmark justo en el borde suele estar mal estimado.
            dentro = float(np.mean((norm[:, 0] > 0.01) & (norm[:, 0] < 0.99) &
                                   (norm[:, 1] > 0.01) & (norm[:, 1] < 0.99)))
            cat = hand[0]
            # MediaPipe asume imagen espejada (selfie); con espejo=True la etiqueta ya es la del usuario.
            lado = "derecha" if cat.category_name.lower() == "right" else "izquierda"
            if self.cfg.invertir_lateralidad:
                lado = "izquierda" if lado == "derecha" else "derecha"
            manos.append(Mano(puntos=pts, lateralidad=lado, puntuacion=float(cat.score),
                              mundo=mundo, dentro=dentro))
        return manos

    def cerrar(self) -> None:
        if self._detector is not None:
            self._detector.close()
            self._detector = None
            log.info("Hand Landmarker cerrado")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.cerrar()


def seleccionar_mano(manos: list[Mano], preferida: str, previa: np.ndarray | None) -> Mano | None:
    """Elige la mano a seguir: la preferida si está, y entre candidatas la más
    cercana a la seguida en el fotograma anterior (continuidad) o la más grande."""
    if not manos:
        return None
    candidatas = manos
    if preferida in ("derecha", "izquierda"):
        candidatas = [m for m in manos if m.lateralidad == preferida]
        if not candidatas:
            return None
    if previa is not None and len(candidatas) > 1:
        return min(candidatas, key=lambda m: float(np.linalg.norm(m.centro_palma - previa)))
    return max(candidatas, key=lambda m: m.tamano_palma)
