"""Comprobación del entorno: `python main.py --diagnostico`."""

from __future__ import annotations

import glob
import os
import platform
import sys

from .configuracion import Configuracion


def ejecutar(cfg: Configuracion, probar_camara: bool = True) -> bool:
    ok_total = True

    def fila(nombre: str, ok: bool | None, detalle: str) -> None:
        nonlocal ok_total
        marca = {True: "OK ", False: "ERR", None: "-- "}[ok]
        if ok is False:
            ok_total = False
        print(f"  [{marca}] {nombre:<22} {detalle}")

    print("GESTOS HYPRLAND · diagnóstico del entorno\n")
    fila("Python", sys.version_info >= (3, 10), f"{platform.python_version()} ({sys.executable})")
    fila("Entorno virtual", sys.prefix != sys.base_prefix, sys.prefix)

    try:
        import cv2
        fila("OpenCV", True, cv2.__version__)
    except Exception as e:
        fila("OpenCV", False, str(e))
    try:
        import mediapipe as mp
        fila("MediaPipe", True, mp.__version__)
    except Exception as e:
        fila("MediaPipe", False, str(e))
    try:
        import PySide6
        fila("PySide6", True, PySide6.__version__)
    except Exception as e:
        fila("PySide6", False, str(e))

    modelo = cfg.ruta_modelo()
    fila("Modelo de manos", modelo.exists(), str(modelo))

    dispositivos = sorted(glob.glob("/dev/video*"))
    dev = f"/dev/video{cfg.camara.indice}"
    acceso = os.access(dev, os.R_OK | os.W_OK)
    fila("Dispositivos vídeo", bool(dispositivos), ", ".join(dispositivos) or "ninguno")
    fila("Permiso cámara", acceso, f"{dev} {'accesible' if acceso else 'sin acceso'}")
    if probar_camara and acceso:
        from .camara import Camara, ErrorCamara
        try:
            with Camara(cfg.camara) as cam:
                f = cam.leer()
                fila("Captura", f is not None, f"{cam.resolucion[0]}x{cam.resolucion[1]} @ {cam.fps_reportado:.0f} FPS")
        except ErrorCamara as e:
            fila("Captura", False, str(e))

    from .hyprland import HyprlandIPC
    ipc = HyprlandIPC()
    if ipc.disponible:
        try:
            fila("Hyprland IPC", True, f"v{ipc.version()} · dispatch {'Lua' if ipc.usa_lua else 'clásico'}")
            ws = sorted(w["id"] for w in ipc.workspaces() if w["id"] > 0)
            fila("Workspaces", True, f"existentes {ws}, activo {ipc.workspace_activo().get('id')}")
            v = ipc.ventana_activa()
            fila("Ventana activa", None, f"{v.get('class')} · {v.get('title', '')[:40]}" if v else "ninguna")
        except Exception as e:
            fila("Hyprland IPC", False, str(e))
    else:
        fila("Hyprland IPC", False, "socket no encontrado (HYPRLAND_INSTANCE_SIGNATURE)")

    from .entradas import Ydotool
    y = Ydotool(cfg.acciones.ydotool_socket)
    from .uinput import RUTA, DispositivoVirtual
    hi = DispositivoVirtual().disponible
    fila("Rueda alta resolución", hi if cfg.scroll.alta_resolucion else None,
         f"{RUTA} {'accesible' if hi else 'sin acceso (se usarán clics enteros con ydotool)'}")
    fila("ydotool (scroll)", y.disponible or (hi and cfg.scroll.alta_resolucion), y.diagnostico())
    fila("Sesión", os.environ.get("XDG_SESSION_TYPE") == "wayland",
         f"{os.environ.get('XDG_SESSION_TYPE', '?')} · {os.environ.get('WAYLAND_DISPLAY', '?')}")

    print("\nResultado:", "todo listo" if ok_total else "hay problemas (ver ERR)")
    return ok_total
