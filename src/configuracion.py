"""Carga, validación y guardado de la configuración (config.json).

Todos los parámetros tienen valores predeterminados funcionales. Los valores
del archivo se fusionan sobre los predeterminados y se validan (tipo y rango);
un valor inválido se sustituye por el predeterminado y se registra un aviso.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import tempfile
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
RUTA_CONFIG = RAIZ_PROYECTO / "config.json"

MANOS_VALIDAS = ("cualquiera", "derecha", "izquierda")
MODOS_SCROLL = ("joystick", "gesto")
# Acción de cada borde del área de control. "auto" = la que corresponde al
# gesto, igual que un deslizamiento: mano abierta -> workspaces (horizontal) y
# scroll (vertical); dos dedos -> pestañas (horizontal).
ACCIONES_BORDE = ("auto", "ninguna", "workspace_siguiente", "workspace_anterior",
                  "scroll_arriba", "scroll_abajo", "pestana_siguiente", "pestana_anterior")
REFERENCIAS_AREA = ("palma", "indice")


@dataclass
class ConfigCamara:
    indice: int = 0
    # 16:9 = campo de visión COMPLETO del sensor. En muchas webcams (p. ej.
    # HP True Vision FHD) los modos 4:3 como 640x480 son un RECORTE central
    # del sensor 16:9 (~76 % del ancho): parece «más zoom». 1280x720 ve todo
    # el ancho y da a MediaPipe una mano más nítida cuando está lejos.
    ancho: int = 1280
    alto: int = 720
    fps: int = 30
    formato: str = "MJPG"          # MJPG da 30 FPS reales en la mayoría de webcams USB
    espejo: bool = True            # imagen tipo selfie: mover la mano a la derecha = derecha
    # Hilo de captura propio: siempre se procesa el fotograma más reciente y la
    # espera de la cámara se solapa con la inferencia del anterior.
    captura_asincrona: bool = True
    # FPS constantes: desactiva la bajada de FPS automática con poca luz
    # (control V4L2 «exposure_dynamic_framerate»). Con ella la cámara puede
    # bajar a ~15 FPS y alargar la exposición: los movimientos rápidos salen
    # movidos y MediaPipe pierde la mano. Se restaura el valor al cerrar.
    fps_constante: bool = True


@dataclass
class ConfigDeteccion:
    modelo: str = "models/hand_landmarker.task"
    max_manos: int = 1          # 1 = más rápido (con 2, MediaPipe busca palmas en cada fotograma)
    # Una sola mano por sesión: se fija la primera mano válida (y su lado) y se
    # ignora cualquier otra que aparezca. "Cambiar de mano" en la interfaz la libera.
    bloquear_mano: bool = True
    confianza_deteccion: float = 0.6
    confianza_presencia: float = 0.4
    confianza_seguimiento: float = 0.35   # bajo: mantiene el seguimiento con desenfoque
    mano_preferida: str = "cualquiera"   # cualquiera | derecha | izquierda
    invertir_lateralidad: bool = False   # por si la cámara ya entrega imagen espejada
    # FPS máximos de procesamiento (0 = tantos como entregue la cámara)
    fps_maximo: int = 0
    # Exigir el pulgar extendido para "mano abierta" (más estricto; el pulgar es
    # el dedo que peor se ve con la mano de costado)
    exigir_pulgar: bool = False
    # Fracción mínima de landmarks dentro del encuadre; por debajo la mano se
    # considera tapada/cortada y no se ejecuta ninguna acción
    visibilidad_minima: float = 0.85


@dataclass
class ConfigSeguimiento:
    # Filtro One Euro (coordenadas en píxeles)
    suavizado_min_cutoff: float = 1.2
    suavizado_beta: float = 0.01
    # Fotogramas consecutivos necesarios para aceptar un cambio de gesto
    frames_estabilizacion: int = 3
    # Tiempo sin mano tras el cual se reinicia todo el seguimiento
    tiempo_perdida_ms: int = 350
    # Mano quieta (abierta o dos dedos) durante este tiempo => navegación activada
    requiere_activacion: bool = True
    tiempo_activacion_ms: int = 200
    # Puño mantenido => pausa; mano abierta quieta mantenida => reanudar
    tiempo_pausa_ms: int = 700
    tiempo_reanudar_ms: int = 900
    # Pulgar arriba mantenido => confirmación
    tiempo_confirmacion_ms: int = 600
    # Un cambio de postura durante un scroll, o una lectura dudosa, debe durar
    # esto para interrumpir el gesto en curso (evita cortes por parpadeos)
    tiempo_gracia_gesto_ms: int = 250
    # Fotogramas seguidos de puño claro para BLOQUEAR (prioridad sobre todo)
    frames_bloqueo: int = 2
    # Tras perder la mano, durante este tiempo solo se acepta de nuevo cerca
    # de donde estaba (recuperación controlada); después, en cualquier sitio
    tiempo_recuperacion_ms: int = 1500


@dataclass
class ConfigMovimiento:
    sensibilidad_horizontal: float = 1.0
    sensibilidad_vertical: float = 1.0
    # Distancias en "palmas" (muñeca -> nudillo medio); independiente de la distancia a la cámara
    umbral_desplazamiento: float = 1.0
    velocidad_minima: float = 2.6         # palmas/s de pico para considerarlo deslizamiento
    duracion_maxima_ms: int = 700         # más lento que esto es deriva, no gesto
    relacion_eje: float = 1.6             # |dx| debe superar relacion_eje * |dy|
    velocidad_reposo: float = 0.8         # palmas/s por debajo = mano quieta
    tiempo_reposo_ms: int = 150           # quietud necesaria para volver a neutral
    cooldown_ms: int = 400                # mínimo entre dos acciones discretas
    radio_neutral: float = 1.0            # distancia al punto inicial para considerarlo de vuelta
    tiempo_reanclaje_ms: int = 1200       # quieto fuera del radio este tiempo => nuevo neutral


@dataclass
class ConfigScroll:
    modo: str = "joystick"        # joystick: continuo según desplazamiento; gesto: un golpe por deslizamiento
    velocidad: float = 12.0       # velocidad MÁXIMA (clics de rueda/s) a desplazamiento máximo
    zona_muerta: float = 0.5      # palmas sin scroll alrededor del centro
    rango: float = 1.2            # palmas desde la zona muerta hasta velocidad máxima
    # Forma de la curva desplazamiento -> velocidad (1 = lineal; >1 = más
    # control fino cerca de la zona muerta)
    curva: float = 1.5
    retardo_inicio_ms: int = 60   # mantener fuera de la zona muerta antes de empezar
    # Una vez iniciado, el scroll sigue hasta volver por debajo de
    # zona_muerta * histeresis (evita que se pare y arranque en el borde)
    histeresis: float = 0.6
    # Rampa de la velocidad real (clics/s²): arranque y frenada progresivos
    aceleracion: float = 45.0
    desaceleracion: float = 70.0
    # Rueda de alta resolución (1/120 de clic) con un dispositivo uinput propio
    # mientras la aplicación está abierta: desplazamiento continuo, sin saltos.
    # Si no es posible, se usan clics enteros con ydotool.
    alta_resolucion: bool = True
    clics_por_gesto: int = 5      # modo gesto
    # False: subir la mano (Y-) = scroll ABAJO, bajarla (Y+) = scroll ARRIBA.
    invertir: bool = False


@dataclass
class ConfigPuntero:
    # Área de la imagen (0..1, ya espejada) que se mapea a la pantalla completa.
    # La calibración la ajusta a tu recorrido cómodo.
    # (Con 1280x720 la imagen es más ancha: 0.257..0.741 equivale al mismo
    # recorrido físico que 0.18..0.82 en el recorte 4:3 de 640x480.)
    area_x_min: float = 0.257
    area_x_max: float = 0.741
    area_y_min: float = 0.15
    area_y_max: float = 0.75
    sensibilidad: float = 1.0       # >1: menos recorrido del dedo para cruzar la pantalla
    suavizado_ms: int = 35          # inercia de la interpolación (más = más suave, más retraso)
    zona_muerta_px: float = 4.0     # movimientos menores (en px de pantalla) se ignoran en reposo
    velocidad_maxima: float = 8000.0   # px/s
    aceleracion: float = 80000.0       # px/s²: limita arranques y frenadas bruscos
    # Filtro One Euro sobre la punta del índice (coordenadas normalizadas)
    filtro_min_cutoff: float = 0.7
    filtro_beta: float = 14.0
    frecuencia_hz: int = 120        # actualizaciones del puntero por segundo
    # Seguimiento de la velocidad del objetivo entre fotogramas (0 = desactivado,
    # 1 = completo): el cursor continúa a la velocidad del dedo durante, como
    # mucho, un intervalo de fotograma en vez de esperar al siguiente. Quita el
    # retraso del muelle y el avance «a saltos» de 30 Hz; en reposo no actúa.
    prediccion: float = 0.5
    invertir_x: bool = False        # por si el movimiento horizontal sale al revés


@dataclass
class ConfigCalibracion:
    fecha: str = ""                 # vacío = sin calibrar
    ruido_palma: float = 0.0        # palmas (desviación en reposo)
    ruido_indice: float = 0.0       # fracción de la imagen
    velocidad_pico: float = 0.0     # palmas/s típicas de tus deslizamientos
    recorrido: float = 0.0          # palmas típicas de tus deslizamientos


@dataclass
class ConfigGestos:
    workspaces: bool = True
    scroll: bool = True
    pestanas_firefox: bool = True
    puntero: bool = True
    # Mantener el puño más de tiempo_pausa_ms deja los gestos en pausa hasta
    # mostrar la mano abierta quieta. Desactivado: el puño es un bloqueo
    # mientras se mantiene (prioridad sobre todo).
    pausa_puno: bool = False
    confirmacion_pulgar: bool = True
    # Índice + pulgar: juntar las puntas = clic izquierdo (ver ConfigClic)
    clic_pinza: bool = True


@dataclass
class ConfigClic:
    """Clic de pinza: con la postura del puntero, juntar las puntas del índice
    y del pulgar hace UN clic izquierdo. Distancias en longitudes de palma
    (muñeca -> nudillo medio): valen igual con la mano cerca o lejos."""
    # Histéresis relativa (ver clic.py): clic cuando la distancia BAJA
    # `recorrido` desde donde estaba y queda por debajo de `umbral_cierre`
    # (margen de proximidad: no hace falta que se toquen); rearme cuando SUBE
    # `recorrido_rearme` desde su mínimo o supera `umbral_apertura`.
    # `sensibilidad` (1 = valores de abajo) lo ajusta todo con un solo número:
    # 1,3 = umbral de cierre ×1,3 y recorridos ÷1,3 (más fácil); 0,8 = más
    # exigente. El detector usa siempre las propiedades `cierre`, `apertura`,
    # `paso` y `paso_rearme`, que ya la aplican.
    sensibilidad: float = 1.0
    umbral_cierre: float = 0.35
    umbral_apertura: float = 0.50
    recorrido: float = 0.12
    recorrido_rearme: float = 0.15
    confirmacion_ms: int = 0        # cerradas al menos este tiempo (0 = primer fotograma)
    liberacion_ms: int = 60         # reabiertas al menos este tiempo para rearmar
    cooldown_ms: int = 200          # mínimo entre dos clics

    @property
    def cierre(self) -> float:
        return self.umbral_cierre * self.sensibilidad

    @property
    def apertura(self) -> float:
        return self.umbral_apertura + self.cierre - self.umbral_cierre

    @property
    def paso(self) -> float:
        return self.recorrido / self.sensibilidad

    @property
    def paso_rearme(self) -> float:
        return self.recorrido_rearme / self.sensibilidad


@dataclass
class ConfigAcciones:
    ejecutar: bool = True                 # False = solo reconocer (modo simulación)
    clases_firefox: list = field(default_factory=lambda: ["firefox", "org.mozilla.firefox"])
    workspace_ciclico: bool = False       # al llegar al último, volver al primero
    workspace_crear_nuevos: bool = False  # permitir ir a current+1 aunque no exista
    workspace_maximo: int = 10
    notificar_confirmacion: bool = True   # notificación de Hyprland al confirmar
    ydotool_socket: str = ""              # vacío = autodetectar


@dataclass
class ConfigInterfaz:
    mostrar_landmarks: bool = True
    mostrar_guias: bool = True
    # Ancho de la vista previa (px). La detección usa la resolución completa
    # de la cámara; el vídeo se reduce a este ancho solo para dibujar y
    # mostrar (menos trabajo por fotograma). 0 = sin reducir.
    ancho_vista: int = 854


@dataclass
class ConfigAreaControl:
    """Área de control (fracciones 0..1 de la imagen ya espejada). Mientras el
    punto de referencia está dentro, los gestos funcionan como siempre; al
    CRUZAR un borde se ejecuta UNA vez la acción de ese borde. Para volver a
    disparar hay que volver a entrar."""
    activa: bool = True
    x_min: float = 0.25
    x_max: float = 0.75
    y_min: float = 0.15
    y_max: float = 0.85
    referencia: str = "palma"       # palma (centro de la palma) | indice (punta del índice)
    # Histéresis: se considera fuera al pasar el borde por este margen y
    # dentro al volver a entrar este margen (fracción de la imagen).
    margen: float = 0.02
    cooldown_ms: int = 700          # mínimo entre dos acciones de borde
    # El punto debe seguir fuera (y la mano visible) este tiempo para que el
    # cruce cuente: retirar la mano del encuadre bajándola no dispara nada.
    confirmacion_ms: int = 120
    izquierda: str = "auto"
    derecha: str = "auto"
    arriba: str = "auto"
    abajo: str = "auto"


@dataclass
class ConfigRendimiento:
    # Hilos de OpenCV (conversión de color, JPEG, espejo, reescalado). Con
    # imágenes de este tamaño, el reparto en 12 hilos cuesta más (despertarlos
    # en cada operación) de lo que ahorra: con 1 hilo el proceso usa ~1/3
    # menos CPU con los mismos FPS (medido).
    hilos_opencv: int = 1
    # MediaPipe crea un contexto OpenGL/EGL de la GPU aunque la inferencia es
    # en CPU. Cargarlo cuesta ~135 MB de RAM y no se usa (landmarks idénticos
    # con y sin él, medido). True = no cargarlo.
    sin_gpu: bool = True
    # Sin ninguna mano durante `reposo_tras_ms`, se procesan como mucho estos
    # FPS (y la cámara decodifica solo los fotogramas que se van a usar).
    # Al aparecer una mano se vuelve en el acto a los FPS completos. 0 = nunca.
    fps_reposo: int = 15
    reposo_tras_ms: int = 2000


@dataclass
class Configuracion:
    camara: ConfigCamara = field(default_factory=ConfigCamara)
    deteccion: ConfigDeteccion = field(default_factory=ConfigDeteccion)
    seguimiento: ConfigSeguimiento = field(default_factory=ConfigSeguimiento)
    movimiento: ConfigMovimiento = field(default_factory=ConfigMovimiento)
    scroll: ConfigScroll = field(default_factory=ConfigScroll)
    puntero: ConfigPuntero = field(default_factory=ConfigPuntero)
    gestos: ConfigGestos = field(default_factory=ConfigGestos)
    clic: ConfigClic = field(default_factory=ConfigClic)
    acciones: ConfigAcciones = field(default_factory=ConfigAcciones)
    interfaz: ConfigInterfaz = field(default_factory=ConfigInterfaz)
    calibracion: ConfigCalibracion = field(default_factory=ConfigCalibracion)
    area_control: ConfigAreaControl = field(default_factory=ConfigAreaControl)
    rendimiento: ConfigRendimiento = field(default_factory=ConfigRendimiento)

    def a_dict(self) -> dict:
        return asdict(self)

    def ruta_modelo(self) -> Path:
        p = Path(self.deteccion.modelo)
        return p if p.is_absolute() else RAIZ_PROYECTO / p


# Rangos válidos (mín, máx) para valores numéricos.
RANGOS: dict[str, tuple[float, float]] = {
    "camara.indice": (0, 63),
    "camara.ancho": (160, 3840),
    "camara.alto": (120, 2160),
    "camara.fps": (5, 120),
    "deteccion.max_manos": (1, 4),
    "deteccion.confianza_deteccion": (0.1, 1.0),
    "deteccion.confianza_presencia": (0.1, 1.0),
    "deteccion.confianza_seguimiento": (0.1, 1.0),
    "seguimiento.suavizado_min_cutoff": (0.01, 20.0),
    "seguimiento.suavizado_beta": (0.0, 5.0),
    "seguimiento.frames_estabilizacion": (1, 30),
    "seguimiento.tiempo_perdida_ms": (50, 5000),
    "seguimiento.tiempo_activacion_ms": (0, 5000),
    "seguimiento.tiempo_pausa_ms": (100, 10000),
    "seguimiento.tiempo_reanudar_ms": (100, 10000),
    "seguimiento.tiempo_confirmacion_ms": (100, 10000),
    "seguimiento.tiempo_gracia_gesto_ms": (0, 3000),
    "deteccion.fps_maximo": (0, 120),
    "deteccion.visibilidad_minima": (0.0, 1.0),
    "scroll.histeresis": (0.1, 1.0),
    "scroll.curva": (0.5, 4.0),
    "scroll.aceleracion": (1.0, 1000.0),
    "scroll.desaceleracion": (1.0, 1000.0),
    "seguimiento.frames_bloqueo": (1, 10),
    "seguimiento.tiempo_recuperacion_ms": (0, 20000),
    "puntero.area_x_min": (0.0, 1.0),
    "puntero.area_x_max": (0.0, 1.0),
    "puntero.area_y_min": (0.0, 1.0),
    "puntero.area_y_max": (0.0, 1.0),
    "puntero.sensibilidad": (0.2, 5.0),
    "puntero.suavizado_ms": (0, 500),
    "puntero.zona_muerta_px": (0.0, 50.0),
    "puntero.velocidad_maxima": (100.0, 50000.0),
    "puntero.aceleracion": (500.0, 1000000.0),
    "puntero.filtro_min_cutoff": (0.01, 20.0),
    "puntero.filtro_beta": (0.0, 100.0),
    "puntero.frecuencia_hz": (30, 500),
    "puntero.prediccion": (0.0, 1.0),
    "interfaz.ancho_vista": (0, 3840),
    "movimiento.sensibilidad_horizontal": (0.1, 5.0),
    "movimiento.sensibilidad_vertical": (0.1, 5.0),
    "movimiento.umbral_desplazamiento": (0.2, 10.0),
    "movimiento.velocidad_minima": (0.1, 50.0),
    "movimiento.duracion_maxima_ms": (100, 5000),
    "movimiento.relacion_eje": (1.0, 10.0),
    "movimiento.velocidad_reposo": (0.05, 10.0),
    "movimiento.tiempo_reposo_ms": (0, 5000),
    "movimiento.cooldown_ms": (0, 10000),
    "movimiento.radio_neutral": (0.1, 10.0),
    "movimiento.tiempo_reanclaje_ms": (100, 20000),
    "scroll.velocidad": (0.5, 80.0),
    "scroll.zona_muerta": (0.05, 5.0),
    "scroll.rango": (0.1, 10.0),
    "scroll.retardo_inicio_ms": (0, 5000),
    "scroll.clics_por_gesto": (1, 20),
    "acciones.workspace_maximo": (1, 100),
    "clic.umbral_cierre": (0.05, 1.0),
    "clic.umbral_apertura": (0.10, 1.5),
    "clic.confirmacion_ms": (0, 500),
    "clic.liberacion_ms": (0, 1000),
    "clic.cooldown_ms": (0, 3000),
    "clic.recorrido": (0.03, 0.6),
    "clic.sensibilidad": (0.5, 2.0),
    "clic.recorrido_rearme": (0.03, 0.6),
    "area_control.x_min": (0.0, 1.0),
    "area_control.x_max": (0.0, 1.0),
    "area_control.y_min": (0.0, 1.0),
    "area_control.y_max": (0.0, 1.0),
    "area_control.margen": (0.0, 0.15),
    "area_control.cooldown_ms": (0, 10000),
    "area_control.confirmacion_ms": (0, 2000),
    "rendimiento.hilos_opencv": (1, 64),
    "rendimiento.fps_reposo": (0, 60),
    "rendimiento.reposo_tras_ms": (200, 60000),
}

OPCIONES: dict[str, tuple[str, ...]] = {
    "deteccion.mano_preferida": MANOS_VALIDAS,
    "scroll.modo": MODOS_SCROLL,
    "camara.formato": ("MJPG", "YUYV", ""),
    "area_control.referencia": REFERENCIAS_AREA,
    "area_control.izquierda": ACCIONES_BORDE,
    "area_control.derecha": ACCIONES_BORDE,
    "area_control.arriba": ACCIONES_BORDE,
    "area_control.abajo": ACCIONES_BORDE,
}


# Lado mínimo del área de control (fracción de la imagen)
AREA_MINIMA = 0.10


def _convertir(valor: Any, predeterminado: Any, clave: str) -> Any:
    """Convierte `valor` al tipo de `predeterminado` y valida rango/opciones."""
    tipo = type(predeterminado)
    if tipo is bool:
        if isinstance(valor, bool):
            return valor
        raise ValueError("se esperaba true/false")
    if tipo is int:
        if isinstance(valor, bool) or not isinstance(valor, (int, float)) or int(valor) != valor:
            raise ValueError("se esperaba un entero")
        valor = int(valor)
    elif tipo is float:
        if isinstance(valor, bool) or not isinstance(valor, (int, float)):
            raise ValueError("se esperaba un número")
        valor = float(valor)
    elif tipo is str:
        if not isinstance(valor, str):
            raise ValueError("se esperaba texto")
    elif tipo is list:
        if not isinstance(valor, list) or not all(isinstance(v, str) for v in valor):
            raise ValueError("se esperaba una lista de textos")
        return list(valor)

    if clave in RANGOS:
        lo, hi = RANGOS[clave]
        if not (lo <= valor <= hi):
            raise ValueError(f"fuera de rango [{lo}, {hi}]")
    if clave in OPCIONES and valor not in OPCIONES[clave]:
        raise ValueError(f"opción no válida (válidas: {', '.join(o for o in OPCIONES[clave] if o)})")
    return valor


# Claves de versiones anteriores que ya no se usan: se ignoran sin avisar.
OBSOLETAS = {
    "scroll.clics_por_palma",   # sustituida por la rampa aceleracion/desaceleracion
    "scroll.suavizado_ms",      # idem
    "clic.distancia_anclaje",   # el cursor ya no cambia de referencia: solo el landmark 8
}


def _fusionar(objeto: Any, datos: dict, prefijo: str, avisos: list[str]) -> None:
    nombres = {f.name for f in fields(objeto)}
    for clave, valor in datos.items():
        ruta = f"{prefijo}{clave}"
        if clave not in nombres:
            if ruta not in OBSOLETAS:
                avisos.append(f"{ruta}: clave desconocida (ignorada)")
            continue
        actual = getattr(objeto, clave)
        if is_dataclass(actual):
            if isinstance(valor, dict):
                _fusionar(actual, valor, ruta + ".", avisos)
            else:
                avisos.append(f"{ruta}: se esperaba un objeto (se usan valores predeterminados)")
            continue
        try:
            setattr(objeto, clave, _convertir(valor, actual, ruta))
        except ValueError as e:
            avisos.append(f"{ruta}={valor!r}: {e}; se usa {actual!r}")


def desde_dict(datos: dict) -> tuple[Configuracion, list[str]]:
    cfg = Configuracion()
    avisos: list[str] = []
    if not isinstance(datos, dict):
        return cfg, ["la raíz de la configuración debe ser un objeto JSON"]
    _fusionar(cfg, datos, "", avisos)
    p, d = cfg.puntero, ConfigPuntero()
    for eje in ("x", "y"):
        lo, hi = f"area_{eje}_min", f"area_{eje}_max"
        if getattr(p, hi) - getattr(p, lo) < 0.1:
            avisos.append(f"puntero.{lo}/{hi}: área demasiado pequeña o invertida; se usan "
                          f"{getattr(d, lo)}..{getattr(d, hi)}")
            setattr(p, lo, getattr(d, lo))
            setattr(p, hi, getattr(d, hi))
    a, da = cfg.area_control, ConfigAreaControl()
    for eje in ("x", "y"):
        lo, hi = f"{eje}_min", f"{eje}_max"
        if getattr(a, hi) - getattr(a, lo) < AREA_MINIMA:
            avisos.append(f"area_control.{lo}/{hi}: área demasiado pequeña o invertida; se usan "
                          f"{getattr(da, lo)}..{getattr(da, hi)}")
            setattr(a, lo, getattr(da, lo))
            setattr(a, hi, getattr(da, hi))
    c, dc = cfg.clic, ConfigClic()
    if c.umbral_apertura - c.umbral_cierre < 0.05:
        avisos.append(f"clic.umbral_cierre/umbral_apertura: la apertura debe superar al cierre "
                      f"(histéresis); se usan {dc.umbral_cierre}/{dc.umbral_apertura}")
        c.umbral_cierre, c.umbral_apertura = dc.umbral_cierre, dc.umbral_apertura
    return cfg, avisos


def cargar(ruta: Path | str = RUTA_CONFIG, crear_si_falta: bool = True) -> Configuracion:
    ruta = Path(ruta)
    if not ruta.exists():
        cfg = Configuracion()
        if crear_si_falta:
            guardar(cfg, ruta)
            log.info("Creado %s con valores predeterminados", ruta)
        return cfg
    try:
        datos = json.loads(ruta.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        log.error("No se pudo leer %s (%s); se usan valores predeterminados", ruta, e)
        return Configuracion()
    cfg, avisos = desde_dict(datos)
    for a in avisos:
        log.warning("config: %s", a)
    return cfg


def guardar(cfg: Configuracion, ruta: Path | str = RUTA_CONFIG) -> None:
    """Escritura atómica: archivo temporal + rename."""
    ruta = Path(ruta)
    texto = json.dumps(cfg.a_dict(), indent=2, ensure_ascii=False) + "\n"
    fd, tmp = tempfile.mkstemp(prefix=".config-", suffix=".json", dir=ruta.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(texto)
        os.chmod(tmp, 0o644)   # mkstemp crea 0600
        os.replace(tmp, ruta)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def copia(cfg: Configuracion) -> Configuracion:
    return copy.deepcopy(cfg)
