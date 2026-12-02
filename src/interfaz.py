"""Interfaz gráfica (PySide6): negro, blanco y grises, bordes redondeados.

La imagen de la cámara es el elemento principal. El panel lateral se centra
en el área de control (tamaño, posición y acción de cada borde, con efecto
inmediato sobre el vídeo) y en las métricas reales de consumo. El resto de
opciones de siempre sigue disponible en «Más opciones», plegado: mientras
está cerrado no se actualiza (menos trabajo para el hilo de la interfaz).
El vídeo llega ya al tamaño del widget: la interfaz no lo reescala.
"""

from __future__ import annotations

import logging
import threading
import time

import numpy as np
from PySide6.QtCore import QObject, Qt, Signal, Slot
from PySide6.QtGui import QFont, QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QListWidget, QMainWindow, QProgressBar, QPushButton,
                               QScrollArea, QSizePolicy, QSlider, QVBoxLayout, QWidget)

from . import area_control as area
from . import configuracion
from .acciones import Resultado
from .configuracion import Configuracion
from .controlador import MOUSE_CLICK, EstadoMotor
from .dibujo import textos_ejes
from .procesador import InfoCuadro, Procesador

FALLO_VISIBLE_S = 3.0        # cuánto tiempo se muestra el motivo de un intento de clic fallido

log = logging.getLogger(__name__)

ESTILO = """
* { color: #f2f2f2; font-family: "Inter", "Noto Sans", sans-serif; font-size: 13px; }
QMainWindow, QWidget#raiz, QScrollArea, QScrollArea > QWidget > QWidget { background: #000000; }
QFrame#tarjeta { background: #0c0c0c; border: 1px solid #222222; border-radius: 14px; }
QLabel#titulo { font-size: 18px; font-weight: 700; letter-spacing: 3px; }
QLabel#subtitulo { color: #7d7d7d; font-size: 12px; }
QLabel#seccion { color: #8c8c8c; font-size: 11px; font-weight: 600; letter-spacing: 2px; }
QLabel#clave { color: #8c8c8c; font-size: 12px; letter-spacing: 1px; }
QLabel#valor { font-weight: 600; }
QLabel#video { background: #050505; border: 1px solid #1c1c1c; border-radius: 14px; color: #5a5a5a; }
QPushButton { background: #161616; border: 1px solid #2e2e2e; border-radius: 10px; padding: 8px 12px; }
QPushButton:hover { background: #222222; }
QPushButton:pressed { background: #2c2c2c; }
QPushButton:checked { background: #e8e8e8; color: #000000; border-color: #e8e8e8; }
QPushButton:focus { border-color: #8a8a8a; }
QCheckBox { spacing: 8px; }
QCheckBox::indicator { width: 16px; height: 16px; border-radius: 5px; border: 1px solid #555; background: #111; }
QCheckBox::indicator:checked { background: #e8e8e8; border-color: #e8e8e8; image: url(@CHECK@); }
QListWidget { background: #080808; border: 1px solid #1c1c1c; border-radius: 10px; color: #c8c8c8; font-size: 12px; }
QProgressBar { background: #161616; border: none; border-radius: 3px; max-height: 6px; }
QProgressBar::chunk { background: #e8e8e8; border-radius: 3px; }
QSlider::groove:horizontal { height: 4px; background: #2a2a2a; border-radius: 2px; }
QSlider::handle:horizontal { background: #e8e8e8; width: 14px; margin: -6px 0; border-radius: 7px; }
QSlider::sub-page:horizontal { background: #9a9a9a; border-radius: 2px; }
QScrollBar:vertical { background: #000; width: 8px; }
QScrollBar::handle:vertical { background: #2a2a2a; border-radius: 4px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; }
QComboBox { background: #161616; border: 1px solid #2e2e2e; border-radius: 8px; padding: 4px 8px; }
QComboBox QAbstractItemView { background: #111; selection-background-color: #2c2c2c; }
QLabel#metrica { font-size: 17px; font-weight: 700; }
QPushButton#plegable { text-align: left; color: #8c8c8c; font-size: 11px; font-weight: 600;
                       letter-spacing: 2px; background: transparent; border: none; padding: 4px 2px; }
"""

NOMBRES_ACCION_BORDE = {
    "auto": "Automática (según el gesto)", "ninguna": "Ninguna",
    "workspace_siguiente": "Workspace siguiente", "workspace_anterior": "Workspace anterior",
    "scroll_arriba": "Scroll arriba", "scroll_abajo": "Scroll abajo",
    "pestana_siguiente": "Pestaña siguiente", "pestana_anterior": "Pestaña anterior",
}
assert set(NOMBRES_ACCION_BORDE) == set(configuracion.ACCIONES_BORDE)
PASO_AREA = 0.05            # botones Agrandar/Reducir: ±5 % por pulsación (factor)


class VistaVideo(QLabel):
    """Etiqueta del vídeo que avisa de su tamaño útil al cambiar."""

    def __init__(self, al_redimensionar):
        super().__init__("Iniciando…")
        self._al_redimensionar = al_redimensionar
        # Ignored: el pixmap no empuja el tamaño del widget (sin bucles de relayout).
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        r = self.contentsRect()
        self._al_redimensionar((r.width(), r.height()))


class Puente(QObject):
    """Lleva datos del hilo de procesamiento al hilo de la interfaz."""
    fotograma = Signal()
    resultado = Signal(object)
    calibrado = Signal(object)

    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()
        self._ultimo = None
        self._pendiente = False

    def enviar(self, frame, est, info) -> None:
        """Llamado desde el hilo de procesamiento: guarda solo el último
        fotograma y avisa a la interfaz si no tiene ya uno pendiente."""
        with self._lock:
            self._ultimo = (frame, est, info)
            if self._pendiente:
                return
            self._pendiente = True
        self.fotograma.emit()

    def tomar(self):
        with self._lock:
            self._pendiente = False
            return self._ultimo


def _tarjeta() -> tuple[QFrame, QVBoxLayout]:
    f = QFrame()
    f.setObjectName("tarjeta")
    lay = QVBoxLayout(f)
    lay.setContentsMargins(16, 14, 16, 14)
    lay.setSpacing(10)
    return f, lay


def _etiqueta(texto: str, nombre: str) -> QLabel:
    l = QLabel(texto)
    l.setObjectName(nombre)
    return l


class VentanaPrincipal(QMainWindow):
    def __init__(self, cfg: Configuracion, ruta_config=configuracion.RUTA_CONFIG):
        super().__init__()
        self.cfg = cfg
        self.ruta_config = ruta_config
        self.setWindowTitle("Gestos Hyprland")
        self.resize(1180, 720)
        self.setStyleSheet(ESTILO.replace("@CHECK@", str(configuracion.RAIZ_PROYECTO / "assets" / "check.svg")))

        self.puente = Puente()
        self.puente.fotograma.connect(self._on_fotograma, Qt.QueuedConnection)
        self.puente.resultado.connect(self._on_resultado, Qt.QueuedConnection)
        self.puente.calibrado.connect(self._on_calibrado, Qt.QueuedConnection)
        self.procesador = Procesador(cfg, self.puente.enviar, self.puente.resultado.emit)
        self.procesador.al_calibrar = self.puente.calibrado.emit
        self._propuesta: dict | None = None

        self._cerrando = False
        self._sincronizando = False
        self._textos: dict[str, str] = {}
        self._construir()
        QShortcut(QKeySequence(Qt.Key_Escape), self, activated=self.close)
        self.procesador.iniciar()

    # ----------------------------------------------------------- construcción
    def _construir(self) -> None:
        raiz = QWidget()
        raiz.setObjectName("raiz")
        self.setCentralWidget(raiz)
        h = QHBoxLayout(raiz)
        h.setContentsMargins(16, 16, 16, 16)
        h.setSpacing(14)

        # Columna izquierda: título + vídeo (elemento principal)
        izq = QVBoxLayout()
        izq.setSpacing(10)
        cab = QHBoxLayout()
        tit = QVBoxLayout()
        tit.setSpacing(2)
        tit.addWidget(_etiqueta("GESTOS HYPRLAND", "titulo"))
        tit.addWidget(_etiqueta("Control gestual del escritorio · ESC para salir", "subtitulo"))
        cab.addLayout(tit)
        cab.addStretch()
        self.lbl_cam_ind = _etiqueta("● CÁMARA", "subtitulo")
        cab.addWidget(self.lbl_cam_ind)
        izq.addLayout(cab)

        self.video = VistaVideo(self._tamano_video)
        self.video.setObjectName("video")
        self.video.setAlignment(Qt.AlignCenter)
        self.video.setMinimumSize(480, 300)
        izq.addWidget(self.video, 1)
        h.addLayout(izq, 1)

        # Panel lateral (desplazable, estrecho)
        panel = QWidget()
        der = QVBoxLayout(panel)
        der.setContentsMargins(0, 0, 4, 0)
        der.setSpacing(10)
        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setFixedWidth(330)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        h.addWidget(scroll)

        der.addWidget(self._tarjeta_rendimiento())
        der.addWidget(self._tarjeta_area())
        der.addWidget(self._tarjeta_control())

        # Más opciones (plegado): todo lo que ya existía
        self.btn_mas = QPushButton("▸  MÁS OPCIONES")
        self.btn_mas.setObjectName("plegable")
        self.btn_mas.setCheckable(True)
        self.btn_mas.toggled.connect(self._alternar_mas)
        der.addWidget(self.btn_mas)
        self.opciones = QWidget()
        op = QVBoxLayout(self.opciones)
        op.setContentsMargins(0, 0, 0, 0)
        op.setSpacing(10)
        self._construir_opciones(op)
        self.opciones.setVisible(False)
        der.addWidget(self.opciones)
        der.addStretch()

    # ............................................................ rendimiento
    def _tarjeta_rendimiento(self) -> QFrame:
        t, lay = _tarjeta()
        lay.addWidget(_etiqueta("RENDIMIENTO (MEDIDO)", "seccion"))
        g = QGridLayout()
        g.setHorizontalSpacing(10)
        g.setVerticalSpacing(2)
        self.metricas: dict[str, QLabel] = {}
        for i, (k, nombre) in enumerate((("fps", "FPS"), ("ms", "MS / FOTOGRAMA"),
                                         ("cpu", "CPU (1 NÚCLEO)"), ("ram", "RAM"))):
            v = _etiqueta("—", "metrica")
            g.addWidget(v, (i // 2) * 2, i % 2)
            g.addWidget(_etiqueta(nombre, "clave"), (i // 2) * 2 + 1, i % 2)
            self.metricas[k] = v
        lay.addLayout(g)
        self.lbl_estado = _etiqueta("—", "subtitulo")
        self.lbl_estado.setWordWrap(True)
        lay.addWidget(self.lbl_estado)
        self._muestra_previa = None
        return t

    # ........................................................ área de control
    def _tarjeta_area(self) -> QFrame:
        a = self.cfg.area_control
        t, lay = _tarjeta()
        cab = QHBoxLayout()
        cab.addWidget(_etiqueta("ÁREA DE CONTROL", "seccion"))
        cab.addStretch()
        self.chk_area = QCheckBox("Activa")
        self.chk_area.setChecked(a.activa)
        self.chk_area.toggled.connect(lambda v: setattr(a, "activa", v))
        cab.addWidget(self.chk_area)
        lay.addLayout(cab)
        self.lbl_area = _etiqueta("", "subtitulo")
        lay.addWidget(self.lbl_area)

        self._sl_area: dict[str, tuple[QSlider, QLabel]] = {}
        for clave, texto in (("ancho", "Ancho"), ("alto", "Alto"),
                             ("cx", "Posición horizontal"), ("cy", "Posición vertical")):
            fila = QHBoxLayout()
            fila.addWidget(_etiqueta(texto, "clave"))
            fila.addStretch()
            val = _etiqueta("", "valor")
            fila.addWidget(val)
            lay.addLayout(fila)
            sl = QSlider(Qt.Horizontal)
            lo = int(configuracion.AREA_MINIMA * 100) if clave in ("ancho", "alto") else 0
            sl.setRange(lo, 100)
            sl.valueChanged.connect(lambda v, c=clave: self._slider_area(c, v))
            lay.addWidget(sl)
            self._sl_area[clave] = (sl, val)

        g = QGridLayout()
        g.setSpacing(6)
        for i, (texto, fn) in enumerate((("−  Reducir", lambda: area.escalar(a, 1 - PASO_AREA * 2)),
                                         ("+  Agrandar", lambda: area.escalar(a, 1 + PASO_AREA * 2)),
                                         ("Centrar", lambda: area.centrar(a)),
                                         ("Restaurar", lambda: area.restaurar(a)))):
            b = QPushButton(texto)
            b.clicked.connect(lambda _=False, f=fn: (f(), self._sincronizar_area()))
            g.addWidget(b, i // 2, i % 2)
        lay.addLayout(g)

        lay.addWidget(_etiqueta("ACCIÓN AL CRUZAR CADA BORDE", "clave"))
        g = QGridLayout()
        g.setHorizontalSpacing(6)
        g.setVerticalSpacing(4)
        self.combos_borde: dict[str, QComboBox] = {}
        for i, (attr, flecha) in enumerate((("izquierda", "←"), ("derecha", "→"),
                                            ("arriba", "↑"), ("abajo", "↓"))):
            cb = QComboBox()
            for k, nombre in NOMBRES_ACCION_BORDE.items():
                cb.addItem(nombre, k)
            cb.setCurrentIndex(max(0, cb.findData(getattr(a, attr))))
            cb.currentIndexChanged.connect(lambda _i, c=cb, at=attr: setattr(a, at, c.currentData()))
            g.addWidget(_etiqueta(flecha, "valor"), i, 0)
            g.addWidget(cb, i, 1)
            self.combos_borde[attr] = cb
        g.setColumnStretch(1, 1)
        lay.addLayout(g)
        fila = QHBoxLayout()
        fila.addWidget(_etiqueta("Punto de referencia", "clave"))
        fila.addStretch()
        self.cb_referencia = QComboBox()
        self.cb_referencia.addItem("Centro de la palma", "palma")
        self.cb_referencia.addItem("Punta del índice", "indice")
        self.cb_referencia.setCurrentIndex(max(0, self.cb_referencia.findData(a.referencia)))
        self.cb_referencia.currentIndexChanged.connect(
            lambda _i: setattr(a, "referencia", self.cb_referencia.currentData()))
        fila.addWidget(self.cb_referencia)
        lay.addLayout(fila)
        self.lbl_cruce = _etiqueta("Cruza un borde con la mano activada (quieta un instante).", "subtitulo")
        self.lbl_cruce.setWordWrap(True)
        lay.addWidget(self.lbl_cruce)
        btn = QPushButton("Guardar configuración")
        btn.clicked.connect(self._guardar)
        lay.addWidget(btn)
        self._sincronizar_area()
        return t

    def _slider_area(self, clave: str, v: int) -> None:
        if self._sincronizando:
            return
        f = v / 100
        a = self.cfg.area_control
        area.fijar(a, **{clave: f})
        self._sincronizar_area()

    def _sincronizar_area(self) -> None:
        """Lleva sliders y textos a los valores actuales (sin reemitir señales)."""
        a = self.cfg.area_control
        cx, cy, w, h = area.medidas(a)
        self._sincronizando = True
        try:
            for clave, valor in (("ancho", w), ("alto", h), ("cx", cx), ("cy", cy)):
                sl, val = self._sl_area[clave]
                sl.setValue(round(valor * 100))
                val.setText(f"{valor * 100:.0f} %")
        finally:
            self._sincronizando = False
        self.lbl_area.setText(f"X {a.x_min * 100:.0f}–{a.x_max * 100:.0f} %  ·  "
                              f"Y {a.y_min * 100:.0f}–{a.y_max * 100:.0f} % de la imagen")

    # ................................................................ control
    def _tarjeta_control(self) -> QFrame:
        t, lay = _tarjeta()
        lay.addWidget(_etiqueta("CONTROL", "seccion"))
        fila = QHBoxLayout()
        self.btn_reconocimiento = QPushButton("Pausar")
        self.btn_reconocimiento.setToolTip("Pausar / reanudar el reconocimiento")
        self.btn_reconocimiento.clicked.connect(self._alternar_reconocimiento)
        self.btn_camara = QPushButton("Apagar cámara")
        self.btn_camara.clicked.connect(self._alternar_camara)
        fila.addWidget(self.btn_reconocimiento)
        fila.addWidget(self.btn_camara)
        lay.addLayout(fila)
        self.btn_acciones = QPushButton()
        self.btn_acciones.setCheckable(True)
        self.btn_acciones.setChecked(self.cfg.acciones.ejecutar)
        self.btn_acciones.toggled.connect(self._alternar_acciones)
        self._texto_acciones()
        lay.addWidget(self.btn_acciones)
        self.lbl_detalle = _etiqueta("", "subtitulo")
        self.lbl_detalle.setWordWrap(True)
        lay.addWidget(self.lbl_detalle)
        return t

    # ...................................................... más opciones
    def _construir_opciones(self, der: QVBoxLayout) -> None:
        # Estado detallado (diagnóstico)
        t, lay = _tarjeta()
        lay.addWidget(_etiqueta("DIAGNÓSTICO", "seccion"))
        g = QGridLayout()
        g.setHorizontalSpacing(12)
        g.setVerticalSpacing(7)
        self.valores: dict[str, QLabel] = {}
        filas = ["ESTADO", "GESTO", "CÁMARA", "SEGUIMIENTO", "MANO SELECCIONADA", "MANOS DETECTADAS",
                 "CLASIFICACIÓN", "DEDOS EXTENDIDOS", "ESTADO DE DEDOS", "ORIENTACIÓN",
                 "POSICIÓN X/Y", "DESPLAZAMIENTO", "CUADRANTE", "DIRECCIÓN", "VELOCIDAD",
                 "ÍNDICE", "PUNTERO", "CLIC", "SCROLL", "ÁREA", "SENSIBILIDAD", "FILTRADO", "INTERPRETACIÓN", "FASE",
                 "ACCIÓN", "RESULTADO", "RESPUESTA ACCIÓN", "FPS CÁMARA", "FPS PROCESO", "INFERENCIA",
                 "LATENCIA", "RESPUESTA TOTAL", "RAM", "CPU"]
        for i, k in enumerate(filas):
            g.addWidget(_etiqueta(k, "clave"), i, 0)
            v = _etiqueta("—", "valor")
            v.setWordWrap(True)
            g.addWidget(v, i, 1)
            self.valores[k] = v
        g.setColumnStretch(1, 1)
        lay.addLayout(g)
        self.progreso = QProgressBar()
        self.progreso.setRange(0, 100)
        self.progreso.setTextVisible(False)
        lay.addWidget(self.progreso)
        der.addWidget(t)

        # Mano y vista
        t, lay = _tarjeta()
        lay.addWidget(_etiqueta("MANO Y VISTA", "seccion"))
        btn = QPushButton("Cambiar de mano (olvidar la mano fijada)")
        btn.clicked.connect(self.procesador.cambiar_mano)
        lay.addWidget(btn)
        chk = QCheckBox("Mostrar landmarks")
        chk.setChecked(self.cfg.interfaz.mostrar_landmarks)
        chk.toggled.connect(lambda v: setattr(self.cfg.interfaz, "mostrar_landmarks", v))
        lay.addWidget(chk)
        chk = QCheckBox("Mostrar ejes X/Y, cuadrantes y zona muerta")
        chk.setChecked(self.cfg.interfaz.mostrar_guias)
        chk.toggled.connect(lambda v: setattr(self.cfg.interfaz, "mostrar_guias", v))
        lay.addWidget(chk)
        der.addWidget(t)

        # Gestos habilitados
        t, lay = _tarjeta()
        lay.addWidget(_etiqueta("GESTOS", "seccion"))
        lay.addWidget(_etiqueta("Puño cerrado: bloqueo total inmediato (siempre activo)", "subtitulo"))
        for attr, texto in (("workspaces", "Mano abierta ← siguiente / → anterior : workspaces"),
                            ("scroll", "Mano plana ↑ scroll abajo / ↓ scroll arriba"),
                            ("pestanas_firefox", "Dos dedos ← siguiente / → anterior : pestañas Firefox"),
                            ("puntero", "Índice (con o sin pulgar) : mover el puntero"),
                            ("clic_pinza", "Índice + pulgar, juntar las puntas : clic izquierdo"),
                            ("pausa_puno", "Puño mantenido largo : pausa persistente (opcional)"),
                            ("confirmacion_pulgar", "Pulgar arriba : confirmar")):
            c = QCheckBox(texto)
            c.setChecked(getattr(self.cfg.gestos, attr))
            c.toggled.connect(lambda v, a=attr: setattr(self.cfg.gestos, a, v))
            lay.addWidget(c)
        der.addWidget(t)

        # Ajustes
        t, lay = _tarjeta()
        lay.addWidget(_etiqueta("AJUSTES", "seccion"))
        m, s, pt = self.cfg.movimiento, self.cfg.scroll, self.cfg.puntero
        self._slider(lay, "Sensibilidad del puntero", pt, "sensibilidad", 0.5, 3.0, 0.1)
        self._slider(lay, "Velocidad máxima del puntero (px/s)", pt, "velocidad_maxima", 500, 10000, 250, entero=True)
        self._slider(lay, "Suavizado del puntero (ms)", pt, "suavizado_ms", 0, 150, 5, entero=True)
        self._slider(lay, "Zona muerta del puntero (px)", pt, "zona_muerta_px", 0, 12, 0.5)
        self._slider(lay, "Sensibilidad horizontal", m, "sensibilidad_horizontal", 0.3, 3.0, 0.1)
        self._slider(lay, "Sensibilidad vertical (scroll)", m, "sensibilidad_vertical", 0.3, 3.0, 0.1)
        self._slider(lay, "Velocidad máxima de scroll (clics/s)", s, "velocidad", 2, 40, 1)
        self._slider(lay, "Aceleración del scroll (clics/s²)", s, "aceleracion", 5, 200, 5)
        self._slider(lay, "Umbral de deslizamiento (palmas)", m, "umbral_desplazamiento", 0.5, 2.5, 0.1)
        self._slider(lay, "Cooldown (ms)", m, "cooldown_ms", 100, 2000, 50, entero=True)
        btn = QPushButton("Guardar configuración")
        btn.clicked.connect(self._guardar)
        lay.addWidget(btn)
        der.addWidget(t)

        # Calibración
        t, lay = _tarjeta()
        lay.addWidget(_etiqueta("CALIBRACIÓN PERSONAL", "seccion"))
        self.lbl_cal = _etiqueta(self._texto_calibracion(), "subtitulo")
        self.lbl_cal.setWordWrap(True)
        lay.addWidget(self.lbl_cal)
        self.prog_cal = QProgressBar()
        self.prog_cal.setRange(0, 100)
        self.prog_cal.setTextVisible(False)
        lay.addWidget(self.prog_cal)
        fila = QHBoxLayout()
        self.btn_cal = QPushButton("Calibrar")
        self.btn_cal.clicked.connect(self._alternar_calibracion)
        self.btn_cal_aplicar = QPushButton("Aplicar y guardar")
        self.btn_cal_aplicar.clicked.connect(self._aplicar_calibracion)
        self.btn_cal_aplicar.setEnabled(False)
        fila.addWidget(self.btn_cal)
        fila.addWidget(self.btn_cal_aplicar)
        lay.addLayout(fila)
        der.addWidget(t)

        # Historial
        t, lay = _tarjeta()
        lay.addWidget(_etiqueta("HISTORIAL DE ACCIONES", "seccion"))
        self.historial = QListWidget()
        self.historial.setMinimumHeight(130)
        lay.addWidget(self.historial)
        der.addWidget(t)

    def _alternar_mas(self, abierto: bool) -> None:
        self.btn_mas.setText(("▾" if abierto else "▸") + "  MÁS OPCIONES")
        self.opciones.setVisible(abierto)

    def _tamano_video(self, tam: tuple[int, int]) -> None:
        self.procesador.tamano_vista = tam

    def _slider(self, lay, texto, obj, attr, lo, hi, paso, entero=False) -> None:
        cab = QHBoxLayout()
        cab.addWidget(_etiqueta(texto, "clave"))
        cab.addStretch()
        val = _etiqueta("", "valor")
        cab.addWidget(val)
        lay.addLayout(cab)
        sl = QSlider(Qt.Horizontal)
        n = round((hi - lo) / paso)
        sl.setRange(0, n)
        sl.setValue(round((min(max(getattr(obj, attr), lo), hi) - lo) / paso))

        def cambiar(i: int) -> None:
            v = lo + i * paso
            v = int(round(v)) if entero else round(v, 2)
            setattr(obj, attr, v)
            val.setText(str(v))

        sl.valueChanged.connect(cambiar)
        cambiar(sl.value())
        lay.addWidget(sl)

    # ------------------------------------------------------------- acciones UI
    def _alternar_reconocimiento(self) -> None:
        p = self.procesador
        p.reconocimiento_activo = not p.reconocimiento_activo
        self.btn_reconocimiento.setText("Pausar" if p.reconocimiento_activo else "Reanudar")

    def _alternar_camara(self) -> None:
        p = self.procesador
        p.camara_encendida = not p.camara_encendida
        self.btn_camara.setText("Apagar cámara" if p.camara_encendida else "Encender cámara")

    def _alternar_acciones(self, activo: bool) -> None:
        self.cfg.acciones.ejecutar = activo
        self._texto_acciones()

    def _texto_acciones(self) -> None:
        self.btn_acciones.setText("Acciones: ACTIVAS (controla el escritorio)" if self.cfg.acciones.ejecutar
                                  else "Acciones: SIMULACIÓN (solo reconocer)")

    # ------------------------------------------------------------ calibración
    def _texto_calibracion(self) -> str:
        f = self.cfg.calibracion.fecha
        return (f"Calibrado el {f}." if f else "Sin calibrar (valores predeterminados).") + \
            " Durante la calibración no se ejecuta ninguna acción."

    def _alternar_calibracion(self) -> None:
        if self.procesador.calibrador is None:
            self._propuesta = None
            self.btn_cal_aplicar.setEnabled(False)
            self.procesador.iniciar_calibracion()
            self.btn_cal.setText("Cancelar calibración")
        else:
            self.procesador.cancelar_calibracion()
            self.btn_cal.setText("Calibrar")
            self.lbl_cal.setText("Calibración cancelada. " + self._texto_calibracion())
            self.prog_cal.setValue(0)

    @Slot(object)
    def _on_calibrado(self, cal) -> None:
        self.btn_cal.setText("Calibrar")
        self.prog_cal.setValue(100)
        self._propuesta = cal.proponer()
        if not self._propuesta:
            self.lbl_cal.setText("No hubo muestras suficientes. Vuelve a intentarlo con buena luz.")
            return
        lineas = []
        for ruta, v in self._propuesta.items():
            if ruta.startswith("calibracion."):
                continue
            sec, clave = ruta.split(".")
            lineas.append(f"{ruta}: {getattr(getattr(self.cfg, sec), clave)} → {v}")
        self.lbl_cal.setText("Propuesta:\n" + "\n".join(lineas))
        self.btn_cal_aplicar.setEnabled(True)

    def _aplicar_calibracion(self) -> None:
        from .calibracion import Calibrador
        if not self._propuesta:
            return
        Calibrador.aplicar(self.cfg, self._propuesta)
        self._propuesta = None
        self.btn_cal_aplicar.setEnabled(False)
        self._guardar()
        self.lbl_cal.setText("Calibración aplicada y guardada. " + self._texto_calibracion())

    def _guardar(self) -> None:
        try:
            configuracion.guardar(self.cfg, self.ruta_config)
            self.lbl_detalle.setText(f"Configuración guardada en {self.ruta_config}")
        except OSError as e:
            self.lbl_detalle.setText(f"No se pudo guardar la configuración: {e}. Revisa los permisos del archivo.")

    # ---------------------------------------------------------- actualización
    @Slot()
    def _on_fotograma(self) -> None:
        datos = self.puente.tomar()
        if self._cerrando or datos is None:
            return
        frame, est, info = datos
        self._pintar(frame, est, info)

    def _pintar(self, frame: np.ndarray | None, est: EstadoMotor, info: InfoCuadro) -> None:
        if frame is not None:
            h, w = frame.shape[:2]
            img = QImage(frame.data, w, h, frame.strides[0], QImage.Format_BGR888)
            pm = QPixmap.fromImage(img)        # copia: el array puede liberarse ya
            r = self.video.contentsRect()
            if w > r.width() or h > r.height():
                # Solo mientras se redimensiona la ventana (o si es muy pequeña):
                # normalmente el procesador ya entrega el tamaño exacto.
                pm = pm.scaled(r.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.video.setPixmap(pm)
        else:
            self.video.setPixmap(QPixmap())
            self.video.setText(est.fase.capitalize() if info.camara != "ERROR" else f"Cámara no disponible\n{info.detalle}")

        activa = info.camara == "ACTIVA"
        self._set_label(self.lbl_cam_ind, f"● CÁMARA {info.camara}" + ("  ·  REPOSO" if info.reposo else ""))
        if activa != getattr(self, "_cam_activa", None):
            self._cam_activa = activa
            self.lbl_cam_ind.setStyleSheet(f"color: {'#f2f2f2' if activa else '#5a5a5a'};")
        m = info.metricas
        if m is not None and m is not self._muestra_previa:     # una vez por segundo
            self._muestra_previa = m
            self.metricas["fps"].setText(f"{m.fps:.1f}" if activa else "—")
            self.metricas["ms"].setText(f"{m.ms_fotograma:.1f}" if activa and m.fps else "—")
            self.metricas["cpu"].setText(f"{m.cpu:.0f} %")
            self.metricas["ram"].setText(f"{m.ram_mb:.0f} MB")
        hay = est.mano is not None
        self._set_label(self.lbl_estado, f"{est.clasificacion if hay else 'Sin mano'} · {est.fase.lower()}"
                        + (f" · cámara {info.fps_camara:.0f} FPS · inferencia {info.inferencia_ms:.0f} ms"
                           if activa else ""))
        lec = est.area
        if lec is not None and lec.borde_cruce and est.t_fotograma - lec.t_cruce < 0.05:
            self._set_label(self.lbl_cruce, f"Último cruce: {lec.borde_cruce} → "
                            + (lec.accion if lec.accion else f"sin acción ({lec.motivo or 'no confirmado'})"))
        if self.btn_mas.isChecked():
            self._pintar_diagnostico(est, info)

    def _pintar_diagnostico(self, est: EstadoMotor, info: InfoCuadro) -> None:
        activa = info.camara == "ACTIVA"
        hay = est.mano is not None
        d = est.estado_dedos
        if hay and d is not None:
            estado_dedos = "  ".join(f"{l}{'✓' if e else '✗'}{sc:.1f}" for l, e, sc in
                                     zip(("P", "I", "M", "A", "Me"), d.extendidos, d.puntuacion))
            estado_dedos += f"  · pulgar fuera {d.pulgar_fuera:.1f}"
        else:
            estado_dedos = "—"
        self._set("CÁMARA", info.camara)
        self._set("CLASIFICACIÓN", est.clasificacion if hay else "—")
        self._set("DEDOS EXTENDIDOS", f"{len(est.dedos)}  {' · '.join(est.dedos)}" if hay else "—")
        self._set("ESTADO DE DEDOS", estado_dedos)
        self._set("ORIENTACIÓN", est.orientacion.texto if hay and est.orientacion else "—")
        pos, desp, cuad = textos_ejes(est)
        self._set("SEGUIMIENTO", est.seguimiento)
        self._set("POSICIÓN X/Y", pos if hay else "—")
        self._set("DESPLAZAMIENTO", desp if hay else "—")
        self._set("CUADRANTE", cuad if hay else "—")
        self._set("DIRECCIÓN", est.movimiento)
        self._set("GESTO", est.gesto.value if hay else "—")
        self._set("ESTADO", est.estado.value)
        lado = (est.lado_sesion or "sin fijar").upper()
        self._set("MANO SELECCIONADA", f"{est.lateralidad} · lado de la sesión: {lado} · {est.seleccion}"
                  if hay else f"lado de la sesión: {lado} · {est.seleccion}")
        self._set("MANOS DETECTADAS", f"{est.manos}" + (f"  ({est.ignoradas} ignorada(s))" if est.ignoradas else ""))
        sal = info.salida
        lp = est.puntero
        self._set("ÍNDICE", f"X {lp.punta_norm[0]:.3f}  Y {lp.punta_norm[1]:.3f}" if lp is not None else "—")
        if sal is not None and sal.puntero_activo and sal.puntero is not None:
            obj = sal.puntero_objetivo or sal.puntero
            self._set("PUNTERO", f"{sal.puntero[0]:.0f}, {sal.puntero[1]:.0f}  → {obj[0]:.0f}, {obj[1]:.0f}"
                      f"  ({sal.puntero_velocidad:.0f} px/s)")
        else:
            self._set("PUNTERO", "quieto (modo clic)" if est.modo_mouse == MOUSE_CLICK else "inactivo")
        lc = est.clic
        if lc is None:
            self._set("CLIC", "—")
        else:
            # Diagnóstico ligero: distancia filtrada (cruda), umbral vigente, ruido y último fallo.
            umbral = f"clic ≤ {lc.umbral:.2f}" if lc.umbral > 0 else "esperando reapertura"
            fallo = (f" · último fallo: {lc.fallo}"
                     if lc.fallo and est.t_fotograma - lc.t_fallo < FALLO_VISIBLE_S else "")
            self._set("CLIC", f"{lc.estado} · puntas {lc.distancia:.2f} ({lc.cruda:.2f} cruda) palmas · "
                      f"{umbral} · ruido σ {lc.ruido:.3f}{fallo}")
        if sal is not None:
            self._set("SCROLL", f"objetivo {sal.scroll_objetivo:+.1f} · real {sal.scroll_velocidad:+.1f} clics/s"
                      f" · {sal.rueda} · {sal.eventos_s:.0f} ev/s")
        lec = est.area
        self._set("ÁREA", "desactivada" if not self.cfg.area_control.activa else
                  "—" if lec is None else f"{lec.zona} · {'armada' if lec.armada else 'esperando volver a entrar'}")
        self._set("VELOCIDAD", f"mano {est.velocidad:.2f} palmas/s" if hay else "—")
        c = self.cfg
        self._set("SENSIBILIDAD", f"puntero {c.puntero.sensibilidad:.1f} · H {c.movimiento.sensibilidad_horizontal:.1f}"
                  f" · V {c.movimiento.sensibilidad_vertical:.1f}")
        filt = f"palma {est.corte_hz:.1f} Hz" if hay else "—"
        if lp is not None:
            filt += f" · índice {lp.corte_hz:.1f} Hz" + (" · zona muerta (reposo)" if lp.en_reposo else " · siguiendo")
        self._set("FILTRADO", filt)
        if sal is not None and (sal.puntero_activo or sal.scroll_velocidad):
            self._set("RESPUESTA TOTAL", f"{sal.latencia_ms:.0f} ms (captura → envío) + suavizado "
                      f"{c.puntero.suavizado_ms if sal.puntero_activo else 0} ms")
        if info.calibracion:
            self.lbl_cal.setText(info.calibracion)
            self.prog_cal.setValue(int(info.calibracion_progreso * 100))
        interp = est.interpretacion
        if est.scroll_velocidad > 0.05 and hay:
            interp += f"  ({est.scroll_velocidad:.1f} clics/s)"
        self._set("INTERPRETACIÓN", interp if hay else "—")
        self._set("FASE", est.fase)
        self._set("FPS CÁMARA", f"{info.fps_camara:.1f}" if activa else "—")
        self._set("FPS PROCESO", f"{info.fps:.1f}" + (f"  ·  {info.descartados} descartados" if info.descartados else "")
                  if activa else "—")
        self._set("INFERENCIA", f"{info.inferencia_ms:.1f} ms  (total {info.procesado_ms:.1f} ms)" if activa else "—")
        self._set("LATENCIA", f"{info.latencia_ms:.0f} ms (captura → decisión)" if activa else "—")
        m = info.metricas
        if m is not None:
            self._set("RAM", f"{m.ram_mb:.0f} MB (pico {m.ram_pico_mb:.0f} MB) · {m.hilos} hilos")
            self._set("CPU", f"{m.cpu:.0f} % de un núcleo · {m.ms_fotograma:.1f} ms/fotograma (máx. {m.ms_fotograma_max:.0f})")
        self.progreso.setValue(int(est.progreso * 100))

    def _set_label(self, lbl: QLabel, texto: str) -> None:
        if lbl.text() != texto:
            lbl.setText(texto)

    def _set(self, clave: str, texto: str) -> None:
        """Solo toca el QLabel si el texto cambia (evita relayouts en cada fotograma)."""
        if self._textos.get(clave) != texto:
            self._textos[clave] = texto
            self.valores[clave].setText(texto)

    @Slot(object)
    def _on_resultado(self, r: Resultado) -> None:
        if self._cerrando:
            return
        self._set("ACCIÓN", r.accion.tipo.value + (f" ×{r.accion.clics}" if r.accion.clics > 1 else ""))
        self._set("RESULTADO", r.estado)
        self._set("RESPUESTA ACCIÓN", f"{r.latencia_ms:.0f} ms (captura → acción hecha)")
        self.lbl_detalle.setText(r.detalle)
        es_scroll = r.accion.tipo.value.startswith("SCROLL")
        if es_scroll and self.historial.count() and self.historial.item(0).text().split("  ")[1:2] == [r.accion.tipo.value]:
            # Scroll continuo: se actualiza la última línea en vez de llenar el historial
            self.historial.item(0).setText(f"{time.strftime('%H:%M:%S')}  {r.accion.tipo.value}  ·  {r.estado}  "
                                           f"({r.detalle}, {r.latencia_ms:.0f} ms)")
            return
        self.historial.insertItem(0, f"{time.strftime('%H:%M:%S')}  {r.accion.tipo.value}  ·  {r.estado}"
                                     + (f"  ({r.detalle}" if r.detalle else "  (")
                                     + f"{', ' if r.detalle else ''}{r.latencia_ms:.0f} ms)")
        while self.historial.count() > 50:
            self.historial.takeItem(self.historial.count() - 1)

    # ------------------------------------------------------------------ cierre
    def closeEvent(self, ev) -> None:
        if not self._cerrando:
            self._cerrando = True
            log.info("Cerrando: deteniendo reconocimiento y liberando la cámara…")
            self.procesador.detener()
        ev.accept()
