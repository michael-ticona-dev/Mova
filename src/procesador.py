"""Bucle de procesamiento: cámara -> detección -> motor de gestos -> acciones.

Corre en un hilo propio (la interfaz nunca se bloquea). Independiente de Qt:
entrega cada fotograma procesado mediante un callback. Todos los recursos
(cámara, modelo, hilo de acciones) se liberan en un `finally`, también ante
excepciones.

Consumo: un único detector de MediaPipe por ejecución (se crea una vez y se
reutiliza aunque se apague la cámara o se pause el reconocimiento), siempre
el fotograma más reciente (los antiguos se descartan, sin colas), OpenCV con
un hilo, sin contexto GPU y, sin mano a la vista, modo reposo a menos FPS.
Las métricas (RAM, CPU, FPS, ms por fotograma) se miden aquí: ver metricas.py.
"""

from __future__ import annotations

import logging
import math
from collections import deque
import threading
import time
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from .acciones import Accion, Ejecutor, Resultado, TipoAccion
from .calibracion import Calibrador
from .camara import Camara, ErrorCamara
from .configuracion import Configuracion
from .controlador import EstadoMotor, MotorGestos
from .deteccion import DetectorManos
from .dibujo import Trazo, dibujar
from .entradas import ErrorEntradas
from .metricas import MedidorProceso, Muestra
from .salida_continua import ControlContinuo, EstadoSalida
from .uinput import DispositivoVirtual, ErrorUinput

log = logging.getLogger(__name__)

INFERENCIA_LENTA_MS = 60.0


@dataclass
class InfoCuadro:
    camara: str          # ACTIVA | APAGADA | ERROR | INICIANDO
    detalle: str
    fps: float           # FPS de procesamiento (fotogramas analizados por segundo)
    reconocimiento: bool
    latencia_ms: float   # edad del fotograma al terminar de procesarlo (captura -> decisión)
    fps_camara: float = 0.0
    inferencia_ms: float = 0.0
    procesado_ms: float = 0.0      # tiempo de CPU del fotograma (inferencia + gestos + dibujo)
    descartados: int = 0           # fotogramas antiguos descartados por llegar otro más nuevo
    accion: str = ""               # última acción ejecutada (se muestra unos instantes)
    accion_latencia_ms: float = 0.0
    salida: EstadoSalida | None = None   # puntero y scroll continuos
    calibracion: str = ""          # instrucción del paso de calibración en curso
    calibracion_progreso: float = 0.0
    reposo: bool = False           # sin mano: procesando a fps_reposo
    metricas: Muestra | None = None   # RAM, CPU, FPS y ms/fotograma del último segundo


class Procesador:
    def __init__(self, cfg: Configuracion,
                 al_fotograma: Callable[[np.ndarray | None, EstadoMotor, InfoCuadro], None],
                 al_resultado: Callable[[Resultado], None] | None = None):
        self.cfg = cfg
        self.al_fotograma = al_fotograma
        self.al_resultado = al_resultado
        # Global para el proceso: afecta también al hilo de captura.
        cv2.setNumThreads(cfg.rendimiento.hilos_opencv)
        self.medidor = MedidorProceso(1.0)
        # Tamaño (ancho, alto) del widget donde se muestra el vídeo: la vista se
        # genera ya a ese tamaño y la interfaz no tiene que reescalarla.
        self.tamano_vista: tuple[int, int] | None = None
        self.motor = MotorGestos(cfg)
        self.rueda = DispositivoVirtual()
        self.ejecutor = Ejecutor(cfg.acciones, self._on_resultado,
                                 clic=self._clic_uinput if self.rueda.disponible else None)
        self.trazo = Trazo()
        self.calibrador: Calibrador | None = None
        self.al_calibrar: Callable[[Calibrador], None] | None = None
        self._liberar_mano = False
        self.salida = self._crear_salida()
        self.ultimo_resultado: Resultado | None = None
        self._t_resultado = 0.0
        self.camara = Camara(cfg.camara)
        self.reconocimiento_activo = True
        self.camara_encendida = True
        self._parar = threading.Event()
        self._hilo: threading.Thread | None = None
        self.error_fatal: str | None = None

    def _crear_salida(self) -> ControlContinuo:
        ipc, yd = self.ejecutor.ipc, self.ejecutor.ydotool
        hi_res = None
        if self.cfg.scroll.alta_resolucion and self.rueda.disponible:
            hi_res = self._rueda_hi_res

        def clics(n: int) -> None:
            try:
                yd.scroll(n)
            except (ErrorEntradas, ValueError) as e:
                log.debug("scroll ydotool: %s", e)

        return ControlContinuo(
            self.cfg.puntero, self.cfg.scroll,
            mover_cursor=ipc.mover_cursor if ipc.disponible else None,
            leer_cursor=ipc.posicion_cursor if ipc.disponible else None,
            leer_pantalla=ipc.pantalla_activa if ipc.disponible else None,
            rueda_hi_res=hi_res, rueda_clics=clics if yd.disponible else None,
            activo=lambda: self.cfg.acciones.ejecutar and self.calibrador is None)

    def _rueda_hi_res(self, unidades: int) -> None:
        try:
            if not self.rueda.abierto:
                self.rueda.abrir()
            self.rueda.rueda(unidades)
        except (ErrorUinput, ValueError) as e:
            log.warning("Rueda de alta resolución no disponible (%s)", e)

    def _clic_uinput(self) -> str:
        """Clic por el dispositivo uinput propio (hilo del ejecutor): ~1 ms,
        sin lanzar procesos. Si falla, el ejecutor recurre a ydotool."""
        if not self.rueda.abierto:
            self.rueda.abrir()
        self.rueda.clic()
        return "uinput"

    # ------------------------------------------------------------ calibración
    def iniciar_calibracion(self) -> None:
        """Empieza la calibración guiada: mientras dura no se ejecuta ninguna acción."""
        self.calibrador = Calibrador(self.salida.pantalla.ancho)

    def cancelar_calibracion(self) -> None:
        self.calibrador = None

    def cambiar_mano(self) -> None:
        """Olvida la mano fijada (se aplica en el hilo de procesamiento)."""
        self._liberar_mano = True

    def iniciar(self) -> None:
        self._hilo = threading.Thread(target=self._bucle, name="procesador", daemon=True)
        self._hilo.start()

    def detener(self, timeout: float = 5.0) -> None:
        self._parar.set()
        self.salida.detener_todo()
        if self._hilo is not None:
            self._hilo.join(timeout)
            if self._hilo.is_alive():
                log.error("El hilo de procesamiento no terminó a tiempo")
        # Red de seguridad por si el hilo no llegó a su finally.
        self.camara.liberar()
        self.salida.detener()
        self.rueda.cerrar()

    def _on_resultado(self, r: Resultado) -> None:
        """Hilo del ejecutor: recuerda la última acción para la superposición."""
        if r.accion.tipo.value not in ("PAUSAR GESTOS", "REANUDAR GESTOS") or r.estado == "EJECUTADO":
            self.ultimo_resultado = r
            self._t_resultado = time.monotonic()
        if self.al_resultado is not None:
            self.al_resultado(r)

    def _despachar(self, t_cap: float, est: EstadoMotor, acciones: list[Accion],
                   tamano: tuple[int, int]) -> None:
        """Lleva las decisiones del motor a los nodos de salida."""
        cal = self.calibrador
        if cal is not None:
            cal.alimentar(t_cap, est, tamano)
            if cal.terminado and self.al_calibrar is not None:
                self.al_calibrar(cal)
                self.calibrador = None
        for a in acciones:
            a.t_origen = t_cap
            if a.tipo == TipoAccion.BLOQUEAR:
                # Prioridad máxima, en el acto y sin cola: nada pendiente se ejecuta.
                self.salida.detener_todo()
                n = self.ejecutor.cancelar_pendientes()
                self._on_resultado(Resultado(a, "EJECUTADO", f"{n} pendiente(s) cancelada(s); puntero y scroll detenidos"))
            elif cal is None:
                self.ejecutor.encolar(a)
        if est.bloqueado:
            self.salida.detener_todo()
            return
        if est.puntero is not None:
            self.salida.puntero_objetivo(est.puntero.objetivo, t_cap)
        else:
            self.salida.puntero_soltar()
        self.salida.scroll_objetivo(est.scroll_objetivo, t_cap)

    @property
    def activo(self) -> bool:
        return self._hilo is not None and self._hilo.is_alive()

    def _abrir_camara_inicial(self) -> None:
        try:
            if self.cfg.camara.captura_asincrona:
                self.camara.iniciar_captura()
            else:
                self.camara.abrir()
        except ErrorCamara as e:
            log.debug("Primera apertura de la cámara: %s (se reintentará)", e)
            self.camara.liberar()

    # Por debajo de este ancho se dibuja a este tamaño y la interfaz reduce
    # (los textos superpuestos tienen tamaño fijo en píxeles).
    ANCHO_MIN_DIBUJO = 640

    def _vista(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        """Imagen para dibujar y mostrar (la detección ya usó la resolución
        completa): reducida al tamaño del widget del vídeo, como mucho
        `interfaz.ancho_vista`. INTER_LINEAR: ~0,6 ms frente a ~4 ms de
        INTER_AREA a 1280x720 con un hilo, y solo afecta a lo que se ve."""
        h, w = frame.shape[:2]
        escala = 1.0
        ancho = self.cfg.interfaz.ancho_vista
        if ancho:
            escala = min(escala, ancho / w)
        destino = self.tamano_vista
        if destino and destino[0] > 0 and destino[1] > 0:
            escala = min(escala, destino[0] / w, destino[1] / h)
        escala = max(escala, min(1.0, self.ANCHO_MIN_DIBUJO / w))
        if escala >= 0.999:
            return frame, 1.0
        tam = (max(1, round(w * escala)), max(1, round(h * escala)))
        return cv2.resize(frame, tam, interpolation=cv2.INTER_LINEAR), escala

    def _emitir(self, frame, est, info) -> None:
        self.medidor.tick()
        info.metricas = self.medidor.ultima
        try:
            self.al_fotograma(frame, est, info)
        except Exception:
            log.exception("Error en callback de fotograma")

    def _bucle(self) -> None:
        detector: DetectorManos | None = None
        apertura: threading.Thread | None = None
        try:
            self._emitir(None, EstadoMotor(fase="CARGANDO MODELO"), InfoCuadro("INICIANDO", "cargando modelo", 0, False, 0))
            # La cámara tarda ~0,3 s en entregar el primer fotograma y el modelo
            # ~0,4 s en cargarse: se hacen a la vez. Si la apertura falla, el
            # bucle principal la reintenta y muestra el error como siempre.
            t_arranque = time.monotonic()
            if self.camara_encendida:
                apertura = threading.Thread(target=self._abrir_camara_inicial, name="abrir-camara", daemon=True)
                apertura.start()
            detector = DetectorManos(self.cfg.deteccion, self.cfg.ruta_modelo(),
                                     sin_gpu=self.cfg.rendimiento.sin_gpu)
            if apertura is not None:
                apertura.join()
            log.info("Arranque del procesamiento: %.0f ms (modelo y cámara en paralelo)",
                     (time.monotonic() - t_arranque) * 1000)
            self.ejecutor.iniciar()
            if (self.cfg.scroll.alta_resolucion or self.cfg.gestos.clic_pinza) and self.rueda.disponible:
                try:
                    self.rueda.abrir()       # libinput tarda un momento en registrarla
                except ErrorUinput as e:
                    log.warning("%s; el scroll usará clics enteros y el clic, ydotool", e)
            self.salida.iniciar()
            t0 = time.monotonic()
            fps = 0.0
            t_prev = None
            ultimo_error_cam = 0.0
            registro_prev = None
            t_log_fps = time.monotonic()
            n_frame = 0
            asincrona = self.cfg.camara.captura_asincrona
            sin_imagen_desde: float | None = None
            inf_recientes: deque[float] = deque(maxlen=30)
            t_aviso_lento = -math.inf
            t_hay_mano = time.monotonic()      # última vez que MediaPipe vio alguna mano
            en_reposo = False

            while not self._parar.is_set():
                if not self.camara_encendida:
                    if self.camara.abierta:
                        self.camara.liberar()
                        self.motor.reiniciar()
                    self.salida.detener_todo()
                    self._emitir(None, EstadoMotor(fase="CÁMARA APAGADA"),
                                 InfoCuadro("APAGADA", "cámara liberada", 0, self.reconocimiento_activo, 0))
                    self._parar.wait(0.1)
                    continue

                if not self.camara.abierta or (asincrona and not self.camara.capturando):
                    if time.monotonic() - ultimo_error_cam < 1.0:
                        self._parar.wait(0.1)
                        continue
                    try:
                        self.camara.liberar()
                        if asincrona:
                            self.camara.iniciar_captura()
                        else:
                            self.camara.abrir()
                        n_frame = 0
                        sin_imagen_desde = None
                    except ErrorCamara as e:
                        ultimo_error_cam = time.monotonic()
                        log.error("%s", e)
                        self._emitir(None, EstadoMotor(fase="ERROR DE CÁMARA"),
                                     InfoCuadro("ERROR", str(e), 0, self.reconocimiento_activo, 0))
                        continue

                # ---- fotograma más reciente (los antiguos se descartan)
                if asincrona:
                    dato = self.camara.ultimo(n_frame, timeout=0.2)
                    if dato is None:
                        sin_imagen_desde = sin_imagen_desde or time.monotonic()
                        if time.monotonic() - sin_imagen_desde > 2.0:
                            log.warning("La cámara dejó de entregar imágenes; se reabre")
                            self.camara.liberar()
                        continue
                    frame, t_cap, n_frame = dato
                else:
                    frame = self.camara.leer()
                    t_cap = time.monotonic()
                    if frame is None:
                        sin_imagen_desde = sin_imagen_desde or t_cap
                        if t_cap - sin_imagen_desde > 2.0:
                            log.warning("La cámara dejó de entregar imágenes; se reabre")
                            self.camara.liberar()
                        continue
                sin_imagen_desde = None

                # Modo reposo: sin mano (o con el reconocimiento en pausa) se
                # procesan menos FPS y la cámara decodifica solo esos.
                rend = self.cfg.rendimiento
                reposo = rend.fps_reposo > 0 and (
                    not self.reconocimiento_activo
                    or time.monotonic() - t_hay_mano > rend.reposo_tras_ms / 1000)
                if reposo != en_reposo:
                    en_reposo = reposo
                    log.info("Modo reposo %s", f"activado ({rend.fps_reposo} FPS)" if reposo
                             else "desactivado (mano a la vista)")
                fps_nominal = self.camara.fps_reportado or 30.0
                self.camara.diezmado = max(1, round(fps_nominal / rend.fps_reposo)) if reposo else 1

                # Límite opcional de FPS de procesamiento (ahorra CPU)
                fmax = self.cfg.deteccion.fps_maximo
                if reposo:
                    fmax = min(fmax, rend.fps_reposo) if fmax else rend.fps_reposo
                if fmax and t_prev is not None:
                    espera = 1.0 / fmax - (time.monotonic() - t_prev)
                    if espera > 0.002:
                        self._parar.wait(espera)
                        continue

                t_ini = time.monotonic()
                if t_prev is not None and t_ini > t_prev:
                    inst = 1 / (t_ini - t_prev)
                    fps = 0.9 * fps + 0.1 * inst if fps else inst
                t_prev = t_ini

                inferencia = 0.0
                if self._liberar_mano:
                    self._liberar_mano = False
                    self.motor.liberar_mano()
                if self.reconocimiento_activo:
                    manos = detector.detectar(frame, int((t_cap - t0) * 1000))
                    inferencia = detector.inferencia_ms
                    if manos:
                        t_hay_mano = time.monotonic()
                    tamano = (frame.shape[1], frame.shape[0])
                    self.motor.puntero.pantalla = self.salida.pantalla
                    est, acciones = self.motor.procesar(t_cap, manos, tamano)
                    clave = (est.estado, est.fase, est.lateralidad)
                    if clave != registro_prev:
                        log.info("estado=%s fase=%s mano=%s selección=%s", est.estado.value, est.fase,
                                 est.lateralidad, est.seleccion)
                        registro_prev = clave
                    self._despachar(t_cap, est, acciones, tamano)
                else:
                    self.motor.reiniciar()
                    self.salida.detener_todo()
                    est = EstadoMotor(fase="RECONOCIMIENTO PAUSADO")
                t_fin = time.monotonic()
                latencia = (t_fin - t_cap) * 1000
                procesado = (t_fin - t_ini) * 1000
                fps_cam = self.camara.fps_captura if asincrona else fps
                # Inferencia lenta SOSTENIDA (CPU ocupada por otro proceso...):
                # mediana del último segundo, para no avisar por un pico aislado
                # (p. ej. la primera inferencia del modelo de landmarks). Como
                # mucho un aviso cada 30 s.
                if inferencia:
                    inf_recientes.append(inferencia)
                if (len(inf_recientes) == inf_recientes.maxlen and t_fin - t_aviso_lento > 30
                        and float(np.median(inf_recientes)) > INFERENCIA_LENTA_MS):
                    log.warning("Inferencia lenta: mediana %.0f ms en el último segundo (normal ~12-20 ms); "
                                "proceso %.1f FPS. ¿Otro programa usa mucha CPU?",
                                float(np.median(inf_recientes)), fps)
                    t_aviso_lento = t_fin
                if t_fin - t_log_fps >= 15:
                    m = self.medidor.ultima
                    log.info("rendimiento: cámara %.1f FPS, proceso %.1f FPS, inferencia %.1f ms, "
                             "captura->decisión %.1f ms, descartados %d · RAM %.0f MB (pico %.0f) · "
                             "CPU %.0f %% · %d hilos%s",
                             fps_cam, fps, inferencia, latencia, self.camara.descartados,
                             m.ram_mb, m.ram_pico_mb, m.cpu, m.hilos, " · reposo" if reposo else "")
                    t_log_fps = t_fin

                r = self.ultimo_resultado
                accion, accion_ms = "", 0.0
                if r is not None and t_fin - self._t_resultado < 1.5:
                    accion = r.accion.tipo.value + ("" if r.estado == "EJECUTADO" else f" ({r.estado})")
                    accion_ms = r.latencia_ms
                cal = self.calibrador
                info = InfoCuadro("ACTIVA", f"/dev/video{self.cfg.camara.indice} "
                                  f"{self.camara.resolucion[0]}x{self.camara.resolucion[1]}",
                                  fps, self.reconocimiento_activo, latencia, fps_camara=fps_cam,
                                  inferencia_ms=inferencia, procesado_ms=procesado,
                                  descartados=self.camara.descartados, accion=accion,
                                  accion_latencia_ms=accion_ms, salida=self.salida.estado,
                                  calibracion=cal.texto if cal else "",
                                  calibracion_progreso=cal.progreso if cal else 0.0, reposo=reposo)
                ui = self.cfg.interfaz
                vista, escala = self._vista(frame)
                ac = self.cfg.area_control
                dibujar(vista, est, ui.mostrar_landmarks, ui.mostrar_guias, info, self.trazo,
                        self.motor.puntero.area(), escala=escala,
                        area_control=(ac.x_min, ac.y_min, ac.x_max, ac.y_max) if ac.activa else None,
                        etiquetas_area=self.motor.etiquetas_area() if est.mano is not None else None)
                info.procesado_ms = (time.monotonic() - t_ini) * 1000
                self.medidor.registrar(info.procesado_ms)
                self._emitir(vista, est, info)
        except Exception as e:
            self.error_fatal = str(e)
            log.exception("Error fatal en el procesamiento")
            self._emitir(None, EstadoMotor(fase="ERROR"), InfoCuadro("ERROR", str(e), 0, False, 0))
        finally:
            if apertura is not None:
                apertura.join(timeout=5.0)
            self.salida.detener_todo()
            self.salida.detener()
            self.rueda.cerrar()
            self.camara.liberar()
            if detector is not None:
                detector.cerrar()
            self.ejecutor.detener()
            log.info("Procesamiento detenido; recursos liberados")
