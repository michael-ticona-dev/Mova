"""Acciones permitidas y su ejecución.

Las acciones son un conjunto cerrado (enum). El ejecutor corre en un hilo
propio con una cola acotada para que la latencia del IPC o de ydotool nunca
frene el procesamiento de vídeo. Ningún gesto puede ejecutar comandos
arbitrarios: solo se llama a métodos concretos y validados.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

from .configuracion import ConfigAcciones
from .entradas import ErrorEntradas, Ydotool
from .firefox import AccionRechazada, ControlFirefox
from .hyprland import ErrorHyprland, HyprlandIPC, calcular_workspace_destino

log = logging.getLogger(__name__)

_NADA = object()   # «no hay acción pendiente» (None es el centinela de parada)
# Un clic que tarda en salir ya no cae donde el usuario apuntaba: se descarta antes.
CADUCIDAD_S = 1.5
CADUCIDAD_CLIC_S = 0.4


class TipoAccion(str, Enum):
    WORKSPACE_SIGUIENTE = "WORKSPACE SIGUIENTE"
    WORKSPACE_ANTERIOR = "WORKSPACE ANTERIOR"
    SCROLL_ARRIBA = "SCROLL ARRIBA"
    SCROLL_ABAJO = "SCROLL ABAJO"
    PESTANA_SIGUIENTE = "PESTAÑA SIGUIENTE"
    PESTANA_ANTERIOR = "PESTAÑA ANTERIOR"
    CONFIRMAR = "CONFIRMAR"
    CLIC_IZQUIERDO = "CLIC IZQUIERDO"
    PAUSAR = "PAUSAR GESTOS"
    REANUDAR = "REANUDAR GESTOS"
    # Control interno (no toca el escritorio): el procesador lo atiende EN EL
    # ACTO, sin pasar por la cola, cancelando todo lo pendiente.
    BLOQUEAR = "PUÑO — BLOQUEADO"


@dataclass
class Accion:
    tipo: TipoAccion
    clics: int = 0
    t: float = field(default_factory=time.monotonic)
    # Instante de captura del fotograma que originó la acción (para medir la
    # latencia de punta a punta: cámara -> reconocimiento -> acción ejecutada)
    t_origen: float | None = None


@dataclass
class Resultado:
    accion: Accion
    estado: str      # EJECUTADO | RECHAZADO | ERROR | SIMULADO | SIN CAMBIO
    detalle: str = ""
    latencia_ms: float = 0.0   # desde la captura del fotograma hasta terminar la acción


class Ejecutor:
    def __init__(self, cfg: ConfigAcciones, al_terminar: Callable[[Resultado], None] | None = None,
                 ipc: HyprlandIPC | None = None, ydotool: Ydotool | None = None,
                 clic: Callable[[], str] | None = None):
        """`clic`: hace un clic izquierdo y devuelve por qué vía (p. ej. el
        dispositivo uinput propio); si es None o falla, se usa ydotool."""
        self.cfg = cfg
        self._clic = clic
        self.al_terminar = al_terminar
        self.ipc = ipc or HyprlandIPC()
        self.ydotool = ydotool or Ydotool(cfg.ydotool_socket)
        self.firefox = ControlFirefox(self.ipc, cfg.clases_firefox, self.ydotool)
        self._cola: queue.Queue[Accion | None] = queue.Queue(maxsize=32)
        self._hilo: threading.Thread | None = None

    # ------------------------------------------------------------------ hilo
    def iniciar(self) -> None:
        if self._hilo is None or not self._hilo.is_alive():
            self._hilo = threading.Thread(target=self._bucle, name="ejecutor-acciones", daemon=True)
            self._hilo.start()

    def detener(self) -> None:
        if self._hilo is not None and self._hilo.is_alive():
            # Vaciar pendientes: al cerrar no se ejecuta nada más.
            try:
                while True:
                    self._cola.get_nowait()
            except queue.Empty:
                pass
            self._cola.put(None)
            self._hilo.join(timeout=2.0)
        self._hilo = None

    def cancelar_pendientes(self) -> int:
        """Descarta todas las acciones encoladas y aún no ejecutadas (puño).
        Devuelve cuántas se descartaron. No interrumpe una acción en curso
        (dura ~1 ms) ni el centinela de parada."""
        descartadas, parar = 0, False
        try:
            while True:
                a = self._cola.get_nowait()
                if a is None:
                    parar = True
                else:
                    descartadas += 1
        except queue.Empty:
            pass
        if parar:
            self._cola.put_nowait(None)
        if descartadas:
            log.info("Bloqueo: %d acción(es) pendiente(s) cancelada(s)", descartadas)
        return descartadas

    def encolar(self, accion: Accion) -> bool:
        try:
            self._cola.put_nowait(accion)
            return True
        except queue.Full:
            log.warning("Cola de acciones llena: se descarta %s", accion.tipo.value)
            return False

    def _bucle(self) -> None:
        pendiente: Accion | None | object = _NADA
        while True:
            accion = self._cola.get() if pendiente is _NADA else pendiente
            pendiente = _NADA
            if accion is None:          # centinela de parada
                return
            accion, pendiente = self._fusionar_scroll(accion)
            # Acciones viejas (la cola se atascó) ya no reflejan la intención del usuario.
            caducidad = CADUCIDAD_CLIC_S if accion.tipo == TipoAccion.CLIC_IZQUIERDO else CADUCIDAD_S
            if time.monotonic() - accion.t > caducidad:
                self._notificar(Resultado(accion, "RECHAZADO", "acción caducada"))
                continue
            r = self.ejecutar(accion)
            r.latencia_ms = (time.monotonic() - (accion.t_origen or accion.t)) * 1000
            self._notificar(r)

    def _fusionar_scroll(self, accion: Accion) -> tuple[Accion, Accion | None | object]:
        """Si hay varios scrolls del mismo sentido seguidos en la cola, se
        envían en una sola llamada a ydotool. Devuelve también el primer
        elemento distinto que se sacó de la cola (o _NADA), que se procesa a
        continuación sin perder el orden."""
        if accion.tipo not in (TipoAccion.SCROLL_ARRIBA, TipoAccion.SCROLL_ABAJO):
            return accion, _NADA
        while True:
            try:
                otra = self._cola.get_nowait()
            except queue.Empty:
                return accion, _NADA
            if otra is None or otra.tipo != accion.tipo:
                return accion, otra
            accion = Accion(accion.tipo, clics=accion.clics + otra.clics, t=otra.t,
                            t_origen=accion.t_origen)

    def _notificar(self, r: Resultado) -> None:
        nivel = logging.INFO if r.estado in ("EJECUTADO", "SIMULADO") else logging.WARNING
        if r.accion.tipo in (TipoAccion.SCROLL_ARRIBA, TipoAccion.SCROLL_ABAJO) and r.estado == "EJECUTADO":
            nivel = logging.DEBUG      # el scroll continuo inundaría el registro
        log.log(nivel, "%s -> %s %s (%.0f ms)", r.accion.tipo.value, r.estado, r.detalle, r.latencia_ms)
        if self.al_terminar:
            try:
                self.al_terminar(r)
            except Exception:
                log.exception("Error en callback de resultado")

    # ------------------------------------------------------------- ejecución
    def ejecutar(self, a: Accion) -> Resultado:
        if not isinstance(a.tipo, TipoAccion):
            return Resultado(a, "RECHAZADO", "acción desconocida")
        if a.tipo in (TipoAccion.PAUSAR, TipoAccion.REANUDAR, TipoAccion.BLOQUEAR):
            return Resultado(a, "EJECUTADO", "estado interno")
        if not self.cfg.ejecutar:
            return Resultado(a, "SIMULADO", "ejecución desactivada")
        try:
            if a.tipo in (TipoAccion.WORKSPACE_SIGUIENTE, TipoAccion.WORKSPACE_ANTERIOR):
                return self._workspace(a, +1 if a.tipo == TipoAccion.WORKSPACE_SIGUIENTE else -1)
            if a.tipo in (TipoAccion.SCROLL_ARRIBA, TipoAccion.SCROLL_ABAJO):
                n = max(1, min(int(a.clics), 20))
                self.ydotool.scroll(n if a.tipo == TipoAccion.SCROLL_ARRIBA else -n)
                return Resultado(a, "EJECUTADO", f"{n} clic(s)")
            if a.tipo in (TipoAccion.PESTANA_SIGUIENTE, TipoAccion.PESTANA_ANTERIOR):
                via = self.firefox.cambiar_pestana(a.tipo == TipoAccion.PESTANA_SIGUIENTE)
                return Resultado(a, "EJECUTADO", via)
            if a.tipo == TipoAccion.CLIC_IZQUIERDO:
                return Resultado(a, "EJECUTADO", self._clic_izquierdo())
            if a.tipo == TipoAccion.CONFIRMAR:
                if self.cfg.notificar_confirmacion:
                    self.ipc.notificar("Gestos: confirmado", 1200)
                return Resultado(a, "EJECUTADO", "confirmación")
        except AccionRechazada as e:
            return Resultado(a, "RECHAZADO", str(e))
        except (ErrorHyprland, ErrorEntradas, ValueError) as e:
            return Resultado(a, "ERROR", str(e))
        except Exception as e:  # nunca tumbar el hilo
            log.exception("Fallo inesperado ejecutando %s", a.tipo)
            return Resultado(a, "ERROR", repr(e))
        return Resultado(a, "RECHAZADO", "sin implementación")

    def _clic_izquierdo(self) -> str:
        """En la posición actual del cursor (no se mueve)."""
        if self._clic is not None:
            try:
                return self._clic()
            except Exception as e:
                log.debug("clic por uinput: %s; se usa ydotool", e)
        self.ydotool.clic_izquierdo()
        return "ydotool"

    def _workspace(self, a: Accion, paso: int) -> Resultado:
        wa = self.ipc.workspace_activo()
        actual = int(wa.get("id", 0))
        monitor = wa.get("monitor")
        existentes = [int(w["id"]) for w in self.ipc.workspaces()
                      if monitor is None or w.get("monitor") == monitor]
        destino = calcular_workspace_destino(
            actual, existentes, paso, ciclico=self.cfg.workspace_ciclico,
            crear=self.cfg.workspace_crear_nuevos, maximo=self.cfg.workspace_maximo)
        if destino is None:
            return Resultado(a, "SIN CAMBIO", f"no hay workspace {'siguiente' if paso > 0 else 'anterior'} a {actual}")
        self.ipc.ir_a_workspace(destino)
        return Resultado(a, "EJECUTADO", f"{actual} → {destino}")
