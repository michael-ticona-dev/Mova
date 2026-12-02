"""Nodo de control: máquina de estados de gestos. Combina la postura
estabilizada con el análisis de movimiento y decide qué acción corresponde
(si alguna). Es lógica pura (sin cámara ni E/S): se prueba con datos sintéticos.

Estados (EstadoGesto), cada uno dueño exclusivo de sus acciones:
  SIN MANO            nada
  INCIERTO            nada (lectura dudosa, mano tapada o cortada)
  PUÑO — BLOQUEADO    nada; además cancela lo pendiente y para puntero y scroll
  UN DEDO — PUNTERO   el mouse, en uno de sus dos modos (ver abajo)
  DOS DEDOS — PESTAÑAS  solo Ctrl+Tab / Ctrl+Shift+Tab (horizontal)
  MANO ABIERTA        workspaces (horizontal) y scroll (vertical)
  PULGAR ARRIBA       solo confirmar
  OTRA POSTURA        nada
Al final de cada fotograma, cualquier acción que no pertenezca al estado
actual se descarta (ACCIONES_POR_ESTADO): dos estados nunca actúan a la vez.

Modos del mouse dentro de PUNTERO (excluyentes; uno por fotograma, `modo_mouse`):
  MOUSE_MOVE      solo el índice (pulgar doblado): el cursor sigue al
                  landmark 8. No hay clic.
  MOUSE_CLICK     se entra con índice + pulgar extendidos: el cursor NO se
                  mueve (queda donde estaba) y solo funciona el clic, que
                  depende únicamente de la distancia entre las puntas 4 y 8.
  MOUSE_DISABLED  cualquier otra cosa (otro gesto, puño, pausa, sin activar).
Dos procesos separados: el MODO lo reconoce modo_clic.py (persistente, con
histéresis y medidas del pulgar suavizadas) y la PINZA, clic.py. En el modo
clic, la postura (gestos.postura_de_clic) se sigue leyendo como el puntero
con cualquier flexión del índice o del pulgar: nunca PUÑO ni INCIERTA por
juntar las puntas. Al cambiar de modo se reinicia el del modo anterior: al
entrar en CLIC el cursor se para en el acto; al salir se cancela una pinza
a medias.

Prioridad de seguridad: PUÑO > todo. Bastan `frames_bloqueo` fotogramas
seguidos de puño claro para bloquear, sin esperar a la estabilización ni a
la gracia de un gesto en curso. Al abrir la mano hace falta una postura
estable y volver a activarse (quietud) antes de cualquier otra acción.

Resto del flujo (sin cambios respecto a versiones anteriores):
  1. Sin mano -> nada. Pérdida breve (< tiempo_perdida) -> se mantiene el estado.
  2. La mano debe mostrarse (abierta, dos dedos o índice) y QUIETA durante
     `tiempo_activacion` antes de que el movimiento cuente ("activación").
  3. Cada cambio de gesto obliga a volver a quedarse quieto.
  4. Direcciones (MAPA_DESLIZAMIENTO): X negativo (izquierda) avanza
     (workspace / pestaña siguiente), X positivo retrocede; subir la mano
     (Y negativo) hace scroll hacia ABAJO y bajarla hacia ARRIBA.
  5. Un parpadeo de la postura durante un deslizamiento, un scroll o el
     puntero no interrumpe el gesto (`tiempo_gracia_gesto_ms`).
  6. Una sola mano por sesión (seleccion.py): otras manos se ignoran.

Área de control (area_control.py): si está activa, cruzar uno de sus bordes
con el punto de referencia ejecuta UNA vez la acción de ese borde, con las
mismas reglas que el resto (mano activada, sin bloqueo ni pausa, acción
permitida en el estado actual y gesto habilitado). Un mismo movimiento nunca
produce dos acciones: si ya disparó un deslizamiento o hay scroll continuo,
el cruce no cuenta; si dispara el cruce, el deslizamiento en curso se
cancela. Tras disparar, nada se mueve hasta volver a entrar en el área (y
quedarse quieto), para que el regreso de la mano no deshaga la acción.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from . import area_control as area
from . import ejes
from .acciones import Accion, TipoAccion
from . import clic as pinza
from .clic import DetectorClic, LecturaClic
from .configuracion import Configuracion
from .deteccion import Mano
from .ejes import LecturaEjes
from .gestos import (AnalizadorPostura, EstadoDedos, Estabilizador, Gesto, Orientacion,
                     NOMBRES_DEDOS, estimar_orientacion, postura_de_clic, puno_claro)
from .modo_clic import MOUSE_CLICK, MOUSE_DISABLED, MOUSE_MOVE, ModoMouse
from .movimiento import AnalizadorMovimiento, EstadoMov
from .puntero import LecturaPuntero, MapeadorPuntero
from .seleccion import SelectorMano


class EstadoGesto(str, Enum):
    SIN_MANO = "SIN MANO"
    INCIERTO = "INCIERTO"
    BLOQUEADO = "PUÑO — BLOQUEADO"
    PUNTERO = "UN DEDO — PUNTERO"
    PESTANAS = "DOS DEDOS — PESTAÑAS"
    ABIERTA = "MANO ABIERTA — WORKSPACES Y SCROLL"
    PULGAR = "PULGAR ARRIBA — CONFIRMAR"
    OTRA = "OTRA POSTURA (sin acción)"
    PAUSADO = "PAUSADO"


ESTADO_DE_GESTO = {
    Gesto.NINGUNO: EstadoGesto.SIN_MANO,
    Gesto.INCIERTO: EstadoGesto.INCIERTO,
    Gesto.PUNO: EstadoGesto.BLOQUEADO,
    Gesto.INDICE: EstadoGesto.PUNTERO,
    Gesto.DOS_DEDOS: EstadoGesto.PESTANAS,
    Gesto.MANO_ABIERTA: EstadoGesto.ABIERTA,
    Gesto.PULGAR_ARRIBA: EstadoGesto.PULGAR,
    Gesto.OTRO: EstadoGesto.OTRA,
}

_WS = {TipoAccion.WORKSPACE_SIGUIENTE, TipoAccion.WORKSPACE_ANTERIOR}
_SCROLL = {TipoAccion.SCROLL_ARRIBA, TipoAccion.SCROLL_ABAJO}
_PEST = {TipoAccion.PESTANA_SIGUIENTE, TipoAccion.PESTANA_ANTERIOR}

# Qué acciones discretas puede emitir cada estado. El puntero y el scroll
# continuo son salidas aparte que solo se rellenan en PUNTERO y ABIERTA.
ACCIONES_POR_ESTADO: dict[EstadoGesto, frozenset] = {
    EstadoGesto.SIN_MANO: frozenset(),
    EstadoGesto.INCIERTO: frozenset(),
    EstadoGesto.OTRA: frozenset(),
    EstadoGesto.BLOQUEADO: frozenset({TipoAccion.BLOQUEAR, TipoAccion.PAUSAR}),
    EstadoGesto.PAUSADO: frozenset({TipoAccion.REANUDAR}),
    EstadoGesto.PUNTERO: frozenset({TipoAccion.CLIC_IZQUIERDO}),
    EstadoGesto.PESTANAS: frozenset(_PEST),
    # REANUDAR lo produce la mano abierta quieta al salir de la pausa
    EstadoGesto.ABIERTA: frozenset(_WS | _SCROLL | {TipoAccion.REANUDAR}),
    EstadoGesto.PULGAR: frozenset({TipoAccion.CONFIRMAR}),
}


# Modos del mouse (ver la cabecera)



@dataclass
class EstadoMotor:
    manos: int = 0
    mano: Mano | None = None
    lateralidad: str = "—"
    dedos: list[str] = field(default_factory=list)
    gesto_crudo: Gesto = Gesto.NINGUNO
    gesto: Gesto = Gesto.NINGUNO
    estado: EstadoGesto = EstadoGesto.SIN_MANO
    movimiento: str = "—"
    fase: str = "SIN MANO"
    progreso: float = 0.0          # 0..1 para gestos que se mantienen
    pausado: bool = False
    bloqueado: bool = False
    armado: bool = False
    ancla: np.ndarray | None = None
    centro: np.ndarray | None = None
    palma: float = 0.0
    zona_muerta_px: float = 0.0
    estado_dedos: EstadoDedos | None = None
    orientacion: Orientacion | None = None
    clasificacion: str = "—"        # ABIERTA | PLANA | DOS DEDOS | UN DEDO | PUÑO | INCIERTA ...
    interpretacion: str = "—"       # lo que significa el movimiento actual
    # Scroll continuo: velocidad OBJETIVO de la rueda (clics/s, + = rueda
    # arriba). Solo distinta de 0 en el estado ABIERTA.
    scroll_objetivo: float = 0.0
    scroll_velocidad: float = 0.0   # |scroll_objetivo| (compatibilidad con la interfaz)
    # Puntero: objetivo en pantalla. Solo en el estado PUNTERO (activado).
    puntero: LecturaPuntero | None = None
    clic: LecturaClic | None = None  # clic de pinza (solo en MOUSE_CLICK)
    modo_mouse: str = MOUSE_DISABLED  # MOUSE_MOVE | MOUSE_CLICK | MOUSE_DISABLED
    velocidad: float = 0.0          # palmas/s de la mano
    corte_hz: float = 0.0           # frecuencia de corte del filtro de la palma
    ejes: LecturaEjes | None = None  # posición X/Y, desplazamiento y cuadrante
    seguimiento: str = "SIN MANO"   # estado del seguimiento de MediaPipe
    seleccion: str = "SIN MANO"     # SIGUIENDO | RECUPERANDO | OTRA MANO IGNORADA | SIN MANO
    lado_sesion: str | None = None  # lado de la mano fijado para la sesión
    ignoradas: int = 0              # manos detectadas e ignoradas en este fotograma
    descartadas: int = 0            # acciones descartadas por no pertenecer al estado
    area: area.LecturaArea | None = None   # área de control (None = desactivada)
    t_fotograma: float = 0.0        # instante del fotograma (para resaltar eventos recientes)


ACTIVOS = (Gesto.MANO_ABIERTA, Gesto.DOS_DEDOS, Gesto.INDICE)
# Gestos con deslizamiento discreto: durante el trayecto la postura se congela
CON_DESLIZAMIENTO = (Gesto.MANO_ABIERTA, Gesto.DOS_DEDOS)

# Desplazamiento horizontal -> acción. "izquierda" = X negativo en la imagen
# espejada (la izquierda del usuario).
MAPA_DESLIZAMIENTO = {
    (Gesto.MANO_ABIERTA, "izquierda"): TipoAccion.WORKSPACE_SIGUIENTE,
    (Gesto.MANO_ABIERTA, "derecha"): TipoAccion.WORKSPACE_ANTERIOR,
    (Gesto.DOS_DEDOS, "izquierda"): TipoAccion.PESTANA_SIGUIENTE,    # Ctrl+Tab
    (Gesto.DOS_DEDOS, "derecha"): TipoAccion.PESTANA_ANTERIOR,       # Ctrl+Shift+Tab
}

# Acción explícita configurable en cada borde del área de control.
ACCION_BORDE = {
    "workspace_siguiente": TipoAccion.WORKSPACE_SIGUIENTE,
    "workspace_anterior": TipoAccion.WORKSPACE_ANTERIOR,
    "scroll_arriba": TipoAccion.SCROLL_ARRIBA,
    "scroll_abajo": TipoAccion.SCROLL_ABAJO,
    "pestana_siguiente": TipoAccion.PESTANA_SIGUIENTE,
    "pestana_anterior": TipoAccion.PESTANA_ANTERIOR,
}
CLAVE_BORDE = {area.IZQUIERDA: "izquierda", area.DERECHA: "derecha",
               area.ARRIBA: "arriba", area.ABAJO: "abajo"}


def accion_borde_auto(gesto: Gesto, borde: str, invertir_scroll: bool = False) -> TipoAccion | None:
    """Acción «auto» de un borde: la misma que un deslizamiento en esa dirección
    con el gesto actual (izquierda = X negativo = siguiente; subir = scroll abajo)."""
    if borde in (area.IZQUIERDA, area.DERECHA):
        return MAPA_DESLIZAMIENTO.get((gesto, borde.lower()))
    if gesto == Gesto.MANO_ABIERTA:
        return accion_scroll("arriba" if borde == area.ARRIBA else "abajo", invertir_scroll)
    return None


# Durante una pérdida breve del seguimiento, el scroll continúa este tiempo
# con la última velocidad (un fotograma perdido no lo corta).
SCROLL_PERDIDA_S = 0.15
# Igual con el puntero: conserva su último objetivo (el cursor termina su
# recorrido suavemente en vez de pararse en seco y volver a arrancar).
PUNTERO_PERDIDA_S = 0.15



def accion_scroll(direccion_mano: str, invertir: bool = False) -> TipoAccion:
    """Mano hacia ARRIBA (Y negativo) -> scroll ABAJO; hacia ABAJO -> scroll ARRIBA.
    `invertir` (config scroll.invertir) da la vuelta a esta relación."""
    abajo = (direccion_mano == "arriba") != invertir
    return TipoAccion.SCROLL_ABAJO if abajo else TipoAccion.SCROLL_ARRIBA


def rueda_desde_mano(velocidad_mano: float, invertir: bool = False) -> float:
    """Velocidad del joystick (+ = mano ARRIBA del centro) -> velocidad de la
    rueda (+ = rueda arriba). Mano arriba = scroll abajo = rueda negativa.
    Única conversión de signo del scroll continuo."""
    return velocidad_mano if invertir else -velocidad_mano


class MotorGestos:
    def __init__(self, cfg: Configuracion):
        self.cfg = cfg
        s = cfg.seguimiento
        self.estabilizador = Estabilizador(s.frames_estabilizacion)
        self.postura = AnalizadorPostura(exigir_pulgar=cfg.deteccion.exigir_pulgar,
                                         visibilidad_minima=cfg.deteccion.visibilidad_minima)
        self.analizador = AnalizadorMovimiento(cfg.movimiento, cfg.scroll,
                                               s.suavizado_min_cutoff, s.suavizado_beta)
        self.selector = SelectorMano(cfg.deteccion.mano_preferida, cfg.deteccion.bloquear_mano,
                                     s.tiempo_recuperacion_ms)
        self.puntero = MapeadorPuntero(cfg.puntero, cfg.camara.espejo)
        self.area = area.DetectorArea(cfg.area_control)
        self.clic = DetectorClic(cfg.clic)
        self.modo = ModoMouse(cfg.clic)          # proceso A: modo del mouse (mover / clic)
        self.pausado = False
        self.descartadas = 0
        self._reiniciar_mano()

    def _reiniciar_mano(self) -> None:
        self.estabilizador.reiniciar()
        self.postura.reiniciar()
        self._t_divergencia: float | None = None
        self.analizador.reiniciar()
        self.puntero.reiniciar()
        self.clic.reiniciar()
        self.modo.reiniciar()
        self.selector.perder()
        self.area.reiniciar()
        self.armado = False
        self.bloqueado = False
        self._n_puno = 0
        self.t_ultima_mano: float | None = None
        self.gesto = Gesto.NINGUNO
        self.t_gesto = 0.0
        self.mantenido_emitido = False
        self._perdida_tratada = False
        self._scroll_ultimo = 0.0

    def reiniciar(self) -> None:
        self._reiniciar_mano()

    def liberar_mano(self) -> None:
        """Botón «Cambiar de mano»: olvida la mano y el lado fijados."""
        self.selector.liberar()
        self._reiniciar_mano()

    def _ejes_permitidos(self) -> tuple[bool, bool]:
        g = self.cfg.gestos
        if not self.armado or self.pausado or self.bloqueado:
            return False, False
        if self.gesto == Gesto.MANO_ABIERTA:
            return g.workspaces, g.scroll
        if self.gesto == Gesto.DOS_DEDOS:
            return g.pestanas_firefox, False
        return False, False

    def _accion_deslizamiento(self, direccion: str) -> Accion | None:
        tipo = MAPA_DESLIZAMIENTO.get((self.gesto, direccion))
        return Accion(tipo) if tipo is not None else None

    def zonas_muertas(self) -> tuple[float, float]:
        """Semiejes (palmas) de la zona muerta: en X el recorrido mínimo de un
        deslizamiento; en Y la zona sin scroll alrededor del punto neutral."""
        m, sc = self.cfg.movimiento, self.cfg.scroll
        return m.umbral_desplazamiento / m.sensibilidad_horizontal, sc.zona_muerta / m.sensibilidad_vertical

    def _estado(self) -> EstadoGesto:
        if self.bloqueado:
            return EstadoGesto.BLOQUEADO
        if self.pausado:
            return EstadoGesto.PAUSADO
        return ESTADO_DE_GESTO.get(self.gesto, EstadoGesto.OTRA)

    def _filtrar(self, estado: EstadoGesto, acciones: list[Accion]) -> list[Accion]:
        """Exclusividad: solo pasan las acciones que pertenecen al estado actual."""
        permitidas = ACCIONES_POR_ESTADO[estado]
        validas = [a for a in acciones if a.tipo in permitidas]
        self.descartadas += len(acciones) - len(validas)
        return validas

    # ------------------------------------------------------------- fotograma
    def procesar(self, t: float, manos: list[Mano],
                 tamano: tuple[int, int] | None = None) -> tuple[EstadoMotor, list[Accion]]:
        """`tamano`: (ancho, alto) de la imagen (posición normalizada y puntero)."""
        cfg, s = self.cfg, self.cfg.seguimiento
        tamano = tamano or (640, 480)
        est = EstadoMotor(manos=len(manos), pausado=self.pausado, t_fotograma=t)
        acciones: list[Accion] = []

        siguiendo = self.t_ultima_mano is not None and t - self.t_ultima_mano <= s.tiempo_perdida_ms / 1000
        sel = self.selector.seleccionar(t, manos, siguiendo)
        est.seleccion, est.lado_sesion, est.ignoradas = sel.estado, sel.lado, sel.ignoradas
        mano = sel.mano
        if mano is None:
            return self._sin_mano(t, est, acciones)

        self.t_ultima_mano = t
        self._perdida_tratada = False
        centro = mano.centro_palma
        crudo, dedos = self.postura.analizar(mano, tamano[1])
        if (self.modo_mouse == MOUSE_CLICK and crudo in (Gesto.PUNO, Gesto.INCIERTO, Gesto.OTRO)
                and mano.dentro >= self.postura.visibilidad_minima
                and postura_de_clic(dedos, cfg.clic.apertura)):
            # Modo clic: flexionar el índice, el pulgar o los dos para juntar
            # las puntas sigue siendo la misma postura (nunca puño ni bloqueo).
            crudo = Gesto.INDICE
        an = self.analizador

        # ---- PRIORIDAD 1: puño claro -> bloqueo inmediato (sin esperar a estabilizar)
        self._n_puno = self._n_puno + 1 if puno_claro(crudo, dedos) else 0
        if not self.bloqueado and self._n_puno >= s.frames_bloqueo:
            self._bloquear(t, acciones)

        gesto = self.estabilizador.actualizar(crudo)
        if self.bloqueado:
            # Sale del bloqueo solo con una postura ESTABLE distinta del puño.
            if gesto not in (Gesto.PUNO, Gesto.INCIERTO, Gesto.NINGUNO):
                self.bloqueado = False
            else:
                gesto = Gesto.PUNO
        elif self.gesto in ACTIVOS and gesto != self.gesto:
            if self.gesto in CON_DESLIZAMIENTO and an.en_movimiento:
                # Durante un deslizamiento los dedos se desenfocan y la postura
                # "parpadea" (p. ej. DOS DEDOS -> ÍNDICE): se congela hasta que la mano para.
                gesto = self.gesto
            elif an.scroll_activo or self.gesto == Gesto.INDICE or \
                    gesto in (Gesto.INCIERTO, Gesto.OTRO, Gesto.NINGUNO):
                # Scroll o puntero en curso, o lectura dudosa: el cambio debe mantenerse un tiempo.
                if self._t_divergencia is None:
                    self._t_divergencia = t
                if t - self._t_divergencia < s.tiempo_gracia_gesto_ms / 1000:
                    gesto = self.gesto
        else:
            self._t_divergencia = None
        if gesto == Gesto.PUNO and not self.bloqueado:
            # Puño menos marcado: bloquea igualmente, al estabilizarse la postura.
            self._bloquear(t, acciones)
        if gesto != self.gesto:
            self._t_divergencia = None
            if self.gesto == Gesto.INDICE:
                self._cambiar_modo(MOUSE_DISABLED)
            self.gesto = gesto
            self.t_gesto = t
            self.mantenido_emitido = False
            an.reanclar()                       # separar gesto de movimiento

        h, v = self._ejes_permitidos()
        area_activa = cfg.area_control.activa
        if area_activa and self.area.esperando_reentrada:
            # Tras una acción de borde, nada hasta volver a entrar en el área.
            h = v = False
        eventos = an.actualizar(t, centro, mano.tamano_palma, horizontal=h, vertical=v)
        quieta_t = an.tiempo_quieta(t) if an.quieta else 0.0
        en_gesto = t - self.t_gesto

        # ---- activación
        if not self.armado and not self.pausado and not self.bloqueado:
            if not s.requiere_activacion:
                self.armado = gesto in ACTIVOS or self.armado
            elif gesto in ACTIVOS:
                est.progreso = min(1.0, quieta_t / max(s.tiempo_activacion_ms / 1000, 1e-3))
                if quieta_t >= s.tiempo_activacion_ms / 1000:
                    self.armado = True

        # ---- gestos mantenidos: pausa larga con puño (opcional) / reanudar / confirmar
        g = cfg.gestos
        if self.bloqueado:
            if g.pausa_puno and not self.pausado:
                est.progreso = min(1.0, en_gesto / (s.tiempo_pausa_ms / 1000))
                if en_gesto >= s.tiempo_pausa_ms / 1000 and not self.mantenido_emitido:
                    self.pausado = True
                    self.mantenido_emitido = True
                    acciones.append(Accion(TipoAccion.PAUSAR))
        elif self.pausado and gesto == Gesto.MANO_ABIERTA:
            est.progreso = min(1.0, quieta_t / (s.tiempo_reanudar_ms / 1000))
            if quieta_t >= s.tiempo_reanudar_ms / 1000:
                self.pausado = False
                self.armado = True
                self.mantenido_emitido = True
                an.reanclar()
                acciones.append(Accion(TipoAccion.REANUDAR))
        elif g.confirmacion_pulgar and gesto == Gesto.PULGAR_ARRIBA and not self.pausado:
            est.progreso = min(1.0, en_gesto / (s.tiempo_confirmacion_ms / 1000))
            if en_gesto >= s.tiempo_confirmacion_ms / 1000 and not self.mantenido_emitido:
                self.mantenido_emitido = True
                acciones.append(Accion(TipoAccion.CONFIRMAR))

        # ---- movimiento -> acciones discretas (solo si estaba permitido en este fotograma)
        for ev in eventos:
            if ev.tipo == "deslizamiento" and h:
                a = self._accion_deslizamiento(ev.direccion)
                if a is not None:
                    acciones.append(a)
            elif ev.tipo == "scroll" and gesto == Gesto.MANO_ABIERTA and v:     # modo "gesto"
                acciones.append(Accion(accion_scroll(ev.direccion, cfg.scroll.invertir), clics=ev.clics))

        estado = self._estado()
        activo = self.armado and not self.pausado and not self.bloqueado

        # ---- área de control: cruce de un borde -> una acción
        if area_activa:
            if acciones or an.scroll_activo:
                self.area.consumir()         # este movimiento ya produjo su acción
            # Se rearma solo con el movimiento terminado (mano en reposo, sin scroll).
            neutral = an.estado == EstadoMov.NEUTRAL and not an.scroll_activo and not acciones
            lec = self.area.actualizar(t, self._referencia_area(mano, tamano), puede_armar=neutral)
            if self.area.reentrada:
                an.reanclar()                # el regreso de la mano no es un deslizamiento
            if lec.cruce is not None:
                tipo, motivo = self._accion_borde(lec.cruce, estado, activo)
                if tipo is None:
                    lec.motivo = motivo
                else:
                    clics = cfg.scroll.clics_por_gesto if tipo in _SCROLL else 0
                    acciones.append(Accion(tipo, clics=clics))
                    lec.accion = tipo.value
                    self.area.disparo(t)
                    an.reanclar()            # cancela el deslizamiento que estuviera en curso
            est.area = lec
        elif self.area.zona != area.DESCONOCIDA or self.area.disparada:
            self.area.reiniciar()

        # ---- salidas continuas (exclusivas de su estado)
        if estado == EstadoGesto.ABIERTA and v and an.scroll_activo:
            est.scroll_objetivo = rueda_desde_mano(an.velocidad_scroll, cfg.scroll.invertir)
        self._scroll_ultimo = est.scroll_objetivo
        # ---- mouse: UN modo por fotograma (movimiento O clic, nunca los dos)
        modo = self._cambiar_modo(self.modo.decidir(
            t, estado == EstadoGesto.PUNTERO and activo and g.puntero, dedos), t)
        est.modo_mouse = modo
        if modo == MOUSE_MOVE:
            # Módulo A: el cursor sigue SOLO al landmark 8.
            est.puntero = self.puntero.actualizar(t, mano, tamano)
        elif modo == MOUSE_CLICK and g.clic_pinza:
            # Módulo B: solo las puntas 4 y 8; el cursor no se mueve (est.puntero
            # queda en None: la salida lo suelta donde esté).
            est.clic = self.clic.actualizar(t, dedos.pinza,
                                            crudo == Gesto.INDICE and dedos.pinza_fiable)
            if est.clic.clic:
                acciones.append(Accion(TipoAccion.CLIC_IZQUIERDO))

        acciones = self._filtrar(estado, acciones)

        # ---- estado para la interfaz
        est.estado = estado
        est.bloqueado = self.bloqueado
        est.mano = mano
        est.lateralidad = mano.lateralidad.upper()
        # En el modo clic se muestra la combinación reconocida (pulgar + índice),
        # no la extensión instantánea de cada uno (que cambia al pellizcar).
        est.dedos = (list(NOMBRES_DEDOS[:2]) + [n for n in dedos.nombres if n not in NOMBRES_DEDOS[:2]]
                     if modo == MOUSE_CLICK else dedos.nombres)
        est.gesto_crudo = crudo
        est.gesto = gesto
        est.movimiento = ejes.etiqueta_direccion(an.direccion)
        est.pausado = self.pausado
        est.armado = self.armado
        est.ancla = an.ancla
        est.centro = an.centro
        est.palma = an.palma or 0.0
        est.zona_muerta_px = est.palma * cfg.scroll.zona_muerta / cfg.movimiento.sensibilidad_vertical
        est.estado_dedos = dedos
        est.orientacion = estimar_orientacion(mano)
        est.scroll_velocidad = abs(est.scroll_objetivo)
        est.velocidad = float(np.linalg.norm(an.vel))
        est.corte_hz = an.filtro.corte
        est.descartadas = self.descartadas
        est.clasificacion = self._clasificacion(gesto, an.scroll_activo)
        est.interpretacion = self._interpretacion(gesto, an, h, v, cfg.scroll.invertir, est)
        if an.pos is not None and an.centro is not None:
            zx, zy = self.zonas_muertas()
            est.ejes = ejes.leer(an.pos, an.centro, est.palma, zx, zy, tamano)
        if self.bloqueado:
            est.seguimiento = f"BLOQUEADO · conf. {mano.puntuacion:.2f}"
        elif gesto == Gesto.INCIERTO:
            est.seguimiento = f"INCIERTO · visible {mano.dentro * 100:.0f}% · conf. {mano.puntuacion:.2f}"
        else:
            est.seguimiento = f"ESTABLE · conf. {mano.puntuacion:.2f}"
        if self.bloqueado:
            est.fase = "PUÑO — BLOQUEADO"
        elif self.pausado:
            est.fase = "PAUSADO"
        elif not self.armado:
            est.fase = "ACTIVANDO" if gesto in ACTIVOS else "MUESTRA LA MANO ABIERTA"
        elif modo != MOUSE_DISABLED:
            est.fase = modo
        elif an.estado == EstadoMov.ESPERANDO_NEUTRAL:
            est.fase = "ESPERANDO NEUTRAL"
        elif an.scroll_activo:
            est.fase = "SCROLL"
        else:
            est.fase = "ACTIVO"
        return est, acciones

    def etiquetas_area(self) -> dict[str, str]:
        """Acción que tendría cada borde del área con el gesto actual (para la vista)."""
        if not self.cfg.area_control.activa or self.bloqueado or self.pausado:
            return {}
        estado = self._estado()
        r = {}
        for borde in area.BORDES:
            opcion = getattr(self.cfg.area_control, CLAVE_BORDE[borde])
            if opcion == "ninguna":
                continue
            tipo = (accion_borde_auto(self.gesto, borde, self.cfg.scroll.invertir) if opcion == "auto"
                    else ACCION_BORDE.get(opcion))
            if tipo is not None and tipo in ACCIONES_POR_ESTADO[estado]:
                r[borde] = tipo.value
        return r

    def _referencia_area(self, mano: Mano, tamano: tuple[int, int]) -> tuple[float, float]:
        """Punto de referencia del área en fracciones de la imagen: el centro de
        la palma filtrado (estable) o la punta del índice."""
        w, h = tamano
        if self.cfg.area_control.referencia == "indice":
            p = mano.puntos[8, :2]
        else:
            p = self.analizador.pos if self.analizador.pos is not None else mano.centro_palma
        return float(p[0]) / w, float(p[1]) / h

    def _accion_borde(self, borde: str, estado: EstadoGesto, activo: bool) -> tuple[TipoAccion | None, str]:
        """Acción del borde cruzado, o (None, motivo) si no corresponde ninguna."""
        cfg = self.cfg
        opcion = getattr(cfg.area_control, CLAVE_BORDE[borde])
        if opcion == "ninguna":
            return None, "borde sin acción"
        if self.bloqueado:
            return None, "puño: bloqueado"
        if self.pausado:
            return None, "gestos en pausa"
        if not activo:
            return None, "mano sin activar (quieta un instante)"
        if opcion == "auto":
            tipo = accion_borde_auto(self.gesto, borde, cfg.scroll.invertir)
        else:
            tipo = ACCION_BORDE.get(opcion)
        if tipo is None or tipo not in ACCIONES_POR_ESTADO[estado]:
            return None, "sin acción para este gesto"
        g = cfg.gestos
        habilitado = (g.workspaces if tipo in _WS else g.scroll if tipo in _SCROLL
                      else g.pestanas_firefox if tipo in _PEST else True)
        if not habilitado:
            return None, "gesto desactivado"
        return tipo, ""

    @property
    def modo_mouse(self) -> str:
        return self.modo.modo

    def _cambiar_modo(self, nuevo: str, t: float | None = None) -> str:
        """Al cambiar de modo se detiene y se olvida lo del modo anterior."""
        if nuevo != self.modo_mouse:
            if self.modo_mouse == MOUSE_MOVE:
                self.puntero.reiniciar()     # sin objetivo: el cursor se para donde está
            if self.modo_mouse == MOUSE_CLICK:
                self.clic.reiniciar()        # una pinza a medias nunca termina en clic
            if (nuevo == MOUSE_CLICK and self.modo_mouse == MOUSE_MOVE and t is not None
                    and self.modo.via == "pinza"):
                # Entrada por la pinza directa: esa misma pinza ya cuenta. (Por la
                # «L», no: el pulgar recogido de antes no es una apertura.)
                self.clic.preparar(self.modo.referencia(t))
        self.modo.fijar(nuevo)
        return nuevo

    def _bloquear(self, t: float, acciones: list[Accion]) -> None:
        self.bloqueado = True
        self.armado = False                 # al abrir: volver a activarse
        self.estabilizador.forzar(Gesto.PUNO)
        self.gesto, self.t_gesto = Gesto.PUNO, t
        self.mantenido_emitido = False
        self._t_divergencia = None
        self._scroll_ultimo = 0.0
        self.analizador.reanclar()
        self._cambiar_modo(MOUSE_DISABLED)
        acciones.append(Accion(TipoAccion.BLOQUEAR))

    def _sin_mano(self, t: float, est: EstadoMotor, acciones: list[Accion]) -> tuple[EstadoMotor, list[Accion]]:
        s = self.cfg.seguimiento
        if self.t_ultima_mano is None or t - self.t_ultima_mano > s.tiempo_perdida_ms / 1000:
            if self.t_ultima_mano is not None:
                self._reiniciar_mano()
            est.fase = "PAUSADO" if self.pausado else "SIN MANO"
            est.estado = EstadoGesto.PAUSADO if self.pausado else EstadoGesto.SIN_MANO
            est.seguimiento = "SIN MANO"
            return est, acciones
        # Pérdida breve: se conserva el estado, pero sin acciones nuevas salvo
        # completar un deslizamiento rápido que salió del encuadre.
        self.area.cancelar_pendiente()
        if not self._perdida_tratada:
            self._perdida_tratada = True
            h, _ = self._ejes_permitidos()
            ev = self.analizador.al_perder(t, h)
            if ev is not None:
                a = self._accion_deslizamiento(ev.direccion)
                if a is not None:
                    acciones.append(a)
        estado = self._estado()
        if estado == EstadoGesto.ABIERTA and t - self.t_ultima_mano <= SCROLL_PERDIDA_S:
            est.scroll_objetivo = self._scroll_ultimo
            est.scroll_velocidad = abs(est.scroll_objetivo)
        if (estado == EstadoGesto.PUNTERO and self.armado and self.cfg.gestos.puntero
                and self.modo_mouse == MOUSE_MOVE
                and t - self.t_ultima_mano <= PUNTERO_PERDIDA_S and self.puntero.ultima is not None):
            est.puntero = self.puntero.ultima
        est.modo_mouse = self.modo_mouse
        est.fase = "SEGUIMIENTO PERDIDO"
        est.seguimiento = f"PERDIDO ({(t - self.t_ultima_mano) * 1000:.0f} ms)"
        est.estado = estado
        est.gesto = self.gesto
        est.armado = self.armado
        est.bloqueado = self.bloqueado
        return est, self._filtrar(estado, acciones)

    @staticmethod
    def _clasificacion(gesto: Gesto, scroll: bool) -> str:
        if gesto == Gesto.MANO_ABIERTA:
            return "PLANA" if scroll else "ABIERTA"
        return {Gesto.DOS_DEDOS: "DOS DEDOS", Gesto.PUNO: "PUÑO", Gesto.INDICE: "UN DEDO (ÍNDICE)",
                Gesto.PULGAR_ARRIBA: "PULGAR ARRIBA", Gesto.INCIERTO: "INCIERTA (sin acción)",
                Gesto.OTRO: "OTRA", Gesto.NINGUNO: "—"}.get(gesto, gesto.value)

    @staticmethod
    def _interpretacion(gesto: Gesto, an: AnalizadorMovimiento, h: bool, v: bool,
                        invertir: bool = False, est: EstadoMotor | None = None) -> str:
        """Qué significaría el movimiento actual (para depuración)."""
        if est is not None and est.modo_mouse == MOUSE_CLICK:
            if est.clic is not None and est.clic.estado in (pinza.PINCH_DETECTED, pinza.PINCH_HELD):
                return "CLIC IZQUIERDO"
            return "MODO CLIC (cursor quieto)"
        if est is not None and est.puntero is not None:
            return "MOVER PUNTERO"
        if an.scroll_activo and est is not None and est.scroll_objetivo:
            return "SCROLL ARRIBA" if est.scroll_objetivo > 0 else "SCROLL ABAJO"
        if an.scroll_activo:
            mano = "arriba" if an.desplazamiento_scroll() > 0 else "abajo"
            return accion_scroll(mano, invertir).value
        if not an.en_movimiento:
            return "—"
        vx, vy = an.vel
        if abs(vx) >= abs(vy) and h:
            tipo = MAPA_DESLIZAMIENTO.get((gesto, "derecha" if vx > 0 else "izquierda"))
            if tipo is not None:
                return tipo.value
        if abs(vy) > abs(vx) and v:
            return accion_scroll("abajo" if vy > 0 else "arriba", invertir).value
        return "—"
