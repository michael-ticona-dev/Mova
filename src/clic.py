"""MÓDULO B — detección del clic (lógica pura): juntar las puntas del índice
(landmark 8) y del pulgar (landmark 4) con la postura del puntero = UN clic
izquierdo. Su entrada es la distancia entre esas dos puntas (normalizada por
la palma, ver gestos.medir_pinza); su salida, si hay que hacer clic. Nunca
recibe ni modifica las coordenadas del cursor (puntero.py, módulo A).

Máquina de estados (una unión = un clic), con histéresis RELATIVA al
movimiento de las puntas (no solo umbrales fijos):
  READY           armado desde el primer fotograma del modo clic, con la
                  distancia de ese momento como referencia (máximo «con fuga»).
                  Llegar al modo ya con las puntas juntas no hace clic: desde
                  ahí no pueden bajar `recorrido`. Una «L» poco abierta (por
                  encima de `umbral_cierre`) tampoco, aunque se esté formando.
  PINCH_DETECTED  la distancia ha BAJADO `recorrido` desde la referencia y está
                  por debajo de `umbral_cierre` (margen de proximidad: no hace
                  falta que las puntas se toquen): tras `confirmacion_ms`, UN clic.
  PINCH_HELD      siguen juntas: no se repite.
  RELEASED        la distancia ha SUBIDO `recorrido_rearme` desde su mínimo (o
                  supera `umbral_apertura`) durante `liberacion_ms`: -> READY.
  (INACTIVO: fuera del modo clic o gesto desactivado; ESPERANDO ya no se usa
   para armar, se conserva como nombre de estado.)
Solo cuenta la DISTANCIA entre las puntas: da igual qué dedo se mueva o se
flexione (el modo clic, modo_clic.py, decide cuándo se usa este detector).

Por qué relativa: con umbrales fijos, una pinza suave (puntas a 0,35 palmas,
sin tocarse) y una «L» poco abierta (0,40) no se distinguen. Mirando cuánto
BAJAN las puntas, la «L» poco abierta se arma en su sitio y la pinza suave
hace clic; y para el siguiente clic basta con reabrir un poco. El temblor de
los landmarks con las puntas quietas nunca recorre `recorrido`: no hace clic.
La referencia (máximo) y el mínimo «fugan» FUGA palmas/s hacia la distancia
actual: un pico de ruido no queda guardado para siempre.

La distancia se suaviza con un filtro One Euro ligero (FILTRO_*).

Protecciones contra clics accidentales:
  * Recorrido mínimo para cerrar y para rearmar, y tope absoluto
    `umbral_cierre`: el ruido en reposo no produce clics ni rearmes.
  * `cooldown_ms` entre clics.
  * Una lectura dudosa de la postura impide el clic en ese fotograma (sin
    desarmar: si la siguiente es buena, el clic llega).
  * Salir del modo clic (otro gesto, puño, mano perdida) lo reinicia todo.

El clic no toca el puntero: se ejecuta donde esté el cursor en ese momento.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .configuracion import ConfigClic
from .movimiento import OneEuro

INACTIVO = "INACTIVO"              # fuera del modo clic o gesto desactivado
ESPERANDO = "ESPERANDO"            # (compatibilidad) sin armar
READY = "READY"                    # armado: bajar las puntas hará clic
PINCH_DETECTED = "PINCH_DETECTED"  # cerrando: confirmando / clic registrado en este fotograma
PINCH_HELD = "PINCH_HELD"          # clic hecho y puntas aún juntas: sin repetir
RELEASED = "RELEASED"              # reabriendo tras el clic: rearmando

# Filtro de la distancia (palmas): en reposo corta a FILTRO_MIN_CUTOFF Hz y sube
# con la velocidad. Medido (sintético, 30 FPS): +1 fotograma de retraso en una
# pinza normal y clics duplicados con ruido fuerte de 14 a 4 por cada 100.
FILTRO_MIN_CUTOFF = 2.5
FILTRO_BETA = 0.5
FILTRO_D_CUTOFF = 1.0
FUGA = 0.15                  # palmas/s: el mínimo (rearme) sigue a la distancia
# Referencia del cierre: la distancia MÁXIMA de los últimos VENTANA_REF_S. Una
# pinza en marcha la conserva; con las puntas quietas cerca del umbral se
# olvida enseguida y el temblor no puede «recorrer» lo que pide `recorrido`.
VENTANA_REF_S = 0.5
# Adaptación al ruido: se estima el temblor de la distancia (media de |Δ| entre
# fotogramas, con constante de tiempo RUIDO_TAU_S) y los recorridos exigidos
# crecen K_RUIDO·σ; si es grande, los umbrales absolutos se separan además lo
# que K_RUIDO·σ supere MARGEN_RUIDO. Cada |Δ| se recorta a
# max(RUIDO_RECORTE_MIN, RUIDO_RECORTE_K · media): los saltos del propio gesto
# apenas cuentan, pero si el ruido crece de verdad la estimación lo sigue.
RUIDO_TAU_S = 1.0
RUIDO_RECORTE_MIN = 0.04
RUIDO_RECORTE_K = 3.0
K_RUIDO = 2.0
K_RUIDO_REARME = 2.0
MARGEN_RUIDO = 0.05


@dataclass
class LecturaClic:
    estado: str = INACTIVO
    distancia: float = 0.0       # puntas, en longitudes de palma (filtrada)
    cruda: float = 0.0           # la misma, sin filtrar (diagnóstico)
    umbral: float = 0.0          # distancia a la que haría clic ahora (0 = sin armar)
    ruido: float = 0.0           # σ estimada del temblor de la distancia (palmas)
    progreso: float = 0.0        # 0..1 de la confirmación del cierre
    clic: bool = False           # se hizo clic en este fotograma
    t_clic: float = -1e9         # instante del último clic
    fallo: str = ""              # por qué la última unión no hizo clic (diagnóstico)
    t_fallo: float = -1e9


class DetectorClic:
    def __init__(self, cfg: ConfigClic, filtrar: bool = True):
        """`filtrar=False`: sin suavizar la distancia (pruebas de la máquina de estados)."""
        self.cfg = cfg
        self.filtrar = filtrar
        self.t_clic = -1e9           # el cooldown sobrevive a los reinicios
        self._filtro = OneEuro(FILTRO_MIN_CUTOFF, FILTRO_BETA, FILTRO_D_CUTOFF)
        self.fallo, self.t_fallo = "", -1e9
        # El ruido es de la cámara y la luz, no del gesto: sobrevive a los reinicios.
        self.ruido = 0.0             # σ estimada de la distancia filtrada (palmas)
        self._mad = 0.0
        self._n_ruido = 0
        self.reiniciar()

    def reiniciar(self) -> None:
        self.armado = False
        self.pulsado = False
        self._t_cierre: float | None = None
        self._t_apertura: float | None = None
        self._t_prev: float | None = None
        self._cruda_prev: float | None = None
        self._ref = 0.0              # máximo de la ventana
        self._ventana: deque = deque(maxlen=64)   # (t, distancia) de los últimos VENTANA_REF_S
        self._min = 0.0              # mínimo con fuga desde el clic
        self._intento: float | None = None   # mínimo de una bajada en curso (diagnóstico)
        self._motivo = ""
        self._filtro.reiniciar()
        self.lectura = LecturaClic(t_clic=self.t_clic, fallo=self.fallo, t_fallo=self.t_fallo)

    def preparar(self, referencia: float | None) -> None:
        """Al entrar en el modo clic: armar con la distancia de las puntas de
        hace un momento (aún separadas), para que la pinza con la que se entra
        haga clic. Sin referencia, se arma con la del primer fotograma."""
        if referencia is not None and not self.pulsado:
            self._armar(referencia)

    def _armar(self, d: float, t: float | None = None) -> None:
        self.armado = True
        self._ref = d
        self._ventana.clear()
        self._ventana.append((t, d))     # t None = vale hasta el primer fotograma
        self._intento = None

    def actualizar(self, t: float, distancia: float, postura_valida: bool) -> LecturaClic:
        """Un fotograma en el modo clic. `distancia`: puntas 4-8 en longitudes
        de palma; `postura_valida`: medio, anular y meñique sin extender."""
        c = self.cfg
        cruda = distancia
        d = min(distancia, 3.0)
        if self.filtrar:
            d = float(self._filtro(t, d))
        dt = 0.0 if self._t_prev is None else max(t - self._t_prev, 0.0)
        self._t_prev = t
        bruta = min(distancia, 3.0)
        if self._cruda_prev is not None and dt > 0:
            self._n_ruido += 1           # arranque: media de las primeras muestras
            a = max(min(1.0, dt / RUIDO_TAU_S), 1.0 / self._n_ruido)
            self._mad += a * (min(abs(bruta - self._cruda_prev),
                                  max(RUIDO_RECORTE_MIN, RUIDO_RECORTE_K * self._mad)) - self._mad)
            # |Δ| medio de ruido blanco = 1,13·σ_cruda; tras el filtro, σ ~1,85 veces
            # menor (medido: estimada/real 0,96-1,02 con ruido de 1,5 a 7 mm)
            self.ruido = self._mad / 1.13 / (1.85 if self.filtrar else 1.0)
        self._cruda_prev = bruta
        fuga = FUGA * dt
        lec = LecturaClic(distancia=d, cruda=cruda, t_clic=self.t_clic)

        if self.pulsado:
            # Rearme: subir `recorrido_rearme` (más el margen del ruido) desde
            # el mínimo, o abrir del todo.
            self._min = min(d, self._min + fuga)
            m = self._margen_ruido()
            nivel = min(c.apertura + m, self._min + c.paso_rearme + K_RUIDO_REARME * self.ruido)
            if d >= nivel:
                if self._t_apertura is None:
                    self._t_apertura = t
                if t - self._t_apertura >= c.liberacion_ms / 1000 - 1e-9:
                    self.pulsado = False
                    self._t_apertura = None
                    self._armar(d)
            else:
                self._t_apertura = None
        elif not self.armado:
            self._armar(d)                   # primer fotograma del modo clic

        if self.armado:
            v = self._ventana
            if v and v[0][0] is None:
                v[0] = (t, v[0][1])              # referencia de preparar(): cuenta desde ahora
            v.append((t, d))
            while v and t - v[0][0] > VENTANA_REF_S + 1e-9:
                v.popleft()
            self._ref = max(x for _, x in v)
            umbral = min(c.cierre - self._margen_ruido(),
                         self._ref - c.paso - K_RUIDO * self.ruido)
            lec.umbral = max(umbral, 0.0)
            # Diagnóstico: una bajada clara que vuelve a subir sin clic = fallo.
            if d <= self._ref - c.paso / 2:
                self._intento = d if self._intento is None else min(self._intento, d)
            elif self._intento is not None and d >= self._ref - c.paso / 4:
                self._registrar_fallo(t, umbral)
            if d <= umbral:
                if not postura_valida:
                    self._t_cierre = None
                    self._motivo = "postura no válida"
                elif t - self.t_clic < c.cooldown_ms / 1000:
                    self._t_cierre = None
                    self._motivo = "cooldown"
                else:
                    if self._t_cierre is None:
                        self._t_cierre = t
                    lec.progreso = min(1.0, (t - self._t_cierre) / max(c.confirmacion_ms / 1000, 1e-6))
                    if t - self._t_cierre >= c.confirmacion_ms / 1000 - 1e-9:
                        self.pulsado, self.armado = True, False
                        self._t_cierre, self._intento, self._motivo = None, None, ""
                        self._min = d
                        self.t_clic = t
                        lec.clic, lec.t_clic, lec.progreso = True, t, 1.0
            else:
                self._t_cierre = None
        if lec.clic or self._t_cierre is not None:
            lec.estado = PINCH_DETECTED
        elif self.pulsado:
            lec.estado = RELEASED if self._t_apertura is not None else PINCH_HELD
        else:
            lec.estado = READY if self.armado else ESPERANDO
        lec.fallo, lec.t_fallo, lec.ruido = self.fallo, self.t_fallo, self.ruido
        self.lectura = lec
        return lec

    def _margen_ruido(self) -> float:
        """Cuánto se separan los umbrales absolutos si el ruido estimado es grande."""
        return max(0.0, K_RUIDO * self.ruido - MARGEN_RUIDO)

    def _registrar_fallo(self, t: float, umbral: float) -> None:
        c = self.cfg
        m = self._intento
        if self._motivo:
            motivo = self._motivo
        elif m > c.cierre:
            motivo = f"no bajó de {c.cierre:.2f} (mín {m:.2f})"
        else:
            motivo = f"bajada corta (mín {m:.2f}, hacía falta {umbral:.2f})"
        self.fallo, self.t_fallo = motivo, t
        self._intento, self._motivo = None, ""
