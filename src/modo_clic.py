"""PROCESO A — reconocimiento del MODO del mouse (lógica pura): ¿mover con el
índice o hacer clic con índice + pulgar? No mide la pinza ni hace clics
(eso es clic.py, proceso B) y no toca el cursor (puntero.py).

Máquina de estados persistente, con histéresis en las condiciones y en el
tiempo, sobre medidas del pulgar suavizadas (filtro One Euro ligero):

  MOUSE_MOVE  -> MOUSE_CLICK   pulgar extendido (puntuación filtrada ≥
                               ENTRADA_PULGAR) durante FRAMES_ENTRADA fotogramas
                               («L»), o
                               PINZA DIRECTA: la punta del pulgar llega a la del
                               índice (distancia ≤ cierre + MARGEN_ENTRADA y
                               dominancia < DOMINANCIA_ENTRADA: va hacia ella,
                               no descansa sobre los otros dedos),
                               sin pasar por la «L». Al pellizcar, el pulgar
                               nunca se lee «extendido»: sin esta vía, juntar
                               los dedos desde «solo índice» no hacía clic.
                               El detector del clic recibe como referencia la
                               distancia máxima de los últimos VENTANA_REFERENCIA_S
                               (con las puntas aún separadas): esa misma pinza
                               hace clic.
  MOUSE_CLICK                  se mantiene con CUALQUIER flexión del índice o
                               del pulgar: no depende de su extensión.
  MOUSE_CLICK -> MOUSE_MOVE    solo con una condición claramente distinta y
                               estable: índice extendido, pulgar claramente
                               doblado (≤ SALIDA_PULGAR) y puntas claramente
                               separadas (≥ PINZA_LEJOS), mantenida
                               SALIDA_CLIC_S con el pulgar recogido junto a la
                               palma DURANTE TODO ese tiempo, o
                               SALIDA_CLIC_LENTA_S si no.
  cualquiera  -> MOUSE_DISABLED  fuera del gesto del puntero (otro gesto, puño,
                               pausa, mano perdida más de lo tolerado).

Entre ENTRADA_PULGAR y SALIDA_PULGAR (y entre umbral_apertura y PINZA_LEJOS)
nada cambia: el ruido de los landmarks no hace parpadear el modo.
"""

from __future__ import annotations

from collections import deque

from .gestos import EstadoDedos
from .movimiento import OneEuro

MOUSE_MOVE = "MOUSE_MOVE"
MOUSE_CLICK = "MOUSE_CLICK"
MOUSE_DISABLED = "MOUSE_DISABLED"

ENTRADA_PULGAR = 0.60        # puntuación del pulgar para entrar en el modo clic
SALIDA_PULGAR = 0.25         # ... y para considerarlo claramente doblado al salir
FRAMES_ENTRADA = 2           # fotogramas seguidos confirmando índice + pulgar
PINZA_LEJOS = 0.70           # puntas claramente separadas para salir (palmas)
# Pulgar recogido junto a la palma (solo índice): punta a ≤ 1,0 anchos de
# palma del centro (sintético: recogido 0,56-0,98; opuesto para pellizcar
# 1,17, y con ruido de 4 mm su valor filtrado baja a ~1,05).
LEJANIA_PULGAR_RECOGIDO = 1.0
# Pinza directa (sintético: pulgar recogido, índice doblándose o puño:
# dominancia 2,6-9; pinza directa a 0,25 palmas: 0,70; tocando: 0,03).
# Se entra con las puntas a menos de clic.cierre + MARGEN_ENTRADA (0,45 por
# defecto): un poco antes del umbral del clic, para que el detector vea el cruce.
MARGEN_ENTRADA = 0.10
DOMINANCIA_ENTRADA = 1.5     # medido: 1,0 perdía pinzas suaves; los casos falsos están en ≥ 2,6
ALCANCE_ENTRADA = 0.55       # la punta del índice no está metida en la palma (puño)
VENTANA_REFERENCIA_S = 0.6
SALIDA_CLIC_S = 0.12         # «solo índice» claro, con el pulgar recogido
SALIDA_CLIC_LENTA_S = 1.0    # ... con el pulgar doblado pero no recogido (p. ej. enfrente del índice)
# Filtro de las medidas del pulgar: ligero (en reposo 2,5 Hz, al moverse más).
FILTRO_MIN_CUTOFF = 2.5
FILTRO_BETA = 0.5


class ModoMouse:
    def __init__(self, cfg_clic=None):
        self.cfg_clic = cfg_clic
        self._f_pulgar = OneEuro(FILTRO_MIN_CUTOFF, FILTRO_BETA)
        self._f_lejania = OneEuro(FILTRO_MIN_CUTOFF, FILTRO_BETA)
        self._f_pinza = OneEuro(FILTRO_MIN_CUTOFF, FILTRO_BETA)
        self.reiniciar()

    def reiniciar(self) -> None:
        self.modo = MOUSE_DISABLED
        self._n_entrada = 0
        self._t_salida: float | None = None
        self._t_recogido: float | None = None
        self._historia: deque = deque(maxlen=40)   # (t, pinza filtrada) recientes
        self.via = ""                # cómo se entró al modo clic (diagnóstico)
        for f in (self._f_pulgar, self._f_lejania, self._f_pinza):
            f.reiniciar()
        self.pulgar = 0.0            # medidas filtradas (para el diagnóstico)
        self.lejania = 0.0
        self.pinza = 0.0

    def _filtrar(self, t: float, d: EstadoDedos) -> None:
        self.pulgar = float(self._f_pulgar(t, d.puntuacion[0]))
        self.lejania = float(self._f_lejania(t, d.pulgar_lejania))
        self.pinza = float(self._f_pinza(t, min(d.pinza, 3.0)))
        self._historia.append((t, self.pinza))

    def referencia(self, t: float) -> float | None:
        """Distancia máxima de las puntas en los últimos VENTANA_REFERENCIA_S."""
        v = [p for tt, p in self._historia if t - tt <= VENTANA_REFERENCIA_S]
        return max(v) if v else None

    def decidir(self, t: float, en_puntero: bool, d: EstadoDedos | None) -> str:
        """Modo propuesto para este fotograma (no lo aplica: ver `fijar`)."""
        if not en_puntero or d is None:
            self._n_entrada = 0
            self._t_salida = self._t_recogido = None
            self._historia.clear()
            return MOUSE_DISABLED
        self._filtrar(t, d)
        if self.modo != MOUSE_CLICK:
            self._n_entrada = self._n_entrada + 1 if self.pulgar >= ENTRADA_PULGAR else 0
            if self._n_entrada >= FRAMES_ENTRADA:
                self.via = "L"
                return MOUSE_CLICK
            entrada = (self.cfg_clic.cierre if self.cfg_clic is not None else 0.35) + MARGEN_ENTRADA
            if (d.pinza <= entrada and d.pinza_dominancia < DOMINANCIA_ENTRADA
                    and d.alcance_indice >= ALCANCE_ENTRADA and not any(d.extendidos[2:])):
                self.via = "pinza"
                return MOUSE_CLICK
            return MOUSE_MOVE
        solo_indice = (d.extendidos[1] and self.pulgar <= SALIDA_PULGAR and self.pinza >= PINZA_LEJOS)
        if not solo_indice:
            self._t_salida = self._t_recogido = None
            return MOUSE_CLICK
        if self._t_salida is None:
            self._t_salida = t
        if self.lejania > LEJANIA_PULGAR_RECOGIDO:
            self._t_recogido = None          # el pulgar recogido debe mantenerse todo el tiempo
        elif self._t_recogido is None:
            self._t_recogido = t
        rapida = self._t_recogido is not None and t - self._t_recogido >= SALIDA_CLIC_S - 1e-6
        lenta = t - self._t_salida >= SALIDA_CLIC_LENTA_S - 1e-6
        return MOUSE_MOVE if rapida or lenta else MOUSE_CLICK

    def fijar(self, modo: str) -> None:
        if modo != self.modo:
            self._n_entrada = 0
            self._t_salida = self._t_recogido = None
            self.modo = modo
