# Gestos Hyprland

Control gestual del escritorio Linux (Hyprland / Wayland) con la webcam, al
estilo de Huawei Air Gestures. Todo se procesa en local, en CPU, y la cámara
solo está abierta mientras la aplicación está en marcha.

```bash
cd /home/windows/hyprland/gestos-hyprland
python main.py              # o: .venv/bin/python main.py
```

`python main.py` con el Python del sistema reemplaza el proceso (exec) por el
del entorno virtual `.venv`, así que no hace falta activarlo.

Salir: **ESC**, cerrar la ventana o Ctrl+C en la terminal. En los tres casos se
detiene el reconocimiento, se libera la cámara y el proceso termina.

## Gestos

| Gesto | Movimiento | Acción |
|---|---|---|
| Mano abierta, quieta ~0,2 s | — | Activa la navegación (arco de progreso alrededor de la palma) |
| Mano abierta (5 dedos) | deslizar ← (X negativo) | Workspace siguiente (1 → 2 → 3) |
| Mano abierta (5 dedos) | deslizar → (X positivo) | Workspace anterior (3 → 2 → 1) |
| Mano plana (5 dedos) | subir (Y negativo) y mantener | Scroll continuo hacia **abajo**, proporcional al desplazamiento |
| Mano plana (5 dedos) | bajar (Y positivo) y mantener | Scroll continuo hacia **arriba** |
| Dos dedos (índice + medio, resto doblados) | deslizar ← (X negativo) | Pestaña siguiente de Firefox (Ctrl+Tab) |
| Dos dedos (índice + medio, resto doblados) | deslizar → (X positivo) | Pestaña anterior de Firefox (Ctrl+Shift+Tab) |
| Solo el índice (pulgar, medio, anular y meñique doblados) | mover la punta | **Mueve el puntero** (MOUSE_MOVE) |
| Índice + pulgar en «L» (medio, anular y meñique doblados) | juntar las puntas | **Clic izquierdo**, uno por unión; el cursor **no se mueve** (MOUSE_CLICK) |
| **Puño cerrado** | — | **BLOQUEO TOTAL** inmediato mientras se mantiene (prioridad sobre todo) |
| Puño mantenido ~0,7 s (opcional, `gestos.pausa_puno`) | — | Pausa persistente hasta mostrar la mano abierta quieta ~0,9 s |
| Pulgar arriba mantenido ~0,6 s | — | Confirmación (notificación de Hyprland) |
| Mano abierta o dos dedos, activada | **cruzar un borde del área de control** | Una vez la acción de ese borde (ver «Área de control») |

### Máquina de estados

Cada acción pertenece a un único estado y el motor descarta cualquier otra
(`ACCIONES_POR_ESTADO` en `src/controlador.py`). Dos estados nunca actúan a la vez.

| Estado | Acciones permitidas |
|---|---|
| SIN MANO | ninguna |
| INCIERTO | ninguna (lectura dudosa, mano tapada o cortada por el borde) |
| PUÑO — BLOQUEADO | ninguna; al entrar cancela las acciones pendientes y para el puntero y el scroll **en el acto** |
| UN DEDO — PUNTERO | el mouse: MOUSE_MOVE (solo índice: mover) o MOUSE_CLICK (índice + pulgar: clic, cursor quieto); nunca los dos |
| DOS DEDOS — PESTAÑAS | solo Ctrl+Tab / Ctrl+Shift+Tab (horizontal, solo si Firefox está enfocado) |
| MANO ABIERTA — WORKSPACES Y SCROLL | workspaces (horizontal) y scroll (vertical) |
| PULGAR ARRIBA | solo confirmar |

**Puño = prioridad de seguridad.** Basta con 2 fotogramas seguidos de puño
claro (`seguimiento.frames_bloqueo`) para bloquear, aunque haya un
deslizamiento, un scroll o el puntero en curso. Un puño menos marcado bloquea
igualmente en cuanto la postura se estabiliza. Al abrir la mano, primero hace
falta una postura **estable** distinta del puño y después volver a activarse
(quedarse quieto ~0,2 s) antes de cualquier acción.

### Puntero con el índice

- Lo controla la punta del índice. El **área** de la imagen indicada en
  `puntero.area_*` (la calibración la ajusta a tu recorrido) se mapea a la
  pantalla completa del monitor enfocado, recortada siempre a sus límites.
- Solo se activa cuando el clasificador confirma el gesto (postura estable) y
  la mano está activada, y **solo con el pulgar doblado**. Al extender el
  pulgar («L») el cursor se para en el acto: es el modo clic (ver abajo).
- **Filtrado:** filtro One Euro adaptativo sobre la punta (en reposo corta el
  temblor; en movimiento rápido apenas retrasa), más una zona muerta
  "pegajosa" (`zona_muerta_px`) que deja el cursor quieto cuando el dedo vibra.
- **Interpolación a 120 Hz:** la cámara da 30 fotogramas/s, pero el cursor se
  mueve con un muelle críticamente amortiguado (`suavizado_ms`), con velocidad
  y aceleración limitadas (`velocidad_maxima`, `aceleracion`) y sin pasarse del
  objetivo. Al activarse parte de la posición **real** del cursor y se desliza
  hasta el dedo: no hay saltos al entrar, al salir ni al recuperar el seguimiento.
- **Seguimiento de velocidad** (`prediccion`, 0..1): el muelle sigue también la
  velocidad del objetivo (estimada entre dos fotogramas) y prolonga el objetivo
  a esa velocidad durante, como mucho, un intervalo de fotograma. A velocidad
  constante el cursor no se queda atrás ni avanza «a saltos» de 30 Hz; con el
  dedo quieto no actúa. En simulación (ruido de landmarks de 2 px, 45 ms de
  cámara) el retraso total bajó de 167/125/167 ms a 125/92/100 ms
  (lento/medio/rápido) con menos temblor en reposo (σ 2,2 → 1,7 px) y
  sobreoscilación ≤ 5 px. `prediccion: 1` reduce más el retraso pero se pasa
  ~30 px al frenar en seco.
- **Pérdida breve** (< 150 ms): el puntero conserva su último objetivo y
  termina el recorrido suavemente en vez de pararse en seco.
- Se envía a Hyprland por IPC (`hl.dsp.cursor.move`, ~0,05 ms), solo cuando
  cambia el píxel.

### Dos modos del mouse: mover o hacer clic

Dentro del gesto UN DEDO — PUNTERO el motor decide en cada fotograma **un**
modo (`modo_mouse`, fila «FASE» del diagnóstico); movimiento y clic nunca
funcionan a la vez:

| Dedos levantados | Modo | Qué hace |
|---|---|---|
| Solo el índice | MOUSE_MOVE | el cursor sigue a la punta del índice (landmark 8); sin clic |
| Índice + pulgar («L») | MOUSE_CLICK | el cursor se queda quieto; juntar las puntas 4 y 8 = clic |
| Solo el pulgar, puño, otros gestos, pausa | MOUSE_DISABLED | ni movimiento ni clic (los demás gestos siguen igual) |

- **Dos procesos separados.** El *modo* lo reconoce `src/modo_clic.py`; la
  *pinza* (distancia 4-8 y clic), `src/clic.py`. Detectar la pinza nunca
  cambia el modo.
- **Entrar en el modo clic**, por dos vías:
  - **«L»:** pulgar extendido confirmado en 2 fotogramas seguidos (~70-100 ms
    con el filtro). Un fotograma suelto no cambia nada.
  - **Pinza directa:** desde «solo índice», llevar la punta del pulgar a la
    del índice (puntas a menos de `clic.cierre` + 0,10 palmas y el pulgar
    yendo hacia el índice, no apoyado en los otros dedos). **Esa misma pinza
    hace clic**: no hace falta pasar antes por la «L». Al pellizcar, el pulgar
    nunca se lee «extendido»; antes, una pinza directa no hacía clic nunca
    (0 de 36 en la simulación) y había que repetirla hasta que el pulgar se
    viera levantado. Doblar el índice con el pulgar recogido, o cerrar el
    puño, no entra (medido: 0 fotogramas en 100 s).
- **El modo clic persiste** aunque flexiones el índice, el pulgar o los dos:
  ya no depende de su extensión. Una pinza flexionada nunca se lee como puño
  (ni bloquea) mientras la punta del índice no esté metida en la palma
  (`gestos.postura_de_clic`). Con el índice enrollado del todo, como en un
  puño, la seguridad manda y bloquea.
- **Salir (volver a mover)** exige una condición claramente distinta y
  estable: índice extendido, pulgar claramente doblado (puntuación ≤ 0,25;
  para entrar hace falta ≥ 0,60) y puntas claramente separadas (≥ 0,70
  palmas; el clic se rearma antes: al reabrir 0,15 o pasar de 0,50), mantenida 0,12 s con el pulgar
  recogido contra la palma todo ese tiempo, o 1 s si el pulgar está doblado
  pero no recogido (p. ej. enfrente del índice, preparado para pellizcar).
- **Suavizado ligero, sin retraso perceptible:** filtro One Euro (2,5 Hz en
  reposo, más rápido al moverse) sobre las medidas del pulgar que deciden el
  modo y sobre la distancia entre puntas. Medido con manos sintéticas: +1
  fotograma (33 ms) en una pinza normal; con ruido fuerte (σ 0,10-0,14
  palmas), 0 clics duplicados en 100 pinzas una vez estimado el ruido. El cursor no se filtra aquí (sigue igual).
- **En pantalla** se dibuja la combinación reconocida: en el modo clic, pulgar
  e índice siempre como activos (la barra de cada dedo sigue mostrando su
  puntuación instantánea). Antes se dibujaba la lectura de cada fotograma, y
  al flexionar el pulgar parpadeaba.
- **Pérdidas temporales:** si MediaPipe pierde la mano menos de
  `seguimiento.tiempo_perdida_ms` (350 ms) se conserva el modo, sin
  movimiento ni clic; si la pérdida es real, se olvida. Un fotograma suelto
  con la punta del pulgar mal estimada no hace clic.
- **Al cambiar de modo** se olvida el anterior: el puntero empieza de cero
  desde la punta del índice; una pinza a medias se cancela sin clic.
- El clic se hace donde se quedó el cursor. Curvar el índice al pellizcar ya
  no mueve el cursor.

### Clic de pinza: índice + pulgar (`src/clic.py`)

En el modo clic, junta la punta del índice (landmark 8) con la del pulgar (4)
como si pulsaras el botón de un ratón invisible: **un clic izquierdo** donde
esté el cursor.

| Acción | Resultado |
|---|---|
| Índice solo | mover el cursor |
| Índice solo → juntar el pulgar con el índice | 1 clic izquierdo (pinza directa) |
| Índice + pulgar separados («L») | cursor quieto, sin clic |
| Juntar las puntas | 1 clic izquierdo |
| Mantenerlas juntas (segundos) | nada más |
| Separar y volver a juntar | otro clic (N uniones = N clics) |

Máquina de estados (`src/clic.py`, visible en la fila «CLIC» del diagnóstico):

1. **READY**: armado desde el primer fotograma del modo clic, tomando como
   referencia la distancia de ese momento (línea gris entre las puntas).
2. **PINCH_DETECTED**: la distancia ha **bajado** `clic.recorrido` (0,12 palmas)
   desde la referencia y está por debajo de `clic.umbral_cierre` (0,35):
   **un** clic en ese mismo fotograma (`confirmacion_ms` = 0; destello ámbar).
3. **PINCH_HELD**: siguen juntas; no se repite.
4. **RELEASED**: la distancia ha **subido** `clic.recorrido_rearme` (0,15) desde
   su mínimo, o supera `clic.umbral_apertura` (0,50), durante
   `clic.liberacion_ms` (60 ms): se rearma y vuelve a **READY**.
5. Nueva unión: otro clic (como mínimo `clic.cooldown_ms`, 200 ms, después del anterior).

- **Distancia normalizada:** distancia 3D entre las puntas (landmarks del mundo)
  dividida por la longitud de la palma (muñeca → nudillo medio). Vale igual
  cerca o lejos de la cámara y con la mano girada; nunca son píxeles.
- **Histéresis relativa al movimiento** (no solo umbrales fijos): cuenta cuánto
  bajan o suben las puntas. Así una pinza suave que no llega a tocar hace clic
  (margen de proximidad hasta 0,35 palmas), una «L» poco abierta se arma en su
  sitio sin hacer clic, y para el siguiente clic basta con reabrir un poco. La
  referencia del cierre es la distancia máxima de los últimos 0,5 s: una
  pinza en marcha la conserva, y con las puntas quietas cerca del umbral se
  olvida enseguida (el temblor no hace clic). El mínimo del rearme «fuga»
  0,15 palmas/s.
- **Se adapta al ruido:** estima el temblor de la distancia (σ, visible en la
  fila «CLIC») y suma 2σ a los recorridos exigidos; si 2σ supera 0,05 palmas,
  además separa los umbrales absolutos. La estimación es de la cámara y la luz,
  no del gesto: sobrevive al salir y volver al modo clic.
- **Sensibilidad configurable con un solo número:** `clic.sensibilidad`
  (1,0; rango 0,5-2,0). 1,3 = umbral de cierre ×1,3 y recorridos ÷1,3 (más
  fácil); 0,8 = más exigente. También se pueden ajustar por separado
  `umbral_cierre`, `umbral_apertura`, `recorrido` y `recorrido_rearme`.
- **Prueba real (30 intentos):** `tools/probar_clic.py` guía 6 tipos de
  pinza × 5 (lenta, rápida, suave, pulgar flexionado, índice flexionado,
  ambos), cuenta clics detectados y perdidos, dice por qué se perdió cada uno,
  mide latencia, FPS y tiempo de proceso, y guarda los landmarks: con
  `--repetir prueba_clic.npz` se vuelve a analizar sin repetir la prueba.
- **Landmark del pulgar defectuoso:** si la última falange del pulgar (3 → 4)
  sale más larga de lo físicamente posible (> 0,70 palmas), esa lectura no
  puede hacer clic (sin retrasar las pinzas rápidas de verdad).
- **Diagnóstico:** la fila «CLIC» muestra estado, distancia filtrada y cruda,
  la distancia a la que hará clic, el ruido σ y, durante 3 s, el motivo del
  último intento fallido («no bajó de 0,35», «bajada corta», «postura no
  válida», «cooldown»). Junto a la línea de la pinza, en el vídeo:
  `distancia/umbral`. FPS y ms por fotograma, en las filas de siempre.
- **Solo cuenta la distancia entre las puntas**, no la extensión de los
  dedos: ninguno tiene que seguir extendido durante la pinza. Llegar al modo
  clic con las puntas ya juntas no hace clic (no pueden bajar más). Una
  lectura dudosa impide el clic en ese fotograma, pero no desarma.
- **El índice curvado al pellizcar no rompe la postura:** con las puntas
  juntas, la punta del índice lejos de la palma y el índice claramente más
  extendido que los otros tres, sigue siendo el puntero (no INCIERTA ni PUÑO;
  un puño flojo no cumple esas condiciones).
- **El índice mueve; el pulgar solo hace clic.** El cursor (módulo A,
  `puntero.py`) usa exclusivamente el landmark 8 (punta del índice): ni el
  pulgar, ni promedios, ni otro punto de referencia, y solo en MOUSE_MOVE.
  El clic (módulo B, `clic.py`) solo lee la distancia 4-8, solo en
  MOUSE_CLICK, y no recibe ni toca el cursor.
- Se envía por el dispositivo uinput propio (pulsar + soltar, ~1 ms, sin
  procesos) y, si no está disponible, con `ydotool click 0xC0`. Un clic que
  no pudo salir en 0,4 s se descarta (ya no caería donde apuntabas).
- Se desactiva con `gestos.clic_pinza` o la casilla de la interfaz.

### Una sola persona, una sola mano (`src/seleccion.py`)

- Se fija la primera mano estable de la sesión **y su lado** (votación de varios
  fotogramas). Mientras se sigue, solo se acepta la mano que está donde se
  espera (continuidad de posición y tamaño). Cualquier otra mano se ignora
  aunque sea más grande, y nunca puede ejecutar acciones.
- Si la mano seguida desaparece, el estado pasa a SIN MANO. Durante
  `tiempo_recuperacion_ms` solo se recupera una mano del mismo lado cerca de
  donde se perdió; después, del mismo lado en cualquier sitio. La mano
  recuperada debe volver a activarse.
- El botón **Cambiar de mano** de la interfaz libera la mano y el lado fijados.
- **Detector de personas: evaluado y descartado.** MediaPipe Pose añadiría
  ~15-30 ms de CPU por fotograma (la inferencia de manos ya ocupa ~20 ms de
  los 33 disponibles) y no indica a quién pertenece cada mano. La continuidad,
  el lado y el tamaño resuelven el caso de una persona frente a la cámara sin
  coste.
- Con `max_manos: 1` (lo predeterminado, más ligero), MediaPipe sigue a una
  sola mano y normalmente ni siquiera reporta las demás. Con varias personas
  delante, `max_manos: 2` permite elegir siempre la propia aunque MediaPipe
  detecte primero la otra.

### Cómo hacer un gesto limpio

1. Muestra la mano abierta y quieta frente a la cámara hasta que la FASE pase a **ACTIVO**.
2. Desliza con decisión hacia un lado (más o menos un palmo, en menos de 0,7 s).
3. Vuelve al centro y quédate quieto un instante: hasta entonces
   (**ESPERANDO NEUTRAL**) no se reconoce otro deslizamiento. Por eso el
   regreso de la mano no deshace la acción.

**Scroll:** con la mano activa, súbela o bájala por fuera de la zona muerta (el
rectángulo alrededor del cruce de los ejes). Subir = scroll abajo, bajar =
scroll arriba. `scroll.invertir: true` da la vuelta a esta relación; es el
único ajuste de sentido, y Hyprland tiene `natural_scroll` desactivado. Si
mantienes la mano, el scroll sigue de forma continua.

- **Velocidad proporcional** al desplazamiento vertical, con una curva
  (`curva`) que da control fino cerca de la zona muerta, y limitada a
  `velocidad` (máximo, clics/s).
- **Aceleración y frenada progresivas** (`aceleracion`, `desaceleracion`, en
  clics/s²): arranca suave, frena suave, y al cambiar de sentido pasa por cero.
- **Rueda de alta resolución:** mientras la aplicación está abierta existe un
  dispositivo uinput propio ("gestos-hyprland rueda virtual") que envía
  fracciones de clic (1/120) a 120 Hz. libinput y Hyprland las entregan como
  `axis_value120` y el navegador desplaza píxel a píxel, como con un touchpad.
  El dispositivo desaparece al cerrar la aplicación. Si `/dev/uinput` no es
  accesible, se usan clics enteros con ydotool.
- **Sin inundar de eventos:** como máximo 120 por segundo, y nunca por menos de
  1/20 de clic (las fracciones se acumulan).
- **Continuidad:** histéresis en el borde de la zona muerta, gracia ante
  parpadeos de la clasificación, y 150 ms de continuidad si se pierde un
  fotograma. El puño lo para en el acto.

**Prioridad:** primero se identifica la configuración de los dedos y después se
interpreta el movimiento. "Mano abierta" y "mano plana" son la misma postura de
cinco dedos y se distinguen por el eje del movimiento: horizontal = workspace
(se muestra ABIERTA), vertical = scroll (se muestra PLANA). Mientras hay un
scroll en curso no se cambia de workspace, y un deslizamiento horizontal no
produce scroll. Índice y medio con el resto doblados + horizontal = pestañas.
Los dos dedos nunca hacen scroll ni cambian de workspace. Una mano INCIERTA no
ejecuta nada.

### Área de control (`src/area_control.py`)

Un rectángulo configurable sobre la imagen (azul claro, con las esquinas
marcadas). Se ajusta desde el panel lateral y el cambio se ve en el acto.

- **Dentro**, los gestos funcionan exactamente igual que sin área.
- **Al cruzar un borde** con el punto de referencia (centro de la palma o,
  si se elige, punta del índice) se ejecuta **una sola vez** la acción de ese
  borde. Estar fuera no repite nada.
- **Acciones** (configurables por borde): `auto` hace lo mismo que un
  deslizamiento en esa dirección con el gesto actual: mano abierta ← workspace
  siguiente, → anterior, ↑ scroll abajo, ↓ scroll arriba (respetando
  `scroll.invertir`); dos dedos ← / → pestaña siguiente / anterior. También se
  puede fijar una acción concreta o `ninguna`. Con el índice (puntero) los
  bordes no hacen nada: el puntero tiene su propia área.
- **Respeta las reglas de siempre:** la mano debe estar activada (quieta un
  instante), sin puño ni pausa; la acción debe pertenecer al estado actual
  (`ACCIONES_POR_ESTADO`) y su gesto debe estar habilitado.
- **Un movimiento = una acción.** Si el movimiento ya disparó un
  deslizamiento (o hay scroll continuo), cruzar después el borde no añade
  otra; si dispara el cruce, el deslizamiento en curso se cancela. En la
  práctica, el área sirve para los empujes **lentos** que no llegan a ser un
  deslizamiento. Con el scroll continuo (modo `joystick`, el predeterminado)
  subir o bajar la mano ya hace scroll desde la zona muerta, así que los bordes
  superior e inferior solo añaden un golpe de scroll en modo `gesto` o si se
  les asigna otra acción.
- **Sin repeticiones involuntarias:** histéresis (`margen`) para que el temblor
  sobre el borde no cuente dos veces; confirmación (`confirmacion_ms`): el
  punto debe seguir fuera con la mano visible, así que bajar la mano para
  retirarla del encuadre no dispara nada; `cooldown_ms` entre dos acciones; y
  hay que **volver a entrar** (y quedarse quieto) para la siguiente. El
  regreso de la mano nunca se interpreta como un deslizamiento contrario.
- Mover o redimensionar el área no dispara nada aunque la mano quede fuera.
- Coordenadas en fracciones de la imagen: el área es la misma con cualquier
  resolución. Agrandar/Reducir conserva la proporción.

### Ejes X/Y y cuadrantes (`src/ejes.py`)

- La imagen está espejada, así que X negativo = la izquierda del usuario e Y negativo = arriba.
- **Desplazamiento real, no posición:** los gestos se deciden con el desplazamiento
  (`dX`, `dY`) medido en *palmas* desde el **punto neutral** (donde la mano se quedó
  quieta). El punto neutral es el cruce de los ejes dibujados y se re-ancla tras
  cada acción. La posición absoluta en la imagen no dispara nada.
- **Coordenadas normalizadas:** la posición se muestra de -1 a 1 desde el centro de la
  imagen. Como los umbrales están en palmas, el mismo gesto vale igual a 320×240,
  640×480 o 1920×1080.
- **Zona muerta:** un rectángulo alrededor del punto neutral. En X su semiancho es
  el recorrido mínimo de un deslizamiento (`umbral_desplazamiento / sensibilidad_horizontal`)
  y en Y es `scroll.zona_muerta / sensibilidad_vertical`. Dentro, el cuadrante es CENTRO.
- **Cuadrantes:** Q1 (X+ Y−), Q2 (X− Y−), Q3 (X− Y+), Q4 (X+ Y+). Si solo un eje sale de
  la zona muerta se muestra el semieje (EJE X−, EJE Y+…), así el ruido en torno a dy≈0
  no hace saltar la lectura entre Q2 y Q3.
- **Vibraciones:** el filtro One Euro, la velocidad mínima y la exigencia de quietud
  hacen que el temblor no active acciones.

## Precisión y prevención de falsos positivos

- **Posturas independientes de la orientación** (`src/gestos.py`). Cada dedo se puntúa de 0 a 1 combinando:
  - los ángulos PIP y DIP (rectitud),
  - el ángulo del nudillo MCP,
  - la relación entre la cuerda MCP→punta y la longitud de las falanges,
  - el alcance de la punta respecto a la muñeca.

  Se calcula sobre los **landmarks 3D del mundo** de MediaPipe (forma real de la mano en metros), así que funciona igual con la mano de frente, girada, de costado o inclinada. No se usa la coordenada vertical para decidir si un dedo está extendido.
- **El pulgar tiene su propia lógica** (`medidas_pulgar_completas`, `puntuar_pulgar`): su anatomía no es la de los dedos largos. Se mide con los landmarks 1-4 en el **marco propio de la palma** (eje radial índice←meñique, eje de los dedos y normal), normalizado por el ancho de la palma, así que no depende de la coordenada Y, de cómo esté girada o inclinada la mano ni de si es la izquierda o la derecha. Está **levantado** si a la vez
  - apunta **hacia fuera o hacia la cámara**, no hacia el meñique (un pulgar doblado cruza la palma),
  - su punta está **separada** de los dedos largos y **lejos** del centro de la palma (un pulgar recto pero pegado al índice no está levantado),
  - y es razonablemente **recto** (ángulos MCP/IP o, si el ruido de profundidad los estropea, la relación cuerda/longitud), que solo matiza.

  Reconoce el pulgar vertical («pulgar arriba»), lateral («L»), separado hacia la cámara y el **pulgar natural de la mano abierta**. La lógica anterior fallaba justo ahí (diciembre de 2026, medido con manos sintéticas de proporciones reales): el pulgar natural de la mano abierta puntuaba 0,00 porque su base ya está desplazada hacia fuera y su ángulo con el índice es pequeño (~15°), y el pulgar separado hacia la cámara, 0,00-0,44.
- **El pulgar elige el modo del mouse, no el gesto.** Con el índice, el pulgar recogido o en «L» da el mismo gesto (**UN DEDO → PUNTERO**); dentro de él, pulgar doblado = mover y pulgar extendido = clic con el cursor quieto. La medida estricta `puntuar_pulgar_fuera` (separado **y** con un ángulo claro respecto al índice) solo se usa con `deteccion.exigir_pulgar` y en el diagnóstico.
- **Histéresis por dedo**: el umbral para pasar a extendido (0,60) es distinto del de volver a doblado (0,40), así que un dedo en el límite no parpadea entre 2 y 5 dedos.
- **Mano INCIERTA = ninguna acción**: lecturas dudosas, mano cortada por el borde (menos del 85 % de los landmarks dentro de la imagen) o demasiado pequeña.
- **Orientación estimada** a partir de la normal de la palma: frontal, girada o de costado, palma o dorso, inclinación y cabeceo.
- **Estabilización temporal**: un gesto solo cambia tras varios fotogramas seguidos iguales. Si hay un deslizamiento o un scroll en curso, el cambio debe durar además 250 ms (`tiempo_gracia_gesto_ms`).
- **Filtro One Euro** sobre el centro de la palma: elimina el temblor en reposo sin añadir retraso en los movimientos rápidos.
- **Umbrales en "palmas"** (muñeca → nudillo medio): el mismo recorrido físico funciona cerca o lejos de la cámara.
- **Deslizamiento** = desplazamiento mínimo, velocidad de pico mínima, eje dominante (|dx| > 1,6·|dy|) y duración máxima. Una deriva lenta no cuenta.
- **Activación**: la mano debe quedarse quieta antes de que el movimiento cuente, así que meterla en el encuadre no dispara nada.
- **Cambio de postura = re-anclaje**: cambiar de gesto no se interpreta como movimiento.
- **Posición neutral + cooldown** tras cada acción (un movimiento produce una sola acción).
- **Pérdida de seguimiento**: los huecos breves (desenfoque) se toleran. Si la mano desaparece más de 350 ms se reinicia todo.

## Requisitos e instalación

- Arch Linux con Hyprland (probado con 0.57.2, sintaxis de dispatch Lua; también admite la clásica).
- Python ≥ 3.10 (probado con 3.14).
- Webcam V4L2 accesible por el usuario (`/dev/video0`).
- `ydotool` con su demonio `ydotoold` en marcha, solo para el **scroll**.
  Esta aplicación no arranca ni configura el demonio. Si no está activo, el
  resto de gestos sigue funcionando.

```bash
./instalar.sh     # crea .venv, instala dependencias, descarga el modelo y ejecuta el diagnóstico
python main.py --diagnostico
```

### Por qué estas dependencias

- **MediaPipe 0.10.35** (fijada). En este sistema las versiones 1.x mueren con
  SIGKILL al crear el `HandLandmarker` (LiteRT), tanto con Python 3.13 como con
  3.14. La 0.10.35 funciona bien en CPU.
- **opencv-python-headless** en lugar de `opencv-contrib-python`. La variante
  con GUI trae su propio Qt, que choca con PySide6. Por eso MediaPipe se instala
  con `--no-deps`.
- **Sin PyAutoGUI**: en Wayland no puede inyectar eventos.

### Cómo se controla el escritorio (compatible con Wayland)

| Función | Mecanismo |
|---|---|
| Workspaces | IPC directo al socket de Hyprland: `hl.dsp.focus({ workspace = N })` |
| Pestañas de Firefox | Se comprueba por IPC que la ventana activa es Firefox y luego `hl.dsp.send_shortcut({ mods, key, window = "address:…" })`. El atajo va dirigido **a esa ventana concreta**, nunca a otra aplicación. Si falla, se usa ydotool tras volver a comprobar el foco. |
| Puntero | IPC directo: `hl.dsp.cursor.move({ x, y })`, coordenadas globales del layout |
| Clic izquierdo | Botón del mismo dispositivo uinput propio (pulsar + soltar); si no, `ydotool click 0xC0` |
| Scroll | Rueda de alta resolución con un dispositivo uinput propio (mientras la app está abierta); si no, `ydotool mousemove --wheel` |

Los workspaces solo se recorren entre los **existentes** del monitor actual,
sin crear nuevos ni dar la vuelta. Ambas cosas se pueden activar en `config.json`.

## Rendimiento

La webcam de este equipo está limitada **por hardware a 30 FPS** en todas sus
resoluciones (`v4l2-ctl --list-formats-ext`). Por eso la fluidez no viene de
subir los FPS, sino de desacoplar la salida: el motor fija objetivos a 30 Hz y
un hilo propio mueve el puntero y el scroll a 120 Hz.

Mediciones con `tools/benchmark.py` (siempre en simulación, este equipo):

| Métrica | Antes | Después |
|---|---|---|
| FPS de cámara / proceso | 30 / 30 | 30 / 30 |
| Captura → decisión (p50, p95) | 20,9 / 21,9 ms *(con mano)* | 14,1 / 16,2 ms *(sin mano; no comparable)* |
| Inferencia MediaPipe (p50) | 19,2 ms *(con mano)* | 13,6 ms *(sin mano; no comparable)* |
| Motor de gestos por fotograma (p95, sintético) | 0,7 ms | 0,4-0,5 ms |
| Dibujo por fotograma (p95, sintético) | 1,7 ms | 0,9-1,0 ms |
| Envío de scroll | proceso `ydotool` por lote (0,5-1,2 ms), clics enteros a ≤30 Hz | escritura uinput (<0,01 ms), fracciones de clic a 120 Hz |
| Puntero | — | IPC 0,04 ms por envío, 120 Hz |
| `max_manos: 2` | — | sin coste apreciable con una sola mano en escena |
| Cámara liberada tras ESC | ~40 ms | ~40 ms (MediaPipe tarda ~0,55 s más en cerrarse, con la cámara ya liberada) |

**Optimización de diciembre de 2026** (mismo equipo, medido):

| Métrica | Antes | Después |
|---|---|---|
| Campo de visión horizontal | 76 % del sensor (640×480 es un recorte 4:3) | 100 % (1280×720, 16:9) |
| Captura a 1280×720 | 22-24 FPS (conversión MJPEG de OpenCV) | 30 FPS (`cv2.imdecode`, ~3 ms) |
| `import mediapipe` | ~790 ms (586 ms de matplotlib) | ~240 ms (módulos de dibujo diferidos) |
| Inicio → primer fotograma procesado | ~950-1060 ms (modelo y cámara en serie) | ~490-540 ms (en paralelo) |
| Inferencia (p50, 1280×720) | — | ~12 ms (casi igual que a 640×480) |

- **Por qué 1280×720 y no 640×480:** en esta webcam (HP True Vision FHD) los modos
  4:3 recortan los lados del sensor 16:9 (medido comparando imágenes: 640×480
  solo cubre x 232..1684 de 1920). No tiene control de zoom ni de campo de
  visión (`v4l2-ctl --list-ctrls`), así que la única forma de "alejar" es usar
  un modo 16:9. La detección usa los 1280×720 completos (mano más nítida cuando
  está lejos); el vídeo se reduce a `interfaz.ancho_vista` (854 px) solo para
  dibujar y mostrar.
- `camara.fps_constante` desactiva la bajada automática de FPS con poca luz
  (control V4L2 `exposure_dynamic_framerate`; se restaura al cerrar). Con luz
  normal no cambia nada; con poca luz evita bajar a ~15 FPS con imágenes movidas.
- Si la inferencia media supera 60 ms de forma sostenida (otro programa usando
  mucha CPU), se avisa en el registro. Se observaron dos episodios así durante
  las pruebas que no se pudieron reproducir después.

- Las mediciones con cámara dependen de la escena: sin mano, MediaPipe no
  ejecuta el modelo de landmarks. Para comparar, repite con la mano delante:
  `.venv/bin/python tools/benchmark.py --segundos 10`.
- Las cifras sintéticas varían entre ejecuciones según la carga del equipo.
- Retraso añadido por el suavizado del puntero: con `prediccion: 0`, ~`suavizado_ms`
  (35 ms) siguiendo un movimiento uniforme; con `prediccion` > 0, menos (ver
  «Puntero con el índice»).
- La **captura** corre en su propio hilo. El procesamiento toma siempre el fotograma más reciente y descarta los antiguos.
- El **ejecutor** de acciones discretas corre en su propio hilo con una cola acotada. El puño la vacía en el acto.
- La **interfaz** solo pinta el último fotograma y solo actualiza los textos que cambian. Nunca bloquea el reconocimiento.

## Calibración personal

Botón **Calibrar** en la interfaz. Son cinco pasos guiados, unos 30 s, y cada
uno avanza solo mientras se reconoce la postura pedida. Durante la calibración
no se ejecuta ninguna acción.

1. **Mano abierta quieta** en tu posición natural (2,5 s): temblor de la palma y velocidad en reposo.
2. **Índice quieto** (2 s): temblor de la punta del índice.
3. **Índice recorriendo el área cómoda**, incluidas las 4 esquinas (6 s): área de la imagen que se mapea a la pantalla.
4. **4 deslizamientos** izquierda/derecha a tu ritmo: tu velocidad y recorrido típicos.
5. **Subir y bajar la mano** cómodamente (5 s): recorrido vertical para el scroll.

Al terminar se muestra la propuesta (`valor actual → valor nuevo`) y solo se
aplica con **Aplicar y guardar**. Ajusta parámetros que ya existían, siempre
dentro de márgenes seguros: `movimiento.velocidad_reposo`,
`movimiento.velocidad_minima`, `movimiento.umbral_desplazamiento`,
`scroll.zona_muerta`, `scroll.rango`, `puntero.area_*` y
`puntero.zona_muerta_px`. Las medidas quedan registradas en `calibracion.*`.
No se entrena ninguna red ni se cambia nada sin tu confirmación. Para
deshacerla, edita `config.json` o borra esas claves.

## Arquitectura por nodos

Cada nodo tiene una responsabilidad y se comunica con los demás mediante estructuras de datos concretas:

| Nodo | Módulo | Entrada → salida |
|---|---|---|
| Captura | `camara.py` | V4L2 → último fotograma (BGR, instante) |
| Detección | `deteccion.py` | fotograma → `list[Mano]` (MediaPipe) |
| Selección | `seleccion.py` | `list[Mano]` → `ResultadoSeleccion` (una mano o ninguna) |
| Clasificación | `gestos.py` | `Mano` → `Gesto` + `EstadoDedos` |
| Filtrado y seguimiento | `movimiento.py`, `puntero.py`, `ejes.py` | posiciones → eventos, velocidad de scroll, `LecturaPuntero`, `LecturaEjes` |
| Control | `controlador.py` | todo lo anterior → `EstadoMotor` + `list[Accion]` (máquina de estados) |
| Calibración | `calibracion.py` | `EstadoMotor` → valores propuestos para `config.json` |
| Salida discreta | `acciones.py`, `hyprland.py`, `firefox.py` | `Accion` → IPC de Hyprland |
| Salida continua | `salida_continua.py`, `uinput.py` | objetivos → cursor y rueda a 120 Hz |
| Diagnóstico | `dibujo.py`, `interfaz.py` | `EstadoMotor` + `InfoCuadro` → vídeo y panel |
| Orquestación | `procesador.py` | une los nodos en un hilo; libera todo en `finally` |

## Interfaz

- Vídeo en vivo con landmarks, punto de seguimiento y arco de progreso, más los **ejes X/Y**
  cruzando la imagen por el punto neutral, las etiquetas de los **cuatro cuadrantes**
  (el activo en blanco, o el semieje activo resaltado), el rectángulo de la zona muerta
  y una flecha con el desplazamiento de la mano.
- Sobre el vídeo: `ESTADO / MANO / POSICIÓN / DESPLAZ. / CUADRANTE / DIRECCIÓN / ACCIÓN / SEGUIM.`,
  el estado de cada dedo (P I M A Me, con barra de puntuación) y un recuadro con el
  **estado de la detección** (ESTABLE / INCIERTO / PERDIDO / SIN MANO + confianza),
  los **FPS reales** de proceso y de cámara, la inferencia, la latencia y el tiempo de CPU por fotograma.
- **Cada dedo con su color fijo** (pulgar naranja rojizo, índice verde, medio
  azul, anular magenta, meñique amarillo; la palma en gris fino), el mismo en
  todos los fotogramas. Extendido: color pleno, trazo grueso, articulaciones
  rellenas y un anillo en la punta. Doblado: el **mismo** color más tenue,
  trazo fino y articulaciones huecas con borde de su color (no se confunde con
  otro dedo). Los indicadores P I M A Me de abajo usan también esos colores.
- **Gesto reconocido en grande** (p. ej. `UN DEDO (ÍNDICE) -> PUNTERO`), y debajo
  la lectura instantánea cuando todavía no coincide con el gesto estable.
- Con el puntero: el área calibrada (rectángulo discontinuo), el **recorrido
  del índice**, la posición estimada del cursor dentro del área (aspa) y un
  minimapa de la pantalla con el cursor.
- Marco del vídeo según el seguimiento: **estable** (fino continuo),
  **incierto** (discontinuo), **perdido** (punteado oscuro), **bloqueado**
  (grueso, con el rótulo PUÑO — BLOQUEADO).
- **Panel lateral** (estrecho; el vídeo es el elemento principal):
  - **Rendimiento medido**: FPS procesados, ms por fotograma, CPU del proceso
    (% de un núcleo, todos los hilos) y RAM residente, actualizados una vez
    por segundo (`src/metricas.py`, leyendo `/proc/self`).
  - **Área de control**: activarla, ancho, alto, posición horizontal y
    vertical (deslizadores en % de la imagen), Agrandar / Reducir (conservan
    la proporción), Centrar, Restaurar, la acción de cada borde, el punto de
    referencia y el último cruce (con el motivo si no ejecutó nada). Todo se
    aplica en el acto; **Guardar configuración** lo escribe en `config.json`.
  - **Control**: pausar el reconocimiento, apagar la cámara, acciones activas
    o simulación.
  - **Más opciones** (plegado; cerrado no se actualiza): diagnóstico
    completo, gestos habilitados, ajustes, calibración, cambiar de mano,
    landmarks/guías e historial, todo lo que ya existía.
- Diagnóstico (en «Más opciones»):
  - estado de la máquina de estados y gesto reconocido;
  - cámara, estado del seguimiento (ESTABLE / INCIERTO / PERDIDO / BLOQUEADO / SIN MANO, con la confianza de MediaPipe);
  - mano seleccionada (lado fijado para la sesión, siguiendo / recuperando) y manos detectadas (e ignoradas);
  - posición del índice, posición del puntero y su objetivo, velocidad (mano, puntero, scroll), sensibilidad y estado del filtrado (corte del One Euro, zona muerta);
  - scroll: velocidad objetivo y real, modo de rueda y eventos por segundo;
  - mano (lado) y clasificación (ABIERTA / PLANA / DOS DEDOS / INCIERTA…);
  - dedos extendidos y estado de cada dedo con su puntuación;
  - orientación estimada;
  - posición X/Y normalizada, desplazamiento en palmas, cuadrante y dirección (con el signo del eje);
  - gesto e interpretación (con los clics/s del scroll);
  - fase, acción, resultado y tiempo de respuesta de la acción (de la captura a la acción hecha);
  - FPS de cámara y de procesamiento, inferencia en ms, latencia (de la captura a la decisión) y respuesta total (de la captura al envío).
- **Pausar / iniciar reconocimiento** sin cerrar la ventana.
- **Apagar / encender cámara**: la libera de verdad.
- **Acciones activas / simulación**: reconoce sin controlar el escritorio, útil para practicar.
- Activar o desactivar cada gesto, mostrar u ocultar los landmarks.
- Ajustes del puntero (sensibilidad, velocidad máxima, suavizado, zona muerta), sensibilidad, velocidad máxima y aceleración del scroll, umbral y cooldown, con botón para guardar en `config.json`.
- **Cambiar de mano** y **Calibrar**.
- Historial de acciones.

## Configuración (`config.json`)

Se crea automáticamente con valores predeterminados. Un valor inválido se
sustituye por el predeterminado y se avisa en el registro. Las distancias se
miden en *palmas*.

| Sección | Claves principales |
|---|---|
| `camara` | `indice`, `ancho`, `alto` (resolución; 16:9 = campo de visión completo), `fps` (FPS objetivo de la cámara), `formato` (MJPG), `espejo`, `captura_asincrona`, `fps_constante` |
| `deteccion` | `max_manos` (1 = más rápido), `bloquear_mano` (una sola mano por sesión), `confianza_deteccion` / `confianza_presencia` / `confianza_seguimiento` (confianza mínima), `mano_preferida` (`cualquiera`/`derecha`/`izquierda`; si eliges una, sube `max_manos` a 2), `invertir_lateralidad`, `fps_maximo` (límite de procesamiento, 0 = sin límite), `exigir_pulgar`, `visibilidad_minima` |
| `seguimiento` | `suavizado_min_cutoff`, `suavizado_beta`, `frames_estabilizacion` (tiempo de estabilización, en fotogramas), `tiempo_perdida_ms`, `requiere_activacion`, `tiempo_activacion_ms`, `tiempo_pausa_ms`, `tiempo_reanudar_ms`, `tiempo_confirmacion_ms`, `tiempo_gracia_gesto_ms` (estabilidad ante parpadeos), `frames_bloqueo` (puño), `tiempo_recuperacion_ms` (recuperación del seguimiento) |
| `movimiento` | `sensibilidad_horizontal`, `sensibilidad_vertical`, `umbral_desplazamiento`, `velocidad_minima`, `duracion_maxima_ms`, `relacion_eje`, `velocidad_reposo`, `tiempo_reposo_ms`, `cooldown_ms`, `radio_neutral`, `tiempo_reanclaje_ms` |
| `scroll` | `modo` (`joystick` continuo / `gesto` un golpe por deslizamiento), `velocidad` (velocidad **máxima**, clics/s), `zona_muerta`, `rango`, `curva`, `retardo_inicio_ms`, `histeresis`, `aceleracion`, `desaceleracion`, `alta_resolucion`, `clics_por_gesto`, `invertir`. La sensibilidad del scroll es `movimiento.sensibilidad_vertical` |
| `puntero` | `area_x_min/max`, `area_y_min/max`, `sensibilidad`, `suavizado_ms`, `zona_muerta_px`, `velocidad_maxima`, `aceleracion`, `filtro_min_cutoff`, `filtro_beta`, `frecuencia_hz`, `prediccion` (seguimiento de velocidad, 0..1), `invertir_x` |
| `gestos` | `workspaces`, `scroll`, `pestanas_firefox`, `puntero`, `clic_pinza`, `pausa_puno` (desactivado: el puño es bloqueo mientras se mantiene), `confirmacion_pulgar` |
| `clic` | `sensibilidad`, `umbral_cierre`, `umbral_apertura` (palmas; topes absolutos), `recorrido`, `recorrido_rearme` (palmas; histéresis relativa), `confirmacion_ms`, `liberacion_ms`, `cooldown_ms` |
| `calibracion` | `fecha` y medidas de la última calibración (solo registro) |
| `acciones` | `ejecutar`, `clases_firefox`, `workspace_ciclico`, `workspace_crear_nuevos`, `workspace_maximo`, `notificar_confirmacion`, `ydotool_socket` |
| `interfaz` | `mostrar_landmarks`, `mostrar_guias`, `ancho_vista` (ancho máximo del vídeo mostrado; 0 = sin límite; se ajusta además al tamaño de la ventana) |
| `area_control` | `activa`, `x_min`/`x_max`/`y_min`/`y_max` (fracciones de la imagen), `referencia` (`palma`/`indice`), `margen` (histéresis), `confirmacion_ms`, `cooldown_ms`, `izquierda`/`derecha`/`arriba`/`abajo` (`auto`, `ninguna`, `workspace_siguiente`, `workspace_anterior`, `scroll_arriba`, `scroll_abajo`, `pestana_siguiente`, `pestana_anterior`) |
| `rendimiento` | `hilos_opencv` (1), `sin_gpu` (no crear el contexto EGL de MediaPipe), `fps_reposo` (FPS sin mano; 0 = desactivado), `reposo_tras_ms` |

## Opciones de línea de órdenes

```
python main.py --simular       # reconocer sin ejecutar acciones
python main.py --diagnostico   # comprobar Python, cámara, MediaPipe, Hyprland, ydotool
python main.py --config otra.json -v
```

## Privacidad y seguridad

- Todo es local: no se transmite nada y no se guardan imágenes, fotos ni vídeo (los fotogramas solo existen en memoria).
- La cámara se abre al iniciar y se libera al pausarla desde la interfaz, al salir o ante cualquier excepción (`finally`).
- Sin servicios, demonios, autoarranque ni procesos que sobrevivan al cierre.
- La rueda virtual (uinput) solo existe mientras la aplicación está abierta. El kernel la elimina al cerrarse el proceso, incluso si se interrumpe. Nunca emite clics ni movimiento: solo rueda.
- Las acciones son un conjunto cerrado (enum) con parámetros validados: ids de workspace enteros, direcciones de ventana hexadecimales y teclas de una lista blanca. Ningún gesto puede ejecutar comandos arbitrarios.

## Estructura

```
main.py                 punto de entrada (re-exec al venv, CLI, señales)
src/configuracion.py    config.json: valores predeterminados, validación, guardado atómico
src/camara.py           captura V4L2/MJPG con OpenCV en hilo propio (último fotograma)
src/deteccion.py        MediaPipe Hand Landmarker (modo VIDEO, CPU) y selección de mano
src/gestos.py           posturas independientes de la orientación (puntuación por dedo, histéresis, orientación) y estabilizador
src/movimiento.py       filtro One Euro y máquina de estados de deslizamiento/scroll
src/ejes.py             coordenadas X/Y normalizadas, desplazamiento, cuadrantes y zona muerta
src/seleccion.py        una sola mano por sesión (continuidad, lado fijado, recuperación)
src/puntero.py          índice -> objetivo en pantalla (One Euro, zona muerta, área, límites)
src/salida_continua.py  puntero y scroll a 120 Hz (muelle amortiguado, rampas)
src/uinput.py           rueda de alta resolución y clic (dispositivo virtual mientras la app está abierta)
src/clic.py             clic de pinza: índice + pulgar, histéresis relativa adaptada al ruido, un clic por unión
src/calibracion.py      calibración guiada
src/controlador.py      motor: máquina de estados, bloqueo por puño, gesto + dirección -> acción
src/area_control.py     área de control: geometría y detección de cruces de borde
src/metricas.py         RAM, CPU, FPS y ms/fotograma reales del proceso
src/acciones.py         acciones permitidas y ejecutor en hilo propio
src/hyprland.py         cliente IPC (socket) con sintaxis Lua/clásica
src/firefox.py          verificación de ventana activa y atajos dirigidos
src/entradas.py         ydotool (rueda y teclas de lista blanca)
src/procesador.py       bucle cámara -> detección -> motor -> acciones
src/dibujo.py           superposiciones sobre el vídeo (ejes, cuadrantes, panel)
src/interfaz.py         ventana PySide6
src/diagnostico.py      comprobación del entorno
tools/benchmark.py      medición de rendimiento (simulación)
tools/medir_consumo.py  RAM/CPU/FPS con la cámara real durante minutos (tendencia de la RAM)
tools/probar_posturas.py prueba guiada con tu mano real (posturas y pulgar; solo landmarks)
tests/                  pruebas con manos y trayectorias sintéticas, un IPC de Hyprland falso y la interfaz offscreen
```

```bash
.venv/bin/python -m pytest tests -q
```
