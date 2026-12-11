# Diario de iteraciones · REINFORCE en el Snake
 
Nombre: [RELLENAR]
 
Uso de asistentes de IA (para qué y en qué partes): [REVISAR Y AJUSTAR A LA REALIDAD]
Se usó un asistente de IA (Claude) para: (1) escribir el código de los TODO 1–5 de
`lab_3_3_reinforce.py`; (2) proponer y revisar el diseño de `SnakeObservation` y
`SnakeReward` (la observación de 10 dimensiones parte de una propuesta de compañeros de
clase, revisada con el asistente; declarar aquí si es el caso); (3) ayudar a redactar las
fichas del diario y a interpretar los resultados de `diario.py`, TensorBoard y `--watch`.
Las decisiones sobre qué iteración lanzar, los comandos y las ejecuciones son nuestras.
 
## Cobertura de las iteraciones obligatorias
 
| # | Obligatoria | Dónde |
|---|---|---|
| 1 | REINFORCE con la observación original | Iteración 1 (`it01_original`) |
| 2 | Al menos una observación propia | Iteraciones 2 y 3 (`it02_peligro`, `it03_libres`) |
| 3 | Una ablación de un rasgo de la observación | Iteración 6 (`it06_sin_direccion`) |
| 4 | Con y sin baseline (5 semillas) | Iteración 5 (exploración) y Confirmación 1 y 2 |
| 5 | Comparación con A2C y PPO (5 semillas) | Referencia (`itX_ref_a2c`, `itX_ref_ppo`) |
 
## Reglas
 
- Cada iteración cambia **una sola cosa** respecto a otra anterior: la observación, la recompensa, un hiperparámetro, el baseline…
- La ficha se rellena **antes de lanzar** hasta la predicción incluida. El resultado y la decisión se escriben después. Haced un commit al terminar cada iteración.
- Lanzad cada iteración con `--tag itNN_nombre`, para que tenga su propia carpeta en `logs/lab_3_3`.
- **Explorar barato**: 2 semillas y 100 000 pasos. **Confirmar caro**: solo las 2–3 configuraciones finales, con 5 semillas y 200 000 pasos.
- Una iteración que no mejora, bien analizada, vale lo mismo que una que mejora.
 
## Notas de lectura
 
- **Base de comparación.** `diario.py` compara cada fila con la anterior *en orden alfabético
  de carpeta*, no cronológico. Por eso su última columna a veces enumera cambios que no son
  reales (por ejemplo, tras volver a la observación de 10 dimensiones). En cada ficha se
  indica la **base real** de comparación, que casi siempre es la it02.
- **Predicciones.** Cada ficha indica si la predicción se escribió antes o después de lanzar.
  Las marcadas «después» no cuentan como predicciones previas.
- **Nombres de tags.** Los tags de las iteraciones 9 en adelante no siguen el patrón
  `itNN_`; se mantienen tal cual están en `logs/lab_3_3` (renombrarlos rompería los logs de
  TensorBoard).
- **Medida de rendimiento.** Manzanas por partida: media de las últimas 3 evaluaciones de
  cada semilla (20 partidas por evaluación).
 
---
 
## Iteración 1 · `it01_original`
 
**Hipótesis.** El punto de partida es la observación original: posición absoluta de la
cabeza, Δ a la manzana, longitud y las últimas 30 acciones. Creo que lo que limita al agente
es que la observación no le dice de forma directa si la casilla siguiente es mortal: tiene
que deducir el borde a partir de las coordenadas absolutas. Además, las 30 acciones del
historial aportan mucho ruido para una red pequeña. Con recompensa sparse, casi todas las
partidas terminan con −1 en pocos pasos, así que hay muy poca señal de aprendizaje.
 
**Cambio.** Ninguno, es el punto de partida. Comando exacto:
 
```
python experiments_3/lab_3_3_reinforce.py --obs original --reward sparse --seeds 0,1 --steps 100000 --tag it01_original
```
 
**Predicción.** [MARCAR: escrita antes de lanzar / escrita después de lanzar]
Esperaba entre 1 y 2 manzanas, que es la orientación del README, y que casi todas las
partidas acabaran en pared, porque es la causa de muerte más probable de una política que
no ve los bordes.
 
**Resultado.**
 
| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| it01_original | REINFORCE | original | sparse | 2 | 100.028 | 0,09 | [0,07, 0,12] | 0,09 | 100 % | 0 % | 0 % |
 
Con `--watch`, la semilla 0 hizo [0, 0, 0] manzanas y la semilla 1 [0, 1, 0], y las seis
partidas acabaron en pared. En TensorBoard, `eval/mean_score` oscila entre 0 y 0,35 sin
tendencia clara y el retorno de evaluación se queda en torno a −0,85/−1, es decir, que casi
siempre muere. La `policy_loss` es muy ruidosa y no baja de forma sostenida. Para
comparar, la política aleatoria come 0,04 manzanas, así que el agente apenas mejora el azar
y queda muy por debajo del 1–2 de referencia.
 
**Decisión.** Se descarta como diseño: sirve solo de línea base. Diagnóstico: el 100 % de
las muertes son por pared, así que el cuello de botella no es el cuerpo ni el hambre, sino
que el agente no percibe el peligro inminente. La siguiente iteración le da esa información
directamente (peligro en las 4 direcciones) manteniendo la recompensa sparse.
 
---
 
## Iteración 2 · `it02_peligro`
 
**Hipótesis.** En la it01 el 100 % de las partidas acabó en pared: el agente no sabe cuándo
la casilla siguiente es mortal. Si la observación le da un indicador de peligro por cada
acción (en el mismo orden que las acciones del entorno), más la dirección actual y el Δ a
la manzana (10 valores en total), debería evitar chocar con la pared.
 
**Cambio.** Observación `custom` de 10 dimensiones: dirección one-hot (4), Δ a la manzana
normalizado (2) y peligro de cada una de las 4 acciones (4). Rasgos calculados declarados:
peligro inmediato (pared o cuerpo; la cola no cuenta como bloqueo porque se mueve).
Recompensa sparse sin cambios.
 
```
python experiments_3/lab_3_3_reinforce.py --obs custom --reward sparse --seeds 0,1 --steps 100000 --tag it02_peligro
```
 
**Predicción.** [MARCAR: antes / después] Subirán las manzanas, hasta unas 3–6 por partida.
La pared dejará de ser casi el único final y aparecerán cuerpo y hambre, porque con peligro
inmediato la serpiente ya no va derecha al borde pero sigue sin planificar. REINFORCE
vanilla sigue siendo muy ruidoso con 2 semillas.
 
**Resultado.**
 
| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| it02_peligro | REINFORCE | custom | sparse | 2 | 100.726 | 9,48 | [6,82, 12,13] | 9,48 | 1 % | 50 % | 49 % |
 
Frente a la it01 (0,09 manzanas, 100 % pared), el agente pasa a ~9,5 manzanas y la pared
casi desaparece (1 %). En la última evaluación, las semillas llegan a 12,45 y 15,45
manzanas. Con `--watch`: seed 0 [4, 18, 31] (hambre, cuerpo, cuerpo) y seed 1 [24, 6, 32]
(cuerpo ×3). La serpiente come, pero no va a la manzana por el camino más directo: da
vueltas. Las curvas de `eval/mean_score` siguen subiendo a los 100k pasos, así que no
han convergido. Con 2 semillas hay mucha dispersión (IC amplio). La predicción acertó en la
dirección (más manzanas, la pared desaparece) pero se quedó corta en magnitud (3–6 frente a
~9,5).
 
**Decisión.** Se queda: la observación con peligro inmediato es la mejor hasta ahora y
confirma el diagnóstico de la it01 (el cuello de botella era no ver el peligro). El
cuello de botella nuevo cambia de naturaleza: el 99 % de las partidas acaba por cuerpo
(50 %) o hambre (49 %). La serpiente ve la casilla de al lado, pero no ve el espacio que
le queda: cuando crece, se encierra en su propio cuerpo, o entra en un bucle (política
determinista en evaluación, sin memoria) hasta que se agota el hambre. Siguiente
iteración: darle el número de casillas libres en cada dirección. Esta configuración es la
base de comparación de casi todas las iteraciones siguientes.
 
---
 
## Iteración 3 · `it03_libres`
 
**Hipótesis.** En la it02 el 99 % de las partidas acaba por cuerpo (50 %) o hambre (49 %).
La observación solo dice si la casilla siguiente es mortal, no cuánto espacio queda en cada
dirección. Con la serpiente más larga, se mete en callejones sin salida o entra en bucles.
Si ve cuántas casillas libres hay en línea recta en cada dirección, podrá evitarlos.
 
**Cambio.** Observación custom de 14 dimensiones: las 10 de la it02 más 4 valores con el
número de casillas libres en línea recta en cada dirección (normalizado por el tamaño del
tablero). Rasgo calculado declarado: casillas libres por dirección (sin contar la cola).
Recompensa sparse sin cambios.
 
```
python experiments_3/lab_3_3_reinforce.py --obs custom --reward sparse --seeds 0,1 --steps 100000 --tag it03_libres
```
 
**Predicción.** [MARCAR: antes / después] Las manzanas subirán de ~9,5 a algo entre 12 y 18.
El porcentaje de muertes por cuerpo bajará de forma clara. Creo que el hambre bajará menos,
porque las vueltas pueden deberse a la falta de incentivo para ir directo y no solo a no
ver el espacio.
 
**Resultado.**
 
| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| it03_libres | REINFORCE | custom | sparse | 2 | 100.053 | 0,54 | [0,37, 0,72] | 0,54 | 0 % | 0 % | 100 % |
 
Las manzanas bajan de 9,48 (it02) a 0,54 y todas las partidas acaban por hambre. Con
`--watch`, ambas semillas repiten un recorrido de ida y vuelta sin ir a la manzana.
Se comprobó la observación en el estado inicial y los valores son los esperados, así que no
es un error de implementación. La predicción falló por completo.
 
**Decisión.** Se descarta: la hipótesis (las casillas libres reducirían cuerpo y hambre)
queda refutada. Hipótesis sobre por qué (sin comprobar): con recompensa sparse, acabar por
hambre vale 0 y morir vale −1, así que con una observación que facilita no morir, el agente
converge a bucles seguros que no comen. Esto apunta a la recompensa y no a la observación.
Siguiente paso: partir de la observación de la it02 y atacar el hambre con una penalización
por paso.
 
---
 
## Iteración 4 · `it04_penalizacion`
 
**Hipótesis.** En la it02 el 49 % de las partidas acababa por hambre, y en la it03 el 100 %.
Con recompensa sparse, acabar por hambre vale 0 y no hay ningún incentivo para ir
directamente a la manzana: dar vueltas seguras cuesta lo mismo que comer rápido. Si cada
paso cuesta una pequeña penalización, las vueltas dejan de ser gratis y el agente debería
comer antes y evitar los bucles.
 
**Cambio.** Recompensa `custom`: sparse − 0,001 por paso (`SnakeReward`, `step_penalty=0.001`).
Observación de 10 dimensiones (la de la it02, tras descartar las casillas libres de la it03).
Base de comparación: it02. Con 144 pasos de hambre la penalización acumulada es −0,144, bastante
menos que el −1 de morir, así que no debería hacer atractivo el suicidio.
 
```
python experiments_3/lab_3_3_reinforce.py --obs custom --reward custom --seeds 0,1 --steps 100000 --tag it04_penalizacion
```
 
**Predicción.** Escrita **después** de lanzar, y debe constar así. Lo que razonaba: la columna
de hambre bajaría respecto a la it02 (de 49 % a menos de 30 %) y las manzanas subirían algo,
hasta unas 10–13. Resultado real: el hambre subió a 86 % y las manzanas bajaron a 4,90.
 
**Resultado.**
 
| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| it04_penalizacion | REINFORCE | custom | custom | 2 | 100.123 | 4,90 | [4,62, 5,18] | 4,90 | 1 % | 13 % | 86 % |
 
La base de comparación es la it02 (obs de 10 dimensiones, sparse), no la it03: la fila de
`diario.py` marca "código de la observación" porque se volvió a la observación de 10
dimensiones, así que el único cambio real respecto a la it02 es la penalización de 0,001 por
paso.
 
Frente a la it02 (9,48 manzanas), la it04 baja a 4,90. Cuerpo baja de 50 % a 13 %, pero
hambre sube de 49 % a 86 %. Con `--watch`: seed 0 [3, 13, 18] (hambre, pared, cuerpo) y
seed 1 [9, 1, 1] (hambre ×3). Las curvas son muy irregulares: la seed 1 sube a 6,95
manzanas a los 50k y vuelve a 2,75 a los 75k. El IC de la tabla es estrecho porque solo hay
2 semillas, y no hay que fiarse de él.
 
**Decisión.** Se descarta: la hipótesis (la penalización por paso reduciría el hambre) queda
refutada, ya que el hambre sube. Observación común con la it03: cuando la política aprende
a evitar morir, las muertes por cuerpo se convierten en hambre. Además, 144 pasos de
penalización suman −0,144, mucho menos que el −1 de morir, así que seguir dando vueltas
sigue saliendo más barato que arriesgarse. Lo que más llama la atención es la variabilidad
entre semillas y entre evaluaciones: en la it02 las dos semillas llegaron a 12–15 y aquí a
9 y 4. Eso apunta al ruido del gradiente de REINFORCE vanilla como siguiente cuello de
botella. La siguiente iteración usa baseline para reducir esa varianza.
 
---
 
## Iteración 5 · `it05_baseline`
 
**Hipótesis.** En las it02–it04 las curvas son muy irregulares: las semillas divergen y una
misma semilla sube y baja entre evaluaciones. Creo que el cuello de botella actual es la
varianza del gradiente de REINFORCE, porque G_t de partidas muy distintas se usa sin
referencia. Un baseline v̂(s) resta lo que ya se espera de cada estado y debería hacer las
actualizaciones más estables.
 
**Cambio.** Solo `--baseline` (red de valor, ventaja normalizada en el lote). El resto igual
que la it02: obs custom de 10 dimensiones y recompensa sparse. Base de comparación: it02.
 
```
python experiments_3/lab_3_3_reinforce.py --obs custom --reward sparse --baseline --seeds 0,1 --steps 100000 --tag it05_baseline
```
 
**Predicción.** [MARCAR: antes / después] Las manzanas serán iguales o algo mayores que en
la it02 (entre 10 y 18), y sobre todo con curvas menos irregulares entre evaluaciones y entre
semillas. No espero que el hambre desaparezca, porque el baseline reduce la varianza pero no
cambia qué se premia.
 
**Resultado.**
 
| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| it05_baseline | REINFORCE + baseline | custom | sparse | 2 | 100.156 | 3,69 | [0,98, 6,40] | 3,69 | 2 % | 13 % | 84 % |
 
La base de comparación es la it02 (misma observación y recompensa sparse); la fila de
`diario.py` marca "recompensa" solo porque compara con la it04. El único cambio real es
`--baseline`.
 
Frente a la it02 (9,48 manzanas), la it05 baja a 3,69 y el hambre sube de 49 % a 84 %. Las
dos semillas se comportan de forma muy distinta: la seed 0 llega a 12,30 manzanas a los 75k y
vuelve a 6,35 a los 100k; la seed 1 apenas aprende (0,25–0,45 hasta los 75k y 2,25 al final).
Con `--watch`: seed 0 [4, 7, 11] (cuerpo, hambre, hambre) y seed 1 [5, 11, 4] (hambre ×3).
El IC es muy ancho ([0,98, 6,40]). Las curvas siguen siendo irregulares, así que el
baseline no ha estabilizado el entrenamiento en este presupuesto.
 
**Decisión.** La hipótesis (el baseline reduciría la varianza y estabilizaría las curvas) no
se confirma con 2 semillas y 100k pasos, pero tampoco se puede dar por refutada: la seed 1
sigue en la fase lenta de aprendizaje y la diferencia con la it02 cabe dentro del ruido.
El baseline no se descarta; la comparación con y sin baseline se hará con 5 semillas y 200k
pasos, como pide el diario. Lo que sí se mantiene como diagnóstico es que el hambre es el
final dominante (84 %), igual que en la it03 y la it04. Siguiente paso: la ablación sobre la
observación de la it02, que es la mejor configuración hasta ahora.
 
---
 
## Iteración 6 · `it06_sin_direccion` (ablación)
 
**Hipótesis.** La dirección one-hot de la it02 es casi redundante: el peligro de ir en
sentido contrario es siempre 1 (choca con el cuello), así que el agente ya puede inferir su
dirección a partir de los 4 indicadores de peligro. Si es así, quitarla no debería
empeorar el rendimiento y reduciría la observación de 10 a 6 dimensiones.
 
**Cambio.** Ablación: observación custom sin la dirección one-hot (6 dimensiones: Δ manzana
y 4 peligros). Sin baseline y con recompensa sparse. Base de comparación: it02.
 
```
python experiments_3/lab_3_3_reinforce.py --obs custom --reward sparse --seeds 0,1 --steps 100000 --tag it06_sin_direccion
```
 
**Predicción.** [MARCAR: antes / después] Las manzanas quedarán en torno a las de la it02
(entre 7 y 12), sin una caída clara, y la composición de finales será parecida (cuerpo ~50 %,
hambre ~50 %). Si la dirección aportara de verdad, esperaría un aumento de las muertes por
cuerpo, porque la serpiente no sabría hacia dónde se mueve y le costaría evitarse a sí misma.
 
**Resultado.**
 
| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| it06_sin_direccion | REINFORCE | custom | sparse | 2 | 100.259 | 1,75 | [1,17, 2,33] | 1,75 | 1 % | 4 % | 95 % |
 
La base de comparación es la it02 (10 dimensiones, sparse, sin baseline); la fila de
`diario.py` marca "baseline" solo porque compara con la it05. El único cambio real es quitar
la dirección one-hot (10 → 6 dimensiones; se quitan también las casillas libres de la it03,
que ya se habían descartado).
 
Frente a la it02 (9,48 manzanas), la it06 cae a 1,75, y los ICs no se solapan
([6,82, 12,13] frente a [1,17, 2,33]). El hambre sube del 49 % al 95 % y el cuerpo baja del
50 % al 4 %. Con `--watch`, las seis partidas acaban en hambre (seed 0: [1, 4, 0]; seed 1:
[1, 3, 1]). Ambas semillas se comportan igual, lo que apunta a un efecto real y no a ruido.
La predicción falló: no era redundante.
 
**Decisión.** La hipótesis (la dirección es redundante con el peligro) queda refutada: el
rasgo aporta mucho y se mantiene. Hipótesis sobre por qué, sin comprobar: los 4 indicadores
de peligro marcan el cuello, pero si además hay una pared o parte del cuerpo al lado, el
agente no puede saber cuál de los dos unos es el cuello, y sin saber hacia dónde se mueve le
cuesta mantener un rumbo hacia la manzana, así que acaba en bucles hasta el hambre. Cautela:
con 2 semillas, la it02 pudo ser una ejecución favorable (las it04 y it05, con la misma
observación, quedaron en 3,7–4,9), por lo que 9,48 puede sobrestimar el valor real del
diseño it02. La ablación indica una dirección clara, pero el tamaño del efecto no está
confirmado con 5 semillas. Siguiente paso: volver a la observación de la it02 y atacar la
varianza con un hiperparámetro.
 
---
 
## Iteración 7 · `it07_lote32`
 
**Hipótesis.** Con el mismo diseño, la it02 y la it05 acabaron en 9,5 y 3,7 manzanas, y las
curvas suben y bajan entre evaluaciones. Creo que el gradiente de REINFORCE con 8 partidas
por actualización es demasiado ruidoso. Con 32 partidas por lote, el gradiente promedia más
trayectorias y las curvas deberían ser más estables.
 
**Cambio.** `--batch-episodes 32` (antes 8; las demás opciones iguales). Observación de 10
dimensiones, recompensa sparse, sin baseline. Base de comparación: it02. Matiz: con el
mismo presupuesto de pasos, el lote de 32 hace unas 4 veces menos actualizaciones.
 
```
python experiments_3/lab_3_3_reinforce.py --obs custom --reward sparse --batch-episodes 32 --seeds 0,1 --steps 100000 --tag it07_lote32
```
 
**Predicción.** [MARCAR: antes / después] Curvas más suaves y semillas más parecidas entre
sí, pero con menos actualizaciones el aprendizaje será más lento, así que a 100k pasos las
manzanas serán similares o algo menores que en la it02 (entre 4 y 9). Si fuera mejor, sería
porque el ruido era el principal problema.
 
**Resultado.**
 
| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| it07_lote32 | REINFORCE | custom | sparse | 2 | 100.588 | 1,84 | [0,37, 3,32] | 1,84 | 0 % | 4 % | 96 % |
 
La base de comparación es la it02: la fila de `diario.py` marca "código de la observación"
porque compara con la it06 y se restauró la observación de 10 dimensiones. El único cambio
real respecto a la it02 es `--batch-episodes 32` (antes 8). [VERIFICAR con `git diff` que
`snake_design.py` es idéntico al de la it02.]
 
Frente a la it02 (9,48 manzanas), la it07 baja a 1,84 y el hambre sube del 49 % al 96 %.
Las dos semillas divergen: la seed 0 se queda en 0,35–0,65 manzanas durante todo el
entrenamiento y con `--watch` da vueltas sobre sí misma ([0, 0, 1], hambre ×3); la seed 1
despega a partir de los 50k (4,95 a los 75k y 4,35 al final) y ve [2, 6, 4]. El IC es muy
ancho ([0,37, 3,32]) y las curvas no son más estables: la mejora esperada en la
estabilidad no aparece.
 
**Decisión.** La hipótesis (un lote mayor reduce el ruido y estabiliza) no se confirma, pero
tampoco se puede descartar la idea de fondo, porque el cambio mezcla dos efectos: a igual
número de pasos, el lote de 32 hace unas 4 veces menos actualizaciones, y es probable que lo
que se ve sea aprendizaje más lento y no más ruido. La seed 1 «despega» tarde, lo que encaja
con eso. Por tanto, se descarta lote 32 con este presupuesto. Esto sugiere probar el sentido
contrario (lote más pequeño, más actualizaciones) para comprobar si el límite es la velocidad
de aprendizaje. Además, la seed 0 repite un recorrido cerrado: la observación no tiene
memoria y en evaluación se usa `argmax`, de modo que un ciclo es un punto fijo de la política
y acaba en hambre. Esto encaja con que el hambre domine en casi todas las iteraciones
(84–100 % desde la it03).
 
---
 
## Iteración 8 · `it08_lote4`
 
**Hipótesis.** En la it07, con un lote de 32 el rendimiento cayó y la seed 1 despegó tarde.
Mi explicación es que, con un presupuesto fijo de 100k pasos, el lote grande hace pocas
actualizaciones y aprende más despacio. Si es así, un lote más pequeño (más
actualizaciones) debería aprender más rápido.
 
**Cambio.** `--batch-episodes 4` (antes 8). Observación de 10 dimensiones y recompensa
sparse, sin baseline. Base de comparación: it02 (y it07 como el otro extremo).
 
```
python experiments_3/lab_3_3_reinforce.py --obs custom --reward sparse --batch-episodes 4 --seeds 0,1 --steps 100000 --tag it08_lote4
```
 
**Predicción.** [MARCAR: antes / después] Las manzanas subirán antes (a los 25–50k pasos ya
por encima de la it02) pero las curvas serán más ruidosas. A 100k pasos, entre 5 y 10
manzanas, con el hambre todavía como final dominante. Si saliera peor que la it02,
indicaría que el ruido pesa más que la velocidad.
 
**Resultado.**
 
| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| it08_lote4 | REINFORCE | custom | sparse | 2 | 100.171 | 7,64 | [4,52, 10,77] | 7,64 | 0 % | 22 % | 78 % |
 
Con lote 4 las dos semillas aprenden y no hay colapso: la seed 0 llega a 7,5 manzanas y la
seed 1 a 17,45, todavía subiendo a los 100k pasos. Con `--watch`: seed 0 [0, 19, 26]
(hambre, cuerpo, cuerpo) y seed 1 [10, 10, 11] (cuerpo, hambre, hambre). Frente a la it07
(1,84) la mejora es clara; frente a la it02 (9,48) no hay diferencia apreciable: los ICs se
solapan casi por completo.
 
**Decisión.** La hipótesis (el límite en la it07 era el menor número de actualizaciones, no
el ruido) se confirma en lo esencial: lote 32 → 1,84, lote 8 → 9,48, lote 4 → 7,64. Más
actualizaciones por paso ayudan hasta cierto punto, pero entre 4 y 8 no se distingue con 2
semillas. Matiz: el lote cambia a la vez el ruido del gradiente y el número de
actualizaciones, así que no se pueden separar los dos efectos con estos datos. **No hay base
para preferir el lote 4 sobre el 8**: el 8 tiene la media más alta y es el valor por
defecto, así que la configuración de confirmación usa lote 8.
 
---
 
## Iteración 9 · `screen_lr_0003` (lr = 3e-4)
 
**Hipótesis.** [RELLENAR con lo que pensasteis antes de lanzar] Borrador: la it07 sugiere
que la velocidad de aprendizaje condiciona el resultado a 100k pasos. Un lr 3 veces menor
(3e-4) debería hacer el entrenamiento más estable pero más lento.
 
**Cambio.** `--lr 0.0003` (antes 1e-3). Lote 8, observación de 10 dimensiones, recompensa
sparse, sin baseline. Base de comparación: it02.
 
```
python experiments_3/lab_3_3_reinforce.py --obs custom --reward sparse --batch-episodes 8 --lr 0.0003 --seeds 0,1 --steps 100000 --tag screen_lr_0003
```
 
**Predicción.** [RELLENAR: indicar si se escribió antes de lanzar]
 
**Resultado.**
 
| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| screen_lr_0003 | REINFORCE | custom | sparse | 2 | 100.273 | 0,72 | [0,55, 0,90] | 0,72 | 1 % | 1 % | 98 % |
 
La base es la it02; la fila de `diario.py` marca «lr, partidas por lote» porque compara con
la it08. Frente a la it02 (lr 1e-3, 9,48 manzanas) el aprendizaje es mucho más lento: ambas
semillas se quedan entre 0,3 y 1,05 manzanas durante todo el entrenamiento y el 98 % de las
partidas acaba por hambre. Con `--watch`, las dos semillas dan [1, 0, 0], hambre ×3, es
decir, una política que no va a la manzana.
 
**Decisión.** Se descarta con este presupuesto. Un lr 3 veces menor no aprende en 100k
pasos. Esto encaja con la it07 (lote 32): dos formas distintas de reducir la velocidad de
aprendizaje dan el mismo resultado, lo que sugiere que con 100k pasos el límite es la
velocidad. No se descarta que con 200k pasos recuperara terreno; no se ha probado.
 
---
 
## Iteración 10 · `screen_lr_003` (lr = 3e-3)
 
**Hipótesis.** [RELLENAR] Borrador: si la velocidad de aprendizaje es el límite, un lr 3
veces mayor (3e-3) debería aprender antes, a costa de más inestabilidad.
 
**Cambio.** `--lr 0.003` (antes 1e-3). Lote 8, observación de 10 dimensiones, recompensa
sparse, sin baseline. Base de comparación: it02.
 
```
python experiments_3/lab_3_3_reinforce.py --obs custom --reward sparse --batch-episodes 8 --lr 0.003 --seeds 0,1 --steps 100000 --tag screen_lr_003
```
 
**Predicción.** [RELLENAR: indicar si se escribió antes de lanzar]
 
**Resultado.**
 
| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| screen_lr_003 | REINFORCE | custom | sparse | 2 | 100.651 | 6,55 | [6,47, 6,63] | 6,55 | 8 % | 28 % | 64 % |
 
La seed 0 sube pronto (6,10 a los 50k y 7,90 a los 75k) y termina en 5,40; la seed 1 está en
1,30 a los 75k y salta a 16,40 en la última evaluación. Frente a la it02 no hay mejora
clara: 6,55 frente a 9,48. El IC estrecho es engañoso: las dos semillas promedian casi lo
mismo (6,47 y 6,63) por casualidad, a pesar de tener trayectorias muy distintas. Aparece de
nuevo la pared (8 %), que en la it02 era del 1 %. [AÑADIR `--watch` de esta iteración.]
 
**Decisión.** No mejora lr 1e-3; se mantiene como valor por defecto. Patrón con el lr:
3e-4 → 0,72; 1e-3 → 9,48; 3e-3 → 6,55. Hay un óptimo en torno al valor por defecto y el lr
más alto hace la política más inestable (la pared reaparece y la seed 1 pasa de 1,30 a 16,40
en 25k pasos). Con 2 semillas, la diferencia entre 1e-3 y 3e-3 no es concluyente.
 
---
 
## Iteración 11 · `it11_sin_normalizar`
 
**Hipótesis.** [RELLENAR] Borrador: normalizar G (restar la media del lote y dividir por la
desviación) estabiliza el gradiente. Quitarlo debería empeorar el aprendizaje; la iteración
sirve para justificar la decisión de implementación.
 
**Cambio.** `--no-normalize` (se normalizaba G por defecto). Resto igual que la it02.
[VERIFICAR el comando exacto y el lote usados.]
 
```
python experiments_3/lab_3_3_reinforce.py --obs custom --reward sparse --no-normalize --seeds 0,1 --steps 100000 --tag it11_sin_normalizar
```
 
**Predicción.** [RELLENAR: indicar si se escribió antes de lanzar]
 
**Resultado.**
 
| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| it11_sin_normalizar | REINFORCE | custom | sparse | 2 | 100.516 | 0,16 | [0,05, 0,27] | 0,16 | 18 % | 1 % | 81 % |
 
Frente a la it02 (9,48), el rendimiento se hunde a 0,16 manzanas, y la pared reaparece
(18 %). Es el efecto más grande de todas las exploraciones de hiperparámetros.
 
**Decisión.** Se mantiene la normalización. Hipótesis sobre por qué (sin comprobar): con
sparse, los retornos de las partidas cortas son casi todos negativos (−1); sin normalizar,
todas las acciones tomadas se penalizan y la señal relativa entre buenas y malas se pierde.
Restar la media del lote actúa como un baseline constante, que es justo lo que falta. Esto
justifica la normalización por defecto del apartado de Implementación.
 
---
 
## Iteración 12 · `it12_hidden_128`
 
**Hipótesis.** [RELLENAR] Borrador: con una observación de solo 10 valores, la red de 64
neuronas debería bastar; si la capacidad fuera el límite, 128 neuronas mejorarían.
 
**Cambio.** `--hidden 128` (antes 64). Resto igual que la it02. [VERIFICAR el comando
exacto.]
 
```
python experiments_3/lab_3_3_reinforce.py --obs custom --reward sparse --hidden 128 --seeds 0,1 --steps 100000 --tag it12_hidden_128
```
 
**Predicción.** [RELLENAR: indicar si se escribió antes de lanzar]
 
**Resultado.**
 
| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| it12_hidden_128 | REINFORCE | custom | sparse | 2 | 100.470 | 7,52 | [7,17, 7,87] | 7,52 | 2 % | 37 % | 62 % |
 
Frente a la it02 (9,48 [6,82, 12,13]) no hay diferencia apreciable: el intervalo de la it02
contiene al de la it12. La composición de finales es parecida.
 
**Decisión.** Se descarta: la capacidad de la red no es el límite. Se mantiene 64.
 
---
 
## Iteración 13 · `it113_gamma_0.95`
 
**Hipótesis.** [RELLENAR] Borrador: con recompensa sparse, un γ menor acorta el horizonte y
puede reducir la varianza de G; un γ mayor da más peso a comer lejos en el futuro.
 
**Cambio.** `--gamma 0.95` (antes 0,99). Resto igual que la it02 (100k pasos, sin
baseline). [VERIFICAR el comando exacto y el lote.]
 
```
python experiments_3/lab_3_3_reinforce.py --obs custom --reward sparse --gamma 0.95 --seeds 0,1 --steps 100000 --tag it113_gamma_0.95
```
 
**Predicción.** [RELLENAR: indicar si se escribió antes de lanzar]
 
**Resultado.**
 
| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| it113_gamma_0.95 | REINFORCE | custom | sparse | 2 | 100.414 | 8,27 | [7,62, 8,93] | 8,27 | 2 % | 38 % | 60 % |
 
La fila de `diario.py` marca «baseline, pasos, γ» porque compara con la fila anterior
(la confirmación con baseline); la base real es la it02. Resultado parecido a la it02 (9,48).
 
**Decisión.** Sin diferencia apreciable con 2 semillas; se mantiene γ = 0,99.
 
---
 
## Iteración 14 · `it114_gamma_0.995`
 
**Hipótesis.** [RELLENAR] Borrador: complementa la it13; un γ más alto alarga el horizonte.
 
**Cambio.** `--gamma 0.995`. Resto igual que la it02. [VERIFICAR el comando exacto.]
 
```
python experiments_3/lab_3_3_reinforce.py --obs custom --reward sparse --gamma 0.995 --seeds 0,1 --steps 100000 --tag it114_gamma_0.995
```
 
**Predicción.** [RELLENAR: indicar si se escribió antes de lanzar]
 
**Resultado.**
 
| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| it114_gamma_0.995 | REINFORCE | custom | sparse | 2 | 100.033 | 6,67 | [4,88, 8,45] | 6,67 | 1 % | 28 % | 71 % |
 
**Decisión.** Sin diferencia apreciable con 2 semillas; γ no es una palanca relevante con
recompensa sparse. Se mantiene γ = 0,99.
 
---
 
# Fase de confirmación (5 semillas, 200 000 pasos)
 
Configuración final de REINFORCE: observación custom de 10 dimensiones, recompensa sparse,
lote de 8 partidas (valor por defecto), lr 1e-3, γ 0,99, normalización activada. Se confirma
el lote 8 (y no el 4) porque la exploración no encontró ninguna diferencia medible entre
ambos y el 8 tuvo la media más alta (it08).
 
**Aviso sobre las semillas.** Las semillas 0 y 1 son las mismas que en las exploraciones, así
que sus primeros 100k pasos repiten la it02 (y, con baseline, la it05). No son réplicas
independientes de la exploración.
 
## Confirmación 1 · `it0X_final_lote`
 
**Hipótesis.** La mejor configuración de la exploración (it02) rendía ~9,5 manzanas con 2
semillas, pero con mucha dispersión. Con 5 semillas y 200k pasos se verá si ese valor era
representativo.
 
**Cambio.** Solo `--seeds 0-4` y 200k pasos (el valor por defecto).
 
```
python experiments_3/lab_3_3_reinforce.py --obs custom --reward sparse --seeds 0-4 --tag it0X_final_lote
```
 
**Predicción.** [RELLENAR: indicar si se escribió antes de lanzar]
 
**Resultado.**
 
| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| it0X_final_lote | REINFORCE | custom | sparse | 5 | 200.279 | 10,21 | [5,61, 13,08] | 11,94 | 3 % | 45 % | 52 % |
 
Por semilla (media de las últimas 3 evaluaciones): s0 13,9 · s1 12,0 · s2 **1,4** · s3 11,9 ·
s4 11,9. Cuatro de las cinco semillas superan las 10 manzanas y una (s2) no despega en todo
el entrenamiento. El 9,48 de la it02 no era un valor atípico. Dentro de una misma semilla hay
oscilaciones grandes entre evaluaciones (la s1 pasa de 15,6 a 2,0 y vuelve a 17,5).
 
**Decisión.** Se confirma como configuración de REINFORCE. Límites: el rendimiento depende
mucho de la semilla, y con 20 partidas por evaluación hay ruido en cada punto de la curva.
 
## Confirmación 2 · `it0X_final_lote_baseline`
 
**Hipótesis.** El baseline reduce la varianza del gradiente y estabiliza el aprendizaje, de
modo que más semillas llegan a buen rendimiento.
 
**Cambio.** Solo `--baseline` respecto a `it0X_final_lote`.
 
```
python experiments_3/lab_3_3_reinforce.py --obs custom --reward sparse --seeds 0-4 --baseline --tag it0X_final_lote_baseline
```
 
**Predicción.** [RELLENAR: indicar si se escribió antes de lanzar]
 
**Resultado.**
 
| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| it0X_final_lote_baseline | REINFORCE + baseline | custom | sparse | 5 | 200.037 | 4,81 | [1,68, 9,30] | 3,38 | 2 % | 26 % | 73 % |
 
Por semilla: s0 13,3 · s1 4,9 · s2 0,6 · s3 2,0 · s4 3,3. Solo la s0 supera las 10 manzanas
(1 de 5, frente a 4 de 5 sin baseline). Los intervalos con y sin baseline se solapan
([5,61, 13,08] frente a [1,68, 9,30]), así que la diferencia de medias no es concluyente
por sí sola; el reparto por semillas apunta en la misma dirección.
 
**Decisión.** La hipótesis no se confirma: en este diseño y presupuesto, el baseline no
reduce la varianza y probablemente perjudica. Hipótesis sin comprobar: la red de valor ve la
misma observación de 10 valores, que no incluye la longitud ni los pasos sin comer, y el
retorno futuro depende justo de eso, así que v̂(s) predice mal y la ventaja resta ruido en
lugar de varianza. Límite: no se probó otro `--lr-value` para la red de valor, así que no se
puede descartar que sea un problema de ajuste.
 
## Referencia · `itX_ref_a2c` e `itX_ref_ppo`
 
**Hipótesis.** A2C y PPO, con bootstrapping y estimación de ventaja, deberían superar a
REINFORCE con el mismo diseño y presupuesto.
 
**Cambio.** Algoritmo (SB3), con la misma observación custom y recompensa sparse.
 
```
python experiments_3/lab_3_3_referencia_sb3.py --obs custom --seeds 0-4 --tag itX_ref
```
 
[VERIFICAR el comando exacto usado y cómo se generaron los tags `itX_ref_a2c` e `itX_ref_ppo`.]
 
**Predicción.** [RELLENAR: indicar si se escribió antes de lanzar]
 
**Resultado.**
 
| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| itX_ref_a2c | A2C | custom | sparse | 5 | 200.000 | 15,59 | [14,92, 16,16] | 15,70 | 0 % | 100 % | 0 % |
| itX_ref_ppo | PPO | custom | sparse | 5 | 200.704 | 22,08 | [21,29, 22,86] | 22,19 | 0 % | 100 % | 0 % |
 
PPO > A2C > REINFORCE, con intervalos que no se solapan entre PPO y los demás. Además, los
intervalos de A2C y PPO son mucho más estrechos que los de REINFORCE: son mucho más estables
entre semillas. Las partidas de ambos acaban siempre por cuerpo (100 %) y nunca por hambre,
a diferencia de REINFORCE (52 % hambre).
 
**Decisión / análisis.** [COMPLETAR con los hiperparámetros reales de
`lab_3_3_referencia_sb3.py`: entornos en paralelo, `n_steps`, GAE, `ent_coef`, épocas.]
Hipótesis a contrastar con ese código: la ventaja viene de GAE y bootstrapping (menos
varianza) y de hacer más actualizaciones por paso de entorno. Los algoritmos mejores ya no
se quedan en bucles hasta el hambre: se encierran en su propio cuerpo, que pasa a ser el
siguiente cuello de botella. Límite del diseño: la observación solo indica el peligro
adyacente, no el espacio libre. Las casillas libres (it03) fallaron con REINFORCE, quizá por
los bucles hasta el hambre; con PPO no se han probado.
 
---
 
## Iteración 15 · `it15_recompensa_distance`

**Hipótesis.** En la it02, con observación custom y recompensa sparse, el 49 % de las partidas
acabó por hambre: evitar morir no bastaba para que la política fuera hacia la manzana. La
recompensa `distance` añade una señal positiva al acercarse y negativa al alejarse. Manteniendo
la observación custom de 10 dimensiones, debería reducir los finales por hambre y conservar
o superar las ~9,5 manzanas de la it02.

**Cambio.** Solo la recompensa respecto a la it02: `sparse` → `distance`. Se mantienen la
observación custom de 10 dimensiones, REINFORCE sin baseline y los demás parámetros por
defecto. Base de comparación: it02.

```
python experiments_3/lab_3_3_reinforce.py --obs custom --reward distance --seeds 0,1 --steps 100000 --tag it15_recompensa_distance
```

**Predicción.** Escrita antes de lanzar. Esperaba mantener o superar ~9,5 manzanas y reducir
los finales por hambre frente al 52 % de la confirmación final.

**Resultado.**

| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| it15_recompensa_distance | REINFORCE | custom | distance | 2 | 100.001 | 9,25 | [8,33, 10,17] | 9,25 | 1 % | 86 % | 13 % |

La tabla usa la media de las últimas 3 evaluaciones por semilla. Las evaluaciones impresas
al último checkpoint dieron 13,85 manzanas para la semilla 0 y 10,05 para la semilla 1.
Frente a la it02 (9,48 manzanas, 49 % hambre y 50 % cuerpo), it15 mantiene prácticamente
las mismas manzanas (9,25), baja el hambre al 13 %, pero los finales por cuerpo suben al
86 %. La predicción se cumple parcialmente: reduce el hambre, pero no supera las manzanas de
la referencia. Solo hay 2 semillas; no se compara el retorno porque la recompensa es distinta.

**Decisión.** Resultado prometedor frente a sparse para reducir el hambre, pero no es una
mejora global demostrada: los finales se desplazan principalmente a choques con el cuerpo.
Confirmar con más semillas y un control sparse emparejado antes de decidir.

---

## Iteración 16 · `it16_distance_confirm`

**Hipótesis.** Comprobar si el rendimiento de la it15 se mantiene con cinco semillas nuevas y
el doble de pasos: alrededor de 9,5 manzanas por partida y menos finales por hambre que con
la recompensa sparse.

**Cambio.** Confirmación de la misma configuración `distance` de la it15; se amplía el
presupuesto a 200 000 pasos y se usan las semillas 2–6. La observación custom de 10
dimensiones y REINFORCE sin baseline se mantienen. Aún no se había ejecutado el control
`sparse` con esas mismas semillas y pasos al lanzar it16.

```
python experiments_3/lab_3_3_reinforce.py --obs custom --reward distance --seeds 2-6 --steps 200000 --tag it16_distance_confirm
```

**Predicción.** No se registró una predicción cuantitativa previa a esta confirmación; el
objetivo era comprobar si se reproducía el resultado de it15 con más semillas.

**Resultado.**

| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| it16_distance_confirm | REINFORCE | custom | distance | 5 | 200.372 | 9,55 | [8,38, 10,74] | 9,57 | 0 % | 74 % | 26 % |

La tabla usa la media de las últimas 3 evaluaciones de cada semilla. Por semilla: s2 10,00 ·
s3 8,97 · s4 7,38 · s5 11,67 · s6 9,75 manzanas. El promedio de 9,55 confirma que el nivel
de manzanas de it15 (9,25) se mantiene; el hambre queda en 26 % y el 74 % acaba por cuerpo.
El resultado es compatible con la hipótesis, pero falta compararlo directamente con sparse:
it02 usó solo 2 semillas y 100 000 pasos, por lo que no es el control emparejado de esta
confirmación. Ese control se ejecutó después como it17.

**Decisión.** `distance` mantiene alrededor de 9,5 manzanas en cinco semillas, pero el cuerpo
sigue siendo la causa dominante de finalización. Para decidir si la señal direccional aporta
una mejora frente a sparse, se ejecutó el control emparejado it17.

---

## Iteración 17 · `it17_sparse_control`

**Hipótesis.** Comparar la recompensa sparse con `distance` manteniendo idénticas las semillas
2–6, el presupuesto de 200 000 pasos, la observación custom de 10 dimensiones y REINFORCE sin
baseline. Si `distance` aporta una señal útil, debería reducir los finales por hambre sin
perder manzanas.

**Cambio.** Solo la recompensa respecto a it16: `distance` → `sparse`. Este es el control
emparejado de it16.

```
python experiments_3/lab_3_3_reinforce.py --obs custom --reward sparse --seeds 2-6 --steps 200000 --tag it17_sparse_control
```

**Predicción.** No se registró una predicción cuantitativa previa al lanzamiento.

**Resultado.**

| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| it17_sparse_control | REINFORCE | custom | sparse | 5 | 200.236 | 9,09 | [4,88, 12,61] | 10,14 | 3 % | 39 % | 59 % |

La tabla usa la media de las últimas 3 evaluaciones de cada semilla. Por semilla: s2 1,37 ·
s3 11,92 · s4 11,87 · s5 6,65 · s6 13,67 manzanas. Frente a it16 (`distance`), sparse
obtiene 9,09 frente a 9,55 manzanas; los intervalos se solapan y el resultado cambia mucho
según la semilla. `Distance` reduce los finales por hambre (26 % frente a 59 %), pero aumenta
los finales por cuerpo (74 % frente a 39 %). Las paredes representan 0 % con distance y 3 %
con sparse.

**Decisión.** La comparación emparejada apoya que `distance` desplaza finales por hambre
hacia choques con el cuerpo, pero no muestra una mejora clara en manzanas. No hay un ganador
global: depende de qué causa de finalización se quiera priorizar. El retorno no se compara
porque las recompensas son distintas.

---

## Iteración 18 · `it18_distance_005`

**Hipótesis.** En it16, `distance` mantuvo las manzanas pero el 74 % de las partidas acabó por
cuerpo. Reducir a la mitad la intensidad del shaping podría conservar parte de la señal que
guía hacia la manzana y reducir esos choques; cabe esperar que el hambre aumente algo.

**Cambio.** Solo la intensidad del shaping `distance`: de ±0,1 a ±0,05 en `snake_env.py`.
Se mantienen la observación custom de 10 dimensiones, REINFORCE sin baseline y los demás
parámetros. La recompensa por comer (+1) y por morir (−1) no cambia. La intensidad se cambió
directamente en el código y no queda registrada en `config.json`.

```
python experiments_3/lab_3_3_reinforce.py --obs custom --reward distance --seeds 0,1 --steps 100000 --tag it18_distance_005
```

**Predicción.** Escrita antes de lanzar. Esperaba mantener las manzanas cerca de los resultados
de it16/it17, reducir los finales por cuerpo respecto a it16 y aceptar un posible aumento del
hambre.

**Resultado.**

| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| it18_distance_005 | REINFORCE | custom | distance (0,05) | 2 | 100.212 | 6,63 | [6,28, 6,98] | 6,63 | 0 % | 62 % | 38 % |

La tabla usa la media de las últimas 3 evaluaciones por semilla. Por semilla: s0 6,98 y s1
6,28 manzanas, frente a 10,17 y 8,33 en it15, respectivamente. La media baja de 9,25 a
6,63; los finales por cuerpo bajan de 86 % a 62 %, mientras que los finales por hambre suben
de 13 % a 38 %. La predicción se cumple en las causas de finalización, pero no en las
manzanas. Son solo 2 semillas, así que el resultado es exploratorio.

**Decisión.** No adoptar todavía la intensidad 0,05: reduce los choques por cuerpo, pero
también baja las manzanas en ambas semillas y aumenta el hambre. Si se quisiera confirmar
este compromiso, haría falta una evaluación con más semillas; no se comparan los retornos
porque cambia la recompensa.

---

## Iteración 19 · `it19_espacio_libre_distance`

**Hipótesis.** En it16, con recompensa `distance`, el 74 % de las partidas acabó por cuerpo.
La observación custom indica el peligro inmediato, pero no cuánto espacio hay más allá.
Añadir el número de casillas vacías en línea recta por dirección podría ayudar a anticipar
callejones sin salida. Esta observación ya se probó en it03 con recompensa sparse y no
funcionó; it19 comprueba si el shaping `distance` cambia ese resultado.

**Cambio.** Solo la observación: de 10 a 14 dimensiones. Se añaden cuatro conteos de casillas
vacías en línea recta, en orden izquierda, derecha, abajo y arriba, normalizados por el tamaño
del tablero. Se detienen en el cuerpo o el borde; la cola se considera ocupada. Se mantiene la
recompensa `distance` con intensidad ±0,05, REINFORCE sin baseline y los demás parámetros.

**Predicción.** Esperamos reducir los finales por cuerpo respecto al 74 % de it16 y mantener
las manzanas alrededor de 9,5 por partida. Si las manzanas caen o vuelve a dominar el hambre,
no se conservará el rasgo sin más pruebas.

**Comando de exploración.** Las semillas 2 y 3 permiten comparar con las evaluaciones de
100 000 pasos de it16:

```
python experiments_3/lab_3_3_reinforce.py --obs custom --reward distance --seeds 2,3 --steps 100000 --tag it19_espacio_libre_distance
```

**Resultado.**

| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| it19_espacio_libre_distance | REINFORCE | custom (14D) | distance (0,05) | 2 | 100.358 | 4,40 | [3,98, 4,82] | 4,40 | 0 % | 22 % | 78 % |

La tabla usa la media de las últimas 3 evaluaciones por semilla. Por semilla: s2 4,82 y s3
3,98 manzanas. Frente a it16, la media hasta 100 000 pasos baja de 7,82 a 4,40; los finales
por cuerpo bajan de 73 % a 22 %, pero el hambre sube de 27 % a 78 %. Sin embargo, it16 usó
10 dimensiones y `distance` ±0,1, mientras que it19 usó 14 dimensiones y ±0,05: la
comparación no permite atribuir los cambios solo a la observación. Frente a it18, que usó
10 dimensiones y ±0,05, it19 también obtiene menos manzanas (4,40 frente a 6,63), pero las
semillas son distintas. La predicción de mantener ~9,5 manzanas no se cumple.

**Decisión.** El resultado no justifica conservar ni descartar aún los cuatro rasgos: la
comparación con it16 mezcla cambios de observación y de intensidad. Se propone un control con
10 dimensiones, manteniendo ±0,05 y las mismas semillas y pasos que it19:

```
python experiments_3/lab_3_3_reinforce.py --obs custom --reward distance --seeds 2,3 --steps 100000 --tag it20_obs10_distance_005
```

## Iteración 20 · `it20_obs10_distance_005`

**Objetivo.** Comparar la observación custom de 10 dimensiones con las 14 dimensiones de
it19, manteniendo `distance` ±0,05, las semillas 2 y 3 y 100 000 pasos.

El primer intento se descarta porque se ejecutó con 14 dimensiones, igual que it19. No se
incluyen sus métricas. La observación custom ya se restauró a 10 dimensiones y pasó
`--check`. La ejecución corregida es:

```
python experiments_3/lab_3_3_reinforce.py --obs custom --reward distance --seeds 2,3 --steps 100000 --tag it20_obs10_distance_005
```

**Resultado.**

| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| it20_obs10_distance_005 | REINFORCE | custom (10D) | distance (0,05) | 2 | 100.332 | 6,71 | [5,15, 8,27] | 6,71 | 0 % | 64 % | 36 % |

La tabla usa la media de las últimas 3 evaluaciones por semilla. Frente a it19 (14D), it20
sube de 4,40 a 6,71 manzanas y reduce el hambre del 78 % al 36 %, pero aumenta los finales por
cuerpo del 22 % al 64 %. Es una comparación emparejada en semillas, pasos y recompensa que
sugiere un compromiso entre hambre y choques con el cuerpo; solo hay 2 semillas, así que es
exploratoria.

---

# Síntesis
 
- **Lo único que movió las manzanas de forma clara fue la observación** (it01 → it02: de 0,09
  a ~10), y dentro de ella, el rasgo de peligro inmediato más la dirección (it06).
- **En la comparación emparejada it16–it17, `distance` y `sparse` obtienen medias similares**
  (9,55 y 9,09 manzanas; IC solapados). `Distance` reduce el hambre (26 % frente a 59 %),
  pero aumenta los finales por cuerpo (74 % frente a 39 %); no hay una mejora global clara.
- **Bajar la intensidad de `distance` a 0,05** (it18) redujo los finales por cuerpo (62 %),
  pero las manzanas bajaron a 6,63 y el hambre subió a 38 %. Es exploratorio: solo 2 semillas.
- **It19 (14D) e it20 (10D), ambas con `distance` ±0,05**, obtuvieron 4,40 y 6,71 manzanas,
  respectivamente. Con 10D bajó el hambre (78 % → 36 %), pero subieron los finales por cuerpo
  (22 % → 64 %); el resultado es exploratorio por usar solo 2 semillas.
- **Sin efecto medible o peor:** casillas libres (it03), penalización por paso (it04),
  baseline (it05 y confirmación con 5 semillas), lote 32 y lote 4, lr 3e-4 y 3e-3, γ y red
  de 128 neuronas.
- **Normalizar G es imprescindible** con recompensa sparse (it11: 0,16 manzanas sin
  normalizar).
- **El rendimiento de REINFORCE depende mucho de la semilla** (4 de 5 semillas a ~12
  manzanas, 1 de 5 sin despegar). PPO y A2C son mucho más estables y rinden más.
- **Cuello de botella dominante:** hambre en REINFORCE (política sin memoria que entra en
  bucles al jugar con `argmax`); cuerpo en PPO y A2C (la observación no informa del espacio
  libre).
- **Límites:** casi todas las exploraciones usan solo 2 semillas; las diferencias de pocas
  manzanas entre ellas no son concluyentes. La ablación (it06) tampoco se repitió con 5
  semillas.
 
---
 
## Tabla resumen
 
Generada con `python experiments_3/diario.py logs/lab_3_3`. La última columna compara con la
fila anterior de la tabla (orden alfabético), no con la base real de cada ficha.
 
| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre | Cambia respecto a la anterior |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| it01_original | REINFORCE | original | sparse | 2 | 100.028 | 0,09 | [0,07, 0,12] | 0,09 | 100 % | 0 % | 0 % | punto de partida |
| it02_peligro | REINFORCE | custom | sparse | 2 | 100.726 | 9,48 | [6,82, 12,13] | 9,48 | 1 % | 50 % | 49 % | obs |
| it03_libres | REINFORCE | custom | sparse | 2 | 100.053 | 0,54 | [0,37, 0,72] | 0,54 | 0 % | 0 % | 100 % | código de la observación |
| it04_penalizacion | REINFORCE | custom | custom | 2 | 100.123 | 4,90 | [4,62, 5,18] | 4,90 | 1 % | 13 % | 86 % | recompensa, código de la observación |
| it05_baseline | REINFORCE + baseline | custom | sparse | 2 | 100.156 | 3,69 | [0,98, 6,40] | 3,69 | 2 % | 13 % | 84 % | baseline, recompensa |
| it06_sin_direccion | REINFORCE | custom | sparse | 2 | 100.259 | 1,75 | [1,17, 2,33] | 1,75 | 1 % | 4 % | 95 % | baseline, código de la observación |
| it07_lote32 | REINFORCE | custom | sparse | 2 | 100.588 | 1,84 | [0,37, 3,32] | 1,84 | 0 % | 4 % | 96 % | código de la observación, partidas por lote |
| it08_lote4 | REINFORCE | custom | sparse | 2 | 100.171 | 7,64 | [4,52, 10,77] | 7,64 | 0 % | 22 % | 78 % | partidas por lote |
| it0X_final_lote | REINFORCE | custom | sparse | 5 | 200.279 | 10,21 | [5,61, 13,08] | 11,94 | 3 % | 45 % | 52 % | pasos, partidas por lote |
| it0X_final_lote_baseline | REINFORCE + baseline | custom | sparse | 5 | 200.037 | 4,81 | [1,68, 9,30] | 3,38 | 2 % | 26 % | 73 % | baseline |
| it113_gamma_0.95 | REINFORCE | custom | sparse | 2 | 100.414 | 8,27 | [7,62, 8,93] | 8,27 | 2 % | 38 % | 60 % | baseline, pasos, γ |
| it114_gamma_0.995 | REINFORCE | custom | sparse | 2 | 100.033 | 6,67 | [4,88, 8,45] | 6,67 | 1 % | 28 % | 71 % | γ |
| it11_sin_normalizar | REINFORCE | custom | sparse | 2 | 100.516 | 0,16 | [0,05, 0,27] | 0,16 | 18 % | 1 % | 81 % | γ, normalización |
| it12_hidden_128 | REINFORCE | custom | sparse | 2 | 100.470 | 7,52 | [7,17, 7,87] | 7,52 | 2 % | 37 % | 62 % | neuronas, normalización |
| it15_recompensa_distance | REINFORCE | custom | distance | 2 | 100.001 | 9,25 | [8,33, 10,17] | 9,25 | 1 % | 86 % | 13 % | recompensa, neuronas |
| it16_distance_confirm | REINFORCE | custom | distance | 5 | 200.372 | 9,55 | [8,38, 10,74] | 9,57 | 0 % | 74 % | 26 % | pasos |
| it17_sparse_control | REINFORCE | custom | sparse | 5 | 200.236 | 9,09 | [4,88, 12,61] | 10,14 | 3 % | 39 % | 59 % | recompensa |
| it18_distance_005 | REINFORCE | custom | distance (0,05) | 2 | 100.212 | 6,63 | [6,28, 6,98] | 6,63 | 0 % | 62 % | 38 % | recompensa, intensidad |
| it19_espacio_libre_distance | REINFORCE | custom (14D) | distance (0,05) | 2 | 100.358 | 4,40 | [3,98, 4,82] | 4,40 | 0 % | 22 % | 78 % | código de la observación |
| it20_obs10_distance_005 | REINFORCE | custom (10D) | distance (0,05) | 2 | 100.332 | 6,71 | [5,15, 8,27] | 6,71 | 0 % | 64 % | 36 % | código de la observación |
| itX_ref_a2c | A2C | custom | sparse | 5 | 200.000 | 15,59 | [14,92, 16,16] | 15,70 | 0 % | 100 % | 0 % | algoritmo, pasos |
| itX_ref_ppo | PPO | custom | sparse | 5 | 200.704 | 22,08 | [21,29, 22,86] | 22,19 | 0 % | 100 % | 0 % | algoritmo |
| screen_lr_0003 | REINFORCE | custom | sparse | 2 | 100.273 | 0,72 | [0,55, 0,90] | 0,72 | 1 % | 1 % | 98 % | algoritmo, pasos |
| screen_lr_003 | REINFORCE | custom | sparse | 2 | 100.651 | 6,55 | [6,47, 6,63] | 6,55 | 8 % | 28 % | 64 % | lr |
 
(Manzanas: media de las últimas 3 evaluaciones de cada semilla; Pared/Cuerpo/Hambre: cómo acabaron esas partidas)
Aviso: las filas con menos de 5 semillas son exploración; las conclusiones van con 5.
 