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

**Predicción.** (Nota: escrita después de lanzar / escrita antes de lanzar. Dejad solo la
que sea verdad.) Esperaba entre 1 y 2 manzanas, que es la orientación del README, y que
casi todas las partidas acabaran en pared, porque es la causa de muerte más probable de una
política que no ve los bordes.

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

## Iteración 2 · `it02_peligro`

**Hipótesis.** En la it01 el 100 % de las partidas acabó en pared: el agente no sabe cuándo
la casilla siguiente es mortal. Si la observación le da un indicador de peligro por cada
acción (en el mismo orden que las acciones del entorno), más la dirección actual y el Δ a
la manzana (10 valores en total), debería evitar chocar con la pared.

**Cambio.** Observación `custom` de 10 dimensiones: dirección one-hot (4), Δ a la manzana
normalizado (2) y peligro de cada una de las 4 acciones (4). Rasgos calculados declarados:
peligro inmediato (pared o cuerpo, sin contar la cola, que se mueve). Recompensa sparse sin
cambios.

```
python experiments_3/lab_3_3_reinforce.py --obs custom --reward sparse --seeds 0,1 --steps 100000 --tag it02_peligro
```

**Predicción.** Subirán las manzanas, hasta unas 3–6 por partida. La pared dejará de ser
casi el único final y aparecerán cuerpo y hambre, porque con peligro inmediato la serpiente
ya no va derecha al borde pero sigue sin planificar. REINFORCE vanilla sigue siendo muy
ruidoso con 2 semillas. (Ajustad estos números a lo que de verdad esperéis.)
**Resultado.**

| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre | Cambia |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| it02_peligro | REINFORCE | custom | sparse | 2 | 100.726 | 9,48 | [6,82, 12,13] | 9,48 | 1 % | 50 % | 49 % | obs |

Frente a la it01 (0,09 manzanas, 100 % pared), el agente pasa a ~9,5 manzanas y la pared
casi desaparece (1 %). En la última evaluación, las semillas llegan a 12,45 y 15,45
manzanas. Con `--watch`: seed 0 [4, 18, 31] (hambre, cuerpo, cuerpo) y seed 1 [24, 6, 32]
(cuerpo ×3). La serpiente come, pero no va a la manzana por el camino más directo: da
vueltas. Las curvas de `eval/mean_score` siguen subiendo a los 100k pasos, así que no
han convergido. Con 2 semillas hay mucha dispersión (IC amplio).

**Decisión.** Se queda: la observación con peligro inmediato es la mejor hasta ahora y
confirma el diagnóstico de la it01 (el cuello de botella era no ver el peligro). El
cuello de botella nuevo cambia de naturaleza: el 99 % de las partidas acaba por cuerpo
(50 %) o hambre (49 %). La serpiente ve la casilla de al lado, pero no ve el espacio que
le queda: cuando crece, se encierra en su propio cuerpo, o entra en un bucle (política
determinista en evaluación, sin memoria) hasta que se agota el hambre. Siguiente
iteración: darle el número de casillas libres en cada dirección.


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

**Predicción.** Las manzanas subirán de ~9,5 a algo entre 12 y 18. El porcentaje de
muertes por cuerpo bajará de forma clara. Creo que el hambre bajará menos, porque las
vueltas pueden deberse a la falta de incentivo para ir directo y no solo a no ver
el espacio. (Ajustad los números a lo que de verdad esperéis.)

**Resultado.**

| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre | Cambia |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| it03_libres | REINFORCE | custom | sparse | 2 | 100.053 | 0,54 | [0,37, 0,72] | 0,54 | 0 % | 0 % | 100 % | código de la observación |

Las manzanas bajan de 9,48 (it02) a 0,54 y todas las partidas acaban por hambre. Con
`--watch`, ambas semillas repiten un recorrido de ida y vuelta sin ir a la manzana.
Comprobé la observación en el estado inicial y los valores son los esperados, así que no es
un error de implementación.

**Decisión.** Se descarta: la hipótesis (las casillas libres reducirían cuerpo y hambre)
queda refutada. Hipótesis sobre por qué: con recompensa sparse, acabar por hambre vale 0 y
morir vale −1, así que con una observación que facilita no morir, el agente converge a
bucles seguros que no comen. Esto apunta a la recompensa y no a la observación. Siguiente
paso: partir de la observación de la it02 y atacar el hambre con una penalización por paso.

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

**Predicción.** Escrita después de lanzar, y debe constar así. Lo que razonaba: la columna
de hambre bajaría respecto a la it02 (de 49 % a menos de 30 %) y las manzanas subirían algo,
hasta unas 10–13. Resultado real: el hambre subió a 86 % y las manzanas bajaron a 4,90.

**Resultado.**

| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre | Cambia |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| it04_penalizacion | REINFORCE | custom | custom | 2 | 100.123 | 4,90 | [4,62, 5,18] | 4,90 | 1 % | 13 % | 86 % | recompensa, código de la observación |

La base de comparación es la it02 (obs de 10 dimensiones, sparse), no la it03: la fila marca
"código de la observación" porque volví a la observación de 10 dimensiones, así que el único
cambio real respecto a la it02 es la penalización de 0,001 por paso.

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

**Predicción.** Las manzanas serán iguales o algo mayores que en la it02 (entre 10 y 18), y
sobre todo con curvas menos irregulares entre evaluaciones y entre semillas. No espero que
el hambre desaparezca, porque el baseline reduce la varianza pero no cambia qué se premia.
(Ajustadlo a lo que de verdad esperéis y escribidlo antes de lanzar.)

**Resultado.**

| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre | Cambia |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| it05_baseline | REINFORCE + baseline | custom | sparse | 2 | 100.156 | 3,69 | [0,98, 6,40] | 3,69 | 2 % | 13 % | 84 % | baseline, recompensa |

La base de comparación es la it02 (misma observación y recompensa sparse); la fila marca
"recompensa" solo porque `diario.py` compara con la it04. El único cambio real es `--baseline`.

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

## Iteración 6 · `it06_sin_direccion`

**Hipótesis.** La dirección one-hot de la it02 es casi redundante: el peligro de ir en
sentido contrario es siempre 1 (choca con el cuello), así que el agente ya puede inferir su
dirección a partir de los 4 indicadores de peligro. Si es así, quitarla no debería
empeorar el rendimiento y reduciría la observación de 10 a 6 dimensiones.

**Cambio.** Ablación: observación custom sin la dirección one-hot (6 dimensiones: Δ manzana
y 4 peligros). Sin baseline y con recompensa sparse. Base de comparación: it02.

```
python experiments_3/lab_3_3_reinforce.py --obs custom --reward sparse --seeds 0,1 --steps 100000 --tag it06_sin_direccion
```

**Predicción.** Las manzanas quedarán en torno a las de la it02 (entre 7 y 12), sin una
caída clara, y la composición de finales será parecida (cuerpo ~50 %, hambre ~50 %). Si la
dirección aportara de verdad, esperaría un aumento de las muertes por cuerpo, porque la
serpiente no sabría hacia dónde se mueve y le costaría evitarse a sí misma. (Escribid
vuestra propia predicción antes de lanzar.)

**Resultado.**

| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre | Cambia |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| it06_sin_direccion | REINFORCE | custom | sparse | 2 | 100.259 | 1,75 | [1,17, 2,33] | 1,75 | 1 % | 4 % | 95 % | baseline, código de la observación |

La base de comparación es la it02 (10 dimensiones, sparse, sin baseline); la fila marca
"baseline" solo porque `diario.py` compara con la it05. El único cambio real es quitar la
dirección one-hot (10 → 6 dimensiones, y se quitan también las casillas libres de la it03,
que ya se habían descartado).

Frente a la it02 (9,48 manzanas), la it06 cae a 1,75, y los ICs no se solapan
([6,82, 12,13] frente a [1,17, 2,33]). El hambre sube del 49 % al 95 % y el cuerpo baja del
50 % al 4 %. Con `--watch`, las seis partidas acaban en hambre (seed 0: [1, 4, 0]; seed 1:
[1, 3, 1]). Ambas semillas se comportan igual, lo que apunta a un efecto real y no a ruido.

**Decisión.** La hipótesis (la dirección es redundante con el peligro) queda refutada: el
rasgo aporta mucho y se mantiene. Hipótesis sobre por qué, sin comprobar: los 4 indicadores
de peligro marcan el cuello, pero si además hay una pared o parte del cuerpo al lado, el
agente no puede saber cuál de los dos unos es el cuello, y sin saber hacia dónde se mueve le
cuesta mantener un rumbo hacia la manzana, así que acaba en bucles hasta el hambre. Hay
una cautela: con 2 semillas, la it02 pudo ser una ejecución favorable (las it04 y it05, con
la misma observación, quedaron en 3,7–4,9), por lo que 9,48 puede sobrestimar el valor real
del diseño it02. La ablación indica una dirección clara, pero el tamaño del efecto hay
que confirmarlo con 5 semillas. Siguiente paso: volver a la observación de la it02 y atacar
la varianza con un hiperparámetro.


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

**Predicción.** (A completar antes de lanzar.) Mi apuesta: curvas más suaves y semillas más
parecidas entre sí, pero con menos actualizaciones el aprendizaje será más lento, así que
a 100k pasos las manzanas serán similares o algo menores que en la it02 (entre 4 y 9). Si
fuera mejor, sería porque el ruido era el principal problema.

**Resultado.**

| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre | Cambia |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| it07_lote32 | REINFORCE | custom | sparse | 2 | 100.588 | 1,84 | [0,37, 3,32] | 1,84 | 0 % | 4 % | 96 % | código de la observación, partidas por lote |

La base de comparación es la it02: la fila marca "código de la observación" porque
`diario.py` compara con la it06, y yo restauré la observación de 10 dimensiones. El único
cambio real respecto a la it02 es `--batch-episodes 32` (antes 8).

Frente a la it02 (9,48 manzanas), la it07 baja a 1,84 y el hambre sube del 49 % al 96 %.
Las dos semillas divergen: la seed 0 se queda en 0,35–0,65 manzanas durante todo el
entrenamiento y con `--watch` da vueltas sobre sí misma ([0, 0, 1], hambre ×3); la seed 1
despega a partir de los 50k (4,95 a los 75k y 4,35 al final) y ve [2, 6, 4]. El IC es muy
ancho ([0,37, 3,32]) y las curvas no son más estables: la mejora esperada en la
estabilidad no aparece.

**Decisión.** La hipótesis (un lote mayor reduce el ruido y estabiliza) no se confirma, pero
tampoco se puede descartar la idea de fondo, porque el cambio mezcla dos efectos: a igual
número de pasos, el lote de 32 hace unas 4 veces menos actualizaciones, y es
probable que lo que veo sea aprendizaje más lento y no más ruido. La seed 1 "despega" tarde,
lo que encaja con eso. Por tanto, se descarta lote 32 con este presupuesto. Esto sugiere
probar el sentido contrario (lote más pequeño, más actualizaciones) para comprobar si el
límite es la velocidad de aprendizaje. Además, la seed 0 repite un recorrido cerrado: la
observación no tiene memoria y en evaluación se usa `argmax`, de modo que un ciclo es un
punto fijo de la política y acaba en hambre. Esto encaja con que el hambre domine en todas
las iteraciones (84–100 % desde la it03).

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

**Predicción.** (Escribidla antes de lanzar.) Mi apuesta: las manzanas subirán antes (a los
25–50k pasos ya por encima de la it02) pero las curvas serán más ruidosas. A 100k pasos,
entre 5 y 10 manzanas, con el hambre todavía como final dominante. Si saliera peor que
la it02, indicaría que el ruido pesa más que la velocidad.

**Resultado.** …
**Decisión.** …