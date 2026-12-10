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