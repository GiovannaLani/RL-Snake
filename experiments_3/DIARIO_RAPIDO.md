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