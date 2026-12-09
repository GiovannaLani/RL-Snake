# Diario de iteraciones · REINFORCE en el Snake

Nombre:
Uso de asistentes de IA (para qué y en qué partes):

## Reglas

- Cada iteración cambia **una sola cosa** respecto a otra anterior: la observación, la recompensa, un hiperparámetro, el baseline…
- La ficha se rellena **antes de lanzar** hasta la predicción incluida. El resultado y la decisión se escriben después. Haced un commit al terminar cada iteración.
- Lanzad cada iteración con `--tag itNN_nombre`, para que tenga su propia carpeta en `logs/lab_3_3`.
- **Explorar barato**: 2 semillas y 100 000 pasos. **Confirmar caro**: solo las 2–3 configuraciones finales, con 5 semillas y 200 000 pasos.
- Una iteración que no mejora, bien analizada, vale lo mismo que una que mejora.

Iteraciones obligatorias (en el orden que queráis, salvo la primera):

1. REINFORCE con la observación original (punto de partida).
2. Al menos una observación propia.
3. Una ablación: quitar un rasgo de vuestra observación y medir cuánto aporta.
4. Con y sin baseline (confirmado con 5 semillas).
5. Comparación con A2C y PPO con vuestro diseño final (5 semillas).

## Tabla resumen

Generadla con `python experiments_3/diario.py logs/lab_3_3` y pegadla aquí al final.

---

## Iteración 1 · `it01_original`

**Hipótesis.** ¿Qué creéis que limita al agente ahora mismo y por qué? Apoyaos en lo que habéis visto: causas de fin de partida, `--watch` o `--gif`.

**Cambio.** Una sola cosa. Comando exacto:

```
python experiments_3/lab_3_3_reinforce.py --obs original --reward sparse --seeds 0,1 --steps 100000 --tag it01_original
```

**Predicción** (antes de lanzar). ¿Cuántas manzanas esperáis, más o menos? ¿Cambiará cómo acaban las partidas (pared, cuerpo, hambre)? ¿Por qué?

La observación original son 35 valores normalizados: la posición de la cabeza
(x, y), la distancia a la manzana (Δx, Δy), la longitud de la serpiente y las últimas 30
acciones. No incluye si el siguiente paso es mortal, y la información útil (la manzana) va
mezclada con 30 valores de acciones pasadas. Por eso no esperamos que el agente aprenda a evitar
la pared ni a ir a por la manzana. Estimamos unas 0–1 manzanas por partida, con la mayoría de partidas acabando en pared.

**Resultado.** La fila de `diario.py` y lo que se ve al mirar jugar al agente.
| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre | Cambia respecto a la anterior |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| it01_original | REINFORCE | original | sparse | 2 | 100.028 | 0,09 | [0,07, 0,12] | 0,09 | 100 % | 0 % | 0 % | punto de partida |

- Semilla 0: 0, 0, 0 manzanas; las tres acaban en pared.
- Semilla 1: 0, 1, 0 manzanas; las tres acaban en pared.

En ambas semillas la serpiente avanza bastante recta, sin un rumbo claro hacia la manzana, y choca
con la pared al cabo de unos pasos. La única manzana de la semilla 1 parece casual.

**Decisión.** ¿Se queda o se descarta? ¿Qué probáis después y por qué?

El agente no aprende con esta observación. Se queda como punto de partida. Siguiente: observación propia, con el peligro de cada dirección y la manzana relativa.

---

## Iteración 2 · `it02_custom`

**Hipótesis.**

Con la observación original el cuello de botella era la información: no dice si el
siguiente paso es mortal y mezcla la manzana con 30 acciones pasadas. Si la observación incluye
directamente el peligro inmediato y la posición relativa de la manzana, la red recibirá menos
ruido y podrá aprender a no chocar, que es la causa de fin del 100 % de las partidas en it01.

**Cambio.**

Una sola variable: `--obs original` → `--obs custom`. Misma recompensa (sparse) y mismos
hiperparámetros. Observación propia de 9 valores (rasgos calculados, declarados):
- [0:4] dirección actual en one-hot (0 izquierda, 1 derecha, 2 abajo, 3 arriba).
- [4:6] Δx y Δy de la manzana respecto a la cabeza, divididos entre (tablero − 1).
- [6:9] peligro (1 = mortal) en el siguiente paso si sigue recto, gira a un lado o gira al otro.
  Tiene en cuenta paredes y cuerpo, y que la cola libera su casilla si no se come.
No contiene acciones recomendadas ni búsquedas.

```
python experiments_3/lab_3_3_reinforce.py --obs custom --reward sparse --seeds 0,1 --steps 100000 --tag it02_custom
```

**Predicción.**

Esperamos que las muertes por pared bajen mucho respecto al 100 % de it01, porque el
agente ve el peligro del siguiente paso. Estimamos entre 0,3 y 1 manzana por partida (it01: 0,09): una
mejora pequeña, porque la recompensa sigue siendo escasa y REINFORCE sin baseline es
ruidoso. Espero también que aparezca una causa de fin nueva, el hambre: si aprende a no chocar pero
no a llegar a la manzana, dará vueltas hasta agotar el tiempo.

**Resultado.**
| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre | Cambia respecto a la anterior |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| it02_custom | REINFORCE | custom | sparse | 2 | 100.309 | 0,44 | [0,43, 0,45] | 0,44 | 38 % | 4 % | 58 % | obs |

- Semilla 0: 0, 0, 1 manzanas; fin: pared, hambre, hambre.
- Semilla 1: 0, 0, 0 manzanas; las tres acaban en hambre.

La serpiente se mueve en una escalera diagonal repetida hasta agotar el tiempo, en vez de ir hacia
la manzana. La semilla 0 empieza a mejorar tarde (0 manzanas hasta 50k pasos, 0,6–0,7 después) y la
semilla 1 se estanca en 0,45 desde los 50k.

**Decisión.**

Se queda: la observación propia reduce las muertes por pared y sube
las manzanas de 0,09 a 0,44. El cuello de botella se ha movido de la pared al hambre: el
agente ha aprendido a sobrevivir, pero no a comer. Siguiente: revisar la codificación del peligro.

---

## Iteración 3 · `it03_custom_no_danger`

**Hipótesis.**
En la iteración anterior observamos que incluir el peligro inmediato en la observación redujo las muertes por pared del 100 % al 38 % y aumentó las manzanas por partida de 0,09 a 0,44.

En esta iteración queremos comprobar cuánto aporta realmente esa información. Nuestra hipótesis es que, al eliminar los tres valores de danger, el agente tendrá más dificultades para evitar obstáculos, aumentarán las muertes por pared y disminuirá el número de manzanas conseguidas.

**Cambio.**
Una sola variable: eliminamos los tres valores de peligro (danger) de la observación custom.

- Antes: 9 valores (4 de dirección, 2 de posición relativa de la manzana y 3 de peligro).
- Ahora: 6 valores (4 de dirección y 2 de posición relativa de la manzana).
Mantenemos el mismo algoritmo (REINFORCE), recompensa (sparse), semillas (0,1) y pasos (100.000).

```
python experiments_3/lab_3_3_reinforce.py --obs custom --reward sparse --seeds 0,1 --steps 100000 --tag it03_custom_no_danger
```

**Predicción.**
Esperamos que disminuyan las manzanas por partida respecto a las 0,44 de la iteración anterior. También esperamos que aumenten las muertes por pared y cuerpo, ya que el agente deja de recibir información sobre los movimientos que pueden provocar una colisión.

**Resultado.**
| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre | Cambia respecto a la anterior |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| it03_custom_no_danger | REINFORCE | custom | sparse | 2 | 100.068 | 0,03 | [0,00, 0,05] | 0,03 | 50 % | 0 % | 50 % | código de la observación |

Al visualizar el comportamiento del agente con --watch, observamos diferencias entre las dos semillas:

- Semilla 0: la serpiente avanza repetidamente en diagonal hasta terminar chocando contra una pared. No parece aprender a corregir su trayectoria ni a evitar los límites del tablero.
- Semilla 1: la serpiente permanece en la zona central del tablero dando vueltas en círculos, recorriendo repetidamente los cuadrados interiores. Aunque consigue mantenerse alejada de las paredes durante más tiempo, no consigue dirigirse eficazmente hacia la manzana y termina muriendo por hambre.

Los resultados de evaluación muestran que la semilla 0 termina sus tres partidas por pared, mientras que la semilla 1 termina sus tres partidas por hambre.

**Decisión.**
La ablación demuestra que eliminar la información de peligro empeora considerablemente el rendimiento. Las manzanas por partida bajan de 0,44 a 0,03, lo que supone una reducción aproximada del 93 %.

Además, observamos que el agente pierde la capacidad de evitar correctamente las paredes o de encontrar una trayectoria útil hacia la manzana. En una semilla se desplaza en diagonal hasta chocar y en la otra repite movimientos circulares en el centro del tablero hasta agotar el tiempo.

Por tanto, concluimos que los tres valores de danger aportan información importante para el aprendizaje y ayudan al agente a evitar movimientos peligrosos. Decidimos mantenerlos en nuestra observación final.

La siguiente iteración será estudiar el efecto de utilizar REINFORCE con y sin baseline, manteniendo el diseño de observación elegido.

---

## Iteración 4 · `it04_baseline`

**Hipótesis.**
En las iteraciones anteriores hemos utilizado REINFORCE sin baseline. Este algoritmo puede presentar bastante variabilidad en sus actualizaciones, porque utiliza los retornos completos de los episodios para calcular cuánto deben reforzarse las acciones.

Nuestra hipótesis es que añadir un baseline permitirá reducir esa variabilidad y conseguir un aprendizaje más estable. La red de valor estimará lo bueno que es cada estado y permitirá calcular una ventaja, comparando el retorno obtenido con el valor estimado.

Esperamos que el agente consiga un aprendizaje más estable y que las diferencias entre semillas sean menores, aunque no necesariamente que consiga más manzanas.

**Cambio.**
Una sola variable: activamos el baseline mediante el argumento --baseline.

Se incorpora una segunda red neuronal (ValueNet) que estima el valor de cada estado. La política se actualiza utilizando la ventaja:

Aₜ = Gₜ − V(Sₜ)

Mantenemos el mismo diseño de observación de la iteración 2 (custom con danger), la misma recompensa (sparse), el mismo algoritmo (REINFORCE), las mismas semillas y los mismos hiperparámetros.

```
python experiments_3/lab_3_3_reinforce.py --obs custom --baseline --reward sparse --seeds 0,1 --steps 100000 --tag it04_baseline
```

**Predicción.**
Esperamos que el baseline ayude a estabilizar el aprendizaje y reduzca las diferencias entre las semillas. También esperamos mantener o mejorar las 0,44 manzanas por partida obtenidas en la iteración 2.

Sin embargo, no podemos asegurar que el rendimiento aumente, ya que el baseline también necesita aprender a estimar correctamente los valores de los estados y puede introducir errores durante el entrenamiento.

**Resultado.**
| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre | Cambia respecto a la anterior |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| it04_baseline | REINFORCE + baseline | custom | sparse | 2 | 100.273 | 0,22 | [0,12, 0,33] | 0,22 | 7 % | 2 % | 91 % | baseline, código de la observación |

Al visualizar las dos semillas mediante --watch, observamos prácticamente el mismo comportamiento en ambas:
- Semilla 0: la serpiente se mueve unas pocas casillas y después empieza a dar vueltas sobre sí misma repetidamente.
- Semilla 1: presenta un comportamiento muy parecido. Se desplaza inicialmente, pero termina realizando movimientos circulares repetitivos.

En las tres partidas de evaluación de cada semilla, el agente consigue 0 manzanas y todas terminan por hambre.

Aunque durante el entrenamiento se observa cierta mejora, especialmente en la semilla 1, el comportamiento final no demuestra que haya aprendido a buscar las manzanas.

**Decisión.**
El baseline consigue reducir considerablemente las muertes por pared, pasando del 38 % al 7 %, y las muertes por cuerpo del 4 % al 2 %. Sin embargo, las muertes por hambre aumentan del 58 % al 91 %.

Además, el número medio de manzanas por partida disminuye de 0,44 a 0,22. Esto indica que evitar las colisiones no es suficiente para conseguir que el agente aprenda a buscar comida.

Las visualizaciones confirman este problema: ambas semillas terminan repitiendo movimientos circulares sin dirigirse hacia la manzana.

Por tanto, en esta exploración de dos semillas, el baseline no mejora el rendimiento general, aunque sí parece ayudar a evitar las colisiones. No podemos concluir todavía que sea peor, porque necesitamos confirmarlo con cinco semillas.

Decidimos mantener la observación custom con danger y realizar la comparación definitiva entre REINFORCE con y sin baseline utilizando cinco semillas y 200.000 pasos.

---

---

## Iteración 5 · `it05_danger_abs`

**Hipótesis.**
En la it02 el peligro iba en ejes relativos a la cabeza (recto / un lado / otro lado), pero las
acciones y `apple_dx/dy` son absolutas (0 izquierda, 1 derecha, 2 abajo, 3 arriba). La red tiene que
combinar el one-hot de dirección con el peligro para saber qué acción es segura, y eso es difícil
para una red pequeña. Creemos que esa desalineación explica la escalera diagonal y que el 91 % de
las partidas de la it04 acaben por hambre. Si el peligro se da directamente por acción, la red
podrá asociar cada salida con su peligro sin pasar por la dirección actual.

**Cambio.**
Una sola variable: la codificación del peligro. Pasa de 3 valores relativos a 4 valores absolutos,
uno por acción (obs de 9 a 10 valores). Es un rasgo calculado que describe el estado y no recomienda
ninguna acción. Sigue teniendo en cuenta paredes, cuerpo y que la cola libera su casilla si no se
come. Se mantienen el baseline, la recompensa (sparse), las semillas y los hiperparámetros de la it04.
La referencia válida es la **it04**, que también usa baseline.

```
python experiments_3/lab_3_3_reinforce.py --obs custom --baseline --reward sparse --seeds 0,1 --steps 100000 --tag it05_danger_abs
```

**Predicción** (escrita antes de lanzar).
Esperamos que el hambre baje y que las manzanas suban respecto a las 0,44 de la it02. Como la it05
usa baseline, la comparación correcta es con la it04, así que en el resultado se compara contra
ella (0,22 manzanas, 91 % hambre). Esperamos pocas muertes por pared.

**Resultado.**
| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre | Cambia respecto a la anterior |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| it05_danger_abs | REINFORCE + baseline | custom | sparse | 2 | 100.156 | 3,69 | [0,98, 6,40] | 3,69 | 2 % | 13 % | 84 % | código de la observación |

- Semilla 0: 0,05 → 1,00 → 0,55 → 12,30 → 6,35 manzanas en las evaluaciones. Con `--watch`: 4, 7, 11
  manzanas; fin: cuerpo, hambre, hambre.
- Semilla 1: 0,00 → 0,45 → 0,25 → 0,45 → 2,25. Con `--watch`: 5, 11, 4 manzanas; las tres acaban en hambre.

Con respecto a la it04, las manzanas pasan de 0,22 a 3,69. Las muertes por pared bajan al 2 % y las
de cuerpo suben del 2 % al 13 %. Antes ni siquiera llegaba a comer; ahora come entre 4 y 11 manzanas.
El resultado es muy ruidoso: el IC es muy ancho y las dos semillas no se parecen. La semilla 0
alcanza 12,3 y luego baja a 6,35, así que la política es inestable. La semilla 1 no despega hasta
el final.

**Decisión.**
Se queda. Alinear el peligro con las acciones mejora mucho el resultado respecto a la it04 (una
sola variable cambia: el código de la observación). Con 2 semillas y 100k pasos no se puede dar una
cifra definitiva; esa saldrá de la confirmación con 5 semillas. No separamos cuánto del salto se
debe al peligro absoluto y cuánto a su interacción con el baseline, porque no se probó sin baseline.

El cuello de botella ha cambiado: ya come, pero 5 de 6 partidas acaban por hambre, probablemente
porque da vueltas cuando la serpiente ya es larga. Siguiente: recompensa con shaping por distancia
para romper esos bucles.

---

## Iteración X · `it0X_...`

**Hipótesis.**


**Cambio.**


```
python experiments_3/lab_3_3_reinforce.py --obs custom --reward sparse --seeds 0,1 --steps 100000 --tag it02_custom
```

**Predicción.**

**Resultado.**
| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre | Cambia respecto a la anterior |
|---|---|---|---|---|---|---|---|---|---|---|---|---|


**Decisión.**

---
