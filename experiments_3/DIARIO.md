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

(Copiad la ficha para cada iteración nueva.)
