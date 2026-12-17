# Extracción y preparación de características

Este documento describe cómo se pasa de las 34 columnas originales de METABRIC a los **42 predictores numéricos** que usan Cox, DeepSurv y DeepHit. Todo el proceso está implementado en [`scripts/preprocessing/main.py`](../../scripts/preprocessing/main.py) (sección 4 del notebook de Colab). La verificación de la selección con técnicas basadas en datos está en [`scripts/preprocessing/feature_selection.py`](../../scripts/preprocessing/feature_selection.py). El origen de los datos, la limpieza de registros y la estructura de los archivos de salida están en la [definición de los datos](../data/data_definition.md).

El orden de los pasos es:

1. Construcción de la variable objetivo (`tiempo`, `evento`).
2. Selección de variables: se eliminan 14 columnas y se conservan 20 predictores.
3. Limpieza de categorías y codificación de binarias y ordinales (antes de la partición, porque son mapeos fijos que no aprenden nada de los datos).
4. Transformación `log1p` de las variables asimétricas (también fija).
5. Partición 70/15/15 estratificada por `evento` (semilla 42).
6. Imputación, codificación one-hot y escalado con un `ColumnTransformer` **ajustado solo con entrenamiento** y aplicado a validación y prueba.

## Variable objetivo

| Columna | Definición |
| --- | --- |
| `tiempo` | `Overall Survival (Months)`, meses desde el diagnóstico hasta la muerte o el último control |
| `evento` | 1 si `Overall Survival Status` es `Deceased` (muerte por cualquier causa), 0 si es `Living` (censura) |

Se eliminan los 528 registros sin objetivo y 1 registro con tiempo igual a 0. No se imputa el objetivo. Quedan **1.980 pacientes** con una tasa de eventos del 57,8 %.

Se usa la muerte por cualquier causa (y no solo por cáncer) porque es el desenlace con menos faltantes y es el desenlace habitual en los trabajos de referencia de supervivencia con deep learning sobre METABRIC.

## Selección de variables

La selección se hace **por criterio de dominio y del EDA**, y luego se **verifica con tres técnicas basadas en datos** (filtro univariado, Cox con penalización L1 e importancia por permutación), descritas en la sección [Verificación de la selección con técnicas basadas en datos](#verificación-de-la-selección-con-técnicas-basadas-en-datos). Los tres modelos usan el mismo conjunto de entrada, y la penalización L2 de Cox y la regularización de las redes se encargan de las variables poco informativas.

### Variables eliminadas (14)

| Variable | Motivo |
| --- | --- |
| `Patient ID` | Identificador, no aporta información |
| `Relapse Free Status`, `Relapse Free Status (Months)` | Fuga de información: la recaída ocurre después del diagnóstico y está muy asociada al desenlace |
| `Patient's Vital Status` | Fuga de información: es otra codificación del evento (vivo, murió por la enfermedad, murió por otra causa) |
| `Overall Survival (Months)`, `Overall Survival Status` | Se reemplazan por `tiempo` y `evento` |
| `Sex`, `Cancer Type` | Prácticamente constantes (todas las pacientes son mujeres con cáncer de mama) |
| `Cohort` | Variable administrativa (centro de origen), sin interpretación clínica |
| `Oncotree Code`, `Tumor Other Histologic Subtype` | Redundantes con `Cancer Type Detailed` (V de Cramér = 1,00) |
| `3-Gene classifier subtype` | Redundante con `ER Status` (V = 0,82) |
| `ER status measured by IHC` | Redundante con `ER Status` (V = 0,81) |
| `HER2 status measured by SNP6` | Redundante con `HER2 Status` (V = 0,70) y es una medición genómica, fuera del alcance |

Las V de Cramér provienen de la sección 3.4 del EDA ([`scripts/eda/main.py`](../../scripts/eda/main.py)).

### Variables conservadas (20)

| Grupo | Variables | Cantidad |
| --- | --- | --- |
| Continuas | `Age at Diagnosis`, `Tumor Size`, `Lymph nodes examined positive`, `Mutation Count`, `Nottingham prognostic index` | 5 |
| Ordinales | `Neoplasm Histologic Grade` (1-3), `Tumor Stage` (0-4), `Cellularity` (baja, moderada, alta) | 3 |
| Binarias | `Chemotherapy`, `Hormone Therapy`, `Radio Therapy`, `ER Status`, `PR Status`, `HER2 Status`, `Type of Breast Surgery`, `Inferred Menopausal State`, `Primary Tumor Laterality` | 9 |
| Nominales | `Cancer Type Detailed`, `Pam50 + Claudin-low subtype`, `Integrative Cluster` | 3 |

Se conservan variables correlacionadas entre sí, como `Nottingham prognostic index` con el grado, el tamaño tumoral y los ganglios (el índice se calcula a partir de ellos), y el subtipo PAM50 con `ER Status`. En Cox la penalización L2 estabiliza los coeficientes ante esa colinealidad. Las redes neuronales no se ven afectadas de la misma forma.

## Limpieza de categorías

- Se quitan espacios sobrantes y las cadenas vacías se tratan como faltantes.
- El subtipo PAM50 `NC` (no clasificado, 6 casos) se trata como faltante.
- Las categorías de `Cancer Type Detailed` con menos de 30 casos se agrupan en `Other` (44 casos), para evitar columnas one-hot casi vacías.
- `Integrative Cluster` se trata como texto nominal: valores como `4ER+` y `4ER-` no son números y el orden 1-10 no tiene sentido clínico.

## Transformación de variables asimétricas

Se aplica `log1p` (log(1 + x), que admite ceros) a las tres variables con mayor asimetría positiva:

| Variable | Motivo |
| --- | --- |
| `Tumor Size` | Cola larga de tumores grandes |
| `Lymph nodes examined positive` | Mayoría de ceros y unos pocos casos con decenas de ganglios |
| `Mutation Count` | Cola larga de tumores hipermutados |

No se eliminan los valores atípicos (por regla de 1,5 × IQR), porque son clínicamente plausibles y corresponden justamente a las pacientes de mayor riesgo. El script imprime el número de atípicos y la asimetría antes y después de la transformación.

## Imputación

Los parámetros de imputación (medianas y modas) se calculan **solo con el conjunto de entrenamiento** y se aplican igual a validación y prueba, para no filtrar información de los datos de evaluación.

| Grupo | Estrategia | Justificación |
| --- | --- | --- |
| Continuas | Mediana | Robusta ante las colas que quedan después de `log1p` |
| Ordinales | Mediana + indicador de faltante | La mediana mantiene un valor válido de la escala. `Tumor Stage` tiene cerca de un 29 % de faltantes en la tabla original, así que se agrega una columna 0/1 que marca si el valor fue imputado, por si el faltante en sí tiene relación con el pronóstico |
| Binarias | Moda | Mantiene la variable en 0/1 |
| Nominales | Moda | Asigna la categoría más frecuente antes del one-hot |

Se eligió imputación simple y no múltiple (por ejemplo MICE) porque es transparente, se ajusta solo con entrenamiento y se reproduce igual en Cox, DeepSurv y DeepHit. Los indicadores de faltante conservan la información que la imputación simple podría ocultar en las variables con más vacíos.

## Codificación

| Grupo | Codificación | Detalle |
| --- | --- | --- |
| Binarias | Mapeo fijo a 0/1 | `No`/`Yes`, `Negative`/`Positive`, `Breast Conserving`/`Mastectomy`, `Pre`/`Post`, `Left`/`Right`. Un `assert` detiene la ejecución si aparece un valor inesperado |
| `Cellularity` | Ordinal | `Low` = 0, `Moderate` = 1, `High` = 2 |
| Grado y estadio | Ordinal numérica | Se conservan los valores originales (1-3 y 0-4) |
| Nominales | One-hot (`OneHotEncoder(handle_unknown="ignore")`) | Una columna por categoría. Una categoría que no aparezca en entrenamiento se codifica con todas las columnas en 0 |

El one-hot genera una columna por cada categoría, sin eliminar una de referencia. Eso produce colinealidad perfecta dentro de cada grupo, que en un Cox sin penalizar impide la convergencia. Por eso la línea base de Cox se ajusta siempre con penalización L2 (ver [modelos base](baseline_models.md)).

## Escalado

Se usa `StandardScaler` (media 0 y desviación 1, calculadas en entrenamiento) en:

- Las 5 continuas (las tres asimétricas, después de `log1p`).
- Las 3 ordinales y sus 3 indicadores de faltante.

Las binarias y las one-hot se dejan en 0/1. El escalado es necesario para el entrenamiento por descenso de gradiente de DeepSurv y DeepHit, y hace que la penalización L2 de Cox trate de forma comparable a las variables continuas.

## Resultado: matriz de características

| Grupo | Columnas | Cantidad |
| --- | --- | --- |
| Continuas estandarizadas | `Age at Diagnosis`, `Tumor Size`, `Lymph nodes examined positive`, `Mutation Count`, `Nottingham prognostic index` | 5 |
| Ordinales estandarizadas | `Neoplasm Histologic Grade`, `Tumor Stage`, `Cellularity` | 3 |
| Indicadores de faltante | `missingindicator_Neoplasm Histologic Grade`, `missingindicator_Tumor Stage`, `missingindicator_Cellularity` | 3 |
| Binarias | Las 9 listadas arriba | 9 |
| One-hot `Cancer Type Detailed` | 4 tipos histológicos + `Other` | 5 |
| One-hot PAM50 | `Basal`, `Her2`, `LumA`, `LumB`, `Normal`, `claudin-low` | 6 |
| One-hot `Integrative Cluster` | `1`, `2`, `3`, `4ER+`, `4ER-`, `5` a `10` | 11 |
| **Total de predictores** | | **42** |

El script verifica que no queden faltantes ni infinitos y que los tres subconjuntos tengan las mismas columnas. Los archivos resultantes son `data/processed/metabric_{train,val,test}.csv` con 1.386, 297 y 297 pacientes.

Para DeepHit, en la fase de modelado el `tiempo` se discretiza en 20 intervalos por cuantiles de los tiempos de evento de entrenamiento (horizonte en el percentil 95, 231,5 meses) más una clase de cola. Los cortes se calculan solo con entrenamiento.

## Verificación de la selección con técnicas basadas en datos

La selección anterior se hizo por criterio de dominio y del EDA. Para comprobar que los 42 predictores son informativos y que no conviene reducirlos más, se aplicaron tres técnicas de selección basadas en los datos, implementadas en [`scripts/preprocessing/feature_selection.py`](../../scripts/preprocessing/feature_selection.py).

Todas se ajustan con el conjunto de **entrenamiento** y se evalúan en **validación**. El conjunto de prueba no interviene en ninguna decisión. Las columnas *one-hot* y los indicadores de faltante se agrupan con su variable original, de modo que cada técnica evalúa las **20 variables clínicas** y no columnas sueltas.

| Técnica | Tipo | Qué hace | Por qué se usa |
| --- | --- | --- | --- |
| Cox univariado por variable | Filtro | Ajusta un Cox con una sola variable y mide su C-index | Ordena las variables por su capacidad pronóstica individual |
| Cox con penalización L1 (lasso) | Embebida | Ajusta un Cox con los 42 predictores y una penalización que lleva a cero los coeficientes poco informativos | Selecciona teniendo en cuenta las demás variables, así que detecta redundancias que un filtro no ve |
| Importancia por permutación | Basada en el modelo | Permuta al azar cada variable en validación (30 repeticiones) y mide cuánto cae el C-index de un Cox con los 42 predictores | Mide cuánto depende el modelo de cada variable en datos que no vio durante el ajuste |

**Criterios de decisión:**

- **Cox L1:** entre las penalizaciones cuyo C-index de validación está a menos de 0,005 del mejor, se elige la mayor, es decir, el modelo más simple. Un coeficiente con valor absoluto menor que $10^{-3}$ se considera eliminado.
- **Permutación:** una variable es relevante si la caída media del C-index supera dos errores estándar y es de al menos 0,002.
- **Decisión final:** solo se reduciría la entrada si un subconjunto mejora el C-index de validación en más de 0,005 frente a los 42 predictores.

### Filtro univariado

| Ranking | Variable | C-index entrenamiento | C-index validación |
| ---: | --- | ---: | ---: |
| 1 | Nottingham prognostic index | 0,635 | 0,611 |
| 2 | Tumor Size | 0,611 | 0,623 |
| 3 | Lymph nodes examined positive | 0,595 | 0,621 |
| 4 | Tumor Stage | 0,592 | 0,585 |
| 5 | Integrative Cluster | 0,592 | 0,574 |
| 6 | Age at Diagnosis | 0,590 | 0,604 |
| 7 | Pam50 + Claudin-low subtype | 0,579 | 0,546 |
| 8 | Neoplasm Histologic Grade | 0,572 | 0,534 |
| 9 | Type of Breast Surgery | 0,562 | 0,548 |
| 10 | PR Status | 0,548 | 0,569 |
| 11 | ER Status | 0,542 | 0,539 |
| 12 | HER2 Status | 0,534 | 0,534 |
| 13 | Chemotherapy | 0,533 | 0,537 |
| 14 | Inferred Menopausal State | 0,523 | 0,540 |
| 15 | Radio Therapy | 0,517 | 0,518 |
| 16 | Primary Tumor Laterality | 0,516 | 0,514 |
| 17 | Cellularity | 0,511 | 0,483 |
| 18 | Mutation Count | 0,508 | 0,498 |
| 19 | Hormone Therapy | 0,504 | 0,507 |
| 20 | Cancer Type Detailed | 0,503 | 0,501 |

![Filtro univariado](figures/feature_selection/01_filtro_univariado.png)

Las variables de extensión tumoral (índice de Nottingham, tamaño, ganglios y estadio) y la edad son las de mayor capacidad pronóstica individual. El C-index de las binarias tiende a quedar cerca de 0,5 aunque estén asociadas con el desenlace, porque solo separan a las pacientes en dos grupos y muchos pares quedan empatados. Por eso este ranking se interpreta junto con las otras dos técnicas.

### Cox con penalización L1

| Penalización | Predictores activos | Variables activas | C-index entrenamiento | C-index validación |
| ---: | ---: | ---: | ---: | ---: |
| 0,001 | 36 | 18 | 0,698 | 0,697 |
| 0,002 | 36 | 18 | 0,698 | 0,697 |
| 0,005 | 29 | 16 | 0,697 | 0,697 |
| 0,01 | 28 | 16 | 0,695 | 0,698 |
| **0,02** | **24** | **16** | **0,688** | **0,697** |
| 0,05 | 11 | 10 | 0,672 | 0,690 |
| 0,1 | 5 | 5 | 0,652 | 0,675 |

![Cox L1: C-index de validación frente al número de predictores](figures/feature_selection/02_cox_l1.png)

Con la penalización elegida (0,02), el modelo conserva 24 de los 42 predictores sin perder C-index en validación, y elimina por completo cuatro variables: `Mutation Count`, `Chemotherapy`, `PR Status` y `Cancer Type Detailed`. Con penalizaciones mayores, el C-index cae de forma clara.

### Importancia por permutación

| Ranking | Variable | Caída del C-index (media ± DE) | ¿Relevante? |
| ---: | --- | ---: | --- |
| 1 | Age at Diagnosis | 0,104 ± 0,015 | Sí |
| 2 | Lymph nodes examined positive | 0,050 ± 0,012 | Sí |
| 3 | ER Status | 0,014 ± 0,006 | Sí |
| 4 | Integrative Cluster | 0,013 ± 0,005 | Sí |
| 5 | Tumor Size | 0,011 ± 0,004 | Sí |
| 6 | Inferred Menopausal State | 0,007 ± 0,004 | Sí |
| 7 | Pam50 + Claudin-low subtype | 0,007 ± 0,005 | Sí |
| 8 | Tumor Stage | 0,004 ± 0,003 | Sí |
| 9 | HER2 Status | 0,003 ± 0,002 | Sí |
| 10 | Neoplasm Histologic Grade | 0,003 ± 0,003 | Sí |
| 11 | Hormone Therapy | 0,003 ± 0,003 | Sí |
| 12 | Radio Therapy | 0,001 ± 0,003 | No |
| 13–20 | Cancer Type Detailed, Primary Tumor Laterality, Chemotherapy, Mutation Count, Nottingham prognostic index, Type of Breast Surgery, PR Status, Cellularity | Entre −0,001 y 0,000 (DE ≤ 0,002) | No |

![Importancia por permutación](figures/feature_selection/03_importancia_permutacion.png)

La edad y los ganglios positivos son, con diferencia, las variables de las que más depende el modelo. El índice de Nottingham es el mejor predictor individual, pero su importancia por permutación es nula: se construye a partir del tamaño, el grado y los ganglios, que ya están en el modelo, así que no aporta información adicional cuando están las demás.

### Comparación de subconjuntos y decisión

| Subconjunto | Predictores | C-index validación | Diferencia frente a los 42 |
| --- | ---: | ---: | ---: |
| Todos los predictores | 42 | 0,696 | — |
| Seleccionados por L1 | 24 | 0,695 | −0,001 |
| Variables relevantes por permutación | 28 | 0,699 | +0,003 |

El Cox L1 y la importancia por permutación coinciden en que `Mutation Count`, `Chemotherapy`, `PR Status` y `Cancer Type Detailed` aportan poco cuando se consideran junto con las demás variables. Sin embargo, ningún subconjunto mejora el C-index de validación en más de 0,005, el umbral definido: la mejor diferencia es de +0,003. **Se conservan los 42 predictores**, porque:

- una reducción no mejora el desempeño de forma apreciable
- la regularización de los modelos ya controla las variables poco informativas
- un mismo conjunto de entrada mantiene comparables a Cox, DeepSurv y DeepHit

## Reproducción

```bash
pip install pandas numpy scikit-learn lifelines matplotlib
python scripts/data_acquisition/main.py
python scripts/preprocessing/main.py
python scripts/preprocessing/feature_selection.py
```