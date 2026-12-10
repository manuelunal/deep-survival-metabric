# Extracción y preparación de características

Este documento describe cómo se pasa de las 34 columnas originales de METABRIC a los **42 predictores numéricos** que usan Cox, DeepSurv y DeepHit. Todo el proceso está implementado en [`scripts/preprocessing/main.py`](../../scripts/preprocessing/main.py) (sección 4 del notebook de Colab). El origen de los datos, la limpieza de registros y la estructura de los archivos de salida están en la [definición de los datos](../data/data_definition.md).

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

La selección es **por criterio de dominio y del EDA**, no por un algoritmo automático (por ejemplo, selección por *p*-valor o por importancia). Así los tres modelos comparan su capacidad sobre el mismo conjunto de entrada, y la penalización L2 de Cox y la regularización de las redes se encargan de las variables poco informativas.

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

## Reproducción

```bash
pip install pandas numpy scikit-learn
python scripts/data_acquisition/main.py
python scripts/preprocessing/main.py
```
