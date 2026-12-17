# Reporte de Datos

Este documento resume los resultados del análisis exploratorio del conjunto de datos METABRIC. El código que los genera está en [`scripts/eda/main.py`](../../scripts/eda/main.py) y las figuras se guardan en [`figures/eda/`](figures/eda/). La definición de cada variable está en el [diccionario de datos](data_dictionary.md).

## Resumen general de los datos

| Característica | Valor |
| --- | --- |
| Fuente | Kaggle: `gunesevitan/breast-cancer-metabric` (origen: cBioPortal, `brca_metabric`) |
| Formato | CSV tabular (~607 KB en disco; 3,28 MB en memoria) |
| Observaciones | 2.509 pacientes con cáncer de mama primario (una fila por paciente) |
| Variables | 34: 10 numéricas (`float64`) y 24 de texto (`object`) |
| Variable objetivo | Tiempo hasta el evento: `Overall Survival (Months)` + `Overall Survival Status` |
| Pacientes con objetivo disponible | 1.981 (78,96 %) |
| Celdas faltantes | 10.929 de 85.306 (12,81 %) |

Las variables se agrupan así:

| Grupo | Variables |
| --- | --- |
| Identificación y administrativas | `Patient ID`, `Cohort`, `Oncotree Code` |
| Demográficas | `Age at Diagnosis`, `Sex`, `Inferred Menopausal State` |
| Características del tumor | `Tumor Size`, `Tumor Stage`, `Neoplasm Histologic Grade`, `Lymph nodes examined positive`, `Nottingham prognostic index`, `Cellularity`, `Primary Tumor Laterality`, `Cancer Type`, `Cancer Type Detailed`, `Tumor Other Histologic Subtype` |
| Receptores y clasificaciones moleculares | `ER Status`, `ER status measured by IHC`, `PR Status`, `HER2 Status`, `HER2 status measured by SNP6`, `Pam50 + Claudin-low subtype`, `Integrative Cluster`, `3-Gene classifier subtype`, `Mutation Count` |
| Tratamientos | `Type of Breast Surgery`, `Chemotherapy`, `Hormone Therapy`, `Radio Therapy` |
| Seguimiento y desenlace | `Overall Survival (Months)`, `Overall Survival Status`, `Relapse Free Status (Months)`, `Relapse Free Status`, `Patient's Vital Status` |

## Resumen de calidad de los datos

### Duplicados

No hay filas duplicadas ni identificadores (`Patient ID`) repetidos: cada registro corresponde a una paciente distinta.

### Valores faltantes

29 de las 34 variables tienen valores faltantes. Solo `Patient ID`, `Cancer Type`, `Cancer Type Detailed`, `Oncotree Code` y `Sex` están completas.

| Variable | Faltantes | % |
| --- | --- | --- |
| 3-Gene classifier subtype | 745 | 29,69 |
| Tumor Stage | 721 | 28,74 |
| Primary Tumor Laterality | 639 | 25,47 |
| Cellularity | 592 | 23,60 |
| Type of Breast Surgery | 554 | 22,08 |
| Chemotherapy, Hormone Therapy, Radio Therapy, PR Status, HER2 Status, HER2 status measured by SNP6, Pam50 + Claudin-low subtype, Integrative Cluster, Inferred Menopausal State, Patient's Vital Status | 529 c/u | 21,08 |
| Overall Survival (Months), Overall Survival Status | 528 c/u | 21,04 |
| Lymph nodes examined positive | 266 | 10,60 |
| Nottingham prognostic index | 222 | 8,85 |
| Mutation Count | 152 | 6,06 |
| Tumor Size | 149 | 5,94 |
| Tumor Other Histologic Subtype | 135 | 5,38 |
| Neoplasm Histologic Grade, Relapse Free Status (Months) | 121 c/u | 4,82 |
| ER status measured by IHC | 83 | 3,31 |
| ER Status | 40 | 1,59 |
| Relapse Free Status | 21 | 0,84 |
| Age at Diagnosis, Cohort | 11 c/u | 0,44 |

![Porcentaje de valores faltantes por variable](figures/eda/01_faltantes.png)

**Patrón de los faltantes:** los faltantes no se distribuyen al azar. Hay un bloque de ~529 pacientes que no tiene el objetivo de supervivencia ni la información de tratamientos, receptores y subtipo molecular. Al eliminar los 528 registros sin objetivo, esas variables quedan prácticamente completas: en el conjunto de entrenamiento, la única variable con faltantes relevantes es `Tumor Stage` (25,47 %), y las demás tienen menos del 6,5 %.

### Errores e inconsistencias

| Hallazgo | Detalle |
| --- | --- |
| Error de digitación | `ER status measured by IHC` registra el valor positivo como `Positve` |
| Categoría no informativa | 6 pacientes con subtipo PAM50 `NC` (no clasificado) |
| Categorías raras | En `Cancer Type Detailed`: mucinoso mixto (23), `Breast` (17), angiosarcoma (2) y metaplásico (2) |
| Tiempo de seguimiento nulo | 1 paciente censurada con 0 meses de seguimiento |
| Variables casi constantes | `Sex` (todas `Female`) y `Cancer Type` (1.978 `Breast Cancer` frente a 2 `Breast Sarcoma` en la población de estudio) |

### Valores extremos

Los rangos de todas las variables numéricas son clínicamente plausibles: no hay edades, tamaños ni conteos negativos o imposibles. Tres variables tienen una cola derecha marcada (atípicos según el criterio de 1,5 × RIC):

| Variable | Atípicos | Asimetría original | Asimetría tras `log1p` |
| --- | --- | --- | --- |
| Tumor Size | 151 | 3,22 | -0,48 |
| Lymph nodes examined positive | 210 | 3,84 | 1,18 |
| Mutation Count | 62 | 5,19 | 0,00 |

### Acciones tomadas

| Problema | Acción |
| --- | --- |
| 528 registros sin objetivo | Se eliminan. El objetivo no se imputa, porque inventar un tiempo o un desenlace introduciría información falsa |
| Registro con tiempo = 0 | Se elimina, porque no aporta información a la verosimilitud |
| PAM50 `NC` | Se trata como faltante y se imputa |
| Categorías raras de `Cancer Type Detailed` | Se agrupan en `Other` (44 casos) |
| Faltantes en predictores | Imputación con la mediana (numéricas) o la moda (categóricas), más un indicador de faltante en las ordinales, ajustada solo con entrenamiento |
| Asimetría y atípicos | Transformación `log1p`. No se eliminan registros: los valores extremos corresponden a las pacientes de mayor riesgo |
| Variables constantes, redundantes o con fuga de información | Se excluyen 14 columnas (ver [definición de los datos](data_definition.md)) |

Tras la limpieza, la población de estudio queda en **1.980 pacientes y 20 predictores**.

## Variable objetivo

El objetivo es de **tiempo hasta el evento** y tiene dos componentes:

- `tiempo`: meses desde el diagnóstico hasta la muerte o el último seguimiento (`Overall Survival (Months)`).
- `evento`: 1 si la paciente falleció por cualquier causa (`Deceased`) y 0 si la observación está censurada (`Living`).

Una paciente censurada no "sobrevivió para siempre": solo se sabe que estaba viva en su último control. Por eso no sirve una regresión sobre el tiempo, que trataría las censuras como muertes, ni una clasificación sobre el estado, que ignoraría cuándo ocurrió el evento.

| Estado | Pacientes | % | Media (meses) | Desv. est. | Mín. | Q1 | Mediana | Q3 | Máx. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Fallecida (evento) | 1.144 | 57,7 | 100,4 | 69,6 | 0,1 | 42,8 | 86,1 | 145,8 | 355,2 |
| Censurada | 837 | 42,3 | 159,1 | 71,4 | 0,0 | 107,9 | 157,7 | 213,9 | 337,0 |

- **Mediana de supervivencia (Kaplan-Meier):** 156,3 meses (unos 13 años).
- **Causa de muerte:** de las pacientes fallecidas con causa registrada, 646 murieron por la enfermedad y 497 por otras causas. Como el evento es la muerte por cualquier causa, el análisis de riesgos competitivos queda fuera del alcance.
- **Balance:** con 57,7 % de eventos no hay un desbalance severo, pero el 42,3 % de censura confirma la necesidad de métodos de supervivencia.

![Tiempo de seguimiento por estado y curva de Kaplan-Meier](figures/eda/02_objetivo_kaplan_meier.png)

Las pacientes censuradas tienen seguimientos más largos que las fallecidas, lo que es esperable: quienes siguen vivas acumulan tiempo de observación. El final de la curva, más allá de los 250 meses, es poco confiable porque quedan pocas pacientes en riesgo y cada evento produce caídas abruptas.

## Variables individuales

### Variables numéricas

Estadísticas de las 1.981 pacientes con objetivo disponible:

| Variable | n | Media | Desv. est. | Mín. | Q1 | Mediana | Q3 | Máx. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Age at Diagnosis (años) | 1.981 | 61,09 | 12,95 | 21,93 | 51,42 | 61,81 | 70,60 | 96,29 |
| Tumor Size (mm) | 1.955 | 26,28 | 15,38 | 1,00 | 17,00 | 23,00 | 30,00 | 182,00 |
| Lymph nodes examined positive | 1.905 | 2,00 | 4,08 | 0,00 | 0,00 | 0,00 | 2,00 | 45,00 |
| Mutation Count | 1.860 | 5,70 | 4,06 | 1,00 | 3,00 | 5,00 | 7,00 | 80,00 |
| Nottingham prognostic index | 1.980 | 4,01 | 1,16 | 1,00 | 3,04 | 4,04 | 5,04 | 6,36 |
| Neoplasm Histologic Grade | 1.893 | 2,41 | 0,65 | 1,00 | 2,00 | 3,00 | 3,00 | 3,00 |
| Tumor Stage | 1.466 | 1,74 | 0,64 | 0,00 | 1,00 | 2,00 | 2,00 | 4,00 |

![Distribución de las variables numéricas](figures/eda/03_numericas.png)

| Variable | Comportamiento | Transformación |
| --- | --- | --- |
| Edad al diagnóstico | Aproximadamente simétrica | Estandarización |
| Tamaño del tumor | Asimetría a la derecha; mediana de 23 mm y máximo de 182 mm | `log1p` + estandarización |
| Ganglios positivos | Inflada en cero: más de la mitad de las pacientes no tiene ganglios comprometidos | `log1p` + estandarización |
| Conteo de mutaciones | Asimétrica, con valores extremos de hasta 80 | `log1p` + estandarización |
| Índice de Nottingham | Valores agrupados cerca de los enteros entre 1 y 6, porque se construye a partir del tamaño, el grado y los ganglios | Estandarización |
| Grado histológico y estadio | Ordinales; predominan el grado 3 y los estadios 1 y 2 | Imputación con la mediana + indicador de faltante + estandarización |

### Variables binarias

Proporción de pacientes en la categoría indicada (población de estudio, n ≈ 1.980):

| Variable | Categoría | % |
| --- | --- | --- |
| ER Status | Positive | 76 |
| PR Status | Positive | 53 |
| HER2 Status | Positive | 12 |
| Chemotherapy | Yes | 21 |
| Hormone Therapy | Yes | 61 |
| Radio Therapy | Yes | 59 |
| Type of Breast Surgery | Mastectomy | 60 |
| Inferred Menopausal State | Post | 79 |
| Primary Tumor Laterality | Right | 48 |

La cohorte es mayoritariamente posmenopáusica y con receptores hormonales positivos, lo que es coherente con la mayor proporción de hormonoterapia (61 %) que de quimioterapia (21 %).

### Variables nominales

| Cancer Type Detailed (tras agrupar) | Pacientes | % |
| --- | --- | --- |
| Breast Invasive Ductal Carcinoma | 1.537 | 77,6 |
| Breast Mixed Ductal and Lobular Carcinoma | 211 | 10,7 |
| Breast Invasive Lobular Carcinoma | 146 | 7,4 |
| Other | 44 | 2,2 |
| Invasive Breast Carcinoma | 42 | 2,1 |

El subtipo PAM50 tiene 6 categorías válidas (LumA, LumB, Her2, Basal, Normal y claudin-low) más `NC`, e `Integrative Cluster` tiene 11 (1 a 10, con el 4 dividido en 4ER+ y 4ER-). Todas las nominales se codifican con *one-hot*.

![Distribución de las variables categóricas](figures/eda/04_categoricas.png)

## Ranking de variables

En supervivencia, la importancia de una variable se mide por su capacidad de separar las curvas de supervivencia. Para las variables categóricas y ordinales se aplicó la prueba **log-rank**:

| Ranking | Variable | p-valor log-rank | Lectura |
| --- | --- | --- | --- |
| 1 | Pam50 + Claudin-low subtype | 2,86 × 10⁻¹⁰ | Mayor capacidad de discriminación |
| 2 | Neoplasm Histologic Grade | 1,85 × 10⁻⁶ | Gradiente ordenado: a mayor grado, peor supervivencia |
| 3 | Hormone Therapy | 1,43 × 10⁻⁴ | Asociación significativa (no causal) |
| 4 | Chemotherapy | 1,79 × 10⁻³ | Asociación significativa (no causal) |
| 5 | Radio Therapy | 6,54 × 10⁻³ | Asociación significativa (no causal) |
| 6 | ER Status | 3,51 × 10⁻² | Significancia menor por el cruce de las curvas |

Todas las variables evaluadas son significativas (p < 0,05) y se incorporan al modelo. Las asociaciones con los tratamientos no deben leerse como efectos causales, porque la asignación de cada tratamiento depende del perfil clínico de la paciente. La contribución de las variables numéricas se evaluará en la fase de modelado.

## Relación entre variables explicativas y variable objetivo

### Supervivencia por subgrupos

![Curvas de Kaplan-Meier por subtipo PAM50, estado ER y grado histológico](figures/eda/05_kaplan_meier_subgrupos.png)

- **Subtipo PAM50:** los subtipos Basal y Her2 muestran la caída más pronunciada en los primeros años, mientras que LumA mantiene la mejor supervivencia durante la mayor parte del seguimiento, como reporta la literatura clínica.
- **Grado histológico:** el grado 1 tiene la mejor supervivencia y el grado 3 la peor, con diferencias marcadas en los primeros 150 meses.
- **Estado ER:** las pacientes ER negativas tienen peor supervivencia en los primeros años, pero las curvas **se cruzan alrededor de los 175 meses**. Los tumores ER negativos son más agresivos a corto plazo, mientras que los ER positivos tienden a recaer tarde. Este cruce sugiere que el efecto del estado ER podría cambiar con el tiempo. Sin embargo, la prueba de residuos de Schoenfeld del modelo de Cox no lo confirma para ER (p = 0,135; ver la [línea base](../modeling/baseline_models.md)), así que se toma como un indicio y no como evidencia de que se viole el supuesto de riesgos proporcionales. La prueba sí detecta violaciones en otras cuatro variables (hormonoterapia, edad, estadio tumoral e indicador de faltante de celularidad), lo que justifica incluir DeepHit, que no asume ese supuesto.

### Relación entre variables numéricas

![Correlación de Spearman entre variables numéricas](figures/eda/06_correlacion_spearman.png)

Se usó la correlación de Spearman por la asimetría de varias variables y el carácter ordinal del grado y el estadio:

- **Bloque de extensión tumoral:** el índice de Nottingham se correlaciona con los ganglios positivos (ρ = 0,73), el grado (ρ = 0,68), el estadio (ρ = 0,66) y el tamaño (ρ = 0,51). El estadio se correlaciona con los ganglios (ρ = 0,66) y el tamaño (ρ = 0,60). Estas relaciones responden a la forma en que se construyen el índice y el estadio.
- **El grado aporta información distinta:** apenas se relaciona con el tamaño (ρ = 0,18) y los ganglios (ρ = 0,16).
- **Variables independientes:** la edad y el conteo de mutaciones son prácticamente independientes del resto (|ρ| ≤ 0,12).

Ninguna correlación supera 0,8, así que se conservan todas las numéricas. La colinealidad moderada se controla con regularización L2 en el modelo de Cox.

### Relación entre variables categóricas

| Par de variables | V de Cramér | Decisión |
| --- | --- | --- |
| Cancer Type Detailed – Oncotree Code | 1,00 | Se elimina `Oncotree Code` |
| Cancer Type Detailed – Tumor Other Histologic Subtype | 1,00 | Se elimina `Tumor Other Histologic Subtype` |
| 3-Gene classifier subtype – ER Status | 0,82 | Se elimina `3-Gene classifier subtype` |
| ER Status – ER status measured by IHC | 0,81 | Se elimina `ER status measured by IHC` |
| Pam50 + Claudin-low subtype – ER Status | 0,76 | Se conservan ambas |
| HER2 Status – HER2 status measured by SNP6 | 0,70 | Se elimina `HER2 status measured by SNP6` |

El PAM50 y el estado ER se conservan pese a su asociación alta, porque el PAM50 es la variable más discriminante y el estado ER tiene un efecto no proporcional en el tiempo que conviene que el modelo capture por separado.

## Conclusiones clave

1. **Población de estudio:** de 2.509 pacientes, 1.980 tienen información de supervivencia válida. Los faltantes se concentran en un bloque de ~529 pacientes sin seguimiento, de modo que al excluirlas el conjunto queda casi completo, salvo `Tumor Stage` (~26 %).
2. **Objetivo con censura importante:** 57,7 % de eventos y 42,3 % de censura, con una mediana de supervivencia de 156,3 meses. Esto exige métodos de análisis de supervivencia.
3. **Predictores con valor pronóstico:** el subtipo PAM50, el grado histológico y los tratamientos separan significativamente las curvas de supervivencia.
4. **Posibles riesgos no proporcionales:** el cruce de las curvas según el estado ER sugiere un efecto que cambia en el tiempo, aunque la prueba de Schoenfeld no lo confirma para esa variable (p = 0,135). Sí lo confirma en cuatro variables (hormonoterapia, edad, estadio tumoral e indicador de faltante de celularidad), lo que motiva la comparación con DeepHit.
5. **Redundancia explicable:** se eliminan 5 variables redundantes y 3 con fuga de información. La colinealidad moderada que permanece entre las variables tumorales tiene sentido clínico y se maneja con regularización.
6. **Datos listos para el modelado:** tras la limpieza, la imputación, la codificación y el escalado, el conjunto queda con 42 predictores numéricos, sin faltantes, dividido 70/15/15 y estratificado por evento.