# Reporte del Modelo Baseline

Este documento presenta las dos líneas base del proyecto: el estimador de **Kaplan-Meier** como estimador descriptivo y el modelo de **riesgos proporcionales de Cox** con regularización L2 como referencia estadística. DeepSurv y DeepHit se comparan contra estas dos referencias en [`deep_learning_comparison.md`](deep_learning_comparison.md), y el modelo final elegido se describe en [`model_report.md`](model_report.md).

El código está en [`scripts/training/baseline_models.py`](../../scripts/training/baseline_models.py). Las figuras se guardan en `docs/modeling/figures/baseline/` y las tablas en `docs/modeling/results/`.

## Descripción del modelo

### Kaplan-Meier (estimador descriptivo)

El estimador de Kaplan-Meier calcula la probabilidad de supervivencia de la cohorte como el producto de las probabilidades condicionales de sobrevivir en cada tiempo de evento:

$$\hat S(t) = \prod_{t_i \le t} \left(1 - \frac{d_i}{n_i}\right)$$

donde $d_i$ es el número de muertes en el tiempo $t_i$ y $n_i$ el número de pacientes en riesgo justo antes de $t_i$. Las pacientes censuradas aportan información mientras siguen en riesgo y salen del denominador al censurarse.

En el proyecto cumple tres funciones:

1. **Descripción de la cohorte:** curva de supervivencia de entrenamiento con intervalo de confianza del 95 %, mediana de supervivencia y supervivencia a 5, 10 y 15 años.
2. **Control de la partición:** compara las curvas de entrenamiento, validación y prueba con una prueba log-rank. Un *p*-valor alto indica que las tres particiones tienen una supervivencia similar.
3. **Modelo nulo:** no usa covariables y predice la misma curva para todas las pacientes. Su C-index es 0,5 por construcción y su Brier Score integrado es el piso que cualquier modelo con covariables debe mejorar.

### Cox de riesgos proporcionales (referencia estadística)

El modelo de Cox expresa el riesgo instantáneo de muerte de cada paciente como un riesgo base común multiplicado por un factor que depende de sus covariables:

$$h(t \mid x) = h_0(t)\, \exp(\beta^\top x)$$

Los coeficientes $\beta$ se estiman maximizando la verosimilitud parcial, sin necesidad de especificar $h_0(t)$. $\exp(\beta_j)$ es el *hazard ratio* de la variable $j$. El riesgo base se estima después con el estimador de Breslow, lo que permite obtener la curva de supervivencia individual $S(t \mid x) = S_0(t)^{\exp(\beta^\top x)}$.

Se usa la implementación `CoxPHFitter` de `lifelines` con **penalización L2** (`l1_ratio = 0`), por tres razones:

- La codificación one-hot conserva todas las categorías (ver [extracción de características](feature_engineering.md)), lo que genera colinealidad perfecta que impide ajustar un Cox sin penalizar.
- Hay variables correlacionadas, como el índice pronóstico de Nottingham con el grado, el tamaño y los ganglios.
- DeepSurv usa la misma verosimilitud parcial de Cox con una red neuronal en lugar de la combinación lineal $\beta^\top x$. Un Cox lineal regularizado es la comparación directa para saber cuánto aporta la no linealidad.

**Selección de la penalización:** se ajusta Cox en entrenamiento con `penalizer` ∈ {0,001; 0,01; 0,05; 0,1; 0,5; 1,0} y se elige el valor con mayor C-index en validación. El conjunto de prueba se usa una sola vez, con el modelo final.

**Supuesto de riesgos proporcionales:** se verifica con la prueba de residuos de Schoenfeld (`proportional_hazard_test`, transformación de tiempo por rangos). Las variables con *p* < 0,05 indican que su efecto cambia en el tiempo. Ese resultado no invalida la línea base, pero es una de las motivaciones de DeepHit, que no asume riesgos proporcionales.

## Variables de entrada

Los **42 predictores** de `data/processed/metabric_{train,val,test}.csv`, generados por [`scripts/preprocessing/main.py`](../../scripts/preprocessing/main.py):

| Grupo | Cantidad | Variables |
| --- | --- | --- |
| Continuas estandarizadas | 5 | Edad al diagnóstico, tamaño tumoral\*, ganglios positivos\*, número de mutaciones\*, índice pronóstico de Nottingham |
| Ordinales estandarizadas | 3 | Grado histológico, estadio tumoral, celularidad |
| Indicadores de faltante | 3 | Grado, estadio y celularidad imputados (0/1) |
| Binarias | 9 | Quimioterapia, hormonoterapia, radioterapia, ER, PR, HER2, tipo de cirugía, estado menopáusico, lateralidad |
| One-hot | 22 | Tipo histológico (5), subtipo PAM50 (6), Integrative Cluster (11) |

\* Con transformación `log1p` antes de estandarizar.

Kaplan-Meier no usa ninguna variable de entrada.

## Variable objetivo

Par `(tiempo, evento)`:

- `tiempo`: meses desde el diagnóstico hasta la muerte o la censura (`Overall Survival (Months)`).
- `evento`: 1 = muerte por cualquier causa, 0 = censura (`Overall Survival Status`).

## Evaluación del modelo

### Métricas de evaluación

| Métrica | Qué mide | Interpretación |
| --- | --- | --- |
| **C-index de Harrell** | Discriminación: proporción de pares comparables de pacientes en los que el modelo asigna mayor riesgo a la que muere antes | 0,5 = azar, 1 = ordenamiento perfecto. En clínica, valores entre 0,65 y 0,75 suelen considerarse útiles |
| **Brier Score integrado (IBS)** | Discriminación y calibración a la vez: error cuadrático entre la supervivencia predicha y el estado observado, promediado en el tiempo | Menor es mejor. Se pondera por la probabilidad inversa de censura (IPCW, Graf et al., 1999), estimada con Kaplan-Meier de la censura en entrenamiento |

El IBS se calcula sobre 100 tiempos equiespaciados entre los percentiles 10 y 90 de los tiempos de prueba, para evitar los extremos donde quedan muy pocas pacientes en riesgo. DeepSurv y DeepHit se evalúan con estas mismas métricas y la misma malla de tiempos: `scripts/training/main.py` importa estas funciones, de modo que los resultados son directamente comparables.

Además, se compara la curva media predicha por Cox en cada tercil de riesgo de prueba con la curva de Kaplan-Meier observada en ese tercil, como revisión visual de la calibración.

### Resultados de evaluación

**Kaplan-Meier en entrenamiento** (`results/km_supervivencia.csv`):

| Horizonte | Supervivencia | IC 95 % | Pacientes en riesgo |
| --- | ---: | ---: | ---: |
| 5 años (60 meses) | 0,785 | 0,762 – 0,806 | 1.049 |
| 10 años (120 meses) | 0,599 | 0,571 – 0,625 | 677 |
| 15 años (180 meses) | 0,449 | 0,420 – 0,478 | 380 |

- Mediana de supervivencia: **159,2 meses** (unos 13,3 años).
- Log-rank entre entrenamiento, validación y prueba: *p* = 0,583.

**Selección de la penalización de Cox** (`results/cox_seleccion_penalizacion.csv`):

| `penalizer` | C-index entrenamiento | C-index validación |
| ---: | ---: | ---: |
| 0,001 | 0,6976 | **0,6962** |
| 0,01 | 0,6977 | 0,6954 |
| 0,05 | 0,6977 | 0,6953 |
| 0,1 | 0,6968 | 0,6953 |
| 0,5 | 0,6923 | 0,6951 |
| 1,0 | 0,6895 | 0,6938 |

Penalización elegida: **0,001**.

**Comparación de las líneas base** (`results/baseline_metrics.csv`):

| Modelo | C-index entrenamiento | C-index validación | C-index prueba | IBS prueba |
| --- | ---: | ---: | ---: | ---: |
| Kaplan-Meier | 0,500 | 0,500 | 0,500 | 0,211 |
| Cox L2 (`penalizer` = 0,001) | 0,698 | 0,696 | 0,658 | 0,184 |

La malla del IBS va de 25,8 a 229,3 meses (100 puntos). Cox reduce el IBS de Kaplan-Meier en un 12,8 % (de 0,211 a 0,184). En prueba, las curvas de Kaplan-Meier de los terciles de riesgo de Cox son claramente distintas (log-rank *p* = 2,1 × 10⁻¹²).

**Hazard ratios de Cox** (`results/cox_hazard_ratios.csv`, figura `figures/baseline/03_cox_hazard_ratios.png`). Las 10 variables con coeficiente de mayor magnitud son las siguientes. En las continuas y ordinales el HR corresponde al aumento de una desviación estándar. En las binarias, a pasar de 0 a 1.

| Variable | HR | IC 95 % | *p* |
| --- | ---: | ---: | ---: |
| Edad al diagnóstico | 1,821 | 1,612 – 2,056 | < 0,001 |
| Estado menopáusico (posmenopausia) | 0,657 | 0,496 – 0,871 | 0,003 |
| ER positivo | 0,686 | 0,498 – 0,945 | 0,021 |
| Integrative Cluster 5 | 1,377 | 0,228 – 8,301 | 0,727 |
| Integrative Cluster 10 | 0,744 | 0,125 – 4,443 | 0,746 |
| PAM50 Normal | 1,328 | 0,196 – 8,982 | 0,771 |
| Ganglios positivos (log) | 1,325 | 1,119 – 1,570 | 0,001 |
| PAM50 claudin-low | 0,761 | 0,112 – 5,150 | 0,780 |
| Tipo histológico Other | 0,768 | 0,050 – 11,863 | 0,850 |
| HER2 positivo | 1,251 | 0,880 – 1,779 | 0,212 |

**Supuesto de riesgos proporcionales** (`results/cox_ph_test.csv`): **4 variables** con *p* < 0,05.

| Variable | Estadístico | *p* |
| --- | ---: | ---: |
| Hormonoterapia | 13,59 | 0,0002 |
| Edad al diagnóstico | 13,20 | 0,0003 |
| Estadio tumoral | 11,00 | 0,0009 |
| Indicador de faltante de celularidad | 3,85 | 0,0496 |

Figuras generadas:

| Figura | Contenido |
| --- | --- |
| `figures/baseline/01_km_entrenamiento.png` | Kaplan-Meier de entrenamiento con IC 95 % |
| `figures/baseline/02_km_particiones.png` | Kaplan-Meier de entrenamiento, validación y prueba |
| `figures/baseline/03_cox_hazard_ratios.png` | 15 hazard ratios de mayor magnitud con IC 95 % |
| `figures/baseline/04_brier_score.png` | Brier Score en el tiempo, Kaplan-Meier frente a Cox |
| `figures/baseline/05_cox_terciles_vs_km.png` | Supervivencia predicha por Cox frente a Kaplan-Meier observado por tercil de riesgo |

## Análisis de los resultados

**Kaplan-Meier.** En la cohorte de entrenamiento, el 78,5 % de las pacientes sigue viva a los 5 años, el 59,9 % a los 10 y el 44,9 % a los 15. La mediana de supervivencia es de 159,2 meses. Las curvas de entrenamiento, validación y prueba no difieren (log-rank *p* = 0,583), así que la partición estratificada es representativa y las diferencias entre modelos no se explican por una partición desbalanceada. Como modelo nulo, Kaplan-Meier deja un IBS de 0,211, que es el piso de comparación.

**Discriminación de Cox.** Cox alcanza un C-index de 0,698 en entrenamiento, 0,696 en validación y 0,658 en prueba. La diferencia entre entrenamiento y validación es mínima, así que no hay señales de sobreajuste. La caída en prueba es de unas 4 centésimas. Con 297 pacientes en prueba (unos 170 eventos), el C-index tiene una variabilidad muestral de ese orden, así que la diferencia es compatible con el azar de la partición. Para la comparación final conviene acompañar el C-index de prueba con intervalos de confianza por *bootstrap*, para los tres modelos. Los terciles de riesgo predichos por Cox separan muy bien la supervivencia observada en prueba (log-rank *p* = 2,1 × 10⁻¹²).

**Calibración y error de predicción.** Cox reduce el IBS de 0,211 a 0,184 (12,8 % menos que Kaplan-Meier). Por lo tanto, las covariables mejoran la predicción de la curva individual, no solo el orden de las pacientes. La figura `05_cox_terciles_vs_km.png` permite revisar visualmente en qué tercil la curva predicha se aleja de la observada.

**Penalización.** El C-index de validación casi no cambia con la penalización: va de 0,694 a 0,696 en todo el rango probado. Se eligió el valor más pequeño (0,001), en el extremo de la malla. Con 42 predictores y unos 800 eventos en entrenamiento, el modelo tiene suficientes datos y la regularización solo cumple la función de resolver la colinealidad del one-hot. Esa colinealidad explica los intervalos de confianza tan anchos de las categorías one-hot (por ejemplo, Integrative Cluster 5: HR 1,38, IC 95 % 0,23 – 8,30). Esos coeficientes no se deben interpretar uno por uno, porque el modelo no puede separar el efecto de categorías que siempre suman 1.

**Hazard ratios.** Las variables con efecto claro son coherentes con la clínica:

- **Edad:** cada desviación estándar adicional (unos 13 años) aumenta el riesgo de muerte en un 82 % (HR 1,82). Es el efecto más fuerte, en parte porque el evento es la muerte por cualquier causa.
- **Ganglios positivos:** más ganglios comprometidos aumentan el riesgo (HR 1,33 por desviación estándar en escala logarítmica).
- **Receptor de estrógeno positivo:** se asocia con menor riesgo (HR 0,69).
- **Posmenopausia:** se asocia con menor riesgo (HR 0,66). Este efecto es condicional a la edad, que está en el mismo modelo, y debe leerse con cuidado porque las dos variables están muy correlacionadas.

El índice pronóstico de Nottingham no aparece entre los 10 efectos más grandes, probablemente porque sus componentes (grado, tamaño y ganglios) ya están en el modelo.

**Riesgos proporcionales.** Cuatro variables violan el supuesto (*p* < 0,05): hormonoterapia, edad, estadio tumoral y el indicador de faltante de celularidad. Su efecto sobre el riesgo cambia a lo largo del seguimiento, y un Cox lineal lo resume en un único HR promedio. Es la motivación principal de DeepHit, que no asume riesgos proporcionales.

**Fortalezas de las líneas base:** son interpretables (hazard ratios con intervalo de confianza), rápidas de ajustar, estándar en la literatura clínica y requieren un solo hiperparámetro.

**Debilidades:** Cox asume que el efecto de cada variable es lineal en el log-riesgo y constante en el tiempo, lo que no se cumple en cuatro variables, y no modela interacciones salvo que se agreguen a mano. Kaplan-Meier no distingue entre pacientes.

## Conclusiones

- La línea base que DeepSurv y DeepHit deben superar en prueba es la de **Cox L2: C-index 0,658 e IBS 0,184**. Kaplan-Meier fija el piso: C-index 0,5 e IBS 0,211.
- Cox discrimina de forma moderada y estable (C-index de 0,70 en entrenamiento y validación) y mejora el IBS de Kaplan-Meier en un 12,8 %. Sus efectos principales (edad, ganglios, receptor de estrógeno) son coherentes con la clínica.
- Hay margen de mejora en dos frentes. El primero son los efectos no lineales y las interacciones, que aborda DeepSurv. El segundo son los efectos que cambian en el tiempo, ya que cuatro variables violan el supuesto de riesgos proporcionales, y eso lo aborda DeepHit.
- Si los modelos de deep learning no superan a Cox de forma consistente, el proyecto lo reportará como resultado, ya que la interpretabilidad de Cox es una ventaja en el contexto clínico.
- Para la comparación final se recomienda reportar intervalos de confianza por *bootstrap* del C-index y del IBS en prueba, porque con 297 pacientes las diferencias de pocas centésimas pueden deberse al azar.
- **Resultado de la comparación:** en prueba, DeepSurv obtuvo un C-index de 0,665 y un IBS de 0,180, y DeepHit 0,652 y 0,189. Ninguna diferencia frente a Cox es significativa según los intervalos de confianza por *bootstrap* recomendados en el punto anterior. El detalle está en [`deep_learning_comparison.md`](deep_learning_comparison.md), y el modelo final, DeepSurv, en [`model_report.md`](model_report.md).

## Reproducción

```bash
pip install pandas numpy scikit-learn lifelines matplotlib
python scripts/data_acquisition/main.py
python scripts/preprocessing/main.py
python scripts/training/baseline_models.py
```

## Referencias

- Kaplan, E. L. y Meier, P. (1958). Nonparametric estimation from incomplete observations. *Journal of the American Statistical Association*, 53(282), 457–481.
- Cox, D. R. (1972). Regression models and life-tables. *Journal of the Royal Statistical Society: Series B*, 34(2), 187–220.
- Harrell, F. E., Lee, K. L. y Mark, D. B. (1996). Multivariable prognostic models. *Statistics in Medicine*, 15(4), 361–387.
- Graf, E., Schmoor, C., Sauerbrei, W. y Schumacher, M. (1999). Assessment and comparison of prognostic classification schemes for survival data. *Statistics in Medicine*, 18(17–18), 2529–2545.
- Grambsch, P. M. y Therneau, T. M. (1994). Proportional hazards tests and diagnostics based on weighted residuals. *Biometrika*, 81(3), 515–526.
- Davidson-Pilon, C. (2019). lifelines: survival analysis in Python. *Journal of Open Source Software*, 4(40), 1317.
- Katzman, J. L. et al. (2018). DeepSurv: personalized treatment recommender system using a Cox proportional hazards deep neural network. *BMC Medical Research Methodology*, 18, 24.
- Lee, C. et al. (2018). DeepHit: A deep learning approach to survival analysis with competing risks. *AAAI Conference on Artificial Intelligence*.
