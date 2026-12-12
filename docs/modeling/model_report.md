# Reporte del Modelo Final

## Resumen Ejecutivo

El modelo final del proyecto es **DeepSurv**, una red neuronal de análisis de supervivencia que estima, para cada paciente con cáncer de mama, un puntaje de riesgo de muerte y su curva de supervivencia individual a partir de 42 predictores clínicos, patológicos y de tratamiento del conjunto METABRIC.

En el conjunto de prueba (297 pacientes que el modelo no vio durante el entrenamiento), DeepSurv obtuvo el mejor desempeño de los cuatro modelos evaluados:

| Métrica (prueba) | DeepSurv | Cox L2 (línea base) | Kaplan-Meier (referencia) |
| --- | ---: | ---: | ---: |
| C-index (mayor es mejor) | **0,665** [0,622; 0,708] | 0,658 | 0,500 |
| IBS (menor es mejor) | **0,180** [0,162; 0,199] | 0,184 | 0,211 |

*Entre corchetes: intervalo de confianza del 95 % por bootstrap.*

- **Discriminación:** en dos de cada tres pares de pacientes comparables, el modelo asigna mayor riesgo a la paciente que fallece primero.
- **Exactitud de las probabilidades:** reduce el error de las curvas de supervivencia un 14,9 % frente a Kaplan-Meier, que asigna la misma curva a todas las pacientes.
- **Frente a Cox:** la ventaja es pequeña (+0,008 de C-index y −0,004 de IBS) y **no es estadísticamente significativa**, porque los intervalos de confianza de las diferencias incluyen el cero.

Se eligió DeepSurv porque obtuvo las mejores métricas en prueba, entrega curvas de supervivencia individuales y es el modelo de deep learning con menor sobreajuste. Cox L2 sigue siendo una alternativa competitiva y más interpretable, y se conserva como referencia.

## Descripción del Problema

**Contexto.** El cáncer de mama es una enfermedad heterogénea en lo clínico y en lo molecular, y pacientes con un diagnóstico similar pueden tener evoluciones muy diferentes. Estimar la supervivencia de cada paciente es difícil por dos razones: el pronóstico depende de la interacción de muchos factores (tamaño y grado del tumor, ganglios comprometidos, receptores hormonales, subtipo molecular y tratamientos), y una parte importante de las pacientes está **censurada**, es decir, seguía viva en su último control, así que no se conoce su tiempo real de supervivencia.

**Problema.** Estimar, para una paciente con cáncer de mama, la probabilidad de seguir viva a lo largo del tiempo desde el diagnóstico, usando información clínica disponible y aprovechando correctamente las observaciones censuradas.

**Datos.** Se usa la cohorte METABRIC (Kaggle, con información original de cBioPortal): 2.509 pacientes y 34 variables, de las cuales 1.980 tienen información de supervivencia utilizable. El evento es la muerte por cualquier causa (57,8 % de eventos y 42,2 % de censura), con una mediana de supervivencia de 156,3 meses. El detalle está en el [resumen de los datos](../data/data_summary.md).

**Objetivos:**

1. Comparar modelos de deep learning para supervivencia (DeepSurv y DeepHit) con el modelo estadístico estándar (Cox) y con una referencia sin covariables (Kaplan-Meier).
2. Seleccionar el modelo con mejor desempeño para estimar curvas de supervivencia individuales.
3. Dejar ese modelo listo para su despliegue académico como servicio web.

**Justificación del enfoque.** No se puede usar una regresión sobre el tiempo, porque trataría a las pacientes censuradas como si hubieran muerto en su último control. Tampoco una clasificación vivo/muerto, porque ignoraría cuándo ocurre el evento. Por eso se usan modelos de análisis de supervivencia. DeepSurv extiende el modelo de Cox reemplazando su combinación lineal de variables por una red neuronal, que puede capturar relaciones no lineales e interacciones sin especificarlas a mano.

## Descripción del Modelo

### Selección del modelo final

| Modelo | C-index prueba | IBS prueba | Brecha de C-index entre entrenamiento y prueba | Parámetros |
| --- | ---: | ---: | ---: | ---: |
| Kaplan-Meier | 0,500 | 0,211 | — | — |
| Cox L2 | 0,658 | 0,184 | 0,040 | 42 |
| **DeepSurv** | **0,665** | **0,180** | 0,051 | 1.920 |
| DeepHit | 0,652 | 0,189 | 0,076 | 2.261 |

Se eligió **DeepSurv** por cuatro razones:

- Tiene el **mayor C-index y el menor IBS en prueba**.
- Entrega una **curva de supervivencia completa por paciente**, lo que se necesita para el despliegue.
- Tiene **menos sobreajuste que DeepHit**: su brecha entre entrenamiento y prueba es de 0,051, frente a 0,076.
- Usa la misma verosimilitud parcial que Cox, así que **su puntaje de riesgo se interpreta igual** que el de la línea base: es un log-riesgo relativo.

La comparación completa está en [`deep_learning_comparison.md`](deep_learning_comparison.md) y las líneas base en [`baseline_models.md`](baseline_models.md).

### Arquitectura

```
Entrada (42 predictores)
  → Dense(32, ReLU, L2 = 1e-3)
  → Dropout(0,2)
  → Dense(16, ReLU, L2 = 1e-3)
  → Dense(1, lineal, sin sesgo)  →  log-riesgo f(x)
```

El modelo produce un **log-riesgo** $f(x)$ para cada paciente. Igual que en Cox, el riesgo instantáneo se modela como $h(t \mid x) = h_0(t)\,\exp(f(x))$, pero $f(x)$ es una red neuronal y no una combinación lineal.

### Entrenamiento

| Elemento | Configuración |
| --- | --- |
| Función de pérdida | Verosimilitud parcial negativa de Cox con empates de Breslow, normalizada por el número de eventos |
| Optimizador | Adam, tasa de aprendizaje de 0,001 |
| Tamaño del lote | Lote completo (1.386 pacientes): la verosimilitud parcial necesita los conjuntos en riesgo de todas las pacientes |
| Regularización | L2 = $10^{-3}$ en las capas ocultas y *dropout* de 0,2 |
| Parada temprana | Paciencia de 25 épocas sobre la pérdida de validación, restaurando los mejores pesos (máximo 250 épocas) |
| Tasa de aprendizaje | Se reduce a la mitad tras 10 épocas sin mejora (mínimo $10^{-5}$) |
| Reproducibilidad | Semilla 42 |
| Resultado | 146 épocas; mejores pesos en la época 121 |

### De puntaje a curva de supervivencia

El riesgo basal acumulado $H_0(t)$ se estima con el método de Breslow usando **solo los datos de entrenamiento**. La curva de cada paciente es:

$$
S(t \mid x) = \exp\left[-H_0(t)\,\exp(f(x))\right]
$$

Así, el modelo responde dos preguntas para cada paciente: qué tan alto es su riesgo frente a las demás (el puntaje) y cuál es su probabilidad de seguir viva a cualquier tiempo $t$ (la curva).

### Datos de entrada y metodología

- **Predictores:** 42, construidos en el [preprocesamiento](../data/data_definition.md):
  - 5 continuas (con `log1p` en las tres asimétricas) y 3 ordinales, todas estandarizadas
  - 3 indicadores de faltante
  - 9 binarias
  - 22 columnas *one-hot* del tipo histológico, el subtipo PAM50 y el Integrative Cluster
- **Selección de características:** el filtro univariado, el Cox L1 y la importancia por permutación confirmaron que ningún subconjunto mejora a los 42 predictores. Ver [`feature_engineering.md`](feature_engineering.md).
- **Partición:** 70/15/15 estratificada por evento (1.386 de entrenamiento, 297 de validación y 297 de prueba). Todas las transformaciones se ajustan solo con entrenamiento.
- **Código:** [`scripts/training/main.py`](../../scripts/training/main.py).

## Evaluación del Modelo

### Métricas

- **C-index de Harrell:** proporción de pares de pacientes comparables en los que el modelo asigna mayor riesgo a la que fallece primero. 0,5 equivale al azar y 1 a un orden perfecto.
- **Integrated Brier Score (IBS) con IPCW:** error cuadrático promedio entre la probabilidad de supervivencia predicha y lo observado, integrado entre 25,8 y 229,3 meses (100 puntos), con pesos que corrigen la censura. 0 es perfecto y 0,25 equivale a predecir siempre 0,5.
- **Intervalos de confianza:** *bootstrap* pareado con 1.000 remuestreos de las pacientes de prueba, los mismos para todos los modelos.

Se usa exactamente el mismo protocolo que en las líneas base, así que los resultados son directamente comparables.

### Resultados por partición

| Partición | C-index DeepSurv | C-index Cox L2 | IBS DeepSurv | IBS Cox L2 |
| --- | ---: | ---: | ---: | ---: |
| Entrenamiento | 0,717 | 0,698 | — | — |
| Validación | 0,698 | 0,696 | 0,186 | 0,184 |
| **Prueba** | **0,665** | **0,658** | **0,180** | **0,184** |

### Comparación con la línea base en prueba

| Métrica | Diferencia DeepSurv − Cox | IC 95 % de la diferencia | ¿Significativa? |
| --- | ---: | --- | --- |
| C-index | +0,008 | [−0,014; 0,031] | No |
| IBS | −0,004 (−2,4 %) | [−0,012; 0,002] | No |

### Interpretación

**1. Discriminación.** Un C-index de 0,665 indica una capacidad moderada para ordenar a las pacientes según su riesgo, del mismo orden que la reportada para METABRIC en la literatura (Katzman et al., 2018; Kvamme et al., 2019). La mejora frente a Cox (+0,008) es pequeña: con 297 pacientes de prueba no se puede descartar que se deba al azar de la partición.

**2. Exactitud de las probabilidades.** DeepSurv tiene el menor IBS en prueba (0,180). La curva del Brier Score muestra que los cuatro modelos tienen un error similar hasta cerca de los 60 meses. Después, DeepSurv mantiene el menor error durante la mayor parte del seguimiento. El error máximo, cerca de 0,21, se da alrededor de los 100 a 110 meses, cuando la incertidumbre sobre quién sobrevive es mayor. En validación, el IBS de DeepSurv es casi igual al de Cox (0,186 frente a 0,184), lo que confirma que la ventaja es pequeña y no es consistente entre particiones.

![Brier Score en el tiempo, conjunto de prueba](figures/deep_learning/02_brier_score.png)

**3. Calibración.** La supervivencia promedio predicha por DeepSurv sigue la forma de la curva de Kaplan-Meier observada y es prácticamente igual a la de Cox. Entre los 50 y los 150 meses queda algo por encima de lo observado, cerca del límite superior del intervalo de Kaplan-Meier, lo que indica una **ligera sobreestimación de la supervivencia** en horizontes intermedios. Después de los 170 meses converge con lo observado.

![Supervivencia promedio predicha frente a Kaplan-Meier, conjunto de prueba](figures/deep_learning/03_supervivencia_promedio.png)

**4. Entrenamiento y sobreajuste.** La pérdida de validación baja de forma estable hasta estabilizarse cerca de la época 121, sin repuntar, así que la parada temprana se activó en una meseta y no por sobreajuste. El nivel de la pérdida de entrenamiento queda por encima del de validación, pero no indica un problema: la verosimilitud parcial depende del tamaño de los conjuntos en riesgo (1.386 pacientes frente a 297) y el *dropout* solo se aplica durante el entrenamiento. La caída de C-index entre entrenamiento y prueba (0,051) es moderada y menor que la de DeepHit (0,076).

![Curvas de aprendizaje de DeepSurv y DeepHit](figures/deep_learning/01_curvas_aprendizaje.png)

**5. Validación frente a prueba.** Todos los modelos, incluido Cox, bajan su C-index entre validación y prueba en magnitudes similares. Esto apunta a características de la partición de prueba y no a un problema particular de DeepSurv.

## Conclusiones y Recomendaciones

### Conclusiones

1. **DeepSurv es el modelo final:** obtuvo el mejor C-index (0,665) y el mejor IBS (0,180) en prueba, entrega curvas de supervivencia individuales y sobreajusta menos que DeepHit.
2. **Su ventaja sobre Cox no es concluyente:** las diferencias son pequeñas y sus intervalos de confianza incluyen el cero. Con estos datos, introducir no linealidad aporta poco sobre un Cox regularizado.
3. **Supera claramente a la referencia sin covariables:** reduce el IBS un 14,9 % frente a Kaplan-Meier, lo que confirma que las variables clínicas aportan información pronóstica.

### Fortalezas y debilidades

| Fortalezas | Debilidades |
| --- | --- |
| Mejor desempeño en prueba de los modelos evaluados | Ventaja sobre Cox pequeña y no significativa |
| Curva de supervivencia completa por paciente | Menos interpretable que Cox: no hay un coeficiente por variable |
| Puede capturar relaciones no lineales e interacciones | Mantiene el supuesto de riesgos proporcionales, que la prueba de Schoenfeld rechaza en cuatro variables |
| Modelo pequeño (1.920 parámetros) y rápido de entrenar y consultar | Ligera sobreestimación de la supervivencia entre los 50 y los 150 meses |

### Limitaciones

- **Una sola semilla e hiperparámetros fijados manualmente:** no se exploró de forma sistemática el espacio de arquitecturas ni la variabilidad entre inicializaciones.
- **Tamaño de prueba:** 297 pacientes limitan la precisión de las comparaciones.
- **Validación interna únicamente:** los resultados se limitan a METABRIC y no se han validado en otra cohorte.
- **Momento de las variables:** algunas variables de tratamiento podrían conocerse después del diagnóstico, lo que limita su uso como pronóstico estrictamente al momento del diagnóstico.
- **Horizonte:** las predicciones más allá de unos 230 meses se apoyan en pocas pacientes en riesgo y deben tomarse con cautela.

### Escenarios de aplicación

- **Investigación y docencia:** estimar y comparar curvas de supervivencia de perfiles clínicos en estudios sobre la cohorte METABRIC.
- **Estratificación de riesgo en estudios observacionales:** agrupar pacientes por su puntaje de riesgo para análisis exploratorios.
- **Demostración técnica:** servir el modelo como API de uso académico (fase de despliegue).

**El modelo no es una herramienta de diagnóstico ni de apoyo a decisiones clínicas**, y no debe usarse para tomar decisiones sobre pacientes reales.

### Recomendaciones

1. Repetir el entrenamiento con varias semillas y hacer una búsqueda sistemática de hiperparámetros con validación cruzada.
2. Evaluar la calibración a horizontes fijos (5 y 10 años) y el AUC dependiente del tiempo.
3. Agregar interpretabilidad, por ejemplo con la importancia por permutación sobre DeepSurv, para identificar las variables que más influyen en el riesgo.
4. Validar el modelo en una cohorte externa antes de cualquier uso fuera del ámbito académico.
5. Mantener a Cox L2 como referencia en cada reentrenamiento: si DeepSurv deja de superarlo, conviene desplegar el modelo más simple.

## Referencias

- Katzman, J. L., Shaham, U., Cloninger, A., Bates, J., Jiang, T. y Kluger, Y. (2018). DeepSurv: personalized treatment recommender system using a Cox proportional hazards deep neural network. *BMC Medical Research Methodology*, 18, 24.
- Cox, D. R. (1972). Regression models and life-tables. *Journal of the Royal Statistical Society: Series B*, 34(2), 187–220.
- Breslow, N. (1974). Covariance analysis of censored survival data. *Biometrics*, 30(1), 89–99.
- Harrell, F. E., Califf, R. M., Pryor, D. B., Lee, K. L. y Rosati, R. A. (1982). Evaluating the yield of medical tests. *JAMA*, 247(18), 2543–2546.
- Graf, E., Schmoor, C., Sauerbrei, W. y Schumacher, M. (1999). Assessment and comparison of prognostic classification schemes for survival data. *Statistics in Medicine*, 18(17–18), 2529–2545.
- Kvamme, H., Borgan, Ø. y Scheel, I. (2019). Time-to-event prediction with neural networks and Cox regression. *Journal of Machine Learning Research*, 20(129), 1–30.
- Curtis, C. et al. (2012). The genomic and transcriptomic architecture of 2,000 breast tumours reveals novel subgroups. *Nature*, 486, 346–352.