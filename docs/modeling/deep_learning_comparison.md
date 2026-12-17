# Comparación de DeepSurv y DeepHit frente a las líneas base

## Objetivo

Comparar el desempeño predictivo de DeepSurv y DeepHit con dos referencias del proyecto METABRIC: Kaplan-Meier, como estimador descriptivo sin covariables, y Cox de riesgos proporcionales con penalización L2, como modelo estadístico de referencia.

## Datos y protocolo experimental

Se utilizan **1.980 pacientes** con tiempo y estado de supervivencia utilizables. Después del preprocesamiento se dispone de **42 predictores** derivados de 20 variables clínicas y moleculares seleccionadas. Se mantiene una partición **70 % / 15 % / 15 %** (1.386 pacientes de entrenamiento, 297 de validación y 297 de prueba). Las transformaciones se ajustan únicamente con entrenamiento.

Para las redes se implementan arquitecturas densas 32–16: **DeepSurv** utiliza la verosimilitud parcial de Cox para aprender un puntaje de riesgo no lineal; **DeepHit** predice una distribución del tiempo al evento mediante 20 intervalos y una categoría adicional para eventos posteriores al horizonte. Cox L2 emplea `CoxPHFitter` de `lifelines`, con penalización seleccionada mediante validación (`penalizer = 0,001`).

La comparación del código del repositorio utiliza **C-index de Harrell** (mayor es mejor) e **IBS con ponderación IPCW** (menor es mejor) sobre un protocolo común de evaluación. El IBS se calcula sobre una malla de 100 tiempos, reportada entre **25,8 y 229,3 meses**. Para las diferencias frente a Cox se reportan intervalos de confianza del 95 % mediante **bootstrap pareado de 1.000 remuestreos**.

## Resultados en el conjunto de prueba

| Modelo | C-index ↑ | IBS ↓ | Diferencia frente a Cox e IC del 95 % |
|---|---:|---:|---|
| Kaplan-Meier (referencia descriptiva) | 0,500 | 0,211 | No aplica |
| Cox L2 | 0,658 | 0,184 | Referencia |
| **DeepSurv** | **0,665** | **0,180** | C-index: +0,008 [−0,014; 0,031]; IBS: −0,004 [−0,012; 0,002] |
| DeepHit | 0,652 | 0,189 | C-index: −0,006 [−0,024; 0,012]; IBS: +0,004 [−0,001; 0,010] |

*Entre corchetes: intervalo de confianza del 95 % de la diferencia frente a Cox, por bootstrap pareado con 1.000 remuestreos. Fuente: `docs/modeling/results/deep_learning_metrics.csv` y `deep_learning_bootstrap.csv`.*

### Métricas por partición

| Modelo | C-index entrenamiento | C-index validación | C-index prueba | IBS validación | IBS prueba |
|---|---:|---:|---:|---:|---:|
| Kaplan-Meier | 0,500 | 0,500 | 0,500 | 0,221 | 0,211 |
| Cox L2 | 0,698 | 0,696 | 0,658 | 0,184 | 0,184 |
| DeepSurv | 0,717 | 0,698 | 0,665 | 0,186 | 0,180 |
| DeepHit | 0,728 | 0,695 | 0,652 | 0,184 | 0,189 |

- DeepHit tiene el mayor C-index en entrenamiento (0,728) pero el menor en prueba (0,652). Esa brecha de 0,076 indica sobreajuste y coincide con sus curvas de aprendizaje: la pérdida de validación se estanca desde la época 54 mientras la de entrenamiento sigue bajando.
- La brecha de DeepSurv (0,051) es moderada y cercana a la de Cox (0,040).
- En validación los tres modelos quedan prácticamente empatados (C-index entre 0,695 y 0,698), lo que refuerza que ninguna ventaja es concluyente.

### Figuras

![Curvas de aprendizaje de DeepSurv y DeepHit](figures/deep_learning/01_curvas_aprendizaje.png)

![Brier Score en el tiempo, conjunto de prueba](figures/deep_learning/02_brier_score.png)

Los cuatro modelos tienen un error similar hasta cerca de los 60 meses. Después, DeepSurv mantiene el menor error durante la mayor parte del seguimiento, y DeepHit queda por encima de Cox desde los 120 meses aproximadamente.

![Supervivencia promedio predicha frente a Kaplan-Meier, conjunto de prueba](figures/deep_learning/03_supervivencia_promedio.png)

Las curvas promedio de Cox y DeepSurv son casi idénticas y quedan levemente por encima de Kaplan-Meier entre los 50 y los 150 meses. DeepHit, escalonada por su representación discreta del tiempo, es la que más sobreestima la supervivencia.

## Interpretación

**DeepSurv obtuvo el mejor desempeño numérico en prueba** tanto en discriminación (C-index = 0,665) como en error integrado (IBS = 0,180). Su ventaja frente a Cox fue pequeña. Los intervalos de confianza del 95 % de las diferencias incluyen el cero, por lo que **no hay evidencia suficiente en este experimento para afirmar que DeepSurv supera a Cox con significación estadística**.

**DeepHit no mejoró las métricas globales frente a Cox** bajo este protocolo: registró menor C-index (0,652 frente a 0,658) y mayor IBS (0,189 frente a 0,184). Aunque su arquitectura permite representar relaciones temporales más flexibles, ello no garantiza un mejor desempeño con este tamaño de muestra y estas características.

**Kaplan-Meier** proporciona una referencia descriptiva de la cohorte y asigna la misma curva a todas las pacientes; por ello no discrimina entre pacientes (C-index = 0,5). Su IBS de 0,211 es un **valor de referencia observado**, no un límite inferior matemático que todos los modelos deban superar.

## Relación con la selección de características

El análisis reportado en `scripts/preprocessing/feature_selection.py` evaluó Cox univariado, Cox con penalización L1 e importancia por permutación agrupando las características derivadas de una misma variable. Ningún subconjunto mejoró de manera apreciable el C-index de validación frente a usar los 42 predictores: diferencia L1 = −0,001 y por permutación = +0,003. Por consistencia, se mantuvieron los 42 predictores para la comparación de modelos.

## Supuestos y limitaciones

- En Cox se identificaron cuatro variables con pruebas de riesgos proporcionales con *p* inferior a 0,05: hormonoterapia, edad al diagnóstico, estadio tumoral e indicador de faltante de celularidad. Se trata de resultados exploratorios por variable; el análisis no equivale por sí solo a una evaluación formal de todo supuesto ni corrige multiplicidad de pruebas.
- En particular, la prueba de riesgos proporcionales reportó **p = 0,1353 para el estado ER**; el cruce visual de curvas por ER no prueba un incumplimiento de ese supuesto.
- El conjunto de prueba contiene 297 pacientes, por lo que diferencias pequeñas pueden estar sujetas a variabilidad muestral.
- El tiempo se mide desde el diagnóstico, aunque algunas covariables de tratamiento podrían haberse conocido después. Esto limita la interpretación como pronóstico estrictamente disponible al diagnóstico.
- Los hallazgos se limitan al conjunto METABRIC y requieren validación externa y revisión de calibración antes de cualquier aplicación clínica.

## Conclusión

Con el **protocolo reproducible del PR #6**, DeepSurv presenta una ventaja numérica modesta frente a Cox, mientras que DeepHit no supera la línea base. Dado que los intervalos de confianza de las diferencias incluyen el cero, **no se demuestra una mejora estadísticamente concluyente del aprendizaje profundo sobre Cox**. Cox continúa siendo una referencia competitiva e interpretable, y DeepSurv es la alternativa de aprendizaje profundo más prometedora de las evaluadas.

## Archivos relacionados

- `docs/modeling/model_report.md`
- `docs/modeling/baseline_models.md`
- `docs/modeling/feature_engineering.md`
- `docs/modeling/results/baseline_metrics.csv`
- `docs/modeling/results/deep_learning_metrics.csv`
- `docs/modeling/results/deep_learning_bootstrap.csv`
- `scripts/training/baseline_models.py`
- `scripts/training/main.py`
- `scripts/preprocessing/feature_selection.py`
