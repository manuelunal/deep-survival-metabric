# Informe de salida

## Resumen Ejecutivo

El proyecto desarrolló y comparó tres enfoques de análisis de supervivencia para pacientes con cáncer de mama de la cohorte METABRIC: el modelo de riesgos proporcionales de Cox con regularización L2 (línea base), DeepSurv y DeepHit. El modelo final, **DeepSurv**, se registró en MLflow y se desplegó como una API de uso académico, empaquetada en Docker.

En el conjunto de prueba (297 pacientes), DeepSurv obtuvo el mejor desempeño puntual: un **C-index de 0,6655** frente a 0,6577 de Cox, y un **IBS de 0,1798** frente a 0,1842. Sin embargo, las diferencias no son estadísticamente significativas: los intervalos de confianza del bootstrap pareado incluyen el cero.

La evaluación final del modelo desplegado agrega tres hallazgos para interpretar estos números:

- **Separa bien a las pacientes en grupos de riesgo.** Los tres grupos que devuelve la API tienen supervivencias a 10 años del 84 %, 57 % y 33 %. El grupo alto tiene un riesgo 4,1 veces mayor que el bajo.
- **Está mejor calibrado que Cox.** Su error medio de calibración es de 0,075 a 5 años, frente a 0,100 de Cox.
- **Predice mejor a largo plazo que a corto plazo.** El AUC sube de 0,59 a 3 años a 0,75 a 10 años.

Su principal limitación es el desempeño en pacientes de 60 años o más (C-index de 0,60), que se explica en buena parte porque el desenlace es la mortalidad por cualquier causa.

## Resultados del proyecto

### Entregables por etapa

| Etapa | Entregables | Ubicación |
| --- | --- | --- |
| 1. Entendimiento del negocio | Project charter, diccionario de datos y código de carga | `docs/business_understanding/`, `docs/data/data_dictionary.md`, `scripts/data_acquisition/` |
| 2. Datos | Análisis exploratorio, preprocesamiento, definición y resumen de los datos | `scripts/eda/`, `scripts/preprocessing/main.py`, `docs/data/` |
| 3. Modelamiento | Selección de características, líneas base (Kaplan-Meier y Cox L2), DeepSurv y DeepHit, y reporte del modelo final | `scripts/preprocessing/feature_selection.py`, `scripts/training/`, `docs/modeling/` |
| 4. Despliegue | Registro en MLflow, API con FastAPI, pruebas automáticas, Docker y documentación del despliegue y de la infraestructura | `scripts/deployment/`, `models/modelo_final/`, `Dockerfile`, `docs/deployment/` |
| 5. Evaluación y cierre | Código de evaluación del modelo desplegado e informe de salida | `scripts/evaluation/main.py`, `docs/acceptance/` |

### Evaluación del modelo final y comparación con la línea base

La evaluación (`scripts/evaluation/main.py`) usa **el mismo paquete que sirve la API** (`models/modelo_final/`): parte de las variables clínicas originales de las 297 pacientes de prueba, con 199 fallecimientos. El primer paso verifica que el paquete reproduce las métricas registradas en MLflow. Todos los intervalos de confianza (IC) son del 95 % y salen de 1.000 remuestreos bootstrap pareados de las mismas pacientes.

#### Desempeño global

| Modelo | C-index (IC 95 %) | IBS (IC 95 %) |
| --- | --- | --- |
| Kaplan-Meier (sin variables) | 0,5000 | 0,2112 (0,197–0,226) |
| Cox L2 (línea base) | 0,6577 (0,612–0,700) | 0,1842 (0,165–0,204) |
| **DeepSurv (modelo final)** | **0,6655 (0,622–0,708)** | **0,1798 (0,162–0,199)** |

| Diferencia DeepSurv − Cox | Valor | IC 95 % | ¿Significativa? |
| --- | --- | --- | --- |
| C-index | +0,008 | −0,014 a 0,031 | No |
| IBS | −0,004 | −0,012 a 0,002 | No |

Los dos modelos con variables reducen el error de las probabilidades frente a Kaplan-Meier: DeepSurv en un 15 % y Cox en un 13 %. Entre ellos, DeepSurv es mejor en las dos métricas, pero el tamaño de la muestra de prueba no permite afirmar que la diferencia sea real.

#### Desempeño por horizonte de tiempo

![Desempeño por horizonte](figures/01_desempeno_por_horizonte.png)

| Horizonte | Fallecimientos hasta el horizonte | AUC DeepSurv (IC 95 %) | AUC Cox (IC 95 %) | Brier KM | Brier Cox | Brier DeepSurv |
| --- | --- | --- | --- | --- | --- | --- |
| 1 año | 7 | 0,595 (0,383–0,838) | 0,699 (0,492–0,885) | 0,023 | 0,022 | 0,023 |
| 3 años | 44 | 0,590 (0,508–0,670) | 0,614 (0,528–0,698) | 0,129 | 0,128 | 0,130 |
| 5 años | 74 | 0,666 (0,598–0,729) | 0,662 (0,593–0,725) | 0,191 | 0,188 | 0,184 |
| 10 años | 123 | **0,753 (0,692–0,810)** | 0,725 (0,661–0,783) | 0,245 | 0,214 | **0,203** |

- **A corto plazo los modelos aportan poco.** A 3 años el AUC de DeepSurv apenas supera el azar (0,59), y ningún modelo mejora de forma apreciable el Brier de Kaplan-Meier. El resultado a 1 año no es confiable, porque solo 7 pacientes fallecieron en ese lapso. Las variables clínicas al diagnóstico no anticipan bien las muertes tempranas.
- **A largo plazo, DeepSurv se destaca.** A 10 años alcanza un AUC de 0,753 y el menor Brier (0,203). Su ventaja sobre Cox en AUC (+0,028; IC −0,001 a 0,059) queda en el límite de la significancia. Es el horizonte donde la no linealidad de la red parece aportar más.

#### Calibración

![Calibración a 5 y 10 años](figures/03_calibracion.png)

La calibración compara la supervivencia que predice el modelo con la observada (Kaplan-Meier) en cinco grupos de igual tamaño (quintiles). DeepSurv tiene un error medio de calibración de **0,075 a 5 años y 0,076 a 10 años**, frente a 0,100 y 0,101 de Cox.

- En el quintil de menor riesgo, las predicciones coinciden con lo observado: a 5 años DeepSurv predice 91,7 % y se observa 94,9 %.
- En los quintiles intermedios, los dos modelos son **optimistas**. Por ejemplo, a 10 años DeepSurv predice 50 % de supervivencia en el segundo quintil y se observa 34 %.
- En el quintil de mayor riesgo, son levemente pesimistas a 5 años: DeepSurv predice 59 % y se observa 65 %.

#### Grupos de riesgo que entrega la API

![Supervivencia por grupo de riesgo](figures/02_grupos_de_riesgo.png)

La API clasifica a cada paciente en un grupo de riesgo según los terciles del puntaje en entrenamiento. En prueba, los grupos quedan de tamaño parecido (88, 108 y 101 pacientes), lo que indica que los cortes se mantienen en datos nuevos.

| Grupo | Pacientes | Fallecimientos | Supervivencia a 5 años: observada (IC 95 %) / predicha | Supervivencia a 10 años: observada (IC 95 %) / predicha | Mediana observada | Hazard ratio frente a bajo (IC 95 %) |
| --- | --- | --- | --- | --- | --- | --- |
| Bajo | 88 | 28 | 87,4 % (78,4–92,8) / 90,3 % | 83,7 % (74,0–90,0) / 79,2 % | 19,0 años | 1 |
| Intermedio | 108 | 63 | 74,0 % (64,5–81,4) / 81,4 % | 56,7 % (46,2–65,9) / 62,5 % | 12,6 años | 2,15 (1,37–3,37) |
| Alto | 101 | 80 | 64,1 % (53,9–72,6) / 64,5 % | 32,7 % (23,6–42,1) / 37,8 % | 7,0 años | 4,07 (2,64–6,30) |

Las curvas de los tres grupos se separan de forma clara (log-rank p = 5,4 × 10⁻¹¹). A 10 años, la supervivencia observada del grupo alto es menos de la mitad que la del grupo bajo. Para los grupos bajo y alto, las predicciones caen dentro del intervalo de lo observado. El grupo intermedio es el menos calibrado: el modelo sobreestima su supervivencia en unos 7 puntos a 5 años.

#### Desempeño por subgrupos clínicos

![C-index por subgrupo](figures/04_subgrupos.png)

| Subgrupo | Pacientes | Fallecimientos | C-index DeepSurv (IC 95 %) | C-index Cox |
| --- | --- | --- | --- | --- |
| Receptor de estrógeno positivo | 236 | 139 | 0,675 (0,628–0,724) | 0,658 |
| Receptor de estrógeno negativo | 61 | 32 | 0,652 (0,555–0,743) | 0,642 |
| Sin ganglios positivos | 146 | 71 | 0,659 (0,595–0,722) | 0,667 |
| Uno o más ganglios positivos | 138 | 92 | 0,587 (0,518–0,653) | 0,570 |
| Menos de 60 años | 134 | 52 | **0,718 (0,648–0,782)** | 0,699 |
| 60 años o más | 163 | 119 | 0,601 (0,538–0,662) | 0,599 |

- **Edad.** El modelo ordena mucho mejor a las pacientes menores de 60 años que a las mayores. El desenlace es la mortalidad por cualquier causa, y en las pacientes mayores pesan más las muertes por otras causas, que las variables del tumor no pueden anticipar.
- **Ganglios.** En las pacientes con ganglios comprometidos el modelo discrimina menos (0,587). Es un grupo de peor pronóstico general, con menos diferencias entre pacientes que el modelo pueda aprovechar.
- **Receptor de estrógeno.** El desempeño es parecido en los dos grupos. En el grupo negativo hay pocas pacientes y el intervalo es amplio.
- Cox muestra el mismo patrón en todos los subgrupos. Son limitaciones de los datos y del desenlace, no de DeepSurv en particular.

#### Variables que usa el modelo

![Importancia de las variables](figures/05_importancia_variables.png)

La importancia por permutación mide cuánto cae el C-index cuando se desordena al azar una de las 20 variables de entrada de la API, con 30 repeticiones.

| Variable | Caída del C-index |
| --- | --- |
| Edad al diagnóstico | 0,0498 |
| Ganglios positivos | 0,0271 |
| Estadio tumoral | 0,0265 |
| Índice de Nottingham | 0,0261 |
| Receptor de progesterona | 0,0132 |
| Tamaño del tumor | 0,0125 |
| Grado histológico | 0,0081 |

- **Las variables más importantes son las de pronóstico clínico clásico:** edad, compromiso ganglionar, estadio, índice de Nottingham, tamaño y grado. Esto da validez clínica al modelo.
- **Los tratamientos casi no aportan** (quimioterapia 0,0004 y hormonoterapia 0,0001). El modelo no sirve para comparar tratamientos: la asignación de un tratamiento depende del pronóstico de la paciente, y el proyecto excluyó la inferencia causal desde el charter.
- **El subtipo PAM50 y el receptor de estrógeno aparecen con importancia baja.** Su información se solapa con la de otras variables, como el receptor de progesterona y el clúster integrativo. La permutación subestima a las variables correlacionadas.
- **La celularidad tiene una importancia negativa (−0,006).** Es ruido, y conviene evaluar si se retira en una próxima versión.

### Relevancia para el negocio

Para el patrocinador, un centro de investigación oncológica, el resultado útil no es una mejora en el C-index. Es una herramienta reproducible que **estratifica pacientes en grupos con pronósticos claramente distintos** a partir de 20 variables clínicas de rutina, y lo hace con probabilidades razonablemente calibradas. Esto sirve para describir cohortes, diseñar estudios y priorizar el seguimiento en investigación. Como la API acepta datos incompletos e imputa los faltantes, se puede usar con registros clínicos reales, que rara vez están completos.

La infraestructura es liviana: la imagen de Docker comprimida pesa 187 MB y la inferencia no requiere TensorFlow. En el escenario de nube recomendado, el costo de operación es de cero hasta unas 1,8 millones de predicciones al mes (ver la [documentación de la infraestructura](../deployment/infraestructura.md)).

### Cumplimiento de los criterios de éxito del charter

| Criterio | Resultado | Cumplido |
| --- | --- | --- |
| Un modelo de deep learning supera a Cox en C-index e IBS en prueba | DeepSurv: 0,6655 frente a 0,6577 en C-index, y 0,1798 frente a 0,1842 en IBS | Sí, en valor puntual, sin significancia estadística |
| C-index superior a 0,65 | 0,6655 | Sí, aunque el límite inferior del IC (0,622) queda por debajo |
| Resultados estables (bootstrap) | El C-index de DeepSurv pasa de 0,698 en validación a 0,6655 en prueba; Cox, de 0,696 a 0,6577 | Parcial: la caída es similar en los dos modelos |

## Lecciones aprendidas

**Datos:**
- El 21 % de los registros (528 de 2.509) no tenía información de supervivencia utilizable. La cohorte efectiva quedó en 1.980 pacientes, con un 33 % de censura.
- Ajustar todas las transformaciones solo con entrenamiento y verificar que el preprocesador reconstruido reproduce los datos procesados evitó fugas de información y errores silenciosos en el despliegue.

**Modelamiento:**
- Con 1.386 pacientes de entrenamiento y 42 predictores tabulares, el deep learning **no supera de forma significativa** a un Cox bien regularizado. La ventaja de las redes suele aparecer con más datos o con variables de alta dimensión, como la expresión génica.
- Reportar solo el C-index habría ocultado lo más relevante. La calibración, el desempeño por horizonte y por subgrupo cambian la lectura de los resultados.
- Los intervalos de confianza por bootstrap fueron indispensables para no sobreinterpretar diferencias de milésimas.

**Implementación:**
- Exportar los pesos de DeepSurv a NumPy eliminó TensorFlow del contenedor. Esto redujo el tamaño de la imagen y el tiempo de arranque, sin cambiar las predicciones.
- El registro en MLflow, con alias `champion`, métricas y firma, permite saber qué versión está en producción y reproducirla.
- Las pruebas automáticas y las verificaciones de extremo a extremo (el paquete reproduce las métricas registradas) dan confianza en que lo desplegado es lo que se evaluó.

**Recomendaciones para futuros proyectos:**
- Definir desde el charter los criterios de éxito con intervalos de confianza y no solo con valores puntuales.
- Mantener siempre una línea base clásica fuerte: aquí Cox resultó casi tan bueno como la red.
- Evaluar la calibración y los subgrupos antes de elegir el modelo final, no después.

## Impacto del proyecto

El proyecto entrega un flujo completo y reproducible: datos, modelamiento, registro, despliegue y evaluación. El patrocinador puede reutilizarlo con otras cohortes. Desde el punto de vista metodológico, muestra que un modelo de deep learning puede desplegarse con un costo similar al de un modelo clásico, y que su valor debe juzgarse por la calibración y la utilidad de su estratificación, no solo por el C-index.

**Áreas de mejora y oportunidades:**
- **Validación externa** con otra cohorte de cáncer de mama, como TCGA-BRCA, antes de cualquier uso fuera del ámbito académico.
- **Mortalidad específica por cáncer y riesgos competitivos.** METABRIC distingue las muertes por la enfermedad de las muertes por otras causas. Modelarlas por separado, por ejemplo con la versión de riesgos competitivos de DeepHit, mejoraría la discriminación en las pacientes mayores.
- **Recalibración** de las probabilidades, en especial en el grupo intermedio, antes de usarlas como estimaciones absolutas.
- **Variables genómicas**, como la expresión génica, que METABRIC también publica. Es el escenario donde el deep learning tiene más potencial frente a Cox.
- **Monitoreo en producción:** registrar la distribución de las entradas y de los puntajes para detectar cambios en la población atendida.

## Conclusiones

- **DeepSurv es el modelo final** porque obtuvo el mejor C-index e IBS en prueba, la mejor calibración y la mejor discriminación a 10 años. Además se despliega con el mismo costo que Cox. Su ventaja frente a Cox es pequeña y no significativa en las métricas globales.
- **El modelo es útil para estratificar.** Los grupos de riesgo de la API separan a las pacientes con un riesgo hasta 4 veces mayor y con supervivencias a 10 años del 84 %, 57 % y 33 %.
- **El modelo tiene límites claros:** anticipa mal las muertes tempranas, discrimina menos en pacientes de 60 años o más y con ganglios comprometidos, y es optimista en el riesgo intermedio.
- El modelo es una demostración académica. **No debe usarse para decisiones clínicas** sin validación externa y recalibración.

## Agradecimientos

- Al equipo de trabajo, por la colaboración y la revisión cruzada en cada entrega.
- A los docentes y monitores de la materia de Deep Learning de la Universidad Nacional de Colombia, por la guía metodológica y la plantilla TDSP.
- Al consorcio METABRIC y a cBioPortal, por publicar los datos clínicos de la cohorte, y a la comunidad de Kaggle, por facilitar su acceso.

## Reproducción

```bash
python scripts/preprocessing/main.py   # si no existe data/processed/
python scripts/evaluation/main.py
```

Las tablas quedan en `docs/acceptance/results/` y las figuras en `docs/acceptance/figures/`.

## Referencias

- Harrell, F. E. et al. (1982). Evaluating the yield of medical tests. *JAMA*, 247(18), 2543–2546.
- Graf, E., Schmoor, C., Sauerbrei, W. y Schumacher, M. (1999). Assessment and comparison of prognostic classification schemes for survival data. *Statistics in Medicine*, 18, 2529–2545.
- Uno, H., Cai, T., Tian, L. y Wei, L. J. (2007). Evaluating prediction rules for t-year survivors with censored regression models. *Journal of the American Statistical Association*, 102, 527–537.
- Katzman, J. L. et al. (2018). DeepSurv: personalized treatment recommender system using a Cox proportional hazards deep neural network. *BMC Medical Research Methodology*, 18, 24.
- Lee, C. et al. (2018). DeepHit: A deep learning approach to survival analysis with competing risks. *AAAI Conference on Artificial Intelligence*.
- Curtis, C. et al. (2012). The genomic and transcriptomic architecture of 2,000 breast tumours reveals novel subgroups. *Nature*, 486, 346–352.
