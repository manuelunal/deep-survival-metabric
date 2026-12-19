# Análisis de supervivencia en cáncer de mama con deep learning (METABRIC)

Proyecto aplicado de la materia de Deep Learning – Universidad Nacional de Colombia.

Comparamos modelos de deep learning para análisis de supervivencia (**DeepSurv** y **DeepHit**) frente al modelo de riesgos proporcionales de **Cox**, para estimar la curva de supervivencia individual de pacientes con cáncer de mama a partir de variables clínicas, patológicas y de tratamiento del conjunto de datos METABRIC. El modelo final se despliega como una API de uso académico.

## Equipo

- Juan David Bonilla Sotelo
- Sergio Alejandro Rubiano Bautista
- Manuel Esteban Amarillo Giraldo

## Estado del proyecto

| Fase | Contenido | Estado |
| --- | --- | --- |
| 1. Entendimiento del negocio | Project charter, diccionario de datos y código de carga | Completa |
| 2. Datos | Análisis exploratorio, preprocesamiento, definición y resumen de los datos | Completa |
| 3. Modelamiento | Selección de características, líneas base (Kaplan-Meier y Cox), DeepSurv, DeepHit y reportes | Completa |
| 4. Despliegue | Registro en MLflow, API del modelo final, Docker, documentación del despliegue y de la infraestructura | Completa |
| 5. Evaluación y cierre | Evaluación del modelo desplegado e informe de salida | Completa |

## Datos

Usamos la tabla clínica del consorcio **METABRIC** (Molecular Taxonomy of Breast Cancer International Consortium), publicada en [cBioPortal](https://www.cbioportal.org/study/summary?id=brca_metabric) y descargada desde [Kaggle](https://www.kaggle.com/datasets/gunesevitan/breast-cancer-metabric).

- 2.509 pacientes y 34 variables, en formato CSV.
- Variable objetivo: tiempo hasta el evento (`Overall Survival (Months)`) e indicador de muerte o censura (`Overall Survival Status`).
- Los datos **no se suben al repositorio**. El script de carga los descarga automáticamente en `data/raw/`.

El detalle de cada variable está en el [diccionario de datos](docs/data/data_dictionary.md).

## Resultados

Métricas en el conjunto de prueba (297 pacientes). C-index: mayor es mejor. IBS (Integrated Brier Score): menor es mejor.

| Modelo | C-index | IBS |
| --- | --- | --- |
| Kaplan-Meier | 0,500 | 0,211 |
| Cox L2 | 0,658 | 0,184 |
| **DeepSurv (modelo final)** | **0,665** | **0,180** |
| DeepHit | 0,652 | 0,189 |

Las diferencias frente a Cox no son estadísticamente significativas (bootstrap pareado, 1.000 remuestreos). El análisis completo está en el [reporte del modelo final](docs/modeling/model_report.md).

La evaluación del modelo desplegado muestra que los tres grupos de riesgo que entrega la API separan bien a las pacientes: su supervivencia a 10 años es del 84 %, 57 % y 33 %. También muestra que DeepSurv está mejor calibrado que Cox y que discrimina mejor a 10 años que a 3. La interpretación completa está en el [informe de salida](docs/acceptance/exit_report.md).

## Cómo ejecutar

Requisitos: Python 3.12, la versión con la que se probó el proyecto.

```bash
conda create -n metabric python=3.12 -y
conda activate metabric
python -m pip install -r requirements.txt
```

Desde la raíz del repositorio, los scripts se ejecutan en este orden:

| Paso | Comando | Resultado |
| --- | --- | --- |
| 1. Carga | `python scripts/data_acquisition/main.py` | Descarga el dataset en `data/raw/` |
| 2. Análisis exploratorio | `python scripts/eda/main.py` | Figuras en `docs/data/figures/eda/` |
| 3. Preprocesamiento | `python scripts/preprocessing/main.py` | Particiones de entrenamiento, validación y prueba en `data/processed/` |
| 4. Selección de características | `python scripts/preprocessing/feature_selection.py` | Resultados en `docs/modeling/results/` y figuras en `docs/modeling/figures/feature_selection/` |
| 5. Líneas base | `python scripts/training/baseline_models.py` | Kaplan-Meier y Cox L2; resultados en `docs/modeling/results/` |
| 6. Deep learning | `python scripts/training/main.py` | DeepSurv y DeepHit comparados con las líneas base; modelos en `models/` |
| 7. Registro del modelo | `python scripts/deployment/registrar_modelo.py` | Modelo final registrado en MLflow y exportado en `models/modelo_final/` |
| 8. Evaluación final | `python scripts/evaluation/main.py` | Evaluación del modelo desplegado; tablas en `docs/acceptance/results/` y figuras en `docs/acceptance/figures/` |

Los datos (`data/`), los modelos intermedios (`models/*.keras`) y el seguimiento local de MLflow (`mlflow.db`, `mlruns/`) no se suben al repositorio: se generan con estos scripts. La excepción es `models/modelo_final/`, el modelo empaquetado que usan la API y la imagen de Docker.

## Despliegue

### Versionamiento con MLflow

`registrar_modelo.py` registra en MLflow los parámetros, las métricas y el modelo empaquetado, lo inscribe en el Model Registry como `metabric-supervivencia` con el alias `champion` y lo exporta a `models/modelo_final/`. Para ver los experimentos y las versiones:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

Luego abrir http://127.0.0.1:5001. Con `--modelo cox` se registra el Cox L2 como una versión adicional.

### API local

```bash
python -m pip install -r scripts/deployment/requirements-api.txt
uvicorn scripts.deployment.api:app --reload
```

La documentación interactiva queda en http://127.0.0.1:8000/docs.

| Endpoint | Descripción |
| --- | --- |
| `GET /salud` | Estado del servicio y del modelo |
| `GET /modelo` | Versión, arquitectura, métricas, variables de entrada y cortes de los grupos de riesgo |
| `POST /predecir` | Predicción para una paciente: puntaje y grupo de riesgo, supervivencia a 12, 36, 60 y 120 meses y mediana de supervivencia. Con `?incluir_curva=true` devuelve la curva de 0 a 240 meses |
| `POST /predecir/lote` | Predicción para 1 a 500 pacientes |

Ejemplo:

```bash
curl -X POST http://127.0.0.1:8000/predecir \
  -H "Content-Type: application/json" \
  -d '{"edad_diagnostico": 58, "ganglios_positivos": 1, "receptor_estrogeno": "Positive"}'
```

Los 20 campos de entrada son opcionales: los que falten se imputan igual que en el entrenamiento. Si se define la variable de entorno `API_KEY`, las predicciones exigen el encabezado `X-API-Key`.

### Docker

```bash
docker build -t metabric-api .
docker run --rm -p 8000:8000 --name metabric-api metabric-api
```

La imagen contiene solo el modelo exportado y el código de la API. No incluye TensorFlow, porque la inferencia se hace con NumPy.

### Pruebas

```bash
python -m pytest scripts/deployment -v
```

El detalle del despliegue está en la [documentación del despliegue](docs/deployment/deploymentdoc.md) y la infraestructura, los costos y el mantenimiento en la [documentación de la infraestructura](docs/deployment/infraestructura.md).

> **Aviso:** la API es una demostración académica. Sus predicciones no deben usarse para decisiones clínicas.

## Estructura del repositorio

```
├── docs/
│   ├── business_understanding/
│   │   └── project_charter.md           # Marco del proyecto
│   ├── data/
│   │   ├── data_dictionary.md           # Diccionario de datos
│   │   ├── data_definition.md           # Definición y transformación de los datos
│   │   ├── data_summary.md              # Resumen del análisis exploratorio
│   │   └── figures/eda/                 # Figuras del EDA
│   ├── modeling/
│   │   ├── feature_engineering.md       # Extracción y selección de características
│   │   ├── baseline_models.md           # Líneas base: Kaplan-Meier y Cox L2
│   │   ├── deep_learning_comparison.md  # DeepSurv y DeepHit frente a las líneas base
│   │   ├── model_report.md              # Modelo final
│   │   ├── results/                     # Métricas en CSV
│   │   └── figures/                     # Figuras del modelamiento
│   ├── deployment/
│   │   ├── deploymentdoc.md             # Documentación del despliegue
│   │   └── infraestructura.md           # Infraestructura, costos y mantenimiento
│   └── acceptance/
│       ├── exit_report.md               # Informe de salida: interpretación de los resultados
│       ├── results/                     # Métricas de la evaluación final en CSV
│       └── figures/                     # Figuras de la evaluación final
├── models/
│   └── modelo_final/                    # Modelo empaquetado con MLflow (lo usan la API y Docker)
├── scripts/
│   ├── data_acquisition/main.py         # Descarga y validación de los datos
│   ├── eda/main.py                      # Análisis exploratorio
│   ├── preprocessing/
│   │   ├── main.py                      # Limpieza, codificación, imputación y partición
│   │   └── feature_selection.py         # Selección de características basada en datos
│   ├── training/
│   │   ├── baseline_models.py           # Kaplan-Meier y Cox L2
│   │   └── main.py                      # DeepSurv y DeepHit
│   ├── evaluation/main.py               # Evaluación del modelo final desplegado
│   └── deployment/
│       ├── registrar_modelo.py          # Registro en MLflow y exportación del modelo
│       ├── modelo_supervivencia.py      # Modelo empaquetado (MLflow pyfunc)
│       ├── esquemas.py                  # Validación de entradas y salidas de la API
│       ├── api.py                       # API REST (FastAPI)
│       ├── test_api.py                  # Pruebas automáticas
│       └── requirements-api.txt         # Dependencias de la API
├── Dockerfile
├── .dockerignore
├── requirements.txt
├── .gitignore
└── README.md
```

La estructura sigue la plantilla [TDSP](https://github.com/mindlab-unal/tdsp_template) del curso.

## Metodología

Seguimos TDSP (Team Data Science Process) en cuatro entregas semanales y una entrega final de evaluación. Kaplan-Meier y el modelo de Cox con regularización L2 son las líneas base. Las comparamos con DeepSurv, una red neuronal entrenada con la verosimilitud parcial de Cox, y con DeepHit, un modelo de tiempo discreto que no asume riesgos proporcionales. Más detalle en el [project charter](docs/business_understanding/project_charter.md) y en la [comparación de modelos](docs/modeling/deep_learning_comparison.md).

## Referencias

- Curtis, C. et al. (2012). The genomic and transcriptomic architecture of 2,000 breast tumours reveals novel subgroups. *Nature*, 486, 346–352.
- Pereira, B. et al. (2016). The somatic mutation profiles of 2,433 breast cancers refine their genomic and transcriptomic landscapes. *Nature Communications*, 7, 11479.
- Katzman, J. L. et al. (2018). DeepSurv: personalized treatment recommender system using a Cox proportional hazards deep neural network. *BMC Medical Research Methodology*, 18, 24.
- Lee, C. et al. (2018). DeepHit: A deep learning approach to survival analysis with competing risks. *AAAI Conference on Artificial Intelligence*.
