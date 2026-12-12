# Análisis de supervivencia en cáncer de mama con deep learning (METABRIC)

Proyecto aplicado de la materia de Deep Learning – Universidad Nacional de Colombia.

Comparamos modelos de deep learning para análisis de supervivencia (**DeepSurv** y **DeepHit**) frente al modelo de riesgos proporcionales de **Cox**, para estimar la curva de supervivencia individual de pacientes con cáncer de mama a partir de variables clínicas, patológicas y de tratamiento del conjunto de datos METABRIC.

## Equipo

- Manuel Esteban Amarillo Giraldo
- Juan David Bonilla Sotelo
- Sergio Alejandro Rubiano Bautista

## Estado del proyecto

| Fase | Contenido | Estado |
| --- | --- | --- |
| 1. Entendimiento del negocio | Project charter, diccionario de datos y código de carga | Completa |
| 2. Datos | Análisis exploratorio, preprocesamiento, definición y resumen de los datos | Completa |
| 3. Modelamiento | Selección de características, líneas base (Kaplan-Meier y Cox), DeepSurv, DeepHit y reportes | En cierre |
| 4. Despliegue | API del modelo final, documentación del despliegue y de la infraestructura | En curso |

## Datos

Usamos la tabla clínica del consorcio **METABRIC** (Molecular Taxonomy of Breast Cancer International Consortium), publicada en [cBioPortal](https://www.cbioportal.org/study/summary?id=brca_metabric) y descargada desde [Kaggle](https://www.kaggle.com/datasets/gunesevitan/breast-cancer-metabric).

- 2.509 pacientes y 34 variables, en formato CSV.
- Variable objetivo: tiempo hasta el evento (`Overall Survival (Months)`) e indicador de muerte o censura (`Overall Survival Status`).
- Los datos **no se suben al repositorio**. El script de carga los descarga automáticamente en `data/raw/`.

El detalle de cada variable está en el [diccionario de datos](docs/data/data_dictionary.md).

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

Los datos (`data/`) y los modelos entrenados (`models/`) no se suben al repositorio: se generan con estos scripts.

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
│   ├── deployment/                      # Despliegue (fase 4)
│   └── acceptance/
├── scripts/
│   ├── data_acquisition/main.py         # Descarga y validación de los datos
│   ├── eda/main.py                      # Análisis exploratorio
│   ├── preprocessing/
│   │   ├── main.py                      # Limpieza, codificación, imputación y partición
│   │   └── feature_selection.py         # Selección de características basada en datos
│   └── training/
│       ├── baseline_models.py           # Kaplan-Meier y Cox L2
│       └── main.py                      # DeepSurv y DeepHit
├── requirements.txt
├── .gitignore
└── README.md
```

La estructura sigue la plantilla [TDSP](https://github.com/mindlab-unal/tdsp_template) del curso.

## Metodología

Seguimos TDSP (Team Data Science Process) en cuatro entregas semanales. Kaplan-Meier y el modelo de Cox con regularización L2 son las líneas base. Las comparamos con DeepSurv, una red neuronal entrenada con la verosimilitud parcial de Cox, y con DeepHit, un modelo de tiempo discreto que no asume riesgos proporcionales. Más detalle en el [project charter](docs/business_understanding/project_charter.md) y en la [comparación de modelos](docs/modeling/deep_learning_comparison.md).

## Referencias

- Curtis, C. et al. (2012). The genomic and transcriptomic architecture of 2,000 breast tumours reveals novel subgroups. *Nature*, 486, 346–352.
- Pereira, B. et al. (2016). The somatic mutation profiles of 2,433 breast cancers refine their genomic and transcriptomic landscapes. *Nature Communications*, 7, 11479.
- Katzman, J. L. et al. (2018). DeepSurv: personalized treatment recommender system using a Cox proportional hazards deep neural network. *BMC Medical Research Methodology*, 18, 24.
- Lee, C. et al. (2018). DeepHit: A deep learning approach to survival analysis with competing risks. *AAAI Conference on Artificial Intelligence*.