# Definición de los datos

## Origen de los datos

Los datos provienen del consorcio **METABRIC** (*Molecular Taxonomy of Breast Cancer International Consortium*), un proyecto conjunto de Canadá y Reino Unido que caracterizó tumores primarios de mama con mediciones clínicas, patológicas y moleculares. Las muestras se obtuvieron en cinco hospitales o centros de investigación de esos dos países.

Los resultados del consorcio se publicaron en Curtis et al. (2012, *Nature*) y la cohorte se amplió en Pereira et al. (2016, *Nature Communications*). Estas publicaciones son la fuente primaria de los datos.

El recorrido de los datos hasta el proyecto es:

1. Hospitales de Reino Unido y Canadá.
2. Consorcio METABRIC (publicaciones de 2012 y 2016).
3. [cBioPortal for Cancer Genomics](https://www.cbioportal.org/study/summary?id=brca_metabric), con el identificador de estudio `brca_metabric`.
4. [Kaggle](https://www.kaggle.com/datasets/gunesevitan/breast-cancer-metabric), dataset `gunesevitan/breast-cancer-metabric`, que es la versión que usa el proyecto.

**Forma de obtención:** los datos se obtienen mediante una conexión directa a Kaggle desde Python con la librería oficial `kagglehub` (complemento `pandas-datasets`), sin descargar archivos manualmente. La función `kagglehub.dataset_load()` con el adaptador `KaggleDatasetAdapter.PANDAS` descarga el archivo `Breast Cancer METABRIC.csv` desde los servidores de Kaggle y lo carga directamente como un `DataFrame` de pandas. El desarrollo se realizó en Google Colab.

**Tipo de datos:** datos estructurados y tabulares de una cohorte clínica observacional con seguimiento a largo plazo. Cada fila es una paciente con cáncer de mama primario. La variable objetivo es de **tiempo hasta el evento** con censura: `Overall Survival (Months)` (tiempo de seguimiento) y `Overall Survival Status` (`Deceased` = evento, `Living` = censura).

**Licencia y versión:** el dataset se publica en Kaggle bajo la licencia *Database: Open Database, Contents: © Original Authors*. La base de datos se rige por la Open Database License (ODbL), que permite usarla, compartirla y adaptarla citando la fuente y manteniendo la misma licencia en las bases de datos derivadas que se publiquen. Los derechos sobre los contenidos siguen siendo de los autores originales: el consorcio METABRIC (Curtis et al., 2012; Pereira et al., 2016). Por eso el proyecto cita las publicaciones originales y no redistribuye los datos: el repositorio no incluye archivos de datos, y cada ejecución los descarga directamente desde Kaggle. Se usa la versión 1 del dataset, y los resultados reportados en `docs/modeling/` corresponden a la ejecución del 10 de diciembre de 2026.

## Especificación de los scripts para la carga de datos

| Script | Función | Entrada | Salida |
| --- | --- | --- | --- |
| [`scripts/data_acquisition/main.py`](../../scripts/data_acquisition/main.py) | Descarga el CSV desde Kaggle con `kagglehub`, valida la estructura (columnas objetivo y `Patient ID` presentes, sin identificadores duplicados), imprime un resumen y guarda el archivo crudo | Kaggle: `gunesevitan/breast-cancer-metabric` / `Breast Cancer METABRIC.csv` | `data/raw/metabric.csv` |
| [`scripts/eda/main.py`](../../scripts/eda/main.py) | Análisis exploratorio (sección 3 del notebook): resumen general, calidad, variable objetivo, Kaplan-Meier, log-rank, Spearman y V de Cramér | `data/raw/metabric.csv` | Figuras en `docs/data/figures/eda/` y resultados en consola |
| [`scripts/preprocessing/main.py`](../../scripts/preprocessing/main.py) | Limpieza, transformación, partición e imputación/escalado (sección 4 del notebook) | `data/raw/metabric.csv` | `data/processed/metabric_{train,val,test}.csv` |

Código de carga utilizado (extraído del notebook):

```python
import kagglehub
from kagglehub import KaggleDatasetAdapter

df = kagglehub.dataset_load(
    KaggleDatasetAdapter.PANDAS,
    "gunesevitan/breast-cancer-metabric",
    "Breast Cancer METABRIC.csv",
)
print(df.shape)  # (2509, 34)
```

Orden de ejecución desde la raíz del repositorio:

```bash
pip install "kagglehub[pandas-datasets]" pandas numpy scikit-learn lifelines matplotlib seaborn scipy
python scripts/data_acquisition/main.py   # descarga -> data/raw/
python scripts/eda/main.py                # análisis exploratorio
python scripts/preprocessing/main.py      # limpieza -> data/processed/
```

## Referencias a rutas o bases de datos origen y destino

| Etapa | Ubicación | Formato | Descripción |
| --- | --- | --- | --- |
| Origen remoto | Kaggle: `gunesevitan/breast-cancer-metabric` | CSV | Archivo `Breast Cancer METABRIC.csv` (~607 KB) |
| Caché local de `kagglehub` | `~/.cache/kagglehub/datasets/gunesevitan/breast-cancer-metabric/versions/1/` | CSV | Copia que crea `kagglehub` automáticamente al descargar |
| Datos crudos | `data/raw/metabric.csv` | CSV | Copia sin modificar del archivo de origen |
| Datos procesados | `data/processed/metabric_train.csv`, `metabric_val.csv`, `metabric_test.csv` | CSV | Conjuntos listos para Cox, DeepSurv y DeepHit |

La carpeta `data/` está excluida del repositorio en `.gitignore`: los datos no se versionan y se regeneran ejecutando los scripts. En el notebook de Colab los procesados se guardan en la carpeta `datos_procesados/`; en el repositorio esa salida corresponde a `data/processed/`.

### Rutas de origen de datos

**Ubicación de los archivos de origen:** el único archivo de origen es `Breast Cancer METABRIC.csv`, del dataset de Kaggle `gunesevitan/breast-cancer-metabric`. No se usan otras fuentes ni datos genómicos o de expresión génica, que quedan fuera del alcance del proyecto.

**Estructura de los archivos de origen:** un archivo CSV con encabezado, **2.509 filas** (una por paciente) y **34 columnas** (10 numéricas `float64` y 24 de texto `object`), que ocupa unos 3,28 MB en memoria. El detalle de cada variable, sus valores y rangos está en el [diccionario de datos](data_dictionary.md).

| # | Columna | Tipo | No nulos |
| --- | --- | --- | --- |
| 0 | Patient ID | object | 2509 |
| 1 | Age at Diagnosis | float64 | 2498 |
| 2 | Type of Breast Surgery | object | 1955 |
| 3 | Cancer Type | object | 2509 |
| 4 | Cancer Type Detailed | object | 2509 |
| 5 | Cellularity | object | 1917 |
| 6 | Chemotherapy | object | 1980 |
| 7 | Pam50 + Claudin-low subtype | object | 1980 |
| 8 | Cohort | float64 | 2498 |
| 9 | ER status measured by IHC | object | 2426 |
| 10 | ER Status | object | 2469 |
| 11 | Neoplasm Histologic Grade | float64 | 2388 |
| 12 | HER2 status measured by SNP6 | object | 1980 |
| 13 | HER2 Status | object | 1980 |
| 14 | Tumor Other Histologic Subtype | object | 2374 |
| 15 | Hormone Therapy | object | 1980 |
| 16 | Inferred Menopausal State | object | 1980 |
| 17 | Integrative Cluster | object | 1980 |
| 18 | Primary Tumor Laterality | object | 1870 |
| 19 | Lymph nodes examined positive | float64 | 2243 |
| 20 | Mutation Count | float64 | 2357 |
| 21 | Nottingham prognostic index | float64 | 2287 |
| 22 | Oncotree Code | object | 2509 |
| 23 | Overall Survival (Months) | float64 | 1981 |
| 24 | Overall Survival Status | object | 1981 |
| 25 | PR Status | object | 1980 |
| 26 | Radio Therapy | object | 1980 |
| 27 | Relapse Free Status (Months) | float64 | 2388 |
| 28 | Relapse Free Status | object | 2488 |
| 29 | Sex | object | 2509 |
| 30 | 3-Gene classifier subtype | object | 1764 |
| 31 | Tumor Size | float64 | 2360 |
| 32 | Tumor Stage | float64 | 1788 |
| 33 | Patient's Vital Status | object | 1980 |

**Procedimientos de transformación y limpieza** (implementados en [`scripts/preprocessing/main.py`](../../scripts/preprocessing/main.py)):

1. **Duplicados:** no hay filas ni `Patient ID` duplicados; el script los verifica y elimina si aparecieran.
2. **Registros sin objetivo:** se eliminan los 528 registros sin `Overall Survival (Months)` u `Overall Survival Status`. El objetivo no se imputa porque inventar un tiempo o un desenlace introduciría información falsa.
3. **Tiempos no positivos:** se elimina 1 registro censurado con tiempo de seguimiento igual a 0 meses. La población queda en **1.980 pacientes** con una tasa de eventos del 57,8 %.
4. **Variable objetivo:** `tiempo` = `Overall Survival (Months)`; `evento` = 1 si `Overall Survival Status` es `Deceased` (muerte por cualquier causa) y 0 si es `Living` (censura).
5. **Eliminación de 14 columnas:** el identificador (`Patient ID`); las variables con fuga de información (`Relapse Free Status`, `Relapse Free Status (Months)`, `Patient's Vital Status`); las dos columnas originales del objetivo; las constantes o administrativas (`Sex`, `Cancer Type`, `Cohort`); y las redundantes identificadas en el EDA (`Oncotree Code`, `Tumor Other Histologic Subtype`, `3-Gene classifier subtype`, `ER status measured by IHC`, `HER2 status measured by SNP6`).
6. **Limpieza de texto y categorías:** se quitan espacios sobrantes y cadenas vacías; el subtipo PAM50 `NC` (no clasificado, 6 casos) se trata como faltante; las categorías de `Cancer Type Detailed` con menos de 30 casos se agrupan en `Other` (44 casos).
7. **Codificación:** 9 variables binarias a 0/1 (tratamientos, receptores ER/PR/HER2, tipo de cirugía, estado menopáusico y lateralidad), con un `assert` que detiene la ejecución ante valores inesperados; `Cellularity` como ordinal (`Low` = 0, `Moderate` = 1, `High` = 2); `Integrative Cluster` como texto nominal.
8. **Asimetría:** se aplica `log1p` a `Tumor Size`, `Lymph nodes examined positive` y `Mutation Count`. No se eliminan atípicos, porque los rangos son clínicamente plausibles y corresponden a las pacientes de mayor riesgo.
9. **Partición:** 70 % entrenamiento (1.386), 15 % validación (297) y 15 % prueba (297), estratificada por `evento` y con `random_state=42`.
10. **Imputación, codificación y escalado** (`ColumnTransformer` ajustado **solo con entrenamiento**):
    - Continuas: mediana + `StandardScaler`.
    - Ordinales (grado, estadio, celularidad): mediana + indicador de faltante + `StandardScaler`.
    - Binarias: moda.
    - Nominales (`Cancer Type Detailed`, PAM50, `Integrative Cluster`): moda + `OneHotEncoder(handle_unknown='ignore')`.
11. **Verificación:** sin faltantes ni infinitos en los tres subconjuntos, con las mismas columnas en todos.

## Base de datos de destino

**Base de datos de destino:** el proyecto **no usa un motor de base de datos**. El destino son archivos CSV planos en `data/processed/`, que se leen directamente con pandas en la fase de modelamiento. El volumen (1.980 pacientes y 42 predictores) cabe en memoria y no requiere un gestor de base de datos.

> **[Completar por el equipo]** Si el curso exige una base de datos de destino (por ejemplo SQLite o una tabla en la nube), indicar aquí cuál se usará; hoy el notebook solo genera archivos CSV.

**Estructura del destino:** tres archivos con la misma estructura de **44 columnas** (42 predictores numéricos + `tiempo` + `evento`):

| Archivo | Filas | Uso |
| --- | --- | --- |
| `metabric_train.csv` | 1.386 | Ajuste de los modelos y de las transformaciones |
| `metabric_val.csv` | 297 | *Early stopping* y selección de hiperparámetros |
| `metabric_test.csv` | 297 | Evaluación final (C-index y Brier Score integrado) |

| Grupo | Columnas | Cantidad | Transformación |
| --- | --- | --- | --- |
| Continuas | `Age at Diagnosis`, `Tumor Size`, `Lymph nodes examined positive`, `Mutation Count`, `Nottingham prognostic index` | 5 | Estandarizadas (las tres asimétricas, después de `log1p`) |
| Ordinales | `Neoplasm Histologic Grade`, `Tumor Stage`, `Cellularity` | 3 | Estandarizadas |
| Indicadores de faltante | `missingindicator_Neoplasm Histologic Grade`, `missingindicator_Tumor Stage`, `missingindicator_Cellularity` | 3 | 0/1, estandarizados junto con las ordinales |
| Binarias | `Chemotherapy`, `Hormone Therapy`, `Radio Therapy`, `ER Status`, `PR Status`, `HER2 Status`, `Type of Breast Surgery`, `Inferred Menopausal State`, `Primary Tumor Laterality` | 9 | 0/1 |
| One-hot `Cancer Type Detailed` | Breast Invasive Ductal Carcinoma, Breast Invasive Lobular Carcinoma, Breast Mixed Ductal and Lobular Carcinoma, Invasive Breast Carcinoma, Other | 5 | 0/1 |
| One-hot PAM50 | Basal, Her2, LumA, LumB, Normal, claudin-low | 6 | 0/1 |
| One-hot `Integrative Cluster` | 1, 2, 3, 4ER+, 4ER-, 5, 6, 7, 8, 9, 10 | 11 | 0/1 |
| Objetivo | `tiempo` (meses, float), `evento` (0/1) | 2 | Sin transformar |

**Procedimientos de carga y transformación en el destino:**

1. `scripts/preprocessing/main.py` aplica la limpieza descrita arriba y une los predictores procesados con `tiempo` y `evento` (`X.join(y)`).
2. Cada subconjunto se escribe con `to_csv(..., index=False)` en `data/processed/`; la carpeta se crea si no existe y los archivos se sobrescriben en cada ejecución.
3. En la fase de modelamiento los CSV se convierten a arreglos NumPy `float32`. Para Cox y DeepSurv el objetivo se empaqueta como `(tiempo, evento)`; para DeepHit el tiempo se discretiza en 20 intervalos por cuantiles de los tiempos de evento de entrenamiento (horizonte en el percentil 95, 231,5 meses) más una clase de cola. Los cortes se calculan solo con entrenamiento y se aplican igual a validación y prueba.
