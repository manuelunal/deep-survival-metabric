"""Análisis exploratorio del conjunto de datos METABRIC.

Reproduce la sección 3 (Análisis exploratorio de los datos) del notebook:

3.1 Resumen general: dimensiones, tipos y tamaño en memoria.
3.2 Calidad de los datos: porcentaje de faltantes por variable y registros
    con variable objetivo disponible.
3.3 Tipos de variables: variable objetivo (tiempo, evento), tasa de censura,
    curva de Kaplan-Meier, distribución de variables numéricas y categóricas,
    curvas por subgrupo y prueba log-rank.
3.4 Relación entre variables: correlación de Spearman (numéricas) y
    V de Cramér (pares categóricos potencialmente redundantes).

Las figuras se guardan en docs/data/figures/eda/ y los resultados numéricos
se imprimen en consola.

Entrada:  data/raw/metabric.csv (generado por scripts/data_acquisition/main.py)

Uso (desde la raíz del repositorio):
    pip install pandas numpy matplotlib seaborn lifelines scipy
    python scripts/data_acquisition/main.py
    python scripts/eda/main.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # guarda las figuras sin abrir ventanas

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test
from scipy.stats import chi2_contingency

RAIZ = Path(__file__).resolve().parents[2]
ENTRADA = RAIZ / "data" / "raw" / "metabric.csv"
FIGURAS = RAIZ / "docs" / "data" / "figures" / "eda"

TIEMPO, ESTADO = "Overall Survival (Months)", "Overall Survival Status"

NUM_COLS = ["Age at Diagnosis", "Tumor Size", "Lymph nodes examined positive",
            "Mutation Count", "Nottingham prognostic index", "Neoplasm Histologic Grade",
            "Tumor Stage"]
CAT_COLS = ["Type of Breast Surgery", "Cancer Type Detailed", "Cellularity", "Chemotherapy",
            "Pam50 + Claudin-low subtype", "ER Status", "PR Status", "HER2 Status",
            "Hormone Therapy", "Radio Therapy", "Inferred Menopausal State",
            "Integrative Cluster", "Primary Tumor Laterality", "3-Gene classifier subtype"]

PARES_CATEGORICOS = [
    ("ER Status", "ER status measured by IHC"),
    ("HER2 Status", "HER2 status measured by SNP6"),
    ("Cancer Type Detailed", "Oncotree Code"),
    ("Cancer Type Detailed", "Tumor Other Histologic Subtype"),
    ("3-Gene classifier subtype", "ER Status"),
    ("Pam50 + Claudin-low subtype", "ER Status"),
]


def guardar(nombre):
    FIGURAS.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIGURAS / f"{nombre}.png", dpi=120)
    plt.close("all")
    print(f"  Figura: {(FIGURAS / f'{nombre}.png').relative_to(RAIZ)}")


def titulo(texto):
    print(f"\n{'=' * 70}\n{texto}\n{'=' * 70}")


def resumen_general(df):
    """3.1 Dimensiones, tipos y tamaño en memoria."""
    titulo("3.1 Resumen general")
    print("Dimensiones:", df.shape)
    print(f"Tamaño en memoria: {df.memory_usage(deep=True).sum() / 1024 ** 2:.2f} MB")
    print("Tipos de dato:", df.dtypes.value_counts().to_dict())


def calidad_datos(df):
    """3.2 Faltantes por variable y registros con objetivo disponible."""
    titulo("3.2 Calidad de los datos")
    faltantes = (df.isnull().mean() * 100).sort_values()
    faltantes = faltantes[faltantes > 0]
    print(faltantes.sort_values(ascending=False).round(2).to_string())

    plt.figure(figsize=(10, 8))
    faltantes.plot(kind="barh", color="steelblue")
    plt.xlabel("Porcentaje de valores faltantes (%)")
    plt.ylabel("Variables")
    plt.title("Porcentaje de valores faltantes - METABRIC")
    guardar("01_faltantes")

    con_objetivo = df[[TIEMPO, ESTADO]].dropna().shape[0]
    print(f"Registros con tiempo y estado de supervivencia: {con_objetivo} de {len(df)}")


def variable_objetivo(df):
    """3.3 Objetivo de supervivencia: eventos, censura y Kaplan-Meier."""
    titulo("3.3 Variable objetivo")
    df_obj = df.dropna(subset=[TIEMPO, ESTADO]).copy()
    df_obj["evento"] = (df_obj[ESTADO] == "Deceased").astype(int)

    print(df_obj["evento"].value_counts().to_string())
    print(f"Tasa de eventos: {df_obj['evento'].mean():.1%}")
    print(f"Tasa de censura: {1 - df_obj['evento'].mean():.1%}")
    print(df_obj.groupby("evento")[TIEMPO].describe().round(1))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(data=df_obj, x=TIEMPO, hue="evento", bins=40, multiple="stack", ax=axes[0])
    axes[0].set_title("Tiempo de seguimiento por estado")
    kmf = KaplanMeierFitter()
    kmf.fit(df_obj[TIEMPO], df_obj["evento"], label="Cohorte completa")
    kmf.plot_survival_function(ax=axes[1])
    axes[1].set_title("Curva de supervivencia de Kaplan-Meier")
    axes[1].set_xlabel("Meses")
    axes[1].set_ylabel("Probabilidad de supervivencia")
    guardar("02_objetivo_kaplan_meier")
    print(f"Mediana de supervivencia: {kmf.median_survival_time_:.1f} meses")

    # Causa de muerte (justifica el evento 'muerte por cualquier causa')
    print(pd.crosstab(df_obj[ESTADO], df_obj["Patient's Vital Status"]))
    return df_obj


def variables_predictoras(df_obj):
    """3.3 Distribución de variables numéricas y categóricas."""
    titulo("3.3 Variables numéricas y categóricas")
    print(df_obj[NUM_COLS].describe().T.round(2).to_string())

    df_obj[NUM_COLS].hist(bins=30, figsize=(14, 8), layout=(2, 4))
    plt.suptitle("Distribución de variables numéricas")
    guardar("03_numericas")

    fig, axes = plt.subplots(4, 4, figsize=(18, 16))
    for ax, col in zip(axes.ravel(), CAT_COLS):
        df_obj[col].value_counts().plot.barh(ax=ax, color="#4C72B0")
        ax.set_title(col, fontsize=10)
    for ax in axes.ravel()[len(CAT_COLS):]:
        ax.axis("off")
    guardar("04_categoricas")


def supervivencia_subgrupos(df_obj):
    """3.3 Curvas de Kaplan-Meier por subgrupo y prueba log-rank."""
    titulo("3.3 Supervivencia por subgrupos")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, col in zip(axes, ["Pam50 + Claudin-low subtype", "ER Status",
                              "Neoplasm Histologic Grade"]):
        for grupo, sub in df_obj.dropna(subset=[col]).groupby(col):
            KaplanMeierFitter().fit(sub[TIEMPO], sub["evento"], label=str(grupo)) \
                .plot_survival_function(ax=ax, ci_show=False)
        ax.set_title(col)
    guardar("05_kaplan_meier_subgrupos")

    for col in ["Pam50 + Claudin-low subtype", "ER Status", "Neoplasm Histologic Grade",
                "Chemotherapy", "Hormone Therapy", "Radio Therapy"]:
        d = df_obj.dropna(subset=[col])
        p = multivariate_logrank_test(d[TIEMPO], d[col], d["evento"]).p_value
        print(f"{col:<30} p-valor log-rank: {p:.4g}")


def cramers_v(x, y):
    tabla = pd.crosstab(x, y)
    chi2 = chi2_contingency(tabla)[0]
    n = tabla.values.sum()
    r, k = tabla.shape
    return np.sqrt(chi2 / (n * (min(r, k) - 1)))


def relacion_variables(df_obj):
    """3.4 Spearman entre numéricas y V de Cramér entre categóricas."""
    titulo("3.4 Relación entre variables")
    corr = df_obj[NUM_COLS].corr(method="spearman")
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlación de Spearman entre variables numéricas")
    guardar("06_correlacion_spearman")

    for a, b in PARES_CATEGORICOS:
        d = df_obj[[a, b]].dropna()
        print(f"{a:<30} vs {b:<32} V de Cramér = {cramers_v(d[a], d[b]):.2f}")


def main():
    if not ENTRADA.exists():
        raise FileNotFoundError(
            f"No se encontró {ENTRADA}. Ejecute primero scripts/data_acquisition/main.py")
    df = pd.read_csv(ENTRADA)

    resumen_general(df)
    calidad_datos(df)
    df_obj = variable_objetivo(df)
    variables_predictoras(df_obj)
    supervivencia_subgrupos(df_obj)
    relacion_variables(df_obj)


if __name__ == "__main__":
    main()
