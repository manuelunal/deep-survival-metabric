"""Preprocesamiento del conjunto de datos METABRIC.

Reproduce la sección 4 (Limpieza de los datos) del notebook del proyecto:

1. Elimina duplicados, registros sin variable objetivo y tiempos <= 0.
2. Construye el objetivo de supervivencia: `tiempo` (meses) y `evento`
   (1 = muerte por cualquier causa, 0 = censura).
3. Elimina 14 columnas: identificador, fuga de información, constantes o
   administrativas y redundantes (sección 3.4 del EDA).
4. Limpia texto, trata el PAM50 `NC` como faltante y agrupa las categorías
   raras de `Cancer Type Detailed` en `Other`.
5. Codifica 9 variables binarias (0/1) y la celularidad como ordinal.
6. Aplica log1p a las tres variables numéricas más asimétricas.
7. Divide en entrenamiento, validación y prueba (70/15/15) estratificando por
   evento, con semilla 42.
8. Imputa, codifica (one-hot) y escala con parámetros ajustados solo en
   entrenamiento.
9. Verifica el resultado y guarda los tres subconjuntos en data/processed/.

Entrada:  data/raw/metabric.csv (generado por scripts/data_acquisition/main.py)
Salida:   data/processed/metabric_{train,val,test}.csv

Uso (desde la raíz del repositorio):
    pip install pandas numpy scikit-learn
    python scripts/data_acquisition/main.py
    python scripts/preprocessing/main.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAIZ = Path(__file__).resolve().parents[2]
ENTRADA = RAIZ / "data" / "raw" / "metabric.csv"
SALIDA = RAIZ / "data" / "processed"

SEMILLA = 42
TIEMPO, ESTADO = "Overall Survival (Months)", "Overall Survival Status"
MIN_CASOS = 30  # categorías de Cancer Type Detailed con menos casos -> 'Other'

VARS_EXCLUIR = {
    # Identificador
    "Patient ID": "Identificador",
    # Fuga de información
    "Relapse Free Status": "Fuga de información",
    "Relapse Free Status (Months)": "Fuga de información",
    "Patient's Vital Status": "Fuga de información (otra codificación del evento)",
    TIEMPO: "Reemplazada por la columna tiempo",
    ESTADO: "Reemplazada por la columna evento",
    # Constantes o administrativas
    "Sex": "Prácticamente constante",
    "Cancer Type": "Prácticamente constante",
    "Cohort": "Variable administrativa",
    # Redundantes (sección 3.4 del EDA)
    "Oncotree Code": "Redundante con Cancer Type Detailed (V = 1,00)",
    "Tumor Other Histologic Subtype": "Redundante con Cancer Type Detailed (V = 1,00)",
    "3-Gene classifier subtype": "Redundante con ER Status (V = 0,82)",
    "ER status measured by IHC": "Redundante con ER Status (V = 0,81)",
    "HER2 status measured by SNP6": "Redundante con HER2 Status (V = 0,70) y genómica",
}

MAPAS_BINARIOS = {
    "Chemotherapy": {"No": 0, "Yes": 1},
    "Hormone Therapy": {"No": 0, "Yes": 1},
    "Radio Therapy": {"No": 0, "Yes": 1},
    "ER Status": {"Negative": 0, "Positive": 1},
    "PR Status": {"Negative": 0, "Positive": 1},
    "HER2 Status": {"Negative": 0, "Positive": 1},
    "Type of Breast Surgery": {"Breast Conserving": 0, "Mastectomy": 1},
    "Inferred Menopausal State": {"Pre": 0, "Post": 1},
    "Primary Tumor Laterality": {"Left": 0, "Right": 1},
}
MAPA_CELULARIDAD = {"Low": 0, "Moderate": 1, "High": 2}

NUM_SESGADAS = ["Tumor Size", "Lymph nodes examined positive", "Mutation Count"]

COL_CONTINUAS = ["Age at Diagnosis", "Tumor Size", "Lymph nodes examined positive",
                 "Mutation Count", "Nottingham prognostic index"]
COL_ORDINALES = ["Neoplasm Histologic Grade", "Tumor Stage", "Cellularity"]
COL_BINARIAS = list(MAPAS_BINARIOS)
COL_NOMINALES = ["Cancer Type Detailed", "Pam50 + Claudin-low subtype", "Integrative Cluster"]


def cargar(ruta=ENTRADA):
    """Lee el CSV crudo guardado por el script de adquisición."""
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontró {ruta}. Ejecute primero scripts/data_acquisition/main.py")
    return pd.read_csv(ruta)


def filtrar_registros(df):
    """4.1 Duplicados, registros sin objetivo y tiempos no positivos."""
    df = df.copy()
    n_inicial = len(df)

    print("Filas duplicadas:", df.duplicated().sum())
    print("Patient ID duplicados:", df["Patient ID"].duplicated().sum())
    df = df.drop_duplicates(subset="Patient ID")

    df = df.dropna(subset=[TIEMPO, ESTADO])
    print("Registros sin objetivo eliminados:", n_inicial - len(df))

    print("Registros con tiempo <= 0:", (df[TIEMPO] <= 0).sum())
    df = df[df[TIEMPO] > 0]

    # Objetivo: tiempo y evento (1 = muerte por cualquier causa, 0 = censura)
    df["tiempo"] = df[TIEMPO]
    df["evento"] = (df[ESTADO] == "Deceased").astype(int)

    print(f"Registros finales: {len(df)} de {n_inicial}")
    print(f"Tasa de eventos: {df['evento'].mean():.1%}")
    return df


def eliminar_variables(df):
    """4.2 Elimina identificador, fuga de información, constantes y redundantes."""
    for col in ["Sex", "Cancer Type"]:
        print(col, df[col].value_counts().to_dict())
    df = df.drop(columns=list(VARS_EXCLUIR))
    print(f"Variables eliminadas: {len(VARS_EXCLUIR)} | Dimensiones: {df.shape}")
    return df


def limpiar_categorias(df):
    """4.3 Espacios, valores vacíos, PAM50 'NC' y categorías raras."""
    df = df.copy()
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip().replace("", np.nan)

    print("PAM50 'NC':", (df["Pam50 + Claudin-low subtype"] == "NC").sum())
    df["Pam50 + Claudin-low subtype"] = df["Pam50 + Claudin-low subtype"].replace("NC", np.nan)

    conteo = df["Cancer Type Detailed"].value_counts()
    raras = conteo[conteo < MIN_CASOS].index
    print("Categorías agrupadas en 'Other':", conteo[raras].to_dict())
    df["Cancer Type Detailed"] = df["Cancer Type Detailed"].replace(dict.fromkeys(raras, "Other"))
    return df


def codificar(df):
    """4.4 Binarias a 0/1 y celularidad como ordinal."""
    df = df.copy()
    for col, mapa in MAPAS_BINARIOS.items():
        valores = set(df[col].dropna().str.title().unique())
        assert valores <= set(mapa), f"{col}: valores inesperados {valores - set(mapa)}"
        df[col] = df[col].str.title().map(mapa)

    df["Cellularity"] = df["Cellularity"].map(MAPA_CELULARIDAD)
    # Integrative Cluster es nominal: valores como '4ER+' y '4ER-' no son números
    df["Integrative Cluster"] = df["Integrative Cluster"].astype(str).replace("nan", np.nan)
    return df


def transformar_sesgadas(df):
    """4.5 log1p a las variables más asimétricas (no se eliminan atípicos)."""
    df = df.copy()
    for col in NUM_SESGADAS:
        q1, q3 = df[col].quantile([0.25, 0.75])
        lim = q3 + 1.5 * (q3 - q1)
        atipicos, antes = (df[col] > lim).sum(), df[col].skew()
        df[col] = np.log1p(df[col])
        print(f"{col:<32} atípicos: {atipicos:>4} | "
              f"asimetría {antes:.2f} -> {df[col].skew():.2f}")
    return df


def particionar(df):
    """4.6 Partición 70/15/15 estratificada por evento."""
    X = df.drop(columns=["tiempo", "evento"])
    y = df[["tiempo", "evento"]]
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y["evento"], random_state=SEMILLA)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp["evento"], random_state=SEMILLA)

    for nombre, yp in [("Entrenamiento", y_train), ("Validación", y_val), ("Prueba", y_test)]:
        print(f"{nombre:<14} pacientes: {len(yp):>5} | eventos: {yp['evento'].mean():.1%} | "
              f"mediana seguimiento: {yp['tiempo'].median():.1f} meses")
    return X_train, X_val, X_test, y_train, y_val, y_test


def construir_preprocesador():
    """4.7 Imputación, codificación one-hot y escalado."""
    return ColumnTransformer([
        # Continuas: mediana + estandarización
        ("cont", Pipeline([("imp", SimpleImputer(strategy="median")),
                           ("esc", StandardScaler())]), COL_CONTINUAS),
        # Ordinales: mediana + indicador de faltante + estandarización
        ("ord", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                          ("esc", StandardScaler())]), COL_ORDINALES),
        # Binarias: moda, se mantienen en 0/1
        ("bin", SimpleImputer(strategy="most_frequent"), COL_BINARIAS),
        # Nominales: moda + one-hot
        ("nom", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
         COL_NOMINALES),
    ], verbose_feature_names_out=False).set_output(transform="pandas")


def verificar(subconjuntos):
    """4.8 Sin faltantes ni infinitos y mismas columnas en los tres subconjuntos."""
    for nombre, Xp in subconjuntos.items():
        assert Xp.isna().sum().sum() == 0, f"{nombre}: quedan faltantes"
        assert np.isfinite(Xp.values).all(), f"{nombre}: valores infinitos"
    columnas = [list(Xp.columns) for Xp in subconjuntos.values()]
    assert all(c == columnas[0] for c in columnas), "Las columnas no coinciden"
    print("Sin valores faltantes ni infinitos; columnas iguales en los tres subconjuntos.")


def main():
    df = cargar()
    df = filtrar_registros(df)
    df = eliminar_variables(df)
    df = limpiar_categorias(df)
    df = codificar(df)
    df = transformar_sesgadas(df)

    X_train, X_val, X_test, y_train, y_val, y_test = particionar(df)
    assert set(COL_CONTINUAS + COL_ORDINALES + COL_BINARIAS + COL_NOMINALES) == set(X_train.columns)

    # Se ajusta SOLO con entrenamiento y se aplica a los tres subconjuntos
    preprocesador = construir_preprocesador()
    X_train_p = preprocesador.fit_transform(X_train)
    X_val_p = preprocesador.transform(X_val)
    X_test_p = preprocesador.transform(X_test)

    subconjuntos = {"train": X_train_p, "val": X_val_p, "test": X_test_p}
    verificar(subconjuntos)
    print(f"Predictores finales: {X_train_p.shape[1]}")

    SALIDA.mkdir(parents=True, exist_ok=True)
    for nombre, Xp, yp in [("train", X_train_p, y_train), ("val", X_val_p, y_val),
                           ("test", X_test_p, y_test)]:
        ruta = SALIDA / f"metabric_{nombre}.csv"
        Xp.join(yp).to_csv(ruta, index=False)
        print(f"Guardado: {ruta.relative_to(RAIZ)} {Xp.shape}")


if __name__ == "__main__":
    main()
