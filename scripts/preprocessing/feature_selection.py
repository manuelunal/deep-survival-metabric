"""Selección de características basada en datos (complementa scripts/preprocessing/main.py).

El preprocesamiento elimina 14 columnas por criterio de dominio y del EDA y
deja 42 predictores. Este script verifica esa decisión con tres técnicas de
selección basadas en los datos, todas ajustadas con entrenamiento y evaluadas
en validación (el conjunto de prueba no se usa):

1. Filtro univariado: un Cox por variable original; ranking por C-index.
2. Embebido: Cox con penalización L1 (lasso), que lleva a cero los
   coeficientes de los predictores poco informativos. La penalización se elige
   en validación.
3. Importancia por permutación: caída del C-index de validación de un Cox
   con los 42 predictores al permutar cada variable original.

Al final compara en validación el Cox con los 42 predictores frente a los
subconjuntos que proponen las técnicas, para decidir si conviene reducir la
matriz de entrada.

Las columnas one-hot y los indicadores de faltante se agrupan con su variable
original, de modo que cada técnica evalúa las 20 variables clínicas.

Entrada:  data/processed/metabric_{train,val}.csv
Salida:   docs/modeling/results/seleccion_univariada.csv
          docs/modeling/results/seleccion_l1.csv
          docs/modeling/results/seleccion_permutacion.csv
          docs/modeling/results/seleccion_subconjuntos.csv
          docs/modeling/figures/feature_selection/*.png

Uso (desde la raíz del repositorio):
    pip install pandas numpy lifelines matplotlib
    python scripts/preprocessing/main.py
    python scripts/preprocessing/feature_selection.py
"""

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # guarda las figuras sin abrir ventanas

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index

warnings.filterwarnings("ignore", category=FutureWarning)

RAIZ = Path(__file__).resolve().parents[2]
ENTRADA = RAIZ / "data" / "processed"
RESULTADOS = RAIZ / "docs" / "modeling" / "results"
FIGURAS = RAIZ / "docs" / "modeling" / "figures" / "feature_selection"

TIEMPO, EVENTO = "tiempo", "evento"
SEMILLA = 42

NOMINALES = ["Cancer Type Detailed", "Pam50 + Claudin-low subtype", "Integrative Cluster"]
PREFIJO_FALTANTE = "missingindicator_"

PENALIZACION_UNIVARIADA = 0.01   # resuelve la colinealidad del one-hot completo
PENALIZACION_L2 = 0.001          # la misma del Cox de línea base
PENALIZACIONES_L1 = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]
UMBRAL_CERO = 1e-3               # |beta| menor a esto se considera eliminado por L1
TOLERANCIA_C = 0.005             # diferencia de C-index considerada despreciable
N_PERMUTACIONES = 30
CAIDA_MINIMA = 0.002             # caída mínima del C-index para considerar relevante


def titulo(texto):
    print(f"\n{'=' * 70}\n{texto}\n{'=' * 70}")


def guardar(nombre):
    FIGURAS.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIGURAS / f"{nombre}.png", dpi=120)
    plt.close("all")
    print(f"  Figura: {(FIGURAS / f'{nombre}.png').relative_to(RAIZ)}")


def cargar():
    datos = {}
    for nombre in ["train", "val"]:
        ruta = ENTRADA / f"metabric_{nombre}.csv"
        if not ruta.exists():
            raise FileNotFoundError(
                f"No se encontró {ruta}. Ejecute primero scripts/preprocessing/main.py")
        datos[nombre] = pd.read_csv(ruta)
    print({k: v.shape for k, v in datos.items()})
    return datos["train"], datos["val"]


def agrupar_columnas(columnas):
    """Asocia cada predictor procesado con su variable clínica original."""
    grupos = {}
    for col in columnas:
        if col.startswith(PREFIJO_FALTANTE):
            original = col[len(PREFIJO_FALTANTE):]
        else:
            original = next((n for n in NOMINALES if col.startswith(f"{n}_")), col)
        grupos.setdefault(original, []).append(col)
    return grupos


def ajustar_cox(df, columnas, penalizacion, l1_ratio=0.0):
    cph = CoxPHFitter(penalizer=penalizacion, l1_ratio=l1_ratio)
    cph.fit(df[columnas + [TIEMPO, EVENTO]], duration_col=TIEMPO, event_col=EVENTO)
    return cph


def c_index(cph, df):
    return concordance_index(df[TIEMPO], -cph.predict_partial_hazard(df), df[EVENTO])


# ---------------------------------------------------------------------------
# 1. Filtro univariado
# ---------------------------------------------------------------------------

def filtro_univariado(train, val, grupos):
    titulo("1. Filtro univariado: un Cox por variable original")
    filas = []
    for variable, columnas in grupos.items():
        cph = ajustar_cox(train, columnas, PENALIZACION_UNIVARIADA)
        filas.append({
            "variable": variable, "predictores": len(columnas),
            "c_index_train": c_index(cph, train), "c_index_val": c_index(cph, val),
            "p_razon_verosimilitud": cph.log_likelihood_ratio_test().p_value,
        })
    tabla = (pd.DataFrame(filas).sort_values("c_index_train", ascending=False)
             .reset_index(drop=True))
    tabla.index += 1
    tabla.round(4).to_csv(RESULTADOS / "seleccion_univariada.csv", index_label="ranking")
    print(tabla.round(4).to_string())

    fig, ax = plt.subplots(figsize=(8, 7))
    orden = tabla.iloc[::-1]
    ax.barh(orden["variable"], orden["c_index_train"] - 0.5, left=0.5, color="#4C72B0",
            label="Entrenamiento")
    ax.scatter(orden["c_index_val"], orden["variable"], color="#C44E52", zorder=3,
               label="Validación")
    ax.axvline(0.5, color="grey", ls="--", lw=0.8)
    ax.set_xlabel("C-index del Cox univariado (0,5 = azar)")
    ax.set_title("Filtro univariado: capacidad pronóstica de cada variable")
    ax.tick_params(axis="y", labelsize=8)
    ax.legend()
    guardar("01_filtro_univariado")
    return tabla


# ---------------------------------------------------------------------------
# 2. Selección embebida: Cox con penalización L1
# ---------------------------------------------------------------------------

def seleccion_l1(train, val, columnas, grupos):
    titulo("2. Selección embebida: Cox con penalización L1 (lasso)")
    filas, coeficientes = [], {}
    for pen in PENALIZACIONES_L1:
        cph = ajustar_cox(train, columnas, pen, l1_ratio=1.0)
        activos = cph.params_[cph.params_.abs() >= UMBRAL_CERO].index.tolist()
        variables = [v for v, cols in grupos.items() if set(cols) & set(activos)]
        coeficientes[pen] = cph.params_
        filas.append({"penalizacion": pen, "predictores_activos": len(activos),
                      "variables_activas": len(variables),
                      "c_index_train": c_index(cph, train), "c_index_val": c_index(cph, val)})
        print(f"penalizer={pen:<6} predictores activos: {len(activos):>2} | "
              f"variables: {len(variables):>2} | C-index val: {filas[-1]['c_index_val']:.4f}")
    tabla = pd.DataFrame(filas)
    tabla.round(4).to_csv(RESULTADOS / "seleccion_l1.csv", index=False)

    # Entre las penalizaciones con C-index de validación a menos de TOLERANCIA_C
    # del mejor, se elige la más alta (el modelo más simple).
    mejor = tabla["c_index_val"].max()
    elegida = tabla.loc[tabla["c_index_val"] >= mejor - TOLERANCIA_C, "penalizacion"].max()
    beta = coeficientes[elegida]
    activos = beta[beta.abs() >= UMBRAL_CERO].index.tolist()
    eliminados = [v for v, cols in grupos.items() if not set(cols) & set(activos)]
    print(f"\nPenalización elegida: {elegida} ({len(activos)} de {len(columnas)} predictores)")
    print("Variables eliminadas por completo:", eliminados if eliminados else "ninguna")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(tabla["predictores_activos"], tabla["c_index_val"], "o-", color="#4C72B0")
    for _, f in tabla.iterrows():
        ax.annotate(f"{f['penalizacion']:g}", (f["predictores_activos"], f["c_index_val"]),
                    textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    sel = tabla[tabla["penalizacion"] == elegida].iloc[0]
    ax.scatter(sel["predictores_activos"], sel["c_index_val"], s=150, facecolor="none",
               edgecolor="#C44E52", linewidth=2, label=f"Elegida (penalizer={elegida:g})")
    ax.set_xlabel("Predictores con coeficiente distinto de cero")
    ax.set_ylabel("C-index en validación")
    ax.set_title("Cox L1: desempeño frente a número de predictores")
    ax.legend()
    guardar("02_cox_l1")
    return elegida, activos, eliminados


# ---------------------------------------------------------------------------
# 3. Importancia por permutación
# ---------------------------------------------------------------------------

def importancia_permutacion(train, val, columnas, grupos):
    titulo("3. Importancia por permutación (Cox L2 con los 42 predictores)")
    cph = ajustar_cox(train, columnas, PENALIZACION_L2)
    base = c_index(cph, val)
    print(f"C-index de validación sin permutar: {base:.4f}")

    rng = np.random.default_rng(SEMILLA)
    filas = []
    for variable, cols in grupos.items():
        caidas = []
        for _ in range(N_PERMUTACIONES):
            permutado = val.copy()
            # Se permutan juntas todas las columnas de la variable (p. ej. su one-hot).
            permutado[cols] = val[cols].values[rng.permutation(len(val))]
            caidas.append(base - c_index(cph, permutado))
        filas.append({"variable": variable, "caida_c_index_media": np.mean(caidas),
                      "caida_c_index_de": np.std(caidas, ddof=1)})
    tabla = (pd.DataFrame(filas).sort_values("caida_c_index_media", ascending=False)
             .reset_index(drop=True))
    tabla.index += 1
    # Relevante si la caída media supera dos errores estándar de las permutaciones
    # y además es de al menos CAIDA_MINIMA (descarta efectos prácticamente nulos).
    umbral = np.maximum(2 * tabla["caida_c_index_de"] / np.sqrt(N_PERMUTACIONES), CAIDA_MINIMA)
    tabla["relevante"] = tabla["caida_c_index_media"] >= umbral
    tabla.round(4).to_csv(RESULTADOS / "seleccion_permutacion.csv", index_label="ranking")
    print(tabla.round(4).to_string())

    fig, ax = plt.subplots(figsize=(8, 7))
    orden = tabla.iloc[::-1]
    colores = np.where(orden["relevante"], "#4C72B0", "#BBBBBB")
    ax.barh(orden["variable"], orden["caida_c_index_media"], xerr=orden["caida_c_index_de"],
            color=colores, capsize=2)
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("Caída del C-index de validación al permutar la variable")
    ax.set_title(f"Importancia por permutación ({N_PERMUTACIONES} repeticiones)")
    ax.tick_params(axis="y", labelsize=8)
    guardar("03_importancia_permutacion")
    return base, tabla


# ---------------------------------------------------------------------------
# 4. Comparación de subconjuntos
# ---------------------------------------------------------------------------

def comparar_subconjuntos(train, val, columnas, grupos, activos_l1, tabla_perm):
    titulo("4. Comparación en validación: 42 predictores frente a subconjuntos")
    relevantes = tabla_perm.loc[tabla_perm["relevante"], "variable"].tolist()
    subconjuntos = {
        "Todos los predictores": columnas,
        "Seleccionados por L1": activos_l1,
        "Variables relevantes por permutación": [c for v in relevantes for c in grupos[v]],
    }
    filas = []
    for nombre, cols in subconjuntos.items():
        cph = ajustar_cox(train, cols, PENALIZACION_L2)
        filas.append({"subconjunto": nombre, "predictores": len(cols),
                      "c_index_train": c_index(cph, train), "c_index_val": c_index(cph, val)})
    tabla = pd.DataFrame(filas)
    tabla["diferencia_vs_todos"] = tabla["c_index_val"] - tabla.loc[0, "c_index_val"]
    tabla.round(4).to_csv(RESULTADOS / "seleccion_subconjuntos.csv", index=False)
    print(tabla.round(4).to_string(index=False))

    mejora = tabla["diferencia_vs_todos"].iloc[1:].max()
    if mejora > TOLERANCIA_C:
        print(f"\nDecisión: un subconjunto mejora el C-index de validación en {mejora:.4f}; "
              "conviene evaluarlo también en DeepSurv y DeepHit.")
    else:
        print(f"\nDecisión: ningún subconjunto mejora en más de {TOLERANCIA_C} el C-index de "
              "validación. Se conservan los 42 predictores.")
    return tabla


def formato(valor):
    if isinstance(valor, (bool, np.bool_)):
        return "Sí" if valor else "No"
    if isinstance(valor, (float, np.floating)):
        return f"{round(float(valor), 3) + 0.0:.3f}".replace(".", ",")
    return str(valor)


def tabla_markdown(df, columnas):
    filas = ["| " + " | ".join(columnas) + " |", "| " + " | ".join("---" for _ in columnas) + " |"]
    for _, f in df.iterrows():
        filas.append("| " + " | ".join(formato(f[c]) for c in columnas) + " |")
    return "\n".join(filas)


def main():
    train, val = cargar()
    columnas = [c for c in train.columns if c not in (TIEMPO, EVENTO)]
    grupos = agrupar_columnas(columnas)
    print(f"{len(columnas)} predictores agrupados en {len(grupos)} variables originales")
    RESULTADOS.mkdir(parents=True, exist_ok=True)

    univariada = filtro_univariado(train, val, grupos)
    pen_l1, activos_l1, eliminados_l1 = seleccion_l1(train, val, columnas, grupos)
    _, permutacion = importancia_permutacion(train, val, columnas, grupos)
    subconjuntos = comparar_subconjuntos(train, val, columnas, grupos, activos_l1, permutacion)

    titulo("Tablas para docs/modeling/feature_engineering.md")
    print(tabla_markdown(univariada.reset_index(names="ranking"),
                         ["ranking", "variable", "c_index_train", "c_index_val"]))
    print()
    print(tabla_markdown(permutacion.reset_index(names="ranking"),
                         ["ranking", "variable", "caida_c_index_media", "caida_c_index_de",
                          "relevante"]))
    print()
    print(tabla_markdown(subconjuntos, ["subconjunto", "predictores", "c_index_val",
                                        "diferencia_vs_todos"]))
    print(f"\nL1: penalizer = {pen_l1}; {len(activos_l1)} predictores activos; "
          f"variables eliminadas = {eliminados_l1}")


if __name__ == "__main__":
    main()
