"""Modelos de línea base para el análisis de supervivencia en METABRIC.

1. Kaplan-Meier (estimador descriptivo, sin covariables):
   - Curva de la cohorte de entrenamiento con intervalo de confianza del 95 %.
   - Mediana de supervivencia y supervivencia a 5, 10 y 15 años.
   - Comparación de las curvas de entrenamiento, validación y prueba
     (log-rank) para confirmar que la partición es homogénea.
   - Sirve como modelo nulo: predice la misma curva para todas las pacientes.

2. Cox de riesgos proporcionales con regularización L2 (referencia estadística):
   - El coeficiente de penalización se elige en validación por C-index.
   - Se reajusta con el valor elegido y se evalúa una sola vez en prueba.
   - Reporta los hazard ratios y la prueba de riesgos proporcionales
     (residuos de Schoenfeld).

Métricas en prueba: C-index de Harrell y Brier Score integrado (IBS) con
ponderación por probabilidad inversa de censura (IPCW).

Entrada:  data/processed/metabric_{train,val,test}.csv
          (generados por scripts/preprocessing/main.py)
Salida:   docs/modeling/figures/baseline/*.png
          docs/modeling/results/baseline_metrics.csv
          docs/modeling/results/cox_hazard_ratios.csv
          docs/modeling/results/cox_ph_test.csv
          docs/modeling/results/km_supervivencia.csv
          docs/modeling/results/cox_seleccion_penalizacion.csv

Uso (desde la raíz del repositorio):
    pip install pandas numpy lifelines matplotlib
    python scripts/preprocessing/main.py
    python scripts/training/baseline_models.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # guarda las figuras sin abrir ventanas

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test, proportional_hazard_test
from lifelines.utils import concordance_index

RAIZ = Path(__file__).resolve().parents[2]
ENTRADA = RAIZ / "data" / "processed"
FIGURAS = RAIZ / "docs" / "modeling" / "figures" / "baseline"
RESULTADOS = RAIZ / "docs" / "modeling" / "results"

TIEMPO, EVENTO = "tiempo", "evento"
PENALIZACIONES = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0]  # L2 (l1_ratio = 0)
HORIZONTES = [60, 120, 180]  # meses: 5, 10 y 15 años
N_TIEMPOS_IBS = 100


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
    for nombre in ["train", "val", "test"]:
        ruta = ENTRADA / f"metabric_{nombre}.csv"
        if not ruta.exists():
            raise FileNotFoundError(
                f"No se encontró {ruta}. Ejecute primero scripts/preprocessing/main.py")
        datos[nombre] = pd.read_csv(ruta)
    print({k: v.shape for k, v in datos.items()})
    return datos


# --------------------------------------------------------------------------
# Métricas
# --------------------------------------------------------------------------

def malla_tiempos(train, test):
    """Tiempos para el IBS: de p10 a p90 de los tiempos de prueba (sin superar el
    máximo observado en entrenamiento, donde la censura deja de estar estimada)."""
    t_min, t_max = np.percentile(test[TIEMPO], [10, 90])
    t_max = min(t_max, train[TIEMPO].max() * 0.99)
    return np.linspace(t_min, t_max, N_TIEMPOS_IBS)


def brier_ipcw(train, test, surv, tiempos):
    """Brier Score con IPCW (Graf et al., 1999) en cada tiempo de la malla.

    surv: matriz (n_pacientes_prueba, n_tiempos) con S(t | x_i).
    La distribución de la censura G(t) se estima con Kaplan-Meier en entrenamiento.
    """
    kmf_c = KaplanMeierFitter().fit(train[TIEMPO], 1 - train[EVENTO])
    G = lambda t: np.clip(kmf_c.survival_function_at_times(t).values, 1e-8, None)

    T, E = test[TIEMPO].values, test[EVENTO].values
    G_Ti = G(T - 1e-8)  # G(T_i^-)
    scores = []
    for j, t in enumerate(tiempos):
        s = surv[:, j]
        murio_antes = (T <= t) & (E == 1)
        sigue_vivo = T > t
        bs = (murio_antes * s ** 2 / G_Ti + sigue_vivo * (1 - s) ** 2 / G(np.array([t]))[0])
        scores.append(bs.mean())
    return np.array(scores)


def ibs(tiempos, brier):
    return np.trapezoid(brier, tiempos) / (tiempos[-1] - tiempos[0])


# --------------------------------------------------------------------------
# Kaplan-Meier
# --------------------------------------------------------------------------

def kaplan_meier(datos):
    """Estimador descriptivo de la cohorte y comparación de las particiones."""
    titulo("Kaplan-Meier (estimador descriptivo)")
    train = datos["train"]
    kmf = KaplanMeierFitter().fit(train[TIEMPO], train[EVENTO], label="Entrenamiento")

    print(f"Mediana de supervivencia (entrenamiento): {kmf.median_survival_time_:.1f} meses")
    ic = kmf.confidence_interval_survival_function_
    filas = []
    for h in HORIZONTES:
        s = kmf.survival_function_at_times(h).iloc[0]
        inf = np.interp(h, ic.index, ic.iloc[:, 0])
        sup = np.interp(h, ic.index, ic.iloc[:, 1])
        en_riesgo = (train[TIEMPO] >= h).sum()
        filas.append({"meses": h, "supervivencia": round(s, 3),
                      "ic95_inf": round(inf, 3), "ic95_sup": round(sup, 3),
                      "en_riesgo": en_riesgo})
        print(f"S({h} meses) = {s:.3f} (IC 95 %: {inf:.3f}-{sup:.3f}) | en riesgo: {en_riesgo}")
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(filas).to_csv(RESULTADOS / "km_supervivencia.csv", index=False)

    # Curva de la cohorte de entrenamiento con IC 95 %
    fig, ax = plt.subplots(figsize=(8, 5))
    kmf.plot_survival_function(ax=ax, at_risk_counts=False)
    ax.axhline(0.5, ls="--", c="grey", lw=0.8)
    ax.set_xlabel("Meses desde el diagnóstico")
    ax.set_ylabel("Probabilidad de supervivencia")
    ax.set_title("Kaplan-Meier - cohorte de entrenamiento (IC 95 %)")
    guardar("01_km_entrenamiento")

    # Comparación de particiones
    fig, ax = plt.subplots(figsize=(8, 5))
    for nombre, etiqueta in [("train", "Entrenamiento"), ("val", "Validación"),
                             ("test", "Prueba")]:
        d = datos[nombre]
        KaplanMeierFitter().fit(d[TIEMPO], d[EVENTO], label=etiqueta) \
            .plot_survival_function(ax=ax, ci_show=False)
    ax.set_xlabel("Meses desde el diagnóstico")
    ax.set_ylabel("Probabilidad de supervivencia")
    ax.set_title("Kaplan-Meier por partición")
    guardar("02_km_particiones")

    todo = pd.concat([datos[n].assign(particion=n) for n in ["train", "val", "test"]])
    p = multivariate_logrank_test(todo[TIEMPO], todo["particion"], todo[EVENTO]).p_value
    print(f"Log-rank entre particiones: p = {p:.3f}")
    return kmf, p


# --------------------------------------------------------------------------
# Cox
# --------------------------------------------------------------------------

def ajustar_cox(train, penalizacion):
    cph = CoxPHFitter(penalizer=penalizacion, l1_ratio=0.0)
    cph.fit(train, duration_col=TIEMPO, event_col=EVENTO)
    return cph


def c_index(cph, df):
    riesgo = cph.predict_partial_hazard(df)
    return concordance_index(df[TIEMPO], -riesgo, df[EVENTO])


def seleccionar_penalizacion(datos):
    titulo("Cox: selección de la penalización L2 en validación")
    filas = []
    for pen in PENALIZACIONES:
        cph = ajustar_cox(datos["train"], pen)
        fila = {"penalizacion": pen, "c_index_train": c_index(cph, datos["train"]),
                "c_index_val": c_index(cph, datos["val"])}
        filas.append(fila)
        print(f"penalizer={pen:<6} C-index train={fila['c_index_train']:.4f} "
              f"val={fila['c_index_val']:.4f}")
    tabla = pd.DataFrame(filas)
    mejor = tabla.loc[tabla["c_index_val"].idxmax(), "penalizacion"]
    print(f"Penalización elegida: {mejor}")
    return mejor, tabla


def cox(datos, penalizacion):
    titulo(f"Cox de riesgos proporcionales (penalizer={penalizacion})")
    train = datos["train"]
    cph = ajustar_cox(train, penalizacion)

    resumen = cph.summary[["coef", "exp(coef)", "exp(coef) lower 95%",
                           "exp(coef) upper 95%", "p"]].rename(columns={
        "exp(coef)": "HR", "exp(coef) lower 95%": "HR_ic95_inf",
        "exp(coef) upper 95%": "HR_ic95_sup"})
    resumen = resumen.reindex(resumen["coef"].abs().sort_values(ascending=False).index)
    resumen.round(4).to_csv(RESULTADOS / "cox_hazard_ratios.csv")
    print("Hazard ratios (10 de mayor magnitud):")
    print(resumen.head(10).round(3).to_string())

    # Gráfico de los 15 coeficientes de mayor magnitud
    top = resumen.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.errorbar(top["HR"], range(len(top)),
                xerr=[top["HR"] - top["HR_ic95_inf"], top["HR_ic95_sup"] - top["HR"]],
                fmt="o", color="#4C72B0", capsize=3)
    ax.axvline(1, ls="--", c="grey")
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top.index, fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Hazard ratio (escala log, IC 95 %)")
    ax.set_title("Cox: 15 variables con mayor efecto")
    guardar("03_cox_hazard_ratios")

    # Supuesto de riesgos proporcionales (residuos de Schoenfeld)
    prueba = proportional_hazard_test(cph, train, time_transform="rank")
    ph = prueba.summary[["test_statistic", "p"]].sort_values("p")
    ph.round(4).to_csv(RESULTADOS / "cox_ph_test.csv")
    violan = ph[ph["p"] < 0.05]
    print(f"Variables que violan riesgos proporcionales (p < 0,05): {len(violan)}")
    print(violan.round(4).to_string())
    return cph, violan


# --------------------------------------------------------------------------
# Evaluación comparativa
# --------------------------------------------------------------------------

def evaluar(datos, kmf, cph, penalizacion, tabla_pen):
    titulo("Evaluación en prueba")
    train, test = datos["train"], datos["test"]
    tiempos = malla_tiempos(train, test)

    surv_km = np.tile(kmf.survival_function_at_times(tiempos).values, (len(test), 1))
    surv_cox = cph.predict_survival_function(test, times=tiempos).T.values

    bs_km = brier_ipcw(train, test, surv_km, tiempos)
    bs_cox = brier_ipcw(train, test, surv_cox, tiempos)

    c_val = tabla_pen.loc[tabla_pen["penalizacion"] == penalizacion, "c_index_val"].iloc[0]
    metricas = pd.DataFrame([
        {"modelo": "Kaplan-Meier", "c_index_train": 0.5, "c_index_val": 0.5,
         "c_index_test": 0.5, "ibs_test": ibs(tiempos, bs_km)},
        {"modelo": f"Cox L2 (penalizer={penalizacion})",
         "c_index_train": c_index(cph, train), "c_index_val": c_val,
         "c_index_test": c_index(cph, test), "ibs_test": ibs(tiempos, bs_cox)},
    ]).round(4)
    metricas.to_csv(RESULTADOS / "baseline_metrics.csv", index=False)
    print(f"Malla del IBS: {tiempos[0]:.1f} a {tiempos[-1]:.1f} meses ({len(tiempos)} puntos)")
    print(metricas.to_string(index=False))
    print("\nTabla para docs/modeling/baseline_models.md:\n")
    print("| Modelo | C-index entrenamiento | C-index validación | C-index prueba | IBS prueba |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for _, f in metricas.iterrows():
        print(f"| {f['modelo']} | {f['c_index_train']:.3f} | {f['c_index_val']:.3f} | "
              f"{f['c_index_test']:.3f} | {f['ibs_test']:.3f} |")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(tiempos, bs_km, label=f"Kaplan-Meier (IBS={ibs(tiempos, bs_km):.3f})")
    ax.plot(tiempos, bs_cox, label=f"Cox L2 (IBS={ibs(tiempos, bs_cox):.3f})")
    ax.set_xlabel("Meses")
    ax.set_ylabel("Brier Score (IPCW)")
    ax.set_title("Brier Score en el tiempo - conjunto de prueba")
    ax.legend()
    guardar("04_brier_score")

    # Curvas de Cox por tercil de riesgo frente a Kaplan-Meier observado
    riesgo = cph.predict_partial_hazard(test)
    terciles = pd.qcut(riesgo, 3, labels=["Bajo", "Medio", "Alto"])
    fig, ax = plt.subplots(figsize=(8, 5))
    colores = {"Bajo": "#55A868", "Medio": "#DD8452", "Alto": "#C44E52"}
    for grupo in ["Bajo", "Medio", "Alto"]:
        sub = test[terciles == grupo]
        KaplanMeierFitter().fit(sub[TIEMPO], sub[EVENTO]).plot_survival_function(
            ax=ax, ci_show=False, color=colores[grupo], label=f"KM observado - riesgo {grupo}")
        pred = cph.predict_survival_function(sub, times=tiempos).mean(axis=1)
        ax.plot(tiempos, pred, ls="--", color=colores[grupo], label=f"Cox predicho - riesgo {grupo}")
    ax.set_xlabel("Meses")
    ax.set_ylabel("Probabilidad de supervivencia")
    ax.set_title("Prueba: Cox por tercil de riesgo frente a Kaplan-Meier")
    ax.legend(fontsize=8)
    guardar("05_cox_terciles_vs_km")
    p_terciles = multivariate_logrank_test(test[TIEMPO], terciles, test[EVENTO]).p_value
    print(f"Log-rank entre terciles de riesgo de Cox (prueba): p = {p_terciles:.3g}")
    return metricas


def main():
    datos = cargar()
    kmf, _ = kaplan_meier(datos)
    penalizacion, tabla_pen = seleccionar_penalizacion(datos)
    tabla_pen.round(4).to_csv(RESULTADOS / "cox_seleccion_penalizacion.csv", index=False)
    cph, _ = cox(datos, penalizacion)
    evaluar(datos, kmf, cph, penalizacion, tabla_pen)


if __name__ == "__main__":
    main()
