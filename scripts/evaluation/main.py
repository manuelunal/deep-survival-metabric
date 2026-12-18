"""Evaluación del modelo final desplegado (DeepSurv) en el conjunto de prueba.

Evalúa el modelo empaquetado en models/modelo_final/, el mismo que sirve la API,
a partir de las variables clínicas originales de las 297 pacientes de prueba, y lo
compara con la línea base Cox L2. La fase 3 ya comparó los modelos con el C-index
y el IBS; esta evaluación agrega medidas pensadas para interpretar el modelo final:

1. Verificación: el paquete reproduce las métricas registradas en MLflow.
2. Desempeño global: C-index de Harrell e IBS, con IC 95 % por bootstrap pareado.
3. Desempeño por horizonte (1, 3, 5 y 10 años): AUC dependiente del tiempo con
   IPCW (Uno et al., 2007) y Brier Score con IPCW.
4. Calibración a 5 y 10 años: supervivencia predicha frente a observada
   (Kaplan-Meier) por quintiles de riesgo.
5. Grupos de riesgo que entrega la API (bajo, intermedio, alto): curvas observadas
   frente a predichas, prueba log-rank y hazard ratio entre grupos.
6. Desempeño por subgrupos clínicos: receptor de estrógeno, ganglios y edad.
7. Importancia de las 20 variables de entrada de la API, por permutación.

Entrada:  data/raw/metabric.csv, data/processed/ y models/modelo_final/
Salida:   docs/acceptance/results/evaluacion_*.csv
          docs/acceptance/figures/*.png

Uso (desde la raíz del repositorio):
    python scripts/preprocessing/main.py      # si no existe data/processed/
    python scripts/evaluation/main.py
"""

import importlib.util
import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")  # oculta un aviso informativo de MLflow

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # guarda las figuras sin abrir ventanas

import matplotlib.pyplot as plt  # noqa: E402
import mlflow.pyfunc  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lifelines import CoxPHFitter, KaplanMeierFitter  # noqa: E402
from lifelines.statistics import multivariate_logrank_test  # noqa: E402
from lifelines.utils import concordance_index  # noqa: E402

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "scripts" / "training"))

# Mismas funciones y protocolo de la línea base (fases 3 y 4)
import baseline_models as linea_base  # noqa: E402
from baseline_models import EVENTO, TIEMPO  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

MODELO = RAIZ / "models" / "modelo_final"
SALIDA = RAIZ / "docs" / "acceptance"
RESULTADOS = SALIDA / "results"
FIGURAS = SALIDA / "figures"

SEMILLA = 42
N_BOOTSTRAP = 1000
N_PERMUTACIONES = 30
HORIZONTES = [12, 36, 60, 120]  # meses: 1, 3, 5 y 10 años
HORIZONTES_CALIBRACION = [60, 120]
N_QUINTILES = 5
MIN_EVENTOS_SUBGRUPO = 10

ETIQUETAS = {
    "Age at Diagnosis": "Edad al diagnóstico",
    "Tumor Size": "Tamaño del tumor",
    "Lymph nodes examined positive": "Ganglios positivos",
    "Mutation Count": "Conteo de mutaciones",
    "Nottingham prognostic index": "Índice de Nottingham",
    "Neoplasm Histologic Grade": "Grado histológico",
    "Tumor Stage": "Estadio tumoral",
    "Cellularity": "Celularidad",
    "Chemotherapy": "Quimioterapia",
    "Hormone Therapy": "Hormonoterapia",
    "Radio Therapy": "Radioterapia",
    "ER Status": "Receptor de estrógeno",
    "PR Status": "Receptor de progesterona",
    "HER2 Status": "Estado HER2",
    "Type of Breast Surgery": "Tipo de cirugía",
    "Inferred Menopausal State": "Estado menopáusico",
    "Primary Tumor Laterality": "Lateralidad",
    "Cancer Type Detailed": "Tipo de cáncer detallado",
    "Pam50 + Claudin-low subtype": "Subtipo PAM50",
    "Integrative Cluster": "Clúster integrativo",
}

# Paleta del proyecto (amarillo, negro y grises). Cada serie lleva además una
# etiqueta directa o un estilo de línea, para no depender solo del color.
COLORES = {"DeepSurv": "#B88300", "Cox L2": "#5F5F5F", "Kaplan-Meier": "#B5B5B5"}
COLORES_GRUPO = {"bajo": "#B0B0B0", "intermedio": "#B88300", "alto": "#1A1A1A"}
GRUPOS = ["bajo", "intermedio", "alto"]
TEXTO = "#1A1A1A"

plt.rcParams.update({
    "font.family": "DejaVu Sans",  # viene con matplotlib: las figuras se ven igual en cualquier equipo
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#9A9A9A", "axes.labelcolor": TEXTO, "xtick.color": "#5F5F5F",
    "ytick.color": "#5F5F5F", "axes.grid": True, "grid.color": "#E6E6E6",
    "grid.linewidth": 0.8, "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold", "legend.frameon": False,
})


def importar_desde_ruta(nombre, ruta):
    """Importa un script del repositorio sin chocar con otros archivos llamados main.py."""
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


prep = importar_desde_ruta("preprocesamiento", RAIZ / "scripts" / "preprocessing" / "main.py")


def titulo(texto):
    print(f"\n{'=' * 70}\n{texto}\n{'=' * 70}")


def guardar_figura(nombre):
    FIGURAS.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIGURAS / f"{nombre}.png", dpi=130)
    plt.close("all")
    print(f"  Figura: {(FIGURAS / f'{nombre}.png').relative_to(RAIZ)}")


def guardar_tabla(df, nombre):
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTADOS / f"{nombre}.csv", index=False)
    print(f"  Tabla:  {(RESULTADOS / f'{nombre}.csv').relative_to(RAIZ)}")


def etiqueta_horizonte(meses):
    anios = meses // 12
    return f"{anios} año" if anios == 1 else f"{anios} años"


# ---------------------------------------------------------------------------
# 1. Datos y predicciones
# ---------------------------------------------------------------------------

def cargar_datos():
    """Filas originales de prueba (lo que recibiría la API) y particiones procesadas."""
    titulo("1. Datos de prueba (misma partición de scripts/preprocessing/main.py)")
    crudo = prep.eliminar_variables(prep.filtrar_registros(prep.cargar()))
    df = prep.transformar_sesgadas(prep.codificar(prep.limpiar_categorias(crudo)))
    _, _, X_test, _, _, y_test = prep.particionar(df)

    columnas = prep.COL_CONTINUAS + prep.COL_ORDINALES + prep.COL_BINARIAS + prep.COL_NOMINALES
    crudo_test = crudo.loc[X_test.index, columnas].reset_index(drop=True)

    datos = linea_base.cargar()
    prueba = datos["test"]
    if not (np.allclose(y_test["tiempo"].to_numpy(), prueba[TIEMPO].to_numpy())
            and np.array_equal(y_test["evento"].to_numpy(), prueba[EVENTO].to_numpy())):
        raise RuntimeError("La partición no coincide con data/processed/. "
                           "Vuelva a correr scripts/preprocessing/main.py.")
    print(f"Pacientes de prueba: {len(prueba)} | eventos: {int(prueba[EVENTO].sum())} "
          f"| variables de entrada: {len(columnas)}")
    return crudo_test, datos


def predecir_deepsurv(crudo_test, tiempos):
    """Carga el paquete de MLflow y predice desde las variables clínicas originales."""
    titulo("2. Modelo final empaquetado (models/modelo_final/)")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # avisos informativos de MLflow al cargar el paquete
        modelo = mlflow.pyfunc.load_model(str(MODELO))
        interno = modelo.unwrap_python_model()
        salida = modelo.predict(crudo_test)

    X = interno.preparar(crudo_test)
    puntaje = interno.puntaje(X)
    if not np.allclose(salida["puntaje_riesgo"].to_numpy(), puntaje):
        raise RuntimeError("predict() y el cálculo directo del paquete no coinciden.")

    registro = json.loads((MODELO / "registro.json").read_text(encoding="utf-8"))
    print(f"Modelo: {registro['nombre']} v{registro['version']} (@{registro['alias']}), "
          f"tipo {registro['tipo']}, registrado el {registro['fecha_registro'][:10]}")
    return {"modelo": interno, "X": X, "puntaje": puntaje, "grupo": salida["grupo_riesgo"].to_numpy(),
            "S": interno.supervivencia(X, tiempos), "registro": registro}


def predecir_cox(datos, tiempos):
    """Línea base: Cox L2 con la penalización elegida en validación (fase 3)."""
    titulo("3. Línea base: Cox L2")
    penalizacion, _ = linea_base.seleccionar_penalizacion(datos)
    cph = linea_base.ajustar_cox(datos["train"], penalizacion)
    X_test = datos["test"].drop(columns=[TIEMPO, EVENTO])
    puntaje = np.log(cph.predict_partial_hazard(X_test).to_numpy())
    S = cph.predict_survival_function(X_test, times=tiempos).T.to_numpy()
    S_h = cph.predict_survival_function(X_test, times=HORIZONTES).T.to_numpy()
    print(f"Penalización L2 elegida en validación: {penalizacion}")
    return {"puntaje": puntaje, "S": S, "S_h": S_h}


# ---------------------------------------------------------------------------
# 2. Métricas
# ---------------------------------------------------------------------------

def censura(train):
    """G(t): probabilidad de no estar censurada, estimada con Kaplan-Meier en entrenamiento."""
    kmf = KaplanMeierFitter().fit(train[TIEMPO], 1 - train[EVENTO])
    return lambda t: np.clip(kmf.survival_function_at_times(np.atleast_1d(t)).to_numpy(), 1e-8, None)


def contribuciones_brier(T, E, S, tiempos, G):
    """Aporte de cada paciente al Brier IPCW (misma fórmula de baseline_models.brier_ipcw)."""
    G_Ti, G_t = G(T - 1e-8), G(tiempos)
    murio_antes = (T[:, None] <= tiempos[None, :]) & (E[:, None] == 1)
    sigue_vivo = T[:, None] > tiempos[None, :]
    return murio_antes * S ** 2 / G_Ti[:, None] + sigue_vivo * (1 - S) ** 2 / G_t[None, :]


def ibs(contrib, tiempos):
    return float(np.trapezoid(contrib.mean(axis=0), tiempos) / (tiempos[-1] - tiempos[0]))


def auc_dependiente(T, E, puntaje, t, peso):
    """AUC acumulada/dinámica con IPCW (Uno et al., 2007).

    Casos: murieron hasta t (peso 1/G(T_i-)). Controles: siguen en riesgo después de t.
    Mide la probabilidad de que una paciente que murió antes de t tenga un puntaje de
    riesgo mayor que una que seguía viva en t.
    """
    casos = (T <= t) & (E == 1)
    controles = T > t
    if casos.sum() == 0 or controles.sum() == 0:
        return np.nan
    pc, pk = puntaje[casos][:, None], puntaje[controles][None, :]
    comparacion = (pc > pk) + 0.5 * (pc == pk)
    w = peso[casos]
    return float((w[:, None] * comparacion).sum() / (w.sum() * controles.sum()))


def c_index(T, E, puntaje):
    return concordance_index(T, -puntaje, E)


def intervalo(valores):
    valores = np.asarray(valores, dtype=float)
    valores = valores[~np.isnan(valores)]
    return np.percentile(valores, 2.5), np.percentile(valores, 97.5)


def km_en(T, E, t):
    """Supervivencia observada (Kaplan-Meier) en t, con su IC 95 %."""
    kmf = KaplanMeierFitter().fit(T, E)
    s = float(kmf.survival_function_at_times(t).iloc[0])
    ic = kmf.confidence_interval_survival_function_
    fila = ic[ic.index <= t].iloc[-1] if (ic.index <= t).any() else ic.iloc[0]
    return s, float(fila.iloc[0]), float(fila.iloc[1])


def evaluar_global_y_horizontes(datos, modelos, tiempos):
    """C-index, IBS, AUC(t) y Brier(t) con bootstrap pareado de las mismas pacientes."""
    titulo("4. Desempeño global y por horizonte (bootstrap pareado, 1.000 remuestreos)")
    prueba = datos["test"]
    T, E = prueba[TIEMPO].to_numpy(), prueba[EVENTO].to_numpy()
    G = censura(datos["train"])
    peso = 1.0 / G(T - 1e-8)
    horizontes = np.array(HORIZONTES, dtype=float)

    # Kaplan-Meier: la misma curva para todas (referencia sin variables)
    kmf = KaplanMeierFitter().fit(datos["train"][TIEMPO], datos["train"][EVENTO])
    S_km = np.tile(kmf.survival_function_at_times(tiempos).to_numpy(), (len(T), 1))
    S_km_h = np.tile(kmf.survival_function_at_times(horizontes).to_numpy(), (len(T), 1))

    contrib, contrib_h = {"Kaplan-Meier": contribuciones_brier(T, E, S_km, tiempos, G)}, {
        "Kaplan-Meier": contribuciones_brier(T, E, S_km_h, horizontes, G)}
    for nombre, m in modelos.items():
        contrib[nombre] = contribuciones_brier(T, E, m["S"], tiempos, G)
        contrib_h[nombre] = contribuciones_brier(
            T, E, m["modelo"].supervivencia(m["X"], horizontes) if "modelo" in m else m["S_h"],
            horizontes, G)

    def metricas(idx):
        res = {}
        for nombre in ["Kaplan-Meier", *modelos]:
            res[(nombre, "IBS")] = ibs(contrib[nombre][idx], tiempos)
            for k, h in enumerate(HORIZONTES):
                res[(nombre, f"Brier {h}")] = float(contrib_h[nombre][idx, k].mean())
        for nombre, m in modelos.items():
            res[(nombre, "C-index")] = c_index(T[idx], E[idx], m["puntaje"][idx])
            for h in HORIZONTES:
                res[(nombre, f"AUC {h}")] = auc_dependiente(T[idx], E[idx], m["puntaje"][idx], h, peso[idx])
        res[("Kaplan-Meier", "C-index")] = 0.5
        return res

    puntual = metricas(np.arange(len(T)))
    rng = np.random.default_rng(SEMILLA)
    muestras = []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, len(T), len(T))
        if E[idx].sum() > 0:
            muestras.append(metricas(idx))
    boot = pd.DataFrame(muestras)

    def fila(nombre, metrica):
        lo, hi = intervalo(boot[(nombre, metrica)])
        resultado = {"modelo": nombre, "metrica": metrica, "valor": puntual[(nombre, metrica)],
                     "ic95_inf": lo, "ic95_sup": hi}
        if nombre == "DeepSurv":
            dif = boot[(nombre, metrica)] - boot[("Cox L2", metrica)]
            d_lo, d_hi = intervalo(dif)
            resultado.update({"dif_vs_cox": puntual[(nombre, metrica)] - puntual[("Cox L2", metrica)],
                              "dif_ic95_inf": d_lo, "dif_ic95_sup": d_hi,
                              "significativa": not (d_lo <= 0 <= d_hi)})
        return resultado

    glob = pd.DataFrame([fila(n, m) for m in ["C-index", "IBS"]
                         for n in ["Kaplan-Meier", "Cox L2", "DeepSurv"]
                         if not (n == "Kaplan-Meier" and m == "C-index")])
    filas_h = []
    for h in HORIZONTES:
        casos = int(((T <= h) & (E == 1)).sum())
        controles = int((T > h).sum())
        for n in ["Kaplan-Meier", "Cox L2", "DeepSurv"]:
            b = fila(n, f"Brier {h}")
            registro = {"horizonte_meses": h, "modelo": n, "casos": casos, "controles": controles,
                        "brier": b["valor"], "brier_ic95_inf": b["ic95_inf"],
                        "brier_ic95_sup": b["ic95_sup"]}
            if n != "Kaplan-Meier":
                a = fila(n, f"AUC {h}")
                registro.update({"auc": a["valor"], "auc_ic95_inf": a["ic95_inf"],
                                 "auc_ic95_sup": a["ic95_sup"]})
                if n == "DeepSurv":
                    registro.update({"auc_dif_vs_cox": a["dif_vs_cox"],
                                     "auc_dif_ic95_inf": a["dif_ic95_inf"],
                                     "auc_dif_ic95_sup": a["dif_ic95_sup"]})
            filas_h.append(registro)
    horiz = pd.DataFrame(filas_h)

    with pd.option_context("display.width", 140, "display.max_columns", 20):
        print(glob.round(4).to_string(index=False))
        print()
        print(horiz[["horizonte_meses", "modelo", "casos", "controles", "auc", "auc_ic95_inf",
                     "auc_ic95_sup", "brier"]].round(4).to_string(index=False))
    return glob, horiz


def verificar_registro(glob, registro):
    """El paquete debe reproducir las métricas registradas en MLflow."""
    c = glob.query("modelo == 'DeepSurv' and metrica == 'C-index'")["valor"].iloc[0]
    b = glob.query("modelo == 'DeepSurv' and metrica == 'IBS'")["valor"].iloc[0]
    esperado = registro["metricas"]
    if abs(c - esperado["c_index_test"]) > 5e-4 or abs(b - esperado["ibs_test"]) > 5e-4:
        raise RuntimeError(f"Las métricas del paquete (C-index {c:.4f}, IBS {b:.4f}) no coinciden "
                           f"con registro.json ({esperado['c_index_test']}, {esperado['ibs_test']}).")
    print(f"\nVerificación: el paquete reproduce las métricas registradas en MLflow "
          f"(C-index {c:.4f}, IBS {b:.4f}).")


def evaluar_calibracion(datos, modelos):
    """Supervivencia predicha frente a observada por quintiles de riesgo."""
    titulo("5. Calibración a 5 y 10 años (quintiles de supervivencia predicha)")
    prueba = datos["test"]
    T, E = prueba[TIEMPO].to_numpy(), prueba[EVENTO].to_numpy()
    filas = []
    for nombre, m in modelos.items():
        for h in HORIZONTES_CALIBRACION:
            pred = (m["modelo"].supervivencia(m["X"], [h])[:, 0] if "modelo" in m
                    else m["S_h"][:, HORIZONTES.index(h)])
            quintil = pd.qcut(pred, N_QUINTILES, labels=False, duplicates="drop")
            for q in np.unique(quintil):
                sel = quintil == q
                obs, lo, hi = km_en(T[sel], E[sel], h)
                filas.append({"modelo": nombre, "horizonte_meses": h, "quintil": int(q) + 1,
                              "pacientes": int(sel.sum()), "eventos": int(E[sel].sum()),
                              "predicha": float(pred[sel].mean()), "observada": obs,
                              "observada_ic95_inf": lo, "observada_ic95_sup": hi})
    cal = pd.DataFrame(filas)
    resumen = (cal.assign(error=(cal["predicha"] - cal["observada"]).abs() * cal["pacientes"])
               .groupby(["modelo", "horizonte_meses"])
               .apply(lambda g: g["error"].sum() / g["pacientes"].sum(), include_groups=False)
               .rename("error_calibracion").reset_index())
    print(resumen.round(4).to_string(index=False))
    return cal, resumen


def evaluar_grupos(datos, deepsurv):
    """Separación de los grupos de riesgo que devuelve la API."""
    titulo("6. Grupos de riesgo de la API (terciles del puntaje en entrenamiento)")
    prueba = datos["test"]
    T, E = prueba[TIEMPO].to_numpy(), prueba[EVENTO].to_numpy()
    grupo = deepsurv["grupo"]

    prueba_lr = multivariate_logrank_test(T, grupo, E)
    dummies = pd.get_dummies(pd.Categorical(grupo, categories=GRUPOS), drop_first=True, dtype=float)
    cph = CoxPHFitter().fit(dummies.assign(T=T, E=E), duration_col="T", event_col="E")

    filas = []
    for g in GRUPOS:
        sel = grupo == g
        kmf = KaplanMeierFitter().fit(T[sel], E[sel])
        fila = {"grupo": g, "pacientes": int(sel.sum()), "eventos": int(E[sel].sum()),
                "mediana_observada_meses": float(kmf.median_survival_time_)}
        for h in HORIZONTES_CALIBRACION:
            obs, lo, hi = km_en(T[sel], E[sel], h)
            pred = deepsurv["modelo"].supervivencia(deepsurv["X"][sel], [h])[:, 0].mean()
            fila.update({f"observada_{h}m": obs, f"observada_{h}m_ic95_inf": lo,
                         f"observada_{h}m_ic95_sup": hi, f"predicha_{h}m": float(pred)})
        if g == "bajo":
            fila.update({"hr_vs_bajo": 1.0, "hr_ic95_inf": np.nan, "hr_ic95_sup": np.nan})
        else:
            fila.update({"hr_vs_bajo": float(np.exp(cph.params_[g])),
                         "hr_ic95_inf": float(np.exp(cph.confidence_intervals_.loc[g].iloc[0])),
                         "hr_ic95_sup": float(np.exp(cph.confidence_intervals_.loc[g].iloc[1]))})
        filas.append(fila)
    tabla = pd.DataFrame(filas)
    tabla["logrank_p"] = prueba_lr.p_value
    print(tabla[["grupo", "pacientes", "eventos", "observada_60m", "predicha_60m",
                 "observada_120m", "predicha_120m", "hr_vs_bajo"]].round(3).to_string(index=False))
    print(f"Prueba log-rank entre los tres grupos: p = {prueba_lr.p_value:.2e}")
    return tabla


def evaluar_subgrupos(datos, crudo_test, modelos):
    """C-index dentro de subgrupos clínicos: ¿el modelo ordena bien en cada uno?"""
    titulo("7. Desempeño por subgrupos clínicos")
    prueba = datos["test"]
    T, E = prueba[TIEMPO].to_numpy(), prueba[EVENTO].to_numpy()
    ganglios = crudo_test["Lymph nodes examined positive"]
    edad = crudo_test["Age at Diagnosis"]
    subgrupos = {
        ("Receptor de estrógeno", "Positivo"): crudo_test["ER Status"].eq("Positive"),
        ("Receptor de estrógeno", "Negativo"): crudo_test["ER Status"].eq("Negative"),
        ("Ganglios positivos", "Ninguno"): ganglios.eq(0),
        ("Ganglios positivos", "Uno o más"): ganglios.ge(1),
        ("Edad al diagnóstico", "Menos de 60 años"): edad.lt(60),
        ("Edad al diagnóstico", "60 años o más"): edad.ge(60),
    }
    rng = np.random.default_rng(SEMILLA)
    filas = []
    for (variable, nivel), mascara in subgrupos.items():
        sel = mascara.to_numpy()
        n, eventos = int(sel.sum()), int(E[sel].sum())
        if eventos < MIN_EVENTOS_SUBGRUPO:
            print(f"  {variable} = {nivel}: solo {eventos} eventos, se omite")
            continue
        idx_sub = np.flatnonzero(sel)
        remuestreos = [rng.choice(idx_sub, len(idx_sub)) for _ in range(N_BOOTSTRAP)]
        for nombre, m in modelos.items():
            valor = c_index(T[sel], E[sel], m["puntaje"][sel])
            boot = [c_index(T[i], E[i], m["puntaje"][i]) for i in remuestreos if E[i].sum() > 0]
            lo, hi = intervalo(boot)
            filas.append({"variable": variable, "nivel": nivel, "modelo": nombre, "pacientes": n,
                          "eventos": eventos, "c_index": valor, "ic95_inf": lo, "ic95_sup": hi})
    tabla = pd.DataFrame(filas)
    print(tabla.round(3).to_string(index=False))
    return tabla


def evaluar_importancia(datos, crudo_test, deepsurv):
    """Caída del C-index al permutar cada variable de entrada de la API."""
    titulo(f"8. Importancia de las variables de entrada ({N_PERMUTACIONES} permutaciones)")
    prueba = datos["test"]
    T, E = prueba[TIEMPO].to_numpy(), prueba[EVENTO].to_numpy()
    modelo = deepsurv["modelo"]
    base = c_index(T, E, deepsurv["puntaje"])
    rng = np.random.default_rng(SEMILLA)
    filas = []
    for columna in crudo_test.columns:
        caidas = []
        for _ in range(N_PERMUTACIONES):
            permutado = crudo_test.copy()
            permutado[columna] = rng.permutation(permutado[columna].to_numpy())
            caidas.append(base - c_index(T, E, modelo.puntaje(modelo.preparar(permutado))))
        filas.append({"variable": ETIQUETAS.get(columna, columna), "columna_dataset": columna,
                      "caida_c_index": float(np.mean(caidas)), "desviacion": float(np.std(caidas))})
    tabla = pd.DataFrame(filas).sort_values("caida_c_index", ascending=False)
    print(tabla[["variable", "caida_c_index", "desviacion"]].round(4).to_string(index=False))
    return tabla


# ---------------------------------------------------------------------------
# 3. Figuras
# ---------------------------------------------------------------------------

def figura_horizontes(horiz):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(HORIZONTES))
    casos = horiz.drop_duplicates("horizonte_meses").set_index("horizonte_meses")["casos"]
    etiquetas = [f"{etiqueta_horizonte(h)}\n({casos[h]} muertes)" for h in HORIZONTES]

    for desplazamiento, nombre, marcador in [(-0.08, "Cox L2", "s"), (0.08, "DeepSurv", "o")]:
        d = horiz[horiz["modelo"] == nombre].set_index("horizonte_meses").loc[HORIZONTES]
        ax1.errorbar(x + desplazamiento, d["auc"], yerr=[d["auc"] - d["auc_ic95_inf"],
                     d["auc_ic95_sup"] - d["auc"]], fmt=marcador + "-", color=COLORES[nombre],
                     lw=2, ms=8, capsize=4, label=nombre)
    ax1.axhline(0.5, color="#9A9A9A", lw=1, ls=":")
    ax1.text(x[-1] + 0.25, 0.505, "Azar", color="#5F5F5F", fontsize=9, va="bottom", ha="right")
    ax1.set_xticks(x, etiquetas)
    ax1.set_ylim(0.3, 1.0)
    ax1.set_ylabel("AUC dependiente del tiempo")
    ax1.set_title("Discriminación por horizonte (mayor es mejor)")
    ax1.legend(loc="upper right")

    ancho = 0.26
    for k, (nombre, patron) in enumerate([("Kaplan-Meier", "//"), ("Cox L2", ""), ("DeepSurv", "")]):
        d = horiz[horiz["modelo"] == nombre].set_index("horizonte_meses").loc[HORIZONTES]
        ax2.bar(x + (k - 1) * ancho, d["brier"], width=ancho - 0.03, color=COLORES[nombre],
                hatch=patron, edgecolor="white", label=nombre)
    ax2.set_xticks(x, etiquetas)
    ax2.set_ylabel("Brier Score con IPCW")
    ax2.set_title("Error de las probabilidades (menor es mejor)")
    ax2.legend(loc="upper left")
    guardar_figura("01_desempeno_por_horizonte")


def figura_grupos(datos, deepsurv, tabla_grupos):
    prueba = datos["test"]
    T, E = prueba[TIEMPO].to_numpy(), prueba[EVENTO].to_numpy()
    grupo = deepsurv["grupo"]
    malla = np.linspace(0, 240, 241)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for g in GRUPOS:
        sel = grupo == g
        kmf = KaplanMeierFitter().fit(T[sel], E[sel])
        sf = kmf.survival_function_.iloc[:, 0]
        ic = kmf.confidence_interval_survival_function_
        hasta = sf.index <= malla[-1]
        ax.fill_between(sf.index[hasta], ic.iloc[:, 0][hasta], ic.iloc[:, 1][hasta], step="post",
                        color=COLORES_GRUPO[g], alpha=0.12, lw=0)
        ax.step(sf.index[hasta], sf[hasta], where="post", color=COLORES_GRUPO[g], lw=2)
        pred = deepsurv["modelo"].supervivencia(deepsurv["X"][sel], malla).mean(axis=0)
        ax.plot(malla, pred, color=COLORES_GRUPO[g], lw=2, ls="--")
        fila = tabla_grupos.set_index("grupo").loc[g]
        ax.text(malla[-1] + 4, float(pred[-1]), f"{g.capitalize()} (n = {int(fila['pacientes'])})",
                color=TEXTO, va="center", fontsize=9)
    ax.plot([], [], color="#5F5F5F", lw=2, label="Observada (Kaplan-Meier, IC 95 %)")
    ax.plot([], [], color="#5F5F5F", lw=2, ls="--", label="Predicha por DeepSurv (promedio)")
    p = tabla_grupos["logrank_p"].iloc[0]
    texto_p = "p < 0,001" if p < 0.001 else f"p = {p:.3f}".replace(".", ",")
    ax.set_title(f"Supervivencia por grupo de riesgo de la API (log-rank {texto_p})")
    ax.set_xlabel("Meses desde el diagnóstico")
    ax.set_ylabel("Probabilidad de supervivencia")
    ax.set_xlim(0, 290)
    ax.set_xticks(range(0, 241, 24))
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower left")
    guardar_figura("02_grupos_de_riesgo")


def figura_calibracion(cal, resumen):
    fig, ejes = plt.subplots(1, len(HORIZONTES_CALIBRACION), figsize=(10, 4.6))
    for ax, h in zip(ejes, HORIZONTES_CALIBRACION):
        ax.plot([0, 1], [0, 1], color="#9A9A9A", lw=1, ls=":", label="Calibración perfecta")
        for nombre, marcador in [("Cox L2", "s"), ("DeepSurv", "o")]:
            d = cal[(cal["modelo"] == nombre) & (cal["horizonte_meses"] == h)]
            error = resumen.query("modelo == @nombre and horizonte_meses == @h")["error_calibracion"].iloc[0]
            ax.errorbar(d["predicha"], d["observada"],
                        yerr=[d["observada"] - d["observada_ic95_inf"],
                              d["observada_ic95_sup"] - d["observada"]],
                        fmt=marcador + "-", color=COLORES[nombre], lw=1.5, ms=8, capsize=3,
                        label=f"{nombre} (error medio {error:.3f})")
        minimo = max(0.0, min(cal.query("horizonte_meses == @h")[["predicha", "observada_ic95_inf"]].min()) - 0.05)
        ax.set_xlim(minimo, 1.0)
        ax.set_ylim(minimo, 1.0)
        ax.set_aspect("equal")
        ax.set_xlabel(f"Supervivencia predicha a {etiqueta_horizonte(h)}")
        ax.set_ylabel(f"Supervivencia observada a {etiqueta_horizonte(h)}")
        ax.set_title(f"Calibración a {etiqueta_horizonte(h)} (quintiles)")
        ax.legend(loc="upper left", fontsize=8.5)
    guardar_figura("03_calibracion")


def figura_subgrupos(tabla, c_global):
    filas = tabla[["variable", "nivel", "pacientes", "eventos"]].drop_duplicates().reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.5, 0.55 * len(filas) + 2.0))
    y = np.arange(len(filas))[::-1]
    for desplazamiento, nombre, marcador in [(0.14, "Cox L2", "s"), (-0.14, "DeepSurv", "o")]:
        d = tabla[tabla["modelo"] == nombre].reset_index(drop=True)
        ax.errorbar(d["c_index"], y + desplazamiento,
                    xerr=[d["c_index"] - d["ic95_inf"], d["ic95_sup"] - d["c_index"]],
                    fmt=marcador, color=COLORES[nombre], ms=7, capsize=3, lw=1.5, label=nombre)
    ax.axvline(c_global, color=COLORES["DeepSurv"], lw=1, ls="--", label="C-index global de DeepSurv")
    ax.axvline(0.5, color="#9A9A9A", lw=1, ls=":")
    ax.set_yticks(y, [f"{f.variable}: {f.nivel}\n(n = {f.pacientes}, eventos = {f.eventos})"
                      for f in filas.itertuples()], fontsize=8.5)
    ax.set_xlabel("C-index (IC 95 %)")
    ax.set_title("C-index por subgrupo clínico")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)
    guardar_figura("04_subgrupos")


def figura_importancia(tabla):
    d = tabla.sort_values("caida_c_index")
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.barh(d["variable"], d["caida_c_index"], xerr=d["desviacion"], color=COLORES["DeepSurv"],
            edgecolor="white", error_kw={"ecolor": "#5F5F5F", "lw": 1, "capsize": 2})
    ax.axvline(0, color="#9A9A9A", lw=1)
    ax.set_xlabel("Caída del C-index al permutar la variable (promedio ± desviación)")
    ax.set_title("Importancia de las variables de entrada de la API (DeepSurv)")
    ax.grid(axis="y", visible=False)
    guardar_figura("05_importancia_variables")


# ---------------------------------------------------------------------------

def main():
    crudo_test, datos = cargar_datos()
    tiempos = linea_base.malla_tiempos(datos["train"], datos["test"])

    deepsurv = predecir_deepsurv(crudo_test, tiempos)
    cox = predecir_cox(datos, tiempos)
    modelos = {"Cox L2": cox, "DeepSurv": deepsurv}

    glob, horiz = evaluar_global_y_horizontes(datos, modelos, tiempos)
    verificar_registro(glob, deepsurv["registro"])
    cal, resumen_cal = evaluar_calibracion(datos, modelos)
    grupos = evaluar_grupos(datos, deepsurv)
    subgrupos = evaluar_subgrupos(datos, crudo_test, modelos)
    importancia = evaluar_importancia(datos, crudo_test, deepsurv)

    titulo("9. Resultados")
    guardar_tabla(glob.round(4), "evaluacion_global")
    guardar_tabla(horiz.round(4), "evaluacion_horizontes")
    guardar_tabla(cal.merge(resumen_cal, on=["modelo", "horizonte_meses"]).round(4),
                  "evaluacion_calibracion")
    guardar_tabla(grupos.round(4).assign(logrank_p=grupos["logrank_p"]), "evaluacion_grupos_riesgo")
    guardar_tabla(subgrupos.round(4), "evaluacion_subgrupos")
    guardar_tabla(importancia.round(4), "evaluacion_importancia")

    figura_horizontes(horiz)
    figura_grupos(datos, deepsurv, grupos)
    figura_calibracion(cal, resumen_cal)
    c_global = glob.query("modelo == 'DeepSurv' and metrica == 'C-index'")["valor"].iloc[0]
    figura_subgrupos(subgrupos, c_global)
    figura_importancia(importancia)
    print("\nEvaluación completa.")


if __name__ == "__main__":
    main()
