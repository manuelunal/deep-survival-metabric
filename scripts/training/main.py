"""Modelamiento con deep learning: DeepSurv y DeepHit frente a las líneas base.

Entrena los dos modelos de deep learning del proyecto y los compara con las
líneas base de scripts/training/baseline_models.py (Kaplan-Meier y Cox L2),
usando exactamente sus mismas métricas: C-index de Harrell y Brier Score
integrado (IBS) con IPCW sobre la misma malla de tiempos.

- DeepSurv: reemplaza el predictor lineal de Cox por una red MLP 32-16 (ReLU,
  L2 y dropout) y se entrena con la misma verosimilitud parcial de Cox.
  Conserva el supuesto de riesgos proporcionales.
- DeepHit: MLP 32-16 con salida softmax sobre 20 intervalos de tiempo más una
  clase de cola. Combina log-verosimilitud con censura y un término de
  ranking. No asume riesgos proporcionales.

Ambos usan early stopping sobre validación. El conjunto de prueba se evalúa
una sola vez. La comparación con Cox se acompaña de intervalos de confianza
del 95 % por bootstrap pareado.

Entrada:  data/processed/metabric_{train,val,test}.csv
Salida:   models/{deepsurv,deephit}.keras y models/deep_learning_aux.npz
          docs/modeling/results/deep_learning_metrics.csv
          docs/modeling/results/deep_learning_bootstrap.csv
          docs/modeling/results/deephit_intervalos.csv
          docs/modeling/figures/deep_learning/*.png

Uso (desde la raíz del repositorio):
    pip install tensorflow lifelines pandas numpy matplotlib
    python scripts/preprocessing/main.py
    python scripts/training/main.py
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # oculta mensajes informativos de TF

import matplotlib

matplotlib.use("Agg")  # guarda las figuras sin abrir ventanas

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from lifelines import KaplanMeierFitter
from lifelines.utils import concordance_index
from tensorflow import keras

# Mismas funciones de la línea base: garantiza que las métricas sean comparables.
from baseline_models import (EVENTO, RAIZ, RESULTADOS, TIEMPO, ajustar_cox, brier_ipcw,
                             c_index, cargar, ibs, malla_tiempos, seleccionar_penalizacion)

MODELOS = RAIZ / "models"
FIGURAS = RAIZ / "docs" / "modeling" / "figures" / "deep_learning"

SEMILLA = 42
EPOCAS = 250
PACIENCIA = 25

# DeepHit: 20 intervalos finitos hasta el percentil 95 de los tiempos de evento
NUM_INTERVALOS_DESEADOS = 20
HORIZONTE_CUANTIL = 0.95
PESO_RANKING = 0.10
SIGMA_RANKING = 0.20

N_BOOTSTRAP = 1000
MODELOS_EVAL = ["Kaplan-Meier", "Cox L2", "DeepSurv", "DeepHit"]


def titulo(texto):
    print(f"\n{'=' * 70}\n{texto}\n{'=' * 70}")


def guardar(nombre):
    FIGURAS.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIGURAS / f"{nombre}.png", dpi=120)
    plt.close("all")
    print(f"  Figura: {(FIGURAS / f'{nombre}.png').relative_to(RAIZ)}")


def arreglos(df):
    """X en float32 (lo que esperan las capas de Keras), tiempo y evento."""
    X = df.drop(columns=[TIEMPO, EVENTO]).to_numpy(dtype="float32")
    return X, df[TIEMPO].to_numpy(dtype="float32"), df[EVENTO].to_numpy(dtype="float32")


# ---------------------------------------------------------------------------
# Discretización del tiempo para DeepHit
# ---------------------------------------------------------------------------

class DiscretizadorDeepHit:
    """Intervalos por cuantiles de los tiempos de EVENTO de entrenamiento.

    Van de 0 al percentil 95 (horizonte); la clase adicional representa T > horizonte.
    Los cortes se calculan solo con entrenamiento.
    """

    def __init__(self, t_train, e_train):
        tiempos_evento = np.asarray(t_train[e_train == 1], dtype="float64")
        assert len(tiempos_evento) > NUM_INTERVALOS_DESEADOS
        cortes = np.quantile(
            tiempos_evento, np.linspace(0.0, HORIZONTE_CUANTIL, NUM_INTERVALOS_DESEADOS + 1))
        cortes[0] = 0.0
        self.cortes = np.unique(cortes)
        self.num_intervalos = len(self.cortes) - 1
        self.num_clases = self.num_intervalos + 1
        self.horizonte = float(self.cortes[-1])

    def codificar(self, t, e):
        """Eventos: intervalo (c_k, c_k+1]; una censura en un límite exacto pasa al siguiente."""
        t = np.asarray(t, dtype="float64")
        e = np.asarray(e, dtype="float32")
        extremos = self.cortes[1:]
        bins = np.where(e == 1, np.searchsorted(extremos, t, side="left"),
                        np.searchsorted(extremos, t, side="right"))
        return np.column_stack([np.clip(bins, 0, self.num_intervalos), e]).astype("float32")

    def resumen(self, t, e):
        bins = self.codificar(t, e)[:, 0].astype(int)
        conteos = np.bincount(bins, minlength=self.num_clases)
        eventos = np.bincount(bins, weights=e, minlength=self.num_clases).astype(int)
        return pd.DataFrame({
            "intervalo": [str(i + 1) for i in range(self.num_intervalos)] + ["Cola"],
            "desde_meses": np.r_[self.cortes[:-1], self.horizonte].round(1),
            "hasta_meses": list(self.cortes[1:].round(1)) + ["Sin límite"],
            "pacientes": conteos, "eventos": eventos, "censuradas": conteos - eventos})


# ---------------------------------------------------------------------------
# Funciones de pérdida
# ---------------------------------------------------------------------------

def perdida_cox(y_true, y_pred):
    """Verosimilitud parcial negativa de Cox con empates de Breslow (requiere lote completo)."""
    tiempos = tf.cast(y_true[:, 0], tf.float32)
    eventos = tf.cast(y_true[:, 1], tf.float32)
    eta = tf.reshape(tf.cast(y_pred, tf.float32), [-1])
    orden = tf.argsort(tiempos, direction="DESCENDING", stable=True)
    t, d, r = tf.gather(tiempos, orden), tf.gather(eventos, orden), tf.gather(eta, orden)
    # El conjunto en riesgo de t_i incluye a todas las pacientes con tiempo >= t_i.
    log_acumulado = tf.math.cumulative_logsumexp(r)
    fin_de_empate = tf.searchsorted(-t, -t, side="right") - 1
    log_denominador = tf.gather(log_acumulado, fin_de_empate)
    return -tf.reduce_sum(d * (r - log_denominador)) / tf.maximum(tf.reduce_sum(d), 1.0)


def crear_perdida_deephit(num_intervalos, alpha=PESO_RANKING, sigma=SIGMA_RANKING):
    """DeepHit de evento único: log-verosimilitud con censura + alpha * ranking."""
    def perdida(y_true, y_pred):
        bins = tf.cast(y_true[:, 0], tf.int32)
        eventos = tf.cast(y_true[:, 1], tf.float32)
        p = tf.clip_by_value(tf.cast(y_pred, tf.float32), 1e-7, 1.0)
        n = tf.shape(p)[0]
        indices = tf.stack([tf.range(n), bins], axis=1)
        # Eventos: P(T en su intervalo). Censuras: P(T en su intervalo o después).
        p_evento = tf.gather_nd(p, indices)
        desde_bin = tf.reverse(tf.cumsum(tf.reverse(p, axis=[1]), axis=1), axis=[1])
        p_censura = tf.gather_nd(desde_bin, indices)
        nll = -tf.reduce_mean(eventos * tf.math.log(p_evento) + (1.0 - eventos)
                              * tf.math.log(tf.clip_by_value(p_censura, 1e-7, 1.0)))
        # Ranking: quien muere en k_i debe tener más incidencia acumulada en k_i
        # que las pacientes que siguen vivas después de k_i.
        incidencia = tf.cumsum(p[:, :num_intervalos], axis=1)
        finitos = tf.minimum(bins, num_intervalos - 1)
        inc_i = tf.gather_nd(incidencia, tf.stack([tf.range(n), finitos], axis=1))
        inc_j_en_ki = tf.transpose(tf.gather(incidencia, finitos, axis=1))
        comparables = tf.logical_and(
            tf.expand_dims(tf.logical_and(eventos > 0.5, bins < num_intervalos), 1),
            tf.expand_dims(bins, 1) < tf.expand_dims(bins, 0))
        penal = tf.exp(tf.clip_by_value(-(tf.expand_dims(inc_i, 1) - inc_j_en_ki) / sigma,
                                        -20.0, 20.0))
        mascara = tf.cast(comparables, tf.float32)
        ranking = tf.reduce_sum(penal * mascara) / tf.maximum(tf.reduce_sum(mascara), 1.0)
        return nll + alpha * ranking
    return perdida


# ---------------------------------------------------------------------------
# Modelos y entrenamiento
# ---------------------------------------------------------------------------

def modelo_deepsurv(n_entradas):
    return keras.Sequential([
        keras.layers.Input(shape=(n_entradas,)),
        keras.layers.Dense(32, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-3)),
        keras.layers.Dropout(0.20),
        keras.layers.Dense(16, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-3)),
        keras.layers.Dense(1, use_bias=False),  # log-riesgo; el sesgo se cancela en la pérdida
    ], name="DeepSurv")


def modelo_deephit(n_entradas, num_clases):
    return keras.Sequential([
        keras.layers.Input(shape=(n_entradas,)),
        keras.layers.Dense(32, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-3)),
        keras.layers.Dropout(0.20),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(num_clases, activation="softmax"),
    ], name="DeepHit")


def entrenar(modelo, perdida, lr, X_tr, y_tr, X_va, y_va, lote, mezclar):
    modelo.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss=perdida)
    h = modelo.fit(
        X_tr, y_tr, validation_data=(X_va, y_va), validation_batch_size=len(X_va),
        batch_size=lote, shuffle=mezclar, epochs=EPOCAS, verbose=0,
        callbacks=[
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=PACIENCIA,
                                          restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                              patience=10, min_lr=1e-5)]).history
    print(f"{modelo.name:<9} épocas: {len(h['loss']):>3} | parámetros: {modelo.count_params():>5} | "
          f"mejor pérdida de validación: {min(h['val_loss']):.4f}")
    return h


# ---------------------------------------------------------------------------
# Predicciones: puntaje para el C-index y curvas S(t | x) para el IBS
# ---------------------------------------------------------------------------

class PrediccionDeepSurv:
    """Curvas con el riesgo basal de Breslow estimado solo con entrenamiento."""

    def __init__(self, modelo, X_tr, t_tr, e_tr):
        self.modelo = modelo
        eta = modelo.predict(X_tr, verbose=0).reshape(-1).astype("float64")
        self.desplazamiento = eta.max()  # evita overflow en exp
        riesgos = np.exp(eta - self.desplazamiento)
        self.t_evento, conteos = np.unique(t_tr[e_tr == 1], return_counts=True)
        denominadores = np.array([riesgos[t_tr >= ti].sum() for ti in self.t_evento])
        self.h0 = np.cumsum(conteos / np.maximum(denominadores, 1e-12))

    def puntaje(self, X):
        """Mayor puntaje = mayor supervivencia esperada (convención del C-index)."""
        return -self.modelo.predict(X, verbose=0).reshape(-1)

    def supervivencia(self, X, tiempos):
        idx = np.searchsorted(self.t_evento, tiempos, side="right") - 1
        h0_t = np.where(idx >= 0, self.h0[np.maximum(idx, 0)], 0.0)
        eta = self.modelo.predict(X, verbose=0).reshape(-1).astype("float64")
        riesgo = np.exp(np.clip(eta - self.desplazamiento, -50, 50))
        return np.exp(-riesgo[:, None] * h0_t[None, :])


class PrediccionDeepHit:
    """S(t | x) = 1 - incidencia acumulada de los intervalos terminados hasta t."""

    def __init__(self, modelo, disc):
        self.modelo, self.disc = modelo, disc

    def puntaje(self, X):
        """Tiempo medio de supervivencia restringido al horizonte (RMST)."""
        pmf = self.modelo.predict(X, verbose=0).astype("float64")
        return pmf @ np.r_[self.disc.cortes[1:], self.disc.horizonte]

    def supervivencia(self, X, tiempos):
        tiempos = np.asarray(tiempos, dtype="float64")
        if tiempos.max() > self.disc.horizonte:
            print(f"  Aviso: DeepHit solo predice hasta {self.disc.horizonte:.1f} meses; "
                  "después de ese punto se usa S(horizonte).")
        pmf = self.modelo.predict(X, verbose=0).astype("float64")
        acumulada = np.concatenate([np.zeros((len(pmf), 1)),
                                    np.cumsum(pmf[:, :self.disc.num_intervalos], axis=1)], axis=1)
        terminados = np.searchsorted(self.disc.cortes[1:],
                                     np.minimum(tiempos, self.disc.horizonte), side="right")
        return np.clip(1.0 - acumulada[:, terminados], 0.0, 1.0)


def verificar_curvas(curvas):
    for nombre, S in curvas.items():
        assert np.isfinite(S).all() and (S >= -1e-7).all() and (S <= 1 + 1e-7).all(), nombre
        assert (np.diff(S, axis=1) <= 1e-6).all(), f"{nombre}: S(t) aumenta"
    print("Curvas de supervivencia válidas: en [0, 1] y no crecientes.")


# ---------------------------------------------------------------------------
# Evaluación
# ---------------------------------------------------------------------------

def contribuciones_brier(train, test, S, tiempos):
    """Aporte de cada paciente al Brier IPCW (misma fórmula que brier_ipcw).

    Permite recalcular el IBS en cada remuestreo bootstrap sin repetir el ajuste.
    """
    kmf_c = KaplanMeierFitter().fit(train[TIEMPO], 1 - train[EVENTO])
    G = lambda t: np.clip(kmf_c.survival_function_at_times(t).values, 1e-8, None)
    T, E = test[TIEMPO].values, test[EVENTO].values
    G_Ti, G_t = G(T - 1e-8), G(tiempos)
    murio_antes = (T[:, None] <= tiempos[None, :]) & (E[:, None] == 1)
    sigue_vivo = T[:, None] > tiempos[None, :]
    return murio_antes * S ** 2 / G_Ti[:, None] + sigue_vivo * (1 - S) ** 2 / G_t[None, :]


def ibs_desde_contribuciones(contrib, tiempos):
    return float(np.trapezoid(contrib.mean(axis=0), tiempos) / (tiempos[-1] - tiempos[0]))


def bootstrap_pareado(test, puntajes, contribs, tiempos):
    """Remuestrea las mismas pacientes para todos los modelos y mide la diferencia frente a Cox."""
    rng = np.random.default_rng(SEMILLA)
    T, E = test[TIEMPO].values, test[EVENTO].values
    muestras = {m: {"C-index": [], "IBS": []} for m in puntajes}
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, len(T), len(T))
        if E[idx].sum() == 0:
            continue
        for m in puntajes:
            muestras[m]["C-index"].append(concordance_index(T[idx], puntajes[m][idx], E[idx]))
            muestras[m]["IBS"].append(ibs_desde_contribuciones(contribs[m][idx], tiempos))
    filas = []
    for m in puntajes:
        for metrica in ["C-index", "IBS"]:
            valores = np.array(muestras[m][metrica])
            dif = valores - np.array(muestras["Cox L2"][metrica])
            fila = {"modelo": m, "metrica": metrica,
                    "ic95_inf": np.percentile(valores, 2.5), "ic95_sup": np.percentile(valores, 97.5)}
            if m != "Cox L2":
                lo, hi = np.percentile(dif, [2.5, 97.5])
                fila.update({"dif_vs_cox_ic95_inf": lo, "dif_vs_cox_ic95_sup": hi,
                             "significativa": not (lo <= 0 <= hi)})
            filas.append(fila)
    return pd.DataFrame(filas)


def evaluar(datos, kmf, cph, deepsurv, deephit):
    titulo("Evaluación (mismas métricas de la línea base)")
    train, val, test = datos["train"], datos["val"], datos["test"]
    X = {n: arreglos(datos[n])[0] for n in ["train", "val", "test"]}

    # C-index de Harrell en las tres particiones (Kaplan-Meier = 0,5 por construcción)
    filas = []
    for nombre in MODELOS_EVAL:
        fila = {"modelo": nombre}
        for part in ["train", "val", "test"]:
            df = datos[part]
            if nombre == "Kaplan-Meier":
                c = 0.5
            elif nombre == "Cox L2":
                c = c_index(cph, df)
            else:
                pred = deepsurv if nombre == "DeepSurv" else deephit
                c = concordance_index(df[TIEMPO], pred.puntaje(X[part]), df[EVENTO])
            fila[f"c_index_{part}"] = c
        filas.append(fila)
    metricas = pd.DataFrame(filas).set_index("modelo")

    # IBS en validación y prueba con la malla de la línea base
    curvas_test, contribs, puntajes_test = {}, {}, {}
    for part, df in [("val", val), ("test", test)]:
        tiempos = malla_tiempos(train, df)
        curvas = {
            "Kaplan-Meier": np.tile(kmf.survival_function_at_times(tiempos).values, (len(df), 1)),
            "Cox L2": cph.predict_survival_function(df, times=tiempos).T.values,
            "DeepSurv": deepsurv.supervivencia(X[part], tiempos),
            "DeepHit": deephit.supervivencia(X[part], tiempos),
        }
        verificar_curvas(curvas)
        for nombre, S in curvas.items():
            metricas.loc[nombre, f"ibs_{part}"] = ibs(tiempos, brier_ipcw(train, df, S, tiempos))
        if part == "test":
            tiempos_test, curvas_test = tiempos, curvas
            for nombre, S in curvas.items():
                contribs[nombre] = contribuciones_brier(train, test, S, tiempos)
                assert np.isclose(ibs_desde_contribuciones(contribs[nombre], tiempos),
                                  metricas.loc[nombre, "ibs_test"]), nombre

    print(f"Malla del IBS en prueba: {tiempos_test[0]:.1f} a {tiempos_test[-1]:.1f} meses "
          f"({len(tiempos_test)} puntos)")
    metricas["dif_c_index_test_vs_cox"] = metricas["c_index_test"] - metricas.loc["Cox L2", "c_index_test"]
    metricas["dif_ibs_test_vs_cox_pct"] = (metricas["ibs_test"] / metricas.loc["Cox L2", "ibs_test"] - 1) * 100
    print(metricas.round(4).to_string())

    # Bootstrap pareado en prueba (sin Kaplan-Meier, cuyo C-index es constante)
    puntajes_test = {"Cox L2": -cph.predict_partial_hazard(test).values,
                     "DeepSurv": deepsurv.puntaje(X["test"]),
                     "DeepHit": deephit.puntaje(X["test"])}
    print(f"\nBootstrap pareado en prueba ({N_BOOTSTRAP} remuestreos)...")
    boot = bootstrap_pareado(test, puntajes_test,
                             {m: contribs[m] for m in puntajes_test}, tiempos_test)
    print(boot.round(4).to_string(index=False))
    return metricas, boot, curvas_test, tiempos_test


# ---------------------------------------------------------------------------
# Figuras, tablas y persistencia
# ---------------------------------------------------------------------------

def graficar_aprendizaje(historiales):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, (nombre, h) in zip(axes, historiales.items()):
        ax.plot(h["loss"], label="Entrenamiento")
        ax.plot(h["val_loss"], label="Validación")
        mejor = int(np.argmin(h["val_loss"]))
        ax.axvline(mejor, color="grey", ls="--", lw=1, label=f"Mejor época ({mejor + 1})")
        ax.set_title(nombre)
        ax.set_xlabel("Época")
        ax.set_ylabel("Pérdida")
        ax.legend()
    guardar("01_curvas_aprendizaje")


def graficar_brier(datos, curvas_test, tiempos, metricas):
    fig, ax = plt.subplots(figsize=(8, 5))
    for nombre, S in curvas_test.items():
        bs = brier_ipcw(datos["train"], datos["test"], S, tiempos)
        ax.plot(tiempos, bs, label=f"{nombre} (IBS={metricas.loc[nombre, 'ibs_test']:.3f})")
    ax.set_xlabel("Meses")
    ax.set_ylabel("Brier Score (IPCW)")
    ax.set_title("Brier Score en el tiempo - conjunto de prueba")
    ax.legend()
    guardar("02_brier_score")


def graficar_supervivencia(test, curvas_test, tiempos):
    fig, ax = plt.subplots(figsize=(8, 5))
    KaplanMeierFitter().fit(test[TIEMPO], test[EVENTO], label="Kaplan-Meier observado (prueba)") \
        .plot_survival_function(ax=ax, color="black")
    for nombre in ["Cox L2", "DeepSurv", "DeepHit"]:
        ax.plot(tiempos, curvas_test[nombre].mean(axis=0), lw=2, label=f"{nombre} (promedio)")
    ax.set_xlim(0, tiempos[-1])
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("Meses desde el diagnóstico")
    ax.set_ylabel("Probabilidad de supervivencia")
    ax.set_title("Supervivencia promedio predicha frente a Kaplan-Meier (prueba)")
    ax.legend(fontsize=8)
    guardar("03_supervivencia_promedio")


def imprimir_tablas(metricas, boot):
    titulo("Tablas para docs/modeling/baseline_models.md")
    f = lambda x: f"{round(float(x), 3) + 0.0:.3f}".replace(".", ",")
    print("| Modelo | C-index entrenamiento | C-index validación | C-index prueba | "
          "IBS validación | IBS prueba |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for m, r in metricas.iterrows():
        print(f"| {m} | {f(r['c_index_train'])} | {f(r['c_index_val'])} | {f(r['c_index_test'])} | "
              f"{f(r['ibs_val'])} | {f(r['ibs_test'])} |")
    print("\n| Modelo | Métrica | IC 95 % | Diferencia vs Cox | IC 95 % de la diferencia | "
          "¿Significativa? |")
    print("| --- | --- | --- | ---: | --- | --- |")
    for _, r in boot.iterrows():
        col = "c_index_test" if r["metrica"] == "C-index" else "ibs_test"
        ic = f"[{f(r['ic95_inf'])}; {f(r['ic95_sup'])}]"
        if r["modelo"] == "Cox L2":
            print(f"| Cox L2 | {r['metrica']} | {ic} | — | — | — |")
        else:
            dif = metricas.loc[r["modelo"], col] - metricas.loc["Cox L2", col]
            ic_dif = f"[{f(r['dif_vs_cox_ic95_inf'])}; {f(r['dif_vs_cox_ic95_sup'])}]"
            print(f"| {r['modelo']} | {r['metrica']} | {ic} | {f(dif)} | {ic_dif} | "
                  f"{'Sí' if r['significativa'] else 'No'} |")


def guardar_resultados(modelos, disc, deepsurv, metricas, boot, resumen_intervalos):
    MODELOS.mkdir(parents=True, exist_ok=True)
    for nombre, modelo in modelos.items():
        modelo.save(MODELOS / f"{nombre.lower()}.keras")
    np.savez(MODELOS / "deep_learning_aux.npz", deepsurv_t=deepsurv.t_evento,
             deepsurv_h0=deepsurv.h0, deepsurv_shift=deepsurv.desplazamiento,
             deephit_cortes=disc.cortes)
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    metricas.round(4).to_csv(RESULTADOS / "deep_learning_metrics.csv")
    boot.round(4).to_csv(RESULTADOS / "deep_learning_bootstrap.csv", index=False)
    resumen_intervalos.to_csv(RESULTADOS / "deephit_intervalos.csv", index=False)
    print(f"Modelos en {MODELOS.relative_to(RAIZ)}/ | métricas en {RESULTADOS.relative_to(RAIZ)}/")


def main():
    keras.utils.set_random_seed(SEMILLA)
    datos = cargar()
    X_tr, t_tr, e_tr = arreglos(datos["train"])
    X_va, t_va, e_va = arreglos(datos["val"])

    titulo("Líneas base (mismo procedimiento de baseline_models.py)")
    kmf = KaplanMeierFitter().fit(datos["train"][TIEMPO], datos["train"][EVENTO])
    penalizacion, _ = seleccionar_penalizacion(datos)
    cph = ajustar_cox(datos["train"], penalizacion)

    titulo("Discretización del tiempo para DeepHit")
    disc = DiscretizadorDeepHit(t_tr, e_tr)
    resumen_intervalos = disc.resumen(t_tr, e_tr)
    print(f"{disc.num_intervalos} intervalos + 1 cola; horizonte = {disc.horizonte:.1f} meses")
    print(resumen_intervalos.to_string(index=False))

    titulo("Entrenamiento de DeepSurv y DeepHit")
    n = X_tr.shape[1]
    ds, dh = modelo_deepsurv(n), modelo_deephit(n, disc.num_clases)
    historiales = {
        # La verosimilitud parcial necesita el lote completo para formar los conjuntos en riesgo.
        "DeepSurv": entrenar(ds, perdida_cox, 0.001, X_tr, np.stack([t_tr, e_tr], axis=1),
                             X_va, np.stack([t_va, e_va], axis=1), lote=len(X_tr), mezclar=False),
        "DeepHit": entrenar(dh, crear_perdida_deephit(disc.num_intervalos), 0.001,
                            X_tr, disc.codificar(t_tr, e_tr), X_va, disc.codificar(t_va, e_va),
                            lote=128, mezclar=True),
    }
    graficar_aprendizaje(historiales)

    deepsurv = PrediccionDeepSurv(ds, X_tr, t_tr, e_tr)
    deephit = PrediccionDeepHit(dh, disc)
    metricas, boot, curvas_test, tiempos_test = evaluar(datos, kmf, cph, deepsurv, deephit)

    graficar_brier(datos, curvas_test, tiempos_test, metricas)
    graficar_supervivencia(datos["test"], curvas_test, tiempos_test)
    imprimir_tablas(metricas, boot)
    guardar_resultados({"DeepSurv": ds, "DeepHit": dh}, disc, deepsurv, metricas, boot,
                       resumen_intervalos)


if __name__ == "__main__":
    main()
