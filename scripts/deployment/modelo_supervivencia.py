"""Modelo de supervivencia empaquetado para MLflow (pyfunc).

Recibe los datos clínicos de una o varias pacientes, con los mismos nombres
de columna del dataset METABRIC, y devuelve su puntaje de riesgo, su grupo de
riesgo y su probabilidad de supervivencia a varios horizontes.

El paquete contiene todo lo necesario para predecir sin TensorFlow:

- esquema.json: variables de entrada, mapeos fijos del preprocesamiento
  (binarias, celularidad, log1p) y metadatos del modelo.
- preprocesador.joblib: el ColumnTransformer ajustado con entrenamiento
  (imputación, one-hot y escalado), idéntico al de scripts/preprocessing/main.py.
- parametros.npz: pesos de la red (o coeficientes de Cox), riesgo basal
  acumulado de Breslow y cortes de los grupos de riesgo.

La red se evalúa con NumPy, lo que hace la imagen de despliegue liviana y la
inferencia rápida. El mismo formato sirve para DeepSurv (MLP) y para Cox
(una sola capa lineal), porque ambos comparten S(t|x) = exp(-H0(t) * exp(f(x))).

Este archivo se empaqueta con el modelo (code_paths de MLflow), así que no
debe importar otros módulos del repositorio.
"""

import json
from pathlib import Path

import joblib
import mlflow.pyfunc
import numpy as np
import pandas as pd

HORIZONTES_MESES = (12, 36, 60, 120)
GRUPOS_RIESGO = ("bajo", "intermedio", "alto")


class ModeloSupervivencia(mlflow.pyfunc.PythonModel):
    """Preprocesamiento + red (NumPy) + riesgo basal de Breslow."""

    # ------------------------------------------------------------------
    # Carga
    # ------------------------------------------------------------------
    def load_context(self, context):
        artefactos = context.artifacts
        self.esquema = json.loads(Path(artefactos["esquema"]).read_text(encoding="utf-8"))
        self.preprocesador = joblib.load(artefactos["preprocesador"])
        parametros = np.load(artefactos["parametros"])
        activaciones = self.esquema["modelo"]["activaciones"]
        self.capas = [(parametros[f"W{i}"], parametros[f"b{i}"], act)
                      for i, act in enumerate(activaciones)]
        self.t_base = parametros["t_base"]
        self.h0 = parametros["h0"]
        self.desplazamiento = float(parametros["desplazamiento"])
        self.cortes_riesgo = parametros["cortes_riesgo"]

    # ------------------------------------------------------------------
    # Preprocesamiento (mismas reglas que scripts/preprocessing/main.py)
    # ------------------------------------------------------------------
    @staticmethod
    def _texto(valor):
        if valor is None or (isinstance(valor, float) and np.isnan(valor)):
            return np.nan
        texto = str(valor).strip()
        return texto if texto else np.nan

    @staticmethod
    def _cluster(valor):
        """Integrative Cluster es nominal: 3, 3.0 y '3' representan la misma categoría."""
        if valor is None or (isinstance(valor, float) and np.isnan(valor)):
            return np.nan
        texto = str(valor).strip()
        try:
            numero = float(texto)
            if numero.is_integer():
                return str(int(numero))
        except ValueError:
            pass  # valores como '4ER+' no son números
        return texto or np.nan

    def preparar(self, datos):
        """Convierte los datos clínicos en los 42 predictores que usa el modelo."""
        e = self.esquema
        df = pd.DataFrame(datos).copy()
        for col in e["columnas_entrada"]:
            if col not in df.columns:
                df[col] = np.nan
        df = df[e["columnas_entrada"]].astype(object)

        for col in e["columnas_numericas"]:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
        for col in e["columnas_texto"]:
            df[col] = df[col].map(self._texto).astype(object)

        # PAM50 'NC' (no clasificado) se trata como faltante
        df[e["columna_pam50"]] = df[e["columna_pam50"]].replace("NC", np.nan)
        # Las categorías de tipo histológico no vistas en entrenamiento van a 'Other'
        validas = set(e["categorias_tipo_cancer"])
        col_tipo = e["columna_tipo_cancer"]
        df[col_tipo] = df[col_tipo].map(lambda v: v if pd.isna(v) or v in validas else "Other")

        for col, mapa in e["mapas_binarios"].items():
            df[col] = df[col].map(
                lambda v, m=mapa: m.get(str(v).title(), np.nan) if pd.notna(v) else np.nan
            ).astype(float)
        df["Cellularity"] = df["Cellularity"].map(
            lambda v: e["mapa_celularidad"].get(v, np.nan) if pd.notna(v) else np.nan).astype(float)
        df[e["columna_cluster"]] = df[e["columna_cluster"]].map(self._cluster).astype(object)
        for col in e["columnas_log1p"]:
            df[col] = np.log1p(df[col])

        X = self.preprocesador.transform(df)
        if list(X.columns) != e["predictores"]:
            raise ValueError("Las columnas transformadas no coinciden con las del entrenamiento.")
        return X.to_numpy(dtype=float)

    # ------------------------------------------------------------------
    # Predicción
    # ------------------------------------------------------------------
    def puntaje(self, X):
        """Log-riesgo f(x): mayor puntaje = mayor riesgo de muerte."""
        h = np.asarray(X, dtype=float)
        for W, b, activacion in self.capas:
            h = h @ W + b
            if activacion == "relu":
                h = np.maximum(h, 0.0)
        return h.reshape(-1)

    def supervivencia(self, X, tiempos):
        """S(t|x) = exp(-H0(t) * exp(f(x))), con H0 escalonado (Breslow)."""
        tiempos = np.asarray(tiempos, dtype=float)
        idx = np.searchsorted(self.t_base, tiempos, side="right") - 1
        h0_t = np.where(idx >= 0, self.h0[np.maximum(idx, 0)], 0.0)
        riesgo = np.exp(np.clip(self.puntaje(X) - self.desplazamiento, -50, 50))
        return np.exp(-riesgo[:, None] * h0_t[None, :])

    def mediana(self, X):
        """Primer tiempo en que S(t) <= 0,5; NaN si no se alcanza en el seguimiento."""
        S = self.supervivencia(X, self.t_base)
        alcanzada = S <= 0.5
        primera = np.argmax(alcanzada, axis=1)
        return np.where(alcanzada.any(axis=1), self.t_base[primera], np.nan)

    def grupo(self, puntajes):
        """Terciles del puntaje en entrenamiento: bajo, intermedio o alto."""
        return [GRUPOS_RIESGO[i] for i in np.digitize(puntajes, self.cortes_riesgo)]

    def predict(self, context, model_input, params=None):
        X = self.preparar(model_input)
        puntajes = self.puntaje(X)
        S = self.supervivencia(X, HORIZONTES_MESES)
        salida = pd.DataFrame({"puntaje_riesgo": puntajes, "grupo_riesgo": self.grupo(puntajes)})
        for k, h in enumerate(HORIZONTES_MESES):
            salida[f"supervivencia_{h}_meses"] = S[:, k]
        salida["mediana_supervivencia_meses"] = self.mediana(X)
        return salida
