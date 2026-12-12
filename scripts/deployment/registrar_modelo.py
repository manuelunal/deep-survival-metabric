"""Registra el modelo final en MLflow y lo exporta para el despliegue.

Pasos:

1. Reconstruye el preprocesador con las mismas funciones y la misma partición
   de scripts/preprocessing/main.py, y comprueba que reproduce exactamente los
   archivos de data/processed/.
2. Toma el modelo final:
   - deepsurv (por defecto): la red entrenada por scripts/training/main.py
     (models/deepsurv.keras y models/deep_learning_aux.npz).
   - cox: el Cox L2 de scripts/training/baseline_models.py.
3. Convierte el modelo a un formato que se evalúa con NumPy y verifica que sus
   predicciones coinciden con las del modelo original.
4. Registra en MLflow los parámetros, las métricas (C-index e IBS con el mismo
   protocolo de la línea base) y el modelo empaquetado (pyfunc), lo inscribe en
   el Model Registry y le asigna el alias indicado (por defecto, "champion").
5. Descarga la versión registrada en models/modelo_final/, que es lo que usa la
   API y lo que se copia en la imagen de Docker.

Uso (desde la raíz del repositorio):
    python scripts/preprocessing/main.py
    python scripts/training/main.py              # solo para --modelo deepsurv
    python scripts/deployment/registrar_modelo.py [--modelo deepsurv|cox]

Por defecto MLflow guarda el seguimiento en mlflow.db y los artefactos en
mlruns/, en la raíz del repositorio. Para usar un servidor de MLflow, defina la
variable de entorno MLFLOW_TRACKING_URI. Para ver los experimentos:
    mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

import argparse
import importlib.util
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # oculta mensajes informativos de TensorFlow
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import joblib
import mlflow
import numpy as np
import pandas as pd
import sklearn
from lifelines.utils import concordance_index
from mlflow.models import ModelSignature
from mlflow.tracking import MlflowClient
from mlflow.types import ColSpec, Schema

RAIZ = Path(__file__).resolve().parents[2]
DIR_DESPLIEGUE = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR_DESPLIEGUE))
sys.path.insert(0, str(RAIZ / "scripts" / "training"))

from modelo_supervivencia import HORIZONTES_MESES, ModeloSupervivencia  # noqa: E402

import baseline_models as linea_base  # noqa: E402

MODELOS = RAIZ / "models"
EXPORTACION = MODELOS / "modelo_final"
TRACKING_POR_DEFECTO = f"sqlite:///{RAIZ / 'mlflow.db'}"
EXPERIMENTO = "metabric-supervivencia"
NOMBRE_REGISTRO = "metabric-supervivencia"


def importar_desde_ruta(nombre, ruta):
    """Importa un script del repositorio sin chocar con otros archivos llamados main.py."""
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


prep = importar_desde_ruta("preprocesamiento", RAIZ / "scripts" / "preprocessing" / "main.py")


def titulo(texto):
    print(f"\n{'=' * 70}\n{texto}\n{'=' * 70}")


# ---------------------------------------------------------------------------
# 1. Preprocesador
# ---------------------------------------------------------------------------

def reconstruir_preprocesador():
    """Repite el preprocesamiento y ajusta el ColumnTransformer con entrenamiento."""
    titulo("1. Preprocesador (mismas funciones y partición que scripts/preprocessing/main.py)")
    crudo = prep.eliminar_variables(prep.filtrar_registros(prep.cargar()))
    df = prep.transformar_sesgadas(prep.codificar(prep.limpiar_categorias(crudo)))
    X_train, X_val, X_test, y_train, y_val, y_test = prep.particionar(df)

    preprocesador = prep.construir_preprocesador()
    X_train_p = preprocesador.fit_transform(X_train)

    # Debe reproducir exactamente los archivos que usaron los modelos
    for nombre, X in [("train", X_train), ("val", X_val), ("test", X_test)]:
        guardado = pd.read_csv(prep.SALIDA / f"metabric_{nombre}.csv").drop(columns=["tiempo", "evento"])
        nuevo = preprocesador.transform(X)
        assert list(nuevo.columns) == list(guardado.columns), f"{nombre}: columnas distintas"
        assert np.allclose(nuevo.to_numpy(), guardado.to_numpy(), atol=1e-6), \
            f"{nombre}: el preprocesador no reproduce data/processed. Vuelva a correr el preprocesamiento."
    print("El preprocesador reproduce exactamente data/processed/ (entrenamiento, validación y prueba).")

    # Filas originales (antes de codificar) de prueba: sirven para verificar el paquete completo
    columnas = prep.COL_CONTINUAS + prep.COL_ORDINALES + prep.COL_BINARIAS + prep.COL_NOMINALES
    crudo_test = crudo.loc[X_test.index, columnas]
    return preprocesador, list(X_train_p.columns), columnas, crudo_test


def construir_esquema(preprocesador, predictores, columnas_entrada, info_modelo):
    nominales = preprocesador.named_transformers_["nom"].named_steps["ohe"]
    categorias_tipo = list(nominales.categories_[prep.COL_NOMINALES.index("Cancer Type Detailed")])
    return {
        "columnas_entrada": columnas_entrada,
        "columnas_numericas": prep.COL_CONTINUAS + ["Neoplasm Histologic Grade", "Tumor Stage"],
        "columnas_texto": prep.COL_BINARIAS + ["Cellularity", "Cancer Type Detailed",
                                               "Pam50 + Claudin-low subtype"],
        "columna_tipo_cancer": "Cancer Type Detailed",
        "columna_pam50": "Pam50 + Claudin-low subtype",
        "columna_cluster": "Integrative Cluster",
        "categorias_tipo_cancer": categorias_tipo,
        "mapas_binarios": prep.MAPAS_BINARIOS,
        "mapa_celularidad": prep.MAPA_CELULARIDAD,
        "columnas_log1p": prep.NUM_SESGADAS,
        "predictores": predictores,
        "horizontes_meses": list(HORIZONTES_MESES),
        "modelo": info_modelo,
    }


# ---------------------------------------------------------------------------
# 2. Modelo final en formato NumPy
# ---------------------------------------------------------------------------

def parametros_deepsurv(X_test):
    """Pesos de la red entrenada por scripts/training/main.py y su riesgo basal."""
    from tensorflow import keras

    ruta_red, ruta_aux = MODELOS / "deepsurv.keras", MODELOS / "deep_learning_aux.npz"
    if not ruta_red.exists() or not ruta_aux.exists():
        raise FileNotFoundError("No se encontró el modelo DeepSurv. Ejecute primero "
                                "python scripts/training/main.py")
    red = keras.models.load_model(ruta_red, compile=False)
    aux = np.load(ruta_aux)

    pesos, activaciones = {}, []
    for capa in red.layers:
        if isinstance(capa, keras.layers.Dense):
            valores = capa.get_weights()
            W = valores[0].astype(float)
            b = valores[1].astype(float) if capa.use_bias else np.zeros(W.shape[1])
            i = len(activaciones)
            pesos[f"W{i}"], pesos[f"b{i}"] = W, b
            activaciones.append(capa.get_config()["activation"])

    capas = [(pesos[f"W{i}"], pesos[f"b{i}"], a) for i, a in enumerate(activaciones)]
    original = red.predict(X_test.astype("float32"), verbose=0).reshape(-1)
    assert np.allclose(evaluar_red(capas, X_test), original, atol=1e-4), \
        "La red en NumPy no reproduce las predicciones de Keras"
    print(f"Red DeepSurv: {len(activaciones)} capas densas {activaciones}; "
          "las predicciones en NumPy coinciden con Keras.")
    base = {"t_base": aux["deepsurv_t"], "h0": aux["deepsurv_h0"],
            "desplazamiento": float(aux["deepsurv_shift"])}
    info = {"tipo": "DeepSurv", "arquitectura": "MLP 32-16 (ReLU), salida lineal (log-riesgo)",
            "parametros_entrenables": int(red.count_params())}
    return pesos, activaciones, base, info


def parametros_cox():
    """Cox L2 con la penalización elegida en validación por baseline_models.py."""
    datos = linea_base.cargar()
    penalizacion, _ = linea_base.seleccionar_penalizacion(datos)
    cph = linea_base.ajustar_cox(datos["train"], penalizacion)
    beta = cph.params_.to_numpy(dtype=float)
    media = cph._norm_mean.reindex(cph.params_.index).to_numpy(dtype=float)
    pesos = {"W0": beta[:, None], "b0": np.array([-(media @ beta)])}
    base = {"t_base": cph.baseline_cumulative_hazard_.index.to_numpy(dtype=float),
            "h0": cph.baseline_cumulative_hazard_.iloc[:, 0].to_numpy(dtype=float),
            "desplazamiento": 0.0}
    info = {"tipo": "Cox L2", "arquitectura": f"Cox de riesgos proporcionales (penalizer={penalizacion})",
            "parametros_entrenables": int(len(beta))}
    return pesos, ["linear"], base, info


def evaluar_red(capas, X):
    h = np.asarray(X, dtype=float)
    for W, b, activacion in capas:
        h = h @ W + b
        if activacion == "relu":
            h = np.maximum(h, 0.0)
    return h.reshape(-1)


# ---------------------------------------------------------------------------
# 3. Paquete y verificaciones
# ---------------------------------------------------------------------------

def crear_artefactos(directorio, preprocesador, esquema, pesos, base, cortes):
    rutas = {"esquema": directorio / "esquema.json",
             "preprocesador": directorio / "preprocesador.joblib",
             "parametros": directorio / "parametros.npz"}
    rutas["esquema"].write_text(json.dumps(esquema, ensure_ascii=False, indent=2), encoding="utf-8")
    joblib.dump(preprocesador, rutas["preprocesador"])
    np.savez(rutas["parametros"], **pesos, t_base=base["t_base"], h0=base["h0"],
             desplazamiento=base["desplazamiento"], cortes_riesgo=cortes)
    return {k: str(v) for k, v in rutas.items()}


def cargar_paquete(artefactos):
    modelo = ModeloSupervivencia()
    modelo.load_context(SimpleNamespace(artifacts=artefactos))
    return modelo


def evaluar(modelo, datos):
    """C-index de Harrell e IBS con IPCW, con las funciones de la línea base."""
    metricas = {}
    X = {k: v.drop(columns=["tiempo", "evento"]).to_numpy(dtype=float) for k, v in datos.items()}
    for nombre, df in datos.items():
        metricas[f"c_index_{nombre}"] = concordance_index(
            df["tiempo"], -modelo.puntaje(X[nombre]), df["evento"])
    for nombre in ["val", "test"]:
        tiempos = linea_base.malla_tiempos(datos["train"], datos[nombre])
        S = modelo.supervivencia(X[nombre], tiempos)
        metricas[f"ibs_{nombre}"] = linea_base.ibs(
            tiempos, linea_base.brier_ipcw(datos["train"], datos[nombre], S, tiempos))
    return metricas


# ---------------------------------------------------------------------------
# 4. MLflow
# ---------------------------------------------------------------------------

def firma_del_modelo(esquema):
    """Entradas opcionales: las variables que falten se imputan como en entrenamiento."""
    numericas = set(esquema["columnas_numericas"])
    entradas = Schema([ColSpec("double" if c in numericas else "string", c, required=False)
                       for c in esquema["columnas_entrada"]])
    salidas = Schema([ColSpec("double", "puntaje_riesgo"), ColSpec("string", "grupo_riesgo")]
                     + [ColSpec("double", f"supervivencia_{h}_meses") for h in HORIZONTES_MESES]
                     + [ColSpec("double", "mediana_supervivencia_meses", required=False)])
    return ModelSignature(inputs=entradas, outputs=salidas)


# Pacientes ficticias para el ejemplo de entrada: el paquete no incluye datos reales
EJEMPLOS_FICTICIOS = [
    {"Age at Diagnosis": 58.4, "Tumor Size": 22.0, "Lymph nodes examined positive": 1.0,
     "Mutation Count": 5.0, "Nottingham prognostic index": 4.04, "Neoplasm Histologic Grade": 2.0,
     "Tumor Stage": 1.0, "Cellularity": "High", "Chemotherapy": "No", "Hormone Therapy": "Yes",
     "Radio Therapy": "Yes", "ER Status": "Positive", "PR Status": "Positive", "HER2 Status": "Negative",
     "Type of Breast Surgery": "Breast Conserving", "Inferred Menopausal State": "Post",
     "Primary Tumor Laterality": "Left", "Cancer Type Detailed": "Breast Invasive Ductal Carcinoma",
     "Pam50 + Claudin-low subtype": "LumA", "Integrative Cluster": "3"},
    {"Age at Diagnosis": 47.0, "Tumor Size": 45.0, "Lymph nodes examined positive": 8.0,
     "Mutation Count": 9.0, "Nottingham prognostic index": 6.2, "Neoplasm Histologic Grade": 3.0,
     "Tumor Stage": 2.0, "Cellularity": "Moderate", "Chemotherapy": "Yes", "Hormone Therapy": "No",
     "Radio Therapy": "Yes", "ER Status": "Negative", "PR Status": "Negative", "HER2 Status": "Positive",
     "Type of Breast Surgery": "Mastectomy", "Inferred Menopausal State": "Pre",
     "Primary Tumor Laterality": "Right", "Cancer Type Detailed": "Breast Mixed Ductal and Lobular Carcinoma",
     "Pam50 + Claudin-low subtype": "Her2", "Integrative Cluster": "5"},
]


def ejemplo_de_entrada(esquema):
    ejemplo = pd.DataFrame(EJEMPLOS_FICTICIOS)[esquema["columnas_entrada"]].astype(object)
    for col in esquema["columnas_numericas"]:
        ejemplo[col] = ejemplo[col].astype(float)
    return ejemplo

def registrar(modelo_cargado, artefactos, ejemplo, info, metricas, args):
    titulo("4. Registro en MLflow")
    uri = os.environ.get("MLFLOW_TRACKING_URI", TRACKING_POR_DEFECTO)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENTO)
    requisitos = [f"mlflow-skinny=={mlflow.__version__}", f"numpy=={np.__version__}",
                  f"pandas=={pd.__version__}", f"scikit-learn=={sklearn.__version__}",
                  f"joblib=={joblib.__version__}"]

    with mlflow.start_run(run_name=f"{args.modelo}-final") as run:
        mlflow.set_tags({"modelo": info["tipo"], "fase": "despliegue",
                         "proyecto": "deep-survival-metabric"})
        mlflow.log_params({"tipo_modelo": info["tipo"], "arquitectura": info["arquitectura"],
                           "parametros_entrenables": info["parametros_entrenables"],
                           "predictores": len(modelo_cargado.esquema["predictores"]),
                           "horizontes_meses": ",".join(map(str, HORIZONTES_MESES))})
        mlflow.log_metrics(metricas)
        figuras = RAIZ / "docs" / "modeling" / "figures" / (
            "deep_learning" if args.modelo == "deepsurv" else "baseline")
        if figuras.exists():
            mlflow.log_artifacts(str(figuras), artifact_path="figuras")
        resultado = mlflow.pyfunc.log_model(
            name="modelo",
            python_model=ModeloSupervivencia(),
            artifacts=artefactos,
            code_paths=[str(DIR_DESPLIEGUE / "modelo_supervivencia.py")],
            signature=firma_del_modelo(modelo_cargado.esquema),
            input_example=ejemplo,
            pip_requirements=requisitos,
            registered_model_name=args.nombre,
        )
        run_id = run.info.run_id

    version = str(resultado.registered_model_version)
    cliente = MlflowClient()
    cliente.set_registered_model_alias(args.nombre, args.alias, version)
    cliente.update_model_version(
        args.nombre, version,
        description=(f"{info['tipo']} | C-index prueba {metricas['c_index_test']:.3f} | "
                     f"IBS prueba {metricas['ibs_test']:.3f}"))
    print(f"Registrado: {args.nombre} versión {version} con alias '{args.alias}' "
          f"(run {run_id}) en {uri}")
    return uri, version, run_id


def exportar(uri, version, run_id, info, metricas, args):
    titulo("5. Exportación para la API y Docker")
    if EXPORTACION.exists():
        shutil.rmtree(EXPORTACION)
    destino = mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/{args.nombre}/{version}", dst_path=str(EXPORTACION))
    registro = {"nombre": args.nombre, "version": version, "alias": args.alias,
                "run_id": run_id, "tracking_uri": uri.replace(f"{RAIZ}/", ""), "tipo": info["tipo"],
                "fecha_registro": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "metricas": {k: round(float(v), 4) for k, v in metricas.items()}}
    (Path(destino) / "registro.json").write_text(
        json.dumps(registro, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Modelo exportado en {EXPORTACION.relative_to(RAIZ)}/")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--modelo", choices=["deepsurv", "cox"], default="deepsurv")
    parser.add_argument("--nombre", default=NOMBRE_REGISTRO, help="Nombre en el Model Registry")
    parser.add_argument("--alias", default="champion", help="Alias de la versión registrada")
    args = parser.parse_args()

    preprocesador, predictores, columnas_entrada, crudo_test = reconstruir_preprocesador()
    datos = {n: pd.read_csv(prep.SALIDA / f"metabric_{n}.csv") for n in ["train", "val", "test"]}
    X_train = datos["train"].drop(columns=["tiempo", "evento"]).to_numpy(dtype=float)
    X_test = datos["test"].drop(columns=["tiempo", "evento"]).to_numpy(dtype=float)

    titulo(f"2. Modelo final: {args.modelo}")
    if args.modelo == "deepsurv":
        pesos, activaciones, base, info = parametros_deepsurv(X_test)
    else:
        pesos, activaciones, base, info = parametros_cox()
    info["activaciones"] = activaciones
    capas = [(pesos[f"W{i}"], pesos[f"b{i}"], a) for i, a in enumerate(activaciones)]
    cortes = np.quantile(evaluar_red(capas, X_train), [1 / 3, 2 / 3])
    print(f"Cortes de los grupos de riesgo (terciles de entrenamiento): {np.round(cortes, 4)}")

    titulo("3. Paquete del modelo y verificaciones")
    with tempfile.TemporaryDirectory() as tmp:
        esquema = construir_esquema(preprocesador, predictores, columnas_entrada, info)
        artefactos = crear_artefactos(Path(tmp), preprocesador, esquema, pesos, base, cortes)
        modelo = cargar_paquete(artefactos)

        # El paquete completo (datos clínicos -> predicción) debe coincidir con el modelo
        # aplicado a los datos ya procesados
        desde_crudo = modelo.predict(None, crudo_test)["puntaje_riesgo"].to_numpy()
        assert np.allclose(desde_crudo, modelo.puntaje(X_test), atol=1e-6), \
            "El paquete no reproduce las predicciones sobre los datos procesados"
        print(f"El paquete reproduce las predicciones de las {len(crudo_test)} pacientes de prueba "
              "a partir de sus datos clínicos originales.")

        metricas = {k: float(v) for k, v in evaluar(modelo, datos).items()}
        print("Métricas:", {k: round(v, 4) for k, v in metricas.items()})

        ejemplo = ejemplo_de_entrada(esquema)
        uri, version, run_id = registrar(modelo, artefactos, ejemplo, info, metricas, args)
    exportar(uri, version, run_id, info, metricas, args)

    print("\nSiguientes pasos:")
    print("  mlflow ui --backend-store-uri sqlite:///mlflow.db     # ver experimentos y versiones")
    print("  uvicorn scripts.deployment.api:app --reload             # levantar la API")


if __name__ == "__main__":
    main()
