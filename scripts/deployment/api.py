"""API REST del modelo final de supervivencia (FastAPI).

Carga el modelo empaquetado con MLflow y expone:

- GET  /salud           estado del servicio
- GET  /modelo          versión, métricas y variables del modelo
- POST /predecir        predicción para una paciente (opcional: curva completa)
- POST /predecir/lote   predicción para hasta 500 pacientes
- GET  /docs            documentación interactiva (Swagger)

Variables de entorno:
- MODEL_URI: ruta o URI del modelo. Por defecto models/modelo_final/ (exportado por
  registrar_modelo.py). También acepta una URI del registro, por ejemplo
  models:/metabric-supervivencia@champion (requiere MLFLOW_TRACKING_URI).
- API_KEY: si se define, las predicciones exigen el encabezado X-API-Key.

Uso local (desde la raíz del repositorio):
    uvicorn scripts.deployment.api:app --reload
"""

import json
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import mlflow.pyfunc
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import RedirectResponse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from esquemas import (CAMPOS_A_COLUMNAS, InfoModeloCorta, Lote, Paciente, Prediccion,  # noqa: E402
                      PuntoCurva, RespuestaLote, RespuestaPrediccion)

MODEL_URI = os.getenv("MODEL_URI", str(Path(__file__).resolve().parents[2] / "models" / "modelo_final"))
API_KEY = os.getenv("API_KEY")
AVISO = ("Modelo de uso académico entrenado con la cohorte METABRIC. "
         "No es una herramienta de diagnóstico ni de apoyo a decisiones clínicas.")
MESES_CURVA = np.arange(0, 241, 6)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("api-supervivencia")


def cargar_modelo(uri):
    modelo = mlflow.pyfunc.load_model(uri)
    registro = Path(uri) / "registro.json"
    info = json.loads(registro.read_text(encoding="utf-8")) if registro.exists() else {}
    info.pop("tracking_uri", None)  # ruta interna del servidor: no se expone
    esquema = modelo.unwrap_python_model().esquema
    info.setdefault("nombre", uri.split("/")[1].split("@")[0] if uri.startswith("models:/") else "modelo-local")
    info.setdefault("version", "sin registrar")
    info.setdefault("tipo", esquema["modelo"]["tipo"])
    return modelo, info


@asynccontextmanager
async def ciclo_de_vida(app: FastAPI):
    try:
        app.state.modelo, app.state.info = cargar_modelo(MODEL_URI)
        log.info("Modelo cargado: %s versión %s (%s)", app.state.info["nombre"],
                 app.state.info["version"], MODEL_URI)
    except Exception as error:  # la API arranca, pero /salud reporta el problema
        app.state.modelo, app.state.info = None, {"error": str(error)}
        log.error("No se pudo cargar el modelo desde %s: %s", MODEL_URI, error)
    yield


app = FastAPI(
    title="API de supervivencia en cáncer de mama (METABRIC)",
    version="1.0.0",
    description=("Estima el riesgo y la probabilidad de supervivencia de una paciente con cáncer "
                 "de mama a partir de sus datos clínicos. " + AVISO),
    lifespan=ciclo_de_vida,
)


@app.middleware("http")
async def medir_tiempo(request: Request, call_next):
    inicio = time.perf_counter()
    respuesta = await call_next(request)
    milisegundos = (time.perf_counter() - inicio) * 1000
    respuesta.headers["X-Tiempo-Respuesta-ms"] = f"{milisegundos:.1f}"
    log.info("%s %s %s %.1f ms", request.method, request.url.path, respuesta.status_code, milisegundos)
    return respuesta


def verificar_clave(x_api_key: str | None = Header(default=None)):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Falta el encabezado X-API-Key o no es válido.")


def modelo_disponible(request: Request):
    if request.app.state.modelo is None:
        raise HTTPException(status_code=503, detail="El modelo no está cargado. Revise /salud.")
    return request.app.state.modelo


def a_dataframe(pacientes):
    """Convierte los pacientes de la API al formato de columnas del dataset."""
    filas, imputadas = [], []
    for paciente in pacientes:
        datos = paciente.model_dump()
        imputadas.append([campo for campo, valor in datos.items() if valor is None])
        fila = {}
        for campo, columna in CAMPOS_A_COLUMNAS.items():
            valor = datos[campo]
            if isinstance(valor, bool):
                valor = "Yes" if valor else "No"
            fila[columna] = valor
        filas.append(fila)
    df = pd.DataFrame(filas, columns=list(CAMPOS_A_COLUMNAS.values())).astype(object)
    df = df.where(df.notna(), None)
    numericas = ["Age at Diagnosis", "Tumor Size", "Lymph nodes examined positive", "Mutation Count",
                 "Nottingham prognostic index", "Neoplasm Histologic Grade", "Tumor Stage"]
    for columna in numericas:
        df[columna] = pd.to_numeric(df[columna], errors="coerce").astype(float)
    return df, imputadas


def predecir(modelo, pacientes, incluir_curva=False):
    df, imputadas = a_dataframe(pacientes)
    salida = modelo.predict(df)
    curvas = None
    if incluir_curva:
        interno = modelo.unwrap_python_model()
        curvas = interno.supervivencia(interno.preparar(df), MESES_CURVA)
    predicciones = []
    for i, fila in salida.reset_index(drop=True).iterrows():
        mediana = fila["mediana_supervivencia_meses"]
        predicciones.append(Prediccion(
            puntaje_riesgo=round(float(fila["puntaje_riesgo"]), 4),
            grupo_riesgo=fila["grupo_riesgo"],
            supervivencia={f"{h}_meses": round(float(fila[f"supervivencia_{h}_meses"]), 4)
                           for h in (12, 36, 60, 120)},
            mediana_supervivencia_meses=None if pd.isna(mediana) else round(float(mediana), 1),
            variables_imputadas=imputadas[i],
            curva=None if curvas is None else [
                PuntoCurva(mes=float(m), supervivencia=round(float(s), 4))
                for m, s in zip(MESES_CURVA, curvas[i])],
        ))
    return predicciones


def info_corta(request: Request):
    info = request.app.state.info
    return InfoModeloCorta(nombre=info["nombre"], version=str(info["version"]), tipo=info["tipo"])


@app.get("/", include_in_schema=False)
def inicio():
    return RedirectResponse(url="/docs")


@app.get("/salud", tags=["Servicio"])
def salud(request: Request):
    cargado = request.app.state.modelo is not None
    respuesta = {"estado": "ok" if cargado else "error", "modelo_cargado": cargado}
    if not cargado:
        respuesta["detalle"] = request.app.state.info.get("error")
    return respuesta


@app.get("/modelo", tags=["Servicio"])
def informacion_modelo(request: Request, modelo=Depends(modelo_disponible)):
    esquema = modelo.unwrap_python_model().esquema
    cortes = modelo.unwrap_python_model().cortes_riesgo
    return {
        **request.app.state.info,
        "arquitectura": esquema["modelo"]["arquitectura"],
        "variables_entrada": list(CAMPOS_A_COLUMNAS),
        "predictores": len(esquema["predictores"]),
        "horizontes_meses": esquema["horizontes_meses"],
        "grupos_riesgo": {
            "bajo": f"puntaje < {cortes[0]:.4f}",
            "intermedio": f"{cortes[0]:.4f} <= puntaje < {cortes[1]:.4f}",
            "alto": f"puntaje >= {cortes[1]:.4f}",
        },
        "aviso": AVISO,
    }


@app.post("/predecir", response_model=RespuestaPrediccion, tags=["Predicción"],
          dependencies=[Depends(verificar_clave)])
def predecir_paciente(paciente: Paciente, request: Request,
                      incluir_curva: bool = Query(False, description="Incluye la curva de 0 a 240 meses"),
                      modelo=Depends(modelo_disponible)):
    prediccion = predecir(modelo, [paciente], incluir_curva)[0]
    return RespuestaPrediccion(modelo=info_corta(request), prediccion=prediccion, aviso=AVISO)


@app.post("/predecir/lote", response_model=RespuestaLote, tags=["Predicción"],
          dependencies=[Depends(verificar_clave)])
def predecir_lote(lote: Lote, request: Request, modelo=Depends(modelo_disponible)):
    return RespuestaLote(modelo=info_corta(request), predicciones=predecir(modelo, lote.pacientes),
                         aviso=AVISO)
