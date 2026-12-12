"""Pruebas automáticas de la API.

Requieren el modelo exportado en models/modelo_final/ (registrar_modelo.py).

Uso (desde la raíz del repositorio):
    python -m pytest scripts/deployment -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))
import api  # noqa: E402
from esquemas import EJEMPLO_PACIENTE  # noqa: E402

if not Path(api.MODEL_URI).exists() and not api.MODEL_URI.startswith("models:/"):
    pytest.skip("No hay modelo exportado: ejecute registrar_modelo.py", allow_module_level=True)


@pytest.fixture(scope="module")
def cliente():
    with TestClient(api.app) as c:  # el bloque "with" ejecuta la carga del modelo
        yield c


def test_salud(cliente):
    r = cliente.get("/salud")
    assert r.status_code == 200
    assert r.json() == {"estado": "ok", "modelo_cargado": True}


def test_informacion_del_modelo(cliente):
    r = cliente.get("/modelo")
    assert r.status_code == 200
    info = r.json()
    assert info["predictores"] == 42
    assert len(info["variables_entrada"]) == 20
    assert set(info["grupos_riesgo"]) == {"bajo", "intermedio", "alto"}


def test_prediccion_valida(cliente):
    r = cliente.post("/predecir", json=EJEMPLO_PACIENTE)
    assert r.status_code == 200
    cuerpo = r.json()
    p = cuerpo["prediccion"]
    probabilidades = [p["supervivencia"][f"{h}_meses"] for h in (12, 36, 60, 120)]
    assert all(0.0 <= x <= 1.0 for x in probabilidades)
    assert probabilidades == sorted(probabilidades, reverse=True), "S(t) no puede aumentar"
    assert p["grupo_riesgo"] in {"bajo", "intermedio", "alto"}
    assert p["variables_imputadas"] == []
    assert "No es una herramienta" in cuerpo["aviso"]
    assert "X-Tiempo-Respuesta-ms" in r.headers


def test_curva_completa(cliente):
    r = cliente.post("/predecir?incluir_curva=true", json=EJEMPLO_PACIENTE)
    curva = r.json()["prediccion"]["curva"]
    meses = [punto["mes"] for punto in curva]
    valores = [punto["supervivencia"] for punto in curva]
    assert meses[0] == 0 and meses[-1] == 240
    assert valores[0] == pytest.approx(1.0)
    assert np.all(np.diff(valores) <= 1e-9)


def test_campos_faltantes_se_imputan(cliente):
    parcial = {"edad_diagnostico": 70, "ganglios_positivos": 4, "receptor_estrogeno": "Negative"}
    r = cliente.post("/predecir", json=parcial)
    assert r.status_code == 200
    imputadas = r.json()["prediccion"]["variables_imputadas"]
    assert len(imputadas) == 17 and "edad_diagnostico" not in imputadas


def test_coherencia_clinica(cliente):
    """Con todo lo demás igual, más ganglios comprometidos no deberían bajar el riesgo."""
    pocos = cliente.post("/predecir", json={**EJEMPLO_PACIENTE, "ganglios_positivos": 0}).json()
    muchos = cliente.post("/predecir", json={**EJEMPLO_PACIENTE, "ganglios_positivos": 20}).json()
    assert muchos["prediccion"]["puntaje_riesgo"] >= pocos["prediccion"]["puntaje_riesgo"]


@pytest.mark.parametrize("cambio", [
    {"edad_diagnostico": 150},             # fuera de rango
    {"receptor_estrogeno": "Positivo"},    # categoría no válida
    {"grado_histologico": 5},              # valor no permitido
    {"campo_inexistente": 1},              # campo desconocido
])
def test_entradas_invalidas(cliente, cambio):
    r = cliente.post("/predecir", json={**EJEMPLO_PACIENTE, **cambio})
    assert r.status_code == 422


def test_lote(cliente):
    lote = {"pacientes": [EJEMPLO_PACIENTE, {**EJEMPLO_PACIENTE, "ganglios_positivos": 10}, {}]}
    r = cliente.post("/predecir/lote", json=lote)
    assert r.status_code == 200
    assert len(r.json()["predicciones"]) == 3


def test_lote_coincide_con_prediccion_individual(cliente):
    individual = cliente.post("/predecir", json=EJEMPLO_PACIENTE).json()["prediccion"]
    lote = cliente.post("/predecir/lote", json={"pacientes": [EJEMPLO_PACIENTE]}).json()
    assert lote["predicciones"][0]["puntaje_riesgo"] == individual["puntaje_riesgo"]
