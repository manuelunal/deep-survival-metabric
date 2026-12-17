"""Esquemas de entrada y salida de la API (validación con Pydantic)."""

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

# Campo de la API -> columna del dataset METABRIC que espera el modelo
CAMPOS_A_COLUMNAS = {
    "edad_diagnostico": "Age at Diagnosis",
    "tamano_tumor_mm": "Tumor Size",
    "ganglios_positivos": "Lymph nodes examined positive",
    "conteo_mutaciones": "Mutation Count",
    "indice_nottingham": "Nottingham prognostic index",
    "grado_histologico": "Neoplasm Histologic Grade",
    "estadio_tumoral": "Tumor Stage",
    "celularidad": "Cellularity",
    "quimioterapia": "Chemotherapy",
    "hormonoterapia": "Hormone Therapy",
    "radioterapia": "Radio Therapy",
    "receptor_estrogeno": "ER Status",
    "receptor_progesterona": "PR Status",
    "estado_her2": "HER2 Status",
    "tipo_cirugia": "Type of Breast Surgery",
    "estado_menopausico": "Inferred Menopausal State",
    "lateralidad": "Primary Tumor Laterality",
    "tipo_cancer_detallado": "Cancer Type Detailed",
    "subtipo_pam50": "Pam50 + Claudin-low subtype",
    "cluster_integrativo": "Integrative Cluster",
}

Estado = Literal["Positive", "Negative"]

EJEMPLO_PACIENTE = {
    "edad_diagnostico": 58.4,
    "tamano_tumor_mm": 22,
    "ganglios_positivos": 1,
    "conteo_mutaciones": 5,
    "indice_nottingham": 4.04,
    "grado_histologico": 2,
    "estadio_tumoral": 1,
    "celularidad": "High",
    "quimioterapia": False,
    "hormonoterapia": True,
    "radioterapia": True,
    "receptor_estrogeno": "Positive",
    "receptor_progesterona": "Positive",
    "estado_her2": "Negative",
    "tipo_cirugia": "Breast Conserving",
    "estado_menopausico": "Post",
    "lateralidad": "Left",
    "tipo_cancer_detallado": "Breast Invasive Ductal Carcinoma",
    "subtipo_pam50": "LumA",
    "cluster_integrativo": "3",
}


class Paciente(BaseModel):
    """Datos clínicos de una paciente. Todos los campos son opcionales: los que falten
    se imputan con la mediana o la moda del conjunto de entrenamiento."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": EJEMPLO_PACIENTE})

    edad_diagnostico: Optional[float] = Field(None, ge=18, le=100, description="Edad al diagnóstico, en años")
    tamano_tumor_mm: Optional[float] = Field(None, gt=0, le=250, description="Tamaño del tumor, en mm")
    ganglios_positivos: Optional[int] = Field(None, ge=0, le=60, description="Ganglios linfáticos con compromiso tumoral")
    conteo_mutaciones: Optional[int] = Field(None, ge=0, le=100, description="Número de mutaciones detectadas")
    indice_nottingham: Optional[float] = Field(None, ge=1, le=7, description="Índice pronóstico de Nottingham")
    grado_histologico: Optional[Literal[1, 2, 3]] = Field(None, description="Grado histológico")
    estadio_tumoral: Optional[Literal[0, 1, 2, 3, 4]] = Field(None, description="Estadio del tumor")
    celularidad: Optional[Literal["Low", "Moderate", "High"]] = None
    quimioterapia: Optional[bool] = None
    hormonoterapia: Optional[bool] = None
    radioterapia: Optional[bool] = None
    receptor_estrogeno: Optional[Estado] = None
    receptor_progesterona: Optional[Estado] = None
    estado_her2: Optional[Estado] = None
    tipo_cirugia: Optional[Literal["Mastectomy", "Breast Conserving"]] = None
    estado_menopausico: Optional[Literal["Pre", "Post"]] = None
    lateralidad: Optional[Literal["Left", "Right"]] = None
    tipo_cancer_detallado: Optional[Literal[
        "Breast Invasive Ductal Carcinoma", "Breast Invasive Lobular Carcinoma",
        "Breast Mixed Ductal and Lobular Carcinoma", "Invasive Breast Carcinoma",
        "Breast Invasive Mixed Mucinous Carcinoma", "Breast", "Breast Angiosarcoma",
        "Metaplastic Breast Cancer"]] = Field(None, description="Las categorías poco frecuentes se agrupan como 'Other'")
    subtipo_pam50: Optional[Literal["LumA", "LumB", "Her2", "Basal", "Normal", "claudin-low", "NC"]] = None
    cluster_integrativo: Optional[Literal["1", "2", "3", "4ER+", "4ER-", "5", "6", "7", "8", "9", "10"]] = None


class Lote(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pacientes: list[Paciente] = Field(..., min_length=1, max_length=500)


class PuntoCurva(BaseModel):
    mes: float
    supervivencia: float


class Prediccion(BaseModel):
    puntaje_riesgo: float = Field(description="Log-riesgo relativo: mayor valor = mayor riesgo")
    grupo_riesgo: Literal["bajo", "intermedio", "alto"] = Field(
        description="Tercil del puntaje respecto a las pacientes de entrenamiento")
    supervivencia: dict[str, float] = Field(
        description="Probabilidad estimada de seguir viva a 12, 36, 60 y 120 meses")
    mediana_supervivencia_meses: Optional[float] = Field(
        description="Primer mes en que la supervivencia estimada baja de 0,5 (null si no ocurre)")
    variables_imputadas: list[str] = Field(description="Campos no enviados, imputados por el modelo")
    curva: Optional[list[PuntoCurva]] = None


class InfoModeloCorta(BaseModel):
    nombre: str
    version: str
    tipo: str


class RespuestaPrediccion(BaseModel):
    modelo: InfoModeloCorta
    prediccion: Prediccion
    aviso: str


class RespuestaLote(BaseModel):
    modelo: InfoModeloCorta
    predicciones: list[Prediccion]
    aviso: str
