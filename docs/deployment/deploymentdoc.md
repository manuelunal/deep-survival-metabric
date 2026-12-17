# Documentación del despliegue — METABRIC

## 1. Propósito y alcance

Este documento describe cómo instalar, configurar, ejecutar, consumir y mantener la **API REST de supervivencia en cáncer de mama** del proyecto académico METABRIC. La implementación de la Fase 4 ofrece predicciones con **DeepSurv** a través de FastAPI; la selección del modelo se documenta en [`../modeling/model_report.md`](../modeling/model_report.md).

El servicio está destinado a **demostración y experimentación académica**. No constituye una herramienta diagnóstica ni debe utilizarse para decisiones clínicas. Las probabilidades son estimaciones derivadas de METABRIC, no garantías individuales.

## 2. Componentes y flujo de inferencia

```text
Cliente HTTP (JSON)
   │
   ▼
FastAPI — scripts/deployment/api.py
   ├─ Validación Pydantic — esquemas.py (20 campos clínicos)
   ├─ Autenticación opcional — API_KEY / X-API-Key
   ▼
Modelo MLflow pyfunc — models/modelo_final/
   ├─ esquema.json — variables y reglas de transformación
   ├─ preprocesador.joblib — imputación, escalado y one-hot ajustados en entrenamiento
   └─ parametros.npz — pesos de DeepSurv y riesgo basal de Breslow
   ▼
Puntaje de log-riesgo + grupo de riesgo + S(t) por horizonte
   ▼
Respuesta JSON
```

El modelo empaquetado se evalúa con **NumPy**, sin necesidad de TensorFlow durante la **inferencia**. TensorFlow sí se requiere para reproducir el entrenamiento o volver a exportar la red original. El paquete se registró en MLflow como `metabric-supervivencia`, versión `1`, alias `champion`, tipo `DeepSurv` (según `models/modelo_final/registro.json` incluido en esta versión del repositorio).

La API recibe hasta **20 variables clínicas de entrada** (opcionales, sujetas a imputación) que se transforman en **42 predictores**. Los datos originales y los modelos intermedios no son necesarios para servir el paquete ya exportado.

## 3. Requisitos y archivos necesarios

- **Python 3.12** para la ejecución local, según el entorno documentado por el proyecto.
- Acceso al repositorio con `models/modelo_final/` y `scripts/deployment/`.
- Dependencias del paquete del modelo: `models/modelo_final/requirements.txt`.
- Dependencias de la API y pruebas: `scripts/deployment/requirements-api.txt`.
- Opcional: Docker para ejecutar el servicio dentro de un contenedor.

Archivos relevantes:

| Ruta | Función |
| --- | --- |
| `scripts/deployment/api.py` | Endpoints HTTP, carga del modelo y registro de tiempos de respuesta |
| `scripts/deployment/esquemas.py` | Contratos JSON, validaciones y ejemplo de paciente |
| `scripts/deployment/modelo_supervivencia.py` | Lógica de preprocesamiento y predicción empaquetable |
| `scripts/deployment/test_api.py` | Pruebas automatizadas de endpoints y validación |
| `scripts/deployment/registrar_modelo.py` | Reconstrucción, verificación, registro en MLflow y exportación |
| `models/modelo_final/` | Modelo listo para servir: artefactos, metadatos y dependencias |
| `Dockerfile` y `.dockerignore` | Imagen para despliegue en contenedor |

## 4. Instalación y ejecución local

Ejecutar **desde la raíz del repositorio** (donde está `README.md`):

```bash
conda create -n metabric-api python=3.12 -y
conda activate metabric-api
python -m pip install -r models/modelo_final/requirements.txt -r scripts/deployment/requirements-api.txt
uvicorn scripts.deployment.api:app --host 127.0.0.1 --port 8000
```

Si ya está instalado el entorno completo del proyecto, se puede emplear el procedimiento del `README.md`:

```bash
python -m pip install -r requirements.txt
python -m pip install -r scripts/deployment/requirements-api.txt
uvicorn scripts.deployment.api:app --reload
```

**Importante:** no hay que entrenar de nuevo DeepSurv para arrancar esta versión: el ZIP suministrado incluye `models/modelo_final/`. Si esa carpeta no existe en otro clon del repositorio, se debe ejecutar primero la secuencia de preparación, entrenamiento y exportación indicada en la sección de mantenimiento.

Comprobación básica:

```bash
curl http://127.0.0.1:8000/salud
```

La respuesta esperada **si el modelo se cargó** es:

```json
{"estado": "ok", "modelo_cargado": true}
```

Si el modelo no carga, `/salud` informa `estado: "error"`, `modelo_cargado: false` y un campo `detalle`. Las rutas que requieren un modelo disponible responderán **503**.

La documentación Swagger se encuentra en `http://127.0.0.1:8000/docs`; la ruta raíz (`/`) redirige a esta interfaz.

## 5. Configuración

| Variable | Comportamiento |
| --- | --- |
| `MODEL_URI` | Ubicación del modelo MLflow. Por defecto usa `models/modelo_final/` en ejecución local. En Docker se define como `/app/modelo`. |
| `API_KEY` | Opcional. Si está definida, los endpoints de predicción exigen `X-API-Key` con el mismo valor. |
| `MLFLOW_TRACKING_URI` | Se usa al registrar o cargar por una URI de Model Registry, por ejemplo `models:/metabric-supervivencia@champion`. |
| `WORKERS` | En Docker vale `2` por defecto; configura el número de procesos Uvicorn. |

Ejemplo de protección de peticiones en un entorno local de demostración:

```bash
export API_KEY="cambiar-por-una-clave-segura"
uvicorn scripts.deployment.api:app --host 127.0.0.1 --port 8000
```

La variable debe establecerse **antes** de iniciar el servicio. No almacenar claves reales en GitHub. La autenticación por clave es un control básico, no reemplaza TLS/HTTPS, gestión segura de secretos ni políticas de acceso de producción.

## 6. Endpoints disponibles

| Método | Ruta | Función | Clave de API si está configurada |
| --- | --- | --- | --- |
| `GET` | `/salud` | Estado del servicio y del modelo | No |
| `GET` | `/modelo` | Metadatos, versión, arquitectura, variables y cortes de riesgo | No |
| `POST` | `/predecir` | Predicción de una paciente | Sí |
| `POST` | `/predecir?incluir_curva=true` | Predicción con curva de 0 a 240 meses, en pasos de 6 | Sí |
| `POST` | `/predecir/lote` | Predicción de 1 a 500 pacientes | Sí |
| `GET` | `/docs` | Interfaz Swagger | No |

### 6.1. Predicción individual

Ejemplo **de demostración, con datos ficticios y campos parciales**:

```bash
curl -X POST "http://127.0.0.1:8000/predecir" \
  -H "Content-Type: application/json" \
  -d '{"edad_diagnostico": 58, "ganglios_positivos": 1, "receptor_estrogeno": "Positive"}'
```

Con `API_KEY` activa, agregar `-H "X-API-Key: <CLAVE_CONFIGURADA>"`.

El JSON de salida incluye:

- `modelo`: nombre, versión y tipo (`DeepSurv`).
- `prediccion.puntaje_riesgo`: **log-riesgo relativo**; un valor mayor implica riesgo estimado mayor.
- `prediccion.grupo_riesgo`: `bajo`, `intermedio` o `alto`, según terciles del puntaje en entrenamiento.
- `prediccion.supervivencia`: probabilidades para `12_meses`, `36_meses`, `60_meses` y `120_meses`.
- `prediccion.mediana_supervivencia_meses`: primer mes en que la curva estimada alcanza 0,5; puede ser `null` si no se alcanza dentro del seguimiento representado.
- `prediccion.variables_imputadas`: nombres de los campos omitidos o nulos que el modelo imputó.
- `prediccion.curva`: `null` por defecto o puntos de la curva si se pide `incluir_curva=true`.
- `aviso`: advertencia sobre el alcance exclusivamente académico.

Los valores numéricos de salida se calculan al ejecutar el modelo, por lo que **no se proporcionan resultados simulados como si fueran predicciones verificadas**.

### 6.2. Predicción con curva completa

```bash
curl -X POST "http://127.0.0.1:8000/predecir?incluir_curva=true" \
  -H "Content-Type: application/json" \
  -d '{"edad_diagnostico": 58, "ganglios_positivos": 1, "receptor_estrogeno": "Positive"}'
```

Agrega 41 puntos de supervivencia desde **0 hasta 240 meses**, en incrementos de 6 meses.

### 6.3. Predicciones por lote

```bash
curl -X POST "http://127.0.0.1:8000/predecir/lote" \
  -H "Content-Type: application/json" \
  -d '{"pacientes": [
    {"edad_diagnostico": 58, "ganglios_positivos": 1},
    {"edad_diagnostico": 70, "ganglios_positivos": 4}
  ]}'
```

La respuesta contiene `modelo`, una lista `predicciones` y `aviso`. El tamaño del lote debe estar entre **1 y 500**.

### 6.4. Campos y validación

Los **20 campos** se definen en `scripts/deployment/esquemas.py`, con sus tipos, categorías permitidas y rangos. Los campos ausentes son opcionales y se imputan usando parámetros del entrenamiento. Algunos ejemplos:

| Campo JSON | Regla |
| --- | --- |
| `edad_diagnostico` | Número entre 18 y 100 años |
| `tamano_tumor_mm` | Número mayor que 0 y hasta 250 |
| `ganglios_positivos` | Entero entre 0 y 60 |
| `grado_histologico` | 1, 2 o 3 |
| `receptor_estrogeno` | `Positive` o `Negative` |
| `quimioterapia`, `hormonoterapia`, `radioterapia` | Booleanos (`true`/`false`) |
| `subtipo_pam50` | Categorías definidas en el esquema, por ejemplo `LumA`, `LumB`, `Her2`, `Basal` |

Los campos desconocidos y los valores inválidos producen **HTTP 422**. Si se exige `API_KEY` y falta o es incorrecta, las rutas protegidas producen **HTTP 401**. El encabezado de respuesta `X-Tiempo-Respuesta-ms` expone el tiempo de procesamiento HTTP en milisegundos.

## 7. Despliegue con Docker

Desde la raíz del repositorio:

```bash
docker build -t metabric-api .
docker run --rm -p 8000:8000 --name metabric-api metabric-api
```

Abrir `http://127.0.0.1:8000/docs` o consultar `http://127.0.0.1:8000/salud`.

El `Dockerfile` usa `python:3.12-slim`, copia el modelo exportado y el código de la API, expone el puerto **8000**, ejecuta el servicio con Uvicorn y configura una verificación de salud contra `/salud`. Se ejecuta con un usuario sin privilegios. Su imagen de inferencia no instala TensorFlow.

Con clave de API habilitada:

```bash
docker run --rm -p 8000:8000 -e API_KEY="cambiar-por-una-clave-segura" \
  --name metabric-api metabric-api
```

Para detener el servicio ejecutado con `--rm`: `Ctrl+C` en la terminal donde corre o `docker stop metabric-api` desde otra terminal.

## 8. Pruebas y verificación

Las pruebas automáticas existentes cubren: disponibilidad, metadatos, predicción válida, monotonicidad de la curva, imputación, validación de entradas, predicción por lote y consistencia entre predicción individual y por lote.

```bash
python -m pytest scripts/deployment -v
```

Antes de entregar, verificar al menos:

1. `GET /salud` devuelve `modelo_cargado: true`.
2. `GET /modelo` describe DeepSurv, **42 predictores** y **20 campos de entrada**.
3. `POST /predecir` devuelve las cuatro probabilidades de supervivencia y las variables imputadas.
4. `POST /predecir?incluir_curva=true` devuelve una función no creciente.
5. Los valores fuera de rango se rechazan con **422**.
6. `POST /predecir/lote` permite de 1 a 500 pacientes.
7. La imagen Docker construye y `/salud` responde desde el contenedor.

> **Estado de verificación de esta documentación:** se revisaron los archivos incluidos en la rama de Fase 4, se comprobó la sintaxis Python de los scripts de despliegue y el esquema Pydantic mediante ejemplos. En el entorno de revisión no se ejecutó el servidor completo, la suite de pruebas ni Docker; para afirmar que funcionan de extremo a extremo es necesario correr los comandos anteriores.

## 9. Mantenimiento, monitoreo y nuevas versiones

### Seguimiento operativo

- Consultar `GET /salud` para confirmar que el modelo esté cargado.
- Revisar los registros de Uvicorn/FastAPI: método, ruta, código de estado y tiempo de respuesta.
- Supervisar `X-Tiempo-Respuesta-ms`, códigos **401, 422 y 503**, caídas y consumo de recursos.
- Evitar registrar datos clínicos de pacientes o claves de acceso en texto plano.
- No existe en el código compartido un sistema externo de alertas, un tablero de monitoreo ni métricas clínicas de deriva automatizadas; serían ampliaciones futuras.

### Reentrenamiento y actualización

El servicio no reentrena automáticamente. Para actualizar el modelo en un entorno de desarrollo reproducible, ejecutar los scripts del proyecto y registrar una nueva versión:

```bash
python scripts/data_acquisition/main.py
python scripts/preprocessing/main.py
python scripts/training/baseline_models.py
python scripts/training/main.py
python scripts/deployment/registrar_modelo.py --modelo deepsurv
```

La exportación genera `models/modelo_final/`, que contiene los artefactos y dependencias necesarios. **Antes de cambiar el modelo desplegado**, repetir las pruebas, revisar C-index e IBS con el mismo protocolo y evaluar la compatibilidad del esquema de entrada. El registro en MLflow guarda versiones y permite designar un alias como `champion`.

Para ver el seguimiento local de MLflow:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

Abrir `http://127.0.0.1:5001`.

Si el servicio usa el paquete local, actualizar el artefacto, reconstruir la imagen Docker (si aplica) y reiniciar el servicio. Si se utiliza una URI `models:/...@champion`, verificar además la conectividad con el servidor de MLflow y sus permisos.

### Control de versiones y reversión

- Registrar fecha, versión y métricas del modelo antes de publicar uno nuevo.
- Mantener una copia verificable de la versión anterior para volver a servirla si la actualización falla.
- Evitar modificaciones manuales a los pesos y al preprocesador empaquetados.
- Coordinar la actualización de API, modelos y esquemas; usar un Pull Request revisado por otra persona antes de fusionar a `main`.

## 10. Restricciones y uso responsable

La API contiene datos y resultados de un estudio académico retrospectivo. No es un producto clínico validado: se requieren evaluación externa, validación de calibración, revisión de la procedencia temporal de las covariables y controles de seguridad más robustos antes de contemplar un uso asistencial. No enviar historias clínicas reales ni información personal identificable a instancias de demostración.

## 11. Referencias internas

- [`README.md`](../../README.md)
- [`Modelo final`](../modeling/model_report.md)
- [`Líneas base`](../modeling/baseline_models.md)
- [`Comparación Deep Learning`](../modeling/deep_learning_comparison.md)
- [`API`](../../scripts/deployment/api.py)
- [`Esquemas de entrada`](../../scripts/deployment/esquemas.py)
- [`Pruebas`](../../scripts/deployment/test_api.py)
- [`Registro de MLflow`](../../scripts/deployment/registrar_modelo.py)
