# Documentación de la infraestructura — METABRIC

## 1. Propósito y alcance

Este documento describe la infraestructura sobre la que corre el modelo final del proyecto: los requisitos técnicos, los controles de seguridad, la arquitectura, los costos de ejecutarlo en un equipo local frente a la nube y las tareas para mantener esa infraestructura.

Complementa la [documentación del despliegue](deploymentdoc.md), que explica cómo instalar, configurar y consumir la API y cómo actualizar el modelo. Aquí no se repiten esos pasos. El modelo servido es **DeepSurv** (versión `1` de `metabric-supervivencia` en MLflow, alias `champion`), elegido en el [reporte del modelo final](../modeling/model_report.md).

El servicio es una **demostración académica**. No es una herramienta clínica y la infraestructura descrita no está dimensionada ni certificada para datos reales de pacientes.

## 2. Arquitectura

La infraestructura tiene dos entornos separados: uno de **desarrollo y entrenamiento**, donde se generan y registran los modelos, y uno de **servicio**, que solo contiene el modelo exportado y la API.

```mermaid
flowchart LR
    subgraph ext["Fuentes externas"]
        K["Kaggle / cBioPortal<br/>METABRIC (CSV público)"]
        GH["GitHub<br/>código + models/modelo_final/"]
    end

    subgraph dev["Entorno de desarrollo y entrenamiento (equipo local, Python 3.12)"]
        A["data_acquisition → data/raw/"]
        P["preprocessing → data/processed/"]
        T["training (TensorFlow, CPU)<br/>Cox L2 · DeepSurv · DeepHit"]
        R["registrar_modelo.py"]
        ML[("MLflow local<br/>mlflow.db · mlruns/<br/>Model Registry")]
        A --> P --> T --> R
        R --> ML
    end

    subgraph serv["Entorno de servicio (contenedor Docker, python:3.12-slim)"]
        U["Uvicorn (WORKERS procesos)<br/>puerto 8000"]
        F["FastAPI · api.py<br/>validación Pydantic · X-API-Key opcional"]
        M["Modelo pyfunc (NumPy)<br/>esquema.json · preprocesador.joblib · parametros.npz"]
        U --> F --> M
    end

    C["Cliente HTTP<br/>curl · Swagger /docs · otra aplicación"]

    K --> A
    R -->|exporta| GH
    GH -->|docker build| serv
    C -->|"HTTPS (proxy o nube) / HTTP local"| U
```

| Componente | Dónde corre | Qué contiene | Se versiona en Git |
| --- | --- | --- | --- |
| Datos crudos y procesados | Equipo de desarrollo, `data/` | CSV de METABRIC y particiones | No (se descargan con el script de carga) |
| Entrenamiento | Equipo de desarrollo | TensorFlow, lifelines y scikit-learn | Solo el código |
| Seguimiento y registro | Equipo de desarrollo, `mlflow.db` y `mlruns/` | Parámetros, métricas y versiones del modelo | No |
| Modelo exportado | `models/modelo_final/` (96 KB) | Esquema, preprocesador, pesos (1.920 parámetros) y riesgo basal | Sí |
| API | Contenedor o entorno local | FastAPI, Uvicorn y el modelo pyfunc evaluado con NumPy | Sí (`scripts/deployment/`) |

Dos decisiones simplifican la infraestructura de servicio:

- **Inferencia sin TensorFlow.** La red de DeepSurv (MLP 42-32-16-1) se evalúa con NumPy, así que la imagen no necesita TensorFlow ni GPU.
- **Sin base de datos ni almacenamiento externo.** La API no guarda las peticiones ni las predicciones: cada respuesta se calcula y se devuelve. El modelo viaja dentro de la imagen.

### Arquitectura propuesta en la nube

Para exponer la API fuera del equipo local se propone un servicio de contenedores administrado (Google Cloud Run como referencia; ver la sección 5). El flujo es: GitHub → construcción de la imagen → Artifact Registry → Cloud Run, con HTTPS administrado por el proveedor, la clave de API en Secret Manager y los registros en Cloud Logging.

```mermaid
flowchart LR
    GH["GitHub (main)"] -->|"docker build / Cloud Build"| AR[("Artifact Registry<br/>imagen metabric-api:v1")]
    AR --> CR["Cloud Run<br/>1 vCPU · 1 GiB · 0 a N instancias"]
    SM[("Secret Manager<br/>API_KEY")] --> CR
    CR --> LOG["Cloud Logging y Monitoring<br/>registros, latencia, alertas"]
    C["Cliente"] -->|HTTPS| CR
```

## 3. Requisitos técnicos

### 3.1. Entorno de servicio (API)

Los valores de memoria y latencia se midieron el 18 de diciembre de 2026 levantando la API con Uvicorn (un proceso) en una máquina Linux de 4 vCPU, con las dependencias de `models/modelo_final/requirements.txt` y `scripts/deployment/requirements-api.txt`. Las 12 pruebas de `scripts/deployment/test_api.py` pasaron en ese mismo entorno.

| Medición | Resultado |
| --- | --- |
| Memoria residente por proceso de Uvicorn, con el modelo cargado | ≈ 230 MB (240 MB tras 270 peticiones) |
| `POST /predecir`, una paciente | Mediana 15,5 ms · percentil 95: 17,3 ms (200 peticiones) |
| `POST /predecir?incluir_curva=true` | Mediana 24,0 ms (50 peticiones) |
| `POST /predecir/lote` con 500 pacientes | Mediana 40,9 ms (20 peticiones) |
| Tamaño del modelo exportado | 96 KB |
| Tamaño de las dependencias instaladas | ≈ 420 MB |

Las latencias incluyen el viaje HTTP en la misma máquina. La medición se hizo con Python 3.13; el proyecto y la imagen usan Python 3.12, con las mismas versiones de las librerías del modelo.

Con esos datos, los requisitos son:

| Recurso | Mínimo | Recomendado | Comentario |
| --- | --- | --- | --- |
| CPU | 1 vCPU (puede ser compartida) | 1 a 2 vCPU | La inferencia es una multiplicación de matrices pequeña; la CPU no es el cuello de botella |
| Memoria | 512 MB con `WORKERS=1` | 1 GB con `WORKERS=2` (valor por defecto del `Dockerfile`) | Cada proceso de Uvicorn carga su propia copia del modelo y de las librerías |
| Disco | 1 GB | 2 GB | Imagen estimada en ≈ 0,6 GB sin comprimir (imagen base `python:3.12-slim` más las dependencias); no se pudo construir en el entorno de revisión |
| GPU | No | No | |
| Red | Puerto 8000 (TCP) | HTTPS por proxy inverso o por el proveedor de nube | |
| Sistema operativo | Cualquiera con Docker, o Linux, macOS o Windows con Python 3.12 | Linux con Docker | |

### 3.2. Entorno de desarrollo y entrenamiento

| Recurso | Requisito |
| --- | --- |
| Python | 3.12, con `requirements.txt` (NumPy, pandas, SciPy, scikit-learn, lifelines, TensorFlow ≥ 2.16, MLflow ≥ 3.0, kagglehub) |
| CPU y memoria | Un portátil con 4 núcleos y 8 GB de RAM. DeepSurv tiene 1.920 parámetros y se entrena con 1.386 pacientes en lote completo (146 épocas), así que **no requiere GPU** |
| Disco | ≈ 3 GB para el entorno (TensorFlow es la dependencia más pesada), más unos MB de datos y resultados |
| Red | Acceso a Kaggle para la descarga inicial de los datos y a PyPI para instalar dependencias |
| Credenciales | Cuenta de Kaggle (`kaggle.json`, excluido por `.gitignore`) |

### 3.3. Versiones de software del servicio

| Paquete | Versión | Origen |
| --- | --- | --- |
| Imagen base | `python:3.12-slim` | `Dockerfile` |
| mlflow-skinny | 3.18.1 | `models/modelo_final/requirements.txt` (fijada) |
| numpy | 2.5.5 | ídem |
| pandas | 2.3.3 | ídem |
| scikit-learn | 1.10.0 | ídem |
| joblib | 1.6.0 | ídem |
| fastapi | ≥ 0.110 | `scripts/deployment/requirements-api.txt` |
| uvicorn[standard] | ≥ 0.29 | ídem |
| pydantic | ≥ 2.6 | ídem |

Las versiones del modelo están fijadas porque el preprocesador se serializó con joblib y debe cargarse con la misma versión de scikit-learn. Las de la API solo tienen un mínimo; la sección 6 recomienda fijarlas.

## 4. Seguridad

### 4.1. Datos

- METABRIC es un conjunto **público y anonimizado**. No contiene nombres, documentos ni fechas que identifiquen a las pacientes.
- Los datos **no se suben al repositorio** (`/data/` está en `.gitignore`) ni se copian en la imagen de Docker (`.dockerignore` solo deja pasar `models/modelo_final/` y `scripts/deployment/`).
- La API **no almacena** las entradas ni las predicciones. El registro de cada petición guarda método, ruta, código de estado y tiempo de respuesta, sin el cuerpo de la petición.
- Si en el futuro se usaran datos reales, aplicaría la Ley 1581 de 2012 de protección de datos personales y la Resolución 8430 de 1993, como indica el [project charter](../business_understanding/project_charter.md), y harían falta el aval del Comité de Ética, cifrado en tránsito obligatorio y un acuerdo de tratamiento de datos con el proveedor de nube.

### 4.2. Controles implementados y recomendados

| Riesgo | Control actual | Estado | Recomendación para un entorno expuesto |
| --- | --- | --- | --- |
| Acceso no autorizado a las predicciones | Clave en `API_KEY` y encabezado `X-API-Key` en `/predecir` y `/predecir/lote` | Implementado (opcional) | Activarla siempre fuera del equipo local. Comparar la clave con `hmac.compare_digest` para evitar ataques de tiempo |
| Interceptación del tráfico | Ninguno en la API: Uvicorn sirve HTTP | Pendiente | Publicar solo detrás de HTTPS: proxy inverso (Caddy o Nginx con Let's Encrypt) en local o en una máquina virtual, o el HTTPS administrado de Cloud Run |
| Entradas maliciosas o malformadas | Validación con Pydantic: tipos, rangos, categorías permitidas y rechazo de campos desconocidos (HTTP 422) | Implementado | Mantener |
| Abuso o denegación de servicio | Lote limitado a 500 pacientes | Parcial | Limitar peticiones por cliente en el proxy o en el balanceador, y fijar un máximo de instancias en la nube |
| Escalada de privilegios en el contenedor | Usuario sin privilegios (`uid 1000`) e imagen `slim` | Implementado | Ejecutar con sistema de archivos de solo lectura (`docker run --read-only`) |
| Filtración de secretos | `*.env` y `kaggle.json` en `.gitignore`; la API no expone la ruta interna de MLflow en `/modelo` | Implementado | Guardar `API_KEY` en un gestor de secretos (Secret Manager o variables cifradas del proveedor), nunca en el `Dockerfile` ni en Git |
| Vulnerabilidades en dependencias | Versiones del modelo fijadas | Parcial | Fijar también las de la API, activar Dependabot en GitHub y escanear la imagen (`docker scout cves` o `trivy image`) antes de cada publicación |
| Exposición de información interna | Los errores de carga solo se muestran en `/salud`; no hay CORS abierto | Implementado | Ocultar `/docs` en producción si no se necesita |
| Uso clínico indebido | Aviso en cada respuesta y en la descripción de la API | Implementado | Mantener |

## 5. Costos: local frente a nube

### 5.1. Supuestos

- Tasa de cambio: **3.476,11 COP por dólar** (TRM del 17 de diciembre de 2026).
- Precios publicados por los proveedores en diciembre de 2026, sin impuestos. Región de referencia: `us-central1` para Google Cloud.
- Uso académico: unas pocas miles de predicciones al mes. Cada predicción tarda menos de 20 ms; Cloud Run cobra el tiempo activo redondeado a 100 ms por petición.
- Tarifa de energía en Bogotá, estrato 4: 1.016,94 COP/kWh (noviembre de 2026). Un portátil con la API en reposo consume del orden de 30 W (supuesto).
- No se incluyen horas de personal, que ya están en el presupuesto del charter.

### 5.2. Costo mensual del servicio

| Escenario | Configuración | USD/mes | COP/mes |
| --- | --- | ---: | ---: |
| **A. Local, bajo demanda** | Docker en el portátil de un integrante, encendido 4 h al día durante 20 días | 0 | ≈ 2.400 (energía) |
| A'. Local, permanente | El mismo portátil encendido 24/7 | 0 | ≈ 22.000 (energía) |
| **B. Cloud Run, escala a cero** | 1 vCPU, 1 GiB, mínimo 0 instancias, facturación por petición | 0 | 0 |
| C. Cloud Run, siempre encendido | 1 vCPU, 1 GiB, mínimo 1 instancia, facturación por instancia | ≈ 46,62 | ≈ 162.000 |
| D. AWS Lightsail, contenedor | Plan Micro: 0,25 vCPU compartida, 1 GB | 10 | ≈ 34.800 |
| D'. AWS Lightsail, máquina virtual | 1 GB con IPv4 pública, Docker y Caddy instalados a mano | 7 | ≈ 24.300 |

Cálculo de los escenarios de Cloud Run:

- **B.** La capa gratuita mensual de Cloud Run cubre 180.000 vCPU-segundo, 360.000 GiB-segundo y 2 millones de peticiones. Con un cobro mínimo de 0,1 s por petición, eso alcanza para **1,8 millones de predicciones al mes** antes de pagar. La imagen en Artifact Registry (≈ 0,25 GB comprimida, estimado) queda dentro de los 0,5 GB gratuitos; por encima se cobran unos 0,10 USD por GB al mes.
- **C.** Un mes tiene 2.592.000 segundos. CPU: (2.592.000 − 240.000 gratuitos) × 0,000018 USD = 42,34 USD. Memoria: (2.592.000 − 450.000 gratuitos) × 0,000002 USD = 4,28 USD. Total: 46,62 USD.

El escenario B tiene un costo oculto: si no hay instancias activas, la primera petición espera el **arranque en frío** (descargar la imagen, iniciar Python y cargar el modelo), del orden de varios segundos. Para una demostración es aceptable; si no lo fuera, el escenario C lo elimina a cambio de unos 162.000 COP al mes.

### 5.3. Comparación

| Criterio | Local (A) | Cloud Run (B y C) | Lightsail (D) |
| --- | --- | --- | --- |
| Costo mensual | Casi nulo | 0 (B) o ≈ 162.000 COP (C) | ≈ 24.000 a 35.000 COP fijos |
| Acceso desde internet | No, salvo con un túnel | Sí, con HTTPS incluido | Sí; HTTPS incluido en el plan de contenedor, manual en la máquina virtual |
| Disponibilidad | Depende de que el equipo esté encendido | Alta, con escalado automático | Una instancia, sin escalado automático en la máquina virtual |
| Esfuerzo de operación | Bajo | Bajo: no hay servidor que parchar | Medio en la máquina virtual (sistema operativo, Docker, certificados) |
| Privacidad | Los datos nunca salen del equipo | Los datos pasan por el proveedor | Los datos pasan por el proveedor |
| Riesgo de costo inesperado | Ninguno | Bajo si se fija un máximo de instancias y una alerta de presupuesto | Ninguno: precio fijo |

### 5.4. Recomendación

- **Para la entrega del curso:** ejecución **local con Docker** (escenario A). Cumple lo pedido sin costo y sin exponer el servicio.
- **Para que el profesor o terceros prueben la API en línea:** **Cloud Run con escala a cero** (escenario B), con `WORKERS=1` (Cloud Run escala con instancias, no con procesos), máximo 2 instancias, `API_KEY` en Secret Manager y una alerta de presupuesto en 5 USD. El costo esperado es cero.
- El escenario C solo se justifica si el arranque en frío fuera un problema real para los usuarios.

### 5.5. Relación con el presupuesto del charter

El charter reserva 2.400.000 COP de infraestructura para cuatro meses: 1.000.000 para GPU, 600.000 para almacenamiento y CPU en la nube y 800.000 para herramientas. El servicio cuesta entre 0 y 162.000 COP al mes según el escenario, así que cabe en la partida de CPU incluso en el escenario C (648.000 COP en cuatro meses, un 8 % por encima de esa partida, cubierto por la reserva de contingencia). La partida de GPU resultó sobredimensionada: el modelo final se entrena en CPU, de modo que ese rubro queda disponible.

## 6. Mantenimiento de la infraestructura

Esta sección cubre la plataforma: imagen, dependencias, secretos, recursos y respaldos. El monitoreo del modelo, el reentrenamiento y el registro de versiones de MLflow están en la sección 9 de la [documentación del despliegue](deploymentdoc.md).

### 6.1. Tareas periódicas

| Tarea | Frecuencia | Cómo |
| --- | --- | --- |
| Revisar que el servicio responde | Diaria si está expuesto; antes de cada demostración en local | `GET /salud`; en Docker, `docker ps` muestra el estado del `HEALTHCHECK` |
| Revisar recursos | Semanal si está expuesto | `docker stats metabric-api` en local; panel de métricas de Cloud Run (memoria, latencia p95, instancias, errores 5xx) |
| Revisar costos | Mensual | Alerta de presupuesto del proveedor; comparar con la tabla de la sección 5.2 |
| Actualizar imagen base y dependencias de la API | Mensual, o ante una vulnerabilidad crítica | Reconstruir con `docker build --pull`, correr `pytest` y escanear la imagen |
| Rotar `API_KEY` | Cada 90 días, o de inmediato si se filtra | Nueva versión del secreto y reinicio del servicio |
| Respaldar el seguimiento de MLflow | Después de cada registro de modelo | Copiar `mlflow.db` y `mlruns/` a una carpeta compartida del equipo; no están en Git |
| Actualizar dependencias del modelo | Solo al registrar un modelo nuevo | Re-exportar con `registrar_modelo.py`: la versión de scikit-learn debe coincidir con la que serializó el preprocesador |

### 6.2. Versionado de imágenes y reversión

- Etiquetar cada imagen con la versión del modelo y la fecha, por ejemplo `metabric-api:v1-2026-12-18`, además de `latest`.
- Conservar al menos la imagen anterior. En local, volver atrás es `docker run` con la etiqueta previa; en Cloud Run, redirigir el tráfico a la revisión anterior desde la consola o con `gcloud run services update-traffic`.
- No editar archivos dentro de un contenedor en ejecución: todo cambio pasa por Git, un Pull Request revisado y una imagen nueva.

### 6.3. Problemas frecuentes

| Síntoma | Causa probable | Acción |
| --- | --- | --- |
| `/salud` devuelve `modelo_cargado: false` | Falta `models/modelo_final/` o la versión de scikit-learn no coincide | Revisar `detalle` en `/salud` y reinstalar con `models/modelo_final/requirements.txt` |
| El contenedor se reinicia por falta de memoria | `WORKERS=2` con menos de 1 GB asignado | Subir la memoria a 1 GB o usar `-e WORKERS=1` |
| La primera petición en la nube tarda varios segundos | Arranque en frío con mínimo 0 instancias | Esperado en el escenario B; usar mínimo 1 instancia si es un problema |
| Respuestas 401 | Falta `X-API-Key` o no coincide | Verificar el secreto configurado en el servicio |
| Respuestas 422 | Entrada fuera de rango o campo desconocido | Revisar el detalle del error y los rangos de `esquemas.py` |

## 7. Alcance de la verificación

- Se ejecutaron en este entorno: la instalación de las dependencias del servicio, las 12 pruebas automáticas y las mediciones de memoria y latencia de la sección 3.1.
- No se construyó la imagen de Docker, porque el entorno de revisión no tiene el servicio de Docker. El tamaño de la imagen es una estimación.
- Los costos de la nube son cálculos con los precios publicados, no facturas reales; no se desplegó la API en ningún proveedor.

## 8. Referencias

- [Documentación del despliegue](deploymentdoc.md)
- [Reporte del modelo final](../modeling/model_report.md)
- [Project charter](../business_understanding/project_charter.md)
- [`Dockerfile`](../../Dockerfile) y [`.dockerignore`](../../.dockerignore)
- [API](../../scripts/deployment/api.py) y [esquemas de entrada](../../scripts/deployment/esquemas.py)
- Google Cloud. [Cloud Run pricing](https://cloud.google.com/run/pricing) y [Artifact Registry pricing](https://cloud.google.com/artifact-registry/pricing).
- Amazon Web Services. [Amazon Lightsail pricing](https://aws.amazon.com/lightsail/pricing/).
- Banco de la República. [Tasa de cambio representativa del mercado (TRM)](https://www.banrep.gov.co/es/glosario/tasa-cambio-trm); valor del 17 de diciembre de 2026 consultado en [dolar.wilkinsonpc.com.co](https://dolar.wilkinsonpc.com.co/).
- Portafolio (2026). [Tarifas de energía de Enel en Bogotá por estrato, noviembre de 2026](https://www.portafolio.co/negocios/vehiculo/cargar-un-carro-electrico-no-cuesta-lo-mismo-para-todos-asi-cambia-la-factura-segun-el-estrato-506985).
