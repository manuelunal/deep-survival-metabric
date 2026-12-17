# Imagen de la API del modelo final de supervivencia (METABRIC)
#
# Requiere el modelo exportado en models/modelo_final/:
#   python scripts/deployment/registrar_modelo.py
#
# Construcción y ejecución (desde la raíz del repositorio):
#   docker build -t metabric-api .
#   docker run -p 8000:8000 metabric-api
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_URI=/app/modelo \
    WORKERS=2

WORKDIR /app

# Dependencias: primero las del modelo (versiones exactas con las que se registró)
# y luego las de la API. Se copian antes que el código para aprovechar la caché.
COPY models/modelo_final/requirements.txt requisitos-modelo.txt
COPY scripts/deployment/requirements-api.txt requisitos-api.txt
RUN pip install -r requisitos-modelo.txt -r requisitos-api.txt

COPY models/modelo_final/ /app/modelo/
COPY scripts/deployment/ /app/deployment/

# Usuario sin privilegios
RUN useradd --create-home --uid 1000 api && chown -R api /app
USER api

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/salud', timeout=4)"

CMD uvicorn deployment.api:app --host 0.0.0.0 --port 8000 --workers ${WORKERS}
