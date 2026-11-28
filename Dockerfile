FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY rag ./rag
COPY sql ./sql
COPY eval/preguntas.json ./eval/preguntas.json
COPY app_web.py .

EXPOSE 8501
# Al arrancar: (1) ingiere el reglamento si la base está vacía y (2) abre la web.
# Si la ingesta falla, la web arranca igual y muestra el problema.
CMD ["sh", "-c", "python -m rag ingest --si-vacia || echo 'AVISO: la ingesta falló; revise la conexión y la API key'; exec streamlit run app_web.py --server.address=0.0.0.0 --server.port=8501"]
