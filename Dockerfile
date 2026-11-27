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
CMD ["streamlit", "run", "app_web.py", "--server.address=0.0.0.0", "--server.port=8501"]
