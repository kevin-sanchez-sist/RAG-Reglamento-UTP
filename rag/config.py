"""Configuración central del sistema.

Todos los parámetros se leen de variables de entorno (archivo .env).
Así la API key nunca queda escrita en el código y los parámetros de diseño
(tamaño de fragmento, k, etc.) se pueden cambiar sin tocar el código.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
load_dotenv(RAIZ_PROYECTO / ".env")

# Dimensión fija de los vectores. Debe coincidir con `vector(768)` en sql/schema.sql.
# gemini-embedding-001 produce 3072 dimensiones por defecto, pero fue entrenado con
# Matryoshka Representation Learning: truncar a 768 pierde muy poca calidad
# (MTEB 67.99 vs 68.17 a 1536) y permite usar el índice HNSW de pgvector,
# que admite como máximo 2000 dimensiones para el tipo `vector`.
EMBEDDING_DIM = 768


def _int(nombre: str, defecto: int) -> int:
    return int(os.getenv(nombre, defecto))


def _float(nombre: str, defecto: float) -> float:
    return float(os.getenv(nombre, defecto))


@dataclass(frozen=True)
class Config:
    # --- Gemini ---
    # Embeddings: gemini-embedding-001 (texto, multilingüe, capa gratuita). Se prefiere
    # sobre gemini-embedding-2 porque este es multimodal (no lo necesitamos) y el 001
    # admite `task_type` (RETRIEVAL_DOCUMENT / RETRIEVAL_QUERY, ver gemini.py).
    # Generación: gemini-4-hydrogen con respaldo gemini-3.5-flash-lite, ambos gratuitos.
    # Se midió disponibilidad real (26/11/2026): gemini-3.8-flash devolvía 503/504 por
    # saturación; 4-hydrogen respondía en ~4 s y 3.5-flash-lite en ~1 s.
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    modelo_embeddings: str = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    modelo_generativo: str = os.getenv("GEMINI_GENERATION_MODEL", "gemini-4-hydrogen")
    # Se usa si el principal está saturado (503/504/429). Vacío = sin respaldo.
    modelo_respaldo: str = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")
    # Vacío = usar la temperatura por defecto del modelo (recomendado por Google
    # para los modelos Gemini 3 o posteriores).
    temperatura: float | None = (
        float(os.environ["GEN_TEMPERATURE"]) if os.getenv("GEN_TEMPERATURE") else None
    )

    # --- PostgreSQL ---
    pg_host: str = os.getenv("POSTGRES_HOST", "localhost")
    pg_port: int = _int("POSTGRES_PORT", 5432)
    pg_db: str = os.getenv("POSTGRES_DB", "rag")
    pg_user: str = os.getenv("POSTGRES_USER", "rag")
    pg_password: str = os.getenv("POSTGRES_PASSWORD", "rag")

    # --- Fuente documental ---
    url_fuente: str = os.getenv(
        "SOURCE_URL", "https://secretariageneral.utp.edu.co/reglamentoestudiantil/"
    )
    nombre_documento: str = "Reglamento Estudiantil UTP (Acuerdo 28 de 2003)"
    ruta_html: Path = RAIZ_PROYECTO / "data" / "reglamento_utp.html"
    ruta_cache_embeddings: Path = RAIZ_PROYECTO / "data" / "cache_embeddings.json"

    # --- Fragmentación ---
    max_caracteres: int = _int("CHUNK_MAX_CHARS", 1200)
    solapamiento: int = _int("CHUNK_OVERLAP_CHARS", 200)

    # --- Recuperación ---
    top_k: int = _int("TOP_K", 5)
    ef_search: int = _int("HNSW_EF_SEARCH", 40)

    # --- Límites de la capa gratuita ---
    tamano_lote: int = _int("EMBED_BATCH_SIZE", 32)
    pausa_entre_lotes: float = _float("EMBED_PAUSE_SECONDS", 5)
    max_reintentos: int = _int("MAX_RETRIES", 6)
    timeout_segundos: float = _float("REQUEST_TIMEOUT_SECONDS", 120)
    espera_maxima: float = _float("MAX_RETRY_WAIT_SECONDS", 90)  # más que esto = cuota agotada
    pausa_eval: float = _float("EVAL_PAUSE_SECONDS", 8)

    @property
    def dsn(self) -> str:
        return (
            f"host={self.pg_host} port={self.pg_port} dbname={self.pg_db} "
            f"user={self.pg_user} password={self.pg_password}"
        )


CONFIG = Config()
