"""Recuperación de los fragmentos más similares con pgvector.

MÉTRICA: distancia COSENO (operador `<=>`); similitud = 1 - distancia.
  pgvector ofrece L2 (`<->`), producto interno negativo (`<#>`) y coseno (`<=>`).
  Con vectores normalizados (los normalizamos en gemini.py) las tres dan el MISMO
  orden, porque ||a-b||^2 = 2 - 2*cos(a,b) y cos(a,b) = a·b. Se elige coseno porque:
  (1) es la métrica que recomienda Google para estos embeddings (mide dirección =
  significado, no magnitud); (2) es robusta si algún vector quedara sin normalizar;
  (3) es interpretable: la similitud se muestra al usuario junto a cada fragmento.

ÍNDICE: HNSW (`vector_cosine_ops`, m=16, ef_construction=64; ef_search=40 en consulta).
  - Búsqueda exacta: recall 100 %, pero escala linealmente con el número de filas.
  - IVFFlat: necesita datos ANTES de crearse (entrena centroides con k-means) y con
    256 filas el número de listas no tiene sentido; su recall depende de `probes`.
  - HNSW: grafo navegable por capas (búsqueda voraz de la capa superior a la inferior);
    mejor equilibrio velocidad/recall, no requiere entrenamiento y admite inserciones,
    así que escala si se agregan documentos (estatuto, otros acuerdos).
  Con 256 fragmentos la búsqueda exacta bastaría; por eso `buscar(exacta=True)` y
  `explicar()` permiten comprobarlo: en nuestras pruebas HNSW devolvió los mismos
  5 fragmentos que la búsqueda exacta (Index Scan 0,8 ms vs Seq Scan 1,4 ms).

k = 5 (TOP_K): las preguntas que combinan artículos necesitan 2-3 (p. ej. FUERA =
  Arts. 41+42+43) y un artículo largo puede ocupar 2 posiciones; 5 deja margen sin
  llenar el prompt de ruido (~1400 tokens de contexto).

No se usa umbral de similitud mínima: la abstención ("no sé") la decide el modelo con
una regla explícita del prompt (ver prompt.py).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .config import CONFIG
from .db import conectar

# Consulta de similitud. Es la consulta que se explica en la sustentación:
#   embedding <=> %(q)s   -> distancia coseno entre cada fragmento y la pregunta
#   ORDER BY ... LIMIT k  -> los k vecinos más cercanos (k-NN)
# El ORDER BY usa exactamente el mismo operador que el índice; si no, PostgreSQL
# no podría usar el índice HNSW.
SQL_BUSQUEDA = """
SELECT id, titulo, capitulo, articulo, parte, total_partes, url, notas_vigencia, contenido,
       1 - (embedding <=> %(q)s) AS similitud
FROM fragmentos
ORDER BY embedding <=> %(q)s
LIMIT %(k)s
"""


@dataclass
class Resultado:
    id: int
    titulo: str
    capitulo: str
    articulo: str
    parte: int
    total_partes: int
    url: str
    notas_vigencia: str | None
    contenido: str
    similitud: float

    @property
    def cita(self) -> str:
        parte = f", parte {self.parte}/{self.total_partes}" if self.total_partes > 1 else ""
        return f"Art. {self.articulo}{parte}"

    @property
    def poblacion(self) -> str:
        """'DE LOS ESTUDIANTES DE PREGRADO' a partir de 'TÍTULO SEGUNDO: DE LOS...'."""
        return self.titulo.split(":", 1)[-1].strip()


def buscar(vector_pregunta: np.ndarray, k: int | None = None, exacta: bool = False) -> list[Resultado]:
    """Devuelve los k fragmentos más similares a la pregunta.

    exacta=True desactiva el índice (escaneo secuencial = búsqueda exacta). Sirve
    para comprobar en la sustentación que HNSW devuelve lo mismo que la búsqueda exacta.
    """
    k = k or CONFIG.top_k
    with conectar() as conexion, conexion.transaction():
        # SET LOCAL solo afecta a esta transacción.
        conexion.execute(f"SET LOCAL hnsw.ef_search = {int(CONFIG.ef_search)}")
        if exacta:
            conexion.execute("SET LOCAL enable_indexscan = off")
        filas = conexion.execute(SQL_BUSQUEDA, {"q": vector_pregunta, "k": k}).fetchall()
    return [Resultado(*fila) for fila in filas]


def explicar(vector_pregunta: np.ndarray, k: int | None = None, exacta: bool = False) -> str:
    """Plan de ejecución (EXPLAIN ANALYZE): muestra si se usó el índice HNSW."""
    with conectar() as conexion, conexion.transaction():
        conexion.execute(f"SET LOCAL hnsw.ef_search = {int(CONFIG.ef_search)}")
        if exacta:
            conexion.execute("SET LOCAL enable_indexscan = off")
        filas = conexion.execute(
            "EXPLAIN ANALYZE " + SQL_BUSQUEDA, {"q": vector_pregunta, "k": k or CONFIG.top_k}
        ).fetchall()
    plan = "\n".join(f[0] for f in filas)
    # El vector literal tiene 768 números: se abrevia para que el plan sea legible.
    return re.sub(r"'\[[^\]]+\]'", f"'[…{len(vector_pregunta)} valores…]'", plan)
