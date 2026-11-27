"""Conexión con PostgreSQL + pgvector y escritura de fragmentos."""
from __future__ import annotations

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from .config import CONFIG, RAIZ_PROYECTO
from .fragmentacion import Fragmento

RUTA_ESQUEMA = RAIZ_PROYECTO / "sql" / "schema.sql"


def conectar() -> psycopg.Connection:
    """Abre una conexión y registra el tipo `vector`.

    register_vector permite pasar arreglos de numpy como parámetros SQL y
    recibir columnas `vector` como numpy, sin convertir a texto a mano.
    """
    conexion = psycopg.connect(CONFIG.dsn)
    register_vector(conexion)
    return conexion


def crear_esquema() -> None:
    # La extensión debe existir antes de registrar el tipo vector.
    with psycopg.connect(CONFIG.dsn, autocommit=True) as conexion:
        conexion.execute(RUTA_ESQUEMA.read_text(encoding="utf-8"))


def reemplazar_fragmentos(fragmentos: list[Fragmento], vectores: list[np.ndarray]) -> int:
    """Borra el contenido anterior e inserta los fragmentos nuevos en UNA transacción.

    Si algo falla a mitad de camino, se revierte todo y la base queda como estaba.
    """
    filas = [
        (
            CONFIG.nombre_documento,
            f.articulo.titulo,
            f.articulo.capitulo,
            f.articulo.numero,
            f.parte,
            f.total_partes,
            f.articulo.url,
            f.articulo.notas_vigencia or None,
            f.contenido,
            f.texto_para_embedding,
            v,
        )
        for f, v in zip(fragmentos, vectores, strict=True)
    ]
    with conectar() as conexion, conexion.cursor() as cur:
        cur.execute("TRUNCATE fragmentos RESTART IDENTITY")
        cur.executemany(
            """
            INSERT INTO fragmentos (documento, titulo, capitulo, articulo, parte, total_partes,
                                    url, notas_vigencia, contenido, texto_embebido, embedding)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            filas,
        )
    return len(filas)


def contar_fragmentos() -> int:
    with conectar() as conexion:
        return conexion.execute("SELECT count(*) FROM fragmentos").fetchone()[0]
