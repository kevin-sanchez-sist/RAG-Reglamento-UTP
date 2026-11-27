"""Orquestación de las dos fases de RAG.

INDEXACIÓN (offline, una vez):  HTML -> artículos -> fragmentos -> embeddings -> PostgreSQL
CONSULTA   (en línea, por pregunta): pregunta -> embedding -> k-NN en pgvector -> prompt -> Gemini
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from . import db, gemini
from .config import CONFIG
from .fragmentacion import fragmentar
from .fuente import descargar_html, parsear_articulos
from .prompt import INSTRUCCION_SISTEMA, construir_prompt
from .recuperacion import Resultado, buscar


# ---------------------------------------------------------------------------
# Fase 1: indexación
# ---------------------------------------------------------------------------
def ingerir(forzar_descarga: bool = False) -> int:
    print(f"1/4 Leyendo fuente: {CONFIG.url_fuente}")
    articulos = parsear_articulos(descargar_html(CONFIG.url_fuente, CONFIG.ruta_html, forzar_descarga))
    print(f"    {len(articulos)} artículos extraídos.")

    print(f"2/4 Fragmentando (máx. {CONFIG.max_caracteres} caracteres, solapamiento {CONFIG.solapamiento}).")
    fragmentos = fragmentar(articulos, CONFIG.max_caracteres, CONFIG.solapamiento)
    print(f"    {len(fragmentos)} fragmentos.")

    print(f"3/4 Generando embeddings con {CONFIG.modelo_embeddings}.")
    vectores = gemini.embeber_documentos([f.texto_para_embedding for f in fragmentos])

    print("4/4 Guardando en PostgreSQL.")
    db.crear_esquema()
    n = db.reemplazar_fragmentos(fragmentos, vectores)
    print(f"    {n} fragmentos almacenados.")
    return n


# ---------------------------------------------------------------------------
# Fase 2: consulta
# ---------------------------------------------------------------------------
@dataclass
class Respuesta:
    pregunta: str
    texto: str
    fragmentos: list[Resultado]
    prompt: str
    modelo: str = ""  # modelo que generó la respuesta (principal o respaldo)

    @property
    def citados(self) -> list[int]:
        """Números de fragmento [n] que el modelo citó en su respuesta."""
        return sorted({int(n) for n in re.findall(r"\[(\d+)\]", self.texto) if 1 <= int(n) <= len(self.fragmentos)})


def recuperar(pregunta: str, k: int | None = None, exacta: bool = False) -> list[Resultado]:
    return buscar(gemini.embeber_consulta(pregunta), k=k, exacta=exacta)


def responder(pregunta: str, k: int | None = None) -> Respuesta:
    fragmentos = recuperar(pregunta, k)
    prompt = construir_prompt(pregunta, fragmentos)
    texto, modelo = gemini.generar(prompt, INSTRUCCION_SISTEMA)
    return Respuesta(pregunta=pregunta, texto=texto, fragmentos=fragmentos, prompt=prompt, modelo=modelo)
