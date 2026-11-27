"""Lectura del documento fuente: descarga del HTML y extracción de artículos.

Por qué el HTML del sitio y no el PDF de 116 páginas:
- La estructura TÍTULO > Capítulo > ARTÍCULO es explícita en el marcado; en el PDF
  habría que inferirla con expresiones regulares sobre texto plano.
- Cada artículo tiene su propia URL: la cita puede enlazar al artículo exacto.
- No hay encabezados/pies de página repetidos ni palabras cortadas por salto de línea.
- Las "Notas de Vigencia" (acuerdo que modificó o derogó cada artículo) vienen aparte.
- Es la versión que mantiene Secretaría General (el PDF puede estar desactualizado).

El sitio de Secretaría General publica el reglamento en una sola página HTML con
esta estructura (verificada en el marcado):

    <details class="capitulos-principal">
      <summary>TÍTULO SEGUNDO: DE LOS ESTUDIANTES DE PREGRADO</summary>
      <ul class="detalles">
        <li><a>Capítulo IV - DE LA MATRÍCULA ACADÉMICA</a></li>
        <ul class="contenido-categorias">
          <li id="articulocompleto-25">
            <h3><a href="URL del artículo">ARTÍCULO 25o.:</a></h3>
            <div class="post-content"> ...texto...
              <details><summary>Notas de Vigencia</summary>...</details>
            </div>
          </li>

Se recorre en orden de documento llevando el Título y Capítulo vigentes, de modo
que cada artículo queda con sus metadatos jerárquicos para poder citarlo.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import requests
from bs4 import BeautifulSoup, Tag

from .limpieza import limpiar_texto

# Elementos de bloque tras los cuales se inserta un salto de línea.
_BLOQUES = ["p", "li", "div", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "blockquote"]
_NUM_ARTICULO = re.compile(r"ART[ÍI]CULO\s+(\d+)\s*o?\.?\s*([A-Z])?", re.IGNORECASE)


@dataclass
class Articulo:
    titulo: str          # "TÍTULO SEGUNDO: DE LOS ESTUDIANTES DE PREGRADO"
    capitulo: str        # "Capítulo IV - DE LA MATRÍCULA ACADÉMICA"
    numero: str          # "25" o "135A"
    url: str             # enlace directo al artículo en el sitio
    texto: str           # texto limpio, sin notas de vigencia
    notas_vigencia: str  # modificaciones/derogatorias (metadato, no se vectoriza)

    @property
    def etiqueta(self) -> str:
        return f"Art. {self.numero}"


def descargar_html(url: str, destino: Path, forzar: bool = False) -> str:
    """Descarga la página una sola vez y la guarda en disco.

    Trabajar sobre una copia local hace la ingesta reproducible (el mismo HTML
    produce los mismos fragmentos) y evita pedirle la página al servidor de la
    universidad en cada ejecución.
    """
    if destino.exists() and not forzar:
        return destino.read_text(encoding="utf-8")
    respuesta = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (proyecto academico RAG)"}, timeout=60)
    respuesta.raise_for_status()
    respuesta.encoding = "utf-8"
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(respuesta.text, encoding="utf-8")
    return respuesta.text


def _texto_de_bloque(contenedor: Tag) -> str:
    """Convierte HTML en texto plano conservando la separación por párrafos."""
    for br in contenedor.find_all("br"):
        br.replace_with("\n")
    for li in contenedor.find_all("li"):
        li.insert(0, "- ")
    for bloque in contenedor.find_all(_BLOQUES):
        bloque.append("\n")
    return limpiar_texto(contenedor.get_text())


def _extraer_articulo(li: Tag, titulo: str, capitulo: str) -> Articulo:
    enlace = li.select_one("h3 a")
    encabezado = enlace.get_text(" ", strip=True)
    m = _NUM_ARTICULO.search(encabezado)
    if not m:
        raise ValueError(f"No se reconoce el número de artículo en: {encabezado!r}")
    numero = m.group(1) + (m.group(2) or "").upper()

    contenido = li.select_one("div.post-content")
    # Las "Notas de Vigencia" dicen qué acuerdo modificó el artículo. Son útiles
    # como metadato para citar, pero son ruido para la búsqueda semántica
    # (nombres de acuerdos y fechas), por eso se separan del texto principal.
    notas = []
    for det in contenido.find_all("details"):
        resumen = det.find("summary")
        if resumen:
            resumen.decompose()
        notas.append(_texto_de_bloque(det))
        det.decompose()
    notas_vigencia = "\n".join(n for n in notas if n)
    texto = _texto_de_bloque(contenido)

    # Algunos artículos no tienen texto publicado (p. ej. el 35, DEROGADO).
    # Se conserva la nota de vigencia como texto para que el sistema pueda
    # responder "¿el artículo 35 sigue vigente?" en lugar de ignorarlo.
    if not texto and notas_vigencia:
        texto = f"[Artículo sin texto publicado en el sitio] Nota de vigencia: {notas_vigencia}"

    return Articulo(
        titulo=titulo,
        capitulo=capitulo,
        numero=numero,
        url=enlace.get("href", ""),
        texto=texto,
        notas_vigencia=notas_vigencia,
    )


def parsear_articulos(html: str) -> list[Articulo]:
    """Extrae todos los artículos con su Título y Capítulo."""
    soup = BeautifulSoup(html, "html.parser")
    selector = (
        "details.capitulos-principal > summary, "      # Títulos
        "ul.detalles > li > a, "                         # Capítulos
        "li[id^='articulocompleto-']"                    # Artículos
    )
    articulos: list[Articulo] = []
    titulo = capitulo = ""
    for el in soup.select(selector):  # soupsieve devuelve en orden de documento
        if el.name == "summary":
            titulo, capitulo = el.get_text(" ", strip=True), ""
        elif el.name == "a":
            capitulo = el.get_text(" ", strip=True)
        else:
            articulos.append(_extraer_articulo(el, titulo, capitulo))
    return articulos
