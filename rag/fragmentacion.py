"""Fragmentación (chunking) consciente de la estructura del reglamento.

Datos del corpus (`python -m rag stats`): 222 artículos, mediana 341 caracteres,
percentil 90 = 1164, máximo 5557. Porcentaje de artículos que caben ENTEROS según
el límite: 800 -> 80 %, 1000 -> 86 %, 1200 -> 91 %, 1500 -> 94 %, 2000 -> 96 %.

Por qué 1200 caracteres (~270 tokens en español):
- Con 1200, el 91 % de los artículos queda en un solo fragmento: la cita es exacta.
- Más grande (2000) solo gana 5 puntos y mezcla temas en un mismo vector, que se
  vuelve un "promedio" menos preciso; además gasta más contexto (k=5 -> ~1400 tokens).
- Más pequeño (800) parte el doble de artículos y separa reglas de sus excepciones.
Por qué 200 de solapamiento (~17 %): alcanza para repetir un inciso o el final de un
párrafo, de modo que "regla + salvo que..." no quede cortado en la frontera. Solo se
solapan partes de un MISMO artículo; artículos distintos ya son unidades independientes.
Resultado: 256 fragmentos (21 artículos partidos).

Estrategia:

1. La unidad natural es el ARTÍCULO: la mayoría son cortos y tratan un solo tema,
   y citarlos es exactamente lo que un estudiante necesita ("según el Art. 45...").
   Si un artículo cabe en `max_caracteres`, se convierte en UN fragmento.
2. Los artículos largos se parten respetando fronteras naturales: primero
   párrafos/incisos (saltos de línea), luego oraciones y, como último recurso,
   palabras. Nunca se corta una palabra a la mitad.
3. Entre partes consecutivas de un mismo artículo se repite un SOLAPAMIENTO de
   hasta `solapamiento` caracteres, para que una regla y su excepción
   ("...salvo que...", "PARÁGRAFO") no queden separadas sin contexto.
4. Cada fragmento lleva un ENCABEZADO con Título > Capítulo > Artículo. Ese
   encabezado se vectoriza junto con el texto: así un fragmento sobre
   "matrícula" de posgrado no se confunde con uno de pregrado.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .fuente import Articulo

_FIN_ORACION = re.compile(r"(?<=[.;:])\s+")


@dataclass
class Fragmento:
    articulo: Articulo
    parte: int          # 1..total_partes
    total_partes: int
    contenido: str      # texto del fragmento

    @property
    def encabezado(self) -> str:
        a = self.articulo
        partes = f" (parte {self.parte}/{self.total_partes})" if self.total_partes > 1 else ""
        return f"{a.titulo} > {a.capitulo} > ARTÍCULO {a.numero}{partes}"

    @property
    def texto_para_embedding(self) -> str:
        return f"{self.encabezado}\n{self.contenido}"


# ---------------------------------------------------------------------------
# 1) Dividir el texto en "unidades" que nunca superan max_caracteres
# ---------------------------------------------------------------------------
def _empaquetar(piezas: list[str], max_caracteres: int, sep: str) -> list[str]:
    """Une piezas consecutivas mientras quepan en max_caracteres."""
    grupos: list[str] = []
    actual = ""
    for pieza in piezas:
        candidato = f"{actual}{sep}{pieza}" if actual else pieza
        if len(candidato) <= max_caracteres:
            actual = candidato
        else:
            if actual:
                grupos.append(actual)
            actual = pieza
    if actual:
        grupos.append(actual)
    return grupos


def _partir_por_palabras(texto: str, max_caracteres: int) -> list[str]:
    return _empaquetar(texto.split(" "), max_caracteres, " ")


def _partir_parrafo(parrafo: str, max_caracteres: int) -> list[str]:
    """Parte un párrafo demasiado largo por oraciones (y palabras si hace falta)."""
    oraciones: list[str] = []
    for oracion in _FIN_ORACION.split(parrafo):
        if len(oracion) <= max_caracteres:
            oraciones.append(oracion)
        else:
            oraciones.extend(_partir_por_palabras(oracion, max_caracteres))
    return _empaquetar(oraciones, max_caracteres, " ")


def dividir_en_unidades(texto: str, max_caracteres: int) -> list[str]:
    unidades: list[str] = []
    for parrafo in texto.split("\n"):
        if len(parrafo) <= max_caracteres:
            unidades.append(parrafo)
        else:
            unidades.extend(_partir_parrafo(parrafo, max_caracteres))
    return unidades


# ---------------------------------------------------------------------------
# 2) Empaquetar unidades en fragmentos con solapamiento
# ---------------------------------------------------------------------------
def _cola_para_solapar(unidades: list[str], solapamiento: int) -> list[str]:
    """Últimas unidades del fragmento anterior que suman <= solapamiento caracteres.

    Si la última unidad sola es más larga que el solapamiento, se toma su final,
    cortado en una frontera de palabra.
    """
    if solapamiento <= 0 or not unidades:
        return []
    cola: list[str] = []
    total = 0
    for unidad in reversed(unidades):
        if total + len(unidad) + 1 > solapamiento:
            break
        cola.insert(0, unidad)
        total += len(unidad) + 1
    if not cola:
        final = unidades[-1][-solapamiento:]
        final = final.split(" ", 1)[1] if " " in final else final
        cola = [f"…{final}"]
    return cola


def empaquetar_con_solapamiento(
    unidades: list[str], max_caracteres: int, solapamiento: int
) -> list[str]:
    fragmentos: list[str] = []
    actual: list[str] = []
    nuevas = 0  # unidades del fragmento actual que no vienen del solapamiento
    for unidad in unidades:
        if actual and len("\n".join(actual + [unidad])) > max_caracteres:
            fragmentos.append("\n".join(actual))
            actual = _cola_para_solapar(actual, solapamiento)
            # Si el solapamiento + la nueva unidad no caben, se recorta el solapamiento.
            while actual and len("\n".join(actual + [unidad])) > max_caracteres:
                actual.pop(0)
            nuevas = 0
        actual.append(unidad)
        nuevas += 1
    if actual and nuevas:
        fragmentos.append("\n".join(actual))
    return fragmentos


# ---------------------------------------------------------------------------
# 3) API pública
# ---------------------------------------------------------------------------
def fragmentar_articulo(articulo: Articulo, max_caracteres: int, solapamiento: int) -> list[Fragmento]:
    if len(articulo.texto) <= max_caracteres:
        textos = [articulo.texto]
    else:
        unidades = dividir_en_unidades(articulo.texto, max_caracteres)
        textos = empaquetar_con_solapamiento(unidades, max_caracteres, solapamiento)
    return [
        Fragmento(articulo=articulo, parte=i, total_partes=len(textos), contenido=t)
        for i, t in enumerate(textos, start=1)
    ]


def fragmentar(articulos: list[Articulo], max_caracteres: int, solapamiento: int) -> list[Fragmento]:
    if solapamiento >= max_caracteres:
        raise ValueError("El solapamiento debe ser menor que el tamaño máximo del fragmento.")
    return [
        f
        for articulo in articulos
        if articulo.texto
        for f in fragmentar_articulo(articulo, max_caracteres, solapamiento)
    ]
