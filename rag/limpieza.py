"""Limpieza de texto extraído del HTML."""
from __future__ import annotations

import re
import unicodedata

_ESPACIOS = re.compile(r"[ \t  ​]+")
# Rótulo suelto en su propia línea, p. ej. "PARÁGRAFO 2:" o "PARÁGRAFO TRANSITORIO:"
_ROTULO = re.compile(r"^PAR[ÁA]GRAFO[\w\s]{0,20}:$", re.IGNORECASE)


def _unir_rotulos(lineas: list[str]) -> list[str]:
    """Une "PARÁGRAFO n:" con el párrafo que encabeza.

    En el HTML el rótulo está en su propio <p>. Si se deja suelto, la
    fragmentación podría dejarlo al final de un fragmento, separado de su
    contenido, y el parágrafo (que suele contener la EXCEPCIÓN a la regla)
    perdería su identificación.
    """
    resultado: list[str] = []
    for linea in lineas:
        if resultado and _ROTULO.match(resultado[-1]):
            resultado[-1] = f"{resultado[-1]} {linea}"
        else:
            resultado.append(linea)
    return resultado


def limpiar_texto(texto: str) -> str:
    """Normaliza el texto de un artículo.

    - Unicode NFC: "á" siempre como un solo carácter (evita que dos textos
      iguales se vean distintos para el modelo o para las búsquedas).
    - Colapsa espacios y espacios duros (&nbsp;) heredados del HTML.
    - Quita líneas vacías y espacios al inicio/fin de cada línea.
    - Une los rótulos de parágrafo con su contenido.
    Se conservan los saltos de línea porque separan incisos y parágrafos,
    y la fragmentación los usa como fronteras naturales.
    """
    texto = unicodedata.normalize("NFC", texto)
    lineas = (_ESPACIOS.sub(" ", linea).strip() for linea in texto.splitlines())
    # Se descartan restos de maquetación: guiones sueltos y la palabra
    # "ARTÍCULO" sola (aparece pegada al final de algunos artículos en el sitio).
    basura = {"-", "ARTÍCULO", "ARTICULO"}
    return "\n".join(_unir_rotulos([l for l in lineas if l and l.upper() not in basura]))
