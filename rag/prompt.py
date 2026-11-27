"""Construcción del prompt aumentado (la "A" de RAG).

El prompt tiene dos partes:
- INSTRUCCIÓN DE SISTEMA: reglas fijas de comportamiento (solo usar el contexto,
  citar, admitir cuando no sabe, atender excepciones y población).
- MENSAJE: los fragmentos recuperados numerados [1]..[k] + la pregunta.
"""
from __future__ import annotations

from .recuperacion import Resultado

# Frase fija para "no sé". Al ser exacta, la evaluación puede detectar
# automáticamente si el sistema se abstuvo.
FRASE_SIN_RESPUESTA = "No encuentro la respuesta en los fragmentos recuperados del Reglamento Estudiantil."

INSTRUCCION_SISTEMA = f"""Eres un asistente que responde preguntas sobre el Reglamento Estudiantil de la \
Universidad Tecnológica de Pereira (Acuerdo 28 de 2003 y sus reformas).

Reglas obligatorias:
1. Responde SOLO con la información de los fragmentos del CONTEXTO. No uses conocimiento \
externo, no supongas y no completes con lo que "suele" decir un reglamento.
2. Cita cada afirmación con el número del fragmento entre corchetes y el artículo, \
por ejemplo: "... (Art. 45) [2]".
3. Si el CONTEXTO no contiene la información para responder, responde exactamente:
"{FRASE_SIN_RESPUESTA}"
y luego, en una línea, menciona qué tema relacionado sí aparece en el contexto (si hay alguno).
4. Si el CONTEXTO responde solo una parte, responde esa parte y di explícitamente qué parte \
no está en el contexto.
5. El reglamento tiene reglas distintas para pregrado, posgrado, estudiantes visitantes e \
internado de Medicina (ver el TÍTULO de cada fragmento). Indica a qué población aplica la \
regla. Si la pregunta no lo especifica y las reglas difieren, presenta cada caso por separado.
6. Revisa las excepciones: parágrafos y expresiones como "salvo", "excepto", "sin embargo", \
"a menos que", "sólo podrá". Inclúyelas en la respuesta.
7. Si un fragmento indica que el artículo fue derogado o modificado, menciónalo.
8. Responde en español, de forma clara y concisa (máximo unos 200 palabras salvo que la \
pregunta exija más)."""


def formatear_contexto(resultados: list[Resultado]) -> str:
    bloques = []
    for i, r in enumerate(resultados, start=1):
        cabecera = f"[{i}] {r.cita} | {r.titulo} | {r.capitulo}"
        if r.notas_vigencia:
            cabecera += f"\nNota de vigencia: {r.notas_vigencia}"
        bloques.append(f"{cabecera}\n{r.contenido}")
    return "\n\n---\n\n".join(bloques)


def construir_prompt(pregunta: str, resultados: list[Resultado]) -> str:
    contexto = formatear_contexto(resultados) if resultados else "(no se recuperó ningún fragmento)"
    return f"""CONTEXTO (fragmentos recuperados del Reglamento Estudiantil):
<<<
{contexto}
>>>

PREGUNTA: {pregunta}

Responde siguiendo las reglas y citando los fragmentos como [n]."""
