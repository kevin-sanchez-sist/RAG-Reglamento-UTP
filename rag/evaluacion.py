"""Evaluación del sistema con el conjunto eval/preguntas.json.

Métricas automáticas:
- Recuperación: acierto@k (¿se recuperó al menos un artículo esperado?),
  cobertura (fracción de artículos esperados recuperados) y rango recíproco
  (1/posición del primer artículo esperado; MRR = promedio).
- Generación: ¿se abstuvo? (frase fija), ¿citó fragmentos?
  En preguntas fuera de corpus lo correcto es abstenerse.
La calidad de la respuesta (correcta / parcial / incorrecta) se juzga a mano:
el reporte deja una columna para ese juicio.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime

from . import pipeline
from .config import CONFIG, RAIZ_PROYECTO
from .prompt import FRASE_SIN_RESPUESTA

RUTA_PREGUNTAS = RAIZ_PROYECTO / "eval" / "preguntas.json"
CARPETA_RESULTADOS = RAIZ_PROYECTO / "eval" / "resultados"


@dataclass
class ResultadoPregunta:
    id: str
    tipo: str
    pregunta: str
    articulos_esperados: list[str]
    respuesta_esperada: str
    recuperados: list[dict] = field(default_factory=list)  # [{articulo, parte, similitud}]
    acierto: bool | None = None
    cobertura: float | None = None
    rango_reciproco: float | None = None
    respuesta: str = ""
    modelo: str = ""
    se_abstuvo: bool | None = None
    citados: list[int] = field(default_factory=list)
    comportamiento_ok: bool | None = None  # automático: abstención correcta / incorrecta


def _metricas_recuperacion(r: ResultadoPregunta) -> None:
    if not r.articulos_esperados:
        return
    articulos = [x["articulo"] for x in r.recuperados]
    encontrados = set(r.articulos_esperados) & set(articulos)
    r.acierto = bool(encontrados)
    r.cobertura = len(encontrados) / len(r.articulos_esperados)
    posiciones = [i for i, a in enumerate(articulos, start=1) if a in r.articulos_esperados]
    r.rango_reciproco = 1 / posiciones[0] if posiciones else 0.0


def evaluar(solo_recuperacion: bool = False, k: int | None = None) -> list[ResultadoPregunta]:
    preguntas = json.loads(RUTA_PREGUNTAS.read_text(encoding="utf-8"))
    resultados: list[ResultadoPregunta] = []
    for i, p in enumerate(preguntas, start=1):
        print(f"[{i}/{len(preguntas)}] {p['id']}: {p['pregunta']}")
        r = ResultadoPregunta(**p)
        try:
            _evaluar_pregunta(r, p, solo_recuperacion, k)
        except Exception as e:  # una pregunta fallida (p. ej. cuota agotada) no anula las demás
            r.respuesta = f"[ERROR: {type(e).__name__}: {str(e)[:200]}]"
            print(f"  ERROR en {p['id']}: {r.respuesta}", flush=True)
        resultados.append(r)
        if not solo_recuperacion and i < len(preguntas):
            time.sleep(CONFIG.pausa_eval)  # respeta las solicitudes por minuto de la capa gratuita
    return resultados


def _evaluar_pregunta(r: ResultadoPregunta, p: dict, solo_recuperacion: bool, k: int | None) -> None:
    """Llena en `r` los fragmentos recuperados, la respuesta y las métricas de una pregunta."""
    if solo_recuperacion:
        fragmentos = pipeline.recuperar(p["pregunta"], k)
    else:
        respuesta = pipeline.responder(p["pregunta"], k)
        fragmentos = respuesta.fragmentos
        r.respuesta = respuesta.texto
        r.modelo = respuesta.modelo
        r.citados = respuesta.citados
        r.se_abstuvo = FRASE_SIN_RESPUESTA.lower() in respuesta.texto.lower()
        debe_abstenerse = not p["articulos_esperados"]
        r.comportamiento_ok = r.se_abstuvo == debe_abstenerse
    r.recuperados = [
        {"articulo": f.articulo, "parte": f.parte, "similitud": round(f.similitud, 4)} for f in fragmentos
    ]
    _metricas_recuperacion(r)


# ---------------------------------------------------------------------------
# Reporte
# ---------------------------------------------------------------------------
def _fmt(valor) -> str:
    if valor is None:
        return "—"
    if isinstance(valor, bool):
        return "sí" if valor else "NO"
    if isinstance(valor, float):
        return f"{valor:.2f}"
    return str(valor)


def _resumen(resultados: list[ResultadoPregunta]) -> list[str]:
    con_esperados = [r for r in resultados if r.articulos_esperados]
    lineas = [
        f"- Preguntas: {len(resultados)} ({len(con_esperados)} con artículos esperados, "
        f"{len(resultados) - len(con_esperados)} fuera de corpus)",
    ]
    if con_esperados:
        n = len(con_esperados)
        lineas += [
            # `or 0`: una pregunta que terminó en error no tiene métricas y cuenta como fallo
            f"- Acierto@{CONFIG.top_k}: {sum(bool(r.acierto) for r in con_esperados)}/{n}",
            f"- Cobertura media: {sum(r.cobertura or 0 for r in con_esperados) / n:.2f}",
            f"- MRR: {sum(r.rango_reciproco or 0 for r in con_esperados) / n:.2f}",
        ]
    generadas = [r for r in resultados if r.comportamiento_ok is not None]
    if generadas:
        lineas.append(
            f"- Abstención correcta (se abstiene solo cuando debe): "
            f"{sum(r.comportamiento_ok for r in generadas)}/{len(generadas)}"
        )
    return lineas


def escribir_reporte(resultados: list[ResultadoPregunta]) -> str:
    CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    marca = datetime.now().strftime("%Y%m%d_%H%M%S")
    ruta_json = CARPETA_RESULTADOS / f"resultados_{marca}.json"
    ruta_md = CARPETA_RESULTADOS / f"resultados_{marca}.md"
    ruta_json.write_text(json.dumps([asdict(r) for r in resultados], ensure_ascii=False, indent=2), "utf-8")

    md = [
        f"# Resultados de evaluación — {marca}",
        "",
        f"Modelo de embeddings: `{CONFIG.modelo_embeddings}` · Modelo generativo: `{CONFIG.modelo_generativo}` · "
        f"k = {CONFIG.top_k} · fragmento = {CONFIG.max_caracteres} caracteres, solapamiento = {CONFIG.solapamiento}",
        "",
        "## Resumen",
        *_resumen(resultados),
        "",
        "## Tabla",
        "",
        "| ID | Tipo | Esperados | Recuperados (sim.) | Acierto | Cobertura | RR | Se abstuvo | Abstención OK | Juicio humano |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in resultados:
        recuperados = ", ".join(f"{x['articulo']} ({x['similitud']:.2f})" for x in r.recuperados)
        md.append(
            f"| {r.id} | {r.tipo} | {', '.join(r.articulos_esperados) or '—'} | {recuperados} | "
            f"{_fmt(r.acierto)} | {_fmt(r.cobertura)} | {_fmt(r.rango_reciproco)} | "
            f"{_fmt(r.se_abstuvo)} | {_fmt(r.comportamiento_ok)} | ✅ / ⚠️ / ❌ |"
        )
    md += ["", "## Detalle", ""]
    for r in resultados:
        md += [
            f"### {r.id} ({r.tipo}) — {r.pregunta}",
            "",
            f"**Esperado:** {r.respuesta_esperada}",
            "",
            f"**Respuesta del sistema** ({r.modelo or '—'}):\n\n{r.respuesta or '_(solo recuperación)_'}",
            "",
            f"**Fragmentos citados:** {r.citados or '—'}",
            "",
        ]
    ruta_md.write_text("\n".join(md), encoding="utf-8")
    return str(ruta_md)
