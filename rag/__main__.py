"""Interfaz de línea de comandos.

    python -m rag init-db                 crea extensión, tabla e índice
    python -m rag ingest [--refrescar]    descarga, fragmenta, vectoriza y guarda
    python -m rag stats                   estadísticas de la fragmentación (sin API)
    python -m rag search "pregunta"       solo recuperación (no gasta cuota generativa)
    python -m rag ask "pregunta"          RAG completo: recuperación + respuesta citada
    python -m rag chat                    preguntas en bucle
    python -m rag eval [--solo-recuperacion]
"""
from __future__ import annotations

import argparse
import sys
import textwrap

from .config import CONFIG


def _imprimir_fragmentos(fragmentos, completo: bool = False) -> None:
    print("\nFragmentos recuperados:")
    for i, f in enumerate(fragmentos, start=1):
        print(f"  [{i}] {f.cita:<20} sim={f.similitud:.3f}  {f.poblacion} | {f.capitulo}")
        cuerpo = f.contenido if completo else textwrap.shorten(f.contenido, 220, placeholder=" …")
        print(textwrap.indent(textwrap.fill(cuerpo, 100), "       "))
        print(f"       {f.url}")


def cmd_init_db(_args) -> None:
    from .db import crear_esquema

    crear_esquema()
    print("Esquema creado (extensión vector, tabla fragmentos, índice HNSW).")


def cmd_ingest(args) -> None:
    from .db import contar_fragmentos, crear_esquema
    from .pipeline import ingerir

    # --si-vacia: lo usa el contenedor al arrancar. Así `docker compose up` deja el
    # sistema listo, y reiniciarlo no vuelve a ingerir (operación idempotente).
    if args.si_vacia:
        crear_esquema()
        n = contar_fragmentos()
        if n:
            print(f"La base ya tiene {n} fragmentos; no se vuelve a ingerir.")
            return
    ingerir(forzar_descarga=args.refrescar)


def cmd_stats(_args) -> None:
    from .fragmentacion import fragmentar
    from .fuente import descargar_html, parsear_articulos

    articulos = parsear_articulos(descargar_html(CONFIG.url_fuente, CONFIG.ruta_html))
    largos = sorted(len(a.texto) for a in articulos)
    n = len(largos)
    print(f"Artículos: {n}  |  caracteres totales: {sum(largos)}")
    print(f"Longitud (caracteres): mín {largos[0]}, mediana {largos[n // 2]}, p90 {largos[int(n * .9)]}, máx {largos[-1]}")
    for limite in (800, 1000, 1200, 1500, 2000):
        print(f"  caben enteros en {limite:>4} caracteres: {sum(x <= limite for x in largos) / n:.0%}")
    fragmentos = fragmentar(articulos, CONFIG.max_caracteres, CONFIG.solapamiento)
    partidos = sum(len(a.texto) > CONFIG.max_caracteres for a in articulos)
    print(f"Con máx={CONFIG.max_caracteres} y solapamiento={CONFIG.solapamiento}: "
          f"{len(fragmentos)} fragmentos ({partidos} artículos partidos).")


def cmd_search(args) -> None:
    from .pipeline import recuperar
    from .recuperacion import explicar
    from . import gemini

    if args.explain:
        print(explicar(gemini.embeber_consulta(args.pregunta), args.k, args.exacta))
        return
    _imprimir_fragmentos(recuperar(args.pregunta, args.k, args.exacta), completo=args.completo)


def _responder_e_imprimir(pregunta: str, k: int | None, mostrar_prompt: bool) -> None:
    from .pipeline import responder

    r = responder(pregunta, k)
    if mostrar_prompt:
        print("\n===== PROMPT ENVIADO =====\n" + r.prompt + "\n==========================")
    print(f"\nRespuesta ({r.modelo}):\n" + textwrap.indent(r.texto, "  "))
    _imprimir_fragmentos(r.fragmentos)
    print(f"\nFragmentos citados por el modelo: {r.citados or 'ninguno'}")


def cmd_ask(args) -> None:
    _responder_e_imprimir(args.pregunta, args.k, args.prompt)


def cmd_chat(args) -> None:
    print("Pregunte sobre el Reglamento Estudiantil UTP (línea vacía para salir).")
    while pregunta := input("\n> ").strip():
        _responder_e_imprimir(pregunta, args.k, args.prompt)


def cmd_eval(args) -> None:
    from .evaluacion import escribir_reporte, evaluar

    ruta = escribir_reporte(evaluar(solo_recuperacion=args.solo_recuperacion, k=args.k))
    print(f"\nReporte: {ruta}")


def main(argv: list[str] | None = None) -> None:
    # La consola de Windows a veces no usa UTF-8: evita errores con tildes.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(prog="python -m rag", description="RAG sobre el Reglamento Estudiantil UTP")
    sub = parser.add_subparsers(dest="comando", required=True)

    sub.add_parser("init-db", help="crea extensión, tabla e índice").set_defaults(func=cmd_init_db)

    p = sub.add_parser("ingest", help="descarga, fragmenta, vectoriza y guarda")
    p.add_argument("--refrescar", action="store_true", help="volver a descargar el HTML")
    p.add_argument("--si-vacia", action="store_true", help="ingerir solo si la base está vacía")
    p.set_defaults(func=cmd_ingest)

    sub.add_parser("stats", help="estadísticas de fragmentación (no usa la API)").set_defaults(func=cmd_stats)

    for nombre, func, ayuda in (
        ("search", cmd_search, "solo recuperación"),
        ("ask", cmd_ask, "pregunta con respuesta generada"),
    ):
        p = sub.add_parser(nombre, help=ayuda)
        p.add_argument("pregunta")
        p.add_argument("-k", type=int, default=None, help=f"fragmentos a recuperar (por defecto {CONFIG.top_k})")
        p.set_defaults(func=func)
        if nombre == "search":
            p.add_argument("--exacta", action="store_true", help="búsqueda exacta (sin índice HNSW)")
            p.add_argument("--explain", action="store_true", help="mostrar el plan de ejecución SQL")
            p.add_argument("--completo", action="store_true", help="mostrar el texto completo de cada fragmento")
        else:
            p.add_argument("--prompt", action="store_true", help="mostrar el prompt enviado al modelo")

    p = sub.add_parser("chat", help="preguntas en bucle")
    p.add_argument("-k", type=int, default=None)
    p.add_argument("--prompt", action="store_true")
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("eval", help="ejecuta el conjunto de evaluación")
    p.add_argument("--solo-recuperacion", action="store_true", help="no llama al modelo generativo")
    p.add_argument("-k", type=int, default=None)
    p.set_defaults(func=cmd_eval)

    args = parser.parse_args(argv)
    from google.genai import errors

    try:
        args.func(args)
    except errors.APIError as e:
        # Mensaje claro en lugar de un traceback largo.
        print(f"\nError de la API de Gemini (HTTP {e.code} {e.status}): {e.message}", file=sys.stderr)
        print("Si es 429/503/504 es un límite o saturación temporal: espere un momento y repita.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
