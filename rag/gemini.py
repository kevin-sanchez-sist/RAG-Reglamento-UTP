"""Acceso a la API de Gemini: embeddings y generación, con manejo de límites.

Capa gratuita: hay límites de solicitudes por minuto (RPM), tokens por minuto
(TPM) y solicitudes por día (RPD). Cuando se superan, la API responde HTTP 429
(RESOURCE_EXHAUSTED). Estrategia usada aquí:

1. Lotes: se envían varios textos por solicitud de embeddings (menos RPM).
2. Pausa entre lotes: para no superar los tokens por minuto.
3. Reintento con espera exponencial + jitter ante 429 y errores 5xx; si la API
   indica cuánto esperar (`retryDelay`), se respeta ese valor.
4. Caché en disco de embeddings: re-ingerir no vuelve a gastar cuota.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import time
from pathlib import Path
from typing import Callable, TypeVar

import numpy as np
from google import genai
from google.genai import errors, types

from .config import CONFIG, EMBEDDING_DIM

T = TypeVar("T")
_CODIGOS_REINTENTABLES = {429, 500, 502, 503, 504}


def _errores_de_red() -> tuple[type[Exception], ...]:
    """Excepciones de tiempo agotado / conexión de la librería HTTP que use el SDK.

    Según la versión, google-genai usa `httpx` o `httpx2`; se aceptan ambas.
    """
    clases: list[type[Exception]] = []
    for nombre in ("httpx", "httpx2"):
        try:
            modulo = __import__(nombre)
        except ImportError:
            continue
        clases += [getattr(modulo, c) for c in ("TimeoutException", "NetworkError") if hasattr(modulo, c)]
    return tuple(clases) or (TimeoutError,)


_ERRORES_DE_RED = _errores_de_red()

_cliente: genai.Client | None = None
# Clave fijada en tiempo de ejecución (p. ej. escrita en la interfaz web). Si no hay,
# se usa GEMINI_API_KEY del entorno / .env. La clave nunca se guarda en disco.
_clave: str | None = None


def establecer_clave(clave: str) -> None:
    """Usa `clave` en las siguientes llamadas (recrea el cliente si cambió)."""
    global _clave, _cliente
    clave = clave.strip()
    if clave and clave != _clave:
        _clave, _cliente = clave, None


def clave_actual() -> str:
    return _clave or CONFIG.gemini_api_key


def cliente() -> genai.Client:
    global _cliente
    if _cliente is None:
        if not clave_actual():
            raise RuntimeError(
                "Falta la API key de Gemini. Escríbala en la barra lateral de la web o en "
                "GEMINI_API_KEY del archivo .env (clave gratuita en https://aistudio.google.com/apikey)."
            )
        # - timeout: sin él, si la API no responde, el programa espera indefinidamente
        #   (nos pasó en una prueba real).
        # - attempts=1: se desactivan los reintentos internos del SDK para que la única
        #   lógica de reintento sea la nuestra (con_reintentos), visible y explicable.
        _cliente = genai.Client(
            api_key=clave_actual(),
            http_options=types.HttpOptions(
                timeout=int(CONFIG.timeout_segundos * 1000),
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
    return _cliente


# ---------------------------------------------------------------------------
# Reintentos
# ---------------------------------------------------------------------------
def _espera_sugerida(error: errors.APIError) -> float | None:
    """Lee el campo retryDelay (p. ej. "37s") que la API incluye en los 429."""
    match = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"](\d+(?:\.\d+)?)s", str(error.details))
    return float(match.group(1)) if match else None


def con_reintentos(funcion: Callable[[], T], descripcion: str, intentos: int | None = None) -> T:
    intentos = intentos or CONFIG.max_reintentos
    for intento in range(1, intentos + 1):
        try:
            return funcion()
        except errors.APIError as e:
            if e.code not in _CODIGOS_REINTENTABLES or intento == intentos:
                raise
            sugerida = _espera_sugerida(e)
            # Si la API pide esperar mucho (p. ej. ~9 h al agotar la cuota DIARIA), no
            # tiene sentido esperar: se falla de inmediato para que generar() pase al
            # modelo de respaldo, que tiene su propia cuota. Nos ocurrió en una prueba real.
            if sugerida and sugerida > CONFIG.espera_maxima:
                print(f"  [{descripcion}] HTTP {e.code}: la API pide esperar {sugerida:.0f}s "
                      f"(cuota agotada); no se reintenta.", flush=True)
                raise
            espera = sugerida or min(60.0, 2 ** intento)
            motivo = f"HTTP {e.code}"
        except _ERRORES_DE_RED as e:
            # La API no respondió a tiempo o se cortó la conexión: también se reintenta.
            if intento == intentos:
                raise
            espera = min(60.0, 2 ** intento)
            motivo = type(e).__name__
        espera += random.uniform(0, 1)  # jitter: evita reintentos sincronizados
        print(f"  [{descripcion}] {motivo}; reintento {intento}/{intentos - 1} en {espera:.1f}s", flush=True)
        time.sleep(espera)
    raise AssertionError("inalcanzable")


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------
def _normalizar(vector: list[float]) -> np.ndarray:
    """gemini-embedding-001 solo entrega vectores unitarios a 3072 dimensiones.

    Al truncar a 768 hay que normalizar a mano (lo indica la documentación).
    Con vectores unitarios, similitud coseno = producto interno.
    """
    v = np.asarray(vector, dtype=np.float32)
    return v / np.linalg.norm(v)


def _embeber(textos: list[str], tipo_tarea: str) -> list[np.ndarray]:
    respuesta = con_reintentos(
        lambda: cliente().models.embed_content(
            model=CONFIG.modelo_embeddings,
            contents=textos,
            config=types.EmbedContentConfig(task_type=tipo_tarea, output_dimensionality=EMBEDDING_DIM),
        ),
        descripcion=f"embeddings x{len(textos)}",
    )
    return [_normalizar(e.values) for e in respuesta.embeddings]


class _CacheEmbeddings:
    """Diccionario {hash(modelo, dim, texto): vector} persistido en JSON."""

    def __init__(self, ruta: Path):
        self.ruta = ruta
        self.datos: dict[str, list[float]] = json.loads(ruta.read_text("utf-8")) if ruta.exists() else {}

    @staticmethod
    def clave(texto: str) -> str:
        base = f"{CONFIG.modelo_embeddings}|{EMBEDDING_DIM}|RETRIEVAL_DOCUMENT|{texto}"
        return hashlib.sha256(base.encode("utf-8")).hexdigest()

    def obtener(self, texto: str) -> np.ndarray | None:
        v = self.datos.get(self.clave(texto))
        return None if v is None else np.asarray(v, dtype=np.float32)

    def guardar(self, texto: str, vector: np.ndarray) -> None:
        self.datos[self.clave(texto)] = [round(float(x), 7) for x in vector]

    def persistir(self) -> None:
        self.ruta.parent.mkdir(parents=True, exist_ok=True)
        self.ruta.write_text(json.dumps(self.datos), encoding="utf-8")


def embeber_documentos(textos: list[str]) -> list[np.ndarray]:
    """Vectoriza fragmentos (task_type=RETRIEVAL_DOCUMENT) por lotes y con caché."""
    cache = _CacheEmbeddings(CONFIG.ruta_cache_embeddings)
    pendientes = [t for t in dict.fromkeys(textos) if cache.obtener(t) is None]
    print(f"Embeddings: {len(textos) - len(pendientes)} en caché, {len(pendientes)} por calcular.")

    lote = CONFIG.tamano_lote
    for inicio in range(0, len(pendientes), lote):
        bloque = pendientes[inicio : inicio + lote]
        for texto, vector in zip(bloque, _embeber(bloque, "RETRIEVAL_DOCUMENT")):
            cache.guardar(texto, vector)
        cache.persistir()  # se guarda tras cada lote: si algo falla no se pierde lo avanzado
        print(f"  lote {inicio // lote + 1}: {min(inicio + lote, len(pendientes))}/{len(pendientes)}")
        if inicio + lote < len(pendientes):
            time.sleep(CONFIG.pausa_entre_lotes)

    return [cache.obtener(t) for t in textos]


def embeber_consulta(pregunta: str) -> np.ndarray:
    """Vectoriza la pregunta (task_type=RETRIEVAL_QUERY).

    Embeddings asimétricos: el modelo optimiza pregunta y documento para que
    una pregunta quede cerca de los textos que la RESPONDEN, no de otras preguntas.
    """
    return _embeber([pregunta], "RETRIEVAL_QUERY")[0]


# ---------------------------------------------------------------------------
# Generación
# ---------------------------------------------------------------------------
def _modelos_generativos() -> list[str]:
    modelos = [CONFIG.modelo_generativo]
    if CONFIG.modelo_respaldo and CONFIG.modelo_respaldo != CONFIG.modelo_generativo:
        modelos.append(CONFIG.modelo_respaldo)
    return modelos


def generar(prompt: str, instruccion_sistema: str) -> tuple[str, str]:
    """Genera la respuesta. Devuelve (texto, modelo que respondió).

    Si el modelo principal sigue saturado tras unos reintentos (503 "high demand",
    504, 429 o sin respuesta), se usa el modelo de respaldo. Los errores que no son
    de disponibilidad (p. ej. 400, clave inválida) no activan el respaldo.
    """
    config = types.GenerateContentConfig(system_instruction=instruccion_sistema)
    if CONFIG.temperatura is not None:
        config.temperature = CONFIG.temperatura

    modelos = _modelos_generativos()
    for i, modelo in enumerate(modelos):
        hay_respaldo = i < len(modelos) - 1
        try:
            respuesta = con_reintentos(
                lambda: cliente().models.generate_content(model=modelo, contents=prompt, config=config),
                descripcion=f"generación {modelo}",
                intentos=2 if hay_respaldo else None,  # no insistir mucho si hay plan B
            )
            return (respuesta.text or "").strip(), modelo
        except (errors.APIError, *_ERRORES_DE_RED) as e:
            no_disponible = not isinstance(e, errors.APIError) or e.code in _CODIGOS_REINTENTABLES
            if not (hay_respaldo and no_disponible):
                raise
            print(f"  {modelo} no está disponible; se usa el modelo de respaldo {modelos[i + 1]}.", flush=True)
    raise AssertionError("inalcanzable")
