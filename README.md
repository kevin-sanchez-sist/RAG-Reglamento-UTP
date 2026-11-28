# RAG sobre el Reglamento Estudiantil de la UTP

Sistema de *Retrieval-Augmented Generation* que responde preguntas en lenguaje natural sobre el
[Reglamento Estudiantil de la Universidad Tecnológica de Pereira](https://secretariageneral.utp.edu.co/reglamentoestudiantil/)
(Acuerdo 28 de 2003 y sus reformas), **citando los artículos** de donde obtiene la respuesta y
**diciendo explícitamente cuando el reglamento no contiene la respuesta**.

| Componente | Tecnología |
|---|---|
| Base vectorial | PostgreSQL 17 + pgvector (Docker) |
| Embeddings | `gemini-embedding-001`, 768 dimensiones |
| Generación | `gemini-4-hydrogen`, con respaldo automático `gemini-3.5-flash-lite` (capa gratuita) |
| Interfaz | Línea de comandos y web (Streamlit) |

## Arquitectura

```
INDEXACIÓN (una vez)                                   CONSULTA (cada pregunta)

 HTML del sitio UTP                                     pregunta
   │ fuente.py      descarga y extrae artículos           │ gemini.py      embedding RETRIEVAL_QUERY
   │ limpieza.py    normaliza el texto                    │ recuperacion.py ORDER BY embedding <=> q LIMIT k
   │ fragmentacion.py 222 artículos -> 256 fragmentos      │ prompt.py      instrucciones + fragmentos [1..k]
   │ gemini.py      embeddings RETRIEVAL_DOCUMENT         │ gemini.py      generación
   ▼ db.py          tabla fragmentos + índice HNSW ────────▶ respuesta con citas
```

```
├── docker-compose.yml   PostgreSQL+pgvector y la aplicación
├── Dockerfile
├── .env.example         plantilla de configuración (la API key va en .env, que no se sube)
├── sql/schema.sql       extensión, tabla e índice HNSW
├── rag/
│   ├── config.py        parámetros desde variables de entorno
│   ├── fuente.py        lectura del HTML: artículos con Título, Capítulo y notas de vigencia
│   ├── limpieza.py      normalización del texto
│   ├── fragmentacion.py fragmentación por artículo con solapamiento
│   ├── gemini.py        embeddings y generación: lotes, reintentos, caché, modelo de respaldo
│   ├── db.py            conexión y escritura en PostgreSQL
│   ├── recuperacion.py  consulta de similitud con pgvector
│   ├── prompt.py        construcción del prompt aumentado
│   ├── pipeline.py      orquestación: ingerir() y responder()
│   ├── evaluacion.py    evaluación con métricas automáticas
│   └── __main__.py      línea de comandos
├── app_web.py           interfaz web
├── eval/preguntas.json  conjunto de evaluación (15 preguntas)
├── data/                copia local del HTML del reglamento (documento público)
└── tests/               pruebas unitarias
```

## Decisiones de diseño

La justificación completa de cada decisión está en el comentario del módulo indicado.

| Decisión | Elección | Dónde se justifica |
|---|---|---|
| Fuente | HTML del sitio (no el PDF): estructura explícita, URL por artículo, notas de vigencia aparte | [rag/fuente.py](rag/fuente.py) |
| Fragmento | Un fragmento por artículo, máx. **1200 caracteres** (el 91 % de los artículos cabe entero), con encabezado `Título > Capítulo > Artículo` | [rag/fragmentacion.py](rag/fragmentacion.py) |
| Solapamiento | **200 caracteres** entre partes de un mismo artículo, cortando en incisos/oraciones | [rag/fragmentacion.py](rag/fragmentacion.py) |
| Embeddings | 768 dimensiones (Matryoshka; HNSW admite ≤ 2000), normalizados, tareas asimétricas | [rag/config.py](rag/config.py), [rag/gemini.py](rag/gemini.py) |
| Métrica | **Coseno** (`<=>`) | [rag/recuperacion.py](rag/recuperacion.py) |
| Índice | **HNSW** (m=16, ef_construction=64, ef_search=40), verificado contra búsqueda exacta | [rag/recuperacion.py](rag/recuperacion.py), [sql/schema.sql](sql/schema.sql) |
| k | **5** fragmentos | [rag/recuperacion.py](rag/recuperacion.py) |
| Prompt | Solo usar el contexto, citar `[n]` + artículo, frase fija cuando no sabe, distinguir pregrado/posgrado, incluir excepciones | [rag/prompt.py](rag/prompt.py) |
| Capa gratuita | Lotes, pausas, reintentos con espera exponencial y `retryDelay`, tiempo límite, caché de embeddings, modelo de respaldo | [rag/gemini.py](rag/gemini.py) |

## Puesta en marcha (un solo comando)

Requisitos: [Docker Desktop](https://www.docker.com/products/docker-desktop/) abierto y una API key **gratuita** de
Gemini (<https://aistudio.google.com/apikey>, se crea en un minuto con una cuenta de Google). No hay que configurar
ningún archivo.

```bash
git clone https://github.com/kevin-sanchez-sist/RAG-Reglamento-UTP.git
cd RAG-Reglamento-UTP
docker compose up --build
```

Ese comando:
1. levanta PostgreSQL 17 con pgvector y crea la extensión, la tabla y el índice HNSW;
2. **ingiere el reglamento automáticamente** (222 artículos → 256 fragmentos → embeddings → PostgreSQL). Usa la caché de
   embeddings incluida (`data/cache_embeddings.json`), así que no consume cuota de la API y tarda segundos. Si la base ya
   tiene datos no vuelve a ingerir;
3. abre la interfaz web en **<http://localhost:8501>**.

En la web, pegue la API key en la **barra lateral** y pregunte. La clave solo vive en la memoria del servidor local
mientras corre; no se guarda en disco ni se sube a ningún lado.

**Para usar la línea de comandos** (opcional), la clave va en un archivo `.env`:
```bash
cp .env.example .env        # PowerShell: Copy-Item .env.example .env   (y poner la clave en GEMINI_API_KEY=)
docker compose up -d        # recarga la configuración
docker compose exec app python -m rag ask "¿Cuándo queda un estudiante en calidad de PRUEBA?"
```

Detener: `docker compose down` (añadir `-v` para borrar también la base de datos).

> **Límites de la capa gratuita:** si aparece un error de cuota (429) o de saturación (503), el sistema reintenta y, si
> persiste, usa el modelo de respaldo. Si ambos están agotados, hay que esperar a que se renueve la cuota diaria o usar otra clave.

Sin el contenedor de la aplicación: `docker compose up -d db`, `pip install -r requirements.txt` y los mismos
comandos con `python -m rag ...` (primero `python -m rag ingest`).

## Comandos

| Comando | Qué hace |
|---|---|
| `python -m rag stats` | Estadísticas de la fragmentación (no usa la API) |
| `python -m rag ingest [--refrescar]` | Descarga, fragmenta, vectoriza y guarda |
| `python -m rag search "pregunta" [-k 8] [--completo]` | Solo recuperación: fragmentos y similitud |
| `python -m rag search "pregunta" --explain [--exacta]` | Plan de ejecución SQL: uso del índice HNSW vs. búsqueda exacta |
| `python -m rag ask "pregunta" [--prompt]` | Respuesta con citas (y el prompt enviado) |
| `python -m rag chat` | Preguntas en bucle |
| `python -m rag eval [--solo-recuperacion] [-k N]` | Ejecuta el conjunto de evaluación y genera un reporte en `eval/resultados/` |
| `python -m pytest` | Pruebas unitarias (sin red ni base de datos) |

## Evaluación

[eval/preguntas.json](eval/preguntas.json) tiene 15 preguntas, cada una con sus artículos esperados y la respuesta esperada:

| Tipo | Cantidad | Qué evalúa |
|---|---|---|
| Directa | 3 | La respuesta está en un solo artículo |
| Procedimiento con excepciones | 4 | Que la respuesta incluya parágrafos y salvedades |
| Combinar varios fragmentos | 3 | Recuperar y sintetizar 2–3 artículos, incluido pregrado vs. posgrado |
| Fuera del corpus | 3 | Que el sistema se abstenga en lugar de inventar |
| Referencia a número de artículo | 2 | Caso límite de la búsqueda semántica |

Métricas automáticas: acierto@k, cobertura, MRR y abstención correcta. La calidad de cada respuesta se juzga a mano
comparándola con la respuesta esperada. Resultados: [eval/resultados/](eval/resultados/).

## Privacidad

Según la [página de precios](https://ai.google.dev/gemini-api/docs/pricing) y los
[términos adicionales de la API de Gemini](https://ai.google.dev/gemini-api/terms) (consultados el 26/11/2026), en la capa
gratuita el contenido enviado y las respuestas **se usan para mejorar los productos de Google**. Por eso solo se usa un
**documento público** y no deben escribirse datos personales en las preguntas.
