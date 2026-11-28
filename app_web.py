"""Interfaz web mínima (Streamlit) para la demostración en vivo.

    streamlit run app_web.py      ->  http://localhost:8501

Muestra la respuesta citada y, debajo, los fragmentos recuperados con su
similitud, para poder analizar en vivo por qué el sistema acierta o falla.
"""
import streamlit as st

from rag import gemini
from rag.config import CONFIG
from rag.db import contar_fragmentos
from rag.pipeline import recuperar, responder

st.set_page_config(page_title="RAG · Reglamento Estudiantil UTP", page_icon="📘", layout="wide")
st.title("📘 Reglamento Estudiantil UTP — preguntas con citas")
st.caption(f"Fuente: {CONFIG.url_fuente} · Embeddings: {CONFIG.modelo_embeddings} · Generación: {CONFIG.modelo_generativo}")

with st.sidebar:
    st.header("API key de Gemini")
    # La clave se escribe aquí para no tener que editar archivos. Solo vive en la
    # memoria del servidor local mientras corre; no se guarda en disco.
    clave = st.text_input("Clave", type="password", help="Gratuita en https://aistudio.google.com/apikey")
    if clave:
        gemini.establecer_clave(clave)
        st.success("Clave configurada")
    elif CONFIG.gemini_api_key:
        st.success("Usando la clave del archivo .env")
    else:
        st.info("Pegue una clave gratuita de [Google AI Studio](https://aistudio.google.com/apikey) para preguntar.")

    st.header("Parámetros")
    k = st.slider("k (fragmentos a recuperar)", 1, 15, CONFIG.top_k)
    solo_recuperacion = st.toggle("Solo recuperación (no llama al modelo generativo)")
    mostrar_prompt = st.toggle("Mostrar el prompt enviado")
    try:
        st.metric("Fragmentos en la base", contar_fragmentos())
    except Exception as e:  # base caída o sin ingerir
        st.error(f"No hay conexión con la base: {e}")

if not gemini.clave_actual():
    st.warning("Para preguntar, escriba su API key de Gemini en la barra lateral (es gratuita).")

pregunta = st.text_input("Pregunta", placeholder="¿Hasta cuándo puedo cancelar el semestre?")

if st.button("Preguntar", type="primary") and pregunta.strip():
    with st.spinner("Buscando en el reglamento…"):
        try:
            if solo_recuperacion:
                fragmentos, respuesta = recuperar(pregunta, k), None
            else:
                respuesta = responder(pregunta, k)
                fragmentos = respuesta.fragmentos
        except Exception as e:  # clave faltante o inválida, cuota agotada, Gemini saturado…
            if isinstance(e, gemini.errors.APIError):
                ayuda = {
                    400: "La API key no es válida. Revise la clave de la barra lateral.",
                    403: "La API key no tiene permiso o fue desactivada. Cree otra en Google AI Studio.",
                    429: "Se agotó la cuota gratuita. Espere unos minutos o use otra clave.",
                    503: "Gemini está saturado en este momento. Intente de nuevo en unos segundos.",
                }.get(e.code, "")
                st.error(f"Gemini respondió HTTP {e.code}: {e.message}\n\n{ayuda}")
            else:
                st.error(f"No se pudo responder: {e}")
            st.stop()

    if respuesta:
        st.subheader("Respuesta")
        st.caption(f"Generada por `{respuesta.modelo}`")
        st.markdown(respuesta.texto)
        if mostrar_prompt:
            with st.expander("Prompt enviado a Gemini"):
                st.code(respuesta.prompt, language="text")

    st.subheader("Fragmentos recuperados")
    citados = set(respuesta.citados) if respuesta else set()
    for i, f in enumerate(fragmentos, start=1):
        marca = "✅ citado · " if i in citados else ""
        with st.expander(f"[{i}] {marca}{f.cita} · similitud {f.similitud:.3f} · {f.poblacion}"):
            st.caption(f"{f.titulo} › {f.capitulo}")
            st.write(f.contenido)
            if f.notas_vigencia:
                st.info(f"Nota de vigencia: {f.notas_vigencia}")
            st.markdown(f"[Ver artículo en el sitio de la UTP]({f.url})")
