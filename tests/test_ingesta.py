"""Pruebas de lectura, limpieza y fragmentación (no usan la API ni la base)."""
from rag.fragmentacion import fragmentar, fragmentar_articulo
from rag.fuente import Articulo, parsear_articulos
from rag.limpieza import limpiar_texto

HTML_MINIMO = """
<main>
<details class="capitulos-principal" open><summary>TÍTULO SEGUNDO: DE LOS ESTUDIANTES DE PREGRADO</summary>
<ul class="detalles">
  <li><a href="#">Capítulo IV - DE LA MATRÍCULA ACADÉMICA</a></li>
  <ul class="contenido-categorias">
    <li id="articulocompleto-42">
      <h3><a id="articulo-42" href="https://x/articulo-42/">ARTÍCULO 42o.:</a></h3>
      <div class="post-content">
        <p>Quedarán en calidad de <strong>«PRUEBA»</strong>, los alumnos con promedio inferior a 3,0.</p>
        <p><strong>PARÁGRAFO 1:</strong></p>
        <p>Este artículo no se aplicará al estudiante que haya aprobado los primeros semestres.</p>
        <details><summary>Notas de Vigencia</summary><p>MODIFICADO MEDIANTE ACUERDO No. 15</p></details>
      </div>
    </li>
    <li id="articulocompleto-35">
      <h3><a href="https://x/articulo-35/">ARTÍCULO 35o.:</a></h3>
      <div class="post-content"><details><summary>Notas de Vigencia</summary><p>DEROGADO MEDIANTE ACUERDO No. 27</p></details></div>
    </li>
  </ul>
</ul>
</details>
<details class="capitulos-principal"><summary>TÍTULO TERCERO: DE LOS ESTUDIANTES DE POSTGRADO</summary>
<ul class="detalles">
  <li><a href="#">Capítulo I - DE LA INSCRIPCIÓN</a></li>
  <ul class="contenido-categorias">
    <li id="articulocompleto-136">
      <h3><a href="https://x/articulo-135a/">ARTÍCULO 135o.A:</a></h3>
      <div class="post-content"><ul><li>Primer inciso</li><li>Segundo inciso</li></ul></div>
    </li>
  </ul>
</ul>
</details>
</main>
"""


def _articulo(texto: str) -> Articulo:
    return Articulo("TÍTULO X", "Capítulo Y", "1", "url", texto, "")


# --- Lectura del HTML --------------------------------------------------------
def test_parsea_jerarquia_y_numeros():
    arts = parsear_articulos(HTML_MINIMO)
    assert [a.numero for a in arts] == ["42", "35", "135A"]
    assert arts[0].titulo.startswith("TÍTULO SEGUNDO")
    assert arts[0].capitulo == "Capítulo IV - DE LA MATRÍCULA ACADÉMICA"
    assert arts[2].titulo.startswith("TÍTULO TERCERO")  # cambia el título


def test_separa_notas_de_vigencia_y_une_paragrafos():
    art = parsear_articulos(HTML_MINIMO)[0]
    assert "ACUERDO No. 15" in art.notas_vigencia
    assert "ACUERDO" not in art.texto  # la nota no contamina el texto vectorizado
    assert "«PRUEBA», los alumnos" in art.texto  # <strong> no parte la oración
    assert "PARÁGRAFO 1: Este artículo no se aplicará" in art.texto


def test_articulo_derogado_conserva_la_nota():
    art = parsear_articulos(HTML_MINIMO)[1]
    assert "DEROGADO" in art.texto


def test_listas_como_incisos():
    assert parsear_articulos(HTML_MINIMO)[2].texto == "- Primer inciso\n- Segundo inciso"


# --- Limpieza ----------------------------------------------------------------
def test_limpieza_normaliza_espacios_y_lineas():
    assert limpiar_texto("  hola  mundo \n\n -\n ARTÍCULO\n fin ") == "hola mundo\nfin"


# --- Fragmentación -----------------------------------------------------------
def test_articulo_corto_es_un_solo_fragmento():
    fr = fragmentar_articulo(_articulo("Texto corto."), max_caracteres=100, solapamiento=20)
    assert len(fr) == 1 and fr[0].total_partes == 1
    assert "(parte" not in fr[0].encabezado


def test_articulo_largo_respeta_limite_y_solapa():
    parrafos = [f"Párrafo {i} " + "palabra " * 15 for i in range(10)]
    texto = "\n".join(p.strip() for p in parrafos)
    fr = fragmentar_articulo(_articulo(texto), max_caracteres=300, solapamiento=150)
    assert len(fr) > 1
    assert all(len(f.contenido) <= 300 for f in fr)
    # el último párrafo de cada fragmento reaparece al inicio del siguiente
    for anterior, siguiente in zip(fr, fr[1:]):
        assert anterior.contenido.split("\n")[-1] in siguiente.contenido
    # no se pierde ningún párrafo
    unido = "\n".join(f.contenido for f in fr)
    assert all(p.strip() in unido for p in parrafos)


def test_parrafo_gigante_se_parte_sin_cortar_palabras():
    texto = " ".join(f"palabra{i}" for i in range(200))
    fr = fragmentar_articulo(_articulo(texto), max_caracteres=200, solapamiento=40)
    assert all(len(f.contenido) <= 200 for f in fr)
    palabras = set(texto.split())
    for f in fr:
        assert all(p.lstrip("…") in palabras for p in f.contenido.split())


def test_encabezado_incluye_jerarquia():
    fr = fragmentar([_articulo("x")], 100, 10)[0]
    assert fr.texto_para_embedding.startswith("TÍTULO X > Capítulo Y > ARTÍCULO 1\n")
