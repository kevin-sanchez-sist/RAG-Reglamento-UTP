"""Pruebas de construcción del prompt y del manejo de reintentos (sin red)."""
import pytest
from google.genai import errors

from rag import gemini
from rag.pipeline import Respuesta
from rag.prompt import FRASE_SIN_RESPUESTA, INSTRUCCION_SISTEMA, construir_prompt
from rag.recuperacion import Resultado


def _resultado(articulo="42", similitud=0.8, notas=None):
    return Resultado(1, "TÍTULO SEGUNDO: DE LOS ESTUDIANTES DE PREGRADO", "Capítulo IV", articulo,
                     1, 1, "url", notas, "Texto del artículo.", similitud)


def test_prompt_numera_fragmentos_y_conserva_pregunta():
    p = construir_prompt("¿Qué es PRUEBA?", [_resultado("42"), _resultado("43", notas="MODIFICADO")])
    assert "[1] Art. 42" in p and "[2] Art. 43" in p
    assert "Nota de vigencia: MODIFICADO" in p
    assert "PREGUNTA: ¿Qué es PRUEBA?" in p


def test_instruccion_exige_abstenerse_con_frase_fija():
    assert FRASE_SIN_RESPUESTA in INSTRUCCION_SISTEMA


def test_prompt_sin_fragmentos():
    assert "no se recuperó ningún fragmento" in construir_prompt("x", [])


def test_citas_detectadas_ignoran_numeros_invalidos():
    r = Respuesta("p", "Según [1] y [3], y también [9].", [_resultado(), _resultado(), _resultado()], "")
    assert r.citados == [1, 3]


def test_reintenta_ante_429_y_luego_responde(monkeypatch):
    monkeypatch.setattr(gemini.time, "sleep", lambda s: None)
    llamadas = {"n": 0}

    def funcion():
        llamadas["n"] += 1
        if llamadas["n"] < 3:
            raise errors.ClientError(429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED",
                                                     "details": [{"retryDelay": "2s"}]}})
        return "ok"

    assert gemini.con_reintentos(funcion, "prueba") == "ok"
    assert llamadas["n"] == 3


def test_reintenta_si_la_api_no_responde_a_tiempo(monkeypatch):
    monkeypatch.setattr(gemini.time, "sleep", lambda s: None)
    error_de_tiempo = gemini._ERRORES_DE_RED[0]
    llamadas = {"n": 0}

    def funcion():
        llamadas["n"] += 1
        if llamadas["n"] == 1:
            raise error_de_tiempo("sin respuesta")
        return "ok"

    assert gemini.con_reintentos(funcion, "prueba") == "ok"
    assert llamadas["n"] == 2


class _ModelosFalsos:
    """Sustituye cliente().models: falla con `error` para los modelos de `caidos`."""

    def __init__(self, caidos, error):
        self.caidos, self.error, self.usados = caidos, error, []

    def generate_content(self, model, contents, config):
        self.usados.append(model)
        if model in self.caidos:
            raise self.error

        class R:
            text = f"respuesta de {model}"
        return R()


def _preparar(monkeypatch, caidos, error):
    import dataclasses
    from rag import config as cfg

    falsos = _ModelosFalsos(caidos, error)
    monkeypatch.setattr(gemini.time, "sleep", lambda s: None)
    monkeypatch.setattr(gemini, "cliente", lambda: type("C", (), {"models": falsos})())
    nueva = dataclasses.replace(cfg.CONFIG, modelo_generativo="principal", modelo_respaldo="respaldo")
    monkeypatch.setattr(gemini, "CONFIG", nueva)
    return falsos


def test_usa_respaldo_si_el_principal_esta_saturado(monkeypatch):
    saturado = errors.ServerError(503, {"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}})
    falsos = _preparar(monkeypatch, {"principal"}, saturado)
    texto, modelo = gemini.generar("prompt", "sistema")
    assert modelo == "respaldo" and texto == "respuesta de respaldo"
    assert falsos.usados == ["principal", "principal", "respaldo"]  # 2 intentos y luego respaldo


def test_no_usa_respaldo_ante_error_del_cliente(monkeypatch):
    invalido = errors.ClientError(400, {"error": {"code": 400, "message": "bad", "status": "INVALID_ARGUMENT"}})
    falsos = _preparar(monkeypatch, {"principal"}, invalido)
    with pytest.raises(errors.ClientError):
        gemini.generar("prompt", "sistema")
    assert falsos.usados == ["principal"]


def test_clave_escrita_en_la_web_tiene_prioridad(monkeypatch):
    monkeypatch.setattr(gemini, "_clave", None)
    monkeypatch.setattr(gemini, "_cliente", object())
    gemini.establecer_clave("  clave-de-la-web  ")
    assert gemini.clave_actual() == "clave-de-la-web"
    assert gemini._cliente is None  # el cliente se recrea con la clave nueva


def test_no_reintenta_errores_del_cliente(monkeypatch):
    monkeypatch.setattr(gemini.time, "sleep", lambda s: None)

    def funcion():
        raise errors.ClientError(400, {"error": {"code": 400, "message": "bad", "status": "INVALID_ARGUMENT"}})

    with pytest.raises(errors.ClientError):
        gemini.con_reintentos(funcion, "prueba")
