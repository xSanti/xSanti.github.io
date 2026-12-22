import pytest

from app import normalizar


@pytest.mark.parametrize(
    "entrada, esperado",
    [
        ("Tengo 3 gatos.", "Tengo tres gatos."),
        ("Son 1.234,50 €", "Son mil doscientos treinta y cuatro coma cincuenta euros"),
        ("Subió un 3,5%.", "Subió un tres coma cinco por ciento."),
        ("Pi es 3.14", "Pi es tres punto catorce"),
        ("En 2024, 5 más", "En dos mil veinticuatro, cinco más"),
        ("Vale 1,05", "Vale uno coma cero cinco"),
        ("A las 10:30", "A las diez treinta"),
        ("Fin del 1999.", "Fin del mil novecientos noventa y nueve."),
        ("¡Hola,\n  Ñoño!", "¡Hola, Ñoño!"),
    ],
)
def test_normalizar(entrada, esperado):
    assert normalizar(entrada) == esperado
