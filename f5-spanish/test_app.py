import pytest

from app import MAX_FRAGMENTO, fragmentar, normalizar, parecido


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


def test_fragmentar():
    guion = "Uno. Dos.\nTres sin punto\nCuatro\n\n  \n\nCinco: " + "palabra " * 15 + "fin. " + "Otra " * 10 + "vez."
    parrafos = fragmentar(guion)
    assert parrafos[0] == ["Uno. Dos. Tres sin punto Cuatro"]
    assert len(parrafos) == 2 and len(parrafos[1]) == 2
    assert all(len(f) <= MAX_FRAGMENTO for p in parrafos for f in p)
    assert fragmentar(" \n\n ... ") == []


def test_parecido():
    assert parecido("Cuesta veinticinco euros.", "cuesta 25 €") == 1
    assert parecido("Llegan albaranes", "Otra cosa distinta") < 0.6
