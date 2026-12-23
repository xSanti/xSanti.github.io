import numpy as np
import pytest

from app import MAX_FRAGMENTO, entonacion, es_abierta, es_buena, es_pregunta, fragmentar, parecido, puntuar


def test_fragmentar_separa_las_preguntas():
    guion = "Miras una cifra. ¿Es la tuya?\nSi falta algo, mal.\n\nLa de siempre: ¿he ganado dinero?\nY ya. Fin."
    assert fragmentar(guion) == [
        ["Miras una cifra.", "¿Es la tuya?", "Si falta algo, mal."],
        ["La de siempre:", "¿he ganado dinero?", "Y ya. Fin."],
    ]
    assert fragmentar(" \n\n ... ") == []
    assert all(len(f) <= MAX_FRAGMENTO for p in fragmentar("Una frase cualquiera. " * 50) for f in p)


def test_tipos_de_pregunta():
    assert es_pregunta("¿Seguro que es la tuya?") and not es_pregunta("Sí.")
    assert es_abierta("¿Y qué hago?") and es_abierta("¿Por qué no?") and es_abierta("¿Cuánto cuesta?")
    assert not es_abierta("¿Quieres buscar tú?") and not es_abierta("¿he ganado dinero?")


def tono(semitonos):
    f = 120 * 2 ** (np.asarray(semitonos) / 12)
    fase = 2 * np.pi * np.cumsum(f) / 24000
    return sum(np.sin(k * fase) / k for k in range(1, 6)) * 0.2


@pytest.mark.parametrize("final, minimo, maximo", [(7, 5, 8), (0, -0.5, 0.5), (-5, -0.5, 1)])
def test_entonacion(final, minimo, maximo):
    curva = np.concatenate([np.zeros(24000), np.linspace(0, final, 7200), np.full(2400, final)])
    subida, _ = entonacion(tono(curva), 24000)
    assert minimo <= subida <= maximo


def test_se_elige_la_que_sube_pero_no_a_cualquier_precio():
    plana = {"parecido": 1, "voz": 0.97, "subida": 0.5, "rango": 5, "oido": "¿Es la tuya?"}
    sube = {**plana, "subida": 7}
    otra_voz = {**sube, "voz": 0.7}
    exagerada = {**sube, "subida": 18}
    p = "¿Es la tuya?"
    assert puntuar(p, sube) > puntuar(p, exagerada) and not es_buena(p, exagerada)
    assert puntuar(p, sube) > puntuar(p, plana) > puntuar(p, otra_voz)
    assert es_buena(p, sube) and not es_buena(p, plana) and not es_buena(p, otra_voz)


def test_parecido():
    assert parecido("Diecisiete mil tickets", "17.000 tickets") == 1


def test_una_afirmacion_no_debe_subir():
    baja = {"parecido": 1, "voz": 0.97, "subida": -1, "rango": 10, "oido": "Y la caja."}
    sube = {**baja, "subida": 7, "rango": 13}
    assert puntuar("Y la caja.", baja) > puntuar("Y la caja.", sube)
    assert es_buena("Y la caja.", baja) and not es_buena("Y la caja.", sube)
    assert es_buena("La de siempre:", sube)
