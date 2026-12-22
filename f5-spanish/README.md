# F5-TTS en español en Modal

App de [Modal](https://modal.com) que sirve [`jpgallegoar/F5-Spanish`](https://huggingface.co/jpgallegoar/F5-Spanish)
con clonación de voz a partir de unos segundos de audio.

> **Licencia:** la ficha del modelo se contradice: los metadatos dicen `cc-by-nc-4.0` (sin uso comercial) y
> el texto, CC0. Acláralo con el autor antes de un uso comercial.
> Clona solo voces para las que tengas permiso.

## Desplegar

```bash
pip install modal
modal setup          # una vez, inicia sesión en Modal
modal deploy app.py  # imprime la URL de la API
```

## Usarla desde Modal

Desde Python, con la app desplegada:

```python
import modal

f5 = modal.Cls.from_name("f5-spanish", "F5Spanish")()
f5.guardar_voz.remote("Mi voz", open("voz.wav", "rb").read())  # una sola vez
nombre = f5.locutar.remote(open("guion.txt").read(), "Mi voz")

locuciones = modal.Volume.from_name("f5-spanish-locuciones")
open("salida.wav", "wb").write(b"".join(locuciones.read_file(f"{nombre}.wav")))
```

O desde la terminal:

```bash
modal run app.py --guion guion.txt --voz "Mi voz" --salida salida.wav
modal run app.py --texto "Hola, esto es una prueba." --referencia voz.wav
```

Las locuciones hechas así quedan en el volumen `f5-spanish-locuciones`, que también se puede abrir y descargar
desde la web de Modal. Las voces están en `f5-spanish-voces`.

**Guiones largos:** el texto se genera por fragmentos de frases completas, con una pausa entre ellos y otra
más larga en cada línea en blanco. Whisper transcribe cada fragmento; si no coincide con el guion, se repite
hasta 3 veces y se queda el mejor. Junto al WAV, `{nombre}.json` trae, por fragmento, los tiempos y lo que se ha oído.
Las siglas se leen mejor escritas como suenan («pe de efe», «te pe uve»).

## API HTTP

Crea un *proxy auth token* en los ajustes de tu workspace de Modal; sin él la API responde 401.

```bash
URL=https://...modal.run
AUTH=(-H "Modal-Key: $MODAL_KEY" -H "Modal-Secret: $MODAL_SECRET")

curl -L "${AUTH[@]}" "$URL/voces" -F nombre="Mi voz" -F audio=@voz.wav           # guardar una voz
curl -L "${AUTH[@]}" "$URL/tts" -F "texto=<guion.txt" -F voz="Mi voz" -o salida.wav
curl -L "${AUTH[@]}" "$URL/tts" -F texto="Hola" -F audio=@voz.wav -o salida.wav  # sin guardarla
curl -L "${AUTH[@]}" "$URL/voces"                                                # listar
curl -L "${AUTH[@]}" -X DELETE "$URL/voces/ID"                                   # borrar
```

| Campo de `/tts` | Valor |
|---|---|
| `texto` | Hasta 10 000 caracteres. Las cifras se pasan a letras. |
| `voz` o `audio` | Una voz guardada (nombre o id) o un audio de referencia (uno de los dos). |
| `transcripcion` | Opcional: lo que dice `audio`. Si falta, se transcribe con Whisper. |
| `velocidad` | 0.5–2.0 (1.0) |
| `pasos` | 8–64 (32): menos es más rápido, más es mejor calidad. |
| `semilla` | Para repetir un resultado. |
| `intentos` | 1–5 (3): repeticiones por fragmento; con 1 no se revisa. |

La cabecera `X-Fragmentos-Dudosos` dice cuántos fragmentos no han llegado a coincidir.

**Referencia:** entre 5 y 12 s, una sola persona, sin música ni ruido. Lo que pase de 12 s se recorta.
Desde Python o la terminal, el fichero debe ocupar menos de 2 MB (en MP3 o M4A sobra).

## Coste

Usa una GPU A10 que se apaga tras 2 minutos sin peticiones, con un máximo de 2 contenedores.
Se cambia en `@app.cls` (`gpu`, `scaledown_window`, `max_containers`).
