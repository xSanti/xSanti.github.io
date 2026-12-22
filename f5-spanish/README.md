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

Prueba sin desplegar:

```bash
modal run app.py --texto "Hola, esto es una prueba." --referencia voz.wav --salida salida.wav
```

## API

Crea un *proxy auth token* en los ajustes de tu workspace de Modal; sin él la API responde 401.

```bash
URL=https://...modal.run
AUTH=(-H "Modal-Key: $MODAL_KEY" -H "Modal-Secret: $MODAL_SECRET")

# Clonar al vuelo
curl -L "${AUTH[@]}" "$URL/tts" -F texto="Hola, ¿qué tal?" -F audio=@voz.wav -o salida.wav

# Guardar una voz y reutilizarla
curl -L "${AUTH[@]}" "$URL/voces" -F nombre="Mi voz" -F audio=@voz.wav
curl -L "${AUTH[@]}" "$URL/tts" -F texto="Hola de nuevo" -F voz_id=ID -o salida.wav

curl -L "${AUTH[@]}" "$URL/voces"               # listar
curl -L "${AUTH[@]}" -X DELETE "$URL/voces/ID"  # borrar
```

| Campo de `/tts` | Valor |
|---|---|
| `texto` | Hasta 3000 caracteres. Las cifras se pasan a letras. |
| `voz_id` o `audio` | Una voz guardada o un audio de referencia (uno de los dos). |
| `transcripcion` | Opcional: lo que dice `audio`. Si falta, se transcribe con Whisper. |
| `velocidad` | 0.5–2.0 (1.0) |
| `pasos` | 8–64 (32): menos es más rápido, más es mejor calidad. |
| `semilla` | Para repetir un resultado. |

**Referencia:** entre 5 y 12 s, una sola persona, sin música ni ruido. Lo que pase de 12 s se recorta.

## Coste

Usa una GPU A10 que se apaga tras 2 minutos sin peticiones, con un máximo de 2 contenedores.
Se cambia en `@app.cls` (`gpu`, `scaledown_window`, `max_containers`).
