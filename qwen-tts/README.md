# Qwen3-TTS en español en Modal

App de [Modal](https://modal.com) que sirve
[`Qwen/Qwen3-TTS-12Hz-1.7B-Base`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) (Apache 2.0) con clonación
de voz y control de la entonación.

```bash
pip install modal && modal setup   # una vez
modal deploy app.py

# Locutar con una voz guardada (se comparten con la app f5-spanish)
modal run app.py --guion guion.txt --voz "Mi voz" --salida salida.wav

# Guardar antes una voz nueva: de 3 a 30 s de audio limpio y menos de 2 MB
modal run app.py --texto "¿Qué tal?" --voz "Otra voz" --referencia voz.m4a
```

Desde Python:

```python
qwen = modal.Cls.from_name("qwen-tts", "QwenTTS")()
nombre = qwen.locutar.remote(open("guion.txt").read(), "Mi voz")
```

El audio (`{nombre}.wav`) y su informe (`{nombre}.json`) quedan en el volumen `qwen-tts-locuciones`.

## Cómo evita que suene plano

Se generan varias tomas de cada fragmento y se elige la mejor:

- El guion se divide en fragmentos y **cada pregunta va aparte**. Una línea en blanco es una pausa larga.
- Se generan 3 tomas por fragmento y 16 por pregunta, la mitad con una instrucción de tono interrogativo
  (`INSTRUCCION_PREGUNTA`). De cada una se mide el texto que oye Whisper, el parecido
  de la voz y la curva de tono.
- En las preguntas gana la que sube al final (de 4 a 10 semitonos; menos con «qué», «cómo»...). En el resto, la de
  tono más variado que no suba al final. Si ninguna cumple, se repite hasta 3 rondas.

`locutar` acepta `tomas`, `tomas_pregunta`, `rondas` y `semilla`. Los umbrales están al principio de `app.py`.
Las siglas se leen mejor escritas como suenan («pe de efe»).
