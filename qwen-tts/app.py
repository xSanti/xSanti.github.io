"""Qwen3-TTS 1.7B en español con clonación de voz y control de la entonación, en Modal.

    modal deploy app.py
    modal run app.py --guion guion.txt --voz "Mi voz" --salida salida.wav

Para que la locución no suene plana se generan varias tomas de cada fragmento, se mide su
curva de tono y se elige la mejor. Las preguntas van aparte, con más tomas, una instrucción
de tono en la mitad de ellas y exigiendo que el tono suba al final.
"""

import difflib
import io
import json
import re
import tempfile
import unicodedata
import uuid
from datetime import datetime
from pathlib import Path

import modal

MODELO = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
REVISION = "fd4b254389122332181a7c3db7f27e918eec64e3"
WHISPER = "openai/whisper-large-v3-turbo"

MODELO_DIR = "/modelos/qwen3-tts"
VOCES_DIR = "/voces"
LOCUCIONES_DIR = "/locuciones"

MAX_FRAGMENTO = 220  # caracteres que se generan de una vez
LOTE = 8  # tomas simultáneas en la GPU
VOLUMEN_DB = -20.0
# La clonación no documenta instrucciones, pero las acepta. En una prueba con 4 preguntas
# dieron 26 tomas buenas de 64, frente a 21 sin ellas.
INSTRUCCION_PREGUNTA = (
    "Speak with a curious, genuinely questioning tone, "
    "with a clear rising intonation at the end of the question."
)
PAUSA_FRASE_MS = 350
PAUSA_PREGUNTA_MS = 550  # tras una pregunta, para que respire
PAUSA_PARRAFO_MS = 900

PARECIDO_MINIMO = 0.97  # entre el guion y lo que oye Whisper
VOZ_MINIMA = 0.95  # similitud con la voz de referencia
SUBIDA_MINIMA = 4.0  # semitonos al final de una pregunta de sí o no
SUBIDA_MINIMA_ABIERTA = 1.5  # con «qué», «cómo»... la subida natural es menor
SUBIDA_AFIRMACION = 2.0  # si una afirmación sube más, parece una pregunta
SUBIDA_MAXIMA = 10.0  # por encima suena teatral
RANGO_MAXIMO = 16.0


def descargar_modelos():
    from huggingface_hub import snapshot_download

    snapshot_download(MODELO, revision=REVISION, local_dir=MODELO_DIR)
    snapshot_download(WHISPER, ignore_patterns=["*.bin", "*.msgpack", "*.h5"])


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "sox")
    .uv_pip_install(
        "qwen-tts==0.1.1",
        "torch==2.8.0",
        "torchaudio==2.8.0",
        "pydub==0.25.1",
        "num2words==0.5.14",
    )
    .run_function(descargar_modelos, timeout=1800)
    .env({"HF_HUB_OFFLINE": "1"})
)

app = modal.App("qwen-tts", image=image)
# Las voces se comparten con la app f5-spanish.
voces = modal.Volume.from_name("f5-spanish-voces", create_if_missing=True)
locuciones = modal.Volume.from_name("qwen-tts-locuciones", create_if_missing=True)


# --- Texto -------------------------------------------------------------------


def es_pregunta(texto: str) -> bool:
    return texto.rstrip().endswith("?")


def es_abierta(texto: str) -> bool:
    """Pregunta con «qué», «cómo», «cuánto»..., que en español sube menos al final."""
    return bool(
        re.match(r"¿\s*(?:(?:y|pero|a|de|con|en|por|para)\s+)*(?:qué|quién|cuál|cómo|cuándo|cuánt|dónde)", texto.lower())
    )


def fragmentar(texto: str) -> list[list[str]]:
    """Divide un guion en párrafos (línea en blanco) y estos en fragmentos.

    Cada pregunta es un fragmento propio; el resto junta frases completas.
    """
    parrafos = []
    for parrafo in re.split(r"\n\s*\n", texto):
        fragmentos = []
        for frase in re.split(r"(?<=[.!?…])\s+|\n+|\s+(?=¿)", parrafo):
            frase = " ".join(frase.split())
            if not re.search(r"\w", frase):
                continue
            if (
                fragmentos
                and not es_pregunta(frase)
                and not es_pregunta(fragmentos[-1])
                and len(fragmentos[-1]) + len(frase) < MAX_FRAGMENTO
            ):
                fragmentos[-1] += " " + frase
            else:
                fragmentos.append(frase)
        if fragmentos:
            parrafos.append(fragmentos)
    return parrafos


def parecido(esperado: str, oido: str) -> float:
    """Similitud de 0 a 1 entre dos textos, sin contar tildes, signos ni espacios."""
    from num2words import num2words

    def letras(t):
        t = re.sub(r"(\d)\.(\d{3})", r"\1\2", t.lower()).replace("%", " por ciento")
        t = re.sub(r"\d+", lambda m: num2words(int(m.group()), lang="es"), t)
        return "".join(c for c in unicodedata.normalize("NFD", t) if c.isalnum())

    return difflib.SequenceMatcher(None, letras(esperado), letras(oido), autojunk=False).ratio()


# --- Entonación --------------------------------------------------------------


def entonacion(onda, frecuencia) -> tuple[float, float]:
    """Devuelve (subida final, rango) del tono, en semitonos."""
    import librosa
    import numpy as np

    onda = librosa.resample(np.asarray(onda, dtype=np.float32), orig_sr=frecuencia, target_sr=16000)
    f0, sonoro, _ = librosa.pyin(onda, fmin=65, fmax=400, sr=16000, frame_length=1024, hop_length=160)
    tono = 12 * np.log2(f0[sonoro & np.isfinite(f0)])
    if len(tono) < 20:
        return 0.0, 0.0
    # Mediana móvil: quita los saltos de octava sueltos.
    tono = np.median(np.lib.stride_tricks.sliding_window_view(tono, 5), axis=1)
    final = tono[-60:]  # los últimos 0,6 s con voz
    subida = np.median(final[-6:]) - final[:-6].min()
    return float(subida), float(np.percentile(tono, 95) - np.percentile(tono, 5))


def puntuar(texto: str, toma: dict) -> float:
    expresion = 0.25 * min(toma["rango"], 12) - 0.5 * max(0, toma["rango"] - RANGO_MAXIMO)
    if es_pregunta(texto):
        tope = 4 if es_abierta(texto) else 8
        expresion += min(toma["subida"], tope) - max(0, toma["subida"] - SUBIDA_MAXIMA)
        expresion += 2 * es_pregunta(toma["oido"])
    elif texto.endswith("."):
        expresion -= max(0, toma["subida"] - SUBIDA_AFIRMACION)
    return (
        expresion
        - 100 * max(0, PARECIDO_MINIMO - toma["parecido"])
        - 100 * max(0, VOZ_MINIMA - toma["voz"])
    )


def es_buena(texto: str, toma: dict) -> bool:
    if toma["parecido"] < PARECIDO_MINIMO or toma["voz"] < VOZ_MINIMA:
        return False
    if es_pregunta(texto):
        minima = SUBIDA_MINIMA_ABIERTA if es_abierta(texto) else SUBIDA_MINIMA
        return es_pregunta(toma["oido"]) and minima <= toma["subida"] <= SUBIDA_MAXIMA
    return not texto.endswith(".") or toma["subida"] <= SUBIDA_AFIRMACION


# --- Motor -------------------------------------------------------------------


class Motor:
    def __init__(self):
        import torch
        from qwen_tts import Qwen3TTSModel
        from transformers import pipeline

        self.tts = Qwen3TTSModel.from_pretrained(
            MODELO_DIR, device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        self.asr = pipeline(
            "automatic-speech-recognition", model=WHISPER, dtype=torch.float16, device="cuda:0"
        )

    def transcribir(self, ondas, frecuencia) -> list[str]:
        import librosa

        ondas = [librosa.resample(o, orig_sr=frecuencia, target_sr=16000) for o in ondas]
        salidas = self.asr(
            [{"raw": o, "sampling_rate": 16000} for o in ondas],
            batch_size=LOTE,
            generate_kwargs={"language": "spanish", "task": "transcribe"},
        )
        return [s["text"].strip() for s in salidas]

    def preparar_voz(self, audio: bytes, transcripcion: str = "") -> tuple[bytes, str]:
        """Pasa la referencia a WAV mono y la transcribe si hace falta."""
        import numpy as np
        from pydub import AudioSegment
        from pydub.exceptions import CouldntDecodeError

        with tempfile.NamedTemporaryFile() as f:
            f.write(audio)
            f.flush()
            try:
                pista = AudioSegment.from_file(f.name)
            except (CouldntDecodeError, IndexError):
                raise ValueError("No se puede leer el audio de referencia.")
        pista = recortar(pista.set_channels(1).set_frame_rate(24000).set_sample_width(2))
        if not 3 <= pista.duration_seconds <= 30:
            raise ValueError(f"La referencia debe durar entre 3 y 30 s y dura {pista.duration_seconds:.1f} s.")
        if not transcripcion.strip():
            onda = np.array(pista.get_array_of_samples(), dtype=np.float32) / 32768
            transcripcion = self.transcribir([onda], 24000)[0]
        wav = io.BytesIO()
        pista.export(wav, format="wav")
        return wav.getvalue(), transcripcion.strip()

    def _huella(self, onda, frecuencia):
        """Vector de la voz, normalizado."""
        import librosa
        import torch

        destino = self.tts.model.speaker_encoder_sample_rate
        onda = librosa.resample(onda, orig_sr=frecuencia, target_sr=destino)
        with torch.no_grad():
            v = self.tts.model.extract_speaker_embedding(audio=onda, sr=destino).float().flatten()
        return v / v.norm()

    def _tomas(self, textos, instrucciones, voz, huella) -> list[dict]:
        ondas, frecuencia = self.tts.generate_voice_clone(
            text=textos,
            language="Spanish",
            voice_clone_prompt=[voz] * len(textos),
            instruct_ids=[
                self.tts._tokenize_texts([self.tts._build_instruct_text(i)])[0] if i else None
                for i in instrucciones
            ],
            non_streaming_mode=True,
            # 12,5 códigos por segundo; el margen corta las tomas que se desbocan.
            max_new_tokens=60 + 2 * max(map(len, textos)),
        )
        tomas = []
        for texto, instruccion, onda, oido in zip(
            textos, instrucciones, ondas, self.transcribir(ondas, frecuencia)
        ):
            subida, rango = entonacion(onda, frecuencia)
            tomas.append(
                {
                    "onda": onda,
                    "frecuencia": frecuencia,
                    "instruccion": bool(instruccion),
                    "oido": oido,
                    "parecido": round(parecido(texto, oido), 3),
                    "voz": round(float(self._huella(onda, frecuencia) @ huella), 3),
                    "subida": round(subida, 1),
                    "rango": round(rango, 1),
                }
            )
        return tomas

    def sintetizar(
        self, audio, transcripcion, texto, tomas=3, tomas_pregunta=16, rondas=3, semilla=0
    ) -> tuple[bytes, list[dict]]:
        """Devuelve el WAV y un informe por fragmento."""
        import soundfile as sf
        import torch
        from pydub import AudioSegment

        parrafos = fragmentar(texto)
        if not parrafos:
            raise ValueError("El texto está vacío.")
        textos = [f for p in parrafos for f in p]
        torch.manual_seed(semilla)

        onda_ref, frecuencia_ref = sf.read(io.BytesIO(audio), dtype="float32")
        huella = self._huella(onda_ref, frecuencia_ref)
        voz = self.tts.create_voice_clone_prompt((onda_ref, frecuencia_ref), transcripcion)[0]

        mejores = [None] * len(textos)
        for ronda in range(rondas):
            pendientes = [i for i, t in enumerate(textos) if not mejores[i] or not es_buena(t, mejores[i])]
            trabajos = [
                (i, INSTRUCCION_PREGUNTA if es_pregunta(textos[i]) and n % 2 else None)
                for i in pendientes
                for n in range(tomas_pregunta if es_pregunta(textos[i]) else tomas)
            ]
            trabajos.sort(key=lambda t: len(textos[t[0]]))  # lotes de longitud parecida
            for inicio in range(0, len(trabajos), LOTE):
                lote = trabajos[inicio : inicio + LOTE]
                nuevas = self._tomas([textos[i] for i, _ in lote], [ins for _, ins in lote], voz, huella)
                for (i, _), toma in zip(lote, nuevas):
                    toma["ronda"] = ronda + 1
                    toma["puntos"] = round(puntuar(textos[i], toma), 2)
                    print(i, json.dumps({k: v for k, v in toma.items() if k != "onda"}, ensure_ascii=False))
                    if not mejores[i] or toma["puntos"] > mejores[i]["puntos"]:
                        mejores[i] = toma

        total, informe, elegidas = AudioSegment.empty(), [], iter(mejores)
        for n, fragmentos in enumerate(parrafos, 1):
            anterior = None
            for fragmento in fragmentos:
                toma = next(elegidas)
                wav = io.BytesIO()
                sf.write(wav, toma.pop("onda"), toma.pop("frecuencia"), format="WAV", subtype="PCM_16")
                wav.seek(0)
                pista = recortar(AudioSegment.from_wav(wav))
                pista = pista.apply_gain(min(VOLUMEN_DB - pista.dBFS, -1 - pista.max_dBFS))
                if len(total):
                    if anterior is None:
                        pausa = PAUSA_PARRAFO_MS
                    else:
                        pausa = PAUSA_PREGUNTA_MS if es_pregunta(anterior) else PAUSA_FRASE_MS
                    total += AudioSegment.silent(pausa, pista.frame_rate)
                inicio = len(total)
                total += pista
                informe.append(
                    {
                        "parrafo": n,
                        "inicio_s": inicio / 1000,
                        "fin_s": len(total) / 1000,
                        "texto": fragmento,
                        "buena": es_buena(fragmento, toma),
                        **toma,
                    }
                )
                anterior = fragmento
        salida = io.BytesIO()
        total.export(salida, format="wav")
        return salida.getvalue(), informe


def recortar(pista):
    """Quita el silencio de los extremos dejando un margen para no comerse finales suaves."""
    from pydub.silence import detect_leading_silence

    umbral = pista.dBFS - 30
    inicio = max(0, detect_leading_silence(pista, umbral, 5) - 30)
    fin = max(0, detect_leading_silence(pista.reverse(), umbral, 5) - 80)
    return pista[inicio : len(pista) - fin].fade_in(5).fade_out(20)


# --- Voces guardadas ---------------------------------------------------------


def guardar_voz(nombre: str, wav: bytes, transcripcion: str) -> dict:
    voz = {"id": uuid.uuid4().hex, "nombre": nombre, "transcripcion": transcripcion}
    destino = Path(VOCES_DIR) / voz["id"]
    destino.mkdir(parents=True)
    (destino / "voz.wav").write_bytes(wav)
    (destino / "voz.json").write_text(json.dumps(voz, ensure_ascii=False), "utf-8")
    voces.commit()
    return voz


def leer_voz(voz: str) -> tuple[bytes, str]:
    """Busca por id o por nombre."""
    voces.reload()
    datos = [json.loads(f.read_text("utf-8")) for f in Path(VOCES_DIR).glob("*/voz.json")]
    halladas = [v for v in datos if voz in (v["id"], v["nombre"])]
    if len(halladas) != 1:
        raise ValueError(f"Hay {len(halladas)} voces «{voz}». Disponibles: {[(v['nombre'], v['id']) for v in datos]}")
    return (Path(VOCES_DIR) / halladas[0]["id"] / "voz.wav").read_bytes(), halladas[0]["transcripcion"]


# --- Modal -------------------------------------------------------------------


@app.cls(
    gpu="A10",
    volumes={VOCES_DIR: voces, LOCUCIONES_DIR: locuciones},
    timeout=3600,
    scaledown_window=120,
    max_containers=1,  # tope de gasto
    restrict_modal_access=True,
)
class QwenTTS:
    @modal.enter()
    def cargar(self):
        self.motor = Motor()

    @modal.method()
    def guardar_voz(self, nombre: str, audio: bytes, transcripcion: str = "") -> dict:
        return guardar_voz(nombre, *self.motor.preparar_voz(audio, transcripcion))

    @modal.method()
    def locutar(self, texto: str, voz: str, **opciones) -> str:
        """Locuta con una voz guardada (id o nombre). Opciones: las de `Motor.sintetizar`.

        Deja `{nombre}.wav` y su informe `{nombre}.json` en el volumen y devuelve el nombre.
        """
        audio, informe = self.motor.sintetizar(*leer_voz(voz), texto, **opciones)
        nombre = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
        raiz = Path(LOCUCIONES_DIR)
        (raiz / f"{nombre}.wav").write_bytes(audio)
        (raiz / f"{nombre}.json").write_text(json.dumps(informe, ensure_ascii=False, indent=1), "utf-8")
        locuciones.commit()
        return nombre


@app.local_entrypoint()
def main(voz: str, texto: str = "", guion: str = "", referencia: str = "", salida: str = "salida.wav"):
    """Locuta `texto` o el fichero `guion`. Con `referencia`, antes guarda ese audio como `voz`."""
    texto = Path(guion).read_text("utf-8") if guion else texto
    if referencia:
        audio = Path(referencia).read_bytes()
        if len(audio) > 2_000_000:  # límite de entrada de un contenedor restringido
            raise SystemExit("La referencia pasa de 2 MB: recórtala o conviértela a MP3 o M4A.")
        voz = QwenTTS().guardar_voz.remote(voz, audio)["id"]
    nombre = QwenTTS().locutar.remote(texto, voz)
    Path(salida).write_bytes(b"".join(locuciones.read_file(f"{nombre}.wav")))
    print(f"Audio guardado en {salida}")
    for f in json.loads(b"".join(locuciones.read_file(f"{nombre}.json"))):
        if not f["buena"]:
            print(f"Escucha {f['inicio_s']:.1f} s: «{f['texto']}» (se oye «{f['oido']}»)")
