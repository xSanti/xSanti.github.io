"""F5-TTS en español (jpgallegoar/F5-Spanish) con clonación de voz, en Modal.

    modal deploy app.py
    modal run app.py --guion guion.txt --voz "Mi voz" --salida salida.wav
"""

import difflib
import io
import json
import random
import re
import tempfile
import unicodedata
import uuid
from datetime import datetime
from pathlib import Path

import modal

REPO = "jpgallegoar/F5-Spanish"
REVISION = "4765c14ffd01075479c2fde8615831acc0adca9a"
CHECKPOINT = "model_1200000.safetensors"
VOCODER = "charactr/vocos-mel-24khz"
WHISPER = "openai/whisper-large-v3-turbo"  # el que usa f5-tts para transcribir

MODELO_DIR = "/modelos/f5-spanish"
VOCODER_DIR = "/modelos/vocos"
VOCES_DIR = "/voces"
LOCUCIONES_DIR = "/locuciones"

MAX_TEXTO = 10_000  # caracteres por petición
MAX_FRAGMENTO = 150  # caracteres que se generan de una vez
PAUSA_FRASE_MS = 350
PAUSA_PARRAFO_MS = 900
PARECIDO_MINIMO = 0.95  # por debajo, el fragmento se repite
MAX_AUDIO = 20 * 1024 * 1024  # bytes del audio de referencia
MAX_REFERENCIA_S = 12  # f5-tts recorta la referencia a partir de aquí


def descargar_modelos():
    from huggingface_hub import hf_hub_download, snapshot_download

    for fichero in (CHECKPOINT, "vocab.txt"):
        hf_hub_download(REPO, fichero, revision=REVISION, local_dir=MODELO_DIR)
    for fichero in ("config.yaml", "pytorch_model.bin"):
        hf_hub_download(VOCODER, fichero, local_dir=VOCODER_DIR)
    snapshot_download(WHISPER, ignore_patterns=["*.bin", "*.msgpack", "*.h5"])


image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("ffmpeg")
    .uv_pip_install(
        "f5-tts==1.2.0",
        "torch==2.8.0",
        "torchaudio==2.8.0",
        "torchcodec==0.7.0",
        "transformers==4.57.6",
        "x-transformers==2.31.20",
        "gradio==6.17.3",
        "fastapi==0.168.4",
        "python-multipart==0.0.37",
        "num2words==0.5.14",
    )
    # Los pesos van dentro de la imagen: los arranques en frío no descargan nada.
    .run_function(descargar_modelos, timeout=1800)
    .env({"HF_HUB_OFFLINE": "1"})
)

app = modal.App("f5-spanish", image=image)
voces = modal.Volume.from_name("f5-spanish-voces", create_if_missing=True)
locuciones = modal.Volume.from_name("f5-spanish-locuciones", create_if_missing=True)


# --- Texto -------------------------------------------------------------------

_NUMERO = re.compile(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?(?!\d)|\d+(?:[.,]\d+)?")


def _numero_a_palabras(m: re.Match) -> str:
    from num2words import num2words

    def leer(digitos):
        # Ceros a la izquierda o cifras muy largas (teléfonos): dígito a dígito.
        if len(digitos) > 12 or (len(digitos) > 1 and digitos[0] == "0"):
            return " ".join(num2words(int(d), lang="es") for d in digitos)
        return num2words(int(digitos), lang="es")

    numero = m.group()
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?", numero):
        numero = numero.replace(".", "")  # punto de millares
    entero, separador, decimales = re.fullmatch(r"(\d+)(?:([.,])(\d+))?", numero).groups()
    if not separador:
        return leer(entero)
    return f"{leer(entero)} {'coma' if separador == ',' else 'punto'} {leer(decimales)}"


def normalizar(texto: str) -> str:
    """Escribe con letras cifras y símbolos, que el modelo no lee bien."""
    texto = re.sub(r"(?<=\d):(?=\d)", " ", texto)  # 10:30 -> diez treinta
    texto = re.sub(r"(?<=\d)\s*%", " por ciento", texto)
    texto = re.sub(r"(?<=\d)\s*€", " euros", texto)
    texto = re.sub(r"(?<=\d)\s*\$", " dólares", texto)
    texto = _NUMERO.sub(_numero_a_palabras, texto)
    return re.sub(r"\s+", " ", texto).strip()


def fragmentar(texto: str) -> list[list[str]]:
    """Divide un guion en párrafos (línea en blanco) y estos en fragmentos de frases completas."""
    parrafos = []
    for parrafo in re.split(r"\n\s*\n", texto):
        fragmentos = []
        for frase in re.split(r"(?<=[.!?…])\s+|\n+", normalizar_lineas(parrafo)):
            if not re.search(r"\w", frase):
                continue
            if fragmentos and len(fragmentos[-1]) + len(frase) < MAX_FRAGMENTO:
                fragmentos[-1] += " " + frase
            else:
                fragmentos.append(frase)
        if fragmentos:
            parrafos.append(fragmentos)
    return parrafos


def normalizar_lineas(texto: str) -> str:
    return "\n".join(normalizar(linea) for linea in texto.splitlines())


def parecido(esperado: str, oido: str) -> float:
    """Similitud de 0 a 1 entre dos textos, sin contar tildes, signos ni espacios."""

    def letras(t):
        t = unicodedata.normalize("NFD", normalizar(t).lower())
        return "".join(c for c in t if c.isalnum())

    return difflib.SequenceMatcher(None, letras(esperado), letras(oido), autojunk=False).ratio()


# --- Motor -------------------------------------------------------------------


class Motor:
    def __init__(self, modelo_dir=MODELO_DIR, vocoder_dir=VOCODER_DIR, device=None):
        from f5_tts.api import F5TTS

        self.tts = F5TTS(
            model="F5TTS_Base",  # arquitectura del checkpoint (F5-TTS v0)
            ckpt_file=f"{modelo_dir}/{CHECKPOINT}",
            vocab_file=f"{modelo_dir}/vocab.txt",
            vocoder_local_path=vocoder_dir,
            device=device,
        )

    def preparar_voz(self, audio: bytes, texto: str = "") -> tuple[bytes, str]:
        """Devuelve la referencia recortada en WAV y su transcripción."""
        from f5_tts.infer.utils_infer import preprocess_ref_audio_text
        from pydub import AudioSegment
        from pydub.exceptions import CouldntDecodeError

        texto = texto.strip()
        with tempfile.NamedTemporaryFile() as f:
            f.write(audio)
            f.flush()
            try:
                duracion = AudioSegment.from_file(f.name).duration_seconds
            except (CouldntDecodeError, IndexError):
                raise ValueError("No se puede leer el audio de referencia.")
            if texto and duracion > MAX_REFERENCIA_S:
                # Se recortaría el audio y el texto dejaría de corresponderse.
                raise ValueError(
                    f"El audio dura {duracion:.1f} s: con transcripción propia el máximo es "
                    f"{MAX_REFERENCIA_S} s. Recórtalo o deja vacía la transcripción."
                )
            # El texto de relleno evita la transcripción interna, que no fija idioma.
            recortado, _ = preprocess_ref_audio_text(f.name, texto or "-")

        if AudioSegment.from_file(recortado).duration_seconds < 1:
            raise ValueError("El audio de referencia está en silencio o dura menos de 1 s.")
        if not texto:
            texto = self.tts.transcribe(recortado, "spanish")
            if not texto:
                raise ValueError("No se ha reconocido voz en el audio de referencia.")
        return Path(recortado).read_bytes(), normalizar(texto)

    def _generar(self, ref, texto_ref, texto, velocidad, pasos, semilla):
        import soundfile as sf
        from f5_tts.infer.utils_infer import remove_silence_edges
        from pydub import AudioSegment

        onda, frecuencia, _ = self.tts.infer(
            ref, texto_ref, texto, speed=velocidad, nfe_step=pasos, seed=semilla
        )
        wav = io.BytesIO()
        sf.write(wav, onda, frecuencia, format="WAV", subtype="PCM_16")
        wav.seek(0)
        return remove_silence_edges(AudioSegment.from_wav(wav))

    def _oir(self, audio) -> str:
        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            audio.export(f.name, format="wav")
            return self.tts.transcribe(f.name, "spanish")

    def sintetizar(
        self, audio, texto_ref, texto, velocidad=1.0, pasos=32, semilla=None, intentos=3
    ) -> tuple[bytes, list[dict]]:
        """Devuelve el WAV y un informe por fragmento.

        `audio` y `texto_ref` son los que devuelve `preparar_voz`. Cada fragmento se
        transcribe y, si no se parece al texto, se repite con otra semilla hasta
        `intentos` veces y se queda el mejor. Con `intentos=1` no se revisa.
        """
        from pydub import AudioSegment, effects

        parrafos = fragmentar(texto)
        if not parrafos:
            raise ValueError("El texto está vacío.")
        semilla = random.randrange(2**31) if semilla is None else semilla

        total, informe = AudioSegment.empty(), []
        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            f.write(audio)
            f.flush()
            for n, fragmentos in enumerate(parrafos, 1):
                for i, fragmento in enumerate(fragmentos):
                    mejor = None
                    for intento in range(intentos):
                        corte = self._generar(
                            f.name, texto_ref, fragmento, velocidad, pasos, semilla + intento
                        )
                        oido = self._oir(corte) if intentos > 1 else ""
                        nota = parecido(fragmento, oido) if intentos > 1 else None
                        if mejor is None or nota > mejor[1]:
                            mejor = (corte, nota, oido, intento + 1)
                        if nota is None or nota >= PARECIDO_MINIMO:
                            break
                    corte, nota, oido, intento = mejor
                    if len(total):
                        total += AudioSegment.silent(PAUSA_FRASE_MS if i else PAUSA_PARRAFO_MS, 24000)
                    inicio = len(total)
                    total += corte
                    informe.append(
                        {
                            "parrafo": n,
                            "inicio_s": inicio / 1000,
                            "fin_s": len(total) / 1000,
                            "texto": fragmento,
                            "oido": oido,
                            "parecido": nota,
                            "intento": intento,
                        }
                    )
                    print(json.dumps(informe[-1], ensure_ascii=False))
        salida = io.BytesIO()
        effects.normalize(total, headroom=1.0).export(salida, format="wav")
        return salida.getvalue(), informe


# --- Voces guardadas ---------------------------------------------------------


class Biblioteca:
    """Voces en el volumen: una carpeta por voz con `voz.wav` y `voz.json`."""

    def __init__(self, volumen, raiz=VOCES_DIR):
        self.volumen, self.raiz = volumen, Path(raiz)

    def listar(self) -> list[dict]:
        self.volumen.reload()
        return [json.loads(f.read_text("utf-8")) for f in sorted(self.raiz.glob("*/voz.json"))]

    def guardar(self, nombre: str, wav: bytes, transcripcion: str) -> dict:
        voz = {"id": uuid.uuid4().hex, "nombre": nombre, "transcripcion": transcripcion}
        destino = self.raiz / voz["id"]
        destino.mkdir(parents=True)
        (destino / "voz.wav").write_bytes(wav)
        (destino / "voz.json").write_text(json.dumps(voz, ensure_ascii=False), "utf-8")
        self.volumen.commit()
        return voz

    def buscar(self, voz: str) -> dict:
        """Busca por id o por nombre."""
        halladas = [v for v in self.listar() if voz in (v["id"], v["nombre"])]
        if not halladas:
            raise LookupError(f"No existe la voz «{voz}».")
        if len(halladas) > 1:
            raise ValueError(f"Hay varias voces llamadas «{voz}»: usa el id.")
        return halladas[0]

    def leer(self, voz: str) -> tuple[bytes, str]:
        datos = self.buscar(voz)
        return (self.raiz / datos["id"] / "voz.wav").read_bytes(), datos["transcripcion"]

    def borrar(self, voz: str):
        destino = self.raiz / self.buscar(voz)["id"]
        for fichero in destino.iterdir():
            fichero.unlink()
        destino.rmdir()
        self.volumen.commit()


# --- API ---------------------------------------------------------------------


def crear_api(motor, biblioteca):
    from typing import Annotated

    from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
    from fastapi.responses import JSONResponse, StreamingResponse

    api = FastAPI(title="F5-TTS Spanish")

    @api.exception_handler(ValueError)
    def _error_de_entrada(_: Request, e: ValueError):
        return JSONResponse({"detail": str(e)}, status_code=400)

    @api.exception_handler(LookupError)
    def _no_encontrado(_: Request, e: LookupError):
        return JSONResponse({"detail": str(e)}, status_code=404)

    def leer_audio(subida):
        datos = subida.file.read(MAX_AUDIO + 1)
        if len(datos) > MAX_AUDIO:
            raise HTTPException(413, "El audio de referencia es demasiado grande.")
        return datos

    @api.post("/voces", status_code=201)
    def crear_voz(
        nombre: Annotated[str, Form(min_length=1, max_length=100)],
        audio: Annotated[UploadFile, File()],
        transcripcion: Annotated[str, Form()] = "",
    ):
        wav, texto = motor.preparar_voz(leer_audio(audio), transcripcion)
        return biblioteca.guardar(nombre, wav, texto)

    @api.get("/voces")
    def listar_voces():
        return biblioteca.listar()

    @api.delete("/voces/{voz}", status_code=204)
    def borrar_voz(voz: str):
        biblioteca.borrar(voz)

    @api.post("/tts", response_class=Response)
    def tts(
        texto: Annotated[str, Form(min_length=1, max_length=MAX_TEXTO)],
        voz: Annotated[str, Form()] = "",
        audio: Annotated[UploadFile | None, File()] = None,
        transcripcion: Annotated[str, Form()] = "",
        velocidad: Annotated[float, Form(ge=0.5, le=2.0)] = 1.0,
        pasos: Annotated[int, Form(ge=8, le=64)] = 32,
        semilla: Annotated[int | None, Form(ge=0, lt=2**31)] = None,
        intentos: Annotated[int, Form(ge=1, le=5)] = 3,
    ):
        if bool(voz) == (audio is not None):
            raise HTTPException(400, "Indica `voz` o `audio`, uno de los dos.")
        if voz:
            wav, texto_ref = biblioteca.leer(voz)
        else:
            wav, texto_ref = motor.preparar_voz(leer_audio(audio), transcripcion)
        resultado, informe = motor.sintetizar(
            wav, texto_ref, texto, velocidad, pasos, semilla, intentos
        )
        dudosos = sum(f["parecido"] is not None and f["parecido"] < PARECIDO_MINIMO for f in informe)
        # A trozos: un contenedor restringido no puede devolver más de 2 MB de una vez.
        trozos = (resultado[i : i + 2**19] for i in range(0, len(resultado), 2**19))
        return StreamingResponse(
            trozos,
            media_type="audio/wav",
            headers={"X-Fragmentos-Dudosos": str(dudosos), "Content-Length": str(len(resultado))},
        )

    return api


# --- Modal -------------------------------------------------------------------


@app.cls(
    gpu="A10",
    volumes={VOCES_DIR: voces, LOCUCIONES_DIR: locuciones},
    timeout=1200,
    scaledown_window=120,
    max_containers=2,  # tope de gasto
    restrict_modal_access=True,
)
class F5Spanish:
    @modal.enter()
    def cargar(self):
        self.motor = Motor()
        self.biblioteca = Biblioteca(voces)

    @modal.method()
    def guardar_voz(self, nombre: str, audio: bytes, transcripcion: str = "") -> dict:
        return self.biblioteca.guardar(nombre, *self.motor.preparar_voz(audio, transcripcion))

    @modal.method()
    def locutar(self, texto: str, voz: str, velocidad: float = 1.0, **opciones) -> tuple[str, list[dict]]:
        """Locuta con una voz guardada (id o nombre)."""
        return self._guardar(self.motor.sintetizar(*self.biblioteca.leer(voz), texto, velocidad, **opciones))

    @modal.method()
    def clonar(
        self, texto: str, audio: bytes, transcripcion: str = "", velocidad: float = 1.0, **opciones
    ) -> tuple[str, list[dict]]:
        """Locuta con la voz de un audio, sin guardar la voz."""
        voz = self.motor.preparar_voz(audio, transcripcion)
        return self._guardar(self.motor.sintetizar(*voz, texto, velocidad, **opciones))

    def _guardar(self, resultado) -> tuple[str, list[dict]]:
        """Deja el WAV y su informe en el volumen y devuelve el nombre del WAV.

        Un contenedor restringido no puede devolver más de 2 MB de una vez.
        """
        audio, informe = resultado
        nombre = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
        raiz = Path(LOCUCIONES_DIR)
        (raiz / f"{nombre}.wav").write_bytes(audio)
        (raiz / f"{nombre}.json").write_text(json.dumps(informe, ensure_ascii=False, indent=1), "utf-8")
        locuciones.commit()
        return f"{nombre}.wav", informe

    # Exige las cabeceras Modal-Key y Modal-Secret.
    @modal.asgi_app(requires_proxy_auth=True)
    def web(self):
        return crear_api(self.motor, self.biblioteca)


@app.local_entrypoint()
def main(
    texto: str = "",
    guion: str = "",
    voz: str = "",
    referencia: str = "",
    transcripcion: str = "",
    salida: str = "salida.wav",
    velocidad: float = 1.0,
):
    """Locuta `texto` o el fichero `guion` con una `voz` guardada o un audio de `referencia`."""
    if bool(voz) == bool(referencia):
        raise SystemExit("Indica --voz o --referencia, uno de los dos.")
    texto = Path(guion).read_text("utf-8") if guion else texto
    if voz:
        fichero, informe = F5Spanish().locutar.remote(texto, voz, velocidad)
    else:
        audio = Path(referencia).read_bytes()
        if len(audio) > 2_000_000:  # límite de entrada de un contenedor restringido
            raise SystemExit("La referencia pasa de 2 MB: recórtala a 5-12 s o conviértela a MP3 o M4A.")
        fichero, informe = F5Spanish().clonar.remote(texto, audio, transcripcion, velocidad)
    Path(salida).write_bytes(b"".join(locuciones.read_file(fichero)))
    print(f"Audio guardado en {salida}")
    for f in informe:
        if f["parecido"] < PARECIDO_MINIMO:
            print(f"Escucha {f['inicio_s']:.1f} s: «{f['texto']}» (se oye «{f['oido']}»)")
