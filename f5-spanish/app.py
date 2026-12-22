"""F5-TTS en español (jpgallegoar/F5-Spanish) con clonación de voz, en Modal.

    modal deploy app.py
    modal run app.py --texto "Hola" --referencia voz.wav --salida salida.wav
"""

import io
import json
import re
import tempfile
import uuid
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

MAX_TEXTO = 3000  # caracteres por petición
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

    def sintetizar(self, audio, texto_ref, texto, velocidad=1.0, pasos=32, semilla=None) -> bytes:
        """`audio` y `texto_ref` son los que devuelve `preparar_voz`."""
        import soundfile as sf

        texto = normalizar(texto)
        if not texto:
            raise ValueError("El texto está vacío.")
        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            f.write(audio)
            f.flush()
            onda, frecuencia, _ = self.tts.infer(
                f.name, texto_ref, texto, speed=velocidad, nfe_step=pasos, seed=semilla
            )
        salida = io.BytesIO()
        sf.write(salida, onda, frecuencia, format="WAV", subtype="PCM_16")
        return salida.getvalue()


# --- API ---------------------------------------------------------------------


def crear_api(motor, volumen, voces_dir=VOCES_DIR):
    from typing import Annotated

    from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
    from fastapi.responses import JSONResponse

    api = FastAPI(title="F5-TTS Spanish")
    raiz = Path(voces_dir)

    @api.exception_handler(ValueError)
    def _error_de_entrada(_: Request, e: ValueError):
        return JSONResponse({"detail": str(e)}, status_code=400)

    def leer_audio(subida):
        datos = subida.file.read(MAX_AUDIO + 1)
        if len(datos) > MAX_AUDIO:
            raise HTTPException(413, "El audio de referencia es demasiado grande.")
        return datos

    def carpeta(voz_id):
        # Los ids son uuid4 en hexadecimal; cualquier otra cosa no es una ruta válida.
        if re.fullmatch(r"[0-9a-f]{32}", voz_id):
            volumen.reload()
            if (raiz / voz_id / "voz.json").is_file():
                return raiz / voz_id
        raise HTTPException(404, "Esa voz no existe.")

    @api.post("/voces", status_code=201)
    def crear_voz(
        nombre: Annotated[str, Form(min_length=1, max_length=100)],
        audio: Annotated[UploadFile, File()],
        transcripcion: Annotated[str, Form()] = "",
    ):
        wav, texto = motor.preparar_voz(leer_audio(audio), transcripcion)
        voz = {"id": uuid.uuid4().hex, "nombre": nombre, "transcripcion": texto}
        destino = raiz / voz["id"]
        destino.mkdir(parents=True)
        (destino / "voz.wav").write_bytes(wav)
        (destino / "voz.json").write_text(json.dumps(voz, ensure_ascii=False), "utf-8")
        volumen.commit()
        return voz

    @api.get("/voces")
    def listar_voces():
        volumen.reload()
        return [json.loads(f.read_text("utf-8")) for f in sorted(raiz.glob("*/voz.json"))]

    @api.delete("/voces/{voz_id}", status_code=204)
    def borrar_voz(voz_id: str):
        destino = carpeta(voz_id)
        for fichero in destino.iterdir():
            fichero.unlink()
        destino.rmdir()
        volumen.commit()

    @api.post("/tts", response_class=Response)
    def tts(
        texto: Annotated[str, Form(min_length=1, max_length=MAX_TEXTO)],
        voz_id: Annotated[str, Form()] = "",
        audio: Annotated[UploadFile | None, File()] = None,
        transcripcion: Annotated[str, Form()] = "",
        velocidad: Annotated[float, Form(ge=0.5, le=2.0)] = 1.0,
        pasos: Annotated[int, Form(ge=8, le=64)] = 32,
        semilla: Annotated[int | None, Form(ge=0, lt=2**32)] = None,
    ):
        if bool(voz_id) == (audio is not None):
            raise HTTPException(400, "Indica `voz_id` o `audio`, uno de los dos.")
        if voz_id:
            origen = carpeta(voz_id)
            wav = (origen / "voz.wav").read_bytes()
            texto_ref = json.loads((origen / "voz.json").read_text("utf-8"))["transcripcion"]
        else:
            wav, texto_ref = motor.preparar_voz(leer_audio(audio), transcripcion)
        resultado = motor.sintetizar(wav, texto_ref, texto, velocidad, pasos, semilla)
        return Response(resultado, media_type="audio/wav")

    return api


# --- Modal -------------------------------------------------------------------


@app.cls(
    gpu="A10",
    volumes={VOCES_DIR: voces},
    timeout=600,
    scaledown_window=120,
    max_containers=2,  # tope de gasto
)
class F5Spanish:
    @modal.enter()
    def cargar(self):
        self.motor = Motor()

    @modal.method()
    def clonar(self, audio: bytes, texto: str, transcripcion: str = "", velocidad: float = 1.0) -> bytes:
        wav, texto_ref = self.motor.preparar_voz(audio, transcripcion)
        return self.motor.sintetizar(wav, texto_ref, texto, velocidad)

    # Exige las cabeceras Modal-Key y Modal-Secret.
    @modal.asgi_app(requires_proxy_auth=True)
    def web(self):
        return crear_api(self.motor, voces)


@app.local_entrypoint()
def main(texto: str, referencia: str, transcripcion: str = "", salida: str = "salida.wav", velocidad: float = 1.0):
    audio = Path(referencia).read_bytes()
    Path(salida).write_bytes(F5Spanish().clonar.remote(audio, texto, transcripcion, velocidad))
    print(f"Audio guardado en {salida}")
