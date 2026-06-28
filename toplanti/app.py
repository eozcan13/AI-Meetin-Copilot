import json
import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from openai import OpenAI

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"

load_dotenv(dotenv_path=ENV_PATH, override=True)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

app = FastAPI(title="AI Meeting Copilot")

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

WHISPER_MODEL = "whisper-1"
CHAT_MODEL = "gpt-4o"
ALLOWED_AUDIO_EXTENSIONS = {".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".wav", ".webm"}

SYSTEM_PROMPT = (
    "Sen profesyonel bir toplantı asistanısın. Sana verilen toplantı metnini kısaca "
    "özetle ve net bir aksiyon maddeleri listesi çıkar. "
    'Yanıtını yalnızca şu JSON formatında ver: '
    '{"ozet": "string", "aksiyon_maddeleri": ["string", ...]}'
)


def get_openai_client() -> OpenAI:
    if not OPENAI_API_KEY:
        raise ValueError(
            f"OPENAI_API_KEY tanımlı değil. Beklenen dosya yolu: {ENV_PATH}"
        )
    return OpenAI(api_key=OPENAI_API_KEY)


def analyze_transcript_with_ai(transcript: str) -> dict:
    client = get_openai_client()

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": transcript},
        ],
    )

    raw_content = response.choices[0].message.content
    if not raw_content:
        raise ValueError("OpenAI API boş yanıt döndürdü.")

    data = json.loads(raw_content)

    ozet = str(data.get("ozet", "")).strip()
    aksiyon_maddeleri = data.get("aksiyon_maddeleri", [])

    if not ozet:
        raise ValueError("API yanıtında özet bulunamadı.")
    if not isinstance(aksiyon_maddeleri, list):
        raise ValueError("API yanıtında aksiyon maddeleri geçersiz formatta.")

    aksiyon_maddeleri = [
        str(item).strip() for item in aksiyon_maddeleri if str(item).strip()
    ]

    return {"ozet": ozet, "aksiyon_maddeleri": aksiyon_maddeleri}


async def transcribe_audio_file(audio: UploadFile) -> str:
    if not audio.filename:
        raise ValueError("Ses dosyası gerekli.")

    suffix = Path(audio.filename).suffix.lower() or ".mp3"
    if suffix not in ALLOWED_AUDIO_EXTENSIONS:
        raise ValueError(
            f"Desteklenmeyen dosya formatı: {suffix}. "
            f"İzin verilenler: {', '.join(sorted(ALLOWED_AUDIO_EXTENSIONS))}"
        )

    content = await audio.read()
    if not content:
        raise ValueError("Yüklenen ses dosyası boş.")

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = tmp.name
            tmp.write(content)

        client = get_openai_client()
        with open(tmp_path, "rb") as audio_file:
            transcription = client.audio.transcriptions.create(
                model=WHISPER_MODEL,
                file=audio_file,
            )

        return transcription.text.strip()
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/transcribe", response_class=JSONResponse)
async def transcribe(audio: UploadFile = File(...)):
    try:
        transcript = await transcribe_audio_file(audio)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse(
            {"error": f"Whisper API transkripsiyon hatası: {exc}"},
            status_code=500,
        )

    if not transcript:
        return JSONResponse({"error": "Transkripsiyon sonucu boş döndü."}, status_code=500)

    return {"transcript": transcript}


@app.post("/process", response_class=JSONResponse)
async def process(transcript: str = Form(...)):
    transcript = transcript.strip()
    if not transcript:
        return JSONResponse({"error": "Metin boş olamaz."}, status_code=400)
    if len(transcript) < 20:
        return JSONResponse({"error": "Lütfen daha uzun bir toplantı metni girin."}, status_code=400)

    try:
        result = analyze_transcript_with_ai(transcript)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except json.JSONDecodeError:
        return JSONResponse(
            {"error": "OpenAI yanıtı geçerli JSON formatında değil."},
            status_code=500,
        )
    except Exception as exc:
        return JSONResponse(
            {"error": f"OpenAI analiz hatası: {exc}"},
            status_code=500,
        )

    return result


# Run with:  uvicorn app:app --reload
