# AI Meeting Copilot — Prototip

Python + FastAPI tabanlı toplantı özetleyici.

## Kurulum

```bash
# 1. Bağımlılıkları kur
pip install -r requirements.txt

# 2. Uygulamayı başlat
uvicorn app:app --reload

# 3. Tarayıcıda aç
# http://127.0.0.1:8000
```

## Dosya Yapısı

```
ai_meeting_copilot/
├── app.py                  # FastAPI backend + mock AI engine
├── requirements.txt
├── templates/
│   └── index.html          # Ana arayüz (Jinja2)
└── static/
    └── css/
        └── style.css       # Dark tema stilleri
```

## Gerçek LLM'e Geçiş

`app.py` içindeki `mock_process()` fonksiyonunu aşağıdaki gibi değiştir:

### OpenAI (GPT-4)
```python
# pip install openai
import openai, os

def mock_process(transcript: str) -> dict:
    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    prompt = f"""Aşağıdaki toplantı transkriptini analiz et.
JSON formatında döndür: {{"summary": "...", "action_items": ["...", "..."]}}

Transkript:
{transcript}"""
    res = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    import json
    return json.loads(res.choices[0].message.content)
```

### Anthropic (Claude)
```python
# pip install anthropic
import anthropic, os, json

def mock_process(transcript: str) -> dict:
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    msg = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=1024,
        messages=[{"role": "user", "content": f"""Toplantı transkriptini analiz et.
Sadece JSON döndür: {{"summary": "...", "action_items": ["...", ...]}}

{transcript}"""}],
    )
    return json.loads(msg.content[0].text)
```

## API Endpoint'leri

| Method | Path       | Açıklama                              |
|--------|------------|---------------------------------------|
| GET    | `/`        | Ana sayfa (HTML)                      |
| POST   | `/process` | Transkript işle → JSON sonuç döndür   |

### POST /process — Örnek

**İstek:**
```
Content-Type: multipart/form-data
transcript=<metin>
```

**Yanıt:**
```json
{
  "summary": "Toplantı özeti buraya...",
  "action_items": [
    "Ahmet ödeme modülünü Cuma gününe kadar düzeltecek.",
    "Elif tasarım güncellemelerini bugün gönderecek."
  ]
}
```
