import hashlib, json, os, time
from pathlib import Path

import joblib
from fastapi import Depends, FastAPI, HTTPException, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel

BASE = Path(__file__).parent
INFO = json.loads((BASE / "models" / "model_info.json").read_text())
VERSION = INFO["active_version"]
MODEL_FILE = BASE / INFO["models"][VERSION]["file"]
model = joblib.load(MODEL_FILE)

MODEL_NAME = "sentiment-tfidf-logreg"
# id unik model = 12 karakter pertama hash file model (mirip format contoh dosen)
MODEL_ID = hashlib.sha256(MODEL_FILE.read_bytes()).hexdigest()[:12]
THRESHOLD = 0.0  # batas skor: skor >= threshold -> positive
LOG_FILE = BASE / "predictions.log"

# static security key, dikirim lewat header x-api-key
API_KEY = os.environ.get("API_KEY", "ganti-key-ini-123")
api_key_header = APIKeyHeader(name="x-api-key", auto_error=False)

def verify_key(key: str = Security(api_key_header)):
    if key != API_KEY:
        raise HTTPException(status_code=401, detail="x-api-key salah atau tidak ada")

app = FastAPI(title="Sentimen Ulasan Video Games (Kasus B)")

class Review(BaseModel):
    title: str = ""   # opsional
    text: str         # wajib

@app.get("/")
def root():
    return {"pesan": "API sentimen ulasan Video Games aktif", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/model-info", dependencies=[Depends(verify_key)])
def model_info():
    return {**INFO, "model_name": MODEL_NAME, "model_version": MODEL_ID}

# GET /predict: biar kalau dibuka lewat browser tidak muncul 405
@app.get("/predict")
def predict_info():
    return {
        "pesan": "Endpoint /predict aktif. Gunakan method POST dengan header x-api-key dan body JSON.",
        "contoh_body": {"title": "", "text": "great game, love it"},
        "status": "ok",
    }

@app.post("/predict", dependencies=[Depends(verify_key)])
def predict(review: Review):
    # format input HARUS sama dengan saat training: "judul teks"
    teks = f"{review.title} {review.text}".strip()
    score = float(model.decision_function([teks])[0])
    hasil = {
        "model_name": MODEL_NAME,
        "model_version": MODEL_ID,
        "label": "positive" if score >= THRESHOLD else "negative",
        "score": score,
        "threshold": THRESHOLD,
        "status": "ok",
    }
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps({"waktu": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "input": teks[:500], **hasil}) + "\n")
    return hasil
