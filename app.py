import hashlib, json, os, time
from pathlib import Path

import joblib
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Security
from fastapi.responses import HTMLResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel

from mlflow_logger import log_prediction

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

# GET /predict: halaman web sederhana untuk mencoba model lewat browser
PAGE = """<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tes Sentimen Ulasan Video Games</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 640px; margin: 40px auto; padding: 0 16px; }
  textarea, input { width: 100%; box-sizing: border-box; padding: 10px; font-size: 16px; margin: 6px 0 14px; }
  button { padding: 10px 22px; font-size: 16px; cursor: pointer; }
  #hasil { margin-top: 24px; padding: 16px; border-radius: 8px; display: none; font-size: 18px; }
  .positive { background: #e6f6ea; border: 1px solid #2e9e4f; }
  .negative { background: #fdeaea; border: 1px solid #d33; }
  .error { background: #fff4d6; border: 1px solid #c90; }
  small { color: #666; }
</style>
</head>
<body>
<h2>Tes Sentimen Ulasan Video Games</h2>
<p>Ketik ulasan (bahasa Inggris), lalu klik <b>Prediksi</b>. Contoh: <i>good</i> &rarr; positive, <i>bad</i> &rarr; negative.</p>

<label>Judul (opsional)</label>
<input id="title" placeholder="contoh: Nice game">

<label>Teks ulasan</label>
<textarea id="text" rows="4" placeholder="contoh: great game, love it"></textarea>

<label>API key</label>
<input id="key" value="sentimen-2026-kunci">

<button onclick="prediksi()">Prediksi</button>

<div id="hasil"></div>
<p><small>Dokumentasi API: <a href="/docs">/docs</a></small></p>

<script>
async function prediksi() {
  const box = document.getElementById("hasil");
  const text = document.getElementById("text").value.trim();
  if (!text) { tampil("error", "Teks ulasan tidak boleh kosong."); return; }
  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json", "x-api-key": document.getElementById("key").value },
      body: JSON.stringify({ title: document.getElementById("title").value, text: text })
    });
    const data = await res.json();
    if (!res.ok) { tampil("error", "Error " + res.status + ": " + JSON.stringify(data.detail)); return; }
    tampil(data.label, "Hasil: <b>" + data.label.toUpperCase() + "</b><br><small>score: " + data.score.toFixed(3) + " | threshold: " + data.threshold + " | model: " + data.model_name + " (" + data.model_version + ")</small>");
  } catch (e) {
    tampil("error", "Gagal menghubungi server: " + e);
  }
}
function tampil(kelas, html) {
  const box = document.getElementById("hasil");
  box.className = kelas; box.innerHTML = html; box.style.display = "block";
}
</script>
</body>
</html>"""

@app.get("/predict", response_class=HTMLResponse)
def predict_page():
    return PAGE

@app.post("/predict", dependencies=[Depends(verify_key)])
def predict(review: Review, background: BackgroundTasks):
    # format input HARUS sama dengan saat training: "judul teks"
    teks = f"{review.title} {review.text}".strip()
    t0 = time.perf_counter()
    score = float(model.decision_function([teks])[0])
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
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
    # tracking ke MLflow (request + response), dijalankan setelah response dikirim
    background.add_task(log_prediction, review.title, review.text, hasil, latency_ms)
    return hasil
