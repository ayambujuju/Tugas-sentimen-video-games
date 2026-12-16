import logging
import os
import threading
import time

log = logging.getLogger("uvicorn.error")

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT = os.environ.get("MLFLOW_EXPERIMENT", "sentimen-api-predict")

_lock = threading.Lock()
_client = None
_exp_id = None


def _init():
    global _client, _exp_id
    if _exp_id is not None:
        return
    with _lock:
        if _exp_id is not None:
            return
        from mlflow.tracking import MlflowClient
        c = MlflowClient(tracking_uri=TRACKING_URI)
        exp = c.get_experiment_by_name(EXPERIMENT)
        exp_id = exp.experiment_id if exp else c.create_experiment(EXPERIMENT)
        _client = c
        _exp_id = exp_id


def log_prediction(title, text, hasil, latency_ms):
    """Catat 1 request /predict sebagai 1 run MLflow: input, output, skor, latensi.
    Dijalankan di background; kalau MLflow bermasalah, API tetap jalan."""
    try:
        _init()
        from mlflow.entities import Metric, Param, RunTag
        now = int(time.time() * 1000)
        run = _client.create_run(
            _exp_id, run_name=f"predict_{hasil['label']}_{time.strftime('%H%M%S')}")
        rid = run.info.run_id
        try:
            _client.log_batch(
                rid,
                params=[Param("title", (title or "-")[:500]), Param("text", text[:500])],
                metrics=[Metric("score", hasil["score"], now, 0),
                         Metric("threshold", hasil["threshold"], now, 0),
                         Metric("latency_ms", latency_ms, now, 0)],
                tags=[RunTag("label", hasil["label"]),
                      RunTag("model_name", hasil["model_name"]),
                      RunTag("model_version", hasil["model_version"]),
                      RunTag("status", hasil["status"]),
                      RunTag("endpoint", "/predict")],
            )
            try:
                _client.log_dict(rid, {"request": {"title": title, "text": text},
                                       "response": hasil}, "predict_io.json")
            except Exception as e:
                log.warning("MLflow: artifact predict_io.json gagal: %s", e)
        finally:
            _client.set_terminated(rid)
    except Exception as e:
        log.warning("MLflow logging gagal: %s", e)
