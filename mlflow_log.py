import json
import mlflow

# Catat data model sentimen (v1 dan v2) ke MLflow tracking server
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("sentimen-video-games")

info = json.load(open("models/model_info.json"))

for version, d in info["models"].items():
    with mlflow.start_run(run_name=f"model_{version}"):
        mlflow.log_param("model_name", "sentiment-tfidf-logreg")
        mlflow.log_param("version", version)
        mlflow.log_param("model_file", d["file"])
        mlflow.log_param("active", version == info["active_version"])
        mlflow.log_metric("macro_f1", d["macro_f1"])
        mlflow.set_tag("task", "sentimen ulasan video games")
        try:
            mlflow.log_artifact("models/model_info.json")
        except Exception as e:
            print("artifact dilewati:", e)

print("selesai")
