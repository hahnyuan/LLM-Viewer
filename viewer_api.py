"""Offline API for the browser and the compatibility graph endpoint."""
import argparse
import json
from functools import lru_cache

from flask import Flask, Response, request
from werkzeug.exceptions import BadRequest

from backend_app import get_avaliable, get_graph, unavailable_config
from devices import DEVICES
from inference import analyze, catalog

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 65536
app.add_url_rule("/get_avaliable", view_func=get_avaliable)
app.add_url_rule("/get_graph", view_func=get_graph, methods=["POST"])
app.register_error_handler(OSError, unavailable_config)


@app.after_request
def compatibility_origin(response):
    if request.path in ("/get_graph", "/get_avaliable"):
        response.headers["Access-Control-Allow-Origin"] = "https://llm-viewer.com"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


@app.before_request
def validate_legacy():
    if request.path == "/get_graph" and request.method == "POST":
        config = request.get_json()
        if not isinstance(config, dict) or not isinstance(config.get("inference_config"), dict):
            raise ValueError("Missing legacy inference settings")
        required = {"seq_length", "gen_length", "batch_size", "use_flashattention",
                    "w_quant", "a_quant", "kv_quant", "tp_size", "stage"}
        if not required.issubset(config["inference_config"]) or not {"model_id", "hardware"} <= config.keys():
            raise ValueError("Incomplete graph request")
        cfg = config["inference_config"]
        for key, limit in (("seq_length", 10_000_000), ("gen_length", 4096),
                           ("batch_size", 65536), ("tp_size", 1024)):
            value = cfg[key]
            if not str(value).isascii() or not str(value).isdecimal() or not 1 <= int(value) <= limit:
                raise ValueError(f"Expected {key} between 1 and {limit}")
        for key in ("w_quant", "a_quant", "kv_quant"):
            if cfg[key] not in ("FP16", "INT8", "INT4", "16-bit", "8-bit", "4-bit", "2-bit", "1-bit"):
                raise ValueError(f"Unsupported precision for {key}")
        if type(cfg["use_flashattention"]) is not bool or cfg["stage"] not in ("prefill", "decode", "chat"):
            raise ValueError("Check the inference stage and FlashAttention flag")
        if type(cfg.get("link_gbps", 0)) not in (int, float, str):
            raise ValueError("Link bandwidth must be numeric")



@lru_cache(maxsize=32)
def _report(key):
    return json.dumps(analyze(json.loads(key)), separators=(",", ":"), allow_nan=False)


def respond(payload):
    return Response(payload, mimetype="application/json")


@app.errorhandler(BadRequest)
@app.errorhandler(ValueError)
def invalid(error):
    return {"error": str(error)}, 400


@app.get("/")
@app.get("/healthz")
def health():
    return {"version": "0.6.2", "status": "ok"}


@app.get("/readyz")
def ready():
    return {"models": len(catalog()["models"]), "devices": len(DEVICES)}


@app.get("/api/catalog")
@app.get("/catalog")
def presets():
    return catalog()


@app.post("/api/analyze")
@app.post("/analyze")
def estimate():
    body = request.get_json()
    if not isinstance(body, dict):
        raise ValueError("Expected a JSON object")
    return respond(_report(json.dumps(body, sort_keys=True, allow_nan=False)))


@app.post("/api/sweep")
@app.post("/sweep")
def sweep():
    """Evaluate one comparison table in one round trip."""
    configs = request.get_json()
    if not isinstance(configs, list) or not 1 <= len(configs) <= 16:
        raise ValueError("A comparison requires 1 to 16 configurations")
    reports = []
    for index, config in enumerate(configs, 1):
        if not isinstance(config, dict):
            raise ValueError(f"Run {index}: expected a JSON object")
        try:
            reports.append(_report(json.dumps(config, sort_keys=True, allow_nan=False)))
        except ValueError as error:
            raise ValueError(f"Run {index}: {error}") from error
    return respond("[" + ",".join(reports) + "]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default=5050, type=int)
    app.run(host="127.0.0.1", port=parser.parse_args().port)
