from __future__ import annotations

from flask import Flask, jsonify, request

from predict_fun import predict

app = Flask(__name__)


@app.route("/health", methods=["GET"])
def health() -> tuple:
    return jsonify({"status": "ok"})


@app.route("/labels", methods=["GET"])
def labels() -> tuple:
    result = predict({"text": "METHOD=[GET] URL=[/] UA=[] REFER=[] BODY=[]"})
    if "error" in result:
        return jsonify(result), 500
    return jsonify(
        {
            "label_config": result["label_config"],
            "metrics_summary": result["metrics_summary"],
            "default_model_type": result["model_type"],
        }
    )


@app.route("/predict", methods=["POST"])
def predict_api() -> tuple:
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "请提供合法的 JSON 请求体"}), 400
    result = predict(data)
    if "error" in result:
        return jsonify(result), 400
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
