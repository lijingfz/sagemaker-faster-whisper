import base64
import json
import os
import threading
from flask import Flask, Response, request

from inference import ModelService, BadRequest

app = Flask(__name__)

_service = ModelService()
_ready = False
_ready_lock = threading.Lock()

def _load_in_background():
    global _ready
    try:
        _service.load()  # download + init model
        with _ready_lock:
            _ready = True
    except Exception as e:
        # 保留异常，/ping 会持续返回 503，便于你在 CloudWatch Logs 排障
        app.logger.exception("Model failed to load: %s", e)

# 启动即加载（推荐：让 endpoint creation 阶段完成下载/初始化）
threading.Thread(target=_load_in_background, daemon=True).start()


@app.route("/ping", methods=["GET", "POST"])
def ping():
    with _ready_lock:
        if _ready:
            return Response(response="OK", status=200, mimetype="text/plain")
    return Response(response="LOADING", status=503, mimetype="text/plain")


@app.route("/invocations", methods=["POST"])
def invocations():
    with _ready_lock:
        if not _ready:
            return Response(
                response=json.dumps({"error": "model_not_ready"}),
                status=503,
                mimetype="application/json",
            )

    # 支持两种输入：
    # 1) JSON：{"s3_uri":"s3://bucket/key.mp3", ...}
    # 2) 直接音频 bytes（不推荐大文件；realtime 有 25MB payload 限制）
    try:
        content_type = request.content_type or ""
        if "application/json" in content_type:
            payload = request.get_json(force=True)
        else:
            # bytes -> base64
            raw = request.get_data()
            payload = {"audio_b64": base64.b64encode(raw).decode("utf-8")}

        result = _service.transcribe(payload)
        return Response(response=json.dumps(result, ensure_ascii=False),
                        status=200, mimetype="application/json")

    except BadRequest as e:
        return Response(response=json.dumps({"error": str(e)}),
                        status=400, mimetype="application/json")
    except Exception as e:
        app.logger.exception("Invocation failed: %s", e)
        return Response(response=json.dumps({"error": "internal_error"}),
                        status=500, mimetype="application/json")

