import base64
import os
import tempfile
import threading
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import boto3
from huggingface_hub import snapshot_download
from faster_whisper import WhisperModel


class BadRequest(Exception):
    pass


def _parse_s3_uri(s3_uri: str) -> Tuple[str, str]:
    if not s3_uri.startswith("s3://"):
        raise BadRequest("s3_uri must start with s3://")
    parts = s3_uri[5:].split("/", 1)
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise BadRequest("invalid s3_uri")
    return parts[0], parts[1]


@dataclass
class ModelConfig:
    model_id: str
    device: str
    compute_type: str
    hf_home: str
    model_cache_dir: str
    max_concurrent: int
    return_segments: bool
    default_vad_filter: bool


class ModelService:
    def __init__(self):
        self.cfg = ModelConfig(
            model_id=os.getenv("MODEL_ID", "Systran/faster-whisper-large-v3"),
            device=os.getenv("DEVICE", "cuda"),
            compute_type=os.getenv("COMPUTE_TYPE", "float16"),
            hf_home=os.getenv("HF_HOME", "/opt/ml/model/hf_cache"),
            model_cache_dir=os.getenv("MODEL_CACHE_DIR", "/opt/ml/model/model_cache"),
            max_concurrent=int(os.getenv("MAX_CONCURRENT", "1")),
            return_segments=os.getenv("RETURN_SEGMENTS", "true").lower() == "true",
            default_vad_filter=os.getenv("DEFAULT_VAD_FILTER", "true").lower() == "true",
        )
        self._model: Optional[WhisperModel] = None
        self._sem = threading.Semaphore(self.cfg.max_concurrent)

    def load(self) -> None:
        os.makedirs(self.cfg.hf_home, exist_ok=True)
        os.makedirs(self.cfg.model_cache_dir, exist_ok=True)

        # 检查预下载的模型路径
        prebuilt_model_dir = os.path.join(self.cfg.model_cache_dir, self.cfg.model_id.replace("/", "__"))
        
        if os.path.exists(prebuilt_model_dir) and os.listdir(prebuilt_model_dir):
            # 使用预下载的模型
            local_dir = prebuilt_model_dir
        else:
            # 运行时下载模型（fallback）
            local_dir = snapshot_download(
                repo_id=self.cfg.model_id,
                cache_dir=self.cfg.hf_home,
                local_dir=prebuilt_model_dir,
            )

        # 2) 初始化 faster-whisper
        #    注意：Systran/faster-whisper-large-v3 是 CTranslate2 格式模型，直接给目录即可
        self._model = WhisperModel(
            local_dir,
            device=self.cfg.device,
            compute_type=self.cfg.compute_type,
        )

        # 可选：做一次轻量 warmup（避免首请求抖动）
        # self._model.transcribe("path/to/short.wav", beam_size=1)

    def _ensure_model(self) -> WhisperModel:
        if self._model is None:
            raise RuntimeError("model is not loaded")
        return self._model

    def _download_s3_to_tmp(self, s3_uri: str) -> str:
        bucket, key = _parse_s3_uri(s3_uri)
        s3 = boto3.client("s3")
        fd, path = tempfile.mkstemp(prefix="audio_", suffix=os.path.splitext(key)[-1] or ".bin")
        os.close(fd)
        s3.download_file(bucket, key, path)
        return path

    def _b64_to_tmp(self, b64: str, suffix: str = ".bin") -> str:
        raw = base64.b64decode(b64)
        fd, path = tempfile.mkstemp(prefix="audio_", suffix=suffix)
        os.close(fd)
        with open(path, "wb") as f:
            f.write(raw)
        return path

    def transcribe(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        JSON 入参建议：
        {
          "s3_uri": "s3://bucket/path/audio.mp3",
          "task": "transcribe" | "translate",
          "language": "zh" | "en" | null,
          "beam_size": 5,
          "vad_filter": true,
          "return_segments": true
        }
        或者：
        { "audio_b64": "<base64>", "audio_suffix": ".mp3", ... }
        """
        model = self._ensure_model()

        s3_uri = payload.get("s3_uri")
        audio_b64 = payload.get("audio_b64")

        if not s3_uri and not audio_b64:
            raise BadRequest("either s3_uri or audio_b64 is required")

        task = payload.get("task", "transcribe")
        language = payload.get("language")
        beam_size = int(payload.get("beam_size", 5))
        vad_filter = bool(payload.get("vad_filter", self.cfg.default_vad_filter))
        return_segments = bool(payload.get("return_segments", self.cfg.return_segments))
        audio_suffix = payload.get("audio_suffix", ".bin")

        # 控制并发（GPU 大模型建议先从 1 开始）
        with self._sem:
            tmp_path = None
            try:
                if s3_uri:
                    tmp_path = self._download_s3_to_tmp(s3_uri)
                else:
                    tmp_path = self._b64_to_tmp(audio_b64, suffix=audio_suffix)

                segments, info = model.transcribe(
                    tmp_path,
                    task=task,
                    language=language,
                    beam_size=beam_size,
                    vad_filter=vad_filter,
                )

                text_parts = []
                seg_list = []
                for seg in segments:
                    text_parts.append(seg.text)
                    if return_segments:
                        seg_list.append({
                            "start": float(seg.start),
                            "end": float(seg.end),
                            "text": seg.text
                        })

                out = {
                    "text": "".join(text_parts).strip(),
                    "detected_language": getattr(info, "language", None),
                    "duration": getattr(info, "duration", None),
                }
                if return_segments:
                    out["segments"] = seg_list
                return out

            finally:
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except Exception:
                        pass

