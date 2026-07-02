from __future__ import annotations

import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
RUNTIME_DIR = BASE_DIR / "runtime"
UPLOADS_DIR = RUNTIME_DIR / "uploads"
ARTIFACTS_DIR = RUNTIME_DIR / "artifacts"
TRIAGE_CROPS_DIR = RUNTIME_DIR / "triage_crops"
ASSETS_DIR = RUNTIME_DIR / "assets"

# ── YOLO detector weights — all four variants always defined ──────────────────
# PipelineRegistry loads each variant lazily on the first request for that variant.
# The user picks the variant per-scan via the mobile app model selector.
# Override any path via the corresponding env variable (useful in Docker).
#
# fp32       — FP32 PyTorch (.pt file).  No size constraint.  Default.
# int8       — INT8 ONNX    (.onnx file). Requires onnxruntime. Verify dets first.
# openvino_fp16 — OpenVINO FP16 (DIRECTORY). Requires openvino>=2024. imgsz=640 locked.
# openvino_int8 — OpenVINO INT8 (DIRECTORY). Same constraints as openvino_fp16.

WEIGHTS_YOLO_FP32_PATH    = Path(os.getenv(
    "WEIGHTS_YOLO_FP32_PATH",
    str(ASSETS_DIR / "weights" / "YOLOv8s_HighRes_SAHI_best.pt")))

# WEIGHTS_YOLO_INT8_PATH    = Path(os.getenv(
#     "WEIGHTS_YOLO_INT8_PATH",
#     str(ASSETS_DIR / "weights" / "high_res_p2_int8.onnx")))

WEIGHTS_YOLO_OV_FP16_PATH = Path(os.getenv(
    "WEIGHTS_YOLO_OV_FP16_PATH",
    str(ASSETS_DIR / "weights" / "high_res_openvino_fp16")))

WEIGHTS_YOLO_OV_INT8_PATH = Path(os.getenv(
    "WEIGHTS_YOLO_OV_INT8_PATH",
    str(ASSETS_DIR / "weights" / "high_res_openvino_int8")))
# ─────────────────────────────────────────────────────────────────────────────
WEIGHTS_MOBILENET_PATH = Path(
    os.getenv("WEIGHTS_MOBILENET_PATH", str(ASSETS_DIR / "weights" / "mobilenet_best.pt"))
)
FAISS_INDEX_PATH = Path(os.getenv("FAISS_INDEX_PATH", str(ASSETS_DIR / "database" / "golden_anchors.index")))
FAISS_LABELS_PATH = Path(os.getenv("FAISS_LABELS_PATH", str(ASSETS_DIR / "database" / "anchor_labels.npy")))

REDIS_URL = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")
RESULT_BACKEND_URL = os.getenv("RESULT_BACKEND_URL", "redis://127.0.0.1:6379/1")
API_BASE_URL = os.getenv("API_BASE_URL", "http://192.168.0.101:8000")


def ensure_runtime_dirs() -> None:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    TRIAGE_CROPS_DIR.mkdir(parents=True, exist_ok=True)
