from __future__ import annotations
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import faiss
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

from config import (
    API_BASE_URL, ARTIFACTS_DIR, FAISS_INDEX_PATH, FAISS_LABELS_PATH,
    TRIAGE_CROPS_DIR, WEIGHTS_MOBILENET_PATH,
    WEIGHTS_YOLO_FP32_PATH, WEIGHTS_YOLO_INT8_PATH,
    WEIGHTS_YOLO_OV_FP16_PATH, WEIGHTS_YOLO_OV_INT8_PATH,
)
from models import ComponentRecord, InventoryReport, TriageItem

_MODEL_LOCK = threading.Lock()
_FAISS_LOCK = threading.Lock()

# Maps the variant key (sent by the mobile app) to its weight path.
# OpenVINO variants point to a DIRECTORY; .pt and .onnx point to a file.
YOLO_VARIANTS: Dict[str, Path] = {
    "fp32":          WEIGHTS_YOLO_FP32_PATH,
    #"int8":          WEIGHTS_YOLO_INT8_PATH,
    "openvino_fp16": WEIGHTS_YOLO_OV_FP16_PATH,
    "openvino_int8": WEIGHTS_YOLO_OV_INT8_PATH,
}
VALID_VARIANTS = set(YOLO_VARIANTS)


class PCBFeatureExtractor(nn.Module):
    def __init__(self, embedding_size: int = 256) -> None:
        super().__init__()
        mobilenet = models.mobilenet_v3_small(weights=None)
        self.backbone = mobilenet.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.projection_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(576, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Linear(512, embedding_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        x = self.pool(x)
        return nn.functional.normalize(self.projection_head(x), p=2, dim=1)


# ── Shared (variant-independent) models ──────────────────────────────────────
@dataclass
class _SharedModels:
    device: torch.device
    embedder: PCBFeatureExtractor
    faiss_index: faiss.Index
    anchor_labels: np.ndarray
    preprocess: transforms.Compose


# ── Full runtime bundle exposed to pipeline functions ─────────────────────────
@dataclass
class RuntimeModels:
    device: torch.device
    detector: AutoDetectionModel
    shared: _SharedModels           # single reference so FAISS updates stay live

    # Convenience proxies — always read from shared so resolve_anomaly changes
    # are visible to any concurrently-running scan without a reload.
    @property
    def embedder(self) -> PCBFeatureExtractor:
        return self.shared.embedder

    @property
    def faiss_index(self) -> faiss.Index:
        return self.shared.faiss_index

    @property
    def anchor_labels(self) -> np.ndarray:
        return self.shared.anchor_labels

    @property
    def preprocess(self) -> transforms.Compose:
        return self.shared.preprocess


class PipelineRegistry:
    """
    Lazy, per-variant model cache.

    Shared parts (MobileNetV3 + FAISS index) are loaded once.
    Each YOLO variant (fp32 / int8 / openvino_fp16 / openvino_int8) is loaded
    on the first request for that variant and then kept in RAM.
    """
    _shared: _SharedModels | None = None
    _detectors: Dict[str, AutoDetectionModel] = {}

    # ── shared models (MobileNet + FAISS) ────────────────────────────────────
    @classmethod
    def _load_shared(cls) -> _SharedModels:
        if cls._shared is not None:
            return cls._shared

        with _MODEL_LOCK:
            if cls._shared is not None:
                return cls._shared

            print("[*] Loading shared AI models (MobileNetV3 + FAISS) ...")
            device = torch.device("cpu")

            embedder = PCBFeatureExtractor(embedding_size=256)
            checkpoint = torch.load(WEIGHTS_MOBILENET_PATH, map_location=device)
            state_dict = checkpoint.get("model_state_dict", checkpoint)
            embedder.load_state_dict(state_dict)
            embedder.to(device).eval()

            faiss_index   = faiss.read_index(str(FAISS_INDEX_PATH))
            anchor_labels = np.load(str(FAISS_LABELS_PATH), allow_pickle=True)

            preprocess = transforms.Compose([
                transforms.Resize((128, 128)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225]),
            ])

            cls._shared = _SharedModels(
                device=device, embedder=embedder,
                faiss_index=faiss_index, anchor_labels=anchor_labels,
                preprocess=preprocess,
            )
            print("[+] Shared models ready.")
        return cls._shared

    # ── per-variant YOLO detector ─────────────────────────────────────────────
    @classmethod
    def get(cls, variant: str = "fp32") -> RuntimeModels:
        if variant not in VALID_VARIANTS:
            raise ValueError(
                f"Unknown YOLO variant '{variant}'. Valid options: {sorted(VALID_VARIANTS)}"
            )

        shared = cls._load_shared()

        if variant not in cls._detectors:
            with _MODEL_LOCK:
                if variant not in cls._detectors:
                    path = YOLO_VARIANTS[variant]
                    print(f"[*] Loading YOLO detector [{variant}] from: {path}")
                    cls._detectors[variant] = AutoDetectionModel.from_pretrained(
                        model_type="yolov8",
                        model_path=str(path),
                        confidence_threshold=0.15,
                        device="cpu",
                    )
                    print(f"[+] YOLO [{variant}] armed.")
                else:
                    print(f"[+] YOLO [{variant}] unavailable.")

        return RuntimeModels(
            device=shared.device,
            detector=cls._detectors[variant],
            shared=shared,
        )


def _normalize_label(raw_label: object) -> str:
    return str(raw_label).replace("_golden", "")


def run_scan_pipeline(
    task_id: str,
    image_path: str,
    progress_cb,
    yolo_variant: str = "fp32",
) -> Tuple[InventoryReport, List[TriageItem], str]:

    runtime = PipelineRegistry.get(yolo_variant)
    progress_cb(f"Stage 1: SAHI Slicing [{yolo_variant.upper()}]...", 15)

    thresholds: Dict[str, float] = {
        "capacitor": 0.40, "resistor": 0.40, "ic": 0.40,
        "diode": 0.40, "led": 0.40, "inductor": 0.40, "connector": 0.40,
    }

    slicing = get_sliced_prediction(
        image_path,
        detection_model=runtime.detector,
        slice_height=640,
        slice_width=640,
        overlap_height_ratio=0.2,
        overlap_width_ratio=0.2,
    )

    image = cv2.imread(image_path)
    rgb   = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    report = InventoryReport(
        verified_counts={
            "capacitor": 0, "resistor": 0, "ic": 0,
            "diode": 0, "led": 0, "inductor": 0, "connector": 0,
        },
        verified_components=[],
        anomaly_queue=[],
    )

    tensor_batch: List[torch.Tensor] = []
    metadata: List[Dict[str, object]] = []

    progress_cb("Stage 2: Tensor Extraction...", 35)
    for prediction in slicing.object_prediction_list:
        x1, y1, x2, y2 = map(int, prediction.bbox.to_xyxy())
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(rgb.shape[1], x2), min(rgb.shape[0], y2)
        crop = rgb[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        tensor_batch.append(runtime.preprocess(Image.fromarray(crop)))
        metadata.append({
            "bbox": [x1, y1, x2, y2],
            "yolo_guess": prediction.category.name or "unknown",
            "crop": crop,
        })

    if not tensor_batch:
        return report, [], f"{API_BASE_URL}/uploads/{Path(image_path).name}"

    progress_cb("Stage 3: MobileNet Fingerprinting...", 55)
    with torch.no_grad():
        batch_tensor = torch.stack(tensor_batch).to(runtime.device)
        embeddings   = runtime.embedder(batch_tensor).cpu().numpy().astype(np.float32)

    progress_cb("Stage 4: FAISS Verification...", 70)
    distances, indices = runtime.faiss_index.search(embeddings, k=1)

    triage_items: List[TriageItem] = []

    progress_cb("Stage 5: Routing Data...", 85)
    for i, item in enumerate(metadata):
        distance    = float(distances[i][0])
        nearest_idx = int(indices[i][0])
        matched_class = (
            _normalize_label(runtime.anchor_labels[nearest_idx])
            if 0 <= nearest_idx < len(runtime.anchor_labels)
            else "unknown"
        )
        threshold = thresholds.get(matched_class, 0.40)
        bbox = item["bbox"]

        if distance <= threshold:
            record = ComponentRecord(
                bbox=bbox,
                yolo_prelim_guess=str(item["yolo_guess"]),
                matched_anchor_class=matched_class,
                faiss_distance=distance,
                status="VERIFIED",
            )
            report.verified_components.append(record)
            report.verified_counts[matched_class] = (
                report.verified_counts.get(matched_class, 0) + 1
            )
        else:
            record = ComponentRecord(
                bbox=bbox,
                yolo_prelim_guess=str(item["yolo_guess"]),
                matched_anchor_class=matched_class,
                faiss_distance=distance,
                status="ANOMALY",
                reason=f"L2 {distance:.4f} > {threshold:.4f}",
            )
            report.anomaly_queue.append(record)
            crop_file = TRIAGE_CROPS_DIR / f"{task_id}_{len(report.anomaly_queue) - 1}.jpg"
            cv2.imwrite(str(crop_file), cv2.cvtColor(item["crop"], cv2.COLOR_RGB2BGR))
            triage_items.append(TriageItem(
                anomaly_index=len(report.anomaly_queue) - 1,
                crop_url=f"{API_BASE_URL}/triage-crops/{crop_file.name}",
                record=record,
            ))

    return report, triage_items, f"{API_BASE_URL}/uploads/{Path(image_path).name}"


def resolve_anomaly(
    task_id: str,
    anomaly_index: int,
    decision: str,
    approved_class: str | None,
) -> str:
    """Update FAISS index in RAM and on disk (human-in-the-loop approval)."""
    if decision == "REJECT":
        return "Anomaly marked as damaged and excluded from golden anchors."

    artifact_path = ARTIFACTS_DIR / f"{task_id}.json"
    if not artifact_path.exists():
        raise FileNotFoundError("Task artifact not found. Unable to resolve anomaly.")

    payload    = json.loads(artifact_path.read_text(encoding="utf-8"))
    embeddings = payload.get("anomaly_embeddings", [])
    labels     = payload.get("anomaly_labels", [])

    if anomaly_index >= len(embeddings):
        raise IndexError("Anomaly index out of range for this task.")

    # Always write to the shared FAISS/labels so every future variant benefits.
    shared = PipelineRegistry._load_shared()
    selected_embedding = np.asarray([embeddings[anomaly_index]], dtype=np.float32)
    label = approved_class or labels[anomaly_index] or "unknown"

    with _FAISS_LOCK:
        shared.faiss_index.add(selected_embedding)
        shared.anchor_labels = np.concatenate(
            [shared.anchor_labels, np.asarray([f"{label}_golden"], dtype=object)]
        )
        faiss.write_index(shared.faiss_index, str(FAISS_INDEX_PATH))
        np.save(str(FAISS_LABELS_PATH), shared.anchor_labels)

    return f"Anomaly {anomaly_index} approved and embedded into golden anchors as '{label}'."
