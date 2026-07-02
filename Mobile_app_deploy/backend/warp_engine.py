"""
warp_engine.py

4-Corner Perspective Flattening (Homography).

NOTE — DEPRECATED IN PRODUCTION:
    Replaced by the strict overhead capture protocol.  The perspective warp
    introduces non-uniform interpolation stretch that distorts peripheral SMD
    components — exactly the targets YOLOv8 and MobileNetV3 depend on most.
"""
from __future__ import annotations

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List


def _order_corners(pts: np.ndarray) -> np.ndarray:
    """Sort 4 points into TL → TR → BR → BL (clockwise from top-left)."""
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    rect = np.zeros((4, 2), dtype=np.float32)
    rect[0] = pts[np.argmin(s)]   # TL
    rect[2] = pts[np.argmax(s)]   # BR
    rect[1] = pts[np.argmin(d)]   # TR
    rect[3] = pts[np.argmax(d)]   # BL
    return rect


def _homography(src: np.ndarray, target_size: int) -> np.ndarray:
    dst = np.float32([
        [0,               0              ],
        [target_size - 1, 0              ],
        [target_size - 1, target_size - 1],
        [0,               target_size - 1],
    ])
    return cv2.getPerspectiveTransform(src, dst)


def detect_board_corners(image_path: str) -> List[Dict[str, float]]:
    """
    Auto-detect the 4 corners of a PCB board via blue-channel contour analysis.

    Returns:
        List of 4 dicts {"x": ..., "y": ...} with relative (0–1) coords,
        ordered TL → TR → BR → BL.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")

    h, w = img.shape[:2]
    hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([95, 50, 40]), np.array([135, 255, 255]))

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,  kernel, iterations=4)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise RuntimeError("No blue PCB region detected — cannot auto-detect board corners.")

    board = max(contours, key=cv2.contourArea)
    peri  = cv2.arcLength(board, True)

    approx = None
    for eps in np.linspace(0.01, 0.10, 30):
        candidate = cv2.approxPolyDP(board, eps * peri, True)
        if len(candidate) == 4:
            approx = candidate
            break

    if approx is None:
        rect   = cv2.minAreaRect(board)
        approx = cv2.boxPoints(rect).reshape(-1, 1, 2).astype(np.int32)

    pts     = approx.reshape(4, 2).astype(np.float32)
    ordered = _order_corners(pts)
    return [{"x": float(p[0] / w), "y": float(p[1] / h)} for p in ordered]


def flatten_dynamic(
    image_path: str,
    relative_corners: List[Dict[str, float]],
    target_size: int = 1000,
) -> str:
    """
    Flatten the PCB image in-place using 4 operator-tapped corner points.

    Args:
        image_path:       Path to source image — will be overwritten.
        relative_corners: List of 4 dicts {"x": 0–1, "y": 0–1} in any order.
        target_size:      Side length (px) of the output square.

    Returns:
        image_path (unchanged)
    """
    print(f"[*] Processing dynamic warp for: {image_path}")
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")

    h, w = img.shape[:2]
    src  = _order_corners(
        np.float32([[c["x"] * w, c["y"] * h] for c in relative_corners])
    )
    M      = _homography(src, target_size)
    warped = cv2.warpPerspective(img, M, (target_size, target_size),
                                  flags=cv2.INTER_LINEAR)
    cv2.imwrite(image_path, warped)
    print(f"[+] Flattened and overwritten: {image_path}")
    return image_path


def flatten_to_file(
    image_path: str,
    relative_corners: List[Dict[str, float]],
    output_path: str,
    target_size: int = 1000,
) -> np.ndarray:
    """
    Non-destructive variant — returns the warped image array and saves to output_path.
    The source file is left untouched.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")

    h, w = img.shape[:2]
    src  = _order_corners(
        np.float32([[c["x"] * w, c["y"] * h] for c in relative_corners])
    )
    M      = _homography(src, target_size)
    warped = cv2.warpPerspective(img, M, (target_size, target_size),
                                  flags=cv2.INTER_LINEAR)
    cv2.imwrite(output_path, warped)
    print(f"[+] Warped output saved: {output_path}")
    return warped
