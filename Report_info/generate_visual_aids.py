"""
generate_visual_aids.py
Produces three report visual aids for the PCB Recognition and Anomaly Classification system:

  visual_aid_2_mobilenet_crops.png   — 4-class grid of pristine 128×128 component crops
  visual_aid_3_golden_anchor_space.png — t-SNE projection of 256-D embeddings + golden anchors
  chart_3_faiss_distribution.png     — FAISS L2 distance histogram (verified vs anomalous)

Run from the repo root or from Report_info/:
    python Report_info/generate_visual_aids.py
"""
from __future__ import annotations
import random
from pathlib import Path

import faiss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from sklearn.manifold import TSNE

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT           = Path(__file__).resolve().parent.parent
DATASET_DIR    = ROOT / "Dataset_Filtered_Sharp"
WEIGHTS_PATH   = ROOT / "Mobile_app_deploy/backend/runtime/assets/weights/mobilenet_best.pt"
FAISS_IDX_PATH = ROOT / "Mobile_app_deploy/backend/runtime/assets/database/golden_anchors.index"
FAISS_LBL_PATH = ROOT / "Mobile_app_deploy/backend/runtime/assets/database/anchor_labels.npy"
OUT_DIR        = Path(__file__).resolve().parent / "benchmark_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Dark theme ─────────────────────────────────────────────────────────────────
BG     = "#060B12"
PANEL  = "#0F172A"
GRID_C = "#1E293B"
TEXT   = "#E2E8F0"
DIM    = "#64748B"

matplotlib.rcParams.update({
    "figure.facecolor":  BG,
    "axes.facecolor":    PANEL,
    "axes.edgecolor":    GRID_C,
    "text.color":        TEXT,
    "xtick.color":       DIM,
    "ytick.color":       DIM,
    "axes.labelcolor":   TEXT,
    "grid.color":        GRID_C,
    "grid.alpha":        0.35,
    "font.family":       "sans-serif",
    "font.size":         10,
})

# ── Class registry ─────────────────────────────────────────────────────────────
# (folder_name, hex_color, display_label)
GOOD_CLASSES: list[tuple[str, str, str]] = [
    ("good_capacitor", "#38BDF8", "Capacitor"),
    ("good_diode",     "#34D399", "Diode"),
    ("good_ic",        "#A78BFA", "IC / Chip"),
    ("good_inductor",  "#FBBF24", "Inductor"),
    ("connector",      "#6EE7B7", "Connector"),
    ("led",            "#F472B6", "LED"),
    ("resistor",       "#60A5FA", "Resistor"),
    ("transformer",    "#FCD34D", "Transformer"),
]
ANOM_CLASSES: list[tuple[str, str, str]] = [
    ("Dirty_ic",             "#F87171", "Dirty IC"),
    ("Miss_alignment_diode", "#FB923C", "Misaligned Diode"),
    ("Missing_diode",        "#EF4444", "Missing Diode"),
    ("Missing_ic",           "#DC2626", "Missing IC"),
    ("missing_connector",    "#FCA5A5", "Missing Connector"),
]
ALL_CLASSES = GOOD_CLASSES + ANOM_CLASSES

# Build fast lookups
_FOLDER_TO_COLOR   = {f: c for f, c, _ in ALL_CLASSES}
_FOLDER_TO_DISPLAY = {f: d for f, _, d in ALL_CLASSES}
_DISPLAY_TO_COLOR  = {d: c for _, c, d in ALL_CLASSES}


# ── MobileNetV3 (mirrors PCBFeatureExtractor from cv_pipeline.py) ──────────────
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


def load_model() -> tuple:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PCBFeatureExtractor(256).to(device)
    try:
        ckpt = torch.load(WEIGHTS_PATH, map_location=device, weights_only=True)
    except Exception:
        ckpt = torch.load(WEIGHTS_PATH, map_location=device)
    # Support both raw state_dict and training checkpoint wrappers
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state)
    model.eval()
    tfm = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    print(f"  MobileNetV3 loaded on {device}")
    return model, tfm, device


def sample_paths(cls_folder: str, n: int, seed: int = 42) -> list[Path]:
    folder = DATASET_DIR / cls_folder
    if not folder.exists():
        return []
    paths = sorted(folder.glob("*.jpg")) + sorted(folder.glob("*.png"))
    random.seed(seed)
    return random.sample(paths, min(n, len(paths)))


@torch.no_grad()
def embed(paths: list[Path], model, tfm, device, batch: int = 64) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for i in range(0, len(paths), batch):
        imgs: list[torch.Tensor] = []
        for p in paths[i : i + batch]:
            try:
                imgs.append(tfm(Image.open(p).convert("RGB")))
            except Exception:
                pass
        if imgs:
            t = torch.stack(imgs).to(device)
            chunks.append(model(t).cpu().numpy())
    return np.vstack(chunks).astype(np.float32) if chunks else np.empty((0, 256), dtype=np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# VISUAL AID 2 — Pristine Crop Grid  (pure-PIL composition, no imshow)
# ══════════════════════════════════════════════════════════════════════════════
def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def draw_crop_grid() -> None:
    COLS = 8         # crops per class row
    TILE = 128       # pixels per crop
    PAD  = 3         # gap between tiles
    LABEL_H = 28     # height of class label strip
    TITLE_H  = 48    # height of top title bar

    DISPLAY_CLASSES = [
        ("good_capacitor", "#38BDF8", "CAPACITOR"),
        ("good_diode",     "#34D399", "DIODE"),
        ("good_ic",        "#A78BFA", "IC / CHIP"),
        ("good_inductor",  "#FBBF24", "INDUCTOR"),
    ]
    ROWS = len(DISPLAY_CLASSES)

    bg_rgb    = _hex_to_rgb(BG)
    panel_rgb = _hex_to_rgb(PANEL)

    total_w = COLS * (TILE + PAD) + PAD
    total_h = TITLE_H + ROWS * (LABEL_H + TILE + PAD) + PAD

    canvas = Image.new("RGB", (total_w, total_h), bg_rgb)

    # Title bar text via matplotlib (single small fig)
    title_fig, title_ax = plt.subplots(figsize=(total_w / 100, TITLE_H / 100))
    title_fig.patch.set_facecolor(BG)
    title_ax.set_axis_off()
    title_ax.text(
        0.5, 0.5,
        "MobileNetV3 Feature Input  —  Pristine PCB Component Crops  (128 × 128 px)",
        ha="center", va="center", color=TEXT, fontsize=9, fontweight="bold",
        transform=title_ax.transAxes,
    )
    title_fig.savefig(
        str(OUT_DIR / "_tmp_title.png"), dpi=100, bbox_inches="tight", facecolor=BG
    )
    plt.close(title_fig)
    title_img = Image.open(OUT_DIR / "_tmp_title.png").convert("RGB")
    title_img = title_img.resize((total_w, TITLE_H), Image.LANCZOS)
    canvas.paste(title_img, (0, 0))

    for r, (cls_folder, hex_color, label) in enumerate(DISPLAY_CLASSES):
        color_rgb = _hex_to_rgb(hex_color)
        paths = sample_paths(cls_folder, COLS * 2, seed=r * 7)

        # Label strip
        strip_y = TITLE_H + r * (LABEL_H + TILE + PAD)
        label_strip = Image.new("RGB", (total_w, LABEL_H), panel_rgb)
        # Draw colored bar on left edge
        for px in range(4):
            for py in range(LABEL_H):
                label_strip.putpixel((px, py), color_rgb)
        # Draw label text via a tiny matplotlib fig
        lf, la = plt.subplots(figsize=(total_w / 100, LABEL_H / 100))
        lf.patch.set_facecolor("#" + "%02x%02x%02x" % panel_rgb)
        la.set_axis_off()
        la.text(0.015, 0.5, label, ha="left", va="center",
                color=hex_color, fontsize=7.5, fontweight="bold",
                transform=la.transAxes, fontfamily="monospace")
        lf.savefig(str(OUT_DIR / "_tmp_label.png"),
                   dpi=100, bbox_inches="tight",
                   facecolor="#" + "%02x%02x%02x" % panel_rgb)
        plt.close(lf)
        lbl_img = Image.open(OUT_DIR / "_tmp_label.png").convert("RGB")
        lbl_img = lbl_img.resize((total_w, LABEL_H), Image.LANCZOS)
        canvas.paste(lbl_img, (0, strip_y))

        # Crop tiles
        tile_y = strip_y + LABEL_H
        for c in range(COLS):
            tile_x = PAD + c * (TILE + PAD)
            if c < len(paths):
                try:
                    tile = Image.open(paths[c]).convert("RGB").resize((TILE, TILE), Image.LANCZOS)
                    # Colored border: draw 2-px border by pasting on slightly larger background
                    border = Image.new("RGB", (TILE + 4, TILE + 4), color_rgb)
                    border.paste(tile, (2, 2))
                    canvas.paste(border, (tile_x - 2, tile_y - 2))
                    canvas.paste(tile, (tile_x, tile_y))
                except Exception:
                    placeholder = Image.new("RGB", (TILE, TILE), panel_rgb)
                    canvas.paste(placeholder, (tile_x, tile_y))
            else:
                placeholder = Image.new("RGB", (TILE, TILE), panel_rgb)
                canvas.paste(placeholder, (tile_x, tile_y))

    # Clean up temp files
    for tmp in ["_tmp_title.png", "_tmp_label.png"]:
        (OUT_DIR / tmp).unlink(missing_ok=True)

    out = OUT_DIR / "visual_aid_2_mobilenet_crops.png"
    canvas.save(out, dpi=(150, 150))
    print(f"  [OK] Saved:{out.name}")


# ══════════════════════════════════════════════════════════════════════════════
# VISUAL AID 3 — Golden Anchor Embedding Space (t-SNE)
# ══════════════════════════════════════════════════════════════════════════════
def draw_anchor_space() -> None:
    model, tfm, device = load_model()

    faiss_idx     = faiss.read_index(str(FAISS_IDX_PATH))
    anchor_labels = np.load(str(FAISS_LBL_PATH), allow_pickle=True)
    n_anchors     = faiss_idx.ntotal
    print(f"  FAISS index: {n_anchors} anchors, {faiss_idx.d}-D")

    # Reconstruct stored anchor vectors (IndexFlatL2 supports this)
    try:
        anchor_vecs = np.vstack(
            [faiss_idx.reconstruct(i) for i in range(n_anchors)]
        ).astype(np.float32)
        has_anchors = True
    except Exception as e:
        print(f"  [!] Anchor reconstruction unavailable: {e}")
        anchor_vecs, has_anchors = None, False

    # Collect embeddings from each class
    all_vecs: list[np.ndarray] = []
    all_display: list[str]    = []
    all_is_anchor: list[bool] = []

    N_SAMPLE = 50
    for cls_folder, color, display in ALL_CLASSES:
        paths = sample_paths(cls_folder, N_SAMPLE, seed=hash(cls_folder) % 1000)
        if not paths:
            print(f"  [!] No images found: {cls_folder}")
            continue
        vecs = embed(paths, model, tfm, device)
        if len(vecs) == 0:
            continue
        all_vecs.append(vecs)
        all_display.extend([display] * len(vecs))
        all_is_anchor.extend([False] * len(vecs))
        print(f"  {display}: {len(vecs)} samples embedded")

    # anchor label format is "capacitor_golden" → map to display name
    _GOLDEN_TO_DISPLAY = {
        "capacitor_golden": "Capacitor",
        "diode_golden":     "Diode",
        "ic_golden":        "IC / Chip",
        "inductor_golden":  "Inductor",
        "led_golden":       "LED",
        "resistor_golden":  "Resistor",
    }

    if has_anchors:
        all_vecs.append(anchor_vecs)
        for lbl in anchor_labels:
            s = str(lbl).strip()
            display_name = _GOLDEN_TO_DISPLAY.get(s, s)
            all_display.append(display_name)
        all_is_anchor.extend([True] * n_anchors)

    X       = np.vstack(all_vecs).astype(np.float32)
    labels  = np.array(all_display)
    anchors = np.array(all_is_anchor)

    print(f"  Running t-SNE on {len(X)} total embeddings …")
    tsne   = TSNE(n_components=2, perplexity=min(40, len(X) // 5),
                  max_iter=1000, random_state=42)
    coords = tsne.fit_transform(X)

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(14, 9))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    ax.set_title(
        "PCB Component Embedding Space  —  t-SNE Projection  (256-D MobileNetV3 Embeddings)",
        color=TEXT, fontsize=12, fontweight="bold", pad=14,
    )
    ax.set_xlabel("t-SNE Dimension 1", color=DIM, fontsize=9)
    ax.set_ylabel("t-SNE Dimension 2", color=DIM, fontsize=9)
    ax.grid(True, alpha=0.18, color=GRID_C)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_C)

    # Draw sample points (non-anchor)
    sample_mask = ~anchors
    for cls_folder, color, display in ALL_CLASSES:
        mask = sample_mask & (labels == display)
        if mask.sum() == 0:
            continue
        is_good  = any(display == d for _, _, d in GOOD_CLASSES)
        group    = "Verified" if is_good else "Anomalous"
        edge_c   = "#FFFFFF10"
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            c=color, alpha=0.40, s=22,
            linewidths=0, zorder=2,
            label=f"{display}  [{group}]",
        )

    # Draw golden anchors as stars on top
    if has_anchors:
        anchor_mask = anchors
        anch_coords = coords[anchor_mask]
        anch_labels = labels[anchor_mask]
        for cls_folder, color, display in ALL_CLASSES:
            amask = anch_labels == display
            if amask.sum() == 0:
                continue
            ax.scatter(
                anch_coords[amask, 0], anch_coords[amask, 1],
                c=color, s=130, marker="*",
                linewidths=0.7, edgecolors="#FFFFFFCC",
                alpha=1.0, zorder=6,
            )
        # Single legend proxy for all anchors
        ax.scatter([], [], c="#FFD700", s=130, marker="*",
                   linewidths=0.7, edgecolors="#FFFFFF",
                   label=f"★  Golden Anchors  (n = {n_anchors})")

    # Separator line in legend between good and anomalous
    handles, lbls = ax.get_legend_handles_labels()
    ax.legend(
        handles, lbls,
        loc="lower right", fontsize=7, ncol=2,
        framealpha=0.65, facecolor=PANEL, edgecolor=GRID_C, labelcolor=TEXT,
        markerscale=1.5,
    )

    plt.tight_layout()
    out = OUT_DIR / "visual_aid_3_golden_anchor_space.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  [OK] Saved:{out.name}")


# ══════════════════════════════════════════════════════════════════════════════
# CHART 3 — FAISS L2 Distance Distribution
# ══════════════════════════════════════════════════════════════════════════════
def draw_faiss_distribution() -> None:
    """
    Visualises the discriminative power of the FAISS anchor space by comparing:
      - IN-CLASS distance  : a good sample queried against its OWN class anchors
      - CROSS-CLASS distance: the same sample queried against WRONG class anchors
    This mirrors how the system would encounter a mis-classified component at
    decision time (low in-class = VERIFIED, high in-class = ANOMALY).
    """
    model, tfm, device = load_model()
    faiss_idx     = faiss.read_index(str(FAISS_IDX_PATH))
    anchor_labels = np.load(str(FAISS_LBL_PATH), allow_pickle=True)
    label_arr     = np.array([str(x) for x in anchor_labels])

    THRESHOLD  = 0.40
    N_SAMPLE   = 80
    ALL_KEYS   = ["capacitor", "diode", "ic", "inductor", "led", "resistor"]

    # Pre-build per-class sub-indexes for fast lookup
    class_indexes: dict[str, faiss.Index] = {}
    for key in ALL_KEYS:
        ids  = np.where(label_arr == f"{key}_golden")[0]
        vecs = np.vstack([faiss_idx.reconstruct(int(i)) for i in ids]).astype(np.float32)
        idx  = faiss.IndexFlatL2(faiss_idx.d)
        idx.add(vecs)
        class_indexes[key] = idx

    FOLDER_KEY = {
        "good_capacitor": "capacitor",
        "good_diode":     "diode",
        "good_ic":        "ic",
        "good_inductor":  "inductor",
        "led":            "led",
        "resistor":       "resistor",
    }

    in_class_dists:    list[float] = []
    cross_class_dists: list[float] = []

    for folder, key in FOLDER_KEY.items():
        paths = sample_paths(folder, N_SAMPLE)
        if not paths:
            continue
        vecs = embed(paths, model, tfm, device)
        if not len(vecs):
            continue

        # In-class: distance to own class anchors
        d_in, _ = class_indexes[key].search(vecs, 1)
        in_class_dists.extend(d_in[:, 0].tolist())

        # Cross-class: pick one wrong class and measure distance to it
        wrong_keys = [k for k in ALL_KEYS if k != key]
        random.seed(hash(folder) % 9999)
        wrong_key = random.choice(wrong_keys)
        d_cross, _ = class_indexes[wrong_key].search(vecs, 1)
        cross_class_dists.extend(d_cross[:, 0].tolist())

        print(f"    {folder}: in-class={d_in[:,0].mean():.5f}  "
              f"cross-class({wrong_key})={d_cross[:,0].mean():.5f}")

    v = np.array(in_class_dists)
    a = np.array(cross_class_dists)
    pct_v_pass = (v <= THRESHOLD).mean() * 100
    pct_a_flag = (a  >  THRESHOLD).mean() * 100

    plot_max = max(v.max(), a.max()) * 1.12
    bins     = np.linspace(0, plot_max, 70)

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)

    ax.hist(v, bins=bins, color="#10B981", alpha=0.72, density=True,
            label=f"In-class distance  (same component)  n={len(v)}")
    ax.hist(a, bins=bins, color="#F87171", alpha=0.72, density=True,
            label=f"Cross-class distance  (wrong component)  n={len(a)}")

    ylim_top = ax.get_ylim()[1]

    if THRESHOLD <= plot_max:
        ax.axvline(THRESHOLD, color="#FBBF24", linewidth=2.0, linestyle="--", zorder=7)
        ax.text(THRESHOLD + plot_max * 0.01, ylim_top * 0.96,
                f"tau = {THRESHOLD}", color="#FBBF24", fontsize=9, fontweight="bold", va="top")
    else:
        ax.annotate(
            f"Decision threshold tau={THRESHOLD}  (off-scale -->)",
            xy=(plot_max * 0.98, ylim_top * 0.05),
            xytext=(plot_max * 0.50, ylim_top * 0.20),
            color="#FBBF24", fontsize=8.5, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#FBBF24", lw=1.3),
        )

    v_mean, a_mean = v.mean(), a.mean()
    ratio = a_mean / v_mean if v_mean > 0 else float("inf")
    info = (
        f"In-class    : mean L2sq = {v_mean:.4f}  ({pct_v_pass:.0f}% pass  threshold)\n"
        f"Cross-class : mean L2sq = {a_mean:.4f}  ({pct_a_flag:.0f}% flagged by threshold)\n"
        f"Separation  : cross-class is {ratio:.1f}x farther from anchor"
    )
    ax.text(0.015, 0.97, info, transform=ax.transAxes, color=TEXT, fontsize=8.5,
            va="top", linespacing=1.7, fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#0F172A",
                      edgecolor=GRID_C, alpha=0.90))

    ax.set_xlim(left=0)
    ax.set_xlabel("L2 Squared Distance to Nearest Class Anchor", color=TEXT, fontsize=10)
    ax.set_ylabel("Density", color=TEXT, fontsize=10)
    ax.set_title(
        "FAISS Anchor Space -- Class Discrimination (L2 Squared Distance)\n"
        "In-class (VERIFIED) vs Cross-class (ANOMALY scenario)  |  tau = 0.40",
        color=TEXT, fontsize=12, fontweight="bold", pad=12,
    )
    ax.legend(fontsize=9, framealpha=0.70,
              facecolor=PANEL, edgecolor=GRID_C, labelcolor=TEXT)
    ax.grid(True, axis="y", alpha=0.25)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_C)

    plt.tight_layout()
    out = OUT_DIR / "chart_3_faiss_distribution.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  [OK] Saved:{out.name}")


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print(" PCB Recognition - Report Visual Aids Generator")
    print("=" * 60)

    print("\n[1/3]  Visual Aid 2: MobileNet Crop Grid")
    draw_crop_grid()

    print("\n[2/3]  Visual Aid 3: Golden Anchor Space (t-SNE)")
    draw_anchor_space()

    print("\n[3/3]  Chart 3: FAISS Distance Distribution")
    draw_faiss_distribution()

    print(f"\nAll outputs written to: {OUT_DIR}")
