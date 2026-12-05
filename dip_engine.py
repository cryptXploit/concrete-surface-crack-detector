"""Core Digital Image Processing (DIP) engine for Concrete Crack Detection (Project 13).

Implements a modular, classical DIP pipeline:
1. Grayscale conversion
2. Noise reduction (Gaussian, Median, or Bilateral filtering)
3. Contrast enhancement (CLAHE, Global Histogram Equalization, or Gamma Correction)
4. Edge detection (Canny, Sobel)
5. Segmentation (Otsu Global, Adaptive Gaussian, Black-Hat Morphological + Otsu, Hybrid)
6. Morphological refinement & connected-component filtering
7. Quantitative structural crack measurements & ground-truth evaluation
"""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


@dataclass
class PipelineConfig:
    """Configuration parameters for the concrete crack detection pipeline."""

    method: str = "adaptive"  # "otsu" | "adaptive" | "blackhat" | "hybrid"
    enhancement: str = "clahe"  # "clahe" | "hist_eq" | "gamma" | "none"
    clahe_clip: float = 2.5
    gamma: float = 1.4
    blur_type: str = "gaussian"  # "gaussian" | "median" | "bilateral"
    blur_kernel: int = 3
    canny_low: int = 50
    canny_high: int = 150
    block_size: int = 35
    constant: int = 7
    morph_kernel: int = 3
    min_area: int = 15
    blackhat_kernel: int = 15

    def normalized(self) -> "PipelineConfig":
        """Return a copy with validated/odd kernel sizes."""
        blur_k = max(3, int(self.blur_kernel))
        if blur_k % 2 == 0:
            blur_k += 1

        blk = max(3, int(self.block_size))
        if blk % 2 == 0:
            blk += 1

        morph_k = max(1, int(self.morph_kernel))
        if morph_k % 2 == 0:
            morph_k += 1

        bh_k = max(5, int(self.blackhat_kernel))
        if bh_k % 2 == 0:
            bh_k += 1

        return PipelineConfig(
            method=self.method if self.method in {"otsu", "adaptive", "blackhat", "hybrid"} else "adaptive",
            enhancement=self.enhancement if self.enhancement in {"clahe", "hist_eq", "gamma", "none"} else "clahe",
            clahe_clip=max(0.5, float(self.clahe_clip)),
            gamma=max(0.2, float(self.gamma)),
            blur_type=self.blur_type if self.blur_type in {"gaussian", "median", "bilateral"} else "gaussian",
            blur_kernel=blur_k,
            canny_low=max(5, int(self.canny_low)),
            canny_high=max(10, int(self.canny_high)),
            block_size=blk,
            constant=int(self.constant),
            morph_kernel=morph_k,
            min_area=max(1, int(self.min_area)),
            blackhat_kernel=bh_k,
        )


def read_image(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    """Read an image safely from Unicode Windows paths."""
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, flags)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def write_image(path: Path, image: np.ndarray) -> None:
    """Write an image safely to Unicode Windows paths."""
    path.parent.mkdir(parents=True, exist_ok=True)
    extension = path.suffix or ".png"
    success, encoded = cv2.imencode(extension, image)
    if not success:
        raise ValueError(f"Could not encode output image: {path}")
    encoded.tofile(path)


def encode_image_base64(image: np.ndarray, ext: str = ".png") -> str:
    """Encode a BGR or grayscale NumPy image as a base64 data URI."""
    success, encoded = cv2.imencode(ext, image)
    if not success:
        raise ValueError("Failed to encode image to base64.")
    b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
    mime = "image/jpeg" if ext.lower() in {".jpg", ".jpeg"} else "image/png"
    return f"data:{mime};base64,{b64}"


def apply_enhancement(gray: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    """Apply contrast enhancement to a grayscale image."""
    if cfg.enhancement == "clahe":
        clahe = cv2.createCLAHE(clipLimit=cfg.clahe_clip, tileGridSize=(8, 8))
        return clahe.apply(gray)
    if cfg.enhancement == "hist_eq":
        return cv2.equalizeHist(gray)
    if cfg.enhancement == "gamma":
        inv_gamma = 1.0 / cfg.gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8)
        return cv2.LUT(gray, table)
    return gray.copy()


def apply_smoothing(image: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    """Apply spatial noise reduction while preserving crack structure."""
    k = cfg.blur_kernel
    if cfg.blur_type == "median":
        return cv2.medianBlur(image, k)
    if cfg.blur_type == "bilateral":
        return cv2.bilateralFilter(image, d=max(5, k), sigmaColor=35, sigmaSpace=35)
    return cv2.GaussianBlur(image, (k, k), 0)


def compute_sobel_edges(smoothed: np.ndarray) -> np.ndarray:
    """Compute Sobel gradient magnitude normalized to 0..255."""
    gx = cv2.Sobel(smoothed, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(smoothed, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    max_val = float(mag.max())
    if max_val > 0:
        mag = (mag / max_val) * 255.0
    return np.clip(mag, 0, 255).astype(np.uint8)


def refine_mask(mask: np.ndarray, morph_kernel: int, min_area: int) -> np.ndarray:
    """Close small gaps in crack segments and remove isolated noise blobs."""
    if morph_kernel > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel, morph_kernel))
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    else:
        closed = mask.copy()

    count, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    cleaned = np.zeros_like(mask)
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == label] = 255
    return cleaned


def estimate_crack_length_px(mask: np.ndarray) -> int:
    """Estimate total crack centerline length in pixels via morphological thinning."""
    binary = (mask > 0).astype(np.uint8)
    if np.count_nonzero(binary) == 0:
        return 0
    skeleton = np.zeros_like(binary)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    temp = binary.copy()
    for _ in range(64):
        eroded = cv2.erode(temp, element)
        opened = cv2.dilate(eroded, element)
        subset = cv2.subtract(temp, opened)
        skeleton = cv2.bitwise_or(skeleton, subset)
        temp = eroded
        if np.count_nonzero(temp) == 0:
            break
    skeleton = cv2.bitwise_or(skeleton, temp)
    return int(np.count_nonzero(skeleton))


def classify_severity(area_percent: float, length_px: int) -> str:
    """Categorize structural crack severity from area coverage and length."""
    if area_percent < 0.05 or length_px < 15:
        return "None / Minimal"
    if area_percent < 0.8:
        return "Low (Hairline)"
    if area_percent < 2.5:
        return "Moderate"
    return "Severe"


def segmentation_metrics(prediction: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Compute binary segmentation metrics against a ground-truth mask."""
    predicted = prediction > 0
    actual = truth > 0
    tp = int(np.count_nonzero(predicted & actual))
    fp = int(np.count_nonzero(predicted & ~actual))
    fn = int(np.count_nonzero(~predicted & actual))
    tn = int(np.count_nonzero(~predicted & ~actual))
    total = tp + fp + fn + tn
    accuracy = (tp + tn) / total if total else 1.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    union = tp + fp + fn
    iou = tp / union if union else 1.0
    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "iou": round(iou, 4),
    }


def make_histogram_image(gray: np.ndarray, enhanced: np.ndarray) -> np.ndarray:
    """Render a side-by-side grayscale vs enhanced histogram plot as a BGR image."""
    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")
    bins = np.arange(257)
    hist_raw, _ = np.histogram(gray.ravel(), bins=bins)
    hist_enh, _ = np.histogram(enhanced.ravel(), bins=bins)

    ax.plot(hist_raw, color="#94a3b8", linewidth=1.4, label="Original Grayscale")
    ax.fill_between(range(256), hist_raw, color="#94a3b8", alpha=0.18)
    ax.plot(hist_enh, color="#38bdf8", linewidth=1.6, label="Enhanced")
    ax.fill_between(range(256), hist_enh, color="#38bdf8", alpha=0.22)

    ax.set_title("Intensity Histogram: Original vs Enhanced", color="#f8fafc", fontsize=10, pad=8)
    ax.set_xlabel("Pixel Intensity (0-255)", color="#cbd5e1", fontsize=8.5)
    ax.set_ylabel("Pixel Count", color="#cbd5e1", fontsize=8.5)
    ax.tick_params(colors="#94a3b8", labelsize=8)
    ax.grid(color="#334155", linestyle="--", linewidth=0.5, alpha=0.7)
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)
    fig.tight_layout()

    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    plt.close(fig)
    return cv2.cvtColor(buf, cv2.COLOR_RGBA2BGR)


def make_contact_sheet(stages: list[tuple[str, np.ndarray]]) -> np.ndarray:
    """Create a labeled 3-column contact sheet of pipeline stages."""
    tile_width, tile_height = 360, 270
    tiles = []
    for title, image in stages:
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        tile = cv2.resize(image, (tile_width, tile_height - 32), interpolation=cv2.INTER_AREA)
        tile = cv2.copyMakeBorder(tile, 32, 0, 0, 0, cv2.BORDER_CONSTANT, value=(245, 247, 250))
        cv2.putText(tile, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (20, 25, 35), 1, cv2.LINE_AA)
        tiles.append(tile)
    rows = [cv2.hconcat(tiles[i : i + 3]) for i in range(0, len(tiles), 3)]
    if len(rows) == 1:
        return rows[0]
    width = max(row.shape[1] for row in rows)
    rows = [
        cv2.copyMakeBorder(row, 0, 0, 0, width - row.shape[1], cv2.BORDER_CONSTANT, value=(245, 247, 250))
        for row in rows
    ]
    return cv2.vconcat(rows)


def run_pipeline(
    image: np.ndarray,
    config: PipelineConfig | None = None,
    ground_truth: np.ndarray | None = None,
    include_histogram: bool = False,
) -> dict[str, Any]:
    """Execute the full crack detection pipeline on an in-memory BGR image."""
    cfg = (config or PipelineConfig()).normalized()

    # 1. Grayscale conversion
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    bgr_input = image if image.ndim == 3 else cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    # 2. Contrast enhancement & smoothing
    enhanced = apply_enhancement(gray, cfg)
    smoothed = apply_smoothing(enhanced, cfg)

    # 3. Edge detection (Canny + Sobel)
    canny_edges = cv2.Canny(smoothed, cfg.canny_low, cfg.canny_high)
    sobel_edges = compute_sobel_edges(smoothed)

    # 4a. Otsu Global Thresholding
    t0 = time.perf_counter()
    _, otsu_raw = cv2.threshold(smoothed, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    otsu_mask = refine_mask(otsu_raw, cfg.morph_kernel, cfg.min_area)
    otsu_ms = (time.perf_counter() - t0) * 1000

    # 4b. Adaptive Gaussian Thresholding
    t0 = time.perf_counter()
    adaptive_raw = cv2.adaptiveThreshold(
        smoothed,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        cfg.block_size,
        cfg.constant,
    )
    adaptive_mask = refine_mask(adaptive_raw, cfg.morph_kernel, cfg.min_area)
    adaptive_ms = (time.perf_counter() - t0) * 1000

    # 4c. Morphological Black-Hat + Otsu (suppresses uneven lighting)
    t0 = time.perf_counter()
    bh_struct = cv2.getStructuringElement(cv2.MORPH_RECT, (cfg.blackhat_kernel, cfg.blackhat_kernel))
    blackhat_response = cv2.morphologyEx(smoothed, cv2.MORPH_BLACKHAT, bh_struct)
    _, bh_raw = cv2.threshold(blackhat_response, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    blackhat_mask = refine_mask(bh_raw, cfg.morph_kernel, cfg.min_area)
    blackhat_ms = (time.perf_counter() - t0) * 1000

    # 4d. Hybrid (Intersection/Union fusion of Adaptive & Black-Hat)
    t0 = time.perf_counter()
    hybrid_raw = cv2.bitwise_and(adaptive_mask, blackhat_mask)
    if np.count_nonzero(hybrid_raw) == 0:
        hybrid_raw = adaptive_mask.copy()
    hybrid_mask = refine_mask(hybrid_raw, cfg.morph_kernel, cfg.min_area)
    hybrid_ms = adaptive_ms + blackhat_ms + (time.perf_counter() - t0) * 1000

    masks_by_method = {
        "otsu": (otsu_mask, otsu_ms),
        "adaptive": (adaptive_mask, adaptive_ms),
        "blackhat": (blackhat_mask, blackhat_ms),
        "hybrid": (hybrid_mask, hybrid_ms),
    }
    selected_mask, selected_ms = masks_by_method[cfg.method]

    # 5. Overlay visualization (red crack highlight + bounding boxes on major components)
    overlay = bgr_input.copy()
    overlay[selected_mask > 0] = (0, 0, 255)
    overlay = cv2.addWeighted(bgr_input, 0.62, overlay, 0.38, 0)

    annotated = overlay.copy()
    comp_count, _, stats, _ = cv2.connectedComponentsWithStats(selected_mask, connectivity=8)
    for lbl in range(1, comp_count):
        x, y, w, h, area = stats[lbl]
        if area >= max(cfg.min_area, 25):
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 255), 1)

    # Normalize ground truth if provided
    truth_norm = None
    if ground_truth is not None:
        gt = ground_truth if ground_truth.ndim == 2 else cv2.cvtColor(ground_truth, cv2.COLOR_BGR2GRAY)
        if gt.shape != gray.shape:
            gt = cv2.resize(gt, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
        _, truth_norm = cv2.threshold(gt, 127, 255, cv2.THRESH_BINARY)

    # 6. Collect quantitative metrics for all methods
    comparison_rows: list[dict[str, Any]] = []
    for name, (mask, elapsed_ms) in masks_by_method.items():
        fg_pixels = int(cv2.countNonZero(mask))
        fg_pct = round(100.0 * fg_pixels / mask.size, 4)
        components = max(0, cv2.connectedComponents(mask, connectivity=8)[0] - 1)
        length_px = estimate_crack_length_px(mask)
        row: dict[str, Any] = {
            "method": name,
            "selected": name == cfg.method,
            "foreground_pixels": fg_pixels,
            "foreground_percent": fg_pct,
            "components": components,
            "estimated_length_px": length_px,
            "severity": classify_severity(fg_pct, length_px),
            "processing_time_ms": round(elapsed_ms, 2),
        }
        if truth_norm is not None:
            row.update(segmentation_metrics(mask, truth_norm))
        comparison_rows.append(row)

    selected_row = next(r for r in comparison_rows if r["method"] == cfg.method)

    # Contrast & image stats
    rms_gray = round(float(np.std(gray)), 2)
    rms_enh = round(float(np.std(enhanced)), 2)
    edge_density = round(100.0 * float(np.count_nonzero(canny_edges)) / canny_edges.size, 3)

    stages = {
        "input": bgr_input,
        "grayscale": gray,
        "enhanced": enhanced,
        "smoothed": smoothed,
        "canny_edges": canny_edges,
        "sobel_edges": sobel_edges,
        "blackhat_response": blackhat_response,
        "otsu_mask": otsu_mask,
        "adaptive_mask": adaptive_mask,
        "blackhat_mask": blackhat_mask,
        "hybrid_mask": hybrid_mask,
        "crack_mask": selected_mask,
        "overlay": overlay,
        "annotated": annotated,
    }

    if include_histogram:
        stages["histogram"] = make_histogram_image(gray, enhanced)

    return {
        "config": cfg,
        "stages": stages,
        "comparison": comparison_rows,
        "summary": {
            "width": int(gray.shape[1]),
            "height": int(gray.shape[0]),
            "selected_method": cfg.method,
            "crack_pixels": selected_row["foreground_pixels"],
            "crack_area_percent": selected_row["foreground_percent"],
            "components": selected_row["components"],
            "estimated_length_px": selected_row["estimated_length_px"],
            "severity": selected_row["severity"],
            "processing_time_ms": selected_row["processing_time_ms"],
            "rms_contrast_raw": rms_gray,
            "rms_contrast_enhanced": rms_enh,
            "canny_edge_density_percent": edge_density,
            "has_ground_truth": truth_norm is not None,
        },
    }
