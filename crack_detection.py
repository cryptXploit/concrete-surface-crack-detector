"""CLI & batch evaluation runner for Concrete Crack Detection (Project 13)."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from dip_engine import (  # noqa: E402
    IMAGE_EXTENSIONS,
    PipelineConfig,
    make_contact_sheet,
    read_image,
    run_pipeline,
    write_image,
)


def create_benchmark_dataset(destination: Path, num_images: int = 24) -> None:
    """Create a deterministic 24-image synthetic concrete crack dataset with ground truth.

    Covers diverse conditions: uniform lighting, uneven shadow gradients,
    high surface noise, hairline cracks, branching cracks, and multi-crack walls.
    """
    image_dir = destination / "images"
    truth_dir = destination / "ground_truth"
    image_dir.mkdir(parents=True, exist_ok=True)
    truth_dir.mkdir(parents=True, exist_ok=True)

    height, width = 480, 640
    rng = np.random.default_rng(1300)

    for index in range(1, num_images + 1):
        # Vary concrete base brightness, lighting gradient, and texture noise
        base_intensity = rng.integers(140, 195)
        noise_std = float(rng.uniform(4.0, 11.0))
        noise = rng.normal(0, noise_std, (height, width)).astype(np.float32)

        # Uneven illumination / shadow gradient on ~2/3 of images
        if index % 3 == 0:
            gx = np.linspace(-35, 35, width, dtype=np.float32)
            gy = np.linspace(-18, 18, height, dtype=np.float32)[:, None]
            surface = base_intensity + gx[None, :] + gy
        elif index % 2 == 0:
            gx = np.linspace(-22, 22, width, dtype=np.float32)
            surface = np.tile(base_intensity + gx, (height, 1))
        else:
            surface = np.full((height, width), base_intensity, dtype=np.float32)

        # Add subtle concrete aggregate speckles
        speckles = rng.normal(0, 2.5, (height // 2, width // 2)).astype(np.float32)
        speckles = cv2.resize(speckles, (width, height), interpolation=cv2.INTER_LINEAR)
        concrete = np.clip(surface + noise + speckles, 0, 255).astype(np.uint8)
        image = cv2.cvtColor(concrete, cv2.COLOR_GRAY2BGR)
        truth = np.zeros((height, width), dtype=np.uint8)

        # Generate 1 to 2 realistic jagged crack polylines
        num_cracks = 2 if index % 4 == 0 else 1
        thickness = int(rng.choice([2, 3, 4, 5, 7]))
        crack_darkness = int(rng.integers(25, 68))

        for _ in range(num_cracks):
            horizontal = bool(rng.integers(0, 2))
            points = []
            steps = 9
            if horizontal:
                xs = np.linspace(35, width - 35, steps)
                y = float(rng.integers(70, height - 70))
                for x in xs:
                    y = float(np.clip(y + rng.integers(-48, 49), 25, height - 25))
                    points.append([int(x + rng.integers(-12, 13)), int(y)])
            else:
                ys = np.linspace(30, height - 30, steps)
                x = float(rng.integers(80, width - 80))
                for y in ys:
                    x = float(np.clip(x + rng.integers(-52, 53), 25, width - 25))
                    points.append([int(x), int(y + rng.integers(-12, 13))])

            pts = np.array(points, np.int32)
            cv2.polylines(truth, [pts], False, 255, thickness=max(3, thickness + 1), lineType=cv2.LINE_AA)
            cv2.polylines(
                image,
                [pts],
                False,
                (crack_darkness, crack_darkness, crack_darkness),
                thickness=thickness,
                lineType=cv2.LINE_AA,
            )

            # Optional small branch on every 3rd image
            if index % 3 == 1:
                mid = points[len(points) // 2]
                branch = np.array(
                    [
                        mid,
                        [int(np.clip(mid[0] + rng.integers(-60, 61), 20, width - 20)), int(np.clip(mid[1] + rng.integers(-60, 61), 20, height - 20))],
                        [int(np.clip(mid[0] + rng.integers(-110, 111), 20, width - 20)), int(np.clip(mid[1] + rng.integers(-110, 111), 20, height - 20))],
                    ],
                    np.int32,
                )
                cv2.polylines(truth, [branch], False, 255, thickness=max(2, thickness), lineType=cv2.LINE_AA)
                cv2.polylines(
                    image,
                    [branch],
                    False,
                    (crack_darkness + 8, crack_darkness + 8, crack_darkness + 8),
                    thickness=max(2, thickness - 1),
                    lineType=cv2.LINE_AA,
                )

        filename = f"concrete_crack_{index:02d}.png"
        write_image(image_dir / filename, image)
        write_image(truth_dir / filename, truth)


def create_demo_dataset(destination: Path) -> None:
    """Create the compact 3-image quick-demo dataset (backward compatible)."""
    create_benchmark_dataset(destination, num_images=3)


def collect_images(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path] if input_path.suffix.lower() in IMAGE_EXTENSIONS else []
    return sorted(p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def find_ground_truth(directory: Path | None, image_path: Path) -> Path | None:
    if directory is None:
        return None
    candidate = directory / image_path.name
    if candidate.is_file():
        return candidate
    for extension in IMAGE_EXTENSIONS:
        candidate = directory / f"{image_path.stem}{extension}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No ground-truth mask found for {image_path.name} in {directory}")


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def generate_summary_and_charts(rows: list[dict[str, object]], output_dir: Path) -> None:
    """Compute per-method summary metrics and save publication-ready Matplotlib charts."""
    if not rows:
        return

    methods = list(dict.fromkeys(str(r["method"]) for r in rows))
    has_gt = "f1" in rows[0]

    summary_rows: list[dict[str, object]] = []
    for m in methods:
        m_rows = [r for r in rows if r["method"] == m]
        entry: dict[str, object] = {
            "method": m,
            "images_evaluated": len(m_rows),
            "avg_foreground_percent": round(float(np.mean([float(r["foreground_percent"]) for r in m_rows])), 4),
            "avg_components": round(float(np.mean([float(r["components"]) for r in m_rows])), 2),
            "avg_time_ms": round(float(np.mean([float(r["processing_time_ms"]) for r in m_rows])), 2),
        }
        if has_gt:
            for metric in ("accuracy", "precision", "recall", "f1", "iou"):
                vals = [float(r[metric]) for r in m_rows]
                entry[f"mean_{metric}"] = round(float(np.mean(vals)), 4)
                entry[f"std_{metric}"] = round(float(np.std(vals)), 4)
        summary_rows.append(entry)

    write_csv(output_dir / "summary_metrics.csv", summary_rows)

    charts_dir = output_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    # Chart 1: Processing Time Comparison
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    times = [float(s["avg_time_ms"]) for s in summary_rows]
    colors = ["#64748b", "#0ea5e9", "#10b981", "#f59e0b"][: len(methods)]
    bars = ax.bar([m.upper() for m in methods], times, color=colors, width=0.55)
    ax.set_title("Average Processing Time by Segmentation Method", fontsize=12, fontweight="bold")
    ax.set_ylabel("Time (ms)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.05, f"{val:.2f} ms", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(charts_dir / "processing_time_comparison.png")
    plt.close(fig)

    # Chart 2: Segmentation Quality Metrics (if ground truth available)
    if has_gt:
        metrics = ["precision", "recall", "f1", "iou"]
        x = np.arange(len(methods))
        bar_w = 0.18
        fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=150)
        palette = ["#3b82f6", "#10b981", "#f59e0b", "#ef4444"]
        for i, metric in enumerate(metrics):
            vals = [float(s[f"mean_{metric}"]) for s in summary_rows]
            offset = (i - 1.5) * bar_w
            b = ax.bar(x + offset, vals, bar_w, label=metric.upper(), color=palette[i])
            for rect, v in zip(b, vals):
                ax.text(rect.get_x() + rect.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels([m.upper() for m in methods], fontsize=10)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("Score (0 - 1)")
        ax.set_title("Segmentation Performance Comparison (Mean across Dataset)", fontsize=12, fontweight="bold")
        ax.legend(loc="upper right", ncol=4, fontsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(charts_dir / "method_comparison_metrics.png")
        plt.close(fig)


def process_single_file(
    image_path: Path,
    output_dir: Path,
    config: PipelineConfig,
    ground_truth_path: Path | None,
) -> list[dict[str, object]]:
    image = read_image(image_path)
    truth = read_image(ground_truth_path, cv2.IMREAD_GRAYSCALE) if ground_truth_path is not None else None

    result = run_pipeline(image, config=config, ground_truth=truth, include_histogram=True)
    stages = result["stages"]

    output_dir.mkdir(parents=True, exist_ok=True)
    save_map = {
        "grayscale.png": stages["grayscale"],
        "enhanced.png": stages["enhanced"],
        "smoothed.png": stages["smoothed"],
        "edges_canny.png": stages["canny_edges"],
        "edges_sobel.png": stages["sobel_edges"],
        "otsu_mask.png": stages["otsu_mask"],
        "adaptive_mask.png": stages["adaptive_mask"],
        "blackhat_mask.png": stages["blackhat_mask"],
        "hybrid_mask.png": stages["hybrid_mask"],
        "crack_mask.png": stages["crack_mask"],
        "overlay.png": stages["overlay"],
        "annotated.png": stages["annotated"],
        "histogram.png": stages["histogram"],
    }
    for filename, img in save_map.items():
        write_image(output_dir / filename, img)

    sheet = make_contact_sheet(
        [
            ("Input", stages["input"]),
            ("Grayscale", stages["grayscale"]),
            (f"Enhanced ({config.enhancement.upper()})", stages["enhanced"]),
            ("Canny Edges", stages["canny_edges"]),
            ("Otsu Mask", stages["otsu_mask"]),
            ("Adaptive Mask", stages["adaptive_mask"]),
            ("Black-Hat Mask", stages["blackhat_mask"]),
            (f"Selected: {config.method}", stages["crack_mask"]),
            ("Crack Overlay", stages["annotated"]),
        ]
    )
    write_image(output_dir / "stages.png", sheet)

    rows: list[dict[str, object]] = []
    for row in result["comparison"]:
        enriched = {"image": image_path.name, **row}
        rows.append(enriched)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Concrete Crack Detection DIP Pipeline (Project 13)")
    parser.add_argument("--input", type=Path, help="Input image file or folder of images")
    parser.add_argument("--output", type=Path, default=Path("results"), help="Output folder (default: results)")
    parser.add_argument(
        "--method",
        choices=("adaptive", "otsu", "blackhat", "hybrid"),
        default="adaptive",
        help="Primary segmentation mask saved as crack_mask.png",
    )
    parser.add_argument(
        "--enhancement",
        choices=("clahe", "hist_eq", "gamma", "none"),
        default="clahe",
        help="Contrast enhancement method",
    )
    parser.add_argument(
        "--blur",
        choices=("gaussian", "median", "bilateral"),
        default="gaussian",
        help="Noise reduction filter",
    )
    parser.add_argument("--block-size", type=int, default=35, help="Adaptive threshold neighborhood; odd integer >= 3")
    parser.add_argument("--constant", type=int, default=7, help="Adaptive threshold offset")
    parser.add_argument("--min-area", type=int, default=15, help="Discard connected regions smaller than this many pixels")
    parser.add_argument("--ground-truth", type=Path, help="Optional folder of binary reference masks")
    parser.add_argument("--make-demo", type=Path, metavar="FOLDER", help="Generate 3 synthetic test images")
    parser.add_argument("--make-benchmark", type=Path, metavar="FOLDER", help="Generate 24-image benchmark dataset")
    args = parser.parse_args()

    if args.make_demo is None and args.make_benchmark is None and args.input is None:
        parser.error("provide --input, --make-demo, or --make-benchmark")
    if args.block_size < 3 or args.block_size % 2 == 0:
        parser.error("--block-size must be an odd integer of at least 3")
    if args.min_area < 1:
        parser.error("--min-area must be at least 1")
    return args


def main() -> int:
    args = parse_args()
    if args.make_demo is not None:
        create_demo_dataset(args.make_demo)
        print(f"Created 3-image demo dataset: {args.make_demo}")
        if args.input is None and args.make_benchmark is None:
            return 0

    if args.make_benchmark is not None:
        create_benchmark_dataset(args.make_benchmark, num_images=24)
        print(f"Created 24-image benchmark dataset: {args.make_benchmark}")
        if args.input is None:
            return 0

    if args.input is None or not args.input.exists():
        print("Error: input path does not exist.", file=sys.stderr)
        return 2

    images = collect_images(args.input)
    if not images:
        print("Error: no supported images found.", file=sys.stderr)
        return 2

    config = PipelineConfig(
        method=args.method,
        enhancement=args.enhancement,
        blur_type=args.blur,
        block_size=args.block_size,
        constant=args.constant,
        min_area=args.min_area,
    )

    all_rows: list[dict[str, object]] = []
    for image_path in images:
        truth_path = find_ground_truth(args.ground_truth, image_path)
        image_output = args.output / image_path.stem
        rows = process_single_file(image_path, image_output, config, truth_path)
        all_rows.extend(rows)
        print(f"Processed {image_path.name} -> {image_output}")

    write_csv(args.output / "comparison.csv", all_rows)
    generate_summary_and_charts(all_rows, args.output)
    print(f"Comparison table: {args.output / 'comparison.csv'}")
    print(f"Summary & charts: {args.output / 'summary_metrics.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
