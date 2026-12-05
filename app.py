"""Interactive Web UI server for Concrete Crack Detection (Project 13).

Run:
    python app.py
"""

from __future__ import annotations

import base64
import csv
import io
import json
import mimetypes
import threading
import traceback
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from crack_detection import (
    collect_images,
    create_benchmark_dataset,
    find_ground_truth,
    generate_summary_and_charts,
    process_single_file,
    write_csv,
)
from dip_engine import (
    IMAGE_EXTENSIONS,
    PipelineConfig,
    encode_image_base64,
    make_contact_sheet,
    read_image,
    run_pipeline,
    write_image,
)

ROOT_DIR = Path(__file__).resolve().parent
UI_DIR = ROOT_DIR / "ui"
DATASET_DIR = ROOT_DIR / "dataset"
DEMO_DIR = ROOT_DIR / "demo_data"
RESULTS_DIR = ROOT_DIR / "results"


def decode_base64_image(data_uri: str, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    """Decode a base64 data URI or raw base64 string into an OpenCV image."""
    raw_b64 = data_uri.split(",", 1)[1] if "," in data_uri else data_uri
    raw_bytes = base64.b64decode(raw_b64)
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, flags)
    if img is None:
        # Fallback via Pillow for EXIF/unusual formats
        try:
            pil_img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes)))
            if flags == cv2.IMREAD_GRAYSCALE:
                img = np.array(pil_img.convert("L"))
            else:
                img = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
        except Exception as exc:
            raise ValueError("Uploaded file could not be decoded as a valid image.") from exc
    return img


def resize_for_ui(img: np.ndarray, max_dim: int = 1200) -> np.ndarray:
    """Downscale oversized images (e.g., 12MP phone photos) for fast interactive UI response."""
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return img
    scale = max_dim / float(longest)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def config_from_dict(cfg_dict: dict[str, Any] | None) -> PipelineConfig:
    if not cfg_dict:
        return PipelineConfig()
    return PipelineConfig(
        method=str(cfg_dict.get("method", "adaptive")),
        enhancement=str(cfg_dict.get("enhancement", "clahe")),
        clahe_clip=float(cfg_dict.get("clahe_clip", 2.5)),
        gamma=float(cfg_dict.get("gamma", 1.4)),
        blur_type=str(cfg_dict.get("blur_type", "gaussian")),
        blur_kernel=int(cfg_dict.get("blur_kernel", 3)),
        canny_low=int(cfg_dict.get("canny_low", 50)),
        canny_high=int(cfg_dict.get("canny_high", 150)),
        block_size=int(cfg_dict.get("block_size", 35)),
        constant=int(cfg_dict.get("constant", 7)),
        morph_kernel=int(cfg_dict.get("morph_kernel", 3)),
        min_area=int(cfg_dict.get("min_area", 15)),
    ).normalized()


def resolve_sample_and_gt(payload: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, str]:
    """Load input image & optional ground truth from either upload or sample path."""
    image_b64 = payload.get("image_base64")
    sample_rel = payload.get("sample_path")
    gt_b64 = payload.get("gt_base64")
    image_name = str(payload.get("image_name") or "uploaded_image.png")

    gt_img: np.ndarray | None = None
    if gt_b64:
        gt_img = decode_base64_image(gt_b64, cv2.IMREAD_GRAYSCALE)

    if image_b64:
        img = decode_base64_image(image_b64, cv2.IMREAD_COLOR)
        return img, gt_img, image_name

    if sample_rel:
        sample_path = (ROOT_DIR / sample_rel).resolve()
        if ROOT_DIR not in sample_path.parents or not sample_path.is_file():
            raise ValueError("Invalid sample image path.")
        img = read_image(sample_path, cv2.IMREAD_COLOR)
        if gt_img is None:
            gt_dir = sample_path.parent.parent / "ground_truth"
            if gt_dir.is_dir():
                gt_path = find_ground_truth(gt_dir, sample_path)
                if gt_path is not None:
                    gt_img = read_image(gt_path, cv2.IMREAD_GRAYSCALE)
        return img, gt_img, sample_path.name

    raise ValueError("No input image provided.")


def list_available_samples() -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for folder_name, base_dir in (("Benchmark", DATASET_DIR), ("Demo", DEMO_DIR)):
        img_dir = base_dir / "images"
        gt_dir = base_dir / "ground_truth"
        if not img_dir.is_dir():
            continue
        for p in sorted(img_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                rel = p.relative_to(ROOT_DIR).as_posix()
                has_gt = gt_dir.is_dir() and (gt_dir / p.name).is_file()
                samples.append({
                    "name": p.name,
                    "label": f"[{folder_name}] {p.name}",
                    "path": rel,
                    "has_gt": has_gt,
                })
    return samples


class CrackUIHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the CrackVision UI and DIP API."""

    def log_message(self, format: str, *args: object) -> None:
        return  # Keep terminal output clean

    def _send_json(self, status: int, data: dict[str, Any]) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        route = self.path.split("?", 1)[0]
        if route == "/api/samples":
            self._send_json(HTTPStatus.OK, {"samples": list_available_samples()})
            return

        if route == "/":
            route = "/index.html"

        target = (UI_DIR / route.lstrip("/")).resolve()
        if UI_DIR not in target.parents or not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
            return

        content = target.read_bytes()
        mime, _ = mimetypes.guess_type(str(target))
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime or "application/octet-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self) -> None:
        route = self.path.split("?", 1)[0]
        try:
            payload = self._read_json_body()

            if route == "/api/process":
                img, gt, _ = resolve_sample_and_gt(payload)
                img = resize_for_ui(img, max_dim=1200)
                if gt is not None:
                    gt = cv2.resize(gt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
                cfg = config_from_dict(payload.get("config"))
                result = run_pipeline(img, config=cfg, ground_truth=gt, include_histogram=True)
                encoded_images = {
                    name: encode_image_base64(arr)
                    for name, arr in result["stages"].items()
                }
                self._send_json(HTTPStatus.OK, {
                    "summary": result["summary"],
                    "comparison": result["comparison"],
                    "images": encoded_images,
                })
                return

            if route == "/api/export":
                img, gt, img_name = resolve_sample_and_gt(payload)
                cfg = config_from_dict(payload.get("config"))
                result = run_pipeline(img, config=cfg, ground_truth=gt, include_histogram=True)
                stem = Path(img_name).stem or "export"
                out_dir = RESULTS_DIR / "ui_exports" / stem
                out_dir.mkdir(parents=True, exist_ok=True)
                for name, arr in result["stages"].items():
                    write_image(out_dir / f"{name}.png", arr)
                sheet = make_contact_sheet([
                    ("Input", result["stages"]["input"]),
                    ("Grayscale", result["stages"]["grayscale"]),
                    ("Enhanced", result["stages"]["enhanced"]),
                    ("Canny Edges", result["stages"]["canny_edges"]),
                    ("Otsu Mask", result["stages"]["otsu_mask"]),
                    ("Adaptive Mask", result["stages"]["adaptive_mask"]),
                    ("Black-Hat Mask", result["stages"]["blackhat_mask"]),
                    (f"Selected: {cfg.method}", result["stages"]["crack_mask"]),
                    ("Overlay", result["stages"]["annotated"]),
                ])
                write_image(out_dir / "stages.png", sheet)
                write_csv(out_dir / "metrics.csv", result["comparison"])
                self._send_json(HTTPStatus.OK, {"output_dir": str(out_dir.relative_to(ROOT_DIR))})
                return

            if route == "/api/benchmark":
                if not (DATASET_DIR / "images").is_dir():
                    create_benchmark_dataset(DATASET_DIR, num_images=24)
                cfg = config_from_dict(payload.get("config"))
                bench_out = RESULTS_DIR / "benchmark_24"
                images = collect_images(DATASET_DIR / "images")
                all_rows: list[dict[str, object]] = []
                for img_path in images:
                    gt_path = find_ground_truth(DATASET_DIR / "ground_truth", img_path)
                    rows = process_single_file(img_path, bench_out / img_path.stem, cfg, gt_path)
                    all_rows.extend(rows)

                write_csv(bench_out / "comparison.csv", all_rows)
                generate_summary_and_charts(all_rows, bench_out)

                with (bench_out / "summary_metrics.csv").open("r", encoding="utf-8-sig") as f:
                    summary_rows = list(csv.DictReader(f))

                charts: list[str] = []
                for chart_name in ("method_comparison_metrics.png", "processing_time_comparison.png"):
                    cp = bench_out / "charts" / chart_name
                    if cp.is_file():
                        charts.append(encode_image_base64(read_image(cp)))

                self._send_json(HTTPStatus.OK, {
                    "output_dir": str(bench_out.relative_to(ROOT_DIR)),
                    "summary_rows": summary_rows,
                    "charts": charts,
                })
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Unknown API route")
        except Exception as exc:
            traceback.print_exc()
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def main() -> None:
    if not (DATASET_DIR / "images").is_dir():
        print("Generating 24-image benchmark dataset in ./dataset ...")
        create_benchmark_dataset(DATASET_DIR, num_images=24)

    host, port = "127.0.0.1", 8000
    server = ThreadingHTTPServer((host, port), CrackUIHandler)
    url = f"http://{host}:{port}"
    print(f"CrackVision DIP Studio running at {url}")
    print("Press Ctrl+C to stop.")
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        server.server_close()


if __name__ == "__main__":
    main()
