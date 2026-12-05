"""Automated verification tests for Project 13: Concrete Crack Detection."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from app import CrackUIHandler
from crack_detection import create_benchmark_dataset
from dip_engine import PipelineConfig, run_pipeline


def _make_synthetic_crack_pair() -> tuple[np.ndarray, np.ndarray]:
    img = np.full((240, 320, 3), 175, dtype=np.uint8)
    gt = np.zeros((240, 320), dtype=np.uint8)
    pts = np.array([[20, 40], [100, 90], [180, 120], [280, 190]], np.int32)
    cv2.polylines(img, [pts], False, (40, 40, 40), thickness=4)
    cv2.polylines(gt, [pts], False, 255, thickness=5)
    return img, gt


def test_config_normalization() -> None:
    cfg = PipelineConfig(method="invalid", blur_kernel=4, block_size=10, min_area=0).normalized()
    assert cfg.method == "adaptive"
    assert cfg.blur_kernel == 5
    assert cfg.block_size == 11
    assert cfg.min_area == 1


def test_pipeline_all_methods_and_metrics() -> None:
    img, gt = _make_synthetic_crack_pair()
    for method in ("otsu", "adaptive", "blackhat", "hybrid"):
        res = run_pipeline(img, PipelineConfig(method=method), ground_truth=gt, include_histogram=True)
        assert res["summary"]["selected_method"] == method
        assert res["summary"]["crack_pixels"] > 0
        assert "histogram" in res["stages"]
        selected_row = next(r for r in res["comparison"] if r["method"] == method)
        assert selected_row["f1"] > 0.5
        assert selected_row["iou"] > 0.35


def test_enhancements_and_blurs() -> None:
    img, _ = _make_synthetic_crack_pair()
    for enh in ("clahe", "hist_eq", "gamma", "none"):
        for blur in ("gaussian", "median", "bilateral"):
            res = run_pipeline(img, PipelineConfig(enhancement=enh, blur_type=blur))
            assert res["stages"]["enhanced"].shape == (240, 320)
            assert res["stages"]["smoothed"].shape == (240, 320)


def test_benchmark_cli_end_to_end(tmp_path: Path) -> None:
    bench_dir = tmp_path / "bench"
    out_dir = tmp_path / "out"
    create_benchmark_dataset(bench_dir, num_images=24)
    assert len(list((bench_dir / "images").glob("*.png"))) == 24
    assert len(list((bench_dir / "ground_truth").glob("*.png"))) == 24

    proc = subprocess.run(
        [
            sys.executable,
            "crack_detection.py",
            "--input",
            str(bench_dir / "images"),
            "--ground-truth",
            str(bench_dir / "ground_truth"),
            "--output",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Summary & charts" in proc.stdout
    assert (out_dir / "comparison.csv").is_file()
    assert (out_dir / "summary_metrics.csv").is_file()
    assert (out_dir / "charts" / "method_comparison_metrics.png").is_file()
    assert (out_dir / "charts" / "processing_time_comparison.png").is_file()


def test_web_ui_api_endpoints() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), CrackUIHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "CrackVision DIP Studio" in html

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/samples") as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert isinstance(data["samples"], list)

        # Test /api/process with an in-memory base64 image
        from dip_engine import encode_image_base64

        img, gt = _make_synthetic_crack_pair()
        payload = json.dumps({
            "image_base64": encode_image_base64(img),
            "gt_base64": encode_image_base64(gt),
            "config": {"method": "blackhat", "enhancement": "clahe"},
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/process",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            res_data = json.loads(resp.read().decode("utf-8"))
            assert res_data["summary"]["selected_method"] == "blackhat"
            assert res_data["summary"]["has_ground_truth"] is True
            assert len(res_data["comparison"]) == 4
    finally:
        server.shutdown()
        server.server_close()
