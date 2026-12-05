# Project 13: Crack Detection in Concrete Surfaces (`CrackVision DIP Studio`)

> **Course:** Digital Image Processing Lab — Creative Project Assignment (3rd Year 2nd Semester)  
> **Department:** Department of Information & Communication Engineering, University of Rajshahi  
> **Project Topic:** **Project 13 — Crack Detection in Concrete Surfaces** *(Application: Structural Inspection)*  
> **Student ID:** `2310877117` | **Submission Deadline:** October 15, 2026  
> **Tech Stack:** Python 3, OpenCV, NumPy, Matplotlib, Pillow, HTML5/CSS3/JS (Local Web UI)

---

## 1. Project Overview & Objectives (From Assignment Specification)

This project implements a complete **classical Digital Image Processing (DIP)** system (without machine-learning/deep-learning black boxes) to automatically detect, segment, highlight, and quantitatively evaluate cracks in walls, roads, and concrete surfaces for **structural inspection**.

### General Objective
To design and implement an end-to-end **Input → Processing → Output → Evaluation** DIP pipeline with an interactive GUI (`CrackVision DIP Studio`) and a reproducible CLI batch evaluator capable of handling both benchmark datasets and unseen real-world photographs.

### Specific Objectives
1. **Preprocessing & Noise Suppression:** Convert RGB concrete images to grayscale and suppress surface grain/texture noise using spatial smoothing (`Gaussian`, `Median`, or edge-preserving `Bilateral` filtering).
2. **Contrast Enhancement:** Improve crack-to-background separability under poor or uneven lighting using `CLAHE`, `Global Histogram Equalization`, or `Gamma Correction`.
3. **Edge & Structural Analysis:** Extract structural boundaries using `Canny` edge detection and `Sobel` gradient magnitude.
4. **Multi-Method Segmentation & Comparison:** Implement and compare four segmentation strategies — **Otsu Global Thresholding**, **Adaptive Gaussian Thresholding**, **Morphological Black-Hat + Otsu**, and **Hybrid (Adaptive ∩ Black-Hat)**.
5. **Morphological Refinement & Measurement:** Bridge fragmented crack segments via morphological closing, remove isolated noise via connected-component area filtering, and compute **Crack Area (%)**, **Crack Segments**, **Estimated Centerline Length (px)**, **Severity Level**, and **Accuracy / Precision / Recall / F1 / IoU** (when ground truth is available).

---

## 2. DIP Pipeline Architecture

```mermaid
flowchart LR
    A[Input Concrete Image] --> B[Grayscale Conversion]
    B --> C["Contrast Enhancement<br/>(CLAHE / HistEq / Gamma)"]
    C --> D["Noise Filtering<br/>(Gaussian / Median / Bilateral)"]
    D --> E1[Canny & Sobel Edges]
    D --> E2[Otsu Global Threshold]
    D --> E3[Adaptive Gaussian Threshold]
    D --> E4[Black-Hat Morphology + Otsu]
    E3 --> E5["Hybrid Fusion<br/>(Adaptive ∩ Black-Hat)"]
    E4 --> E5
    E2 --> F["Morphological Closing &<br/>Connected-Component Filtering"]
    E3 --> F
    E4 --> F
    E5 --> F
    F --> G["Red Crack Overlay, Bounding Boxes,<br/>Severity & Quantitative Metrics"]
```

---

## 3. Real-World Concrete Crack Analysis (Downloaded Sample)

To validate the system on an unseen real-world photograph, we downloaded a public-domain/CC-licensed concrete wall crack image from Wikimedia Commons:
- **Source:** [Wikimedia Commons — Concrete wall cracking as its steel reinforcing cracks and swells 9061.jpg](https://commons.wikimedia.org/wiki/File:Concrete_wall_cracking_as_its_steel_reinforcing_cracks_and_swells_9061.jpg)
- **Author & License:** `JonRichfield` — `CC BY-SA 3.0`
- **Original Resolution:** `4000 × 3000 px` (analyzed at `1200 × 900 px` in [samples/real_concrete_crack.jpg](samples/real_concrete_crack.jpg))

### Complete 9-Stage Contact Sheet
![Pipeline Stages Contact Sheet](docs/real_sample_analysis/14_stages_contact_sheet.png)

### Intensity Histogram & Annotated Crack Overlay
| Intensity Histogram (Raw vs CLAHE) | Final Annotated Overlay (`Hybrid`) |
| :---: | :---: |
| ![Intensity Histogram](docs/real_sample_analysis/13_histogram.png) | ![Annotated Overlay](docs/real_sample_analysis/12_annotated_overlay.png) |

### Summary of Stage Importance (Full Walkthrough in [CRACK_ANALYSIS_REPORT.md](CRACK_ANALYSIS_REPORT.md))
- **Grayscale (`02_grayscale.png`) & CLAHE (`03_enhanced_clahe.png`):** Boosts RMS contrast from **17.55** to **34.39** (~2× improvement), making hairline spalling and cracks stand out clearly against weathered concrete.
- **Canny & Sobel (`05_canny_edges.png`, `06_sobel_edges.png`):** Captures sharp structural discontinuities (`24.567%` Canny edge density) and highlights the difference between directional gradients and hysteresis-tracked edges.
- **Black-Hat Response (`07_blackhat_response.png`):** Isolates dark, narrow crack valleys while suppressing slow illumination gradients across the wall.
- **4-Method Comparison (`08`–`11`):** On this rough block wall, **Otsu** (`19.23%`) over-segments shaded mortar regions, **Adaptive** (`24.24%`, `2,663` components) picks up fine surface texture, while **Hybrid (`Adaptive ∩ Black-Hat`)** reduces false-positive background pixels to **16.19%** while preserving the main structural cracks.

> For a detailed image-by-image breakdown of all **14 output screenshots** and parameter insights, see **[CRACK_ANALYSIS_REPORT.md](CRACK_ANALYSIS_REPORT.md)**.

---

## 4. 24-Image Benchmark Evaluation

Following the assignment's dataset guideline (20–30 images), we evaluated all four segmentation methods across a deterministic **24-image synthetic concrete crack benchmark** (`dataset/images` + `dataset/ground_truth`) covering uniform lighting, shadow gradients, surface noise, hairline cracks, and branching cracks.

| Method | Images | Avg Area (%) | Avg Time (ms) | Mean Accuracy | Mean Precision | Mean Recall | **Mean F1** | **Mean IoU** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Otsu Global** | 24 | 19.70% | 19.50 | 0.8194 | 0.5644 | **0.9760** | 0.5818 | 0.5430 |
| **Adaptive Gaussian** | 24 | 24.24% | 199.13 | 0.7735 | 0.0752 | 0.9485 | 0.1373 | 0.0749 |
| **Black-Hat + Otsu** | 24 | 3.57% | **6.29** | 0.9799 | 0.9204 | 0.9378 | 0.9068 | 0.8600 |
| **Hybrid (Adaptive ∩ Black-Hat)** | 24 | 2.88% | 214.29 | **0.9866** | **0.9258** | 0.9303 | **0.9092** | **0.8637** |

| Segmentation Quality Metrics | Processing Time Comparison |
| :---: | :---: |
| ![Method Comparison](results/charts/method_comparison_metrics.png) | ![Processing Time](results/charts/processing_time_comparison.png) |

**Key Takeaway:** `Black-Hat + Otsu` is **31× faster** (`6.29 ms`) than Adaptive and achieves `0.9068` F1 by removing uneven background lighting before thresholding. Combining it with Adaptive (`Hybrid`) pushes Precision to `0.9258` and F1 to `0.9092`.

---

## 5. Quick Start (Web UI & CLI)

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 2. Launch the Interactive Web UI (`CrackVision DIP Studio`)
```powershell
python app.py
```
Opens **`http://127.0.0.1:8000`** automatically with:
- **Drag & Drop / Upload Concrete Image** (+ optional Ground-Truth Mask) & **24-Image Sample Picker**
- **Live Parameter Sliders** (Enhancement, Filter, Block Size, Constant, Morphology, Canny)
- **Interactive Before / After Split Slider** (`Annotated Overlay`, `Red Mask Overlay`, `Binary Mask`)
- **9-Stage Pipeline Viewer**, **4-Method Comparison Table**, **Live Histogram & Edge Analysis**, and **1-Click Export Stage Bundle**

### 3. Run via CLI (Batch Processing & Charts)
```powershell
# Run on a single image
python crack_detection.py --input samples\real_concrete_crack.jpg --output results_real --method hybrid

# Run full 24-image benchmark with ground truth & charts
python crack_detection.py --input dataset\images --ground-truth dataset\ground_truth --output results
```

### 4. Run Automated Verification Tests
```powershell
python -m pytest -v test_pipeline.py
```

---

## 6. Repository Structure

```text
├── app.py                        # Local Web UI server & REST API (/api/process, /api/export, /api/benchmark)
├── dip_engine.py                 # Core DIP algorithms, metrics, histograms & contact sheets
├── crack_detection.py            # CLI batch runner, benchmark generator & Matplotlib chart exporter
├── test_pipeline.py              # Automated pytest verification suite (5/5 passing)
├── requirements.txt              # Python dependencies (numpy, opencv-python, matplotlib)
├── ui/                           # Frontend assets (index.html, styles.css, app.js)
├── samples/                      # Real-world Wikimedia Commons concrete crack test image
├── docs/real_sample_analysis/    # All 14 stage screenshots for the real concrete sample
├── dataset/                      # 24-image benchmark dataset (images/ & ground_truth/)
├── results/                      # Benchmark CSVs, charts/, and per-image stage outputs
├── README.md                     # Project overview & documentation
└── CRACK_ANALYSIS_REPORT.md      # Detailed stage-by-stage visual & theoretical report guide
```

---

## 7. Limitations & Future Improvements
- **Limitations:** Classical thresholding relies on cracks being darker than surrounding concrete; dark mortar joints, oil stains, or sharp shadows can cause false positives, while very wide spalled regions may exceed the Black-Hat structuring element size.
- **Future Work:** Adaptive parameter selection based on image texture variance, crack width measurement in physical units (mm) using a reference marker, and real-time video inspection.

---

## 8. References (IEEE Style)
1. R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed. Pearson, 2018.
2. N. Otsu, "A threshold selection method from gray-level histograms," *IEEE Trans. Syst., Man, Cybern.*, vol. 9, no. 1, pp. 62–66, Jan. 1979.
3. J. Canny, "A computational approach to edge detection," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. PAMI-8, no. 6, pp. 679–698, Nov. 1986.
4. S. M. Pizer et al., "Adaptive histogram equalization and its variations," *Comput. Vis., Graph., Image Process.*, vol. 39, no. 3, pp. 355–368, 1987.
5. OpenCV Documentation, "Image Processing in OpenCV," https://docs.opencv.org/
