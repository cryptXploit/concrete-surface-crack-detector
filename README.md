<div align="center">

<img src="docs/assets/banner.svg" alt="CrackVision DIP Studio Banner" width="100%" />

<br/><br/>

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.26%2B-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-3.8%2B-11557C?style=for-the-badge)](https://matplotlib.org/)
[![Tests](https://img.shields.io/badge/Pytest-5%2F5%20Passing-10B981?style=for-the-badge&logo=pytest&logoColor=white)](test_pipeline.py)

**An Explainable, Classical Digital Image Processing System & Interactive Studio for Structural Concrete Crack Inspection**

[The Story](#-the-story-why-crackvision) •
[Architecture & System Design](#-system-architecture--design) •
[Working Procedure](#-working-procedure-life-of-a-pixel) •
[Real-World Case Study](#-real-world-case-study-wikimedia-concrete-wall) •
[24-Image Benchmark](#-24-image-benchmark-evaluation) •
[Quick Start](#-quick-start)

</div>

---

## 📖 The Story: Why CrackVision?

Every bridge pier, building column, and concrete pavement silently tells a story of stress, weathering, and time. Long before a structure fails, **hairline cracks** appear on its surface—narrow, dark, branching lines often hidden behind uneven shadows, surface dust, and rough concrete aggregate.

Traditionally, civil inspectors walk along walls with flashlights and clipboards, squinting to judge whether a crack is harmless or structural. In recent years, deep-learning models have entered the picture, yet they often behave like opaque black boxes—requiring thousands of labeled photos and offering little intuition when they miss a crack under harsh sunlight.

**CrackVision DIP Studio** takes a different, transparent path. Built for **Project 13: Crack Detection in Concrete Surfaces** *(Digital Image Processing Lab, 3rd Year 2nd Semester, Dept. of Information & Communication Engineering, University of Rajshahi)*, this system proves how **classical, mathematically interpretable Digital Image Processing** can transform a noisy smartphone photo into an actionable structural inspection report—in milliseconds, with every intermediate step visible to the human eye.

<details>
<summary>🎓 <strong>Academic & Assignment Specification (Click to expand)</strong></summary>

| Field | Details |
| :--- | :--- |
| **Course** | Digital Image Processing Lab — Creative Project Assignment (3rd Year 2nd Semester) |
| **Department & University** | Department of Information & Communication Engineering, University of Rajshahi |
| **Assigned Topic** | **Project 13: Crack Detection in Concrete Surfaces** *(Application: Structural Inspection)* |
| **Student ID** | `2310877117` |
| **Submission Deadline** | October 15, 2026 |
| **Core Mandate** | Complete `Input → Processing → Output → Evaluation` workflow, ≥ 3 significant DIP operations, multi-algorithm comparison, 20–30 image dataset evaluation, and usable GUI/application |

</details>

---

## ⚙️ System Architecture & Design

**CrackVision** is architected as a clean, 4-layer modular system where the **Web UI** and **CLI Batch Evaluator** share the exact same **DIP Core Engine**—ensuring zero logic duplication and 100% reproducible results between live demos and report figures.

<div align="center">
  <img src="docs/assets/pipeline_flow.svg" alt="Animated DIP Pipeline Flow" width="100%" />
</div>

### Layered Component Architecture

```mermaid
flowchart TB
    subgraph UI["🖥️ Presentation Layer (ui/)"]
        U1["index.html + styles.css<br/>Dark-Slate Engineering Dashboard"]
        U2["app.js<br/>Drag-Drop, Split Slider, Live Sliders, Charts"]
    end

    subgraph API["🌐 Application & Server Layer (app.py)"]
        A1["ThreadingHTTPServer (127.0.0.1:8000)"]
        A2["/api/process · /api/export · /api/benchmark · /api/samples"]
        A3["EXIF-Aware Decoder & 1200px UI Resizer"]
    end

    subgraph CORE["🧠 Core DIP Engine (dip_engine.py)"]
        C1["Preprocessing: Grayscale + CLAHE / HistEq / Gamma"]
        C2["Filtering: Gaussian / Median / Bilateral"]
        C3["Edges: Canny Hysteresis + Sobel Gradient"]
        C4["Segmentation: Otsu · Adaptive · Black-Hat · Hybrid"]
        C5["Post-Processing: Morphology + Connected Components + Skeleton Length"]
    end

    subgraph CLI["📊 Batch & Evaluation Layer (crack_detection.py)"]
        B1["24-Image Benchmark Generator (dataset/)"]
        B2["CSV Exporter (comparison.csv, summary_metrics.csv)"]
        B3["Matplotlib Chart Generator (results/charts/)"]
    end

    UI <-->|"JSON + Base64"| API
    API --> CORE
    CLI --> CORE
```

---

## 🔬 Working Procedure: Life of a Pixel

When you drop a concrete photograph into **CrackVision DIP Studio**, it goes through six purposeful transformations:

| Step | Operation | Why It Exists (Human Intuition) | Key Parameters |
| :---: | :--- | :--- | :--- |
| **1** | **Grayscale Conversion** | Cracks are defined by *darkness*, not color. Dropping RGB to 1 luminance channel cuts computation 3×. | `cv2.COLOR_BGR2GRAY` |
| **2** | **Contrast Enhancement** | Shadows and weathered concrete hide thin cracks. **CLAHE** boosts local contrast tile-by-tile without blowing out bright regions. | `clipLimit=2.5`, `tileGrid=8×8` |
| **3** | **Spatial Smoothing** | Concrete aggregate creates grainy speckles. **Gaussian / Median / Bilateral** filtering calms micro-noise before edge/threshold steps. | `kernel=3×3` (odd) |
| **4** | **Edge Mapping** | **Canny** & **Sobel** reveal sharp intensity jumps, showing both crack boundaries and surface texture density. | `low=50`, `high=150` |
| **5** | **4-Way Segmentation** | Four algorithms compete: **Otsu** (global), **Adaptive** (local window), **Black-Hat + Otsu** (valley extractor), and **Hybrid** (`Adaptive ∩ Black-Hat`). | `block=35`, `C=7`, `bh=15` |
| **6** | **Morphology & Metrics** | **Closing** reconnects broken crack tips; **Connected Components** removes tiny noise blobs; **Thinning** estimates centerline length & severity. | `morph=3×3`, `min_area=15–25` |

---

## 🌍 Real-World Case Study: Wikimedia Concrete Wall

To stress-test the pipeline beyond synthetic images, we downloaded a real, high-resolution (`4000 × 3000 px`) photograph of a cracking reinforced concrete wall from Wikimedia Commons and ran it through **CrackVision**.

> **Image Attribution:** [`Concrete wall cracking as its steel reinforcing cracks and swells 9061.jpg`](https://commons.wikimedia.org/wiki/File:Concrete_wall_cracking_as_its_steel_reinforcing_cracks_and_swells_9061.jpg) by **JonRichfield** ([CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/deed.en)) · Stored locally at [`samples/real_concrete_crack.jpg`](samples/real_concrete_crack.jpg)

### 9-Stage Visual Inspection Grid
<div align="center">
  <img src="docs/real_sample_analysis/14_stages_contact_sheet.png" alt="Real Concrete Crack 9-Stage Contact Sheet" width="100%" />
</div>

### Intensity Distribution & Final Structural Overlay
| Intensity Histogram (Raw vs CLAHE) | Final Annotated Overlay (`Hybrid`) |
| :---: | :---: |
| <img src="docs/real_sample_analysis/13_histogram.png" alt="Intensity Histogram" width="100%" /> | <img src="docs/real_sample_analysis/12_annotated_overlay.png" alt="Final Annotated Overlay" width="100%" /> |

### What the Numbers & Visuals Tell Us
- **2× Contrast Boost:** CLAHE doubled the image's RMS contrast from **`17.55`** to **`34.39`**, pulling hairline spalling out of the dull gray background.
- **Why Otsu Struggles on Real Walls:** Otsu (`19.23%` foreground) treats the entire shadowed upper-right block face as a crack because it uses a single global threshold.
- **Why Hybrid Wins:** Adaptive thresholding (`24.24%`, `2,663` components) catches fine pores, whereas **Black-Hat** (`18.74%`) targets narrow dark valleys. Intersecting them in **Hybrid** (`16.19%`, `1,809` components) suppresses background texture while preserving the structural fracture.

> 📄 **Want the full 14-image breakdown?** Read **[CRACK_ANALYSIS_REPORT.md](CRACK_ANALYSIS_REPORT.md)** for every individual stage screenshot, mathematical equation, and viva discussion!

---

## 📊 24-Image Benchmark Evaluation

Following the assignment's 20–30 image guideline, we built a deterministic **24-image benchmark** (`dataset/images` + `dataset/ground_truth`) spanning uniform lighting, harsh shadow gradients, high aggregate noise, hairline cracks, and branching fractures.

| Method | Images | Avg Area (%) | Avg Time (ms) | Accuracy | Precision | Recall | **Mean F1** | **Mean IoU** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Otsu Global** | 24 | 19.70% | 19.50 | 0.8194 | 0.5644 | **0.9760** | 0.5818 | 0.5430 |
| **Adaptive Gaussian** | 24 | 24.24% | 199.13 | 0.7735 | 0.0752 | 0.9485 | 0.1373 | 0.0749 |
| **Black-Hat + Otsu** | 24 | 3.57% | **6.29** | 0.9799 | 0.9204 | 0.9378 | 0.9068 | 0.8600 |
| **Hybrid (`Adaptive ∩ Black-Hat`)** | 24 | 2.88% | 214.29 | **0.9866** | **0.9258** | 0.9303 | **0.9092** | **0.8637** |

| Segmentation Metrics Comparison | Processing Time Comparison |
| :---: | :---: |
| <img src="results/charts/method_comparison_metrics.png" alt="Metrics Comparison Chart" width="100%" /> | <img src="results/charts/processing_time_comparison.png" alt="Processing Time Chart" width="100%" /> |

---

## 🚀 Quick Start

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 2. Launch the Interactive Web UI (`CrackVision DIP Studio`)
```powershell
python app.py
```
Your browser will open **`http://127.0.0.1:8000`** automatically with:
- 📤 **Upload Concrete Image** (drag-and-drop or file picker) + **24-Image Sample Selector**
- 🎚️ **Live Parameter Sliders** with instant visual feedback
- ↔️ **Interactive Before / After Split Slider** (`Annotated Overlay`, `Red Mask Overlay`, `Binary Mask`)
- 📈 **Live Histograms, 9-Stage Grid, 4-Method Comparison Table & 1-Click Export**

### 3. Run via CLI or Verify with Pytest
```powershell
# Analyze any unseen concrete photo via CLI
python crack_detection.py --input samples\real_concrete_crack.jpg --output results_real --method hybrid

# Run the full 24-image benchmark & regenerate charts
python crack_detection.py --input dataset\images --ground-truth dataset\ground_truth --output results

# Run the automated test suite (5/5 tests)
python -m pytest -v test_pipeline.py
```

---

## 📁 Project Structure

```text
├── app.py                        # Local Web UI server & REST API
├── dip_engine.py                 # Core DIP pipeline, metrics, histograms & contact sheets
├── crack_detection.py            # CLI batch runner, 24-image generator & chart exporter
├── test_pipeline.py              # Automated pytest verification suite
├── requirements.txt              # Python dependencies
├── ui/                           # Frontend (index.html, styles.css, app.js)
├── samples/                      # Real-world Wikimedia Commons concrete crack image
├── docs/
│   ├── assets/                   # Animated SVG banner & pipeline flow graphics
│   └── real_sample_analysis/     # All 14 stage outputs for the real-world sample
├── dataset/                      # 24-image benchmark dataset (images/ & ground_truth/)
├── results/                      # Benchmark CSVs, charts/, and per-image stage outputs
├── README.md                     # Project overview & storytelling documentation
└── CRACK_ANALYSIS_REPORT.md      # Deep-dive stage-by-stage report & viva guide
```

---

## ⚠️ Limitations & Future Scope
- **Current Limitations:** Classical intensity/valley methods assume cracks are darker than the surrounding concrete; dark masonry mortar joints, oil stains, or sharp cast shadows can trigger false positives.
- **Future Enhancements:** Automatic parameter tuning from local texture variance, physical millimeter calibration using a reference marker, and real-time camera/drone video stream inspection.

---

## 📚 References (IEEE Style)
1. R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed. Pearson, 2018.
2. N. Otsu, "A threshold selection method from gray-level histograms," *IEEE Trans. Syst., Man, Cybern.*, vol. 9, no. 1, pp. 62–66, Jan. 1979.
3. J. Canny, "A computational approach to edge detection," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. PAMI-8, no. 6, pp. 679–698, Nov. 1986.
4. S. M. Pizer et al., "Adaptive histogram equalization and its variations," *Comput. Vis., Graph., Image Process.*, vol. 39, no. 3, pp. 355–368, 1987.
5. OpenCV Documentation, "Image Processing in OpenCV," https://docs.opencv.org/
