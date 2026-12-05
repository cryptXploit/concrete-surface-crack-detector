# Project 13: Crack Detection in Concrete Surfaces (CrackVision DIP Studio)

**Course:** Digital Image Processing Lab (3rd Year 2nd Semester, Dept. of ICE, University of Rajshahi)  
**Student ID:** `2310877117`  
**Language:** Python 3 (OpenCV, NumPy, Matplotlib)  
**Type:** Classical Digital Image Processing (non-ML)

An end-to-end Digital Image Processing system for detecting, highlighting, and quantitatively evaluating cracks in walls, roads, and concrete surfaces—complete with an **interactive Web UI (`app.py`)**, **CLI batch runner (`crack_detection.py`)**, **24-image benchmark dataset**, and **automated evaluation charts**.

---

## Key Features & DIP Pipeline

1. **Grayscale Conversion:** Converts RGB/BGR concrete photos to single-channel intensity.
2. **Contrast Enhancement:** Supports **CLAHE** (Contrast Limited Adaptive Histogram Equalization), **Global Histogram Equalization**, and **Gamma Correction**.
3. **Noise Reduction:** Supports **Gaussian Blur**, **Median Filter**, and **Edge-Preserving Bilateral Filter**.
4. **Edge Detection:** Computes **Canny** edge maps and **Sobel** gradient magnitude for structural boundary analysis.
5. **Multi-Method Segmentation (Comparative Analysis):**
   - **Otsu Global Thresholding:** Fast baseline under uniform lighting.
   - **Adaptive Gaussian Thresholding:** Handles uneven illumination and shadows.
   - **Morphological Black-Hat + Otsu:** Enhances dark, thin crack valleys while suppressing slow illumination gradients.
   - **Hybrid (Adaptive ∩ Black-Hat):** Combines local thresholding with morphological crack response to reduce false positives.
6. **Morphological Refinement & Measurements:**
   - Morphological closing to bridge small crack gaps + connected-component area filtering (`min_area`) to remove isolated speckle noise.
   - Structural inspection metrics: **Crack Area (%)**, **Crack Segments**, **Estimated Centerline Length (px)**, **Severity Classification**, and **Processing Time (ms)**.
   - Ground-truth evaluation (when reference masks are provided): **Accuracy, Precision, Recall, F1-Score, and IoU**.

---

## Quick Start

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 2. Launch the Interactive Web UI (Recommended)
```powershell
python app.py
```
This automatically generates the 24-image benchmark dataset (if not already present) and opens **CrackVision DIP Studio** at `http://127.0.0.1:8000` with:
- Drag-and-drop image upload (+ optional ground-truth mask) & sample dataset picker
- Live parameter sliders (Enhancement, Filter, Adaptive Block Size/Constant, Morphology, Canny)
- Interactive **Before / After Split Slider**
- All 9 pipeline stages view, 4-method comparison table, live intensity histogram, and 1-click **Export Stage Bundle** & **24-Image Benchmark Runner**

### 3. CLI & Batch Evaluation Usage
Generate the 24-image benchmark dataset and run full evaluation with charts:
```powershell
python crack_detection.py --make-benchmark dataset
python crack_detection.py --input dataset\images --ground-truth dataset\ground_truth --output results
```

Run on your own image or folder of real concrete photos:
```powershell
python crack_detection.py --input path\to\wall.jpg --output results --method adaptive
```

### 4. Run Automated Tests
```powershell
python -m pytest -v test_pipeline.py
```

---

## Project Structure

- `dip_engine.py` — Core DIP pipeline (preprocessing, enhancement, filtering, edge detection, 4 segmentation methods, morphology, skeleton length, histograms, metrics).
- `crack_detection.py` — CLI tool, 24-image benchmark dataset generator, CSV exporter, and Matplotlib chart generator.
- `app.py` + `ui/` — Local Web UI server and modern interactive frontend (`index.html`, `styles.css`, `app.js`).
- `test_pipeline.py` — Automated `pytest` verification suite.
- `requirements.txt` — Python dependencies (`numpy`, `opencv-python`, `matplotlib`).
