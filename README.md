# INSPECTAI – Industrial Assembly Defect Detection

An AI-powered industrial visual inspection system that detects structural defects and anomalies in assembly products using deep learning and PatchCore-based anomaly detection.

## Project Overview

INSPECTAI is a computer vision application designed to identify abnormal patterns in industrial product images. It uses a pretrained Wide ResNet50 feature extractor and a PatchCore-style anomaly detection approach to distinguish normal products from defective ones.

The project provides an interactive Streamlit dashboard where users can upload product images, perform AI-based inspections, visualize anomaly heatmaps, and review inspection history.

## Key Features

- AI-powered industrial defect detection.
- PatchCore-based anomaly detection.
- Pretrained Wide ResNet50 feature extraction.
- Image anomaly scoring and threshold-based classification.
- Anomaly heatmap generation.
- Defect localization using visual overlays.
- Interactive Streamlit dashboard.
- Inspection history and analytics.
- Anomaly score trend visualization.
- Downloadable inspection reports.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch |
| Computer Vision | OpenCV, Pillow |
| Model Architecture | Wide ResNet50, PatchCore |
| Data Processing | NumPy, Pandas |
| Visualization | Streamlit |
| Charts | Streamlit Charts |

## Model Architecture

The project follows a PatchCore-style anomaly detection pipeline.

1. **Image preprocessing:** Images are converted to RGB, resized with padding, and normalized.
2. **Feature extraction:** A pretrained Wide ResNet50 extracts visual features from intermediate network layers.
3. **Feature aggregation:** Features from layer2 and layer3 are combined to capture visual information at multiple levels.
4. **Coreset construction:** Representative normal feature vectors are selected to create a reference memory bank.
5. **Anomaly detection:** Nearest-neighbor distances are calculated between test image patches and the reference coreset.
6. **Classification:** The maximum patch anomaly score is compared against the learned decision threshold.
7. **Visualization:** Anomaly heatmaps and overlays help identify suspicious regions.

## Dataset

**Dataset:** MVTec LOCO AD  
**Selected Category:** `screw_bag`

The dataset contains normal and anomalous industrial product images, including structural and logical anomalies.

Evaluation data:
- Normal validation images: 60
- Normal test images: 122
- Structural anomaly test images: 82
- Logical anomaly test images: 137
- Total test images: 341

## Evaluation Results

The original maximum anomaly score method was the strongest among the three evaluated approaches.

| Metric | Original Method |
|---|---:|
| Accuracy | 47.21% |
| Precision | 86.79% |
| Recall | 21.00% |
| F1 Score | 33.82% |

### Method Comparison

| Metric | Original | Top 10% | Spatial |
|---|---:|---:|---:|
| Accuracy | 47.21% | 44.28% | 44.87% |
| Precision | 86.79% | 96.77% | 81.63% |
| Recall | 21.00% | 13.70% | 18.26% |
| F1 Score | 33.82% | 24.00% | 29.85% |

**Evaluation note:** These results are from the project's benchmark comparisons. The test labels were used to compare scoring methods, so these figures should not be interpreted as an untouched, independent final test estimate. The model also has limitations in detecting logical anomalies that may not have strong local visual differences.

## Application Screenshots

The application includes:
- Overview dashboard
- Image inspection workspace
- Original image and anomaly heatmap
- Defect overlay visualization
- Inspection history
- Performance trend charts
- Model information

## Project Structure

```text
Assembly_Defect_Detection/
│
├── app.py
├── Industrial_Assembly_Defect_Detection (1).ipynb
├── Final_Project_Evaluation_Report.txt
├── original_test_results.csv
├── spatial_test_results.csv
├── threshold.npy
│
├── models/
│   ├── model_config.json
│   ├── patchcore_coreset.pt
│   └── wide_resnet50_feature_extractor.pth
│
├── visualizations/
│   ├── structural_anomaly_overlay.png
│   └── successful_detection/
│       └── detected_structural_defect.png
│
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/dilnazpathan/Assembly_Defect_Detection.git
```

### 2. Navigate to the project folder

```bash
cd Assembly_Defect_Detection
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install streamlit torch torchvision numpy pandas opencv-python pillow
```

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## Future Improvements

- Improve logical anomaly detection.
- Increase defect detection recall.
- Evaluate additional industrial product categories.
- Improve localization accuracy.
- Expand the dataset for better generalization.
- Explore real-time industrial inspection integration.

## Author

**Dilnaz Pathan**

GitHub: https://github.com/dilnazpathan

## Repository

[Assembly Defect Detection – GitHub](https://github.com/dilnazpathan/Assembly_Defect_Detection)

---

*INSPECTAI – Intelligent Visual Inspection for Industrial Quality Control.*
