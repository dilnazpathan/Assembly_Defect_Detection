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
**Selected
