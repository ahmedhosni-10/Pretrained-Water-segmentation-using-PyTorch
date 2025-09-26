# Water Body Segmentation from Satellite Imagery

This project implements a deep learning model to accurately segment water bodies from 12-band multispectral satellite data[cite: 4, 25]. [cite_start]The solution is vital for applications like flood management and environmental monitoring.

## Technical Overview

* **Framework**: `PyTorch`
* **Model**: U-Net with a pretrained encoder (e.g., ResNet).
* **Key Library**: `segmentation-models-pytorch`
* **Input Data**: 12-channel image patches from Harmonized Sentinel-2/Landsat sources.
* **Labels**: Binary water masks indicating the presence of water.

## Core Feature

The model's initial layer is adapted to accept 12-channel input, leveraging pretrained weights while accommodating the full multispectral data.

## Evaluation

Model performance is evaluated on the water class using Intersection over Union (IoU), Precision, Recall, and F1-Score.
