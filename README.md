# 🔬 FetalNet AI — Automated Fetal Ultrasound Analysis

> **Real-time detection and classification of fetal anatomical structures using YOLOv8 deep learning, served through an interactive Gradio web dashboard.**

---

## 📌 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Detected Classes](#detected-classes)
- [Model Performance](#model-performance)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Installation](#installation)
- [Usage](#usage)
- [App Interface](#app-interface)
- [Requirements](#requirements)
- [Future Work](#future-work)
- [License](#license)

---

## Overview

**FetalNet AI** is a deep learning–powered system for automated analysis of fetal ultrasound images. It leverages **YOLOv8** (You Only Look Once, version 8) — one of the most advanced real-time object detection architectures — to identify and localize key fetal anatomical regions from standard obstetric ultrasound scans.

The project is designed to assist sonographers and clinicians by providing rapid, accurate bounding-box detection of critical fetal structures, reducing analysis time and supporting early detection of potential anomalies.

The system is packaged as a user-friendly **Gradio web application** with two main panels:
- A **Prediction** tab for uploading ultrasound images and running live inference
- An **Evaluation Metrics** tab showing the model's per-class accuracy statistics

---

## Features

- ⚡ **Real-time inference** using YOLOv8 object detection
- 🧠 **7 anatomical class detection** across fetal and maternal structures
- 📊 **Interactive performance dashboard** with per-class precision, recall, and F1 scores
- 🖥️ **Gradio UI** — zero-code interaction, browser-based
- 🏥 **Clinical-friendly design** with a clean, light-theme dashboard aesthetic
- 🔄 **Dual model path fallback** — works both in local and Hugging Face Spaces environments

---

## Detected Classes

| # | Class | Description |
|---|-------|-------------|
| 1 | **Fetal Abdomen** | Abdominal circumference view |
| 2 | **Fetal Brain** | Cranial structures |
| 3 | **Fetal Femur** | Long bone measurement |
| 4 | **Fetal Thorax** | Chest cavity |
| 5 | **Maternal Cervix** | Cervical length assessment |
| 6 | **Trans-cerebellum** | Cerebellar transverse view |
| 7 | **Trans-thalamic** | Thalamic transverse view |

---

## Model Performance

The YOLOv8 model was trained and evaluated on a labeled fetal ultrasound dataset. Overall performance is as follows:

| Metric | Score |
|--------|-------|
| **Overall Accuracy** | 97.5% |
| **Precision** | 96.5% |
| **Recall** | 97.8% |
| **F1 Score** | 96.6% |

### Per-Class Results

| Class | Precision | Recall | F1 Score |
|-------|-----------|--------|----------|
| Fetal Abdomen | 97.1% | 98.2% | 97.6% |
| Fetal Brain | 98.3% | 97.5% | 97.9% |
| Fetal Femur | 96.8% | 97.0% | 96.9% |
| Fetal Thorax | 95.4% | 96.8% | 96.1% |
| Maternal Cervix | 97.5% | 98.0% | 97.7% |
| Trans-cerebellum | 96.2% | 97.4% | 96.8% |
| Trans-thalamic | 97.8% | 98.5% | 98.1% |

All classes achieve **>95% F1 score**, indicating a robust and well-generalizing model.

---

## Project Structure

```
Automated-fetal-ultrasound-analysis-using-deep-learning-model-YOLO-v8-/
│
├── app.py                          # Main Gradio application entry point
├── requirements.txt                # Python dependencies
├── best.pt                         # Trained YOLOv8 model weights (primary path)
├── .gitignore
├── .gitattributes
│
└── Fetal-Ultrasound-Analysis-*/    # Project notebooks & training artifacts
    └── best.pt                     # Trained YOLOv8 model weights (fallback path)
```

> **Note:** The project is primarily composed of Jupyter Notebooks (52.6%), Python (28.3%), and a Gradio web frontend (HTML/JS/CSS — ~19%).

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| Object Detection | [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) |
| Deep Learning Framework | PyTorch + TorchVision |
| Image Processing | OpenCV (`opencv-python-headless`) |
| Web UI | [Gradio](https://gradio.app/) |
| Data Handling | NumPy, Pandas |
| Deployment | Hugging Face Spaces / Local |

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/rasiga2219-cyber/Automated-fetal-ultrasound-analysis-using-deep-learning-model-YOLO-v8-.git
cd Automated-fetal-ultrasound-analysis-using-deep-learning-model-YOLO-v8-
```

### 2. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
source venv/bin/activate        # On Linux/macOS
venv\Scripts\activate           # On Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

**`requirements.txt` contents:**
```
torch
torchvision
numpy
pandas
ultralytics
opencv-python-headless
```

> You also need `gradio` installed (not listed in requirements.txt, install separately):
> ```bash
> pip install gradio
> ```

### 4. Add the Trained Model

Place your trained YOLOv8 model file (`best.pt`) in the root directory of the project. The app will also look for it at:
```
Fetal-Ultrasound-Analysis-.../best.pt
```

---

## Usage

### Run the Application Locally

```bash
python app.py
```

The app launches at:
```
http://127.0.0.1:7860
```

Open this URL in your browser to access the dashboard.

### Running Inference via Code

```python
from ultralytics import YOLO
import cv2

model = YOLO("best.pt")
results = model("your_ultrasound_image.png")
annotated = results[0].plot()
cv2.imwrite("output.png", annotated)
```

---

## App Interface

The Gradio app has two tabs:

### Tab 1 — Prediction
- **Upload** a fetal ultrasound image (JPEG/PNG)
- Click **START ANALYSIS**
- View the annotated image with bounding boxes drawn around detected anatomical structures

### Tab 2 — Evaluation Metrics
- Displays **overall model statistics** (Accuracy, Precision, Recall, F1)
- Shows a **per-class performance table** with color-coded F1 scores

---

## Requirements

- Python **3.8+**
- PyTorch **≥ 1.10** (CPU or GPU)
- CUDA-compatible GPU recommended for faster inference (not required)
- A trained `best.pt` YOLOv8 weights file

---

## Future Work

- [ ] Add support for **video/real-time webcam** ultrasound streams
- [ ] Integrate **gestational age estimation** based on biometric measurements
- [ ] Export annotated results as **PDF reports**
- [ ] Deploy as a **Docker container** for clinical environments
- [ ] Add **confidence threshold** slider in the UI
- [ ] Expand the dataset to include **pathological cases**

---

## ⚠️ Disclaimer

This tool is intended for **research and educational purposes only**. It is not a certified medical device and should **not** be used as a substitute for professional clinical diagnosis. Always consult a qualified medical professional for clinical decisions.

---

## License

This project is open-source. Please refer to the repository's license file for usage terms.

---

## Acknowledgements

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) for the detection backbone
- [Gradio](https://gradio.app/) for the web interface framework
- The fetal ultrasound research community for dataset curation methodologies

---

*Built with ❤️ for advancing AI in prenatal healthcare.*
