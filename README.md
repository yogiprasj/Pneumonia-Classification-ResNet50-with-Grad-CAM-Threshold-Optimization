# Pneumonia Classification with ResNet50, Grad-CAM & Threshold Optimization

An AI-powered web-based pneumonia detection system for chest X-ray analysis using ResNet50 Transfer Learning, Threshold Optimization, and Grad-CAM Explainability.

This project was developed as an undergraduate thesis project in Information Systems, focusing on medical image classification and explainable healthcare AI.

---

# Features

- Pneumonia detection from Chest X-Ray images
- ResNet50 Transfer Learning architecture
- Fine-tuning deep learning pipeline
- Threshold Optimization using ROC Curve and Youden Index
- Grad-CAM explainability visualization
- Streamlit interactive dashboard
- Clean modular software architecture
- AI-powered clinical decision support interface
- Confidence probability scoring
- Modern healthcare-inspired UI

---

# Model Architecture

This project uses:

- ResNet50
- ImageNet pretrained weights
- Transfer Learning
- Two-phase training strategy:
  - Phase 1 → Frozen base model
  - Phase 2 → Fine-tuning
- Binary Classification:
  - Pneumonia
  - Normal

---

# Model Performance

| Metric | Score |
|---|---|
| Accuracy | ~93% |
| AUC-ROC | ~0.9727 |
| PR-AUC | ~0.9686 |
| Pneumonia Recall | ~91% |
| Optimal Threshold | ~0.3223 |

---

# Threshold Optimization

Instead of using the default threshold (`0.5`), this project implements:

- ROC Curve Analysis
- Youden Index Optimization

This approach improves pneumonia sensitivity and reduces false negative risk in healthcare screening scenarios.

---

# Explainable AI (Grad-CAM)

The system includes Grad-CAM visualization to improve model interpretability.

Grad-CAM highlights spatial regions in the chest X-ray image that contribute most to the AI model's prediction decision.

This helps reduce the black-box nature of deep learning models in medical imaging applications.

---

# Dashboard Preview

## Main Dashboard

- Upload Chest X-Ray
- AI probability scoring
- Clinical recommendation system
- Modern healthcare dashboard UI

## Grad-CAM Visualization

- Heatmap overlay
- AI attention localization
- Explainable prediction visualization

---

# Project Structure

```bash
CLASSIFICATION-PNEUMONIA-APP/
│
├── assets/
│   └── logo.png
│
├── notebooks/
│   └── Pneumonia_RSNA_Classification_ResNet50.ipynb
│
├── utils/
│   ├── preprocessing.py
│   └── prediction.py
│
├── app.py
├── phase2_best.keras
├── threshold.txt
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

---

# Installation

Clone repository:

```bash
git clone https://github.com/yogiprasj/Pneumonia-Classification-ResNet50-with-Grad-CAM-Threshold-Optimization.git
```

Move into project directory:

```bash
cd Pneumonia-Classification-ResNet50-with-Grad-CAM-Threshold-Optimization
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# Run Application

Run Streamlit app locally:

```bash
streamlit run app.py
```

Open browser:

```bash
http://localhost:8501
```

---

# Technologies Used

- Python
- TensorFlow / Keras
- ResNet50
- Streamlit
- OpenCV
- NumPy
- Plotly
- Grad-CAM
- Git LFS

---

# Dataset

Dataset used:

RSNA Pneumonia Detection Challenge Dataset

Dataset preprocessing includes:

- Patient-level splitting
- Class filtering
- Data cleaning
- Binary relabeling

---

# Clinical Disclaimer

This system is intended for educational and research purposes only.

This application is designed as a clinical decision support prototype and does NOT replace professional medical diagnosis from certified healthcare professionals.

---

# Author

Muhammad Yogi Prasojo  
Information Systems Student  
Universitas Gunadarma

---

# Future Improvements

- Multi-class pneumonia classification
- Docker deployment
- HuggingFace deployment
- PDF report export
- Real-time cloud inference
- Mobile optimization
- Explainable AI enhancement
- Model quantization and optimization

---

# License

This project is licensed under the MIT License.

---

# Acknowledgements

- TensorFlow
- Streamlit
- RSNA Dataset
- Keras Applications
- OpenCV Community
- Medical Imaging Research Community
