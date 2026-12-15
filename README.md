# MaRS — Mars Surface Sediment Classifier

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Hugging%20Face-orange?style=for-the-badge&logo=huggingface)](https://huggingface.co/spaces/grishmank/Mars-Surface-Classifier)
[![Python](https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge&logo=python)](#)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20%2B-FF6F00?style=for-the-badge&logo=tensorflow)](#)

> **IRC 2025 (17th Place International) & ERC 2025 (2nd Place)**  
> End-to-end Martian terrain classification pipeline with connected **Grad-CAM** explainability, vectorized **Monte Carlo Dropout** uncertainty estimation, **Prototypical Network** few-shot learning, and out-of-distribution (OOD) anomaly detection.

---

## Architecture & Pipeline

1. **Phase 1 — Transfer Learning (`src/train.py`):** 3-stage fine-tuning of `EfficientNetB3` across 4 terrain classes (`cracked`, `gravel`, `sand`, `sedimentary`) with `albumentations` augmentation and balanced class weights.
2. **Phase 2 — Explainability & Uncertainty (`src/evaluate.py`):** Connected Grad-CAM over `top_conv`, 128-dim embedding projections (t-SNE), and vectorized Monte Carlo Dropout predictive entropy.
3. **Phase 3 — Few-Shot & OOD Detection (`src/few_shot.py`):** Prototypical Network nearest-centroid evaluation (`K = 1, 3, 5, 10, 20`) and Euclidean-distance anomaly scoring (`artifacts/prototypes.npz`).
4. **Phase 4 — Web Inference (`app.py`):** Gradio 6 application auto-downloading weights if absent locally and running real-time Grad-CAM, MC Dropout, and OOD checks on CPU.

---

## Repository Structure

```text
Mars-Surface-Classifier/
├── app.py                        # Gradio web UI entrypoint
├── requirements.txt              # Runtime dependencies (TF >= 2.20, NumPy >= 2.0, Gradio >= 6.0)
├── Dockerfile                    # Container deployment (Render, Railway, Cloud Run, HF Docker)
├── artifacts/
│   ├── class_names.json          # Version-proof class labels & input_scale metadata
│   ├── label_encoder.pkl         # Legacy scikit-learn encoder
│   └── phase3_summary.json       # Few-shot & prototype benchmark summary
├── models/                       # Local model directory (auto-downloads .keras weights on startup)
├── src/
│   ├── config.py                 # Paths, HF Hub fallback URL, metadata loading
│   ├── data.py                   # Image preprocessing, folder/prefix loaders, augmentation
│   ├── model.py                  # EfficientNetB3 builder, Grad-CAM, vectorized MC Dropout
│   ├── train.py                  # Phase 1 CLI training script
│   ├── evaluate.py               # Phase 2 CLI explainability & MC Dropout script
│   └── few_shot.py               # Phase 3 CLI prototypical & OOD script
├── notebooks/                    # Google Colab notebooks (Phases 1–4)
└── docs/
    └── EXECUTION_GUIDE.md        # Colab & local execution instructions
```

---

## Quickstart (Local)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

On first launch, `app.py` checks `models/mars_phase1_efficientnet.keras` (or the repo root) and automatically downloads the weights from Hugging Face Spaces if missing, then opens the Gradio interface at `http://localhost:7860`.

## Running the Training / Evaluation Pipeline

```bash
# Phase 1: Train / retrain with fixed [0, 255] EfficientNet scaling
python -m src.train --data-dir path/to/mars_dataset

# Phase 2: Grad-CAM, embeddings, and MC Dropout evaluation
python -m src.evaluate --test-dir path/to/mars_dataset/test

# Phase 3: Few-shot benchmarks & export artifacts/prototypes.npz for OOD detection
python -m src.few_shot --data-dir path/to/mars_dataset
```

## Deployment Options

- **Hugging Face Spaces (Gradio SDK, CPU Basic):** Push `app.py`, `requirements.txt`, `src/`, `artifacts/`, and `mars_phase1_efficientnet.keras` using `sdk: gradio`, `sdk_version: 6.20.0`, `python_version: '3.12'`, and **CPU Basic (free)** hardware (no `@spaces.GPU` needed).
- **Docker / Render / Railway / Google Cloud Run:** Build and deploy directly from the included `Dockerfile` (`PORT` / `GRADIO_SERVER_PORT` auto-detected on `0.0.0.0:7860`).
