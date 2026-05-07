# Pixels to Policy: Multi-Modal AI Framework for Proactive Waste Management

> **An end-to-end automated pipeline that turns waste images into actionable policy — using YOLOv8s for detection, LSTM for forecasting, and Zephyr-7B LLM for generating context-aware waste management strategies.**

---

## The Problem

Over 2 billion people lack access to basic waste collection, and municipalities spend 20–50% of their budgets on ineffective waste operations. Yet existing systems are reactive — they wait for problems to escalate before responding, rely on static generalised rules, and operate in silos: detection happens separately from forecasting, which happens separately from policy. None of these stages talk to each other, and none work reliably in data-scarce rural regions. By 2050, global waste is projected to hit 3.4 billion tons annually. The tools to address this crisis at scale simply don't exist yet.

## The Solution

A single automated pipeline that chains three AI models together: waste images are classified in real time, their metadata feeds an LSTM that forecasts regional waste trends, and those forecasts drive a transformer LLM that generates and scores tailored, actionable waste management policies — all without requiring pre-existing historical datasets, making it deployable anywhere.

---

## Tech Stack

| Component | Technology |
|---|---|
| Waste Classification | YOLOv8s (Ultralytics) |
| Trend Forecasting | LSTM (TensorFlow/Keras) |
| Policy Generation | Zephyr-7B-Beta (HuggingFace, DPO-aligned) |
| Policy Scoring | Sentence-BERT (SBERT) semantic similarity |
| Data Processing | Python, Pandas, NumPy, OpenCV |
| Environment | Google Colab + Google Drive |

---

## Pipeline Architecture

```
Waste Images + Metadata (lat, long, timestamp)
        │
        ▼
YOLOv8s — Real-time waste classification (29 categories)
        │  outputs: bounding boxes, class labels, confidence scores
        ▼
Spatio-Temporal Dataset — YOLO results + metadata merged
        │  features: place_type, season, day-of-week, per-class daily counts
        ▼
LSTM — Regional waste generation forecasting (7-day sliding window)
        │  outputs: next-day waste volume per category, quantile-binned
        ▼
Zephyr-7B — Context-aware policy generation
        │  inputs: forecasted volumes, region type, constraints
        ▼
SBERT Scoring — Policies ranked on 5 dimensions
        outputs: Top 3 policies per location, ready for municipal use
```

---

## Model Performance

### YOLOv8s (Waste Classification)
| Metric | Score |
|---|---|
| Mean Precision | 0.299 |
| Mean Recall | 0.344 |
| mAP@0.5 | 0.269 |
| mAP@0.5:0.95 | 0.210 |
| Best Class (Garbage Bag AP@0.5) | 0.73 |

### LSTM (Forecasting)
- Captures daily, weekly, and seasonal patterns reliably for high-frequency waste types
- Quantile binning preserves low-volume class signals (avoids zeroing out rare waste types)
- Food Container & Cigarette: RMSE ≈ 0.10 / MAE ≈ 0.04 (best performing)

### Zephyr-7B Policy Scoring (0–1 per dimension)

| Location | Relevance | Actionability | Innovation | Final Score |
|---|---|---|---|---|
| Park | ~0.73 | ~0.57 | ~0.55 | ~0.528 |
| Hotel | ~0.47 | ~0.43 | ~0.62 | ~0.441 |
| College | ~0.39 | ~0.49 | >0.55 | ~0.434 |

Policies scored across: **Relevance, Specificity, Actionability, Completeness, Innovation**

---

## Dataset

- **Image Dataset:** [Kaggle Trash Detection v35](https://www.kaggle.com/datasets/ahnaftahmeed/trash-detection-image-dataset) — 4,000+ YOLO-annotated images across 29 waste categories
- **Spatio-Temporal Dataset:** Curated by merging YOLOv8s classification outputs with image metadata (date, time, lat, long, place_type, season) — no external time-series data required
- **Locations modelled:** Hotel, Park, College

> The image dataset is not included in this repository. Download from Kaggle and place in the expected Google Drive directory structure before running the notebook.

---

## Getting Started

### Prerequisites

```bash
pip install ultralytics tensorflow keras transformers sentence-transformers pandas numpy opencv-python matplotlib pyyaml
```

### Running the Pipeline

1. Download the Kaggle trash detection dataset and upload to Google Drive
2. Open `Pixels_to_Policy__Waste_Management__Code.ipynb` in Google Colab
3. Mount Google Drive and update the dataset path in the config cell
4. Run all cells sequentially — the pipeline executes in order: preprocessing → YOLOv8s → LSTM → Zephyr → scoring

---

## SDG Alignment

This framework directly supports:
- **SDG 11** — Sustainable Cities and Communities
- **SDG 12** — Responsible Consumption and Production

---
