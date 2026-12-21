<div align="center">

# 🦴 Bone Fracture Detection on X-rays

**From raw radiographs to a live demo that runs entirely in your browser.**

Upload an X-ray, get a fracture score and a Grad-CAM heatmap showing where the model looked. Your image never leaves your device.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KamandNajari/bone-fracture-detection/blob/main/notebooks/fracture_detection_colab.ipynb)
[![Live demo](https://img.shields.io/badge/Live%20demo-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/spaces/KamandNajari/bone-fracture-detection-web)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-Runtime-005CED?logo=onnx&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)

### 👉 [Try the live demo](https://huggingface.co/spaces/KamandNajari/bone-fracture-detection-web)

</div>

> ⚠️ **Educational project. Not a medical device and not a substitute for a radiologist.** Do not use it to make clinical decisions.

---

## Table of contents

1. [Highlights](#highlights)
2. [Results](#results)
3. [Pipeline at a glance](#pipeline-at-a-glance)
4. [Step by step: what we did and why](#step-by-step-what-we-did-and-why)
5. [Tech stack](#tech-stack)
6. [Repository layout](#repository-layout)
7. [Quick start](#quick-start)
8. [API reference](#api-reference)
9. [Limitations and honest notes](#limitations-and-honest-notes)
10. [Roadmap](#roadmap)
11. [Dataset and citation](#dataset-and-citation)
12. [Author](#author)

---

## Highlights

| | |
|---|---|
| 🎯 **High sensitivity** | 92.6% of fractures in the test set are flagged (100 of 108) |
| 📈 **ROC-AUC 0.908** | on a held-out test set of 593 radiographs |
| 🔍 **Explainable** | Grad-CAM heatmaps for detected and missed cases |
| ⚡ **Fast on CPU** | about 88 ms per image with ONNX Runtime, no GPU needed |
| 🌐 **Runs in the browser** | static web demo, the image is never uploaded |
| 🐳 **Deployable** | FastAPI service with `POST /predict` and a Dockerfile |
| 🧪 **Leakage-aware** | near-duplicate images are grouped so they never straddle train and test |

---

## Results

All numbers are on the **held-out test set (593 images, 108 fractures, 485 non-fractures)**. The decision threshold was chosen on the **validation** set only, so the test set stayed untouched.

### Headline metrics

| Metric | Value | Meaning |
|---|---|---|
| ROC-AUC | **0.908** | ranking quality, independent of the threshold |
| Average precision (PR-AUC) | **0.760** | a random model would score about 0.18 (the fracture rate in the test set) |
| Decision threshold | **0.119** | tuned on validation for about 90% recall |
| Recall (sensitivity) | **92.6%** | 100 of 108 fractures found |
| Specificity | **57.5%** | 279 of 485 healthy images cleared |
| Precision | **32.7%** | of 306 images flagged, 100 truly had a fracture |
| F1 score | 0.483 | harmonic mean of precision and recall |
| Negative predictive value | **97.2%** | if the model says "no fracture", it is right 279 of 287 times |
| ONNX AUC on test | 0.908 | same as Keras, so the export is faithful |
| CPU latency | about 88 ms | one image, ONNX Runtime, CPUExecutionProvider |

### Confusion matrix (threshold 0.119)

|  | Predicted: no fracture | Predicted: fracture |
|---|---:|---:|
| **Actually no fracture** | 279 (TN) | 206 (FP) |
| **Actually fracture** | **8 (FN)** | 100 (TP) |

### Why recall is the headline metric

In a screening setting, a missed fracture (false negative) is far more costly than an extra look at a healthy image (false positive). So the threshold is pushed low to catch most fractures, and the price is paid in false alarms: at this threshold roughly two out of three flagged images are false positives. That trade-off is shown openly here instead of hidden behind an accuracy number. You can move the threshold yourself in `app/models/config.json` and `web/head.json`.

### Figures

**Evaluation curves** (ROC, precision-recall, confusion matrix):

![Evaluation curves](results/metrics.png)

**Grad-CAM** (left four: fractures that were detected, right four: fractures that were missed):

![Grad-CAM examples](results/gradcam.png)

---

## Pipeline at a glance

```mermaid
flowchart LR
    A[FracAtlas X-rays] --> B[Clean and group-aware split]
    B --> C[Preprocess 384x384 and augment]
    C --> D[EfficientNetB0 transfer learning]
    D --> E[Keras Tuner Hyperband]
    E --> F[Final training]
    F --> G[Test evaluation and threshold]
    G --> H[Grad-CAM]
    F --> I[ONNX export]
    I --> J[FastAPI and Docker]
    I --> K[In-browser demo]
```

---

## Step by step: what we did and why

### 1. Data

- **Dataset:** FracAtlas, 4,083 musculoskeletal radiographs (hands, legs, hips, shoulders) with image-level fracture labels.
- **Cleaning:** images showing metal hardware were removed, so the model cannot take the shortcut "implant means fracture". That leaves **3,984 images, 15.6% with a fracture**.

| Split | Images | Fracture rate |
|---|---:|---:|
| Train | 2,785 | 15.1% |
| Validation | 606 | 15.3% |
| Test | 593 | 18.2% |

### 2. Leakage control

The dataset has no patient IDs, so the usual patient-wise split is not possible. As the next best thing, every image gets a **perceptual hash**, images with the same hash form a group, and `StratifiedGroupKFold` assigns whole groups to train, validation or test (about 70/15/15) while keeping the fracture rate similar. A built-in assertion checks that no group appears in two splits. This reduces but cannot fully rule out leakage; see the limitations.

### 3. Preprocessing and augmentation

| Step | Choice | Reason |
|---|---|---|
| Shape | pad to a square, then resize to **384x384** | no stretching of bones; higher resolution keeps thin fracture lines visible |
| Channels | grayscale replicated to 3 channels | matches the ImageNet-pretrained backbone |
| Scaling | raw 0 to 255 values | EfficientNet normalises inside the model |
| Augmentation | horizontal flip, rotation about 15°, zoom 10%, brightness and contrast 10% | realistic variations in positioning and exposure |
| Vertical flip | off | upside-down limbs do not occur in practice |
| MixUp / CutMix | **not used** | blending images or cutting patches can erase the fracture while the label still says "fracture" |

### 4. Model

EfficientNetB0 with ImageNet weights as a feature extractor, plus a small head:

```
EfficientNetB0 (ImageNet) -> GlobalAveragePooling -> Dropout 0.2
-> Dense 64 (ReLU) -> Dropout 0.2 -> Dense 1 (sigmoid)
```

- Base layers frozen; only the **last 40 layers** are fine-tuned, and BatchNorm layers stay frozen for stable training on a small dataset.
- **Class weights** compensate for the 85/15 imbalance.
- Mixed precision (float16) on the Colab T4 GPU; the output layer stays float32.

### 5. Hyperparameter search (Keras Tuner)

Hyperband with up to 9 epochs per trial and early stopping:

| Hyperparameter | Search space | Best found |
|---|---|---|
| Learning rate | 1e-5 to 1e-3 (log) | 2.2e-4 |
| Dropout | 0.2 to 0.5 | 0.2 |
| Dense units | 64, 128, 256 | 64 |
| Unfrozen layers | 0, 20, 40, 80 | 40 |

The search objective was validation AUC (threshold independent). The best trial reached about 0.907 validation AUC.

### 6. Final training

Adam, batch size 16, up to 30 epochs, with `EarlyStopping` (patience 6 on validation AUC), `ReduceLROnPlateau` (factor 0.5) and checkpointing of the best model. Validation AUC ended around 0.89.

### 7. Evaluation and threshold tuning

The model was evaluated once on the test set. Precision, recall, F1, specificity, ROC and precision-recall curves and the confusion matrix are reported above. The threshold **0.119** is the first one on the validation ROC curve that reaches 90% recall.

### 8. Explainability (Grad-CAM)

Grad-CAM highlights the regions that most increased the fracture score. It is used to sanity-check that the model looks at bone and not at borders, text or implants, and to inspect missed fractures. Heatmaps are not proof of correct reasoning, only a debugging aid.

### 9. Export to ONNX

| Check | Result |
|---|---|
| Converter | tf2onnx, opset 17 |
| File size | about 16 MB |
| Max difference vs Keras | about 5e-5 |
| Test AUC with ONNX Runtime | 0.908 (identical) |
| Latency on CPU | about 88 ms per image |

TensorFlow is not available on a free server or in a browser, so the exported graph returns **two outputs**: the fracture probability and the last convolutional feature map. Grad-CAM is then computed from the feature map and the small dense head weights with plain numpy (server) or JavaScript (browser). The JavaScript version was verified against the numpy version.

### 10. Serving

- **FastAPI** (`app/`): `POST /predict` returns JSON, optional base64 Grad-CAM image, input validation and a 10 MB limit. A Gradio page is mounted on the same app, and a Dockerfile is included.
- **Static web demo** (`web/`): `onnxruntime-web` runs the model with WebAssembly inside the browser; preprocessing and Grad-CAM are done in JavaScript. No server, no upload, free hosting.

### 11. Deployment note

Hugging Face no longer gives free accounts CPU hardware for Docker or Gradio Spaces, so the live demo is published as a **static Space**, which stays free and permanent. The FastAPI version remains in this repo for local use or any Docker host.

---

## Tech stack

| Area | Tools |
|---|---|
| Training | TensorFlow / Keras 3, EfficientNetB0, Keras Tuner |
| Data and metrics | NumPy, pandas, scikit-learn, OpenCV, Matplotlib |
| Export and inference | tf2onnx, ONNX Runtime, onnxruntime-web |
| Backend | FastAPI, Uvicorn, Gradio, Docker |
| Frontend | plain HTML, CSS and JavaScript |
| Environment | Google Colab (T4 GPU), Hugging Face Spaces |

---

## Repository layout

```
bone-fracture-detection/
├── README.md
├── requirements.txt            # training notebook dependencies
├── .gitignore
├── notebooks/
│   └── fracture_detection_colab.ipynb   # the full workflow, no outputs
├── app/                        # FastAPI + Gradio service
│   ├── main.py
│   ├── inference.py
│   ├── requirements.txt
│   ├── Dockerfile
│   └── models/
│       ├── fracture_cam.onnx   # model with Grad-CAM feature output
│       ├── head_weights.npz    # dense head weights for Grad-CAM
│       └── config.json         # image size and decision threshold
├── web/                        # static in-browser demo (page and head weights)
│   ├── index.html
│   └── head.json
└── results/
    ├── metrics.png
    ├── gradcam.png
    └── results.json
```

---

## Quick start

### Option A: reproduce everything in Colab

1. Click the **Open in Colab** badge at the top.
2. `Runtime → Change runtime type → T4 GPU`.
3. Run the cells in order. The dataset (about 300 MB) is downloaded from figshare automatically. By default the saved best hyperparameters are used; set `RUN_SEARCH = True` to rerun the Keras Tuner search (1 to 2 hours).

### Option B: run the API locally

```bash
git clone https://github.com/KamandNajari/bone-fracture-detection.git
cd bone-fracture-detection/app

python -m venv .venv
```

Activate the virtual environment (use `python3` instead of `python` on macOS or Linux if `python` is not found):

| System | Command |
|---|---|
| macOS / Linux | `source .venv/bin/activate` |
| Windows (PowerShell) | `.venv\Scripts\Activate.ps1` |
| Windows (cmd) | `.venv\Scripts\activate.bat` |

Then install and start the server:

```bash
pip install -r requirements.txt
uvicorn main:app --port 7860
```

Open `http://localhost:7860` for the web page or `http://localhost:7860/docs` for interactive API docs.

### Option C: run with Docker

```bash
cd bone-fracture-detection/app
docker build -t fracture-api .
docker run -p 7860:7860 fracture-api
```

### Option D: use the browser demo

Open the [live demo](https://huggingface.co/spaces/KamandNajari/bone-fracture-detection-web), or host it yourself:

```bash
git lfs install
git clone https://huggingface.co/spaces/KamandNajari/bone-fracture-detection-web
cd bone-fracture-detection-web
python -m http.server 8000
```

then open `http://localhost:8000`.

---

## API reference

### `POST /predict`

| Parameter | Type | Description |
|---|---|---|
| `file` | multipart image | PNG or JPEG, up to 10 MB |
| `gradcam` | query, boolean | set `true` to include the heatmap (default `false`) |

```bash
curl -F "file=@xray.png" "http://localhost:7860/predict?gradcam=false"
```

Example response:

```json
{
  "probability": 0.9939,
  "threshold": 0.119,
  "prediction": "fracture_suspected",
  "disclaimer": "Educational demo only. Not a medical device and not a substitute for a radiologist."
}
```

With `gradcam=true` the response also contains `gradcam_png_base64`.

### `GET /health`

Returns `{"status": "ok"}`.

---

## Limitations and honest notes

- **Many false alarms.** At the chosen threshold, precision is 32.7%: about two out of three flagged images are healthy. This is the cost of high sensitivity. Raise the threshold for fewer false alarms and fewer detected fractures.
- **Still misses some fractures.** 8 of 108 fractures were missed on the test set.
- **No patient IDs.** Grouping by image hash cannot guarantee that images of the same patient stay in one split, so the reported scores may be slightly optimistic.
- **Single source.** FracAtlas comes from three hospitals in Bangladesh; other scanners, protocols and populations are untested.
- **Limited body regions.** Training covers hands, legs, hips and shoulders. Other regions (for example knees or spine) can produce unreliable output, and Grad-CAM there may point at irrelevant areas.
- **Image-level labels only.** The model classifies the whole image; it does not localise fractures.
- **Small test set.** 593 images (about 108 fractures), so every metric carries noticeable uncertainty. Confidence intervals were not computed.
- **Not clinically validated.** No prospective or external validation was performed.

---

## Roadmap

- [ ] Add confidence intervals (bootstrap) to all test metrics
- [ ] Compare with ConvNeXt-Tiny and a small ensemble
- [ ] Evaluate on an external dataset
- [ ] Use the bounding-box annotations in FracAtlas for localisation
- [ ] Calibrate probabilities (for example temperature scaling)

---

## Dataset and citation

**FracAtlas**: Abedeen, I., et al. *FracAtlas: A Dataset for Fracture Classification, Localization and Segmentation of Musculoskeletal Radiographs.* Scientific Data, 2023. Please read the dataset page for its license and cite the paper if you reuse the data. The dataset itself is not redistributed in this repository.

---

## Author

**Kamand Najari**

· [GitHub @KamandNajari](https://github.com/KamandNajari) 
· [LinkedIn](https://www.linkedin.com/in/kamandnajari)


Thank you for stopping by 👾🤍✨️
