# PeauIA: Deep Learning for Melanoma Diagnosis Support

A full-stack web application that classifies dermoscopic images of skin lesions into **7 diagnostic categories** with a fine-tuned **EfficientNet-B0**, and stores each analysis in a secure patient history.

> ⚠️ **Disclaimer**: academic prototype (end-of-year engineering project). It is **not** a medical device and does not replace the opinion of a dermatologist.

<p align="center">
  <img src="docs/images/app-result-malignant.png" alt="Diagnosis result for a malignant lesion" width="720">
</p>

## Highlights

- **3 CNN architectures compared** with transfer learning: ResNet50, DenseNet121 and EfficientNet-B0
- **EfficientNet-B0 selected**: best scores on every metric, with only ~5.3M parameters (vs 25.6M for ResNet50)
- **AUC 0.910** for melanoma detection
- **Class imbalance** handled with a weighted cross-entropy loss (`balanced` class weights)
- **Full-stack app**: FastAPI REST API, React + Tailwind interface, MySQL storage, bcrypt password hashing, user and admin roles

## Results

The models were trained on **HAM10000** and evaluated on the **ISIC 2018 (Task 3)** test set.

| Model | Accuracy | Macro F1 | Melanoma precision | Melanoma recall | Melanoma AUC |
|---|---|---|---|---|---|
| ResNet50 | 0.68 | 0.54 | 0.38 | 0.61 | 0.849 |
| DenseNet121 | 0.72 | 0.62 | 0.47 | 0.55 | 0.874 |
| **EfficientNet-B0** | **0.80** | **0.72** | **0.55** | **0.67** | **0.910** |

<p align="center">
  <img src="docs/images/roc-curves.png" alt="ROC curves for melanoma detection" width="48%">
  <img src="docs/images/confusion-efficientnet-b0.png" alt="Normalized confusion matrix of EfficientNet-B0" width="48%">
</p>

With EfficientNet-B0, nevi are recognized in 87% of cases and melanomas in 67%. The main remaining confusion is melanomas predicted as nevi (22%), the hardest distinction even for clinicians.

<details>
<summary>Confusion matrices of ResNet50 and DenseNet121</summary>

<p align="center">
  <img src="docs/images/confusion-resnet50.png" alt="Normalized confusion matrix of ResNet50" width="48%">
  <img src="docs/images/confusion-densenet121.png" alt="Normalized confusion matrix of DenseNet121" width="48%">
</p>
</details>

## Dataset

[HAM10000](https://doi.org/10.7910/DVN/DBW86T): 10,015 dermoscopic images in 7 classes.

| Code | Diagnosis | Images | Type |
|---|---|---|---|
| nv | Melanocytic nevus | 6,705 | Benign |
| mel | Melanoma | 1,113 | **Malignant** |
| bkl | Benign keratosis | 1,099 | Benign |
| bcc | Basal cell carcinoma | 514 | Malignant |
| akiec | Actinic keratosis | 327 | Pre-malignant |
| vasc | Vascular lesion | 142 | Benign |
| df | Dermatofibroma | 115 | Benign |

<p align="center">
  <img src="docs/images/class-distribution.png" alt="Class distribution of HAM10000" width="600">
</p>

Nevi make up 67% of the images and dermatofibromas only 1.1%. Without class weights, the model would be biased toward benign nevi.

## Training approach

- Images resized to 224×224, random horizontal flip for augmentation, ImageNet normalization
- Models loaded with ImageNet weights, classification head replaced by a 7-class layer
- Adam optimizer (learning rate 0.001), 15 epochs, batch size 32 (full mode)
- Cross-entropy loss weighted with scikit-learn `compute_class_weight('balanced')`
- Best checkpoint kept according to the **macro F1** on the validation set

See [`backend/src/train.py`](backend/src/train.py) and the notebooks in [`notebooks/`](notebooks/).

## The application

| Diagnosis form | Benign result |
|---|---|
| ![Diagnosis form](docs/images/app-diagnostic-form.png) | ![Benign result](docs/images/app-result-benign.png) |

| Patient history | Admin: users |
|---|---|
| ![Patient history](docs/images/app-history.png) | ![Admin dashboard](docs/images/app-admin-users.png) |

<details>
<summary>Admin: audit log</summary>

![Audit log](docs/images/app-admin-logs.png)
</details>

- **Users**: upload an image with clinical data (age, sex, lesion location), get the predicted class and a confidence score, and browse their history.
- **Admins**: list and delete users (with their images and diagnoses), inspect a patient's history and read the audit log of logins.

### Architecture

```text
React + Vite + Tailwind  ──HTTP/JSON──▶  FastAPI  ──▶  EfficientNet-B0 (PyTorch)
     (localhost:5173)                  (localhost:8000)
                                          │
                                          └──▶  MySQL (users, diagnoses, history)
```

| Endpoint | Description |
|---|---|
| `POST /register`, `POST /login` | Account creation and login (bcrypt) |
| `POST /predict` | Image + clinical data → predicted class and probability |
| `GET /history/{user_id}` | A user's past diagnoses |
| `GET /admin/users`, `DELETE /admin/users/{user_id}` | User management |
| `GET /admin/logs` | Audit log |

## Getting started

### Requirements

- Python 3.10+
- Node.js 18+
- MySQL 8
- The trained weights `best_efficientnet_b0.pth` (not stored in git because of their size), or train them yourself (see below)

### 1. Database

```bash
mysql -u root -p < backend/schema.sql
```

MySQL credentials are set in `DB_CONFIG` in `backend/src/db_auth.py`.

### 2. Backend

```bash
cd backend
python -m venv venv
venv\Scripts\activate        # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
mkdir models user_data       # put best_efficientnet_b0.pth in models/
python main.py               # API on http://localhost:8000
```

To give a user admin rights:

```sql
UPDATE pfa_melanome.users SET role = 'admin' WHERE username = 'your_username';
```

### 3. Frontend

```bash
cd frontend
npm install
npm run dev                  # app on http://localhost:5173
```

### Training the models

1. Download HAM10000 and the ISIC 2018 Task 3 test labels.
2. Set `TRAIN_PATH`, `TEST_PATH` and `IMG_DIR` at the top of `backend/src/train.py` to where you put them (defaults: `../data/raw/HAM10000_metadata`, `../data/processed/ISIC2018_Task3_Test_GroundTruth.csv`, `../data/images`).
3. Set `TEST_MODE = False` for a full run (15 epochs, batch size 32). `True` runs a quick 2-epoch check on a sample.
4. From the repository root:

```bash
python -m backend.src.train
```

The best weights of each model are saved as `best_<model_name>.pth` in `MODEL_SAVE_DIR`. Copy `best_efficientnet_b0.pth` to `backend/models/` for the API.

## Project structure

```text
backend/
├── main.py              FastAPI app: routes, model loading, inference
├── schema.sql           MySQL schema
├── requirements.txt
└── src/
    ├── model.py         CNN architectures (ResNet50, EfficientNet-B0, DenseNet121)
    ├── dataset.py       HAM10000 / ISIC data loading
    ├── train.py         training and model comparison
    ├── db_auth.py       MySQL access and bcrypt authentication
    └── utils.py
frontend/src/
├── pages/               Login, Diagnostic, History, AdminDashboard
└── api.js               Axios client
notebooks/               data exploration and comparative evaluation
docs/images/             screenshots and figures
```

## Future work

- **Explainability** with Grad-CAM heatmaps showing which areas drove the prediction
- **Multimodal model** combining the image with clinical metadata (age, sex, location)
- **Deployment** with Docker and a cloud host
