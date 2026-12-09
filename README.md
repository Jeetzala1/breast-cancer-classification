## Assessment Completion Checklist

| Task | Implementation | Evidence |
|---|---|---|
| Task 1 - Data Exploration (15 marks) | Completed | [Training Output](training_output.txt), [Figures](figures/) |
| Task 2 - Preprocessing (10 marks) | Completed | [Training Code](train.py) |
| Task 3 - Model Development (15 marks) | Completed | [Model Comparison](figures/model_comparison.png), [Metrics](metrics.json) |
| Task 4 - Evaluation (15 marks) | Completed | [Confusion Matrix](figures/confusion_matrix.png), [Metrics](metrics.json) |
| Task 5 - Inference (10 marks) | Implemented | [Prediction Script](predict.py), [Saved Model](model.joblib), [Example Input](example_input.json) |
| Task 6 - Documentation (5 marks) | Completed | [Dependencies](requirements.txt), README |
| Special Reasoning Question | Completed | See error analysis section below |
| FastAPI Bonus (5 marks) | Successfully tested locally | [API Code](app.py), [API Screenshot](screenshots/fastapi_success.png) |

All six mandatory tasks and the optional FastAPI endpoint
have been implemented.

Training, prediction and successful HTTP 200 API responses
have been reproduced locally.


# Breast Cancer Classification — Set A

**Jeet Zala | AI/ML Engineer Technical Assessment**

A reproducible binary classification project using the Wisconsin Diagnostic Breast Cancer dataset, Scikit-learn pipelines and FastAPI. Educational recruitment exercise; not a clinical diagnosis tool.

| Test accuracy | Malignant recall | Malignant F1 | Selected model |
|---:|---:|---:|---|
| 98.25% | 97.62% | 97.62% | Logistic Regression |

## Project workflow

```mermaid
flowchart TD
 A[Load public dataset] --> B[Explore and check data]
 B --> C[Stratified 80/20 split]
 C --> D[Training: 5-fold stratified CV]
 C --> E[Held-out test set]
 D --> F[Select by malignant recall]
 F --> G[Fit final pipeline]
 G --> H[Final evaluation]
 E --> H
 G --> I[Joblib model]
 I --> J[CLI and FastAPI prediction]
```

## Repository contents

| File | Purpose |
|---|---|
| `train.py` | EDA, training, validation, evaluation and plots |
| `predict.py` | Validated command-line inference |
| `app.py` | FastAPI POST /predict endpoint |
| `model.joblib` | Fitted preprocessing and classifier |
| `feature_order.json` | Required input feature order |
| `example_input.json` | Example array of 30 values |
| `metrics.json` | Machine-readable evaluation results |
| `training_output.txt` | Recorded training output |
| `figures/` | Generated evaluation images |
| `requirements.txt` | Pinned Python dependencies |

## Setup and execution
Python 3.10+; CPU sufficient. From this directory:
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
python predict.py example_input.json
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000/docs for the optional API. POST /predict accepts an object with a `features` array containing the 30 values from example_input.json in the exact order in feature_order.json. The CLI accepts the array directly in a JSON file. Missing, non-numeric, non-finite and wrong-count values are rejected. Only load trusted joblib files. Re-train using the pinned dependencies if needed.

## 1. Exploration
Source: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html
The dataset has 569 rows, 30 features and one target (0 malignant, 1 benign). There are zero missing values and zero duplicate rows; drop_duplicates is a defensive check and removes nothing. training_output.txt contains the first ten rows, dimensions, descriptive statistics, labels and missing-value counts. Figures contain the training class distribution and correlation heatmap.

Two observations: (1) the training set has 285 benign and 170 malignant samples, so a majority-only classifier can achieve about 63% accuracy without detecting any cancer. (2) the five largest absolute training correlations with the target are worst concave points (0.798), worst perimeter (0.783), mean concave points (0.780), worst radius (0.776), and mean perimeter (0.745). Their signed correlations are negative because malignant is encoded as zero. These are univariate associations, not causal effects or independent feature importance. All 30 features are retained.

### Class distribution (training set)

![Training class distribution](figures/class_distribution.png)

### Feature correlation heatmap

![Feature correlation heatmap](figures/correlation_heatmap.png)

## 2. Preprocessing
Stratified 80/20 split, random_state=42: 455 training and 114 test records. Logistic regression uses StandardScaler inside its pipeline, fitted separately in each CV training fold. Trees and dummy baseline do not need scaling. The test set is reserved for final evaluation.

## 3. Development
The supplied PDF does not name the two required classifiers; Logistic Regression and Random Forest were chosen as complementary linear and nonlinear approaches. DummyClassifier uses the most frequent label. Five-fold StratifiedKFold with shuffle=True and random_state=42 compares models on training data only. No hyperparameter search was performed.

| Model | CV accuracy | CV malignant recall | CV malignant precision | CV malignant F1 |
|---|---:|---:|---:|---:|
| Dummy | 62.64% | 0% | 0% | 0% |
| Logistic Regression | 97.80% | 96.47% | 97.70% | 97.03% |
| Random Forest | 96.26% | 95.29% | 94.93% | 95.03% |

Select the highest mean malignant recall, breaking ties by malignant precision. Logistic Regression wins and is refitted on all training data. The test set does not determine the winner.

### Cross-validation comparison

![Model comparison](figures/model_comparison.png)

## 4. Final evaluation
Accuracy 112/114 = 98.25%. Treat malignant (0) as the positive class: precision 41/42 = 97.62%, recall 41/42 = 97.62%, F1 = 97.62%. Confusion matrix rows are actual and columns predicted, both ordered malignant then benign: [[41,1],[1,71]]. One malignant case was predicted benign, and one benign case was predicted malignant. The missed malignant case is especially concerning because it could delay follow-up. Accuracy alone hides minority-class errors.

### Confusion matrix

![Confusion matrix](figures/confusion_matrix.png)

| Actual / Predicted | Malignant | Benign |
|---|---:|---:|
| Malignant | 41 | 1 |
| Benign | 1 | 71 |

### Special reasoning question
Lowering the malignant probability threshold generally increases or maintains malignant recall but also increases or maintains benign false alarms. Monitor malignant recall, benign specificity, false alarm count, precision and precision-recall curves. Choose a threshold using out-of-fold training probabilities and an explicit error-cost policy, not the held-out test set. This implementation uses the default decision threshold; no threshold tuning was performed. Probabilities are model estimates, not clinically validated risk scores.

## 5. Inference
model.joblib contains the fitted scaler and classifier. predict.py validates the input and returns both class probabilities and the predicted label. example_input.json is a public dataset training example, not a private medical record. app.py provides the optional FastAPI endpoint.

### FastAPI demonstration

Open `/docs`, expand POST `/predict`, click Try it out, paste the following request and click Execute.

```json
{
  "features": [
    10.32,
    16.35,
    65.31,
    324.9,
    0.09434,
    0.04994,
    0.01012,
    0.005495,
    0.1885,
    0.06201,
    0.2104,
    0.967,
    1.356,
    12.97,
    0.007086,
    0.007247,
    0.01012,
    0.005495,
    0.0156,
    0.002606,
    11.25,
    21.77,
    71.12,
    384.9,
    0.1285,
    0.08842,
    0.04384,
    0.02381,
    0.2681,
    0.07399
  ]
}
```

Observed HTTP 200 response from the candidate’s local run:

```json
{
  "label": 1,
  "class": "benign",
  "probabilities": {
    "malignant": 4.921112352285206e-05,
    "benign": 0.9999507888764771
  }
}
```

The CLI returned the same class and probabilities. A raw array sent to the API returned HTTP 422, as expected; the API requires an object with a `features` field. To test validation further, try 29 values, a null value or a non-numeric string.

If port 8000 is unavailable, run `python -m uvicorn app:app --port 8001` and open http://127.0.0.1:8001/docs.

## 6. Limitations and integrity
Small benchmark dataset, one held-out split, no external validation or clinical calibration; generalization to different populations is unknown. Not suitable for real medical decisions. Source code, documentation and project packaging were generated with substantive ChatGPT assistance, and training and CLI validation were executed in the assistant environment. The candidate should review and understand the implementation before submission. The candidate subsequently reran training and CLI inference locally and demonstrated a successful HTTP 200 API prediction.

## FastAPI Prediction Demonstration

The prediction endpoint successfully returns HTTP 200 with the predicted class and probability scores.

![FastAPI Prediction](screenshots/fastapi_success.png)

