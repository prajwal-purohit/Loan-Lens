<div align="center">

# LoanLens

**An end-to-end machine learning portfolio project for simulated loan predictions.**

[![Live demo](https://img.shields.io/badge/Live%20Demo-LoanLens-007AFF?style=for-the-badge)](https://prajwal-loanlens.vercel.app/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8.0-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

[Try a prediction](https://prajwal-loanlens.vercel.app/prediction) · [Model details](https://prajwal-loanlens.vercel.app/insights) · [Training notebooks](source/)

</div>

## Overview

LoanLens demonstrates the complete journey from a historical dataset to a trained,
evaluated, and deployed classifier. It combines reproducible model training, a lightweight
FastAPI backend, browser-local inference, and a responsive user interface with an AMOLED-black
dark theme. The prediction workspace is intentionally separate from model diagnostics.

> **Research demonstration only.** Use fictional inputs. LoanLens predicts historical
> class labels; it does not assess creditworthiness or make real lending decisions.

## Key features

- **Prediction-first interface** with straightforward inputs, a simulated outcome, and a signed prediction score.
- **Technical model dashboard** with accuracy, precision, recall, F1, a confusion matrix, and the preprocessing pipeline.
- **Browser-local inference:** fitted coefficients are downloaded once, so predictions do not require a per-request API round trip.
- **Clean shareable routes**, session-only history, and responsive light/AMOLED themes.
- **Reproducible training** with a fitted scikit-learn pipeline, Jupyter notebooks, and automated API tests.

## Model performance

The current model is regularized logistic regression (C = 0.05), selected from five algorithm
families using stratified five-fold cross-validation on 491 training records.
Missing-value imputation, categorical encoding, and numeric scaling are fitted within
each training fold. Gender and marital status are excluded.

| Held-out metric | Original SVM | Logistic regression |
| :--- | ---: | ---: |
| Accuracy | 76.42% | **78.86%** |
| Balanced accuracy | 68.43% | **70.31%** |
| Precision (Y) | 75.25% | **75.96%** |
| Recall (Y) | 95.00% | **98.75%** |
| F1 score (Y) | 83.98% | **85.87%** |
| Correct predictions | 94 / 123 | **97 / 123** |

The dataset contains 614 records (491 training, 123 test). The new model achieved
81.68% mean training cross-validation accuracy. The historical holdout was previously
used and is not a fresh external validation set; the current model still has 25 false
positives among the 123 test cases. No calibrated probability or fairness audit is provided.

## Architecture

```mermaid
flowchart LR
  A[Original CSV] --> B[Training-only preprocessing]
  B --> C[Cross-validation and model selection]
  C --> D[Fitted Logistic Regression]
  D --> E[PKL pipeline]
  D --> F[Portable JSON coefficients]
  F --> G[FastAPI]
  G --> H[Browser-local inference]
  H --> I[Prediction and Model Details]
```

**Stack:** Python · scikit-learn · pandas · NumPy · FastAPI · Pydantic · JavaScript · HTML · CSS · Vercel

## Project structure

```text
Loan-Lens/
├── app/             # FastAPI endpoints and portable Python inference
├── models/          # Deployed model coefficients and evaluation metrics
├── source/          # Fitted PKL and Jupyter notebooks
├── tools/           # Reproducible training and historical export scripts
├── tests/           # API, inference and navigation tests
├── web/             # Responsive UI and browser-local prediction engine
├── requirements.txt
└── README.md
```

## Run locally

Requires Python 3.12. From a terminal:

```bash
git clone https://github.com/prajwal-purohit/Loan-Lens.git
cd Loan-Lens
python -m venv .venv
```

Activate the virtual environment: on Windows PowerShell, run `.venv\Scripts\Activate.ps1`;
on macOS/Linux, run `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

## API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Service readiness |
| GET | `/api/metadata` | Evaluation metrics and model information |
| GET | `/api/model` | Public aggregate model parameters |
| POST | `/api/predict` | Validated synthetic prediction |
| GET | `/docs` | Interactive API documentation |

API loan amounts are expressed in thousands; the web interface accepts full amounts and converts them.
The output contains a class label and raw decision score, **not an approval probability**.

## Reproduce the model

Install the training environment and keep the original dataset locally.

```bash
python -m pip install scikit-learn==1.8.0 pandas==2.2.3 numpy==2.3.5
python tools/train_model.py path/to/loan_approved.csv
```

Explore [the retraining notebook](source/LoanLens_Logistic_Regression.ipynb), [the original SVM notebook](source/DS3_SVM.ipynb),
and [the fitted pipeline](source/LoanLens-Logistic-Regression.pkl). Only load trusted pickle files with compatible dependencies.
The website uses the JSON artifact, not pickle.

Run the automated tests:

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

## Author

**Prajwal Purohit** · [GitHub profile](https://github.com/prajwal-purohit)

Built as a machine learning and full-stack deployment portfolio project.
