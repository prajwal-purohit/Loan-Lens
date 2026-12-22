# LoanLens — Loan prediction research demo

Premium OLED-black/light interface, FastAPI, and fast browser-local inference.
This is an educational simulation of historical loan labels, not a lending system.
Only use fictional inputs.

## Model v2

Regularized logistic regression (C = 0.05), selected by 5-fold stratified cross-validation
on the original 491 training records. Imputation, encoding and scaling were fitted
inside every training fold. Gender and marital status were excluded. The original
123-row test split yields 78.86% accuracy (original SVM: 76.42%), 70.31% balanced
accuracy, precision 75.96%, recall 98.75%, F1 85.87%. On that split the new model
correctly classifies 97 rather than 94 records; false positives remain 25. The
historical holdout has been used previously and is not a fresh external test.
No calibration, fairness audit, or real lending assessment is provided.

The fitted coefficients and aggregate preprocessing statistics are exported to
`models/model.json`. The website fetches them once and predicts locally; no
application inputs are sent to FastAPI by the UI. API inference is available
separately and matches the browser. Neither runtime loads pickle.

## Run locally

```bash
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000.

- `GET /api/health`: readiness
- `GET /api/metadata`: metrics and preprocessing metadata
- `GET /api/model`: public aggregate model parameters
- `POST /api/predict`: research prediction (loan amount in thousands; UI uses full amounts)
- `GET /docs`: API schema

## Reproduce training

Python 3.12, scikit-learn 1.8.0, pandas 2.2.3, numpy 2.3.5.
Use your original CSV locally; no data rows are committed.

```bash
python -m pip install scikit-learn==1.8.0 pandas==2.2.3 numpy==2.3.5
python tools/train_model.py path/to/loan_approved.csv
python -m unittest discover -s tests -v
```

Training exports the complete sklearn pipeline as `best_logistic_loan_model.pkl`
and the portable JSON artifact. Only load trusted pickle files in a matching
software environment. The pipeline expects the nine original feature columns,
with Dependents 3+ normalized to 3 and LoanAmount expressed in thousands.
