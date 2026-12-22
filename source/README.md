# Model source

| File | Purpose |
| --- | --- |
| `LoanLens-Logistic-Regression.pkl` | New fitted scikit-learn pipeline, including preprocessing and logistic regression (scikit-learn 1.8.0). |
| `LoanLens_Logistic_Regression.ipynb` | Reproducible model training, cross-validation, evaluation and export. |
| `DS3_SVM.ipynb` | Original historical SVM notebook; saved outputs removed. |

The original CSV and historical preprocessor pickle are not included. Use your local copies
if rerunning the historical notebook. For the retraining notebook, place `loan_approved.csv`
in this folder or update DATA in the notebook. See the repository README for setup.
The deployed website reads the portable JSON artifact, not these PKL or notebook files.
Only load trusted pickle artifacts. Research demonstration only; not a lending system.
