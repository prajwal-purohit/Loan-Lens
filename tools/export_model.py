"""Extract fitted state from trusted original pickles. Run offline only."""
import argparse, json, pathlib, pickle, warnings
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.exceptions import InconsistentVersionWarning

def years(x):
    return x / 12

class TrainingUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "__main__" and name == "years":
            return years
        return super().find_class(module, name)

def load(path):
    with open(path, 'rb') as f:
        return TrainingUnpickler(f).load()

def export(model_path, preprocessor_path, csv_path, output_path, parity_path=None):
    # Only load artifacts you created or trust. Pickle can execute arbitrary code.
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always", InconsistentVersionWarning)
        m, p = load(model_path), load(preprocessor_path)
    if notices:
        print("Version warning: original pickles were trained with scikit-learn 1.9.0; validate all predictions before using the exported runtime.")
    t = p.named_transformers_
    assert m.kernel == "rbf" and list(m.classes_) == [0, 1] and m.n_features_in_ == 16
    assert list(p.output_indices_) == ['ohe','scaling','depend','education','loan_term','credit','remainder']
    ohe, scaling = t.ohe.named_steps, t.scaling.named_steps
    parameters = {
        "format": "loanlens-rbf-svc-v1",
        "features": list(p.feature_names_in_),
        "oneHot": [{"field": c, "categories": a.tolist(), "default": d} for c,a,d in zip(p.transformers_[0][2], ohe.encoder.categories_, ohe.imputer.statistics_)],
        "scaled": [{"field": c, "mean": float(mu), "scale": float(s), "default": float(d)} for c,mu,s,d in zip(p.transformers_[1][2], scaling.scaler.mean_, scaling.scaler.scale_, scaling.imputer.statistics_)],
        "ordinal": [{"field": c, "categories": t[n].named_steps.ordinal.categories_[0].tolist(), "default": t[n].named_steps.imputer.statistics_[0]} for n,c in [('depend','Dependents'),('education','Education')]],
        "termDefault": float(t.loan_term.named_steps.imputer.statistics_[0]),
        "creditDefault": float(t.credit.named_steps.imputer.statistics_[0]),
        "gamma": float(m._gamma), "supportVectors": m.support_vectors_.tolist(), "dualCoefficients": m.dual_coef_[0].tolist(), "intercept": float(m.intercept_[0]),
        "classes": ["N", "Y"],
    }
    dataset = pd.read_csv(csv_path)
    dataset['Dependents'] = dataset['Dependents'].replace('3+', '3').fillna('0').astype(str)
    X = dataset.drop(columns=['Loan_ID','Loan_Status (Approved)'])
    y = dataset['Loan_Status (Approved)'].map({'N':0,'Y':1})
    transformed = p.transform(X)
    ref_scores = m.decision_function(transformed)
    ref_labels = m.predict(transformed)
    _, test_indices = train_test_split(np.arange(len(X)), test_size=0.2, random_state=42)
    y_true, y_pred = y.iloc[test_indices], ref_labels[test_indices]
    parameters["metrics"] = {
        "rows": len(X), "trainRows": len(X)-len(test_indices), "testRows":len(test_indices),
        "accuracy":accuracy_score(y_true,y_pred), "balancedAccuracy":balanced_accuracy_score(y_true,y_pred),
        "precision":precision_score(y_true,y_pred,zero_division=0), "recall":recall_score(y_true,y_pred,zero_division=0),
        "f1":f1_score(y_true,y_pred,zero_division=0), "confusionMatrix":confusion_matrix(y_true,y_pred,labels=[0,1]).tolist(),
        "cvAccuracy":0.8186353329210473, "baselineAccuracy":0.6504065040650406,
        "supportVectors":int(m.support_vectors_.shape[0]), "C":float(m.C), "kernel":"RBF", "gammaMode":"scale",
    }
    pathlib.Path(output_path).write_text(json.dumps(parameters,separators=(',',':'),allow_nan=False))
    if parity_path:
        raw = json.loads(X.to_json(orient='records'))
        pathlib.Path(parity_path).write_text(json.dumps([{"input": r, "score":float(s),"label":int(l)} for r,s,l in zip(raw,ref_scores,ref_labels)],allow_nan=False))
    print(json.dumps(parameters["metrics"], indent=2))

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',required=True)
    parser.add_argument('--preprocessor',required=True)
    parser.add_argument('--csv',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--parity')
    args=parser.parse_args()
    export(args.model,args.preprocessor,args.csv,args.output,args.parity)
