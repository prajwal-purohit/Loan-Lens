"""Portable inference of the exact fitted SVC model, without pickle at runtime."""
import json
import math
from pathlib import Path
from typing import Mapping

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "model.json"
MODEL = json.loads(MODEL_PATH.read_text(encoding="utf-8"))

def transform(row: Mapping, model=MODEL):
    def get(field, default):
        value = row.get(field)
        return default if value is None else value
    x = []
    for f in model["oneHot"]:
        value = get(f["field"], f["default"])
        x.extend(float(value == c) for c in f["categories"])
    for f in model["scaled"]:
        x.append((float(get(f["field"], f["default"])) - f["mean"]) / f["scale"])
    for f in model["ordinal"]:
        value = str(get(f["field"], f["default"]))
        if f["field"] == "Dependents" and value == "3+":
            value = "3"
        x.append(float(f["categories"].index(value)))
    x.append(float(get("Loan_Amount_Term", model["termDefault"])) / 12)
    x.append(float(get("Credit_History", model["creditDefault"])))
    if len(x) != 16 or not all(math.isfinite(n) for n in x):
        raise ValueError("Invalid transformed features")
    return x

def evaluate(row: Mapping, model=MODEL):
    x = transform(row, model)
    score = model["intercept"]
    for vector, coefficient in zip(model["supportVectors"], model["dualCoefficients"], strict=True):
        sq_distance = sum((a-b)**2 for a,b in zip(x,vector,strict=True))
        score += coefficient * math.exp(-model["gamma"] * sq_distance)
    return {"label": "Y" if score >= 0 else "N", "margin": score, "model": "RBF SVC", "probability": None}
