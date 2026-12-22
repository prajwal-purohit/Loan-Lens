"""Portable inference from fitted logistic regression coefficients; no pickle or ML dependencies at runtime."""
import json
import math
from pathlib import Path
from typing import Mapping

MODEL = json.loads((Path(__file__).resolve().parents[1]/"models"/"model.json").read_text(encoding="utf-8"))

def transform(row: Mapping, model=MODEL):
    def get(field, default):
        value=row.get(field)
        return default if value is None else value
    x=[]
    for f in model["oneHot"]:
        value=get(f["field"],f["default"])
        if f["field"]=="Dependents" and value=="3+": value="3"
        x.extend(float(value==c) for c in f["categories"])
    for f in model["scaled"]:
        x.append((float(get(f["field"],f["default"]))-f["mean"])/f["scale"])
    if len(x)!=len(model["weights"]) or not all(math.isfinite(n) for n in x):
        raise ValueError("Invalid transformed features")
    return x

def evaluate(row: Mapping, model=MODEL):
    score=model["intercept"]+sum(a*b for a,b in zip(transform(row,model),model["weights"],strict=True))
    return {"label":"Y" if score>0 else "N","margin":score,"model":"Logistic regression","probability":None}
