from pathlib import Path
from typing import Annotated, Literal
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator
from .inference import MODEL, evaluate

class Application(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    Gender: Literal["Male","Female"] | None = None
    Married: Literal["Yes","No"] | None = None
    Dependents: Literal["0","1","2","3","3+"]
    Education: Literal["Graduate","Not Graduate"]
    Self_Employed: Literal["Yes","No"]
    Property_Area: Literal["Urban","Semiurban","Rural"]
    ApplicantIncome: Annotated[float, Field(ge=0,le=1_000_000)]
    CoapplicantIncome: Annotated[float, Field(ge=0,le=1_000_000)]
    LoanAmount: Annotated[float, Field(gt=0,le=100_000)]
    Loan_Amount_Term: Annotated[int, Field(ge=1,le=600)]
    Credit_History: Literal[0,1]

    @model_validator(mode="after")
    def combined_positive(self):
        if self.ApplicantIncome + self.CoapplicantIncome <= 0:
            raise ValueError("Combined income must be greater than zero")
        return self

class Prediction(BaseModel):
    label: Literal["N","Y"]
    margin: float
    model: str
    probability: None = None

app = FastAPI(title="LoanLens Model API",version="2.0.0",description="Research-only inference of the fitted logistic regression classifier. Not a real lending decision.")

@app.get("/api/health")
def health():
    return {"status":"ok","model":MODEL["format"]}

@app.get("/api/metadata")
def metadata():
    # No support vectors or private training rows are served by the API.
    return {k:MODEL[k] for k in ("format","metrics","oneHot","scaled","features")}

@app.get("/api/model")
def public_model():
    # Coefficients and aggregate preprocessing statistics only; no training records.
    return MODEL

@app.post("/api/predict",response_model=Prediction)
def predict(application: Application):
    return evaluate(application.model_dump())

WEB_DIR = Path(__file__).resolve().parents[1] / "web"

# Explicit routes make tabs independently shareable and refresh-safe.
@app.get("/prediction", include_in_schema=False)
@app.get("/assessment", include_in_schema=False)
@app.get("/insights", include_in_schema=False)
@app.get("/history", include_in_schema=False)
def workspace():
    return FileResponse(WEB_DIR / "index.html", media_type="text/html")

app.mount("/",StaticFiles(directory=WEB_DIR,html=True),name="web")
