"""FastAPI service. Run with: uvicorn app.main:app --reload"""
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from app.labels import recyclable_probability, to_category
from app.llm_advice import get_advice
from app.model import load_model, predict

CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.60"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()  # load weights once at startup
    yield


app = FastAPI(title="Waste Sorting Assistant", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...), location: str | None = Form(None)):
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file.")

    label, confidence, probs = predict(await file.read())
    category = to_category(label)
    p_rec = recyclable_probability(probs)

    result = {
        "material": label,
        "confidence": round(confidence, 3),
        "category": category,                       # "recyclable" or "general_trash"
        "recyclable": category == "recyclable",
        "recyclable_probability": round(p_rec, 3),  # P(recyclable) = sum of the five material classes
        "probabilities": probs,
    }

    if confidence < CONFIDENCE_THRESHOLD:
        guess = "recyclable" if p_rec >= 0.5 else "general trash"
        result["advice"] = None
        result["message"] = (
            f"I can't tell the exact material, so I won't give detailed advice. "
            f"My best guess is that it is {guess} ({max(p_rec, 1 - p_rec):.0%} sure). "
            f"Please try a clearer photo with a plain background."
        )
        return result

    result["advice"] = get_advice(label, confidence, location)
    return result
