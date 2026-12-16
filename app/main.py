"""FastAPI service. Run with: uvicorn app.main:app --reload"""
import os
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.labels import CLASSES, recyclable_probability, to_category
from app.llm_advice import chat_reply, get_advice
from app.model import load_model, predict

CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.60"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()  # load weights once at startup
    yield


app = FastAPI(title="Waste Sorting Assistant", lifespan=lifespan)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=2000)


class ChatRequest(BaseModel):
    material: str
    confidence: float = Field(ge=0, le=1)
    question: str = Field(min_length=1, max_length=500)
    history: list[ChatMessage] = Field(default_factory=list, max_length=20)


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


@app.post("/chat")
def chat_endpoint(req: ChatRequest):
    """Answer a follow-up question about an analysed item (sync def: runs in a worker thread)."""
    if req.material not in CLASSES:
        raise HTTPException(status_code=400, detail=f"material must be one of {CLASSES}")
    history = [m.model_dump() for m in req.history]
    return chat_reply(req.material, req.confidence, history, req.question.strip())