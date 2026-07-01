"""
Day 3 Deliverable: FastAPI endpoint serving the trained CNN.
Run: uvicorn app.main:app --reload   (from day3_dl_cnn_fastapi/)
Then POST an image to http://localhost:8000/predict
"""
import os
import sys
import io
import torch
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from torchvision import transforms
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.cnn_model import SimpleCNN


BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE, "models", "simple_cnn.pt")

app = FastAPI(title="Product Image Classifier API — Day 3")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_state = {"model": None, "classes": None}
transform = transforms.Compose([transforms.Resize((64, 64)), transforms.ToTensor()])


@app.on_event("startup")
def load_model():
    if not os.path.exists(MODEL_PATH):
        print("WARNING: model not found. Run `python run_day3.py` first.")
        return
    checkpoint = torch.load(MODEL_PATH, map_location="cpu")
    model = SimpleCNN(num_classes=len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    _state["model"] = model
    _state["classes"] = checkpoint["classes"]


@app.get("/")
def root():
    return {"status": "ok", "message": "Product Image Classifier API — Day 3", "classes": _state["classes"]}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if _state["model"] is None:
        return {"error": "Model not loaded. Run run_day3.py first to train and save the model."}
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    x = transform(image).unsqueeze(0)
    with torch.no_grad():
        logits = _state["model"](x)
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = int(probs.argmax())
    return {
        "predicted_category": _state["classes"][pred_idx],
        "confidence": float(probs[pred_idx]),
        "all_probabilities": {c: float(p) for c, p in zip(_state["classes"], probs)},
    }
