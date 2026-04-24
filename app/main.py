from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.preprocessing import TextPreprocessor
from src.model import SentimentModel
import torch
import os

app = FastAPI(title="Sentiment Analysis Platform", description="A service-oriented ML application with BERT.")

# Load artifacts
MODEL_DIR = 'models'

if os.path.exists(MODEL_DIR):
    preprocessor = TextPreprocessor.load(MODEL_DIR)
    model = SentimentModel.load(MODEL_DIR)
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    model.model.to(device)
else:
    preprocessor = None
    model = None
    device = None

class PredictionRequest(BaseModel):
    review: str

class PredictionResponse(BaseModel):
    sentiment: str
    probability: float

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": model is not None}

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    if model is None or preprocessor is None:
        raise HTTPException(status_code=503, detail="Model artifacts not found. Please run the training pipeline.")
    
    encodings = preprocessor.transform([request.review])
    probabilities = model.predict(encodings, device)
    
    # Probabilities for class 1 (Positive)
    prob_positive = probabilities[0][1].item()
    
    sentiment = "Positive" if prob_positive >= 0.5 else "Negative"
    return PredictionResponse(sentiment=sentiment, probability=prob_positive)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
