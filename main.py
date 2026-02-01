from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import os

app = FastAPI(title="Sentiment Analysis API", version="1.0.0")

# Definir el esquema de entrada
class SentimentRequest(BaseModel):
    text: str

# Definir el esquema de salida
class SentimentResponse(BaseModel):
    sentiment: str
    probability: dict = None

# Cargar el modelo al iniciar la aplicación
model_path = "sentiment_model.pkl"
model = None

@app.on_event("startup")
def load_model():
    global model
    if os.path.exists(model_path):
        try:
            model = joblib.load(model_path)
            print(f"Modelo cargado desde {model_path}")
        except Exception as e:
            print(f"Error al cargar el modelo: {e}")
    else:
        print(f"Advertencia: No se encontró el archivo del modelo en {model_path}. Asegúrate de ejecutar train_model.py primero.")

@app.get("/")
def read_root():
    return {"message": "Bienvenido a la API de Análisis de Sentimientos. Usa /predict para analizar texto."}

@app.post("/predict", response_model=SentimentResponse)
def predict_sentiment(request: SentimentRequest):
    if not model:
        raise HTTPException(status_code=500, detail="El modelo no está cargado. Ejecuta train_model.py primero.")
    
    try:
        # Realizar la predicción
        prediction = model.predict([request.text])[0]
        
        # Obtener probabilidades si el modelo lo soporta
        probabilities = {}
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba([request.text])[0]
            classes = model.classes_
            probabilities = {cls: float(prob) for cls, prob in zip(classes, proba)}

        return SentimentResponse(sentiment=prediction, probability=probabilities)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error al realizar la predicción: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
