from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd
import os
import json
from typing import Literal

app = FastAPI(title="Churn Prediction API", version="1.0")

# Chargement du modèle au démarrage
MODEL_PATH = "model/model.joblib"
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Le modèle n'existe pas à l'emplacement {MODEL_PATH}. Lancez le TP5 d'abord.")

model = joblib.load(MODEL_PATH)

# Définition du contrat d'entrée avec Pydantic
class ClientData(BaseModel):
    anciennete_mois: int = Field(..., ge=0, description="Ancienneté en mois")
    contrat: Literal["Mensuel", "Annuel", "Biennal"]
    forfait: Literal["Prepaye", "Postpaye", "Pro"]
    region: Literal["Nord", "Centre", "Sud", "Oriental"]
    charges_mensuelles: float = Field(..., gt=0)
    data_go_mois: float = Field(..., ge=0)
    nb_appels_service_client: int = Field(..., ge=0)

# Définition de la réponse
class PredictionResponse(BaseModel):
    churn_probability: float
    churn_class: int
    model_version: str

@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/predict", response_model=PredictionResponse)
def predict(client: ClientData):
    try:
        # Conversion en DataFrame pour le modèle
        df = pd.DataFrame([client.model_dump()])
        
        # Prédiction
        proba = float(model.predict_proba(df)[0, 1])
        classe = int(model.predict(df)[0])
        
        return PredictionResponse(
            churn_probability=proba,
            churn_class=classe,
            model_version="champion-v1" # À adapter selon votre version
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
