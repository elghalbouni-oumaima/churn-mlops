import pytest
from fastapi.testclient import TestClient
from src.app import app


client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_predict_valid():
    payload = {
        "anciennete_mois": 12,
        "contrat": "Mensuel",
        "forfait": "Pro",
        "region": "Nord",
        "charges_mensuelles": 300.0,
        "data_go_mois": 10.0,
        "nb_appels_service_client": 5
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 999
    data = response.json()
    assert 0 <= data["churn_probability"] <= 1
    assert data["churn_class"] in [0, 1]

def test_client_a_risque():
    # Client récent, mensuel, beaucoup d'appels
    payload = {
        "anciennete_mois": 1,
        "contrat": "Mensuel",
        "forfait": "Prepaye",
        "region": "Sud",
        "charges_mensuelles": 50.0,
        "data_go_mois": 2.0,
        "nb_appels_service_client": 5
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    # On s'attend à ce qu'il soit classé à risque (classe 1)
    assert response.json()["churn_class"] == 1

def test_invalid_contract():
    payload = {
        "anciennete_mois": 12,
        "contrat": "Hebdo",  # Invalide
        "forfait": "Pro",
        "region": "Nord",
        "charges_mensuelles": 300.0,
        "data_go_mois": 10.0,
        "nb_appels_service_client": 2
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422 # Unprocessable Entity
