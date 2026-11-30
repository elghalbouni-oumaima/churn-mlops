import mlflow
import pandas as pd

mlflow.set_tracking_uri("sqlite:///mlflow.db")

# Charger le modèle via son alias
model = mlflow.sklearn.load_model("models:/churn-model@champion")

# Prendre 3 clients au hasard
df = pd.read_csv("data/processed/clients_clean.csv")
sample = df.sample(3, random_state=42).drop(columns=["churn", "client_id"])

# Prédire la probabilité de churn
probas = model.predict_proba(sample)[:, 1]

for i, proba in enumerate(probas):
    print(f"Client {i+1} : Probabilité de churn = {proba:.2%}")
