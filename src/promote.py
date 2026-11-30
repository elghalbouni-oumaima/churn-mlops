import mlflow
from mlflow.tracking import MlflowClient
import joblib
import os

def promouvoir_meilleur():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    client = MlflowClient()
    
    # Récupérer toutes les versions du modèle
    versions = client.search_model_versions("name='churn-model'")
    
    best_version = None
    best_auc = -1
    
    for v in versions:
        run = client.get_run(v.run_id)
        auc = run.data.metrics.get("auc", 0)
        if auc > best_auc:
            best_auc = auc
            best_version = v.version
            
    if best_version:
        client.set_registered_model_alias(name="churn-model", alias="champion", version=best_version)
        print(f"Version {best_version} promue 'champion' avec AUC={best_auc:.4f}")
        return best_version
    else:
        raise ValueError("Aucune version trouvée.")

def exporter_champion():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    os.makedirs("model", exist_ok=True)
    
    # Charger le modèle via son alias
    model_uri = "models:/churn-model@champion"
    model = mlflow.sklearn.load_model(model_uri)
    
    joblib.dump(model, "model/model.joblib")
    print("Modèle champion exporté vers model/model.joblib")

if __name__ == "__main__":
    promouvoir_meilleur()
    exporter_champion()
