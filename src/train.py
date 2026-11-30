import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
from mlflow.models import infer_signature

def entrainer(data_path="data/processed/clients_clean.csv", model_type="logistic", C=1.0, n_estimators=100, max_depth=None):
    df = pd.read_csv(data_path)
    
    X = df.drop(columns=["churn", "client_id"])
    y = df["churn"]
    
    num_cols = ["anciennete_mois", "charges_mensuelles", "data_go_mois", "nb_appels_service_client"]
    cat_cols = ["contrat", "forfait", "region"]
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
        ])
    
    if model_type == "logistic":
        clf = LogisticRegression(C=C, max_iter=1000)
        params = {"model": "logistic", "C": C}
    else:
        clf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
        params = {"model": "rf", "n_estimators": n_estimators, "max_depth": max_depth}
        
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    
    # Configuration MLflow
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("churn-telecom")
    
    with mlflow.start_run():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        
        auc = roc_auc_score(y_test, y_proba)
        f1 = f1_score(y_test, y_pred)
        acc = accuracy_score(y_test, y_pred)
        
        # Log des paramètres et métriques
        mlflow.log_params(params)
        mlflow.log_metrics({"auc": auc, "f1": f1, "accuracy": acc})
        
        # Log du modèle avec sa signature
        signature = infer_signature(X_train, pipeline.predict(X_train))
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",  # MLflow 3 utilise 'name' au lieu de 'artifact_path'
            signature=signature,
            registered_model_name="churn-model",
            skops_trusted_types=["sklearn.tree._tree.Tree"]  # <-- La correction
        )
        
        print(f"Run terminé : AUC={auc:.4f}, F1={f1:.4f}, Acc={acc:.4f}")
        return auc

if __name__ == "__main__":
    # Test manuel depuis le terminal
    entrainer(model_type="rf", n_estimators=100, max_depth=5)
