import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from datetime import datetime
from airflow.sdk import dag, task
from src.train import entrainer
from src.promote import promouvoir_meilleur, exporter_champion

PROJECT_ROOT = Path("/home/elgha/churn-mlops")
CLEAN_DATA = PROJECT_ROOT / "data/processed/clients_clean.csv"

@dag(
    dag_id="mlops_entrainement",
    schedule=None, # Déclenchement manuel uniquement
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["mlops", "mlflow"],
)
def mlops_entrainement():

    @task
    def verifier_donnees() -> str:
        if not CLEAN_DATA.exists():
            raise FileNotFoundError("Données propres absentes.")
        return str(CLEAN_DATA)

    @task
    def entrainer_modele(data_path: str, config: dict) -> float:
        auc = entrainer(
            data_path=data_path,
            model_type=config["type"],
            C=config.get("C", 1.0),
            n_estimators=config.get("n_estimators", 100),
            max_depth=config.get("max_depth", None)
        )
        return auc

    @task
    def verifier_qualite(aucs: list):
        # Prendre le max des AUC
        if isinstance(aucs, float): aucs = [aucs]
        max_auc = max(aucs)
        if max_auc < 0.75:
            raise ValueError(f"Qualité insuffisante : AUC max = {max_auc:.4f} < 0.75")
        return max_auc
    @task
    def promouvoir() -> str:
        v = promouvoir_meilleur()
        return v

    @task
    def exporter():
        exporter_champion()

    # Les 4 configurations
    configs = [
        {"type": "logistic", "C": 0.1},
        {"type": "logistic", "C": 1.0},
        {"type": "rf", "n_estimators": 200, "max_depth": 6},
        {"type": "rf", "n_estimators": 300, "max_depth": None}
    ]

    # Dynamic Task Mapping
    data = verifier_donnees()
    a = entrainer_modele.partial(data_path=data).expand(config=configs)
    q = verifier_qualite(a)    
    p = promouvoir()
    e = exporter()

    data >> a >> p >> e

mlops_entrainement()
