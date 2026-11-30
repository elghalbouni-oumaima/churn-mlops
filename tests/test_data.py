import pandas as pd
import pandera as pa
import pytest

from src.pipeline import nettoyer
from src.schema import schema


@pytest.fixture(scope="module")
def df_brut():
    return pd.read_csv("data/raw/clients.csv")


def test_donnees_brutes_violent_le_contrat(df_brut):
    """Les données brutes doivent échouer à la validation."""
    with pytest.raises(pa.errors.SchemaErrors):
        schema.validate(df_brut, lazy=True)


def test_donnees_nettoyees_respectent_le_contrat(df_brut):
    """Après nettoyage, le contrat doit passer."""
    df_propre = nettoyer(df_brut)
    schema.validate(df_propre, lazy=True)   # ne doit pas lever


def test_taux_de_churn_dans_la_plage(df_brut):
    """Le churn reste entre 10 % et 60 % après nettoyage."""
    df_propre = nettoyer(df_brut)
    taux = df_propre["churn"].mean()
    assert 0.10 <= taux <= 0.60, f"taux de churn hors plage : {taux:.3%}"