"""Contrat de données Pandera pour le dataset churn propre."""
import pandera as pa
from pandera import Check, Column, DataFrameSchema

CONTRATS_AUTORISES = ["Mensuel", "Annuel", "Biennal"]
FORFAITS_AUTORISES = ["Prepaye", "Postpaye", "Pro"]
REGIONS_AUTORISEES = ["Nord", "Centre", "Sud", "Oriental"]

schema = DataFrameSchema(
    columns={
        "client_id": Column(
            str,
            checks=Check.str_matches(r"^C\d{9}$"),
            unique=True,
            nullable=False,
        ),
        "anciennete_mois": Column(int, Check.ge(0), nullable=False),
        "contrat": Column(str, Check.isin(CONTRATS_AUTORISES), nullable=False),
        "forfait": Column(str, Check.isin(FORFAITS_AUTORISES), nullable=False),
        "region": Column(str, Check.isin(REGIONS_AUTORISEES), nullable=False),
        "charges_mensuelles": Column(float, Check.gt(0), nullable=False),
        "data_go_mois": Column(float, Check.ge(0), nullable=False),
        "nb_appels_service_client": Column(int, Check.ge(0), nullable=False),
        "churn": Column(int, Check.isin([0, 1]), nullable=False),
    },
    strict=True,      # aucune colonne en trop
    coerce=True,      # convertit les types si possible
)

# à ajouter à la fin de src/schema.py (ou dans un notebook)
if __name__ == "__main__":
    import pandas as pd

    df_brut = pd.read_csv("data/raw/clients.csv")
    try:
        schema.validate(df_brut, lazy=True)
    except pa.errors.SchemaErrors as err:
        print("Règles violées :")
        print(err.failure_cases[["column", "check", "failure_case"]].to_string())