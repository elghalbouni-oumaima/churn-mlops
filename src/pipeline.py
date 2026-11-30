"""Logique de nettoyage pure, testable sans Airflow."""
import pandas as pd


def nettoyer(df: pd.DataFrame) -> pd.DataFrame:
    """Nettoie le dataset churn : doublons, négatifs, valeurs manquantes."""
    df = df.copy()

    # 1) doublons (toutes colonnes identiques)
    df = df.drop_duplicates().reset_index(drop=True)

    # 2) négatifs -> manquants sur les colonnes numériques concernées
    for col in ["data_go_mois", "charges_mensuelles",
                "nb_appels_service_client", "anciennete_mois"]:
        df.loc[df[col] < 0, col] = pd.NA

    # 3) imputation par la médiane (colonnes numériques uniquement)
    for col in ["data_go_mois", "charges_mensuelles",
                "nb_appels_service_client", "anciennete_mois"]:
        mediane = df[col].median()
        df[col] = df[col].fillna(mediane)

    # 4) types finaux pour respecter le contrat
    df["anciennete_mois"] = df["anciennete_mois"].astype(int)
    df["nb_appels_service_client"] = df["nb_appels_service_client"].astype(int)
    df["charges_mensuelles"] = df["charges_mensuelles"].astype(float)
    df["data_go_mois"] = df["data_go_mois"].astype(float)

    return df


def preparer_fichier(src: str, dst: str) -> str:
    """Lit src, nettoie, écrit dst, retourne dst (utilisé par le DAG et DVC)."""
    df = pd.read_csv(src)
    df_propre = nettoyer(df)
    df_propre.to_csv(dst, index=False)
    return dst