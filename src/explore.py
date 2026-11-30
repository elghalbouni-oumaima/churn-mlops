"""Exploration rapide des données brutes (data-v2)."""
import pandas as pd

df = pd.read_csv("data/raw/clients.csv")

print(f"Lignes              : {len(df)}")
print(f"Colonnes            : {list(df.columns)}")
print(f"client_id dupliqués : {df['client_id'].duplicated().sum()}")
print("\nValeurs manquantes par colonne :")
print(df.isna().sum())
print(f"\ndata_go_mois < 0    : {(df['data_go_mois'] < 0).sum()}")
print(f"Taux de churn       : {df['churn'].mean():.3%}")