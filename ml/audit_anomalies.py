import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TRAIN = ROOT / "data" / "transactions_train.csv"
CATS = ROOT / "data" / "categories.csv"
OUT_TXT = ROOT / "ml" / "audit_report.txt"
OUT_JSON = ROOT / "ml" / "anomalies_summary.json"
OUT_TXT.parent.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(TRAIN)
cats_df = pd.read_csv(CATS)
valid_cats = set(cats_df["code"])

lines = []
def log(msg=""):
    print(msg)
    lines.append(str(msg))

summary = {}

log(f"Lignes totales : {len(df):,}")
log(f"Colonnes : {df.columns.tolist()}")

# --- Valeurs manquantes ---
missing = df.isna().sum()
log("\n=== VALEURS MANQUANTES ===")
log(missing.to_string())
summary["missing"] = missing.to_dict()

# --- Doublons ---
dup_id = int(df["transaction_id"].duplicated().sum())
dup_full = int(df.drop(columns=["transaction_id"]).duplicated().sum())
log("\n=== DOUBLONS ===")
log(f"transaction_id dupliqués : {dup_id:,}")
log(f"Doublons stricts (hors id) : {dup_full:,}")
summary["dups_id"] = dup_id
summary["dups_full"] = dup_full

# --- Montants ---
m = pd.to_numeric(df["montant_fcfa"], errors="coerce")
n_nan_m = int(m.isna().sum())
n_le0 = int((m <= 0).sum())
n_gt1m = int((m > 1_000_000).sum())
n_gt5m = int((m > 5_000_000).sum())
q = m.quantile([0.001, 0.01, 0.5, 0.99, 0.999, 0.9999]).round(1).to_dict()
log("\n=== MONTANTS ===")
log(f"NaN montants : {n_nan_m:,} | <= 0 : {n_le0:,}")
log(f"> 1 000 000 : {n_gt1m:,} | > 5 000 000 : {n_gt5m:,}")
log(f"Quantiles : {q}")
summary["amount_nan"] = n_nan_m
summary["amount_le0"] = n_le0
summary["amount_gt1m"] = n_gt1m
summary["amount_gt5m"] = n_gt5m

# Seuils par catégorie : > 20x médiane catégorie
med_by_cat = df.assign(m=m).groupby("categorie")["m"].transform("median")
n_outlier_cat = int((m > 20 * med_by_cat).sum())
log(f"Montants > 20x médiane de leur catégorie : {n_outlier_cat:,}")
summary["amount_gt20x_median_cat"] = n_outlier_cat

# --- Dates ---
dt = pd.to_datetime(df["date_heure"], errors="coerce")
n_nat = int(dt.isna().sum())
n_out_range = int(((dt < "2024-07-01") | (dt > "2026-06-30 23:59:59")).sum())
log("\n=== DATES ===")
log(f"Dates NaT : {n_nat:,}")
log(f"min = {dt.min()} | max = {dt.max()}")
log(f"Hors plage [2024-07-01, 2026-06-30] : {n_out_range:,}")
summary["date_nat"] = n_nat
summary["date_out_of_range"] = n_out_range

# --- Catégories / sens / sources / types ---
log("\n=== CATEGORIES ===")
log(df["categorie"].value_counts(dropna=False).to_string())
n_unknown_cat = int((~df["categorie"].isin(valid_cats)).sum())
log(f"Catégories inconnues : {n_unknown_cat:,}")
summary["unknown_categories"] = n_unknown_cat

log("\n=== SENS ===")
log(df["sens"].value_counts(dropna=False).to_string())
log("\n=== SOURCES ===")
log(df["source"].value_counts(dropna=False).to_string())
log("\n=== TYPES OPERATION ===")
log(df["type_operation"].value_counts(dropna=False).to_string())

# --- Cohérence sens / type / catégorie ---
n_retrait_credit = int(((df["type_operation"] == "retrait") & (df["sens"] == "credit")).sum())
n_revenu_debit = int(((df["categorie"] == "REVENU") & (df["sens"] == "debit")).sum())
n_depense_credit = int((df["categorie"].isin(valid_cats - {"REVENU", "EPARGNE", "RETRAIT"}) & (df["sens"] == "credit")).sum())
log("\n=== COHERENCE SENS / TYPE / CATEGORIE ===")
log(f"retrait avec sens=credit : {n_retrait_credit:,}")
log(f"catégorie REVENU avec sens=debit : {n_revenu_debit:,}")
log(f"catégorie dépense avec sens=credit : {n_depense_credit:,}")
summary["retrait_credit"] = n_retrait_credit
summary["revenu_debit"] = n_revenu_debit
summary["depense_credit"] = n_depense_credit

# --- Libellés ---
lib = df["libelle"].astype(str)
n_empty_lib = int((lib.str.strip() == "").sum())
log("\n=== LIBELLES ===")
log(f"Libellés vides : {n_empty_lib:,} | uniques : {lib.nunique():,}")
summary["empty_libelle"] = n_empty_lib

# --- Utilisateurs ---
n_users = int(df["user_id"].nunique())
log(f"\nUtilisateurs train : {n_users:,}")
summary["train_users"] = n_users

# --- Quelques exemples d'anomalies ---
ex_high = df.loc[m > 1_000_000, ["transaction_id","user_id","libelle","montant_fcfa","categorie"]].head(15)
log("\nExemples montants > 1M :")
log(ex_high.to_string(index=False))

ex_le0 = df.loc[m <= 0, ["transaction_id","user_id","libelle","montant_fcfa","categorie"]].head(10)
log("\nExemples montants <= 0 :")
log(ex_le0.to_string(index=False))

ex_bad_dates = df.loc[dt.isna() | (dt < "2024-07-01") | (dt > "2026-06-30 23:59:59"),
                     ["transaction_id","user_id","date_heure","libelle"]].head(10)
log("\nExemples dates hors plage / NaT :")
log(ex_bad_dates.to_string(index=False))

OUT_TXT.write_text("\n".join(lines), encoding="utf-8")
OUT_JSON.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
print(f"\n Rapport écrit dans {OUT_TXT}")
print(f" Résumé JSON dans {OUT_JSON}")

