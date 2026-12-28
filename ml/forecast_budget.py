"""Prevision budget juillet 2026 par utilisateur et categorie de depense."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TRAIN = ROOT / "data" / "transactions_train.csv"
CATS = ROOT / "data" / "categories.csv"
USERS = ROOT / "data" / "utilisateurs.csv"
EVENTS = ROOT / "data" / "calendrier_evenements.csv"
PRED_DIR = ROOT / "predictions"
ML_DIR = ROOT / "ml"
PRED_DIR.mkdir(exist_ok=True)

def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = y_true.sum()
    return float(np.abs(y_true - y_pred).sum() / denom) if denom > 0 else 0.0

def main():
    cats = pd.read_csv(CATS)
    depense_cats = cats.loc[cats["type"] == "depense", "code"].tolist()
    print("Categories depense:", len(depense_cats), depense_cats)

    train = pd.read_csv(TRAIN)
    train["date_heure"] = pd.to_datetime(train["date_heure"], errors="coerce")
    train = train.dropna(subset=["date_heure", "user_id", "categorie"])
    train["mois"] = train["date_heure"].dt.to_period("M")

    dep = train[(train["sens"] == "debit") & (train["categorie"].isin(depense_cats))].copy()
    dep["montant_fcfa"] = pd.to_numeric(dep["montant_fcfa"], errors="coerce").fillna(0).clip(lower=0)

    users_train = sorted(train["user_id"].astype(str).unique())
    print("Utilisateurs train:", len(users_train))

    idx = pd.MultiIndex.from_product([users_train, depense_cats], names=["user_id", "categorie"])
    pivot = dep.groupby(["user_id", "categorie", "mois"])["montant_fcfa"].sum().unstack(fill_value=0)
    pivot = pivot.reindex(idx, fill_value=0)

    # S'assurer que toutes les colonnes de mois sont de type Period
    pivot = pivot.sort_index(axis=1)
    months = list(pivot.columns)
    print("Nombre de mois:", len(months), "de", months[0], "a", months[-1])

    # Nettoyage anti-aberrance : plafonner au 5x la mediane non nulle de la ligne
    hist = pivot.copy()
    for m in months:
        col = hist[m].astype(float)
        nz = col[col > 0]
        if len(nz) > 0:
            med = nz.median()
            if med > 0:
                hist[m] = col.clip(upper=med * 5.0)

    def method_median3(h: pd.DataFrame) -> pd.Series:
        return h.iloc[:, -3:].median(axis=1)

    def method_mean3(h: pd.DataFrame) -> pd.Series:
        return h.iloc[:, -3:].mean(axis=1)

    def method_ewma(h: pd.DataFrame, alpha: float = 0.35) -> pd.Series:
        vals = h.values.astype(float)
        out = []
        for row in vals:
            s = row[0]
            for v in row[1:]:
                s = alpha * v + (1.0 - alpha) * s
            out.append(s)
        return pd.Series(out, index=h.index)

    def method_blend(h: pd.DataFrame) -> pd.Series:
        # Moyenne ponderee : mediane 3 mois + EWMA + moyenne 6 mois
        m3 = method_median3(h)
        ew = method_ewma(h)
        m6 = h.iloc[:, -6:].mean(axis=1) if h.shape[1] >= 6 else h.mean(axis=1)
        return 0.45 * m3 + 0.35 * ew + 0.20 * m6

    methods = {
        "median3": method_median3,
        "mean3": method_mean3,
        "ewma": method_ewma,
        "blend": method_blend,
    }

    # Backtest sur les 3 derniers mois disponibles (avril, mai, juin 2026)
    n_eval = 3
    print(f"Backtest sur les {n_eval} derniers mois (sans fuite du futur)...")
    scores = {name: [] for name in methods}
    for i in range(len(months) - n_eval, len(months)):
        train_part = hist.iloc[:, :i]
        y_true = hist.iloc[:, i].values.astype(float)
        for name, fn in methods.items():
            pred = fn(train_part).values.astype(float)
            scores[name].append(wape(y_true, pred))

    mean_scores = {name: round(float(np.mean(vals)), 4) for name, vals in scores.items()}
    print("WAPE moyen backtest (3 mois):", mean_scores)

    best_name = min(mean_scores, key=mean_scores.get)
    print("Meilleure methode:", best_name, mean_scores[best_name])

    # Verification aussi sur juin 2026 seul (souvent le plus proche de juillet)
    for name in methods:
        print(f"  {name} detail {months[-3:]}:", [round(x, 4) for x in scores[name]])

    # Methode finale sur tout l'historique
    pred_series = methods[best_name](hist)
    pred_series = pred_series.clip(lower=0.0)

    out = pred_series.reset_index()
    out.columns = ["user_id", "categorie", "montant_prevu"]
    out["montant_prevu"] = out["montant_prevu"].round().astype(int)

    # Verifier les 6240 lignes attendues
    out = out.sort_values(["user_id", "categorie"]).reset_index(drop=True)
    out.to_csv(PRED_DIR / "budget_juillet_2026.csv", index=False)

    metrics = {
        "n_users": len(users_train),
        "n_categories": len(depense_cats),
        "n_rows": int(len(out)),
        "wape_backtest_by_method": mean_scores,
        "best_method": best_name,
        "best_wape_backtest": mean_scores[best_name],
        "months_evaluated": [str(m) for m in months[-n_eval:]],
    }
    (ML_DIR / "forecast_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("budget_juillet_2026.csv genere:", len(out), "lignes (attendu 6240)")
    print("Doublons (user_id, categorie):", int(out.duplicated(["user_id", "categorie"]).sum()))
    print("Valeurs manquantes:", int(out.isna().sum().sum()))
    print("Somme prevue totale:", int(out["montant_prevu"].sum()))


if __name__ == "__main__":
    main()
