"""Preparation des features pour la categorisation (texte + contexte + profil utilisateur)."""
from __future__ import annotations
import re
import unicodedata
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

def norm_text(s) -> str:
    s = str(s or "").lower()
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\b\d+\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def _norm_col(c: str) -> str:
    c = str(c).lower()
    c = unicodedata.normalize("NFKD", c).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", c).strip("_")

def _parse_amount(s) -> float:
    if pd.isna(s):
        return np.nan
    if isinstance(s, (int, float, np.number)):
        return float(s)
    t = str(s).replace("FCFA", "").replace("\xa0", "").replace(" ", "").replace(",", ".").strip()
    try:
        return float(t)
    except ValueError:
        return np.nan

def load_users_profile() -> pd.DataFrame:
    path = ROOT / "data" / "utilisateurs.csv"
    if not path.exists():
        return pd.DataFrame(columns=["user_id", "age", "revenu", "logement", "profession", "ville", "sexe"])
    u = pd.read_csv(path)
    u.columns = [_norm_col(c) for c in u.columns]
    id_col = "user_id" if "user_id" in u.columns else next((c for c in u.columns if "user" in c), u.columns[0])
    out = pd.DataFrame()
    out["user_id"] = u[id_col].astype(str).str.strip().str.upper()
    def pick(*keywords):
        for c in u.columns:
            if any(k in c for k in keywords):
                return c
        return None
    c_age = pick("age")
    c_rev = pick("revenu")
    c_log = pick("logement")
    c_prof = pick("profession")
    c_ville = pick("ville")
    c_sexe = pick("sexe")
    out["age"] = pd.to_numeric(u[c_age], errors="coerce") if c_age else np.nan
    out["revenu"] = u[c_rev].map(_parse_amount) if c_rev else np.nan
    out["logement"] = u[c_log].astype(str).str.lower().str.strip() if c_log else "unknown"
    out["profession"] = u[c_prof].astype(str).str.lower().str.strip() if c_prof else "unknown"
    out["ville"] = u[c_ville].astype(str).str.lower().str.strip() if c_ville else "unknown"
    out["sexe"] = u[c_sexe].astype(str).str.lower().str.strip() if c_sexe else "unknown"
    out["logement"] = out["logement"].replace({"nan": "unknown", "": "unknown"})
    out["profession"] = out["profession"].replace({"nan": "unknown", "": "unknown"})
    out["ville"] = out["ville"].replace({"nan": "unknown", "": "unknown"})
    out["revenu"] = out["revenu"].fillna(out["revenu"].median() if out["revenu"].notna().any() else 0)
    out["age"] = out["age"].fillna(out["age"].median() if out["age"].notna().any() else 30)
    return out.drop_duplicates("user_id")

def build_features(df: pd.DataFrame, users_df: pd.DataFrame | None = None) -> pd.DataFrame:
    if users_df is None:
        users_df = load_users_profile()
    d = df.copy()
    d["user_id"] = d["user_id"].astype(str).str.strip().str.upper()
    d["libelle_norm"] = d["libelle"].fillna("").map(norm_text)
    d["type_operation"] = d["type_operation"].fillna("unknown").astype(str).str.lower().str.strip()
    d["source"] = d["source"].fillna("unknown").astype(str).str.lower().str.strip()
    d["sens"] = d["sens"].fillna("unknown").astype(str).str.lower().str.strip()
    d["text"] = (
        d["type_operation"] + " " +
        d["source"] + " " +
        d["sens"] + " " +
        d["libelle_norm"]
    )
    dt = pd.to_datetime(d["date_heure"], errors="coerce")
    d["jour"] = dt.dt.day.fillna(15).astype(int)
    d["mois"] = dt.dt.month.fillna(6).astype(int)
    d["jour_semaine"] = dt.dt.day_of_week.fillna(0).astype(int)
    d["heure"] = dt.dt.hour.fillna(12).astype(int)
    d["debut_mois"] = (d["jour"] <= 5).astype(int)
    d["fin_mois"] = (d["jour"] >= 25).astype(int)

    d["montant_num"] = pd.to_numeric(d["montant_fcfa"], errors="coerce").fillna(0).clip(lower=0)
    d["montant_log"] = np.log1p(d["montant_num"])

    d = d.merge(users_df, on="user_id", how="left")
    for c in ["age", "revenu"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["age"] = d["age"].fillna(d["age"].median() if d["age"].notna().any() else 30)
    d["revenu"] = d["revenu"].fillna(d["revenu"].median() if d["revenu"].notna().any() else 0)
    for c in ["logement", "profession", "ville", "sexe"]:
        d[c] = d[c].fillna("unknown").astype(str).str.lower().str.strip()
    d["ratio_revenu"] = (d["montant_num"] / (d["revenu"].abs() + 1)).clip(upper=50)
    d["log_revenu"] = np.log1p(d["revenu"].clip(lower=0))
    return d

