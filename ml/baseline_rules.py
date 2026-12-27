"""Baseline de categorisation par regles de mots-cles."""
import re
import unicodedata
import pandas as pd

RULES = [
    (r"\b(salaire|virement recu|vir recu|revenu)\b", "REVENU"),
    (r"\b(retrait|dab|point de vente|agent)\b", "RETRAIT"),
    (r"\b(tontine|caisse femmes|epargne|cotisation)\b", "EPARGNE"),
    (r"\b(senelec|woyofal|sen eau|seneau|facture fibre|recharge woyofal|eau et electricite)\b", "FACTURE"),
    (r"\b(orange|pass internet|pass appels|forfait|recharge|abonnement tv|streaming|fibre)\b", "TELECOM"),
    (r"\b(pharmacie|clinique|labo|docteur|dr |cabinet medical|hopital|sante)\b", "SANTE"),
    (r"\b(ecole|inscription|scolarite|formation|librairie|universite|educ)\b", "EDUC"),
    (r"\b(pret a porter|chaussure|tissu|tailleur|cosmetique|salon|coiffure|badji|habill)\b", "HABILL"),
    (r"\b(loyer|bailleur|syndic|agence immobiliere|location chambre|logem)\b", "LOGEM"),
    (r"\b(vtc|taxi|clando|covoiturage|bus|billet bus|station|garage|carburant|moto|transp)\b", "TRANSP"),
    (r"\b(restaurant|pizzeria|fast food|cafe|dibiterie|boulangerie|chez |snack|resto)\b", "RESTO"),
    (r"\b(marche|superette|mini market|alimentation|boucherie|groupe lo|ets diop|toure|ets ka|bineta|keur mareme)\b", "ALIM"),
    (r"\b(cinema|salle de sport|plage|loisir|concert|jeux)\b", "LOISIR"),
    (r"\b(bapteme|mariage|deuil|tabaski|cadeau|famille|maman|aide|popote)\b", "FAMILLE"),
    (r"\b(agios|commission|frais)\b", "FRAIS"),
]

def normalize_label(s: str) -> str:
    s = str(s or "").lower()
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\b(paiem?ents?|paie|march?ands?|march?e|marc|cb)\b", " ", s)
    s = re.sub(r"\b\d+\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def classify_row(row) -> str:
    op = str(row.get("type_operation", "")).lower()
    sens = str(row.get("sens", "")).lower()
    if op == "virement_recu" or op == "transfert_recu":
        return "REVENU"
    if op == "retrait":
        return "RETRAIT"
    if op == "frais":
        return "FRAIS"
    text = normalize_label(row.get("libelle", ""))
    for pat, cat in RULES:
        if re.search(pat, text):
            return cat
    if sens == "credit":
        return "REVENU"
    return "ALIM"

def predict_rules(df: pd.DataFrame) -> pd.Series:
    return df.apply(classify_row, axis=1)

if __name__ == "__main__":
    df = pd.read_csv("data/transactions_train.csv")
    y_true = df["categorie"].astype(str)
    y_pred = predict_rules(df)
    mask = y_true.isin(y_pred.unique())
    from sklearn.metrics import f1_score
    print("F1 macro baseline (train complet):", round(f1_score(y_true[mask], y_pred[mask], average="macro"), 4))
