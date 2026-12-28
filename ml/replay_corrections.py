"""Rejeu chronologique des corrections utilisateur pour produire corrections_rejeu.csv."""
from __future__ import annotations
import re
import unicodedata
from collections import defaultdict, Counter
from pathlib import Path
import pandas as pd
from rapidfuzz import fuzz

ROOT = Path(__file__).resolve().parent.parent
CORR = ROOT / "data" / "corrections_utilisateurs.csv"
PRED_DIR = ROOT / "predictions"
PRED_DIR.mkdir(exist_ok=True)


def norm_key(s: str) -> str:
    s = str(s or "").lower()
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\b(paiem?ents?|paie|march?ands?|march?e|marc|cb|achat)\b", " ", s)
    s = re.sub(r"\b\d+\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def main():
    corr = pd.read_csv(CORR)
    print("Corrections brutes:", len(corr))
    corr["date_correction_dt"] = pd.to_datetime(corr["date_correction"], errors="coerce")
    corr["_orig_order"] = range(len(corr))
    corr = corr.sort_values(["date_correction_dt", "_orig_order"], kind="mergesort").reset_index(drop=True)
    corr["key"] = corr["libelle"].map(norm_key)

    seen_pairs: dict[str, set[tuple[str, str]]] = defaultdict(set)
    user_mem: dict[str, dict[str, str]] = defaultdict(dict)
    user_ci_pref: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))

    proposals = {}
    scorable = 0
    correct = 0
    first_unpredictable = 0

    for _, row in corr.iterrows():
        uid = str(row["user_id"]).strip().upper()
        key = row["key"]
        ci = str(row["categorie_initiale"]).strip()
        cc = str(row["categorie_corrigee"]).strip()
        tid = str(row["transaction_id"]).strip()

        pairs = seen_pairs[uid]
        mem = user_mem[uid]
        pair_known = (ci, cc) in pairs

        if not pair_known:
            proposal = ci
            first_unpredictable += 1
        else:
            scorable += 1
            if key in mem:
                proposal = mem[key]
            else:
                best_key, best_score = None, 0
                for k in mem.keys():
                    score = fuzz.token_set_ratio(key, k)
                    if score > best_score:
                        best_score = score
                        best_key = k
                if best_key is not None and best_score >= 82:
                    proposal = mem[best_key]
                elif user_ci_pref[uid][ci]:
                    proposal = user_ci_pref[uid][ci].most_common(1)[0][0]
                else:
                    proposal = ci
            if proposal == cc:
                correct += 1

        proposals[tid] = proposal
        pairs.add((ci, cc))
        mem[key] = cc
        user_ci_pref[uid][ci][cc] += 1

    out = corr[["transaction_id"]].copy()
    out["categorie_proposee"] = out["transaction_id"].astype(str).str.strip().map(proposals)
    out.to_csv(PRED_DIR / "corrections_rejeu.csv", index=False)

    rate = (correct / scorable) if scorable else 0.0
    print("Premieres paires non devinables:", first_unpredictable)
    print("Lignes evaluables au rejeu:", scorable)
    print("Taux d'apprentissage au rejeu:", round(rate, 4))
    print("corrections_rejeu.csv genere:", len(out), "lignes")
    print("Doublons transaction_id:", int(out["transaction_id"].duplicated().sum()))
    print("Valeurs manquantes:", int(out.isna().sum().sum()))


if __name__ == "__main__":
    main()
