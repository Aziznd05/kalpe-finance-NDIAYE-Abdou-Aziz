"""Categorisation EF5 + correction apprise EF6 prioritaire par utilisateur."""
from __future__ import annotations
import re
import unicodedata
from pathlib import Path
import joblib
import pandas as pd
from rapidfuzz import fuzz

ROOT = Path(__file__).resolve().parent.parent.parent
MODEL_PATH = ROOT / "ml" / "artifacts" / "categorizer.joblib"

_MODEL = None
if MODEL_PATH.exists():
    try:
        _MODEL = joblib.load(MODEL_PATH)
    except Exception:
        _MODEL = None


def norm_key(s: str) -> str:
    s = str(s or "").lower()
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\b(paiem?ents?|paie|march?ands?|march?e|marc|cb|achat)\b", " ", s)
    s = re.sub(r"\b\d+\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def resolve_from_memory(libelle: str, memory: dict[str, str]) -> tuple[str | None, float]:
    key = norm_key(libelle)
    if not key or not memory:
        return None, 0.0
    if key in memory:
        return memory[key], 1.0
    best_cat, best_score = None, 0.0
    for k, cat in memory.items():
        score = fuzz.token_set_ratio(key, k)
        if score > best_score:
            best_score = score
            best_cat = cat
    if best_cat and best_score >= 85:
        return best_cat, round(best_score / 100.0, 3)
    return None, 0.0


def _transform_and_predict_model(sub: pd.DataFrame):
    """Supporte le pipeline enrichi (preprocessor) et l'ancien (features)."""
    from ml.features import build_features, norm_text

    steps = getattr(_MODEL, "named_steps", {})
    if "preprocessor" in steps and "clf" in steps:
        feats = build_features(sub)
        X = steps["preprocessor"].transform(feats)
        clf = steps["clf"]
    elif "features" in steps and "clf" in steps:
        text = (
            sub["type_operation"].fillna("").astype(str).str.lower() + " " +
            sub["source"].fillna("").astype(str).str.lower() + " " +
            sub["sens"].fillna("").astype(str).str.lower() + " " +
            sub["libelle"].fillna("").map(norm_text)
        )
        X = steps["features"].transform(text)
        clf = steps["clf"]
    else:
        return None, None

    preds = clf.predict(X)
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(X).max(axis=1)
    else:
        probs = [0.75] * len(preds)
    return preds, probs


def predict_rows(df: pd.DataFrame, memory: dict[str, str]) -> list[tuple[str, float]]:
    """Retourne [(categorie, confidence), ...] pour chaque ligne du DataFrame."""
    results: list[tuple[str, float] | None] = [None] * len(df)
    to_model_idx = []

    for i, lib in enumerate(df["libelle"].fillna("")):
        cat, conf = resolve_from_memory(lib, memory)
        if cat:
            results[i] = (cat, conf)
        else:
            to_model_idx.append(i)

    if to_model_idx and _MODEL is not None:
        sub = df.iloc[to_model_idx].copy()
        try:
            preds, probs = _transform_and_predict_model(sub)
        except Exception:
            preds, probs = None, None
        if preds is not None and probs is not None:
            for idx, cat, conf in zip(to_model_idx, preds, probs):
                results[idx] = (str(cat), round(float(conf), 3))

    if any(r is None for r in results):
        from ml.baseline_rules import classify_row
        for i, r in enumerate(results):
            if r is None:
                cat = classify_row(df.iloc[i].to_dict())
                results[i] = (cat, 0.30)

    return [r for r in results if r is not None]
