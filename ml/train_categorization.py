"""Entrainement categorisation optimise (baseline + modele appris) et categories_test.csv."""
import json
import re
import unicodedata
from pathlib import Path

import joblib
import pandas as pd
from scipy import sparse
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from baseline_rules import predict_rules

ROOT = Path(__file__).resolve().parent.parent
TRAIN = ROOT / "data" / "transactions_train.csv"
TEST = ROOT / "data" / "transactions_test.csv"
CATS = ROOT / "data" / "categories.csv"
PRED_DIR = ROOT / "predictions"
ML_DIR = ROOT / "ml"
ART_DIR = ML_DIR / "artifacts"
PRED_DIR.mkdir(exist_ok=True)
ART_DIR.mkdir(parents=True, exist_ok=True)


def norm_text(s: str) -> str:
    s = str(s or "").lower()
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\b\d+\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def build_text(df: pd.DataFrame) -> pd.Series:
    return (
        df["type_operation"].fillna("").astype(str).str.lower() + " " +
        df["source"].fillna("").astype(str).str.lower() + " " +
        df["sens"].fillna("").astype(str).str.lower() + " " +
        df["libelle"].fillna("").map(norm_text)
    )


def main():
    cats = pd.read_csv(CATS)
    valid_cats = set(cats["code"])

    train = pd.read_csv(TRAIN)
    test = pd.read_csv(TEST)

    print("Train brut:", len(train), "Test:", len(test))

    train = train.drop_duplicates(subset=["transaction_id"], keep="first").copy()
    train = train[train["categorie"].isin(valid_cats)].copy()
    train = train[train["libelle"].notna() & (train["libelle"].astype(str).str.strip() != "")].copy()

    print("Train apres nettoyage:", len(train))

    train["text"] = build_text(train)
    test["text"] = build_text(test)

    X_text = train["text"]
    y = train["categorie"].astype(str)
    groups = train["user_id"]

    y_base = predict_rules(train)
    f1_base = f1_score(y, y_base, average="macro")
    print("F1 macro baseline (regles):", round(f1_base, 4))

    # Vectorisation unique (non supervisee, pas de fuite de labels)
    print("Vectorisation TF-IDF unique en cours...")
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=40000, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=5, max_features=30000, sublinear_tf=True)),
    ])
    X_sparse = features.fit_transform(X_text)
    print("Matrice TF-IDF:", X_sparse.shape, "nnz:", X_sparse.nnz)

    # Validation croisee par utilisateur (3 folds, sequentiel)
    gkf = GroupKFold(n_splits=3)
    y_cv = pd.Series(index=train.index, dtype=object)

    print("Validation GroupKFold (3 folds) en cours...")
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_sparse, y, groups), start=1):
        clf = LinearSVC(C=1.0, class_weight="balanced", random_state=42)
        clf.fit(X_sparse[tr_idx], y.iloc[tr_idx])
        y_cv.iloc[va_idx] = clf.predict(X_sparse[va_idx])
        print(f"Fold {fold}/3 termine")

    f1_cv = f1_score(y, y_cv, average="macro")
    print("F1 macro modele appris (GroupKFold):", round(f1_cv, 4))

    labels = sorted(y.unique())
    cm = confusion_matrix(y, y_cv, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(ML_DIR / "confusion_matrix.csv")
    report_txt = classification_report(y, y_cv, digits=4)
    (ML_DIR / "classification_report.txt").write_text(report_txt, encoding="utf-8")
    print(report_txt)

    err_df = train.assign(pred=y_cv)
    err_df = err_df[err_df["categorie"].astype(str) != err_df["pred"].astype(str)]
    err_df[["transaction_id", "user_id", "source", "type_operation", "sens", "libelle", "categorie", "pred"]].head(50).to_csv(
        ML_DIR / "top_errors.csv", index=False
    )

    metrics = {
        "f1_macro_baseline_rules": round(float(f1_base), 4),
        "f1_macro_model_groupkfold": round(float(f1_cv), 4),
        "n_train_rows_used": int(len(train)),
        "n_test_rows": int(len(test)),
        "labels": labels,
    }
    (ML_DIR / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Modele final calibre sur la matrice deja vectorisee
    print("Entrainement modele final calibre...")
    clf_final = CalibratedClassifierCV(
        LinearSVC(C=1.0, class_weight="balanced", random_state=42),
        cv=3,
        method="sigmoid",
    )
    clf_final.fit(X_sparse, y)

    final_pipeline = Pipeline([("features", features), ("clf", clf_final)])
    joblib.dump(final_pipeline, ART_DIR / "categorizer.joblib")

    # Prediction test
    print("Prediction sur transactions_test...")
    pred_test = clf_final.predict(features.transform(test["text"]))
    out = pd.DataFrame({
        "transaction_id": test["transaction_id"],
        "categorie_predite": pred_test,
    }).drop_duplicates(subset=["transaction_id"], keep="first")
    out.to_csv(PRED_DIR / "categories_test.csv", index=False)

    print("categories_test.csv genere:", len(out), "lignes")
    print("Doublons transaction_id:", int(out["transaction_id"].duplicated().sum()))
    print("Valeurs manquantes:", int(out.isna().sum().sum()))


if __name__ == "__main__":
    main()
