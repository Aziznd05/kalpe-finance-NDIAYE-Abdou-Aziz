"""Tests pytest pour Kalpe Finance (EF1 a EF8)."""
import os
from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base, get_db
from app.main import app
from app.models import User, Transaction, Correction, Category

ROOT = Path(__file__).resolve().parent.parent
TEST_DB = ROOT / "test_kalpe.db"
engine = create_engine(f"sqlite:///{TEST_DB}", connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


app.dependency_overrides[get_db] = override_get_db


@pytest.fixture(autouse=True)
def setup_db():
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    db = TestingSessionLocal()
    if db.query(Category).count() == 0:
        cats = [
            ("ALIM", "Alimentation", "depense"),
            ("RESTO", "Restauration", "depense"),
            ("TRANSP", "Transport", "depense"),
            ("LOGEM", "Logement", "depense"),
            ("FACTURE", "Eau et electricite", "depense"),
            ("TELECOM", "Telephone et internet", "depense"),
            ("SANTE", "Sante", "depense"),
            ("EDUC", "Education et formation", "depense"),
            ("LOISIR", "Loisirs et abonnements", "depense"),
            ("HABILL", "Habillement et beaute", "depense"),
            ("FAMILLE", "Famille et ceremonies", "depense"),
            ("FRAIS", "Frais financiers", "depense"),
            ("EPARGNE", "Epargne et tontine", "neutre"),
            ("RETRAIT", "Retrait d'especes", "neutre"),
            ("REVENU", "Revenus", "revenu"),
        ]
        for code, lib, typ in cats:
            db.add(Category(code=code, libelle=lib, type=typ))
        db.commit()
    db.close()
    yield
    Base.metadata.drop_all(bind=engine)


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def register(client, user_id, email, password):
    return client.post("/register", data={"user_id": user_id, "email": email, "password": password}, follow_redirects=False)


# 1. EF1 : mot de passe hache + page privee redirige
def test_ef1_password_hashed_and_private_redirect(client):
    r = register(client, "U9001", "u9001@test.local", "secret123")
    assert r.status_code == 302
    db = TestingSessionLocal()
    u = db.get(User, "U9001")
    assert u is not None
    assert u.password_hash != "secret123"
    assert u.password_hash.startswith("pbkdf2_sha256$")
    db.close()

    anon = TestClient(app)
    r2 = anon.get("/dashboard", follow_redirects=False)
    assert r2.status_code in (302, 307)


# 2. EF3 : import Wave + lignes rejetees listees
def test_ef3_import_wave_and_rejected(client):
    register(client, "U0601", "u0601@test.local", "secret123")
    csv_ok = "Transaction ID,Timestamp,Description,Amount,Currency\nWV001,2026-01-05T10:00:00Z,Marché Mermoz,-5000,XOF\n"
    r = client.post("/import/wave", files={"file": ("wave.csv", csv_ok, "text/csv")})
    assert r.status_code == 200
    data = r.json()
    assert data["imported"] == 1

    csv_bad = "Transaction ID,Timestamp,Description,Amount,Currency\nWV002,INVALID_DATE,Test,-1000,XOF\n"
    r2 = client.post("/import/wave", files={"file": ("bad.csv", csv_bad, "text/csv")})
    assert r2.status_code == 200
    assert r2.json()["rejected_count"] == 1
    assert len(r2.json()["rejets"]) == 1


# 3. EF3 : import Orange Money (cp1252, point-virgule, FCFA)
def test_ef3_import_orange_money(client):
    register(client, "U0602", "u0602@test.local", "secret123")
    om_csv = "Reference;Date;Operation;Libelle;Sens;Montant\nOM001;15/02/2026 10:30;paiement_marchand;SENELEC facture 123;Debit;5000 FCFA\n"
    content = om_csv.encode("cp1252")
    r = client.post("/import/om", files={"file": ("om.csv", content, "text/csv")})
    assert r.status_code == 200
    assert r.json()["imported"] == 1


# 4. EF3 : import Banque (BOM, 3 lignes d'en-tete, debit/credit)
def test_ef3_import_banque(client):
    register(client, "U0603", "u0603@test.local", "secret123")
    bank_csv = (
        "\ufeffRELEVE DE COMPTE;U0603\n"
        "Periode;01/01/2026 au 30/06/2026\n"
        "\n"
        "Date operation;Libelle;Debit;Credit\n"
        "04/01/2026;Agence immobiliere;44 000,00;\n"
        "28/01/2026;VIR SALAIRE;;286 000,00\n"
    )
    r = client.post("/import/banque", files={"file": ("bank.csv", bank_csv.encode("utf-8"), "text/csv")})
    assert r.status_code == 200
    assert r.json()["imported"] == 2


# 5. EF4 : dedoublonnage Wave sur le mois de mars
def test_ef4_wave_march_deduplicated(client):
    register(client, "U0604", "u0604@test.local", "secret123")
    t1 = (
        "Transaction ID,Timestamp,Description,Amount,Currency\n"
        "WV_MARS,2026-03-10T10:00:00Z,Restaurant Awa,-3000,XOF\n"
    )
    mj = (
        "Transaction ID,Timestamp,Description,Amount,Currency\n"
        "WV_MARS,2026-03-10T10:00:00Z,Restaurant Awa,-3000,XOF\n"
        "WV_AVRIL,2026-04-02T12:00:00Z,Marché Plateau,-2000,XOF\n"
    )
    r1 = client.post("/import/wave", files={"file": ("t1.csv", t1, "text/csv")})
    r2 = client.post("/import/wave", files={"file": ("mj.csv", mj, "text/csv")})
    assert r1.json()["imported"] == 1
    assert r2.json()["imported"] == 1
    db = TestingSessionLocal()
    tx_ids = [t.transaction_id for t in db.query(Transaction).filter(Transaction.user_id == "U0604").all()]
    db.close()
    assert tx_ids.count("WV_MARS") == 1
    assert len(tx_ids) == 2


# 6. EF2 : cloisonnement entre utilisateurs (403 / 404)
def test_ef2_isolation_users(client):
    register(client, "U9002", "u9002@test.local", "secret123")
    csv_a = "Transaction ID,Timestamp,Description,Amount,Currency\nTX_A,2026-02-01T10:00:00Z,Test A,-1000,XOF\n"
    client.post("/import/wave", files={"file": ("a.csv", csv_a, "text/csv")})
    client.get("/logout")

    register(client, "U9003", "u9003@test.local", "secret123")
    r403 = client.get("/api/transactions/TX_A")
    assert r403.status_code == 403
    r404 = client.get("/api/transactions/INEXISTANT")
    assert r404.status_code == 404


# 7. EF5 : categorisation + score de confiance a l'import
def test_ef5_confidence_assigned(client):
    register(client, "U0605", "u0605@test.local", "secret123")
    csv_ok = "Transaction ID,Timestamp,Description,Amount,Currency\nWV_C,2026-01-12T10:00:00Z,Pharmacie Keur-Massar,-4000,XOF\n"
    client.post("/import/wave", files={"file": ("c.csv", csv_ok, "text/csv")})
    db = TestingSessionLocal()
    tx = db.query(Transaction).filter(Transaction.transaction_id == "WV_C").first()
    db.close()
    assert tx is not None
    assert tx.categorie is not None
    assert tx.confidence is not None
    assert 0.0 <= float(tx.confidence) <= 1.0


# 8. EF6 : correction apprise limitee a l'utilisateur
def test_ef6_learned_correction_per_user(client):
    register(client, "U9004", "u9004@test.local", "secret123")
    csv1 = (
        "Transaction ID,Timestamp,Description,Amount,Currency\n"
        "TX_DIOP_1,2026-01-10T10:00:00Z,Ets Diop,-2000,XOF\n"
        "TX_DIOP_2,2026-01-15T10:00:00Z,PAIEMENT MARCHAND Ets Diop,-2500,XOF\n"
    )
    client.post("/import/wave", files={"file": ("d1.csv", csv1, "text/csv")})

    # Correction sur TX_DIOP_1 vers FAMILLE
    r_corr = client.post("/transactions/TX_DIOP_1/correction", data={"categorie": "FAMILLE"})
    assert r_corr.status_code == 200

    # Re-import d'une nouvelle operation chez le meme commercant
    csv2 = "Transaction ID,Timestamp,Description,Amount,Currency\nTX_DIOP_3,2026-02-01T10:00:00Z,Ets Diop,-3000,XOF\n"
    client.post("/import/wave", files={"file": ("d2.csv", csv2, "text/csv")})

    db = TestingSessionLocal()
    tx3 = db.query(Transaction).filter(Transaction.transaction_id == "TX_DIOP_3").first()
    assert tx3 is not None
    assert tx3.categorie == "FAMILLE"
    db.close()

    # Un autre utilisateur ne doit pas heriter de la correction
    client.get("/logout")
    register(client, "U9005", "u9005@test.local", "secret123")
    csv_other = "Transaction ID,Timestamp,Description,Amount,Currency\nTX_DIOP_4,2026-02-02T10:00:00Z,Ets Diop,-3000,XOF\n"
    client.post("/import/wave", files={"file": ("d3.csv", csv_other, "text/csv")})
    db = TestingSessionLocal()
    tx4 = db.query(Transaction).filter(Transaction.transaction_id == "TX_DIOP_4").first()
    db.close()
    assert tx4 is not None
    assert tx4.categorie != "FAMILLE"
