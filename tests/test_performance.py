"""Test de performance : import de 1000 lignes avec categorisation < 10 secondes."""
import time
from fastapi.testclient import TestClient
from app.main import app
from tests.test_kalpe import override_get_db, TestingSessionLocal
from app.database import Base
from app.models import Category

# Reutilise la base de test en memoire/fichier configuree dans test_kalpe.py
def setup_module(module):
    Base.metadata.drop_all(bind=TestingSessionLocal.kw["bind"])
    Base.metadata.create_all(bind=TestingSessionLocal.kw["bind"])
    db = TestingSessionLocal()
    if db.query(Category).count() == 0:
        db.add(Category(code="ALIM", libelle="Alimentation", type="depense"))
        db.add(Category(code="TRANSP", libelle="Transport", type="depense"))
        db.add(Category(code="FACTURE", libelle="Eau et electricite", type="depense"))
        db.commit()
    db.close()

def test_import_1000_lignes_sous_10_secondes():
    lines = ["Transaction ID,Timestamp,Description,Amount,Currency"]
    for i in range(1000):
        lines.append(f"WVPERF{i:04d},2026-03-15T12:00:00Z,Marché Mermoz {i},-{1500 + (i % 500)},XOF")
    csv_content = "\n".join(lines) + "\n"

    client = TestClient(app)
    client.post("/register", data={"user_id": "U9999", "email": "perf@test.local", "password": "secret123"}, follow_redirects=False)

    t0 = time.perf_counter()
    r = client.post("/import/wave", files={"file": ("perf1000.csv", csv_content, "text/csv")})
    elapsed = time.perf_counter() - t0

    assert r.status_code == 200
    assert r.json()["imported"] == 1000
    assert elapsed < 10.0, f"Import 1000 lignes trop lent : {elapsed:.2f}s"
    print(f"\nImport 1000 lignes + categorisation : {elapsed:.2f}s")
