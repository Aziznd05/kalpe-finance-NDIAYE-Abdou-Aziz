from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from fastapi import FastAPI, Request, Form, UploadFile, File, Depends, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session
from starlette.middleware.sessions import SessionMiddleware

from .database import Base, engine, get_db, settings
from .models import User, Category, Transaction, Correction, Budget
from .auth import hash_password, verify_password, current_user_optional, require_user
from .services.parsers import parse_wave, parse_om, parse_banque, dedup_by_id
from .services.categorizer import predict_rows, norm_key

ROOT = Path(__file__).resolve().parent.parent
PRED_DIR = ROOT / "predictions"
DATA_DIR = ROOT / "data"
CONFIG_DIR = ROOT / "config"


def load_reference_categories(db: Session):
    if db.query(Category).count() == 0:
        cats_path = CONFIG_DIR / "categories.csv"
        if not cats_path.exists():
            cats_path = DATA_DIR / "categories.csv"
        if cats_path.exists():
            df = pd.read_csv(cats_path)
            for _, r in df.iterrows():
                db.add(Category(code=str(r["code"]), libelle=str(r["libelle"]), type=str(r["type"])))
            db.commit()


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    db = next(get_db())
    try:
        load_reference_categories(db)
    finally:
        db.close()
    yield


app = FastAPI(title="Kalpe Finance", lifespan=lifespan)
app.add_middleware(SessionMiddleware, secret_key=settings.SECRET_KEY)
templates = Jinja2Templates(directory=str(ROOT / "app" / "templates"))


@app.get("/", response_class=HTMLResponse)
def root(request: Request, db: Session = Depends(get_db)):
    u = current_user_optional(request, db)
    return RedirectResponse("/dashboard" if u else "/login", status_code=302)


@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    return templates.TemplateResponse(request, "login.html", {"register": False})


@app.get("/register", response_class=HTMLResponse)
def register_page(request: Request):
    return templates.TemplateResponse(request, "login.html", {"register": True})


@app.post("/login")
def login(request: Request, email: str = Form(...), password: str = Form(...), db: Session = Depends(get_db)):
    u = db.query(User).filter(User.email == email.strip().lower()).first()
    if not u or not verify_password(password, u.password_hash):
        return templates.TemplateResponse(
            request, "login.html", {"register": False, "error": "Identifiants invalides"}, status_code=400
        )
    request.session["user_id"] = u.id
    return RedirectResponse("/dashboard", status_code=302)


@app.post("/register")
def register(request: Request, user_id: str = Form(...), email: str = Form(...), password: str = Form(...), db: Session = Depends(get_db)):
    uid = user_id.strip().upper()
    mail = email.strip().lower()
    if db.get(User, uid):
        return templates.TemplateResponse(
            request, "login.html", {"register": True, "error": "Identifiant deja existant"}, status_code=400
        )
    if db.query(User).filter(User.email == mail).first():
        return templates.TemplateResponse(
            request, "login.html", {"register": True, "error": "Email deja utilise"}, status_code=400
        )
    db.add(User(id=uid, email=mail, password_hash=hash_password(password)))
    db.commit()
    request.session["user_id"] = uid
    return RedirectResponse("/dashboard", status_code=302)


@app.get("/logout")
def logout(request: Request):
    request.session.clear()
    return RedirectResponse("/login", status_code=302)


@app.get("/api/transactions/{transaction_id}")
def api_get_transaction(transaction_id: str, request: Request, db: Session = Depends(get_db)):
    u = require_user(request, db)
    tx = db.query(Transaction).filter(Transaction.transaction_id == transaction_id).first()
    if not tx:
        raise HTTPException(status_code=404, detail="Transaction introuvable")
    if tx.user_id != u.id:
        raise HTTPException(status_code=403, detail="Acces interdit")
    return {
        "transaction_id": tx.transaction_id,
        "user_id": tx.user_id,
        "date_heure": tx.date_heure.isoformat() if tx.date_heure else None,
        "source": tx.source,
        "libelle": tx.libelle,
        "montant_fcfa": tx.montant_fcfa,
        "sens": tx.sens,
        "categorie": tx.categorie,
        "confidence": tx.confidence,
    }


def _load_user_memory(db: Session, user_id: str) -> dict[str, str]:
    rows = db.query(Correction).filter(Correction.user_id == user_id).order_by(Correction.date_correction).all()
    mem = {}
    for c in rows:
        mem[norm_key(c.libelle)] = c.categorie_corrigee
    return mem


@app.post("/import/{kind}")
async def import_file(kind: str, request: Request, file: UploadFile = File(...), db: Session = Depends(get_db)):
    u = require_user(request, db)
    kind = kind.lower().strip()
    tmp_path = ROOT / f"tmp_import_{u.id}_{kind}.csv"
    tmp_path.write_bytes(await file.read())
    try:
        if kind == "wave":
            rows, rej = parse_wave(tmp_path, u.id)
        elif kind in ("om", "orange_money"):
            rows, rej = parse_om(tmp_path, u.id)
        elif kind in ("banque", "bank"):
            rows, rej = parse_banque(tmp_path, u.id)
        else:
            raise HTTPException(status_code=400, detail="Format inconnu (wave|om|banque)")
    finally:
        tmp_path.unlink(missing_ok=True)

    rows, n_dups = dedup_by_id(rows)
    mem = _load_user_memory(db, u.id)

    existing_ids = {
        r[0] for r in db.query(Transaction.transaction_id).filter(Transaction.user_id == u.id).all()
    }
    new_rows = [r for r in rows if r["transaction_id"] not in existing_ids]
    n_existing = len(rows) - len(new_rows)

    if new_rows:
        df_new = pd.DataFrame(new_rows)
        preds = predict_rows(df_new, mem)
        for r, (cat, conf) in zip(new_rows, preds):
            db.add(Transaction(
                transaction_id=r["transaction_id"],
                user_id=u.id,
                date_heure=r["date_heure"],
                source=r["source"],
                type_operation=r["type_operation"],
                libelle=r["libelle"],
                montant_fcfa=int(r["montant_fcfa"]),
                sens=r["sens"],
                categorie=cat,
                confidence=float(conf),
            ))
        db.commit()

    return JSONResponse({
        "imported": len(new_rows),
        "duplicates_removed": n_dups,
        "already_in_db": n_existing,
        "rejected_count": len(rej),
        "rejets": rej[:50],
    })


@app.post("/transactions/{transaction_id}/correction")
def correct_transaction(transaction_id: str, request: Request, categorie: str = Form(...), db: Session = Depends(get_db)):
    u = require_user(request, db)
    tx = db.query(Transaction).filter(Transaction.transaction_id == transaction_id).first()
    if not tx:
        raise HTTPException(status_code=404, detail="Transaction introuvable")
    if tx.user_id != u.id:
        raise HTTPException(status_code=403, detail="Acces interdit")

    nouvelle_cat = categorie.strip().upper()
    ancienne_cat = (tx.categorie or "ALIM").strip().upper()
    tx.categorie = nouvelle_cat
    tx.confidence = 1.0
    db.add(Correction(
        transaction_id=tx.transaction_id,
        user_id=u.id,
        libelle=tx.libelle,
        categorie_initiale=ancienne_cat,
        categorie_corrigee=nouvelle_cat,
        date_correction=datetime.now(timezone.utc),
    ))
    db.commit()
    return {"ok": True, "transaction_id": tx.transaction_id, "categorie": tx.categorie}


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard(
    request: Request,
    db: Session = Depends(get_db),
    start: str | None = None,
    end: str | None = None,
):
    u = require_user(request, db)
    q = db.query(Transaction).filter(Transaction.user_id == u.id)
    if start:
        q = q.filter(Transaction.date_heure >= pd.to_datetime(start, errors="coerce"))
    if end:
        q = q.filter(Transaction.date_heure <= pd.to_datetime(end, errors="coerce") + pd.Timedelta(days=1))
    txs = q.order_by(Transaction.date_heure.desc()).all()

    tot_by_cat: dict[str, int] = {}
    tot_by_month: dict[str, int] = {}
    total_debit = 0
    total_credit = 0
    for t in txs:
        if t.sens == "debit":
            c = t.categorie or "AUTRE"
            tot_by_cat[c] = tot_by_cat.get(c, 0) + int(t.montant_fcfa)
            total_debit += int(t.montant_fcfa)
            mk = t.date_heure.strftime("%Y-%m") if t.date_heure else "unknown"
            tot_by_month[mk] = tot_by_month.get(mk, 0) + int(t.montant_fcfa)
        else:
            total_credit += int(t.montant_fcfa)

    # 1) Plafonds depuis data/budgets.csv (utilisateurs train)
    budgets = {}
    bpath = DATA_DIR / "budgets.csv"
    if bpath.exists():
        bdf = pd.read_csv(bpath)
        bdf = bdf[bdf["user_id"].astype(str).str.upper() == u.id]
        for _, r in bdf.iterrows():
            budgets[str(r["categorie"]).upper()] = int(r["plafond_mensuel_fcfa"])

    # 2) Secours pour les utilisateurs de demonstration (U0601 a U0610 non presents dans budgets.csv)
    if not budgets:
        budgets = {
            "ALIM": 35000, "RESTO": 10000, "TRANSP": 15000, "LOGEM": 85000,
            "FACTURE": 15000, "TELECOM": 8000, "SANTE": 5000, "EDUC": 5000,
            "LOISIR": 5000, "HABILL": 8000, "FAMILLE": 20000, "FRAIS": 2000,
        }

    budget_rows = []
    alerts = []
    for cat, plafond in sorted(budgets.items()):
        spent = tot_by_cat.get(cat, 0)
        pct = round(100 * spent / plafond, 1) if plafond else 0
        budget_rows.append({"categorie": cat, "depense": spent, "plafond": plafond, "pct": pct})
        if spent > plafond:
            alerts.append({"categorie": cat, "depense": spent, "plafond": plafond, "depassement": spent - plafond})
    budget_rows.sort(key=lambda x: -x["pct"])

    # 3) Prevision depuis predictions/budget_juillet_2026.csv (utilisateurs train U0001 a U0520)
    forecast_rows = []
    forecast_total = 0
    fpath = PRED_DIR / "budget_juillet_2026.csv"
    if fpath.exists():
        fdf = pd.read_csv(fpath)
        fdf = fdf[fdf["user_id"].astype(str).str.upper() == u.id]
        forecast_rows = fdf.sort_values("montant_prevu", ascending=False).to_dict(orient="records")
        forecast_total = int(sum(r["montant_prevu"] for r in forecast_rows))

    # 4) Secours pour les utilisateurs demo : moyenne mensuelle a partir des transactions importees
    if not forecast_rows and tot_by_cat:
        nb_months = max(1, len(tot_by_month))
        forecast_rows = [
            {"categorie": c, "montant_prevu": int(round(v / nb_months))}
            for c, v in sorted(tot_by_cat.items(), key=lambda x: -x[1])
        ]
        forecast_total = int(sum(r["montant_prevu"] for r in forecast_rows))

    categories = [c.code for c in db.query(Category).order_by(Category.code).all()]
    return templates.TemplateResponse(request, "dashboard.html", {
        "user": u,
        "txs": txs[:300],
        "by_cat": sorted(tot_by_cat.items(), key=lambda x: -x[1]),
        "by_month": sorted(tot_by_month.items()),
        "total_debit": total_debit,
        "total_credit": total_credit,
        "solde": total_credit - total_debit,
        "nb_tx": len(txs),
        "budgets": budgets,
        "budget_rows": budget_rows,
        "budget_total": sum(budgets.values()),
        "alerts": alerts,
        "forecast_rows": forecast_rows,
        "forecast_total": forecast_total,
        "categories": categories,
        "start": start or "",
        "end": end or "",
    })
