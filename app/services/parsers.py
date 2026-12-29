"""Parseurs des 3 formats de relevés bruts (Wave, Orange Money, Banque) + dédup."""
from __future__ import annotations
import csv
import hashlib
import re
import unicodedata
from datetime import datetime
from pathlib import Path


def normalize_label(s: str) -> str:
    s = str(s or "").lower()
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\b(paiem?ents?|paie|march?ands?|march?e|marc|cb)\b", " ", s)
    s = re.sub(r"\b\d+\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _parse_amount(x) -> int:
    if x is None:
        return 0
    s = str(x).replace("FCFA", "").replace("\xa0", "").replace(" ", "").replace(",", ".").strip()
    if s in ("", "-", "."):
        return 0
    try:
        return int(round(float(s)))
    except ValueError:
        return 0


def _parse_date(s: str) -> datetime | None:
    s = str(s or "").strip()
    for fmt in (
        "%Y-%m-%dT%H:%M:%SZ",
        "%d/%m/%Y %H:%M",
        "%d/%m/%Y",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
    ):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def _read_text_auto(path: Path) -> str:
    for enc in ("utf-8-sig", "cp1252", "latin1"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="latin1", errors="replace")


def _norm_key(k: str) -> str:
    k = str(k or "").lower()
    k = unicodedata.normalize("NFKD", k).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]", "", k)


def _get_by_norm(keys: dict, *candidates: str) -> str:
    normed = {_norm_key(k): v for k, v in keys.items()}
    for c in candidates:
        nc = _norm_key(c)
        if nc in normed:
            return normed[nc]
    return ""


# ---------- WAVE ----------
def parse_wave(path: Path, user_id: str) -> tuple[list[dict], list[dict]]:
    ok, rejected = [], []
    text = _read_text_auto(path)
    reader = csv.DictReader(text.splitlines())
    for row in reader:
        keys = {k.strip(): v for k, v in row.items() if k}
        tid = (keys.get("Transaction ID") or _get_by_norm(keys, "transactionid") or "").strip()
        dt = _parse_date(keys.get("Timestamp") or _get_by_norm(keys, "timestamp") or "")
        raw_amt = (keys.get("Amount") or _get_by_norm(keys, "amount") or "").strip()
        try:
            amt = int(round(float(raw_amt)))
        except ValueError:
            amt = 0
        if not tid or dt is None or amt == 0:
            rejected.append({"ligne": row, "motif": "id/date/montant invalide"})
            continue
        ok.append({
            "transaction_id": tid,
            "user_id": user_id,
            "date_heure": dt,
            "source": "Wave",
            "type_operation": "paiement_marchand",
            "libelle": (keys.get("Description") or _get_by_norm(keys, "description") or "").strip(),
            "montant_fcfa": abs(amt),
            "sens": "credit" if amt > 0 else "debit",
        })
    return ok, rejected


# ---------- ORANGE MONEY ----------
def parse_om(path: Path, user_id: str) -> tuple[list[dict], list[dict]]:
    ok, rejected = [], []
    text = _read_text_auto(path)
    reader = csv.DictReader(text.splitlines(), delimiter=";")
    for row in reader:
        keys = {k.strip(): v for k, v in row.items() if k}
        ref = (_get_by_norm(keys, "Référence", "Reference") or "").strip()
        dt = _parse_date(_get_by_norm(keys, "Date") or "")
        amt = _parse_amount(_get_by_norm(keys, "Montant"))
        sens_raw = (_get_by_norm(keys, "Sens") or "").strip().lower()
        if not ref or dt is None or amt == 0:
            rejected.append({"ligne": row, "motif": "ref/date/montant invalide"})
            continue
        ok.append({
            "transaction_id": ref,
            "user_id": user_id,
            "date_heure": dt,
            "source": "Orange Money",
            "type_operation": (_get_by_norm(keys, "Opération", "Operation") or "").strip(),
            "libelle": (_get_by_norm(keys, "Libellé", "Libelle") or "").strip(),
            "montant_fcfa": abs(amt),
            "sens": "debit" if sens_raw.startswith("d") else "credit",
        })
    return ok, rejected


# ---------- BANQUE ----------
def parse_banque(path: Path, user_id: str) -> tuple[list[dict], list[dict]]:
    ok, rejected = [], []
    lines = _read_text_auto(path).splitlines()
    start_idx = None
    for idx, line in enumerate(lines):
        low = line.lower()
        if "date" in low and "libell" in low:
            start_idx = idx + 1
            break
    if start_idx is None:
        return [], [{"ligne": "", "motif": "en-tête introuvable"}]

    for row in csv.reader(lines[start_idx:], delimiter=";"):
        if not row or len(row) < 4 or not row[0].strip():
            continue
        date_s, libelle, deb_s, cred_s = row[0], row[1], row[2], row[3]
        dt = _parse_date(date_s)
        deb, cred = _parse_amount(deb_s), _parse_amount(cred_s)
        if dt is None or (deb == 0 and cred == 0):
            rejected.append({"ligne": row, "motif": "date/montant invalide"})
            continue
        signed = cred - deb
        h = hashlib.md5(f"{user_id}|{date_s}|{libelle}|{signed}".encode()).hexdigest()[:10]
        ok.append({
            "transaction_id": f"BK-{user_id}-{h}",
            "user_id": user_id,
            "date_heure": dt,
            "source": "Banque",
            "type_operation": "virement_recu" if signed > 0 else "paiement_marchand",
            "libelle": libelle.strip(),
            "montant_fcfa": abs(signed),
            "sens": "credit" if signed > 0 else "debit",
        })
    return ok, rejected


def dedup_by_id(rows: list[dict]) -> tuple[list[dict], int]:
    seen, out = set(), []
    for r in rows:
        tid = r["transaction_id"]
        if tid in seen:
            continue
        seen.add(tid)
        out.append(r)
    return out, len(rows) - len(out)


def load_exports_bruts(folder: Path) -> tuple[list[dict], list[dict], dict]:
    all_rows: list[dict] = []
    all_rejected: list[dict] = []
    stats = {"files": 0, "wave_dups_removed": 0}

    by_user_wave: dict[str, list[dict]] = {}
    for path in sorted(folder.glob("*.csv")):
        name = path.name.lower()
        user_id = name.split("_")[0].upper()
        stats["files"] += 1
        if "_wave_" in name:
            rows, rej = parse_wave(path, user_id)
            by_user_wave.setdefault(user_id, []).extend(rows)
        elif "_orange_money" in name:
            rows, rej = parse_om(path, user_id)
            all_rows.extend(rows)
        elif "_banque" in name:
            rows, rej = parse_banque(path, user_id)
            all_rows.extend(rows)
        else:
            rows, rej = [], []
        all_rejected.extend(rej)

    for uid, rows in by_user_wave.items():
        deduped, n_dups = dedup_by_id(rows)
        stats["wave_dups_removed"] += n_dups
        all_rows.extend(deduped)

    return all_rows, all_rejected, stats
