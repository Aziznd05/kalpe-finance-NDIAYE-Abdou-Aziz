"""Authentification par session + hachage PBKDF2 (stdlib, compatible Python 3.14)."""
from __future__ import annotations
import hashlib
import hmac
import os
from fastapi import Request, HTTPException
from sqlalchemy.orm import Session
from .models import User

ITERATIONS = 120_000

def hash_password(password: str) -> str:
    salt = os.urandom(16).hex()
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), ITERATIONS).hex()
    return f"pbkdf2_sha256${ITERATIONS}${salt}${dk}"

def verify_password(password: str, stored_hash: str) -> bool:
    try:
        algo, iter_s, salt, expected = stored_hash.split("$")
        if algo != "pbkdf2_sha256":
            return False
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), int(iter_s)).hex()
        return hmac.compare_digest(dk, expected)
    except Exception:
        return False

def current_user_optional(request: Request, db: Session) -> User | None:
    uid = request.session.get("user_id")
    if not uid:
        return None
    return db.get(User, uid)

def require_user(request: Request, db: Session) -> User:
    u = current_user_optional(request, db)
    if not u:
        raise HTTPException(status_code=307, headers={"Location": "/login"})
    return u
