from datetime import datetime, timezone
from sqlalchemy import String, Integer, DateTime, Float, ForeignKey, UniqueConstraint, Index
from sqlalchemy.orm import Mapped, mapped_column
from .database import Base

class User(Base):
    __tablename__ = "users"
    id: Mapped[str] = mapped_column(String(20), primary_key=True)
    email: Mapped[str] = mapped_column(String(150), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    age: Mapped[int | None] = mapped_column(Integer, nullable=True)
    sexe: Mapped[str | None] = mapped_column(String(20), nullable=True)
    profession: Mapped[str | None] = mapped_column(String(100), nullable=True)
    ville: Mapped[str | None] = mapped_column(String(100), nullable=True)
    revenu_mensuel: Mapped[int | None] = mapped_column(Integer, nullable=True)
    logement: Mapped[str | None] = mapped_column(String(50), nullable=True)
    date_inscription: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc))

class Category(Base):
    __tablename__ = "categories"
    code: Mapped[str] = mapped_column(String(20), primary_key=True)
    libelle: Mapped[str] = mapped_column(String(100))
    type: Mapped[str] = mapped_column(String(20))

class Transaction(Base):
    __tablename__ = "transactions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaction_id: Mapped[str] = mapped_column(String(50), unique=True, index=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    date_heure: Mapped[datetime] = mapped_column(DateTime, index=True)
    source: Mapped[str] = mapped_column(String(30))
    type_operation: Mapped[str] = mapped_column(String(50))
    libelle: Mapped[str] = mapped_column(String(255))
    montant_fcfa: Mapped[int] = mapped_column(Integer)
    sens: Mapped[str] = mapped_column(String(10))
    categorie: Mapped[str | None] = mapped_column(ForeignKey("categories.code"), nullable=True, index=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    __table_args__ = (Index("ix_tx_user_date", "user_id", "date_heure"),)

class Correction(Base):
    __tablename__ = "corrections"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaction_id: Mapped[str] = mapped_column(String(50), index=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    libelle: Mapped[str] = mapped_column(String(255))
    categorie_initiale: Mapped[str] = mapped_column(String(20))
    categorie_corrigee: Mapped[str] = mapped_column(String(20))
    date_correction: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc))
    __table_args__ = (Index("ix_corr_user_date", "user_id", "date_correction"),)

class Budget(Base):
    __tablename__ = "budgets"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    categorie: Mapped[str] = mapped_column(ForeignKey("categories.code"), index=True)
    plafond_mensuel_fcfa: Mapped[int] = mapped_column(Integer)
    __table_args__ = (UniqueConstraint("user_id", "categorie", name="uq_budget_user_cat"),)

