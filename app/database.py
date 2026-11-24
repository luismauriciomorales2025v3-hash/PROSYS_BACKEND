import os

from dotenv import load_dotenv

from sqlalchemy import create_engine
from sqlalchemy.orm import (
    declarative_base,
    sessionmaker,
)


load_dotenv()


DATABASE_URL = os.getenv(
    "DATABASE_URL"
)


if not DATABASE_URL:
    raise ValueError(
        "No se encontró DATABASE_URL "
        "en el archivo .env."
    )


POOL_SIZE = int(os.getenv("DB_POOL_SIZE", "20"))
MAX_OVERFLOW = int(os.getenv("DB_MAX_OVERFLOW", "30"))
POOL_TIMEOUT = int(os.getenv("DB_POOL_TIMEOUT", "30"))
POOL_RECYCLE = int(os.getenv("DB_POOL_RECYCLE", "1800"))

# Si la conexión apunta al Session Pooler de Supabase (.pooler.supabase.com:5432),
# promover automáticamente al Transaction Pooler (:6543) salvo que se desactive
# explícitamente con SUPABASE_USE_TRANSACTION_POOLER=0.
if (
    ".pooler.supabase.com:5432/" in DATABASE_URL
    and os.getenv("SUPABASE_USE_TRANSACTION_POOLER", "1").strip() != "0"
):
    DATABASE_URL = DATABASE_URL.replace(
        ".pooler.supabase.com:5432/",
        ".pooler.supabase.com:6543/",
    )

_engine_kwargs: dict = {
    "pool_pre_ping": True,
}
if not DATABASE_URL.startswith("sqlite"):
    _engine_kwargs.update(
        {
            "pool_size": POOL_SIZE,
            "max_overflow": MAX_OVERFLOW,
            "pool_timeout": POOL_TIMEOUT,
            "pool_recycle": POOL_RECYCLE,
        }
    )

engine = create_engine(
    DATABASE_URL,
    **_engine_kwargs,
)


SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)


Base = declarative_base()


def get_db():
    """
    Proporciona una sesión de base de datos
    a los endpoints de FastAPI.
    """

    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()