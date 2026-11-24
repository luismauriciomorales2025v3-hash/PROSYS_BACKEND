import os
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt
from dotenv import load_dotenv

load_dotenv()

SECRET_KEY = os.getenv("SECRET_KEY")
if not SECRET_KEY or not SECRET_KEY.strip():
    raise RuntimeError(
        "Error de configuración: La variable de entorno SECRET_KEY es obligatoria "
        "y no está definida en el entorno ni en .env."
    )
ALGORITHM = "HS256"
MINUTOS_EXPIRACION = 60
# Factor de costo OWASP (>= 10). Reduce ~4x el tiempo de CPU en Render Free (0.1 vCPU)
# pasando de ~1.7s (rounds=12) a ~0.4s (rounds=10) manteniendo seguridad estándar.
BCRYPT_ROUNDS = max(10, int(os.getenv("BCRYPT_ROUNDS", "10")))


def cifrar_password(password: str) -> str:
    """Convierte la contraseña en un hash bcrypt para guardarlo en la BD."""
    hash_bytes = bcrypt.hashpw(
        password.encode("utf-8"),
        bcrypt.gensalt(rounds=BCRYPT_ROUNDS),
    )
    return hash_bytes.decode("utf-8")


def necesita_rehash_password(password_hash: str) -> bool:
    """Indica si el hash bcrypt tiene un costo superior al configurado (ej. $2b$12$ -> $2b$10$)."""
    if not password_hash or not password_hash.startswith("$2"):
        return False
    partes = password_hash.split("$")
    if len(partes) < 4:
        return False
    try:
        costo_actual = int(partes[2])
    except ValueError:
        return False
    return costo_actual > BCRYPT_ROUNDS


def verificar_password(password: str, password_hash: str) -> bool:
    """Compara la contraseña escrita con el hash guardado."""
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:
        return False


def crear_token(id_usuario: int) -> str:
    """Crea el token JWT con el id del usuario. Dura 60 minutos."""
    expira = datetime.now(timezone.utc) + timedelta(minutes=MINUTOS_EXPIRACION)
    payload = {"sub": str(id_usuario), "exp": expira}
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def leer_token(token: str):
    """Devuelve el id del usuario si el token es válido; si no, devuelve None."""
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return int(payload["sub"])
    except (jwt.PyJWTError, KeyError, ValueError):
        return None