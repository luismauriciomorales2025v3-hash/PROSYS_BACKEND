import os

from fastapi import (
    Depends,
    FastAPI,
    HTTPException,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.database import get_db
from app.routers import pacientes, auth, admin, diagnostico, consulta, admin_modelos, epidemiologia, clusters

app = FastAPI(
    title="ProSys API",
    description=(
        "Backend del sistema experto "
        "respiratorio ProSys."
    ),
    version="1.0.0",
)


# =====================================================
# CORS
# =====================================================

origenes_permitidos = [
    "http://localhost:4200",
    "http://127.0.0.1:4200",
    "https://prosys-frontend.pages.dev",
]

frontend_url = os.getenv(
    "FRONTEND_URL"
)

if frontend_url:
    frontend_url = (
        frontend_url
        .strip()
        .rstrip("/")
    )

    if (
        frontend_url
        and frontend_url
        not in origenes_permitidos
    ):
        origenes_permitidos.append(
            frontend_url
        )


app.add_middleware(
    CORSMiddleware,
    allow_origins=origenes_permitidos,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    max_age=86400,
)

# ROUTERS
app.include_router(pacientes.router)
app.include_router(auth.router)
app.include_router(admin.router)
app.include_router(diagnostico.router)
app.include_router(consulta.router)
app.include_router(admin_modelos.router)
app.include_router(admin_modelos.router_auditoria_fase1)
app.include_router(epidemiologia.router)
app.include_router(clusters.router)

# ENDPOINTS GENERALES

@app.get(
    "/",
    tags=["Sistema"],
)
def read_root() -> dict:
    """
    Endpoint raíz del backend.
    """

    return {
        "mensaje": (
            "Bienvenido al backend de ProSys "
            "- Sistema Experto Respiratorio"
        ),
        "version": "1.0.0",
        "documentacion": "/docs",
    }


@app.get(
    "/health",
    tags=["Sistema"],
)
def health_check() -> dict:
    """
    Comprueba que la aplicación FastAPI
    se encuentra activa.
    """

    return {
        "status": "ok",
        "sistema": "ProSys Backend",
        "version": "1.0.0",
    }


if os.getenv("APP_ENV", "").strip().lower() in {"dev", "development", "local"}:
    @app.get(
        "/test-db",
        tags=["Sistema"],
    )
    def test_database_connection(
        db: Session = Depends(get_db),
    ) -> dict:
        """
        Comprueba la conexión del backend con PostgreSQL (solo en desarrollo local).
        """

        try:
            db.execute(text("SELECT 1;")).scalar()

            return {
                "estado": "conexion_exitosa",
                "base_datos": "PostgreSQL",
            }

        except Exception as error:
            raise HTTPException(
                status_code=(
                    status
                    .HTTP_503_SERVICE_UNAVAILABLE
                ),
                detail=(
                    "No fue posible establecer "
                    "conexión con la base de datos."
                ),
            ) from error
