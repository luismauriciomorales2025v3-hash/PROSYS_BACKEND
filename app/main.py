from fastapi import FastAPI, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from sqlalchemy import text
from app.database import get_db

#Se importa la ruta configurada
from app.routers import pacientes, auth, admin
app = FastAPI(title="Prosys API", version="1.0")

#Configurar las CORS, para que el FrontEnd consulte la API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:4200",
        "https://prosys-frontend.pages.dev"
        ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(pacientes.router)
app.include_router(auth.router)
app.include_router(admin.router)




@app.get("/")
def read_root():
    return {"mensaje": "¡Bienvenido al backend de Prosys - Sistema Experto!"}

# Endpoint para probar la conexión a Supabase
@app.get("/test-db")
def test_database_connection(db: Session = Depends(get_db)):
    try:
        result = db.execute(text("SELECT version();")).scalar()
        return {
            "estado": "¡Conexión exitosa a Supabase 🚀!",
            "version_postgresql": result
        }
    except Exception as e:
        return {
            "estado": "Error de conexión ❌",
            "detalles": str(e)
        }