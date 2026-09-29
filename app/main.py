from fastapi import FastAPI, Depends
from sqlalchemy.orm import Session
from sqlalchemy import text
from app.dependencies import get_db

app = FastAPI(title="Prosys API", version="1.0")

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