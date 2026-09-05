import os
from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from dotenv import load_dotenv

# Carga las variables del archivo .env
load_dotenv()

# Lee la URL de la base de datos
DATABASE_URL = os.getenv("DATABASE_URL")

# Crea el motor de conexión para PostgreSQL
engine = create_engine(DATABASE_URL)

# Crea una sesión local para las peticiones
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Base para definir las tablas
Base = declarative_base()

# Función para obtener la sesión en los endpoints
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()