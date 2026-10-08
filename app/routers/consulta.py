from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.consulta import Consulta
from app.schemas.consulta import ConsultaCreate, ConsultaResponse

router = APIRouter(prefix="/consultas", tags=["Consultas"])

# CREAR
@router.post("/", response_model=ConsultaResponse, status_code=status.HTTP_201_CREATED)
def crear_consulta(consulta: ConsultaCreate, db: Session = Depends(get_db)):
    nueva_consulta = Consulta(**consulta.model_dump())
    db.add(nueva_consulta)
    db.commit()
    db.refresh(nueva_consulta)
    return nueva_consulta

# ELIMINAR
@router.delete("/{id_consulta}", status_code=status.HTTP_204_NO_CONTENT)
def eliminar_consulta(id_consulta: int, db: Session = Depends(get_db)):
    consulta_db = (
        db.query(Consulta).filter(Consulta.id_consulta == id_consulta).first()
    )

    if not consulta_db:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"La consulta con id {id_consulta} no existe",
        )

    db.delete(consulta_db)
    db.commit()
    return None

# Listar Parametrizada
@router.get("/", response_model=List[ConsultaResponse])
def listar_consultas(salto: int = 0, limite: int = 10, db: Session = Depends(get_db)):
    consultas = db.query(Consulta).offset(salto).limit(limite).all()
    return consultas