from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.especialista import Especialista
from app.schemas.especialista import EspecialistaCreate, EspecialistaResponse

router = APIRouter(prefix="/especialistas", tags=["Especialistas"])

# CREAR
@router.post("/", response_model=EspecialistaResponse, status_code=status.HTTP_201_CREATED)
def crear_especialista(especialista: EspecialistaCreate, db: Session = Depends(get_db)):
    nuevo_especialista = Especialista(**especialista.model_dump())
    db.add(nuevo_especialista)
    db.commit()
    db.refresh(nuevo_especialista)
    return nuevo_especialista

# ELIMINAR
@router.delete("/{id_especialista}", status_code=status.HTTP_204_NO_CONTENT)
def eliminar_especialista(id_especialista: int, db: Session = Depends(get_db)):
    especialista_db = (
        db.query(Especialista).filter(Especialista.id_especialista == id_especialista).first()
    )

    if not especialista_db:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"El especialista con id {id_especialista} no existe",
        )

    db.delete(especialista_db)
    db.commit()
    return None

# Listar Parametrizada
@router.get("/", response_model=List[EspecialistaResponse])
def listar_especialistas(salto: int = 0, limite: int = 10, db: Session = Depends(get_db)):
    especialistas = db.query(Especialista).offset(salto).limit(limite).all()
    return especialistas