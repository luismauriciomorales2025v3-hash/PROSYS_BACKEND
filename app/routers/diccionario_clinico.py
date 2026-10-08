from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.diccionario_clinico import DiccionarioClinico
from app.schemas.diccionario_clinico import DiccionarioClinicoCreate, DiccionarioClinicoResponse

router = APIRouter(prefix="/diccionario-clinico", tags=["Diccionario Clínico"])

# CREAR
@router.post("/", response_model=DiccionarioClinicoResponse, status_code=status.HTTP_201_CREATED)
def crear_diccionario_clinico(concepto: DiccionarioClinicoCreate, db: Session = Depends(get_db)):
    nuevo_concepto = DiccionarioClinico(**concepto.model_dump())
    db.add(nuevo_concepto)
    db.commit()
    db.refresh(nuevo_concepto)
    return nuevo_concepto

# ELIMINAR
@router.delete("/{id_concepto}", status_code=status.HTTP_204_NO_CONTENT)
def eliminar_diccionario_clinico(id_concepto: int, db: Session = Depends(get_db)):
    concepto_db = (
        db.query(DiccionarioClinico).filter(DiccionarioClinico.id_concepto == id_concepto).first()
    )

    if not concepto_db:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"El concepto con id {id_concepto} no existe",
        )

    db.delete(concepto_db)
    db.commit()
    return None

# Listar Parametrizada
@router.get("/", response_model=List[DiccionarioClinicoResponse])
def listar_diccionario_clinico(salto: int = 0, limite: int = 10, db: Session = Depends(get_db)):
    conceptos = db.query(DiccionarioClinico).offset(salto).limit(limite).all()
    return conceptos