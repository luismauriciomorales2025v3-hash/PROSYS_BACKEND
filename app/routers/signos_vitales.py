from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.signos_vitales import SignosVitales
from app.schemas.signos_vitales import Signos_VitalesCreate, Signos_VitalesResponse

router = APIRouter(prefix="/signos-vitales", tags=["Signos Vitales"])

# CREAR
@router.post("/", response_model=Signos_VitalesResponse, status_code=status.HTTP_201_CREATED)
def crear_signos_vitales(signos_vitales: Signos_VitalesCreate, db: Session = Depends(get_db)):
    nuevo_registro = SignosVitales(**signos_vitales.model_dump())
    db.add(nuevo_registro)
    db.commit()
    db.refresh(nuevo_registro)
    return nuevo_registro

# ELIMINAR
@router.delete("/{id_signos}", status_code=status.HTTP_204_NO_CONTENT)
def eliminar_signos_vitales(id_signos: int, db: Session = Depends(get_db)):
    signos_db = (
        db.query(SignosVitales).filter(SignosVitales.id_signos == id_signos).first()
    )

    if not signos_db:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"El registro de signos vitales con id {id_signos} no existe",
        )

    db.delete(signos_db)
    db.commit()
    return None

# Listar Parametrizada
@router.get("/", response_model=List[Signos_VitalesResponse])
def listar_signos_vitales(salto: int = 0, limite: int = 10, db: Session = Depends(get_db)):
    registros = db.query(SignosVitales).offset(salto).limit(limite).all()
    return registros