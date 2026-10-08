from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.detalle_consulta import DetalleConsulta
from app.schemas.detalle_consulta import DetalleConsultaCreate, DetalleConsultaResponse

router = APIRouter(prefix="/detalles-consultas", tags=["Detalles Consultas"])

# CREAR
@router.post("/", response_model=DetalleConsultaResponse, status_code=status.HTTP_201_CREATED)
def crear_detalle_consulta(detalle_consulta: DetalleConsultaCreate, db: Session = Depends(get_db)):
    nuevo_detalle = DetalleConsulta(**detalle_consulta.model_dump())
    db.add(nuevo_detalle)
    db.commit()
    db.refresh(nuevo_detalle)
    return nuevo_detalle

# ELIMINAR
@router.delete("/{id_detalle}", status_code=status.HTTP_204_NO_CONTENT)
def eliminar_detalle_consulta(id_detalle: int, db: Session = Depends(get_db)):
    detalle_db = (
        db.query(DetalleConsulta).filter(DetalleConsulta.id_detalle == id_detalle).first()
    )

    if not detalle_db:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"El detalle de consulta con id {id_detalle} no existe",
        )

    db.delete(detalle_db)
    db.commit()
    return None

# Listar Parametrizada
@router.get("/", response_model=List[DetalleConsultaResponse])
def listar_detalles_consultas(salto: int = 0, limite: int = 10, db: Session = Depends(get_db)):
    detalles = db.query(DetalleConsulta).offset(salto).limit(limite).all()
    return detalles