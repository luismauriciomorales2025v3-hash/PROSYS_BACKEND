from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.paciente import Paciente
from app.schemas.paciente import PacienteCreate, PacienteResponse

# Apuntes
# APIRouter: permite dividir la api en partes
# Depends(get_db): permite conectar a la base de datos en supabase

router = APIRouter(prefix="/pacientes", tags=["Pacientes"])

#CREAR
@router.post("/", response_model=PacienteResponse, status_code=status.HTTP_201_CREATED)
def crear_paciente(paciente: PacienteCreate, db: Session = Depends(get_db)):
    nuevo_paciente = Paciente(**paciente.model_dump())
    db.add(nuevo_paciente)
    db.commit()
    db.refresh(nuevo_paciente)
    return nuevo_paciente

#ELIMINAR
@router.delete("/{id_paciente}", status_code=status.HTTP_204_NO_CONTENT)
def eliminar_paciente(id_paciente: int, db: Session = Depends(get_db)):
    paciente_db =(
        db.query(Paciente).filter(Paciente.id_paciente == id_paciente).first()
    )

    if not paciente_db:
        raise HTTPException(
            status_code = status.HTTP_404_NOT_FOUND,
            detail=f"El paciente con id {id_paciente} no existe",
        )

    db.delete(paciente_db)
    db.commit()
    return None

#Listar Parametrizada
@router.get("/", response_model=List[PacienteResponse])
def listar_pacientes(salto: int = 0, limite:int =10, db: Session = Depends(get_db)):
    pacientes = db.query(Paciente).offset(salto).limit(limite).all()
    return pacientes