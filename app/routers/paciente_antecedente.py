from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.paciente_antecedente import PacienteAntecedente
from app.schemas.paciente_antecedente import PacienteAntecedenteCreate, PacienteAntecedenteResponse

router = APIRouter(prefix="/pacientes-antecedentes", tags=["Pacientes Antecedentes"])

# CREAR
@router.post("/", response_model=PacienteAntecedenteResponse, status_code=status.HTTP_201_CREATED)
def crear_paciente_antecedente(paciente_antecedente: PacienteAntecedenteCreate, db: Session = Depends(get_db)):
    nuevo_antecedente = PacienteAntecedente(**paciente_antecedente.model_dump())
    db.add(nuevo_antecedente)
    db.commit()
    db.refresh(nuevo_antecedente)
    return nuevo_antecedente

# ELIMINAR
@router.delete("/{id_pac_ant}", status_code=status.HTTP_204_NO_CONTENT)
def eliminar_paciente_antecedente(id_pac_ant: int, db: Session = Depends(get_db)):
    antecedente_db = (
        db.query(PacienteAntecedente).filter(PacienteAntecedente.id_pac_ant == id_pac_ant).first()
    )

    if not antecedente_db:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"El antecedente de paciente con id {id_pac_ant} no existe",
        )

    db.delete(antecedente_db)
    db.commit()
    return None

# Listar Parametrizada
@router.get("/", response_model=List[PacienteAntecedenteResponse])
def listar_pacientes_antecedentes(salto: int = 0, limite: int = 10, db: Session = Depends(get_db)):
    antecedentes = db.query(PacienteAntecedente).offset(salto).limit(limite).all()
    return antecedentes
