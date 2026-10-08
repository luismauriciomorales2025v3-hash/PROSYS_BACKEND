from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.rol import Rol
from app.schemas.rol import RolCreate, RolResponse

router = APIRouter(prefix="/roles", tags=["Roles"])

# CREAR
@router.post("/", response_model=RolResponse, status_code=status.HTTP_201_CREATED)
def crear_rol(rol: RolCreate, db: Session = Depends(get_db)):
    nuevo_rol = Rol(**rol.model_dump())
    db.add(nuevo_rol)
    db.commit()
    db.refresh(nuevo_rol)
    return nuevo_rol

# ELIMINAR
@router.delete("/{id_rol}", status_code=status.HTTP_204_NO_CONTENT)
def eliminar_rol(id_rol: int, db: Session = Depends(get_db)):
    rol_db = (
        db.query(Rol).filter(Rol.id_rol == id_rol).first()
    )

    if not rol_db:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"El rol con id {id_rol} no existe",
        )

    db.delete(rol_db)
    db.commit()
    return None

# Listar Parametrizada
@router.get("/", response_model=List[RolResponse])
def listar_roles(salto: int = 0, limite: int = 10, db: Session = Depends(get_db)):
    roles = db.query(Rol).offset(salto).limit(limite).all()
    return roles