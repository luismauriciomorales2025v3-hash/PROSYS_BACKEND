from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.usuario import Usuario
from app.schemas.usuario import UsuarioCreate, UsuarioResponse

router = APIRouter(prefix="/usuarios", tags=["Usuarios"])

# CREAR
@router.post("/", response_model=UsuarioResponse, status_code=status.HTTP_201_CREATED)
def crear_usuario(usuario: UsuarioCreate, db: Session = Depends(get_db)):
    nuevo_usuario = Usuario(**usuario.model_dump())
    db.add(nuevo_usuario)
    db.commit()
    db.refresh(nuevo_usuario)
    return nuevo_usuario

# ELIMINAR
@router.delete("/{id_usuario}", status_code=status.HTTP_204_NO_CONTENT)
def eliminar_usuario(id_usuario: int, db: Session = Depends(get_db)):
    usuario_db = (
        db.query(Usuario).filter(Usuario.id_usuario == id_usuario).first()
    )

    if not usuario_db:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"El usuario con id {id_usuario} no existe",
        )

    db.delete(usuario_db)
    db.commit()
    return None

# Listar Parametrizada
@router.get("/", response_model=List[UsuarioResponse])
def listar_usuarios(salto: int = 0, limite: int = 10, db: Session = Depends(get_db)):
    usuarios = db.query(Usuario).offset(salto).limit(limite).all()
    return usuarios