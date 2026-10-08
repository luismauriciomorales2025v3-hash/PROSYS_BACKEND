from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.usuario_rol import UsuarioRol
from app.schemas.usuario_rol import UsuarioRolCreate, UsuarioRolResponse

router = APIRouter(prefix="/usuarios-roles", tags=["Usuarios Roles"])

# CREAR
@router.post("/", response_model=UsuarioRolResponse, status_code=status.HTTP_201_CREATED)
def crear_usuario_rol(usuario_rol: UsuarioRolCreate, db: Session = Depends(get_db)):
    nuevo_usuario_rol = UsuarioRol(**usuario_rol.model_dump())
    db.add(nuevo_usuario_rol)
    db.commit()
    db.refresh(nuevo_usuario_rol)
    return nuevo_usuario_rol

# ELIMINAR
@router.delete("/{id_usu_rol}", status_code=status.HTTP_204_NO_CONTENT)
def eliminar_usuario_rol(id_usu_rol: int, db: Session = Depends(get_db)):
    usuario_rol_db = (
        db.query(UsuarioRol).filter(UsuarioRol.id_usu_rol == id_usu_rol).first()
    )

    if not usuario_rol_db:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"El registro de usuario-rol con id {id_usu_rol} no existe",
        )

    db.delete(usuario_rol_db)
    db.commit()
    return None

# Listar Parametrizada
@router.get("/", response_model=List[UsuarioRolResponse])
def listar_usuarios_roles(salto: int = 0, limite: int = 10, db: Session = Depends(get_db)):
    usuarios_roles = db.query(UsuarioRol).offset(salto).limit(limite).all()
    return usuarios_roles