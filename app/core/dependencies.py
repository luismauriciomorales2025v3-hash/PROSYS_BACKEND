from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.security import leer_token
from app.database import get_db
from app.models.usuario import Usuario

ID_ROL_ADMIN = 1
ID_ROL_ESPECIALISTA = 2

esquema_bearer = HTTPBearer(auto_error=False)


def obtener_usuario_actual(
    credenciales: HTTPAuthorizationCredentials = Depends(esquema_bearer),
    db: Session = Depends(get_db),
) -> Usuario:
    """Lee el token, busca al usuario y revisa que siga aprobado."""
    error_401 = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="No autenticado o sesión vencida",
        headers={"WWW-Authenticate": "Bearer"},
    )

    if credenciales is None:
        raise error_401

    id_usuario = leer_token(credenciales.credentials)
    if id_usuario is None:
        raise error_401

    usuario = db.query(Usuario).filter(Usuario.id_usuario == id_usuario).first()
    if usuario is None or usuario.estado != "aprobado":
        raise error_401

    return usuario


def exigir_admin(usuario: Usuario = Depends(obtener_usuario_actual)) -> Usuario:
    """Deja pasar solo a quien tenga el rol administrador (id_rol = 1)."""
    if not any(ur.id_rol == ID_ROL_ADMIN for ur in usuario.roles):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="No tienes permiso para esta acción",
        )
    return usuario


def exigir_admin_o_especialista(usuario: Usuario = Depends(obtener_usuario_actual)) -> Usuario:
    """Permite acceso únicamente a administradores o especialistas aprobados."""
    roles_permitidos = {ID_ROL_ADMIN, ID_ROL_ESPECIALISTA}
    if not any(ur.id_rol in roles_permitidos for ur in usuario.roles):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="No tienes permiso para acceder al módulo epidemiológico",
        )
    return usuario