from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session, joinedload

from app.core.security import leer_token
from app.database import get_db
from app.models.usuario import Usuario
from app.models.usuario_rol import UsuarioRol

ID_ROL_ADMIN = 1
ID_ROL_ESPECIALISTA = 2
ID_ROL_ESTUDIANTE = 4

esquema_bearer = HTTPBearer(auto_error=False)


def resolver_rol_usuario(usuario: Usuario) -> str | None:
    """Devuelve el rol principal normalizado del usuario autenticado."""
    roles = getattr(usuario, "roles", None) or []
    nombres_norm: list[str] = []
    ids_roles: set[int] = set()

    for ur in roles:
        if ur.id_rol is not None:
            ids_roles.add(int(ur.id_rol))
        rol_obj = getattr(ur, "rol", None)
        nombre = getattr(rol_obj, "nombre", None)
        if isinstance(nombre, str) and nombre.strip():
            nombres_norm.append(nombre.strip().lower())

    if ID_ROL_ADMIN in ids_roles or any(n in {"admin", "administrador"} for n in nombres_norm):
        return "admin"
    if ID_ROL_ESPECIALISTA in ids_roles or "especialista" in nombres_norm:
        return "especialista"
    if ID_ROL_ESTUDIANTE in ids_roles or "estudiante" in nombres_norm:
        return "estudiante"
    return nombres_norm[0] if nombres_norm else None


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

    usuario = (
        db.query(Usuario)
        .options(joinedload(Usuario.roles).joinedload(UsuarioRol.rol))
        .filter(Usuario.id_usuario == id_usuario)
        .first()
    )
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


def exigir_especialista(usuario: Usuario = Depends(obtener_usuario_actual)) -> Usuario:
    """Permite acceso únicamente a usuarios aprobados con rol especialista."""
    tiene_rol_especialista = any(
        ur.id_rol == ID_ROL_ESPECIALISTA
        or (
            getattr(getattr(ur, "rol", None), "nombre", None) or ""
        ).strip().lower()
        == "especialista"
        for ur in (getattr(usuario, "roles", None) or [])
    )
    if not tiene_rol_especialista:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Solo los especialistas pueden registrar consultas clínicas.",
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