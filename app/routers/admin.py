import logging
from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func
from sqlalchemy.orm import Session, joinedload

from app.core.dependencies import exigir_admin
from app.core.security import cifrar_password
from app.database import get_db
from app.models.auditoria import Auditoria
from app.models.especialista import Especialista
from app.models.rol import Rol
from app.models.usuario import Usuario
from app.models.usuario_rol import UsuarioRol
from app.schemas.admin import (
    AuditoriaResponse,
    CambiarEstadoRequest,
    CambiarRolRequest,
    CrearEstudianteRequest,
    RestablecerPasswordRequest,
    UsuarioAdminResponse,
)

router = APIRouter(prefix="/admin", tags=["Administración"])
logger = logging.getLogger(__name__)


def _es_estudiante(usuario: Usuario) -> bool:
    return any(ur.rol is not None and ur.rol.nombre == "estudiante" for ur in usuario.roles)


def _armar_respuesta(usuario: Usuario, especialista: Optional[Especialista]) -> UsuarioAdminResponse:
    ids_roles = {ur.id_rol for ur in usuario.roles}
    es_estudiante = _es_estudiante(usuario)
    roles = [nombre for id_rol, nombre in ((1, "admin"), (2, "especialista")) if id_rol in ids_roles]
    if es_estudiante:
        roles.append("estudiante")
    if 1 in ids_roles:
        nombre_rol = "admin"
    elif 2 in ids_roles:
        nombre_rol = "especialista"
    elif es_estudiante:
        nombre_rol = "estudiante"
    else:
        nombre_rol = None
    return UsuarioAdminResponse(
        id_usuario=usuario.id_usuario,
        email=usuario.email,
        estado=usuario.estado,
        rol=nombre_rol,
        roles=roles,
        nombres=especialista.nombres if especialista else usuario.nombres,
        apellidos=especialista.apellidos if especialista else usuario.apellidos,
        num_dni=especialista.num_dni if especialista else None,
        celular=especialista.celular if especialista else None,
        colegiatura=especialista.colegiatura if especialista else None,
        fecha_registro=usuario.fecha_registro,
    )


@router.get("/usuarios", response_model=List[UsuarioAdminResponse])
def listar_usuarios(
    estado: Optional[str] = None,
    admin: Usuario = Depends(exigir_admin),
    db: Session = Depends(get_db),
):
    consulta = db.query(Usuario).options(
        joinedload(Usuario.roles).joinedload(UsuarioRol.rol)
    )
    if estado:
        consulta = consulta.filter(Usuario.estado == estado)

    usuarios = consulta.order_by(Usuario.id_usuario).all()

    especialistas = {
        e.id_usuario: e
        for e in db.query(Especialista)
        .filter(Especialista.id_usuario.in_([u.id_usuario for u in usuarios]))
        .all()
    }

    return [_armar_respuesta(u, especialistas.get(u.id_usuario)) for u in usuarios]


@router.post("/usuarios/estudiantes", response_model=UsuarioAdminResponse, status_code=201)
def crear_estudiante(
    datos: CrearEstudianteRequest,
    admin: Usuario = Depends(exigir_admin),
    db: Session = Depends(get_db),
) -> UsuarioAdminResponse:
    """El administrador crea una cuenta sin perfil de especialista ni datos clínicos."""
    email = str(datos.email).lower()
    if len(email) > 50:
        raise HTTPException(status_code=422, detail="El correo supera los 50 caracteres")
    if db.query(Usuario).filter(Usuario.email == email).first():
        raise HTTPException(status_code=409, detail="Ese correo ya está registrado")

    fase = "rol"
    try:
        rol = db.query(Rol).filter(Rol.nombre == "estudiante").first()
        if rol is None:
            siguiente_id = max(db.query(func.max(Rol.id_rol)).scalar() or 0, 2) + 1
            rol = Rol(id_rol=siguiente_id, nombre="estudiante", descripcion="Acceso educativo sin registro clínico")
            db.add(rol)
            db.flush()

        fase = "cuenta"
        usuario = Usuario(
            email=email,
            password_hash=cifrar_password(datos.password_temporal),
            estado="aprobado",
        )
        db.add(usuario)
        db.flush()
        db.refresh(usuario)

        fase = "asignación de rol"
        db.add(UsuarioRol(id_usuario=usuario.id_usuario, id_rol=rol.id_rol))
        db.flush()

        fase = "auditoría"
        db.add(Auditoria(
            id_admin=admin.id_usuario,
            id_usuario_afectado=usuario.id_usuario,
            accion="aprobado",
            detalle="Cuenta de estudiante creada por un administrador",
        ))
        db.flush()

        respuesta = UsuarioAdminResponse(
            id_usuario=usuario.id_usuario,
            email=usuario.email,
            estado=usuario.estado,
            rol="estudiante",
            roles=["estudiante"],
            fecha_registro=usuario.fecha_registro,
        )
        fase = "confirmación"
        db.commit()
    except Exception as error:
        db.rollback()
        origen = getattr(error, "orig", None)
        diagnostico = getattr(origen, "diag", None)
        logger.error(
            "No se pudo crear la cuenta de estudiante: fase=%s tipo=%s sqlstate=%s restriccion=%s",
            fase,
            type(error).__name__,
            getattr(origen, "sqlstate", None),
            getattr(diagnostico, "constraint_name", None),
        )
        raise HTTPException(
            status_code=500,
            detail=f"No se pudo crear la cuenta de estudiante (etapa: {fase})",
        ) from error

    return respuesta


@router.patch("/usuarios/{id_usuario}/estado", response_model=UsuarioAdminResponse)
def cambiar_estado(
    id_usuario: int,
    datos: CambiarEstadoRequest,
    admin: Usuario = Depends(exigir_admin),
    db: Session = Depends(get_db),
):
    if id_usuario == admin.id_usuario:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No puedes cambiar el estado de tu propia cuenta",
        )

    usuario = db.query(Usuario).filter(Usuario.id_usuario == id_usuario).first()
    if usuario is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"El usuario con id {id_usuario} no existe",
        )

    # Solo registramos si el estado realmente cambia
    if usuario.estado != datos.estado:
        es_admin_objetivo = any(ur.id_rol == 1 for ur in usuario.roles)
        if es_admin_objetivo and usuario.estado == "aprobado" and datos.estado != "aprobado":
            admins_aprobados = (
                db.query(Usuario.id_usuario)
                .join(UsuarioRol, UsuarioRol.id_usuario == Usuario.id_usuario)
                .filter(UsuarioRol.id_rol == 1, Usuario.estado == "aprobado")
                .count()
            )
            if admins_aprobados <= 1:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="No se puede desactivar al último administrador aprobado",
                )
        estado_anterior = usuario.estado
        try:
            usuario.estado = datos.estado
            db.add(Auditoria(
                id_admin=admin.id_usuario,
                id_usuario_afectado=usuario.id_usuario,
                accion=datos.estado,
                detalle=f"Estado: {estado_anterior} -> {datos.estado}",
            ))
            db.commit()
        except Exception:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="No se pudo cambiar el estado",
            )
        db.refresh(usuario)

    especialista = (
        db.query(Especialista)
        .filter(Especialista.id_usuario == usuario.id_usuario)
        .first()
    )
    return _armar_respuesta(usuario, especialista)


@router.patch("/usuarios/{id_usuario}/roles", response_model=UsuarioAdminResponse)
def cambiar_rol(
    id_usuario: int,
    datos: CambiarRolRequest,
    admin: Usuario = Depends(exigir_admin),
    db: Session = Depends(get_db),
):
    if id_usuario == admin.id_usuario:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No puedes cambiar tus propios roles",
        )

    usuario = db.query(Usuario).filter(Usuario.id_usuario == id_usuario).first()
    if usuario is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="El usuario no existe")
    if usuario.estado != "aprobado":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Solo se pueden administrar roles de cuentas aprobadas",
        )
    if _es_estudiante(usuario):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Las cuentas de estudiante no admiten roles administrativos ni clínicos",
        )

    rol_id = 1 if datos.rol == "admin" else 2
    rol = db.query(Rol).filter(Rol.id_rol == rol_id).first()
    if rol is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"El rol '{datos.rol}' no está configurado en la base de datos",
        )

    asignacion = (
        db.query(UsuarioRol)
        .filter(UsuarioRol.id_usuario == usuario.id_usuario, UsuarioRol.id_rol == rol_id)
        .first()
    )
    if datos.accion == "agregar" and asignacion is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="El usuario ya tiene ese rol")
    if datos.accion == "quitar" and asignacion is None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="El usuario no tiene ese rol")

    if datos.accion == "quitar" and len(usuario.roles) <= 1:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cada cuenta debe conservar al menos un rol",
        )

    if datos.rol == "admin" and datos.accion == "quitar":
        admins_aprobados = (
            db.query(Usuario.id_usuario)
            .join(UsuarioRol, UsuarioRol.id_usuario == Usuario.id_usuario)
            .filter(UsuarioRol.id_rol == 1, Usuario.estado == "aprobado")
            .count()
        )
        if admins_aprobados <= 1:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="No se puede quitar el rol del último administrador aprobado",
            )

    actuales = sorted(ur.rol.nombre or str(ur.id_rol) for ur in usuario.roles)
    try:
        if datos.accion == "agregar":
            db.add(UsuarioRol(id_usuario=usuario.id_usuario, id_rol=rol_id))
        else:
            db.delete(asignacion)
        db.flush()
        db.expire(usuario, ["roles"])
        nuevos = sorted(ur.rol.nombre or str(ur.id_rol) for ur in usuario.roles)
        db.add(Auditoria(
            id_admin=admin.id_usuario,
            id_usuario_afectado=usuario.id_usuario,
            accion="cambio_rol",
            detalle=f"Roles: {', '.join(actuales)} -> {', '.join(nuevos)}",
        ))
        db.commit()
        db.refresh(usuario)
    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="No se pudo actualizar el rol del usuario",
        )

    especialista = (
        db.query(Especialista)
        .filter(Especialista.id_usuario == usuario.id_usuario)
        .first()
    )
    return _armar_respuesta(usuario, especialista)


@router.post("/usuarios/{id_usuario}/restablecer-password")
def restablecer_password(
    id_usuario: int,
    datos: RestablecerPasswordRequest,
    admin: Usuario = Depends(exigir_admin),
    db: Session = Depends(get_db),
):
    if id_usuario == admin.id_usuario:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Para tu propia cuenta usa 'Cambiar contraseña'",
        )

    usuario = db.query(Usuario).filter(Usuario.id_usuario == id_usuario).first()
    if usuario is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"El usuario con id {id_usuario} no existe",
        )

    if any(ur.id_rol == 1 for ur in usuario.roles):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No se puede restablecer la contraseña de otro administrador",
        )

    try:
        usuario.password_hash = cifrar_password(datos.password_temporal)
        db.add(Auditoria(
            id_admin=admin.id_usuario,
            id_usuario_afectado=usuario.id_usuario,
            accion="password_reset",
            detalle="Contraseña restablecida por un administrador",
        ))
        db.commit()
    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="No se pudo restablecer la contraseña",
        )

    return {"mensaje": "Contraseña restablecida"}


@router.get("/auditoria", response_model=List[AuditoriaResponse])
def listar_auditoria(
    limite: int = 50,
    salto: int = 0,
    accion: Optional[str] = None,
    usuario_id: Optional[int] = None,
    desde: Optional[datetime] = None,
    hasta: Optional[datetime] = None,
    admin: Usuario = Depends(exigir_admin),
    db: Session = Depends(get_db),
):
    limite = max(1, min(limite, 200))
    salto = max(0, salto)
    if desde is not None and hasta is not None and desde > hasta:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="El inicio del rango no puede ser posterior al final",
        )
    consulta = db.query(Auditoria).options(
        joinedload(Auditoria.admin),
        joinedload(Auditoria.usuario_afectado),
    )

    if accion:
        consulta = consulta.filter(Auditoria.accion == accion.strip())
    if usuario_id is not None:
        consulta = consulta.filter(
            (Auditoria.id_admin == usuario_id)
            | (Auditoria.id_usuario_afectado == usuario_id)
        )
    if desde is not None:
        consulta = consulta.filter(Auditoria.fecha >= desde)
    if hasta is not None:
        consulta = consulta.filter(Auditoria.fecha <= hasta)

    registros = (
        consulta
        .order_by(Auditoria.fecha.desc(), Auditoria.id_auditoria.desc())
        .offset(salto)
        .limit(limite)
        .all()
    )

    # Nombres de los especialistas afectados, en una sola consulta
    ids = [r.id_usuario_afectado for r in registros]
    especialistas = {
        e.id_usuario: e
        for e in db.query(Especialista).filter(Especialista.id_usuario.in_(ids)).all()
    }

    respuesta = []
    for r in registros:
        esp = especialistas.get(r.id_usuario_afectado)
        nombre = f"{esp.nombres} {esp.apellidos}" if esp else None
        respuesta.append(AuditoriaResponse(
            id_auditoria=r.id_auditoria,
            fecha=r.fecha,
            accion=r.accion,
            detalle=r.detalle,
            admin_email=r.admin.email if r.admin else None,
            afectado_email=r.usuario_afectado.email if r.usuario_afectado else None,
            afectado_nombre=nombre,
        ))
    return respuesta
