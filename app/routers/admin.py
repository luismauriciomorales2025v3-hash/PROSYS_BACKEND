from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.dependencies import exigir_admin
from app.core.security import cifrar_password
from app.database import get_db
from app.models.auditoria import Auditoria
from app.models.especialista import Especialista
from app.models.usuario import Usuario
from app.schemas.admin import (
    AuditoriaResponse,
    CambiarEstadoRequest,
    RestablecerPasswordRequest,
    UsuarioAdminResponse,
)

router = APIRouter(prefix="/admin", tags=["Administración"])


def _armar_respuesta(usuario: Usuario, especialista: Optional[Especialista]) -> UsuarioAdminResponse:
    nombre_rol = usuario.roles[0].rol.nombre if usuario.roles else None
    return UsuarioAdminResponse(
        id_usuario=usuario.id_usuario,
        email=usuario.email,
        estado=usuario.estado,
        rol=nombre_rol,
        nombres=especialista.nombres if especialista else None,
        apellidos=especialista.apellidos if especialista else None,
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
    consulta = db.query(Usuario)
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
        try:
            usuario.estado = datos.estado
            db.add(Auditoria(
                id_admin=admin.id_usuario,
                id_usuario_afectado=usuario.id_usuario,
                accion=datos.estado,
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
    admin: Usuario = Depends(exigir_admin),
    db: Session = Depends(get_db),
):
    limite = max(1, min(limite, 200))

    registros = (
        db.query(Auditoria)
        .order_by(Auditoria.fecha.desc(), Auditoria.id_auditoria.desc())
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
            admin_email=r.admin.email if r.admin else None,
            afectado_email=r.usuario_afectado.email if r.usuario_afectado else None,
            afectado_nombre=nombre,
        ))
    return respuesta