from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.dependencies import exigir_admin
from app.database import get_db
from app.models.especialista import Especialista
from app.models.usuario import Usuario
from app.schemas.admin import CambiarEstadoRequest, UsuarioAdminResponse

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

    usuario.estado = datos.estado
    db.commit()
    db.refresh(usuario)

    especialista = (
        db.query(Especialista)
        .filter(Especialista.id_usuario == usuario.id_usuario)
        .first()
    )
    return _armar_respuesta(usuario, especialista)