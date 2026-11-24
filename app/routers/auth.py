from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from sqlalchemy.orm import Session, joinedload

from app.core.security import (
    cifrar_password,
    crear_token,
    necesita_rehash_password,
    verificar_password,
)
from app.database import SessionLocal, get_db
from app.models.especialista import Especialista
from app.models.rol import Rol
from app.models.usuario import Usuario
from app.models.usuario_rol import UsuarioRol
from app.core.dependencies import obtener_usuario_actual

from app.schemas.auth import (
    CambiarPasswordRequest,
    CuentaResponse,
    LoginRequest,
    RegistroRequest,
    RegistroEstudianteRequest,
    TokenResponse,
)

router = APIRouter(prefix="/auth", tags=["Autenticación"])

ID_ROL_ESPECIALISTA = 2


@router.post("/registro-estudiante", status_code=status.HTTP_201_CREATED)
def registro_estudiante(datos: RegistroEstudianteRequest, db: Session = Depends(get_db)):
    """Crea una solicitud educativa pendiente y asigna el rol en el servidor."""
    email = str(datos.email).strip().lower()
    if len(email) > 50:
        raise HTTPException(status_code=422, detail="El email es demasiado largo (máximo 50 caracteres)")
    if db.query(Usuario).filter(Usuario.email == email).first():
        raise HTTPException(status_code=409, detail="Ese correo ya está registrado")

    rol = db.query(Rol).filter(Rol.nombre.ilike("estudiante")).first()
    if rol is None:
        raise HTTPException(status_code=503, detail="El rol de estudiante no está configurado")

    try:
        usuario = Usuario(
            email=email,
            nombres=datos.nombres,
            apellidos=datos.apellidos,
            password_hash=cifrar_password(datos.password),
            estado="pendiente",
        )
        db.add(usuario)
        db.flush()
        db.add(UsuarioRol(id_usuario=usuario.id_usuario, id_rol=rol.id_rol))
        db.commit()
    except Exception:
        db.rollback()
        raise HTTPException(status_code=500, detail="No se pudo completar el registro")

    return {"mensaje": "Solicitud enviada. El administrador debe aprobar tu cuenta antes de que puedas iniciar sesión."}


@router.post("/registro", status_code=status.HTTP_201_CREATED)
def registro(datos: RegistroRequest, db: Session = Depends(get_db)):
    email = datos.email.lower()

    if len(email) > 50:
        raise HTTPException(status_code=400, detail="El email es demasiado largo (máximo 50 caracteres)")

    if db.query(Usuario).filter(Usuario.email == email).first():
        raise HTTPException(status_code=400, detail="Ese email ya está registrado")

    try:
        usuario = Usuario(
            email=email,
            password_hash=cifrar_password(datos.password),
            estado="pendiente",
        )
        db.add(usuario)
        db.flush()  # genera id_usuario sin cerrar la transacción

        db.add(Especialista(
            nombres=datos.nombres,
            apellidos=datos.apellidos,
            colegiatura=datos.colegiatura,
            num_dni=datos.num_dni,
            celular=datos.celular,
            id_usuario=usuario.id_usuario,
        ))
        db.add(UsuarioRol(id_usuario=usuario.id_usuario, id_rol=ID_ROL_ESPECIALISTA))

        db.commit()
    except Exception:
        db.rollback()
        raise HTTPException(status_code=500, detail="No se pudo completar el registro")

    return {"mensaje": "Tu cuenta está siendo revisada"}


def _construir_cuenta_response(usuario: Usuario, db: Session) -> CuentaResponse:
    especialista = (
        db.query(Especialista)
        .filter(Especialista.id_usuario == usuario.id_usuario)
        .first()
    )
    nombres_roles = [ur.rol.nombre for ur in usuario.roles if ur.rol and ur.rol.nombre]
    nombre_rol = "admin" if any(ur.id_rol == 1 for ur in usuario.roles) else (
        nombres_roles[0] if nombres_roles else None
    )

    return CuentaResponse(
        id_usuario=usuario.id_usuario,
        email=usuario.email,
        estado=usuario.estado,
        rol=nombre_rol,
        roles=nombres_roles,
        nombres=especialista.nombres if especialista else usuario.nombres,
        apellidos=especialista.apellidos if especialista else usuario.apellidos,
    )


def _actualizar_hash_en_segundo_plano(id_usuario: int, password_plano: str) -> None:
    """Re-hashea transparentemente contraseñas con costo antiguo ($2b$12$ -> $2b$10$) sin bloquear el login."""
    nuevo_hash = cifrar_password(password_plano)
    db = SessionLocal()
    try:
        db.query(Usuario).filter(Usuario.id_usuario == id_usuario).update(
            {Usuario.password_hash: nuevo_hash}
        )
        db.commit()
    except Exception:
        db.rollback()
    finally:
        db.close()


@router.post("/login", response_model=TokenResponse)
def login(
    datos: LoginRequest,
    background_tasks: BackgroundTasks = None,
    db: Session = Depends(get_db),
):
    usuario = (
        db.query(Usuario)
        .options(joinedload(Usuario.roles).joinedload(UsuarioRol.rol))
        .filter(Usuario.email == datos.email.lower())
        .first()
    )

    if (
        usuario is None
        or not usuario.password_hash
        or not verificar_password(datos.password, usuario.password_hash)
    ):
        raise HTTPException(status_code=401, detail="Email o contraseña incorrectos")

    if usuario.estado == "pendiente":
        raise HTTPException(status_code=403, detail="Tu cuenta está siendo revisada")

    if usuario.estado == "rechazado":
        raise HTTPException(status_code=403, detail="Tu solicitud fue rechazada")

    if background_tasks is not None and necesita_rehash_password(usuario.password_hash):
        background_tasks.add_task(
            _actualizar_hash_en_segundo_plano,
            usuario.id_usuario,
            datos.password,
        )

    return TokenResponse(
        access_token=crear_token(usuario.id_usuario),
        cuenta=_construir_cuenta_response(usuario, db),
    )

@router.get("/mi-cuenta", response_model=CuentaResponse)
def mi_cuenta(
    usuario: Usuario = Depends(obtener_usuario_actual),
    db: Session = Depends(get_db),
):
    return _construir_cuenta_response(usuario, db)

@router.post("/cambiar-password")
def cambiar_password(
    datos: CambiarPasswordRequest,
    usuario: Usuario = Depends(obtener_usuario_actual),
    db: Session = Depends(get_db),
):
    if not usuario.password_hash or not verificar_password(
        datos.password_actual, usuario.password_hash
    ):
        raise HTTPException(status_code=400, detail="La contraseña actual es incorrecta")

    if datos.password_actual == datos.password_nueva:
        raise HTTPException(
            status_code=400,
            detail="La contraseña nueva debe ser distinta a la actual",
        )

    try:
        usuario.password_hash = cifrar_password(datos.password_nueva)
        db.commit()
    except Exception:
        db.rollback()
        raise HTTPException(status_code=500, detail="No se pudo cambiar la contraseña")

    return {"mensaje": "Contraseña actualizada"}
