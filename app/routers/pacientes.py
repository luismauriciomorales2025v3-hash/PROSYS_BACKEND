import logging
from datetime import date

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    status,
)
from sqlalchemy import func, or_
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.dependencies import (
    obtener_usuario_actual,
    resolver_rol_usuario,
)
from app.database import get_db
from app.models.consulta import Consulta
from app.models.paciente import Paciente
from app.models.usuario import Usuario
from app.schemas.paciente import (
    PacienteCreate,
    PacienteResponse,
    PacienteUpdate,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/pacientes",
    tags=["Pacientes"],
)


def _exigir_rol_pacientes(usuario_actual: Usuario) -> str:
    """
    Aplica la política de acceso por rol para el recurso pacientes:
    - admin y especialista aprobados: acceso institucional de lectura a todos
      los registros de public.paciente.
    - estudiante / rol desconocido: HTTP 403 Forbidden.
    """
    # id_usuario identifica al usuario registrador; el acceso de lectura es
    # institucional para administradores y especialistas aprobados.
    rol_actual = resolver_rol_usuario(usuario_actual)

    if rol_actual == "estudiante":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Los estudiantes no tienen permiso para acceder a pacientes reales",
        )

    if rol_actual not in {"admin", "especialista"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Rol no autorizado para acceder a pacientes",
        )

    return rol_actual


def obtener_paciente_del_usuario(
    id_paciente: int,
    id_usuario: int,
    db: Session,
    *,
    es_admin: bool = False,
) -> Paciente:
    """
    Busca un paciente respetando la política de pertenencia por rol
    (utilizada en operaciones de edición PUT y eliminación DELETE).
    """
    consulta = db.query(Paciente).filter(Paciente.id_paciente == id_paciente)
    if not es_admin:
        consulta = consulta.filter(Paciente.id_usuario == id_usuario)

    paciente = consulta.first()

    if paciente is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                "El paciente no existe o no "
                "pertenece al usuario actual"
            ),
        )

    return paciente


def obtener_paciente_institucional(
    id_paciente: int,
    db: Session,
) -> Paciente:
    """
    Busca cualquier paciente registrado en la institución para lectura
    por parte de administradores o especialistas aprobados.
    """
    # id_usuario identifica al usuario registrador; el acceso de lectura es
    # institucional para administradores y especialistas aprobados.
    paciente = (
        db.query(Paciente)
        .filter(Paciente.id_paciente == id_paciente)
        .first()
    )

    if paciente is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="El paciente no existe",
        )

    return paciente


@router.post(
    "/",
    response_model=PacienteResponse,
    status_code=status.HTTP_201_CREATED,
)
def crear_paciente(
    datos: PacienteCreate,
    usuario_actual: Usuario = Depends(
        obtener_usuario_actual
    ),
    db: Session = Depends(get_db),
) -> PacienteResponse:
    """
    Registra un paciente y lo vincula
    automáticamente al usuario autenticado.
    """
    rol_actual = _exigir_rol_pacientes(usuario_actual)

    paciente_existente = (
        db.query(Paciente)
        .filter(
            Paciente.num_dni == datos.num_dni
        )
        .first()
    )

    if paciente_existente is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "Ya existe un paciente "
                "registrado con ese DNI"
            ),
        )

    # id_usuario identifica al usuario registrador; el acceso de lectura es
    # institucional para administradores y especialistas aprobados.
    nuevo_paciente = Paciente(
        **datos.model_dump(),
        id_usuario=usuario_actual.id_usuario,
    )

    try:
        db.add(nuevo_paciente)
        db.commit()
        db.refresh(nuevo_paciente)

    except IntegrityError as error:
        db.rollback()

        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "No fue posible registrar el "
                "paciente porque alguno de sus "
                "datos ya está registrado"
            ),
        ) from error

    except Exception as error:
        db.rollback()

        raise HTTPException(
            status_code=(
                status.HTTP_500_INTERNAL_SERVER_ERROR
            ),
            detail=(
                "No fue posible registrar "
                "el paciente"
            ),
        ) from error

    logger.info(
        "POST /pacientes/ | operacion=crear_paciente | rol=%s | id_usuario=%s | "
        "id_paciente=%s | devueltos=1",
        rol_actual,
        usuario_actual.id_usuario,
        nuevo_paciente.id_paciente,
    )

    return _serializar_paciente(nuevo_paciente, None)


def _obtener_ultimas_consultas(
    db: Session,
    ids_pacientes: list[int],
) -> dict[int, date]:
    if not ids_pacientes:
        return {}
    filas = (
        db.query(Consulta.id_paciente, func.max(Consulta.fecha_hora))
        .filter(Consulta.id_paciente.in_(ids_pacientes))
        .group_by(Consulta.id_paciente)
        .all()
    )
    resultado: dict[int, date] = {}
    for id_paciente, fecha_max in filas:
        if fecha_max is None:
            continue
        if isinstance(fecha_max, str):
            resultado[id_paciente] = date.fromisoformat(fecha_max[:10])
        elif hasattr(fecha_max, "date"):
            resultado[id_paciente] = fecha_max.date()
        else:
            resultado[id_paciente] = fecha_max
    return resultado


def _serializar_paciente(
    paciente: Paciente,
    ultima_consulta: date | None,
) -> PacienteResponse:
    return PacienteResponse(
        id_paciente=paciente.id_paciente,
        nombres=paciente.nombres,
        apellidos=paciente.apellidos,
        num_dni=paciente.num_dni,
        sexo=paciente.sexo,
        celular=paciente.celular,
        fecha_nacim=paciente.fecha_nacim,
        id_usuario=paciente.id_usuario,
        ultima_consulta=ultima_consulta,
    )


@router.get(
    "/",
    response_model=list[PacienteResponse],
)
def listar_pacientes(
    salto: int = Query(
        default=0,
        ge=0,
    ),
    limite: int = Query(
        default=100,
        ge=1,
        le=500,
    ),
    buscar: str | None = Query(
        default=None,
        max_length=100,
    ),
    usuario_actual: Usuario = Depends(
        obtener_usuario_actual
    ),
    db: Session = Depends(get_db),
) -> list[PacienteResponse]:
    """
    Lista pacientes aplicando la política institucional por rol:
    - admin y especialista aprobados: todos los registros de public.paciente.
    - estudiante o rol desconocido: HTTP 403.
    """
    # id_usuario identifica al usuario registrador; el acceso de lectura es
    # institucional para administradores y especialistas aprobados.
    rol_actual = _exigir_rol_pacientes(usuario_actual)

    esquema_tabla = Paciente.__table__.schema or "public"
    nombre_tabla = Paciente.__tablename__
    total_antes_filtro = int(
        db.query(func.count(Paciente.id_paciente)).scalar() or 0
    )

    consulta = db.query(Paciente)

    total_despues_filtro_usuario = int(consulta.count())

    termino_busqueda = (buscar or "").strip()
    if termino_busqueda:
        for token in termino_busqueda.split():
            patron = f"%{token.lower()}%"
            consulta = consulta.filter(
                or_(
                    func.lower(Paciente.nombres).like(patron),
                    func.lower(Paciente.apellidos).like(patron),
                    func.lower(Paciente.num_dni).like(patron),
                )
            )

    pacientes = (
        consulta.order_by(
            Paciente.apellidos.asc(),
            Paciente.nombres.asc(),
            Paciente.id_paciente.asc(),
        )
        .offset(salto)
        .limit(limite)
        .all()
    )

    logger.info(
        "GET /pacientes/ | operacion=listar_pacientes | rol=%s | id_usuario=%s | "
        "esquema=%s | tabla=%s | total_antes_filtro=%s | "
        "total_despues_filtro_usuario=%s | devueltos=%s",
        rol_actual,
        usuario_actual.id_usuario,
        esquema_tabla,
        nombre_tabla,
        total_antes_filtro,
        total_despues_filtro_usuario,
        len(pacientes),
    )

    fechas = _obtener_ultimas_consultas(
        db=db,
        ids_pacientes=[p.id_paciente for p in pacientes],
    )
    return [
        _serializar_paciente(p, fechas.get(p.id_paciente))
        for p in pacientes
    ]


@router.get(
    "/{id_paciente}",
    response_model=PacienteResponse,
)
def obtener_paciente(
    id_paciente: int,
    usuario_actual: Usuario = Depends(
        obtener_usuario_actual
    ),
    db: Session = Depends(get_db),
) -> PacienteResponse:
    """
    Obtiene cualquier paciente registrado en la institución para
    administradores y especialistas aprobados.
    """
    # id_usuario identifica al usuario registrador; el acceso de lectura es
    # institucional para administradores y especialistas aprobados.
    rol_actual = _exigir_rol_pacientes(usuario_actual)

    paciente = obtener_paciente_institucional(
        id_paciente=id_paciente,
        db=db,
    )
    logger.info(
        "GET /pacientes/{id_paciente} | operacion=obtener_paciente | rol=%s | "
        "id_usuario=%s | id_paciente=%s | devueltos=1",
        rol_actual,
        usuario_actual.id_usuario,
        paciente.id_paciente,
    )
    fechas = _obtener_ultimas_consultas(db=db, ids_pacientes=[paciente.id_paciente])
    return _serializar_paciente(paciente, fechas.get(paciente.id_paciente))


@router.put(
    "/{id_paciente}",
    response_model=PacienteResponse,
)
def actualizar_paciente(
    id_paciente: int,
    datos: PacienteUpdate,
    usuario_actual: Usuario = Depends(
        obtener_usuario_actual
    ),
    db: Session = Depends(get_db),
) -> PacienteResponse:
    """
    Actualiza los datos de un paciente respetando el rol del usuario autenticado.
    """
    rol_actual = _exigir_rol_pacientes(usuario_actual)

    paciente = obtener_paciente_del_usuario(
        id_paciente=id_paciente,
        id_usuario=usuario_actual.id_usuario,
        db=db,
        es_admin=(rol_actual == "admin"),
    )

    cambios = datos.model_dump(
        exclude_unset=True,
    )

    if "num_dni" in cambios:
        paciente_con_dni = (
            db.query(Paciente)
            .filter(
                Paciente.num_dni
                == cambios["num_dni"],
                Paciente.id_paciente
                != id_paciente,
            )
            .first()
        )

        if paciente_con_dni is not None:
            raise HTTPException(
                status_code=(
                    status.HTTP_409_CONFLICT
                ),
                detail=(
                    "Ya existe otro paciente "
                    "registrado con ese DNI"
                ),
            )

    for campo, valor in cambios.items():
        setattr(
            paciente,
            campo,
            valor,
        )

    try:
        db.commit()
        db.refresh(paciente)

    except IntegrityError as error:
        db.rollback()

        raise HTTPException(
            status_code=(
                status.HTTP_409_CONFLICT
            ),
            detail=(
                "No fue posible actualizar "
                "el paciente por un dato duplicado"
            ),
        ) from error

    except Exception as error:
        db.rollback()

        raise HTTPException(
            status_code=(
                status.HTTP_500_INTERNAL_SERVER_ERROR
            ),
            detail=(
                "No fue posible actualizar "
                "el paciente"
            ),
        ) from error

    fechas = _obtener_ultimas_consultas(db=db, ids_pacientes=[paciente.id_paciente])
    logger.info(
        "PUT /pacientes/{id_paciente} | operacion=actualizar_paciente | rol=%s | "
        "id_usuario=%s | id_paciente=%s | devueltos=1",
        rol_actual,
        usuario_actual.id_usuario,
        paciente.id_paciente,
    )
    return _serializar_paciente(paciente, fechas.get(paciente.id_paciente))


@router.delete(
    "/{id_paciente}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def eliminar_paciente(
    id_paciente: int,
    usuario_actual: Usuario = Depends(
        obtener_usuario_actual
    ),
    db: Session = Depends(get_db),
) -> None:
    """
    Elimina un paciente respetando el rol del usuario autenticado
    (restringido al creador del registro o a un administrador).
    """
    rol_actual = _exigir_rol_pacientes(usuario_actual)

    paciente = obtener_paciente_del_usuario(
        id_paciente=id_paciente,
        id_usuario=usuario_actual.id_usuario,
        db=db,
        es_admin=(rol_actual == "admin"),
    )

    try:
        db.delete(paciente)
        db.commit()

    except IntegrityError as error:
        db.rollback()

        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "El paciente no puede eliminarse "
                "porque tiene consultas u otros "
                "registros relacionados"
            ),
        ) from error

    except Exception as error:
        db.rollback()

        raise HTTPException(
            status_code=(
                status.HTTP_500_INTERNAL_SERVER_ERROR
            ),
            detail=(
                "No fue posible eliminar "
                "el paciente"
            ),
        ) from error

    logger.info(
        "DELETE /pacientes/{id_paciente} | operacion=eliminar_paciente | rol=%s | "
        "id_usuario=%s | id_paciente=%s | devueltos=0",
        rol_actual,
        usuario_actual.id_usuario,
        id_paciente,
    )
