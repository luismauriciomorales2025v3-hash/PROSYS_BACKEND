from datetime import date

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    status,
)
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.dependencies import exigir_admin_o_especialista
from app.database import get_db
from app.models.consulta import Consulta
from app.models.paciente import Paciente
from app.models.usuario import Usuario
from app.schemas.paciente import (
    PacienteCreate,
    PacienteResponse,
    PacienteUpdate,
)


router = APIRouter(
    prefix="/pacientes",
    tags=["Pacientes"],
)


def obtener_paciente_del_usuario(
    id_paciente: int,
    id_usuario: int,
    db: Session,
) -> Paciente:
    """
    Busca un paciente que pertenezca
    al usuario autenticado.
    """

    paciente = (
        db.query(Paciente)
        .filter(
            Paciente.id_paciente == id_paciente,
            Paciente.id_usuario == id_usuario,
        )
        .first()
    )

    if paciente is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                "El paciente no existe o no "
                "pertenece al usuario actual"
            ),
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
        exigir_admin_o_especialista
    ),
    db: Session = Depends(get_db),
) -> PacienteResponse:
    """
    Registra un paciente y lo vincula
    automáticamente al usuario autenticado.
    """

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
    usuario_actual: Usuario = Depends(
        exigir_admin_o_especialista
    ),
    db: Session = Depends(get_db),
) -> list[PacienteResponse]:
    """
    Lista únicamente los pacientes
    pertenecientes al usuario autenticado.
    """

    pacientes = (
        db.query(Paciente)
        .filter(
            Paciente.id_usuario
            == usuario_actual.id_usuario
        )
        .order_by(
            Paciente.apellidos.asc(),
            Paciente.nombres.asc(),
        )
        .offset(salto)
        .limit(limite)
        .all()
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
        exigir_admin_o_especialista
    ),
    db: Session = Depends(get_db),
) -> PacienteResponse:
    """
    Obtiene un paciente del usuario autenticado.
    """

    paciente = obtener_paciente_del_usuario(
        id_paciente=id_paciente,
        id_usuario=usuario_actual.id_usuario,
        db=db,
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
        exigir_admin_o_especialista
    ),
    db: Session = Depends(get_db),
) -> Paciente:
    """
    Actualiza los datos de un paciente
    perteneciente al usuario autenticado.
    """

    paciente = obtener_paciente_del_usuario(
        id_paciente=id_paciente,
        id_usuario=usuario_actual.id_usuario,
        db=db,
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
    return _serializar_paciente(paciente, fechas.get(paciente.id_paciente))
@router.delete(
    "/{id_paciente}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def eliminar_paciente(
    id_paciente: int,
    usuario_actual: Usuario = Depends(
        exigir_admin_o_especialista
    ),
    db: Session = Depends(get_db),
) -> None:
    """
    Elimina un paciente perteneciente
    al usuario autenticado.
    """

    paciente = obtener_paciente_del_usuario(
        id_paciente=id_paciente,
        id_usuario=usuario_actual.id_usuario,
        db=db,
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
