from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status

from app.core.dependencies import obtener_usuario_actual
from app.models.usuario import Usuario
from app.schemas.diagnostico import (
    SolicitudInferencia,
)
from app.services.inferencia_bayesiana import (
    inferir_todas_las_enfermedades,
)


router = APIRouter(
    prefix="/diagnostico",
    tags=["Diagnóstico probabilístico"],
)


@router.post(
    "/inferir",
    response_model=dict[str, Any],
    summary=(
        "Ejecutar inferencia bayesiana respiratoria"
    ),
    description=(
        "Evalúa un conjunto de evidencias clínicas "
        "contra los modelos experimentales de "
        "neumonía, insuficiencia respiratoria, "
        "EPOC y asma."
    ),
)
def inferir_diagnostico(
    solicitud: SolicitudInferencia,
    usuario_actual: Usuario = Depends(obtener_usuario_actual),
) -> dict[str, Any]:
    """
    Ejecuta la inferencia probabilística
    independiente de las cuatro enfermedades.
    """

    if not solicitud.evidencias:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "Debes proporcionar al menos "
                "una evidencia clínica."
            ),
        )

    try:
        resultado = (
            inferir_todas_las_enfermedades(
                evidencias=solicitud.evidencias,
            )
        )

        return resultado

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=(
                status.HTTP_503_SERVICE_UNAVAILABLE
            ),
            detail=(
                "No se encontró uno de los modelos "
                f"bayesianos requeridos: {error}"
            ),
        ) from error

    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(error),
        ) from error

    except Exception as error:
        raise HTTPException(
            status_code=(
                status.HTTP_500_INTERNAL_SERVER_ERROR
            ),
            detail=(
                "No fue posible completar la "
                "inferencia probabilística."
            ),
        ) from error