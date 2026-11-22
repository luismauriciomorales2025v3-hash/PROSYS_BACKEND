from fastapi import APIRouter, Depends, HTTPException, status

from app.core.dependencies import exigir_admin_o_especialista
from app.models.usuario import Usuario
from app.schemas.epidemiologia import (
    ModeloEpidemiologicoDetalle,
    ModeloEpidemiologicoResumen,
    RespuestaInferenciaEpidemiologica,
    SolicitudInferenciaEpidemiologica,
)
from app.services.inferencia_epidemiologica import (
    inferir_modelos_epidemiologicos,
    listar_modelos_epidemiologicos,
    obtener_detalle_modelo_epidemiologico,
)

router = APIRouter(
    prefix="/epidemiologia",
    tags=["Epidemiología - Modelos SUSALUD"],
)


@router.get(
    "/modelos",
    response_model=list[ModeloEpidemiologicoResumen],
    summary="Listar los cuatro modelos epidemiológicos operativos aprobados",
)
def listar_modelos_epidemiologia(
    usuario: Usuario = Depends(exigir_admin_o_especialista),
) -> list[ModeloEpidemiologicoResumen]:
    try:
        return [ModeloEpidemiologicoResumen(**item) for item in listar_modelos_epidemiologicos()]
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No se encuentran disponibles los artefactos epidemiológicos requeridos.",
        ) from error
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error de validación estructural en un modelo epidemiológico.",
        ) from error


@router.get(
    "/modelos/{modelo}",
    response_model=ModeloEpidemiologicoDetalle,
    summary="Obtener detalle técnico de un modelo epidemiológico aprobado",
)
def obtener_modelo_epidemiologia(
    modelo: str,
    usuario: Usuario = Depends(exigir_admin_o_especialista),
) -> ModeloEpidemiologicoDetalle:
    try:
        detalle = obtener_detalle_modelo_epidemiologico(modelo)
        return ModeloEpidemiologicoDetalle(**detalle)
    except KeyError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"El modelo epidemiológico '{modelo}' no existe o no está habilitado.",
        ) from error
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Artefactos no disponibles para el modelo epidemiológico '{modelo}'.",
        ) from error


@router.post(
    "/inferir",
    response_model=RespuestaInferenciaEpidemiologica,
    summary="Calcular asociaciones epidemiológicas estimadas según edad, sexo y mes",
)
def inferir_epidemiologia(
    solicitud: SolicitudInferenciaEpidemiologica,
    usuario: Usuario = Depends(exigir_admin_o_especialista),
) -> RespuestaInferenciaEpidemiologica:
    evidencias = solicitud.model_dump()
    try:
        resultado = inferir_modelos_epidemiologicos(evidencias)
        return RespuestaInferenciaEpidemiologica(**resultado)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Faltan artefactos requeridos para ejecutar la inferencia epidemiológica.",
        ) from error
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(error),
        ) from error
