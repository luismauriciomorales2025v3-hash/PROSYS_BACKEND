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
    ModuloEpidemiologicoRetiradoError,
    inferir_modelos_epidemiologicos,
    listar_modelos_epidemiologicos,
    obtener_detalle_modelo_epidemiologico,
)

router = APIRouter(
    prefix="/epidemiologia",
    tags=["Epidemiología - Histórico No Operativo"],
)


@router.get(
    "/modelos",
    response_model=list[ModeloEpidemiologicoResumen],
    summary="[HISTORICO_NO_OPERATIVO] Modelos SUSALUD retirados",
)
def listar_modelos_epidemiologia(
    usuario: Usuario = Depends(exigir_admin_o_especialista),
) -> list[ModeloEpidemiologicoResumen]:
    try:
        return [ModeloEpidemiologicoResumen(**item) for item in listar_modelos_epidemiologicos()]
    except ModuloEpidemiologicoRetiradoError as error:
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail=str(error),
        ) from error


@router.get(
    "/modelos/{modelo}",
    response_model=ModeloEpidemiologicoDetalle,
    summary="[HISTORICO_NO_OPERATIVO] Detalle de modelos SUSALUD retirados",
)
def obtener_modelo_epidemiologia(
    modelo: str,
    usuario: Usuario = Depends(exigir_admin_o_especialista),
) -> ModeloEpidemiologicoDetalle:
    try:
        detalle = obtener_detalle_modelo_epidemiologico(modelo)
        return ModeloEpidemiologicoDetalle(**detalle)
    except ModuloEpidemiologicoRetiradoError as error:
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail=str(error),
        ) from error


@router.post(
    "/inferir",
    response_model=RespuestaInferenciaEpidemiologica,
    summary="[HISTORICO_NO_OPERATIVO] Inferencia SUSALUD retirada",
)
def inferir_epidemiologia(
    solicitud: SolicitudInferenciaEpidemiologica,
    usuario: Usuario = Depends(exigir_admin_o_especialista),
) -> RespuestaInferenciaEpidemiologica:
    evidencias = solicitud.model_dump()
    try:
        resultado = inferir_modelos_epidemiologicos(evidencias)
        return RespuestaInferenciaEpidemiologica(**resultado)
    except ModuloEpidemiologicoRetiradoError as error:
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail=str(error),
        ) from error
