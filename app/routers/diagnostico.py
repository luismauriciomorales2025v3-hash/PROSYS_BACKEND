from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status

from app.core.dependencies import exigir_admin_o_especialista, obtener_usuario_actual
from app.models.usuario import Usuario
from app.schemas.diagnostico import (
    CoberturaEvaluacionAmpliada,
    RespuestaEvaluacionAmpliada,
    SolicitudEvaluacionAmpliada,
    SolicitudInferencia,
)
from app.services.inferencia_bayesiana import (
    inferir_enfermedad,
    inferir_todas_las_enfermedades,
)
from app.services.inferencia_sintetica import (
    ADVERTENCIA_ESPECIALISTA_EXPERIMENTAL,
    evaluar_modelos_sinteticos_consulta,
)
from app.services.preparacion_entrenamiento import CONFIGURACIONES_MODELOS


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


@router.post(
    "/evaluacion-ampliada",
    response_model=RespuestaEvaluacionAmpliada,
    summary="Ejecutar evaluación clínica principal (4 modelos) y evaluación experimental complementaria (12 modelos)",
    description=(
        "Evalúa de manera estrictamente separada los 4 modelos clínicos principales "
        "y los 12 modelos sintéticos EXPERIMENTAL_EN_MEJORA sin mezclarlos en un ranking."
    ),
)
def evaluar_consulta_ampliada(
    solicitud: SolicitudEvaluacionAmpliada,
    usuario_actual: Usuario = Depends(exigir_admin_o_especialista),
) -> RespuestaEvaluacionAmpliada:
    if (
        not solicitud.evidencias
        and not solicitud.evidencias_ampliadas
        and solicitud.datos_basicos is None
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Debes proporcionar evidencias clínicas o datos básicos de consulta.",
        )

    resultados_clinicos_map: dict[str, dict[str, Any]] = {}
    advertencias_tecnicas_clinicas: list[str] = []
    errores_modelos: list[dict[str, str]] = []

    for enfermedad in CONFIGURACIONES_MODELOS.keys():
        try:
            res_enf = inferir_enfermedad(
                enfermedad=enfermedad,
                evidencias=solicitud.evidencias,
            )
            resultados_clinicos_map[enfermedad] = res_enf
            for adv in res_enf.get("advertencias_tecnicas", []):
                if adv not in advertencias_tecnicas_clinicas:
                    advertencias_tecnicas_clinicas.append(adv)
        except Exception as exc:
            errores_modelos.append(
                {
                    "modelo_id": enfermedad,
                    "grupo": "clinico",
                    "error": str(exc),
                }
            )

    ranking_clinico = sorted(
        [
            {
                "enfermedad": enfermedad,
                "probabilidad_porcentaje": res["probabilidad_porcentaje"],
                "senal_probabilistica_positiva": res["senal_probabilistica_positiva"],
            }
            for enfermedad, res in resultados_clinicos_map.items()
        ],
        key=lambda el: el["probabilidad_porcentaje"],
        reverse=True,
    )

    clinicos_lista = [
        resultados_clinicos_map[el["enfermedad"]]
        for el in ranking_clinico
    ]

    evaluacion_clinica: dict[str, Any] = {
        "sistema": "ProSys Respiratorio",
        "version": "1.0.0",
        "tipo_resultado": "Probabilidades independientes multi-etiqueta",
        "resultados": resultados_clinicos_map,
        "ranking_probabilistico": ranking_clinico,
        "cantidad_modelos_evaluados": len(resultados_clinicos_map),
        "advertencia": (
            "Resultados probabilísticos de modelos experimentales en estado CANDIDATO. "
            "No constituyen un diagnóstico médico ni reemplazan la evaluación de un profesional."
        ),
    }
    if advertencias_tecnicas_clinicas:
        evaluacion_clinica["advertencias_tecnicas"] = advertencias_tecnicas_clinicas

    evidencias_amp_dict: dict[str, Any] = {}
    for clave, valor in (solicitud.evidencias_ampliadas or {}).items():
        if hasattr(valor, "model_dump"):
            evidencias_amp_dict[clave] = valor.model_dump()
        else:
            evidencias_amp_dict[clave] = valor

    datos_basicos_dict = (
        solicitud.datos_basicos.model_dump()
        if solicitud.datos_basicos is not None
        else None
    )

    experimentales, exp_ok, errores_exp = evaluar_modelos_sinteticos_consulta(
        evidencias_ampliadas=evidencias_amp_dict,
        datos_basicos=datos_basicos_dict,
    )
    errores_modelos.extend(errores_exp)

    clinicos_ok = len(resultados_clinicos_map)
    return RespuestaEvaluacionAmpliada(
        clinicos=clinicos_lista,
        evaluacion_clinica=evaluacion_clinica,
        experimentales_en_mejora=experimentales,
        cobertura=CoberturaEvaluacionAmpliada(
            clinicos_ejecutados=clinicos_ok,
            experimentales_ejecutados=exp_ok,
            total_modelos_ejecutados=clinicos_ok + exp_ok,
        ),
        advertencia_especialista=ADVERTENCIA_ESPECIALISTA_EXPERIMENTAL,
        errores_modelos=errores_modelos,
    )
