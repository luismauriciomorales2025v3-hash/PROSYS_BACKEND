from typing import Any

from pydantic import BaseModel, Field


class SolicitudInferencia(BaseModel):
    """
    Evidencias clínicas categorizadas
    que serán evaluadas por las cuatro
    redes bayesianas.
    """

    evidencias: dict[str, Any] = Field(
        ...,
        description=(
            "Diccionario de evidencias clínicas "
            "categorizadas para la inferencia."
        ),
        examples=[
            {
                "grupo_edad": "65+",
                "sexo_cat": "M",
                "disnea_cat": "SI",
                "fiebre_cat": "SI",
                "dolor_toracico_cat": "NO",
                "hipoxia_motivo_cat": "SI",
                "temperatura_cat": "36.1-38.0",
                "rr_cat": ">=25",
                "spo2_cat": "<=91",
                "fc_cat": "91-110",
                "ant_neumonia": "NO",
                "ant_insuficiencia_respiratoria": "NO",
                "ant_epoc": "SI",
                "ant_asma": "NO",
            }
        ],
    )


class RespuestaError(BaseModel):
    """
    Estructura uniforme para errores
    relacionados con la inferencia.
    """

    detalle: str