from typing import Any, Literal

from pydantic import BaseModel, Field


EstadoVariableAmpliada = Literal[
    "valor_registrado",
    "no_presente",
    "no_evaluado",
    "no_disponible",
    "pendiente",
]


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


class EvidenciaAmpliadaInput(BaseModel):
    estado: EstadoVariableAmpliada = "no_evaluado"
    valor: Any = None
    detalle: dict[str, Any] | None = None


class DatosBasicosConsultaInput(BaseModel):
    edad: float | None = Field(default=None, ge=0, le=130)
    sexo: str | None = None
    temperatura: float | None = Field(default=None, ge=25, le=46)
    saturacion_o2: float | None = Field(default=None, ge=30, le=100)
    frecuencia_respiratoria: float | None = Field(default=None, ge=0, le=90)
    frecuencia_cardiaca: float | None = Field(default=None, ge=0, le=260)


class SolicitudEvaluacionAmpliada(BaseModel):
    """
    Solicitud combinada para evaluar los 4 modelos clínicos principales
    y los 12 modelos sintéticos experimentales en paralelo lógico separado.
    """

    evidencias: dict[str, Any] = Field(default_factory=dict)
    evidencias_ampliadas: dict[str, EvidenciaAmpliadaInput | Any] = Field(default_factory=dict)
    datos_basicos: DatosBasicosConsultaInput | None = None


class ResultadoExperimentalConsulta(BaseModel):
    modelo_id: str
    nombre: str
    probabilidad: float | None = None
    probabilidad_porcentaje: float | None = None
    estado: str = "EXPERIMENTAL_EN_MEJORA"
    evidencias_utilizadas: dict[str, str] = Field(default_factory=dict)
    evidencias_faltantes: list[str] = Field(default_factory=list)
    evidencias_descartadas: list[dict[str, Any]] = Field(default_factory=list)
    completitud_evidencias: float
    completitud_porcentaje: float
    nivel_completitud: Literal["interpretable", "incompleto", "informacion_insuficiente"]
    resultado_interpretable: bool
    advertencias: list[str] = Field(default_factory=list)
    explicacion_breve: str = ""


class CoberturaEvaluacionAmpliada(BaseModel):
    clinicos_ejecutados: int
    experimentales_ejecutados: int
    total_modelos_ejecutados: int


class RespuestaEvaluacionAmpliada(BaseModel):
    clinicos: list[dict[str, Any]]
    evaluacion_clinica: dict[str, Any]
    experimentales_en_mejora: list[ResultadoExperimentalConsulta]
    cobertura: CoberturaEvaluacionAmpliada
    advertencia_especialista: str
    errores_modelos: list[dict[str, str]] = Field(default_factory=list)


class RespuestaError(BaseModel):
    """
    Estructura uniforme para errores
    relacionados con la inferencia.
    """

    detalle: str