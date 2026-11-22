from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class SolicitudInferenciaEpidemiologica(BaseModel):
    """Entrada demográfica y temporal permitida para inferencia epidemiológica."""

    model_config = ConfigDict(extra="allow")

    grupo_edad: str | None = Field(default=None)
    sexo: str | None = Field(default=None)
    mes: str | None = Field(default=None)


class EvidenciaDescartadaEpi(BaseModel):
    variable: str
    valor: str
    motivo: str


class MetricasEpidemiologicas(BaseModel):
    roc_auc: float | None = None
    pr_auc: float | None = None
    brier_score: float | None = None
    log_loss: float | None = None
    ece: float | None = None
    prevalencia_base: float | None = None
    ratio_pr_sobre_prevalencia: float | None = None
    n_pacientes_test: int | None = None
    positivos_test: int | None = None


class ArchivoPklEpidemiologicoInfo(BaseModel):
    nombre_archivo: str
    ruta_relativa: str
    sha256: str
    tamano_bytes: int
    fecha_modificacion_iso: str
    sha256_coincide_txt: bool
    sha256_txt_registrado: str | None = None


class ModeloEpidemiologicoResumen(BaseModel):
    modelo_id: str
    nombre: str
    nombre_modelo: str
    tipo_modelo: str
    estado: str
    objetivo: str
    regla_cie10: str
    fuente: str
    uso_clinico: bool
    variables_entrada: list[str]
    estados_aceptados: dict[str, list[str]]
    prevalencia_referencia: float
    umbral_operativo: float | None = None
    estado_umbral: str
    metricas: MetricasEpidemiologicas
    sha256_pkl: str
    limitaciones: list[str] = Field(default_factory=list)
    advertencia: str


class ModeloEpidemiologicoDetalle(ModeloEpidemiologicoResumen):
    estructura: str
    estimador: str
    estrategia_desbalance: str
    calibracion_test: dict[str, Any]
    umbrales_referencia: dict[str, Any]
    archivo_pkl: ArchivoPklEpidemiologicoInfo
    manifest_entrenamiento: dict[str, Any]
    variables_detalle: dict[str, Any]


class ResultadoModeloEpidemiologico(BaseModel):
    modelo_id: str
    nombre: str
    tipo_modelo: str
    probabilidad: float
    probabilidad_porcentaje: float
    prevalencia_referencia: float
    ratio_sobre_prevalencia: float
    estado: str
    umbral_operativo: float | None = None
    estado_umbral: str
    supera_umbral_experimental: bool | None = None
    etiqueta_umbral: str | None = None
    evidencias_utilizadas: dict[str, str] = Field(default_factory=dict)
    evidencias_descartadas: list[EvidenciaDescartadaEpi] = Field(default_factory=list)
    metricas: MetricasEpidemiologicas
    limitaciones: list[str] = Field(default_factory=list)
    advertencias: list[str] = Field(default_factory=list)


class RespuestaInferenciaEpidemiologica(BaseModel):
    tipo_resultado: str
    fuente: str
    modelos: list[ResultadoModeloEpidemiologico]
    advertencia_general: str
