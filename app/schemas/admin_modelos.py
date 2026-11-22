from typing import Any, Literal

from pydantic import BaseModel, Field


CategoriaNodo = Literal[
    "objetivo",
    "demografica",
    "sintoma",
    "signo_vital",
    "antecedente",
    "otra",
]


class ResumenModeloAdmin(BaseModel):
    clave: str
    nombre: str
    nombre_modelo: str
    version: str
    estado: str
    objetivo: str
    nodos: int
    aristas: int
    casos_prueba: int | None = None
    umbral: float
    roc_auc: float | None = None
    validado: bool
    advertencias: list[str] = Field(default_factory=list)


class NodoModeloAdmin(BaseModel):
    id: str
    nombre_tecnico: str
    nombre_legible: str
    categoria: CategoriaNodo
    etiqueta_categoria: str
    es_objetivo: bool
    estados: list[str]
    cardinalidad: int
    padres: list[str]
    hijos: list[str]
    dimensiones_cpd: int


class AristaModeloAdmin(BaseModel):
    id: str
    origen: str
    destino: str
    origen_legible: str
    destino_legible: str


class ArchivoPklInfo(BaseModel):
    nombre_archivo: str
    ruta_relativa: str
    sha256: str
    tamano_bytes: int
    fecha_modificacion_iso: str


class MetricasModeloAdmin(BaseModel):
    roc_auc: float | None = None
    brier_score: float | None = None
    log_loss: float | None = None
    accuracy: float | None = None
    sensibilidad_recall: float | None = None
    especificidad: float | None = None
    precision: float | None = None
    f1_score: float | None = None
    indice_youden: float | None = None
    umbral_evaluacion: float | None = None
    umbral_experimental: float
    criterio_seleccion_umbral: str
    casos_entrenamiento: int | None = None
    casos_prueba: int | None = None
    pacientes_entrenamiento: int | None = None
    pacientes_prueba: int | None = None
    positivos_entrenamiento: int | None = None
    positivos_prueba: int | None = None
    matriz_confusion: dict[str, int] | None = None


class DetalleEstructuraModeloAdmin(BaseModel):
    clave: str
    nombre_legible: str
    nombre_modelo: str
    enfermedad: str
    version: str
    estado: str
    tipo_modelo: str
    estructura: str
    estimador: str | None = None
    prior: str | None = None
    equivalent_sample_size: int | None = None
    semilla_utilizada: int | None = None
    proporcion_prueba: float | None = None
    fecha_entrenamiento: str | None = None
    objetivo: str
    objetivo_legible: str
    numero_nodos: int
    numero_aristas: int
    numero_cpds: int
    validado: bool
    archivo_pkl: ArchivoPklInfo
    metricas: MetricasModeloAdmin
    nodos: list[NodoModeloAdmin]
    aristas: list[AristaModeloAdmin]
    variables_evidencia: list[str]
    advertencias: list[str] = Field(default_factory=list)
    limitaciones: list[str] = Field(default_factory=list)
    nota_probabilistica: str


class ColumnaCpdAdmin(BaseModel):
    etiqueta: str
    condicion: dict[str, str]
    probabilidades: list[float]


class TablaCpdAdmin(BaseModel):
    enfermedad: str
    variable: str
    nombre_legible: str
    categoria: CategoriaNodo
    etiqueta_categoria: str
    es_objetivo: bool
    variables_evidencia: list[str]
    variables_evidencia_legibles: list[str]
    orden_ejes: list[str]
    dimensiones: list[int]
    cardinalidades: dict[str, int]
    estados: dict[str, list[str]]
    valores: list[Any]
    filas_estados: list[str]
    columnas_tabla: list[ColumnaCpdAdmin]


class SolicitudSimulacionAdmin(BaseModel):
    evidencias: dict[str, Any] = Field(default_factory=dict)


class RespuestaSimulacionAdmin(BaseModel):
    enfermedad: str
    nombre_legible: str
    nombre_modelo: str
    objetivo: str
    probabilidad_presencia: float
    probabilidad_ausencia: float
    probabilidad_porcentaje: float
    umbral_experimental: float
    senal_probabilistica_positiva: bool
    evidencias_utilizadas: dict[str, Any]
    evidencias_descartadas: list[dict[str, Any]]
    advertencias: list[str] = Field(default_factory=list)
    version: str
    duracion_ms: float
    avisos_simulacion: list[str] = Field(default_factory=list)


class ItemValidacionModeloAdmin(BaseModel):
    clave: str
    nombre: str
    archivos_presentes: bool
    json_legibles: bool
    pkl_cargado: bool
    check_model: bool
    cpds_coinciden_con_nodos: bool
    cantidad_nodos: int
    cantidad_cpds: int
    sha256: str | None = None
    ruta_relativa: str
    detalle_error: str | None = None


class RespuestaValidacionModelosAdmin(BaseModel):
    todos_validos: bool
    modelos: list[ItemValidacionModeloAdmin]
