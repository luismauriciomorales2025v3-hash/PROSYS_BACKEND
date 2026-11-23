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


class VariablePermitidaFase1Admin(BaseModel):
    variable: str
    momento_clinico: str


class VariableExclusionFase1Admin(BaseModel):
    variable: str
    categoria_exclusion: str
    momento_clinico: str
    motivo: str


class CandidatoModeloFase1Admin(BaseModel):
    posicion: int
    id_modelo: str
    nombre: str
    nombre_normalizado: str
    es_candidata_inicial: bool
    es_modelo_existente: bool
    columna_objetivo: str
    fuente_etiqueta: str
    fuente_etiqueta_confiable: bool
    codigos_cie10_encontrados: list[str]
    registros_positivos: int
    registros_negativos: int
    pacientes_positivos_unicos: int
    pacientes_negativos_unicos: int
    prevalencia_registros_pct: float
    prevalencia_pacientes_pct: float
    ratio_negativos_por_positivo: float | None = None
    clasificacion_capacidad: str
    viabilidad: float
    estado: str
    viable_nuevo_modelo: bool
    motivo_estado: str
    variables_seleccionadas: list[str]
    cantidad_variables_utiles: int
    pct_faltantes_promedio_evidencias: float


class ResumenAuditoriaDatasetAdmin(BaseModel):
    fase: str
    fecha_generacion_utc: str
    semilla: int
    parametros: dict[str, int]
    dataset: dict[str, Any]
    estructura_dataset: dict[str, Any]
    diagnosticos_y_codigos: dict[str, Any]
    inconsistencias_detectadas: list[dict[str, Any]] = Field(default_factory=list)
    resumen_capacidad: dict[str, Any]


class ListadoCandidatosFase1Admin(BaseModel):
    fecha_generacion_utc: str
    semilla: int
    min_positive_patients: int
    top_n: int
    formula_viabilidad: str
    cantidad_seleccionados_nuevos: int
    ids_seleccionados_nuevos: list[str]
    reemplazos: list[dict[str, Any]] = Field(default_factory=list)
    ranking: list[CandidatoModeloFase1Admin]


class DetalleCandidatoFase1Admin(CandidatoModeloFase1Admin):
    codigos_cie10_referencia: list[str]
    subcodigos_cie10_referencia: list[str]
    sinonimos_catalogo: list[str]
    sinonimos_encontrados: list[str]
    desglose_viabilidad: dict[str, float]
    variables_permitidas: list[VariablePermitidaFase1Admin]
    variables_excluidas: list[VariableExclusionFase1Admin]
    menciones_exploratorias_motivo: dict[str, Any]
    antecedentes_relacionados: list[dict[str, Any]]
    reglas_inclusion: dict[str, Any]
    reglas_exclusion: list[str]


class EstadoFase2Admin(BaseModel):
    fase: str = "Fase 2"
    estado_general: str
    fecha_generacion_utc: str
    modalidad_detectada: str
    dataset_v2_construido: bool
    dataset_base: dict[str, Any]
    dataset_v2: dict[str, Any] | None = None
    fuentes_encontradas: list[dict[str, Any]] = Field(default_factory=list)
    fuentes_faltantes: list[dict[str, Any]] = Field(default_factory=list)
    nota: str | None = None


class CoberturaDiagnosticaFase2Admin(BaseModel):
    fase: str = "Fase 2"
    estado_general: str
    fecha_generacion_utc: str
    resumen_join: dict[str, Any] | None = None
    cobertura_visitas_pct: float = 0.0
    cobertura_pacientes_pct: float = 0.0
    fuentes_faltantes: list[str] = Field(default_factory=list)
    por_modelo: dict[str, Any] = Field(default_factory=dict)


class CandidatoRankingFase2Admin(BaseModel):
    posicion: int
    modelo_id: str
    nombre: str
    codigos_cie10_confirmatorios: list[str] = Field(default_factory=list)
    pacientes_positivos_unicos: int
    pacientes_negativos_unicos: int
    desconocidos_registros: int
    cobertura_diagnostica_pct: float
    prevalencia_pct: float
    viabilidad: float
    estado: str
    viable_nuevo_modelo: bool


class ListadoRankingFase2Admin(BaseModel):
    fase: str = "Fase 2"
    estado_general: str
    fecha_generacion_utc: str
    cantidad_seleccionados: int
    ids_seleccionados: list[str] = Field(default_factory=list)
    carpetas_creadas: list[str] = Field(default_factory=list)
    ranking: list[CandidatoRankingFase2Admin] = Field(default_factory=list)


class DetalleCandidatoFase2Admin(CandidatoRankingFase2Admin):
    fase: str = "Fase 2"
    estado_general: str
    es_candidata_inicial: bool = False
    es_modelo_existente: bool = False
    columna_objetivo: str | None = None
    codigos_excluidos: list[str] = Field(default_factory=list)
    regla_generacion_etiqueta: str | None = None
    fuente_diagnostico: str | None = None
    pct_desconocidos: float = 0.0
    variables_candidatas: list[str] = Field(default_factory=list)
    variables_permitidas: list[dict[str, Any]] = Field(default_factory=list)
    variables_excluidas: list[dict[str, Any]] = Field(default_factory=list)
    particion_preliminar: dict[str, Any] = Field(default_factory=dict)
    desglose_viabilidad: dict[str, float] = Field(default_factory=dict)
    casos_ambiguos: int = 0


TipoModeloCatalogoAdmin = Literal[
    "clinico",
    "sintetico_experimental",
]


class ResumenCatalogoModeloAdmin(BaseModel):
    tipo_categoria: TipoModeloCatalogoAdmin
    etiqueta_categoria: str
    clave: str
    nombre: str
    nombre_modelo: str
    version: str
    estado: str
    origen_datos: str | None = None
    uso_clinico: bool = False
    uso_clinico_validado: bool | None = None
    ranking_clinico: bool = False
    validacion_clinica: bool = False
    metricas_sinteticas: bool = False
    version_generador: str | None = None
    cantidad_registros_sinteticos: int | None = None
    banner_sintetico: str | None = None
    etiquetas_administrativas: list[str] = Field(default_factory=list)
    objetivo: str
    nodos: int
    aristas: int
    roc_auc: float | None = None
    pr_auc: float | None = None
    umbral: float | None = None
    validado: bool
    tiene_pkl: bool
    permite_cpd: bool
    permite_simulacion: bool
    solo_administrador: bool = True
    sha256_pkl: str | None = None
    advertencias: list[str] = Field(default_factory=list)


class DetalleCatalogoModeloAdmin(BaseModel):
    tipo_categoria: TipoModeloCatalogoAdmin
    clave: str
    nombre_legible: str
    nombre_modelo: str
    version: str
    estado: str
    origen_datos: str | None = None
    uso_clinico: bool = False
    uso_clinico_validado: bool | None = None
    ranking_clinico: bool = False
    validacion_clinica: bool = False
    metricas_sinteticas: bool = False
    version_generador: str | None = None
    cantidad_registros_sinteticos: int | None = None
    banner_sintetico: str | None = None
    etiquetas_administrativas: list[str] = Field(default_factory=list)
    tipo_modelo: str
    estructura: str
    estimador: str | None = None
    estrategia_desbalance: str | None = None
    semilla_utilizada: int | None = None
    fecha_entrenamiento: str | None = None
    objetivo: str
    objetivo_legible: str
    tiene_pkl: bool
    permite_cpd: bool
    permite_simulacion: bool
    validado: bool
    numero_nodos: int
    numero_aristas: int
    numero_cpds: int
    archivo_pkl: dict[str, Any] | None = None
    nodos: list[NodoModeloAdmin] = Field(default_factory=list)
    aristas: list[AristaModeloAdmin] = Field(default_factory=list)
    variables_evidencia: list[str] = Field(default_factory=list)
    advertencias: list[str] = Field(default_factory=list)
    limitaciones: list[str] = Field(default_factory=list)
    detalle_clinico: DetalleEstructuraModeloAdmin | None = None
    metricas_sinteticas_detalle: dict[str, Any] | None = None
    nota_probabilistica: str


class RespuestaSimulacionCatalogoAdmin(BaseModel):
    tipo_categoria: TipoModeloCatalogoAdmin
    modelo_id: str
    nombre_legible: str
    nombre_modelo: str
    objetivo: str
    probabilidad_presencia: float
    probabilidad_ausencia: float
    probabilidad_porcentaje: float
    prevalencia_referencia: float | None = None
    ratio_sobre_prevalencia: float | None = None
    evidencias_utilizadas: dict[str, str] = Field(default_factory=dict)
    evidencias_descartadas: dict[str, Any] = Field(default_factory=dict)
    avisos_simulacion: list[str] = Field(default_factory=list)
    duracion_ms: float
